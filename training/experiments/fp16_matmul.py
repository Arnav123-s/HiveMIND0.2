"""S-W3: half operands, FP32 accumulation/output, FP32 trainer state.

The CUDA path has no CPU or half-output fallback. The separate numerical
audit records non-finite values at the arithmetic boundaries before a trial
can be accepted. An overflow is fatal: there are no skipped training steps.
"""
import torch

LOSS_SCALE = 256.0


def enable_fp16_matmul(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (7, 0):
        raise ValueError("Tensor-core training requires CUDA compute capability >= 7.0")
    # Disallow both all-half accumulation and reduced-precision partial sums.
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def mm_fp32(left, right):
    """CUDA GEMM of two FP16 matrices, returning an FP32 matrix."""
    return torch.mm(left, right, out_dtype=torch.float32)


def half_operand(value, audit):
    half = value.to(torch.float16)
    if audit is not None:
        audit.record("fp16_operand_cast", half)
    return half


class _LinearFP16(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, audit):
        flat = half_operand(x.reshape(-1, x.shape[-1]), audit)
        w = half_operand(weight, audit)
        ctx.save_for_backward(flat, w)
        ctx.shape = x.shape
        ctx.audit = audit
        return mm_fp32(flat, w.T).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        grad = half_operand(grad_output.reshape(-1, w.shape[0]), ctx.audit)
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            grad_x = mm_fp32(grad, w).reshape(ctx.shape)
        if ctx.needs_input_grad[1]:
            grad_w = mm_fp32(grad.T, x)
        return grad_x, grad_w, None


def linear_fp16(x, weight, audit=None):
    return _LinearFP16.apply(x, weight, audit)


class NonFiniteStep(FloatingPointError):
    def __init__(self, events):
        self.events = events
        super().__init__(f"Non-finite training values: {events}")


class StepAudit:
    """Reduce numeric alarms on-device; read one small array per boundary.

    Counts describe failing steps/stages, not the number of bad tensor elements.
    Both NaN and infinity flags are independent, even in a tensor containing both.
    The first bad boundary aborts the trial, and its state must be discarded.
    """

    def __init__(self, trainer):
        self.pending = {}
        self.poisoned = False
        self._hook = trainer.opt.register_step_post_hook(self._optimizer_output)

    @torch.no_grad()
    def record(self, stage, *tensors):
        if not tensors:
            return
        nans, infs = self.pending.setdefault(stage, ([], []))
        for value in tensors:
            # amin/max alone can hide infinity when NaN is also present.
            nans.append(value.isnan().any())
            infs.append(value.isinf().any())

    def record_flags(self, stage, flags):
        """Accept an already reduced [NaN, Inf] pair without a host transfer."""
        nan, inf = flags.bool().unbind()
        nans, infs = self.pending.setdefault(stage, ([], []))
        nans.append(nan)
        infs.append(inf)

    def check(self):
        if not self.pending:
            return
        stages = list(self.pending)
        results = torch.stack([torch.stack([torch.stack(nans).any(), torch.stack(infs).any()])
                               for nans, infs in self.pending.values()]).tolist()
        self.pending.clear()
        events = {stage: {"nan": nan, "inf": inf}
                  for stage, (nan, inf) in zip(stages, results) if nan or inf}
        if events:
            self.poisoned = True
            raise NonFiniteStep(events)

    def _optimizer_output(self, opt, _args, _kwargs):
        # The post-step hook precedes the trainer's alpha/beta clamps, which
        # could otherwise hide an infinity. CPU scalar Adam step counts are
        # metadata, so only inspect the floating tensors used in the update.
        values = []
        for group in opt.param_groups:
            for param in group["params"]:
                values.append(param)
                if param.grad is not None:
                    values.append(param.grad)
                values.extend(v for k, v in opt.state.get(param, {}).items()
                              if k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"))
        if values:
            # The AdamW groups are the small shared parameters and row scales.
            # Inspect them together to avoid hundreds of tiny reduction kernels.
            self.record("adamw_before_clamps", torch.cat([v.detach().reshape(-1) for v in values]))

    def update(self, trainer, loss, done, *, scale=1.0):
        if self.poisoned:
            raise RuntimeError("A non-finite trial must be discarded")
        trainer.begin()
        self.record("loss", loss.detach())
        backward_loss = loss * scale if scale != 1.0 else loss
        if scale != 1.0:
            self.record("scaled_loss", backward_loss.detach())
        backward_loss.backward()
        gradients = [p.grad for p in trainer.model.parameters() if p.grad is not None]
        # This is the same fused non-finite check/unscale primitive used by
        # GradScaler. It covers every model parameter, including those outside
        # AdamW. With scale 1 it observes the unmodified S-W1 gradients.
        if gradients:
            device = gradients[0].device
            found_inf = torch.zeros((), device=device, dtype=torch.float32)
            inv_scale = torch.full((), 1.0 / scale, device=device, dtype=torch.float32)
            torch._amp_foreach_non_finite_check_and_unscale_(
                gradients, found_inf, inv_scale)
            # A single combined alarm suffices on the finite path. On an alarm,
            # inspect the still-available gradients for independent NaN/Inf flags.
            self.pending["model_gradients"] = (
                [torch.zeros_like(found_inf, dtype=torch.bool)], [found_inf != 0])
        # Stop before installing a corrupt update from an overflowing backward.
        try:
            self.check()
        except NonFiniteStep as exc:
            if "model_gradients" in exc.events:
                # Gradient values are still available (unscale cannot
                # remove a NaN/Inf), including tensors containing both.
                self.record("model_gradients", *gradients)
                try:
                    self.check()
                except NonFiniteStep as exact:
                    exc.events["model_gradients"] = exact.events["model_gradients"]
            raise NonFiniteStep(exc.events) from None
        trainer.finish(done=done)
        if isinstance(trainer.eta_mult, torch.Tensor):
            self.record("governor", trainer.eta_mult)
        self.check()


def observe_fp32_ns3(module, audit):
    """Attach read-only diagnostics to the pinned S-W1 module."""
    original = module.ns3

    def monitored(g, steps=3):
        audit.record("ns3_norm", g.norm())
        result = original(g, steps)
        audit.record("ns3_result", result)
        return result

    module.ns3 = monitored
    return original
