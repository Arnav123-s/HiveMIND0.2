"""Independent, incremental FP32 reference and causality checks for S-W20."""

import copy
import io

import torch
from torch.nn import functional as F

from ..train import apply_rotary, rotary_tables


class _KV:
    """Each block owns its own time axis, separate from the raw RoPE position."""

    def __init__(self, block, batch, capacity):
        self.block = block
        shape = (batch, block.heads, capacity, block.d // block.heads)
        self.keys, self.values = (block.qkv.weight.new_empty(shape) for _ in range(2))
        self.used = 0

    def advance(self, x, rope):
        block = self.block
        qkv = block.qkv(block.ln1(x)).view(x.shape[0], 1, 3, block.heads, -1)
        q, k, v = (a.transpose(1, 2) for a in qkv.unbind(2))
        q, k = apply_rotary(q, *rope), apply_rotary(k, *rope)
        self.keys[:, :, self.used:self.used + 1] = k
        self.values[:, :, self.used:self.used + 1] = v
        self.used += 1
        # Only past and present entries exist. A triangular mask for a one-row
        # query would incorrectly restrict attention to just the first key.
        h = F.scaled_dot_product_attention(
            q, self.keys[:, :, :self.used], self.values[:, :, :self.used]
        )
        x = x + block.proj(h.reshape_as(x))
        return x + block.fc2(F.gelu(block.fc1(block.ln2(x))))


@torch.inference_mode()
def stream_logits(model, rows):
    """Decode simultaneous independent rows, one byte per row at a time."""
    batch, length = rows.shape
    if not model.rotary or not 0 < length <= model.ctx:
        raise ValueError("expected rotary decoder and valid context length")
    stride = getattr(model, "stride", None)
    hostile = getattr(model, "hostile", False)
    tables = rotary_tables(length, model.d // model.heads, rows.device)
    caches = [
        _KV(block, batch,
            (length - 1) // stride if stride and 0 < i < len(model.blocks) - 1 else length)
        for i, block in enumerate(model.blocks)
    ]
    history, outputs = [], []
    delta = None
    for t in range(length):
        rope = tuple(table[t] for table in tables)
        hidden = model.tok(rows[:, t:t + 1])
        if stride is None:
            for cache in caches:
                hidden = cache.advance(hidden, rope)
        else:
            first = caches[0].advance(hidden, rope)
            history.append(first)
            hidden = first if delta is None or hostile else first + delta
            hidden = caches[-1].advance(hidden, rope)
        logits = F.linear(model.lnf(hidden), model.tok.weight)
        outputs.append(logits + delta if hostile and delta is not None else logits)

        # Finish the current prediction before the just-completed group can
        # influence anything. Its final byte supplies the slow rotary position.
        if len(history) == stride and t + 1 < length:
            mean = torch.cat(history, dim=1).mean(dim=1, keepdim=True)
            history.clear()
            if hostile:
                delta = model.bias_head(mean)
            else:
                deep = mean
                for cache in caches[1:-1]:
                    deep = cache.advance(deep, rope)
                delta = deep - mean
    return torch.cat(outputs, dim=1)


def _error(left, right, limit, label):
    if left.shape != right.shape:
        raise AssertionError(f"{label} shape mismatch")
    error = (left - right).abs().max().item()
    if not error <= limit:  # also rejects NaN
        raise AssertionError(f"{label} max absolute error {error} exceeds {limit}")
    return error


@torch.inference_mode()
def preflight(model, rows):
    """Use two unscored training rows. No updates and no random draws."""
    if rows.shape != (2, 512) or rows.dtype != torch.long:
        raise ValueError("preflight requires two 512-byte input rows")
    expected = model(rows)
    stream = _error(expected, stream_logits(model, rows), 1e-4, "stream")
    saved = io.BytesIO()
    torch.save(model.state_dict(), saved)
    saved.seek(0)
    restored = copy.deepcopy(model)
    for parameter in restored.parameters():
        parameter.zero_()
    restored.load_state_dict(torch.load(saved, weights_only=True), strict=True)
    reload_error = _error(expected, restored(rows), 0, "reload")

    isolated = 0.0
    for i in range(2):
        changed = rows.clone()
        changed[1 - i].bitwise_xor_(255)
        isolated = max(isolated, _error(expected[i], model(changed)[i], 0, "row isolation"))

    original = model(rows[:1])
    changed = rows[:1].clone()
    worst = 0.0
    for cut in range(511, 0, -1):
        changed[:, cut].bitwise_xor_(255)
        worst = max(worst, _error(original[:, :cut], model(changed)[:, :cut],
                                  1e-5, f"suffix at {cut}"))
    return {
        "cuts": 511, "prefix_max_abs": worst, "stream_max_abs": stream,
        "stream_rows": 2, "row_max_abs": isolated, "reload_max_abs": reload_error,
    }
