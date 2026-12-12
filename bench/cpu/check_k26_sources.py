"""Compare adapter arithmetic against the actual research revisions in local Git."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[2]
READ = "4d2fed6e4c377582adba652256af1a11f05d1c39"
SIGNED = "bf153b2552d6282e439ae48e2b4d1d8ddeb0ca11"


def source(root, package, revision, file):
    for member in ("train.py", file):
        name = "training/experiments/" + member
        dest = root / package / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT))


def check_read(k26):
    from ref20.training.experiments.k20b.model import Induction

    model = Induction(1, 768)
    for n in (1, 64, 128, 512):
        x = torch.randint(256, (1, n))
        recall = model.read(x)
        reference = 3. * torch.cat((recall, recall), dim=-1)
        got = k26.read_delta(x, model.tok.weight.detach(), model.memory.weight)
        assert reference.detach().numpy().tobytes() == got.detach().numpy().tobytes()
        grad = torch.randn_like(got)
        a = torch.autograd.grad(reference, model.memory.weight, grad)[0]
        b = torch.autograd.grad(got, model.memory.weight, grad)[0]
        assert a.numpy().tobytes() == b.numpy().tobytes()
    print("K20c read and projection gradient exact at lengths 1, 64, 128, 512")


def check_votes(k26):
    from ref24.training.experiments.k24.vote import SignedVote
    from ref24.training.experiments import train as oracle

    model = oracle.Tiny(layers=1, dim=32)
    trainer = SignedVote(model, seed=7)
    # Compare every switch and every draw of a complete bank by using the
    # original matrix width. The bounded store selects fewer columns.
    bank = k26.Votes("oracle", trainer.bits[0], 32, 7, True)
    assert torch.equal(bank.fast, trainer.evid[0])
    fast, slow = [torch.Generator().manual_seed(v) for v in (8, 9)]
    governor, flips = 1., 0
    for step in range(64):
        grad = torch.randn_like(model.qlinears()[0].weight)
        scale, progress = .35 + .65 * (step % 3) / 2, step / 64.
        vote = oracle.ns3(grad)
        rms = vote.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-8)
        g = (-vote / rms).clamp(-3, 3)
        eta = trainer.eta0 + (trainer.eta_min - trainer.eta0) * progress
        val = ((1 - scale * (1 - trainer.gamma)) * trainer.evid[0].float()
               + eta * governor * (g * scale))
        n = int(trainer._commit_evidence(0, val).sum())
        flips += n
        rate = n / grad.numel()
        if rate > .015:
            governor *= .85
        elif rate < 1e-5 and progress > .2:
            governor *= 1.05
        bank.vote(grad, scale, progress, fast, slow)
        assert bank.flips.item() == flips and bank.governor.item() == governor
        for a, b in ((bank.bits, trainer.bits[0]), (bank.fast, trainer.evid[0]),
                     (bank.slow, trainer.slow[0]), (fast.get_state(), trainer.rng.get_state()),
                     (slow.get_state(), trainer.slow_rng.get_state())):
            assert torch.equal(a, b)
    assert flips > 0
    print(f"K24 bits, counters, governor and both RNGs exact for 64 steps and {flips} crossings")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the checks with assertions enabled")
    torch.set_num_threads(1)
    torch.manual_seed(493)
    with TemporaryDirectory() as root:
        source(Path(root), "ref20", READ, "k20b/model.py")
        source(Path(root), "ref24", SIGNED, "k24/vote.py")
        sys.path[:0] = [root, str(ROOT)]
        from training.experiments import k26
        check_read(k26)
        check_votes(k26)
