"""S-W18 vs the original full-matrix vote, without a checkpoint download."""
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "bench" / "cpu"
sys.path[:0] = [str(ROOT / "training" / "experiments"), str(CPU)]
import ondevice as device
from update_kernels import UpdateKernels, VoteTiles


@pytest.fixture(scope="module")
def library():
    subprocess.run(["make", "-C", str(CPU), "libhm_cpu.so"], check=True)
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def kernels(library):
    k = UpdateKernels("auto")
    if k.backend != "avx512":
        pytest.skip("requires native voting")
    return k


@pytest.mark.parametrize("seed", [0, 7, 2**48 + 123])
def test_draw_order_and_generator_bytes(kernels, seed):
    buf = VoteTiles(kernels.lib)
    if buf.uniform is None:
        pytest.skip("unrecognized Torch RNG serialization")
    rng = torch.Generator().manual_seed(seed)
    torch.randn(1, generator=rng)  # leave a cached normal
    state = rng.get_state()
    for size in (5, 613, 1, 623, 624, 625, 2049, buf.elements):
        expected = torch.rand(size, generator=rng)
        assert buf.uniform(state.data_ptr(), state.numel(), buf.work.data_ptr(), size) == 0
        assert torch.equal(expected, buf.work[:size])
        assert torch.equal(state, rng.get_state())
    assert buf.uniform(state.data_ptr(), state.numel()-1, buf.work.data_ptr(), 1) < 0
    assert torch.equal(state, rng.get_state())


@pytest.mark.parametrize("n,k,transpose", [(2304, 768, True), (768, 768, False),
                                         (3072, 768, True), (768, 3072, False),
                                         (1025, 768, True), (129, 3072, False)])
def test_tile_inputs_and_evidence(kernels, n, k, transpose):
    gen = torch.Generator().manual_seed(129)
    gv = torch.randn((k, n) if transpose else (n, k), generator=gen)
    if transpose:
        gv = gv.T
    gv[0].zero_()
    gv[1] *= 1e-10
    gv[2, 0] = 1e6
    bits = torch.randint(2, (n, k), dtype=torch.uint8, generator=gen)
    evidence = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=gen)
    old_bits, old_evidence, old_gen = bits.clone(), evidence.clone(), gen.clone_state()
    rms = gv.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-8)
    draws = torch.rand(gv.shape, generator=old_gen)
    args = (1 - 0.57 * (1 - 0.98), 10.6875 * 0.525, 0.57)
    expected = kernels.vote(old_bits, old_evidence, gv.contiguous(), rms, draws, *args)
    # Independent Torch reference, including saturated rows and crossings.
    reference = SimpleNamespace(bits=[bits.clone()], evid=[evidence.clone()],
                                rng=gen.clone_state(), margin_scale=0.57, gamma=0.98,
                                eta_mult=[0.525], tau=64)
    assert device.train.BiVote._cast_votes(reference, 0, gv, 10.6875) == expected
    assert torch.equal(reference.bits[0], old_bits)
    assert torch.equal(reference.evid[0], old_evidence)
    assert torch.equal(reference.rng.get_state(), old_gen.get_state())
    start = 0
    pointers = set()

    def checked(b, e, g, r, u, *scalars):
        nonlocal start
        sl = slice(start, start + len(b))
        assert torch.equal(g, gv[sl])
        assert torch.equal(r, rms[sl])
        assert torch.equal(u, draws[sl])
        assert u.numel() <= VoteTiles.elements
        pointers.add((r.data_ptr(), u.data_ptr()))
        start += len(b)
        return kernels.vote(b, e, g, r, u, *scalars)

    tiles = VoteTiles(kernels.lib)
    assert tiles.cast(checked, bits, evidence, gv, gen, *args) == expected
    assert start == n and len(pointers) == 1
    assert torch.equal(bits, old_bits)
    assert torch.equal(evidence, old_evidence)
    assert torch.equal(gen.get_state(), old_gen.get_state())


@pytest.mark.parametrize("fallback", [False, True])
def test_crossings_resets_and_reuse(kernels, fallback):
    tiles = VoteTiles(object() if fallback else kernels.lib)
    gen = torch.Generator().manual_seed(9)
    control = gen.clone_state()
    if fallback:
        assert tiles.uniform is None
    for n in (513, 17):
        bits = torch.tensor([0, 0, 1, 1, 1, 0], dtype=torch.uint8).repeat(n, 128)
        ev = torch.tensor([63, 64, -63, -64, 64, -64], dtype=torch.int8).repeat(n, 128)
        # Zero compensation still consumes all draws. Cross on equality only
        # in the direction allowed by each bit, including across the tile seam.
        assert tiles.cast(kernels.vote, bits, ev, torch.zeros(n, 768),
                          gen, 1., 5., 0.) == 2 * 128 * n
        assert torch.equal(bits, torch.tensor([0, 1, 1, 0, 1, 0]).repeat(n, 128))
        assert torch.equal(ev, torch.tensor([63, 32, -63, -32, 64, -64]).repeat(n, 128))
        torch.rand(n, 768, generator=control)
        assert torch.equal(gen.get_state(), control.get_state())


@pytest.mark.parametrize("backend", ["scalar", "auto"])
def test_fixed_bits_bounded_mask_and_exact_rows(library, backend):
    k = UpdateKernels(backend)
    gen = torch.Generator().manual_seed(10)
    for n, width in [(768, 768), (3072, 768), (768, 3072), (513, 768)]:
        bits = torch.randint(2, (n, width), dtype=torch.uint8, generator=gen)
        g = torch.randn((n, width), generator=gen)
        expected = (g * bits).sum(1)
        before = torch.get_rng_state()
        assert torch.equal(k.masked_sum(bits, g).view(torch.int32), expected.view(torch.int32))
        assert k.scratch.numel() <= VoteTiles.elements
        assert k.vote_tiles is None and torch.equal(torch.get_rng_state(), before)


def test_anchored_control_uses_all_tiles_and_matches_torch(kernels, monkeypatch):
    # Compare the entire last block at each update, including the governor
    # and evidence that the frozen-bit production shortcut can elide.
    calls = []
    cast = UpdateKernels.tiled_vote

    def observe_tile(self, *args):
        calls.append(tuple(args[0].shape))
        return cast(self, *args)

    monkeypatch.setattr(UpdateKernels, "tiled_vote", observe_tile)

    def run(stream):
        torch.manual_seed(9)
        model = device.train.Tiny(layers=2, dim=32)
        update = device.AnchoredLastBlock(model, 7, control=True, low_ram=stream)
        for bits in update.bits:
            bits.random_(2)
        update.install()
        states = []

        def observe(model, u):
            tensors = [*u.bits, *u.evid, *device.overlay(u).values(), u.rng.get_state()]
            states.append((u.flips, tuple(u.eta_mult),
                           [t.detach().numpy().tobytes() for t in tensors]))

        losses = device.adapt(model, update, bytes(range(256))*4 + b"x", observe=observe)
        return losses, states

    reference = run(False)
    assert not calls
    assert run(True) == reference
    assert calls == [(96, 32), (32, 32), (128, 32), (32, 128)] * device.STEPS
    calls.clear()
    monkeypatch.setenv("HM_CPU_DISABLE", "avx512")
    assert run(True) == reference
    assert not calls
