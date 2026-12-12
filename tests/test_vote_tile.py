"""S-W18 vs the original full-matrix vote, without a checkpoint download."""
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
CPU = Path(__file__).resolve().parents[1] / "bench" / "cpu"
sys.path.insert(0, str(CPU))
from update_kernels import UpdateKernels, VoteTiles


@pytest.fixture(scope="module")
def kernels():
    subprocess.run(["make", "-C", str(CPU), "libhm_cpu.so"], check=True)
    k = UpdateKernels("auto")
    if k.backend != "avx512":
        pytest.skip("requires native voting")
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield k
    torch.set_num_threads(previous)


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


def test_pair_coverage_and_gates():
    from bench_vote_tile import ARMS, CLOCKS, bench, summarize, validate_pairs

    pairs = []
    for seed, offset in bench.WINDOWS:
        for repeat in range(1, 6):
            order = ARMS[::-1] if len(pairs) % 2 else ARMS
            pair = dict(seed=seed, offset=offset, repeat=repeat, order=order)
            for arm in order:
                pair[arm] = dict.fromkeys(CLOCKS, 1.)
                pair[arm].update(
                    seed=seed, offset=offset, flips=0, peak_rss_bytes=100,
                    train_sha256="input", state_sha256="final", checkpoint_sha256="npz",
                    steps=[dict(loss=1., flips=0, margin_scale=1.) for _ in range(8)])
            pairs.append(pair)
    validate_pairs(pairs)
    assert not summarize(pairs)["performance_pass"]
    for p in pairs:
        p["w18"].update(peak_rss_bytes=70, wall_s=1.02)
    assert summarize(pairs)["performance_pass"] and summarize(pairs)["cycle_pass"]
    for p in pairs:
        p["w12"]["voting_s"] = 1.3
        p["w18"].update(peak_rss_bytes=90, wall_s=1.021)
    assert summarize(pairs)["performance_pass"] and not summarize(pairs)["cycle_pass"]
    with pytest.raises(ValueError, match="five pairs"):
        validate_pairs(pairs[:-1])
    pairs[-1]["w18"]["steps"][3]["flips"] = 1
    with pytest.raises(ValueError, match="trajectories"):
        validate_pairs(pairs)
