"""Native ternary state, vote dynamics, actual byte totals, paired gate."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
EXP = Path(__file__).resolve().parent.parent / "training" / "experiments"
sys.path.insert(0, str(EXP))
import train as CH
import run_fair_race as race


def test_ternary_packed_encoding_all_valid_values():
    trit = torch.arange(-1, 2, dtype=torch.int8).repeat_interleave(63)
    count = torch.arange(-31, 32, dtype=torch.int8).repeat(3)
    packed = CH.Layered._encode(trit, count)
    assert packed.dtype == torch.uint8
    assert packed.unique().numel() == 189
    assert all(torch.equal(x, y) for x, y in zip((trit, count), CH.Layered._decode(packed)))


def test_adjacent_transitions_and_reset():
    class One(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q = CH.QLinear(6, 1)

        def qlinears(self):
            return [self.q]

    m = One()
    tr = CH.Layered(m, lr=0, votes=32, comps=2)
    before = torch.tensor([[-1, 0, 1, 1, 0, -1]], dtype=torch.int8)
    tr.packed[0] = tr._encode(before, torch.tensor([[31, 31, 31, -31, -31, -31]], dtype=torch.int8))
    tr.install()
    m.q.weight.grad = torch.tensor([[-1., -1., -1., 1., 1., 1.]])
    tr.finish()
    after, count = tr._decode(tr.packed[0])
    assert after.tolist() == [[0, 1, 1, 0, -1, -1]]
    assert count.count_nonzero().item() == 0
    assert tr.flips == 4
    assert (after - before).abs().max() == 1


def test_ternary_stays_on_grid_and_clears_per_step_grad():
    torch.manual_seed(41)
    m = CH.Tiny(layers=1, dim=16)
    tr = CH.Layered(m, votes=2)
    for _ in range(8):
        x = torch.randint(0, 256, (2, 9))
        loss = CH.chunked_ce_loss(m, x[:, :-1], x[:, 1:])
        grad = torch.autograd.grad(loss, tr.layers[0].weight, retain_graph=True)[0]
        tr.layers[0].weight.grad = torch.full_like(grad, 12345)
        tr.step(loss)
        assert torch.equal(tr.layers[0].weight.grad, grad)
        for q, p, s in zip(tr.layers, tr.packed, tr.log_s):
            t, c = tr._decode(p)
            assert set(t.unique().tolist()) <= {-1, 0, 1}
            assert int(c.abs().max()) < 2
            assert torch.equal(q.weight, t * s.exp()[:, None])
    assert tr.flips > 0


@pytest.mark.parametrize("arm", ["layered", "bivote"])
def test_byte_inventory_hand_count(arm):
    m = CH.Tiny(layers=1, dim=16)
    tr = CH.Layered(m) if arm == "layered" else CH.BiVote(m)
    x = torch.randint(0, 256, (1, 5))
    tr.step(CH.chunked_ce_loss(m, x[:, :-1], x[:, 1:]))
    # 12*d^2 projection entries, 9*d rows, 256*d embedding and
    # 3 LayerNorms * 2*d. Seven shared Adam parameters.
    n, rows, shared = 3072, 144, 4192
    if arm == "layered":
        native = n + 4 * rows
        opt = 8 * (shared + rows) + 4 * 11  # 7 shared + 4 scale tensors
        rng = 0
    else:
        native = 2 * n + 12 * rows
        opt = 8 * (shared + 2 * rows) + 4 * 15
        rng = tr.rng.get_state().numel() * tr.rng.get_state().element_size()
    out = CH.trainer_state_inventory(m, tr)
    assert out["trainer_state_bytes"] == native + 4 * shared + opt + rng
    assert out["dense_projection_mirror_bytes"] == 4 * n
    assert out["trainer_plus_mirror_bytes"] == out["trainer_state_bytes"] + 4 * n


def test_smoke_gate_rejects_bad_or_nonlearning_pair():
    b = {"held_bpb0": 8., "held_bpb": 3.}
    assert race.smoke_gate([b, {"held_bpb0": 8., "held_bpb": 3.34}]) == pytest.approx(.34)
    with pytest.raises(ValueError, match="BPB gap"):
        race.smoke_gate([b, {"held_bpb0": 8., "held_bpb": 3.36}])
    with pytest.raises(ValueError, match="improve"):
        race.smoke_gate([b, {"held_bpb0": 3., "held_bpb": 3.}])


@pytest.mark.parametrize("arm", ["layered", "bivote"])
def test_runner_record_and_checkpoint_on_tiny_fixture(tmp_path, arm):
    import subprocess

    data = tmp_path / "bytes.u8"
    data.write_bytes(b"the cell divides and learns bits\n" * 80_000)
    out = tmp_path / "out"
    cmd = [sys.executable, str(EXP / "run_binary_chassis.py"), "--arm", arm,
           "--steps", "3", "--dim", "16", "--layers", "1", "--ctx", "8",
           "--batch", "2", "--data-file", str(data), "--out", str(out),
           "--race-record"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    row = json.loads(p.stdout.split("RESULT ", 1)[1])
    assert row["status"] == "DONE", row
    assert row["steps"] == 3 and row["targets"] == 48
    assert row["held_scored"] == 256 * 8
    assert row["trainer_state_bytes"] == sum(row["state_bytes_breakdown"].values())
    assert row["data_sha256"] == race.sha(data)
    assert row["held_bpb0"] > 0 and row["held_bpb"] > 0
    ck = torch.load(row["checkpoint"], map_location="cpu", weights_only=True)
    assert ck["steps"] == 3 and ck["arm"] == arm
    m = CH.Tiny(layers=1, dim=16)
    m.load_state_dict(ck["model"])
    for i, q in enumerate(m.qlinears()):
        if arm == "layered":
            t, c = CH.Layered._decode(ck["native"]["packed_trits_and_evidence"][i])
            w = t * ck["native"]["log_s"][i].exp()[:, None]
            assert set(t.unique().tolist()) <= {-1, 0, 1}
        else:
            n = ck["native"]
            w = n["bits"][i] * n["alpha"][i][:, None] + n["beta"][i][:, None]
        assert torch.equal(q.weight, w)


def test_full_pair_requires_smoke(tmp_path):
    import subprocess

    data = tmp_path / "bytes.u8"
    data.write_bytes(b"x" * 2_010_000)
    p = subprocess.run([sys.executable, str(EXP / "run_fair_race.py"),
                        "--seed", "4101", "--data-file", str(data),
                        "--out", str(tmp_path / "out")],
                       capture_output=True, text=True, timeout=10)
    assert p.returncode == 2 and "full race blocked" in p.stderr
    assert not (tmp_path / "out").exists()


def test_packed_votes_match_unpacked_micro_lab_with_fresh_grads():
    import copy
    import micro_lab as ML

    torch.manual_seed(4101)
    m = CH.Tiny(layers=1, dim=16)
    ref_model = copy.deepcopy(m)
    tr = CH.Layered(m, votes=4)
    ref = ML.Vote(ref_model, "ternary", votes=4)
    for _ in range(12):
        x = torch.randint(0, 256, (2, 9))
        tr.step(CH.chunked_ce_loss(m, x[:, :-1], x[:, 1:]))
        ref.begin()
        ref_model.zero_grad(set_to_none=True)
        CH.chunked_ce_loss(ref_model, x[:, :-1], x[:, 1:]).backward()
        ref.finish(ref_model)
        for p, t, c, s, rs in zip(tr.packed, ref.state, ref.count, tr.log_s, ref.log_s):
            dt, dc = tr._decode(p)
            assert torch.equal(dt, t)
            assert torch.equal(dc, c)
            assert torch.equal(s, rs)
        assert tr.flips == ref.flips
        for p, r in zip(m.parameters(), ref_model.parameters()):
            assert torch.equal(p, r)
    assert tr.flips > 0
