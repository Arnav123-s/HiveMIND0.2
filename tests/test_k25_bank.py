import os

import numpy as np
import pytest
import torch

from training.experiments import train
from training.experiments.k25 import SEEDS, data, worker
from training.experiments.k25.bank import Bank, BankFull, keys
from training.experiments.k25.learner import MAX, make_vote, u64, update
from training.experiments.k25.retention import fill_to


@pytest.fixture(scope="module", autouse=True)
def serial():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


def test_twenty_books_all_addresses_and_payloads_survive():
    # 911 independent 512-byte rows per book, even larger than the 466292-byte
    # fixture. Deterministic regeneration after filling, no book ID in read/write.
    def stream():
        rng = np.random.default_rng(25020)
        for _ in range(20):
            for start in range(0, 911, 64):
                n = min(64, 911 - start)
                x = torch.from_numpy(rng.integers(256, size=(n, 512), dtype=np.int64))
                # Random -1/+1 gradients give known, nonconstant residuals.
                grad = rng.integers(2, size=(n, 512, 64), dtype=np.int8) * 2 - 1
                yield x, torch.from_numpy(grad.astype(np.float32))

    bank = Bank()
    assert bank.reserved_bytes == 234881032
    for x, grad in stream():
        bank.learn(x, grad)
    assert bank.size == 20 * 911 * 505
    checked = 0
    for x, grad in stream():
        memory = bank.read(x)
        assert memory[:, :7].count_nonzero() == 0
        assert torch.equal(memory[:, 7:], -.375 * grad[:, 7:])
        checked += len(x) * 505
    assert checked == bank.size
    assert checked * 64 == 588_870_400

    # Continue in the same real table, after verifying every original sign.
    fill_to(bank, bank.capacity - 1, np.random.default_rng(25021))
    assert bank.size == 10_485_759
    new = torch.zeros((2, 8), dtype=torch.long)
    new[1, 0] = 1
    assert not bank.read(new).any()
    before = worker.digest(bank.rows, bank.index, bank.size)
    with pytest.raises(BankFull):
        bank.learn(new, torch.ones(2, 8, 64))
    v = make_vote(4101, "T")
    v.model.bank = bank
    old_weights = v.model.tok.weight.detach().clone()
    update(v, torch.nn.functional.pad(new, (0, 1)))
    assert v.step_n == v.opt.clock == 1 and v.targets == 16
    assert not torch.equal(v.model.tok.weight, old_weights)
    assert worker.digest(bank.rows, bank.index, bank.size) == before

    # One hundred hits and two conflicting occurrences of the same new key
    # consume exactly one row. The earlier (negative gradient) occurrence wins.
    existing = bank.live[:100, 0].copy().view(np.uint8).reshape(100, 8)
    x = torch.cat([torch.from_numpy(existing).long(), new[[0, 0]]])
    g = torch.ones(len(x), 8, 64)
    g[-2].neg_()
    bank.learn(x, g)
    assert bank.size == bank.capacity == 10_485_760
    assert bank.live[-1].tolist() == [0, MAX]
    assert torch.all(bank.read(new[:1])[:, 7] == .375)
    bank.learn(x, -g)  # a full table still accepts an all-hit batch
    with pytest.raises(BankFull):
        bank.learn(new[1:], g[:1])
    assert bank.live[-1].tolist() == [0, MAX] and not bank.read(new[1:]).any()
    assert bank.size == bank.capacity


def test_exact_key_collision_zero_duplicate_capacity_and_no_eviction():
    # Force linear probes with ten distinct addresses in a 16-slot table.
    bank = Bank(4)
    x = torch.zeros((10, 8), dtype=torch.long)
    x[:, 0] = torch.arange(10)
    g = torch.ones(10, 8, 64)
    g[range(10), 7, range(10)] = -1
    bank.learn(x, g)
    assert np.array_equal(keys(x), np.arange(10))
    assert np.count_nonzero(bank.index) == bank.size == 10
    assert torch.equal(bank.read(x)[:, -1], -.375 * g[:, -1])
    assert bank.index[0] == 1 and bank.live[0, 0] == 0
    with pytest.raises(ValueError, match="capacity"):
        bank.learn(x[:1] + 1, -g[:1])
    assert torch.equal(bank.read(x)[:, -1], -.375 * g[:, -1])
    bank.clear()
    assert bank.size == bank.read(x).count_nonzero() == 0
    bank.learn(x[:1].expand(2, -1), g[:2])
    bank.learn(x[:1], -g[:1])
    assert bank.size == 1
    assert torch.equal(bank.read(x[:1])[:, -1], -.375 * g[:1, -1])
    assert not bank.read(x[1:]).any()


def test_frozen_random_first_sight():
    v = make_vote(4101, "F")
    bank = v.model.bank
    rows = torch.zeros(2, 9, dtype=torch.long)
    rows[1, 0] = 1
    x = rows[:, :-1]
    assert bank.reserved_bytes == 234881032 and not bank.read(x).any()
    update(v, rows)
    # First SplitMix64 output at each of seeds 0 and 1, little-endian bits.
    codes = np.array([0xe220a8397b1dcdaf, 0x910a2dec89025cc1], dtype=np.uint64)
    signs = np.unpackbits(codes.view(np.uint8), bitorder="little").reshape(2, 64)
    assert np.array_equal(bank.live[:, 1], codes)
    assert np.array_equal(bank.read(x)[:, -1].numpy(), .75 * signs - .375)
    assert not bank.read(x)[:, :7].any()
    update(v, rows.flip(0))
    assert bank.size == 2 and np.array_equal(bank.live[:, 1], codes)
    update(v, rows + 1)
    assert bank.size == 4 and np.array_equal(bank.live[:2, 1], codes)


def test_shared_suffix_different_long_keys_and_shuffle():
    bank = Bank(10)
    x = torch.arange(128).view(-1, 1).expand(-1, 8).clone()
    x[:, -2:] = 42
    g = torch.randn(128, 8, 64)
    bank.learn(x, g)
    before = bank.live.copy()
    assert bank.shuffle(7) >= .95
    assert np.array_equal(bank.live[:, 0], before[:, 0])
    assert np.array_equal(np.sort(bank.live[:, 1]), np.sort(before[:, 1]))
    assert bank.read(x).count_nonzero() == 128 * 64


def test_causal_live_memory_pure_and_no_row_carry():
    v = make_vote(4101, "T")
    rows = torch.randint(256, (2, 513))
    update(v, rows)
    model, x = v.model.eval(), rows[:, :-1]
    with torch.no_grad():
        before = worker.state(v)
        logits = model(x)
        assert logits.shape == (2, 512, 256) and logits.dtype == torch.float32
        for end in (1, 7, 8, 31, 255, 511):
            altered = x.clone()
            altered[0, end:] ^= 255
            altered[1] ^= 255
            assert torch.equal(logits[0, :end], model(altered)[0, :end])
            assert torch.equal(model.bank.read(x)[:, :end], model.bank.read(x[:, :end]))
        assert not model.bank.read(x[:, :7]).any()
        assert worker.state(v) == before


def test_empty_bank_parity_and_retrieval_changes_training():
    rows = torch.randint(256, (2, 513))
    stock, keyed = [make_vote(4101, c) for c in "ST"]
    assert update(stock, rows) == update(keyed, rows)
    assert worker.state(stock, common=True) == worker.state(keyed, common=True)
    x = rows[:, :-1]
    seen = []
    hook = keyed.model.blocks[-1].register_forward_pre_hook(
        lambda module, args: seen.append(args[0].detach().clone()))
    with torch.no_grad():
        keyed.model(x)
    assert update(keyed, rows) != update(stock, rows)
    hook.remove()
    assert torch.equal(seen[0], seen[1])
    assert not torch.equal(stock.layers[0].weight.grad, keyed.layers[0].weight.grad)
    assert any(not torch.equal(l, r) for l, r in zip(stock.bits, keyed.bits))
    assert any(not torch.equal(l, r) for l, r in zip(stock.evid, keyed.evid))


def test_stock_matches_w13_including_switches_and_adam_moments():
    v = make_vote(4101, "S")
    torch.manual_seed(4101)
    ref = train.BiVote(train.Tiny(3, 64, heads=4), fast=True, seed=4101)
    for tick in range(8):
        rows = torch.randint(256, (2, 513))
        loss, _, ref.margin_scale = train.chunked_margin_gated_loss(
            ref.model, rows[:, :-1], rows[:, 1:])
        ref.step(loss, tick / 416)
        assert update(v, rows) == loss.item()
        for attr in ("bits", "evid", "alpha", "beta"):
            assert all(torch.equal(x, y) for x, y in zip(getattr(v, attr), getattr(ref, attr)))
        assert worker.digest(v.model.state_dict()) == worker.digest(ref.model.state_dict())
        for a, b in zip(v.opt.state.values(), ref.opt.state.values()):
            assert all(torch.equal(a[k], b[k]) for k in ("exp_avg", "exp_avg_sq"))
        assert v.opt.clock == ref.step_n


@pytest.mark.parametrize("tick", [2**24 - 1, 2**24, 2**32, 2**63, MAX - 1])
def test_exact_integer_clocks(tick):
    v = make_vote(4101, "T")
    v.step_n = v.opt.clock = u64(tick)
    update(v, torch.randint(256, (2, 513)))
    assert all(isinstance(i, np.uint64) for i in
               (v.step_n, v.opt.clock, v.targets, v.flips, v.model.bank.size))
    assert int(v.opt.clock) == int(v.step_n) == tick + 1
    assert all(e.dtype == torch.int64 for e in v.evid)


@pytest.mark.parametrize("field", ["step_n", "targets", "flips"])
def test_clock_refusal_before_mutation(field):
    v = make_vote(4101, "T")
    setattr(v, field, u64(MAX))
    if field == "step_n":
        v.opt.clock = v.step_n
    rows = torch.randint(256, (2, 513))
    before = worker.state(v)
    with pytest.raises(OverflowError):
        update(v, rows)
    assert before == worker.state(v)


def test_zero_pre_seam_divergence_all_256_updates():
    if not os.environ.get("K13_ARCHIVE"):
        pytest.skip("full preflight requires the pinned archive")
    a, b = data.load_books(os.environ["K13_ARCHIVE"])
    traces, first_b, seam = {}, {}, {}
    seed = SEEDS[0]
    for arm in "TRHF":
        v = make_vote(seed, arm)
        traces[arm] = [(update(v, rows), worker.state(v)) for rows in data.batches(a, 0, 256)]
        seam[arm] = worker.seam(v, arm, seed)
        assert seam[arm]["seam"] == traces[arm][-1][1]
        update(v, next(data.batches(b, 0, 1)))
        first_b[arm] = worker.state(v, common=True)
        if arm == "F":
            assert seam[arm]["seam"] == seam[arm]["after"]
            assert seam[arm]["seam_keys"] == seam["T"]["seam_keys"]
            assert seam[arm]["remaining"] == seam["T"]["entries"] == 156_994
            assert seam[arm]["common"] != seam["T"]["common"]
            assert worker.digest(v.model.bank.live[:156_994]) == seam[arm]["retained_hash"]
    assert len(traces["T"]) == 256 and traces["T"] == traces["R"] == traces["H"]
    assert seam["R"]["remaining"] == 0 < seam["T"]["remaining"] == seam["H"]["remaining"]
    assert len(set(first_b.values())) == 4
