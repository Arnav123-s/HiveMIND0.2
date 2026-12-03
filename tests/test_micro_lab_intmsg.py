"""Exact integer credit and Route A checks; no benchmark cells."""
import random

import torch

from training.experiments import micro_lab as lab


def test_hand_computed_messages_and_votes():
    message = torch.tensor([[2, -1], [-3, 1]], dtype=torch.int8)
    bits = torch.tensor([[1, 0, 1], [1, 1, 0]], dtype=torch.uint8)
    activation = torch.tensor([[1, 0, -1], [1, 1, 0]], dtype=torch.int8)
    # m @ B = [[1,-1,2],[-2,1,-3]].
    assert lab._intmsg_upstream(message, bits).tolist() == [[1, -1, 2], [-2, 1, -3]]
    # m.T @ x = [[-1,-3,-2],[0,1,1]]; row maxima 3 and 1;
    # nearest integer of 8*credit/peak gives [-3,-8,-5] and [0,8,8].
    assert lab._intmsg_votes(message, activation).tolist() == [[-3, -8, -5], [0, 8, 8]]


def test_counter_decay_threshold_and_reset():
    bits = torch.tensor([[0, 1]], dtype=torch.uint8)
    counter = torch.tensor([[50, -50]], dtype=torch.int8)
    rng = torch.Generator().manual_seed(7)
    # Exact 0.98 decay: +/-50 -> +/-49; votes +/-8 -> +/-57.
    assert lab._intmsg_counter(bits, counter, torch.tensor([[8, -8]]),
                               9800, 64, rng) == 0
    assert counter.tolist() == [[57, -57]]
    # +/-57 decays to +/-55 or +/-56; another 8 may or may not reach 64.
    # Any remaining opposing bit crosses on the following step.
    n = lab._intmsg_counter(bits, counter, torch.tensor([[8, -8]]),
                            9800, 64, rng)
    # A zero vote on already-flipped bits would decay their reset; isolate
    # the pending counters and verify their actual flip reset separately.
    for j, bit in enumerate(bits[0].tolist()):
        if bit == (1 if j == 0 else 0):
            assert counter[0, j] == (32 if j == 0 else -32)
        else:
            assert abs(counter[0, j]) == 63
    pending = (bits == torch.tensor([[0, 1]]))
    vote = torch.tensor([[8, -8]]) * pending
    assert lab._intmsg_counter(bits, counter, vote, 9800, 64, rng) == 2 - n
    assert bits.tolist() == [[1, 0]]
    assert torch.all(counter.abs() >= 31) and torch.all(counter.abs() <= 32)
    # With no leak, sustained votes reach threshold exactly on step eight.
    bits.zero_()
    counter.zero_()
    for step in range(8):
        n = lab._intmsg_counter(bits, counter, torch.tensor([[8, -8]]),
                                10000, 64, rng)
        assert n == (1 if step == 7 else 0)
    assert bits.tolist() == [[1, 0]]
    assert counter.tolist() == [[32, -64]]


def test_intmsg_route_a_and_single_step():
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    model = lab.Tiny(d=16, layers=1)
    tr = lab.IntMsg(model)
    x, y = lab.make_batch("add", random.Random(555), 4)
    tr.begin()
    logits = model(x)
    torch.nn.functional.cross_entropy(logits.reshape(-1, lab.VOCAB), y.reshape(-1)).backward()
    assert all(m.weight.grad is None for m in tr.layers)
    assert all(a.grad is not None and b.grad is not None for a, b in zip(tr.alpha, tr.beta))
    before = [c.clone() for c in tr.evid]
    tr.messages(logits.detach().argmax(dim=-1), y)
    assert not tr._inputs and not tr._attention
    assert any(not torch.equal(a, b) for a, b in zip(before, tr.evid))
    tr.finish(model)
    for i, m in enumerate(tr.layers):
        torch.testing.assert_close(m.weight, tr.alpha[i][:, None] * tr.state[i] + tr.beta[i][:, None])
        assert tr.state[i].element_size() == tr.evid[i].element_size() == 1


def test_row_gradients_match_dense_reference():
    torch.manual_seed(5)
    x = torch.randn(2, 3, requires_grad=True)
    bits = torch.tensor([[1, 0, 1], [0, 1, 1]], dtype=torch.uint8)
    a = torch.randn(2, requires_grad=True)
    b = torch.randn(2, requires_grad=True)
    w = (a[:, None] * bits + b[:, None]).detach()
    dy = torch.randn(2, 2)
    out = lab._IntMsgLinear.apply(x, w, bits, a, b)
    actual = torch.autograd.grad(out, (x, a, b), dy)
    ref = torch.nn.functional.linear(x, a[:, None] * bits + b[:, None])
    expected = torch.autograd.grad(ref, (x, a, b), dy)
    for aa, ee in zip(actual, expected):
        torch.testing.assert_close(aa, ee)


def test_persistent_connection_storage():
    def bytes_per_weight(tr):
        # _inst_bits aliases state, so count distinct tensor storages.
        tables = ([m.weight for m in tr.layers] + tr.state + tr.evid
                  + tr._inst_bits + tr._seen + tr._bseen)
        unique = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
                  for t in tables}
        return sum(unique.values()) / sum(m.weight.numel() for m in tr.layers)

    ship = lab.BiVote(lab.Tiny(d=16, layers=1), ortho=True, alpha_beta_adamw=True)
    new = lab.IntMsg(lab.Tiny(d=16, layers=1))
    assert bytes_per_weight(ship) == 12
    assert bytes_per_weight(new) == 6


def test_v2_credit_propagates_signed_effective_weights():
    # Exercise the actual credit call path with live Route A parameters.
    # Both fractional weights transmit credit, with opposite signs; then
    # change beta to show the sign follows the learned shift, not the bit.
    model = lab.Tiny(d=16, layers=1)
    tr = lab.IntMsg(model, signed_upstream=True, gamma=1)
    i = 0
    layer = tr.layers[i]
    with torch.no_grad():
        tr.state[i].zero_()
        tr.state[i][0, 1] = 1
        tr.alpha[i].fill_(0.5)
        tr.beta[i].fill_(-0.25)
        tr.evid[i].zero_()
        message = torch.zeros((1, layer.weight.shape[0]), dtype=torch.int32)
        message[0, 0] = 1
        activation = torch.zeros((1, layer.weight.shape[1]), dtype=torch.int8)
        tr._inputs[i] = activation
        upstream = tr._credit(layer, message)
        assert upstream.dtype == torch.int32
        assert upstream[0, :2].tolist() == [-1, 1]
        assert tr.flips == 0
        tr.beta[i].fill_(-0.75)
        tr._inputs[i] = activation
        assert tr._credit(layer, message)[0, :2].tolist() == [-1, -1]
        # v1 retains the original unsigned message path.
        tr.signed_upstream = False
        tr._inputs[i] = activation
        assert tr._credit(layer, message)[0, :2].tolist() == [0, 1]


def test_v2_fixed_point_dot_cancellation_and_clipping():
    bits = torch.tensor([[0, 1], [1, 0]], dtype=torch.uint8)
    alpha = torch.tensor([2.0, 2.0])
    beta = torch.tensor([-1.0, -1.0])
    message = torch.tensor([[3, 3], [3, -3], [-3, 3]], dtype=torch.int32)
    assert lab._intmsg_signed_upstream(message, bits, alpha, beta).tolist() == [
        [0, 0], [-3, 3], [3, -3]]
