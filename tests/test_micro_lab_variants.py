"""Focused BiVote battery checks, without long experiment cells."""
import random

import pytest
import torch

from training.experiments import micro_lab as lab


class OneLayer(torch.nn.Module):
    def __init__(self, width=64, rows=2):
        super().__init__()
        self.linear = lab.QLinear(width, rows)

    def qlinears(self):
        return [self.linear]


def test_staggered_init_and_reset():
    model = OneLayer(256)
    tr = lab.BiVote(model, stagger=True)
    c = tr.evid[0]
    assert c.min() >= -32 and c.max() < 64
    assert c.unique().numel() > 50
    other = lab.BiVote(model, stagger=True, seed=123)
    assert torch.equal(c, other.evid[0])
    up = torch.ones_like(c, dtype=torch.bool)
    reset = tr._reset(0, c, up, ~up, 64)
    assert reset.min() > -64 and reset.max() <= 32
    assert reset.unique().numel() > 50
    assert not tr.thresholds


def test_servo_direction_and_state_size():
    tr = lab.BiVote(OneLayer(), servo=True)
    t = tr.thresholds[0]
    assert t.dtype == torch.float32 and t.numel() == 2
    tr.step_n = 1
    fraction = torch.tensor([[0.0], [0.1]])
    expected = 64 * ((fraction + 1/64) / (0.015 + 1/64)) ** 0.05
    tr._servo_update(0, fraction)
    torch.testing.assert_close(t, expected)
    assert t[0] < 64 < t[1]


def test_kawasaki_strict_condition_and_density():
    model = OneLayer(4, 4)
    tr = lab.BiVote(model, tau=50, gamma=1, eta0=0, eta_min=0, kawasaki=True)
    tr.state[0] = torch.tensor([[0., 1., 0., 1.],
                                [0., 1., 0., 1.],
                                [0., 0., 0., 0.],
                                [1., 1., 1., 1.]])
    tr.evid[0] = torch.tensor([[31, -30, 20, -20],
                               [30, -30, 20, -20],
                               [31, -30, 20, -20],
                               [31, -30, 20, -20]], dtype=torch.int16)
    before = tr.state[0].clone()
    model.linear.weight.grad = torch.zeros_like(model.linear.weight)
    tr.finish(model)
    assert torch.equal(tr.state[0].sum(1), before.sum(1))
    assert torch.equal(tr.state[0][0], torch.tensor([1., 0., 0., 1.]))
    assert torch.equal(tr.state[0][1:], before[1:])
    assert tr.swaps == 1 and tr.flips == 2
    assert tr.evid[0][0].tolist() == [32, -32, 20, -20]


@pytest.mark.parametrize("ortho,pwm", [(False, False), (True, False), (True, True)])
def test_two_step_flags_off_parity(ortho, pwm):
    torch.set_num_threads(1)
    def run(**flags):
        torch.manual_seed(1234)
        model = lab.Tiny(d=16, layers=1)
        tr = lab.BiVote(model, total_steps=2, ortho=ortho, pwm=pwm, **flags)
        rng = random.Random(555)
        for step in range(1, 3):
            x, y = lab.make_batch("add", rng, 8)
            tr.begin()
            torch.nn.functional.cross_entropy(
                model(x).reshape(-1, lab.VOCAB), y.reshape(-1)).backward()
            tr.finish(model, done=step/2)
        return ([p.detach().clone() for p in model.parameters()] +
                tr.state + tr.evid + tr.log_a + tr.beta + [tr.rng.get_state()],
                tr.flips, tr.eta_mult)
    a, *metrics_a = run()
    b, *metrics_b = run(stagger=False, servo=False, kawasaki=False)
    assert metrics_a == metrics_b
    assert all(torch.equal(x, y) for x, y in zip(a, b))
