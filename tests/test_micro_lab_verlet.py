"""Hand-computed dynamics and gradient-free step invariants (no benchmark)."""
import torch
import pytest
from torch.utils._python_dispatch import TorchDispatchMode
import torch._dynamo  # initialize before monkeypatching autograd entry points

from training.experiments import micro_lab as lab


def test_verlet_exact_signed_inertia_decay_and_reset():
    bits = torch.tensor([[False, True, False, True]])
    current = torch.tensor([[32, -32, 16, -16]], dtype=torch.int16)
    previous = torch.tensor([[16, -16, 32, -32]], dtype=torch.int16)
    impulse = torch.tensor([[1., -1., .25, -.25]])
    # gamma=.5: p' = .5*p + .25*(p-old) + impulse
    b, p, old, flipped = lab.Verlet.integrate(bits, current, previous, impulse, .5, 2)
    assert b.tolist() == [[True, False, False, True]]
    assert p.tolist() == [[16, -16, 8, -8]]
    assert old.tolist() == [[16, -16, 16, -16]]
    assert flipped.tolist() == [[True, True, False, False]]
    # No fresh impulse: the residual position and inertia survive.
    _, p2, _, _ = lab.Verlet.integrate(b, p, old, torch.zeros_like(impulse), .5, 2)
    assert p2.tolist() == [[8, -8, 2, -2]]


def test_verlet_local_pull_keeps_signed_connection_credit():
    model = lab.Tiny(d=4, layers=1)
    tr = lab.Verlet(model, gamma=1, tau=64, total_steps=10)
    layer = model.blocks[0].proj
    i = tr.index[layer]
    tr.current[i].zero_()
    tr.previous[i].zero_()
    tr.state[i].zero_()
    tr.step_n = 1
    x = torch.tensor([[[1., -1., 0., 0.]]])
    d = torch.tensor([[[1., -1., 0., 0.]]])
    tr._pull(layer, x, d)
    p = tr.current[i].clone()
    assert p[0, 0] > 0 and p[0, 1] < 0
    assert torch.equal(p[0], -p[1])
    assert not p[2:].any() and not p[:, 2:].any()
    tr._pull(layer, x, d)
    assert tr.current[i][0, 0] > p[0, 0]
    assert tr.current[i][0, 1] < p[0, 1]


@pytest.mark.parametrize("adamw", [False, True])
def test_verlet_step_has_no_gradient_path(monkeypatch, adamw):
    torch.manual_seed(1234)
    model = lab.Tiny(d=8, layers=1)
    tr = lab.Verlet(model, alpha_beta_adamw=adamw)
    x = torch.tensor([[57, 57, 43, 49, 61, 49, 48, 48]])
    y = torch.tensor([[-100, -100, -100, -100, 49, 48, 48, 10]])
    expected = torch.nn.functional.cross_entropy(model(x).reshape(-1, lab.VOCAB), y.reshape(-1))

    def forbidden(*args, **kwargs):
        pytest.fail("autograd or optimizer called")
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.autograd, "grad", forbidden)
    monkeypatch.setattr(torch.autograd, "backward", forbidden)
    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
    class NoGraph(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert not torch.is_grad_enabled()
            out = func(*args, **(kwargs or {}))
            for t in torch.utils._pytree.tree_leaves(out):
                if isinstance(t, torch.Tensor):
                    assert not t.requires_grad and t.grad_fn is None
            return out

    before = [p.clone() for p in tr.current]
    with NoGraph():
        actual = tr.step(x, y)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert any(not torch.equal(a, b) for a, b in zip(before, tr.current))
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    for i, layer in enumerate(tr.layers):
        assert tr.state[i].dtype == torch.bool
        assert tr.current[i].dtype == tr.previous[i].dtype == torch.int16
        torch.testing.assert_close(layer.weight,
                                   tr.alpha[i][:, None] * tr.state[i] + tr.beta[i][:, None])
