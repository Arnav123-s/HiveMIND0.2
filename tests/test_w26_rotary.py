"""Compare W26's actual Triton kernels to the W22 eager graph on CPU."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_rotary_interpreter():
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    # Triton must see the interpreter setting before its first import.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], cwd=ROOT, check=True,
                   env={**os.environ, "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "1"})


def exercise():
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(ROOT / "training" / "experiments"))
    import train
    from w26_rotary import rotary_qkv

    def identical(a, b):
        assert a.dtype == b.dtype == torch.float32
        assert a.stride() == b.stride()
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))

    torch.manual_seed(77)
    torch.use_deterministic_algorithms(True)
    for batch, tokens, heads, dim in ((2, 8, 4, 4), (2, 7, 3, 10), (2, 5, 12, 64)):
        x = torch.randn(batch, tokens, 3, heads, dim, requires_grad=True)
        cos, sin = train.rotary_tables(tokens, dim, x.device)
        q, k, v = (z.transpose(1, 2) for z in x.unbind(2))
        expected = train.apply_rotary(q, cos, sin), train.apply_rotary(k, cos, sin), v
        actual = rotary_qkv(x, cos, sin)
        assert actual[2].data_ptr() == v.data_ptr()
        for a, b in zip(actual, expected, strict=True):
            identical(a, b)

        def backward(grads):
            def result(outputs):
                return torch.autograd.grad(outputs, x, grads, retain_graph=True)[0]
            identical(result(actual), result(expected))

        backward(tuple(z.transpose(1, 2) for z in torch.randn_like(x).unbind(2)))
        backward((torch.randn(q.shape),
                  torch.randn(batch, tokens, heads, dim).transpose(1, 2),
                  torch.randn(batch, heads, tokens, 2 * dim)[..., ::2]))
        backward((torch.full_like(q, -0.), torch.zeros_like(k), torch.randn_like(v)))
        # Partial use of a single output can produce a zero-stride gradient.
        identical(torch.autograd.grad(actual[0].sum(), x, retain_graph=True)[0],
                  torch.autograd.grad(expected[0].sum(), x, retain_graph=True)[0])
        weight = torch.randn_like(v)
        def attention(outputs):
            y = F.scaled_dot_product_attention(*outputs, is_causal=True)
            return torch.autograd.grad(y, x, weight)[0]
        identical(attention(actual), attention(expected))

    with pytest.raises(ValueError, match="FP32"):
        rotary_qkv(x.half(), cos, sin)
    with pytest.raises(ValueError, match="FP32"):
        rotary_qkv(x, cos.requires_grad_(), sin)


if __name__ == "__main__":
    exercise()
