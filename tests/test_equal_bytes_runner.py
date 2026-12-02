import json

import pytest

torch = pytest.importorskip("torch")
from training.experiments import run_binary as r


def test_linear_counts():
    for d, expected in [(768, 84934656), (1088, 170459136)]:
        assert 12 * 12 * d * d == expected


def test_same_initial_draw_and_no_master():
    torch.manual_seed(1234)
    a = r.Projection(8, 4, "bivote")
    torch.manual_seed(1234)
    b = r.Projection(8, 4, "ste")
    assert torch.equal(a.bits, (b.weight >= 0).to(torch.uint8))
    assert set(dict(a.named_parameters())) == {"alpha", "beta"}
    assert a.counter.dtype == torch.int8
    assert torch.allclose(a.alpha * a.bits + a.beta,
                          (2 * a.bits.float() - 1) * (2 / 8)**.5)
    a(torch.randn(2, 8)).sum().backward()
    a.update(torch.Generator().manual_seed(1))
    assert set(a.bits.unique().tolist()) <= {0, 1}


def test_no_padding_generation():
    class Echo(torch.nn.Module):
        def forward(self, x):
            assert not (x == 0).any()
            logits = torch.zeros(*x.shape, 256)
            logits[:, -1, 10] = 10
            return logits
    assert r.exact_match(Echo(), [(b"a", b"\n"), (b"bc", b"\n")], "cpu") == 1


def test_data_and_append(tmp_path):
    data = torch.arange(50, dtype=torch.uint8)
    a = r.byte_batch(data, torch.Generator().manual_seed(555), 4, 8, "cpu")
    b = r.byte_batch(data, torch.Generator().manual_seed(555), 4, 8, "cpu")
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert torch.equal(a[0][:, 1:], a[1][:, :-1])
    path = tmp_path / "results.jsonl"
    r.record(path, step=1)
    r.record(path, step=2)
    assert [json.loads(line)["step"] for line in path.read_text().splitlines()] == [1, 2]
