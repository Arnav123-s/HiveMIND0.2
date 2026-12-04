"""RGB dose controller: frozen carry semantics, paired arms and diagnostics."""
import random

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize('a,b,bucket', [
    (0, 0, 0), (123, 456, 0), (9, 1, 1), (99, 1, 1),
    (999, 1, 2), (9999, 1, 2), (99999, 1, 3),
    (90909, 10101, 2), (19, 1, 1), (500, 500, 1),
])
def test_carry_buckets(a, b, bucket):
    assert lab.carry_bucket(a, b) == bucket
    assert lab.carry_bucket(b, a) == bucket


def test_batch_pairing_and_mask():
    plain_rng = random.Random(42)
    context_rng = random.Random(42)
    examples = random.Random(42)
    x, y = lab.make_batch('add', plain_rng, 32)
    cx, cy = lab.make_batch('add', context_rng, 32, rgb_context=True)
    assert torch.equal(cx[:, 1:], x)
    assert torch.equal(cy[:, 1:], y)
    assert (cy[:, 0] == -100).all()
    assert plain_rng.getstate() == context_rng.getstate()
    assert cx[:, 0].tolist() == [lab.RGB_BUCKET_TOKENS[lab.prompt_bucket(lab.gen_example('add', examples)[0])]
                                 for _ in range(32)]


def test_controller_and_block_actuator():
    torch.manual_seed(2)
    model = lab.Tiny()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    ids = torch.tensor(lab.RGB_BUCKET_TOKENS)
    x = torch.stack([ids, torch.full_like(ids, ord('9'))], dim=1)
    logits = model(x)
    model.enable_rgb_dose('dose')
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert torch.equal(model.doses(model.tok(ids)), torch.ones(4, 4))
    assert torch.equal(logits, model(x))
    # Controller is a pre-attention token read, unaffected by other tokens.
    with torch.no_grad():
        model.dose_head.weight.normal_(std=.02)
        model.dose_head.bias.copy_(torch.tensor([-2., 2., 0., 0.]))
    seen = []
    handle = model.dose_head.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
    model(x)
    model(torch.stack([ids, torch.full_like(ids, ord('1'))], dim=1))
    handle.remove()
    assert torch.equal(seen[0], model.tok(ids))
    assert torch.equal(seen[0], seen[1])
    table = model.doses(seen[0])
    assert (table >= .5).all() and (table <= 1.5).all()
    assert (table[:, 0] == .5).all() and (table[:, 1] == 1.5).all()
    block = model.blocks[0]
    inp = torch.randn(2, 3, 64)
    gains = torch.tensor([[.5, 1., 1.25, 1.5], [1.5, 1., .5, 1.25]])
    expected = inp + (block(inp) - inp) * gains.repeat_interleave(16, dim=-1)[:, None]
    torch.testing.assert_close(block(inp, doses=gains), expected, atol=1e-6, rtol=1e-5)
    model.rgb_dose_mode = 'constant'
    table = model.doses(model.tok(ids))
    assert torch.equal(table, table[0].expand_as(table))


def test_run_pairing_and_probe(monkeypatch):
    snapshots, batches, exams, overrides = [], [], [], []
    make_batch, exact_match, original = lab.make_batch, lab.exact_match, lab.BiVote

    class Capture(original):
        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            snapshots.append((tuple(p.detach().numpy().tobytes() for n, p in model.named_parameters()
                                    if not n.startswith('dose_head.')),
                              tuple(p.numpy().tobytes() for p in self.state + self.evid),
                              self.rng.get_state().numpy().tobytes(), torch.get_rng_state().numpy().tobytes()))

    def capture_batch(task, rng, bs, **kwargs):
        original_x, original_y = make_batch(task, rng, bs, **kwargs)
        x, y = original_x, original_y
        if kwargs.get('rgb_context'):
            x, y = x[:, 1:], y[:, 1:]
        batches.append((x.numpy().tobytes(), y.numpy().tobytes()))
        return original_x, original_y

    def capture_exam(model, held, **kwargs):
        exams.append(tuple(held))
        if kwargs.get('dose_override') is not None:
            overrides.append(kwargs['dose_override'].clone())
        return exact_match(model, held, **kwargs)

    monkeypatch.setattr(lab, 'BiVote', Capture)
    monkeypatch.setattr(lab, 'make_batch', capture_batch)
    monkeypatch.setattr(lab, 'exact_match', capture_exam)
    reference = None
    for mode in lab.RGB_DOSE_MODES:
        batches.clear(); exams.clear()
        result = lab.run_cell('add', 'bin-muonbivote', 2, bs=4, held_n=16, seed=0,
                              rgb_dose=True, rgb_dose_mode=mode)
        paired = (snapshots[-1], batches.copy(), exams[0])
        if reference is None:
            reference = paired
        assert paired == reference
        assert all(exam == exams[0] for exam in exams)
        assert sum(result['bucket_counts']) == 16
        assert result['exact_match_by_bucket'][3] is None
        assert result['total_flips'] == result['total_flip_count']
        assert abs(sum(f * (em or 0) for f, em in zip(result['bucket_frequencies'], result['exact_match_by_bucket']))
                   - result['exact_match']) <= .00005
        if mode in ('dose', 'constant'):
            table = torch.tensor(result['dose_table'])
            assert table.shape == (4, 4)
            assert (table != 1).any()
        else:
            assert 'dose_table' not in result
            assert result['dose_variance_across_buckets'] == 0
        if mode == 'dose':
            expected = (table * torch.tensor(result['bucket_frequencies'])[:, None]).sum(0)
            assert torch.equal(overrides[-1], expected)
            assert 'eval_swap_em' in result
        else:
            assert 'eval_swap_em' not in result
        if mode == 'constant':
            assert result['dose_variance_across_buckets'] == 0
            assert torch.equal(table, table[0].expand_as(table))


def test_flag_off_digest():
    kwargs = dict(task='add', trainer_name='bin-muonbivote', steps=8, dim=16,
                  bs=8, gamma=.98, seed=101, held_n=8, eval_every=4, state_digest=True)
    base = lab.run_cell(**kwargs)
    disabled = lab.run_cell(**kwargs, rgb_dose=False, rgb_dose_mode='dose')
    assert base['state_digest'] == disabled['state_digest']
    assert 'rgb_dose' not in disabled


@pytest.mark.parametrize('options', [dict(task='logic'), dict(trainer_name='ste'), dict(dim=16), dict(rgb_dose_mode='bad')])
def test_invalid_rgb_options(options):
    kwargs = dict(task='add', trainer_name='bin-muonbivote', steps=1, rgb_dose=True, rgb_dose_mode='dose')
    with pytest.raises(ValueError, match='rgb_dose'):
        lab.run_cell(**(kwargs | options))
