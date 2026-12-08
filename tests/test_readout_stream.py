import numpy as np
from training.experiments.readout_trial.stream import Input, Switch, Stream


def test_exact_pattern_and_overrides():
    x = Input(1, frozenset({1, 2}), frozenset({3}))
    assert Switch((1, 2), (True, True)).fires(x)
    assert Switch((1, 3), (True, False)).fires(x)
    assert not Switch((1, 3), (True, True)).fires(x)


def test_bank_counts_match_explicit_inputs():
    s = Stream(4)
    switches = [Switch.single(i) for i in range(64)]
    assert np.array_equal(s.bank_counts(switches, s.bank[:15]),
                          [sum(w.fires(x) for w in switches) for x in s.bank[:15]])
    assert s.bank == Stream(4).bank
    assert s.bank != Stream(5).bank


def test_stream_pair_and_heldout():
    s = Stream(0)
    assert s.events(10) == Stream(0).events(10)
    assert len(s.events(10)[2]) == 10
    for label, subtype, x in s.heldout(3):
        assert all(x.value(w) for w in s.core(label, subtype))
    assert set(x.seed for _, _, x in s.heldout(3)).isdisjoint(x.seed for x in s.bank)

def test_bank_projection_exact_multiwire_and_duplicates_with_overrides():
    s = Stream(12)
    rows = (Input(1,frozenset({1,2}),frozenset({3})), Input(2,frozenset({3}),frozenset({1,2})))
    switches = [Switch((1,3),(True,False)),Switch.single(2),Switch.single(2),Switch.single(3)]
    assert s.bank_counts(switches,rows).tolist() == [3,1]
    assert s.bank_counts(switches[1:],rows).tolist() == [2,1]

def test_independent_projection_dimensions_and_reproducibility():
    s = Stream(123)
    a = list(s.independent_counts("test",513,3))
    b = list(Stream(123).independent_counts("test",513,3))
    assert [(x.shape,y.shape) for x,y in a] == [((512,1024),(512,3)),((1,1024),(1,3))]
    assert all(np.array_equal(x,z) and np.array_equal(y,w) for (x,y),(z,w) in zip(a,b))
