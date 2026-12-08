import math
from training.experiments.readout_trial.calibration import flat_threshold, bank_threshold, contaminate

def test_flat_tail_minimum():
    t = flat_threshold()
    assert t == 13
    tail = lambda x: sum(math.comb(64, k)*.05**k*.95**(64-k) for k in range(x, 65))
    assert tail(t) <= 5e-5 < tail(t-1)

def test_bank_max_floor():
    assert bank_threshold([0, 10]*512) == 11
    assert bank_threshold([0]*1023+[18]) == 18

def test_contamination_replaces_exactly_ten_without_mutation():
    import random
    bank = tuple(range(1024))
    result = contaminate(bank, [-1]*30, random.Random(0))
    assert len(result) == 1024 and result.count(-1) == 10
    assert bank[0] == 0
    assert result == contaminate(bank, [-1]*30, random.Random(0))
