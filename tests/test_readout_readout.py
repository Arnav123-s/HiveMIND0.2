import pytest
from training.experiments.readout_trial.readout import Arm, score_excesses, Scores, predict

@pytest.mark.parametrize("arm,expected", [(Arm.FLAT, 7), (Arm.CMEM, 3), (Arm.PAIRS, 5)])
def test_signed_score(arm, expected):
    assert score_excesses(arm, [5,4,2], [2,2]) == expected

def test_pair_requires_distinct_words_and_empty_side():
    assert score_excesses(Arm.PAIRS, [5], []) == 5
    assert score_excesses(Arm.PAIRS, [], [4,3]) == -7

@pytest.mark.parametrize("arm", list(Arm))
def test_incremental_scorer_matches_batch(arm):
    state = Scores(arm)
    a, i = [], []
    for value, inhibitory in [(2,False),(5,False),(3,True),(4,False),(6,True)]:
        (i if inhibitory else a).append(value)
        state.add(value, inhibitory)
        assert state.score == score_excesses(arm,a,i)

def test_predict_full_signed_scores_and_ties():
    assert predict([-3,-2,-5]) == 1
    assert predict([1,1,0]) is None

def test_pairs_matches_explicit_enumeration():
    from itertools import combinations
    from random import Random
    rng = Random(32)
    for n in range(10):
        values = [rng.randrange(20) for _ in range(n)]
        expected = max([0,*values,*(sum(pair) for pair in combinations(values,2))])
        assert score_excesses(Arm.PAIRS,values) == expected
