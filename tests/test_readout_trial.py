from training.experiments.readout_trial.trial import survival, correlated, composition, recurrence, run_seed, Config
from training.experiments.readout_trial.stream import Stream
from training.experiments.readout_trial.readout import Arm

def test_survival_exact_paired_initial_lead():
    result = survival(Stream(1), 12)
    assert set(result) == {a.value for a in Arm}
    assert all(r["initial_lead"] == 4 and r["words"] == 12 for r in result.values())

def test_correlated_latent_is_all_or_nothing():
    result = correlated(Stream(2), 100, 30, latent=True)
    assert set(result[Arm.CMEM.value]) <= {0,2,53}
    assert len(result[Arm.FLAT.value]) == 30

def test_composition_and_recurrence():
    assert set(composition(Stream(3), 3)) == {a.value for a in Arm}
    r = recurrence(Stream(3), (1,32,33))
    for arm in (Arm.CMEM,Arm.PAIRS):
        assert r["1"][arm.value]["rate"] == r["32"][arm.value]["rate"] == 1
        assert r["33"][arm.value]["rate"] == 0
    assert r["1"][Arm.FLAT.value]["rate"] == 0

def test_smoke_seed_is_paired_and_complete():
    cfg = Config(updates=2, survival_words=8, correlated_words=3, heldout_per_subtype=2, cue_probes=12)
    result = run_seed(123,cfg)
    assert result == run_seed(123,cfg)
    assert set(result["arms"]) == {a.value for a in Arm}
    assert result["arms"]["CMEM"]["monotonicity"]["falls"] == 0
    assert "contaminated" in result["contamination"]


def test_default_seed_composition_does_not_depend_on_smoke_size():
    for seed in range(31000,31010):
        expected = {Arm.FLAT.value:1.0,Arm.CMEM.value:0.0,Arm.PAIRS.value:1.0}
        assert composition(Stream(seed),4) == composition(Stream(seed),24) == expected


def test_falls_before_delay_are_retained_and_not_reset():
    row = run_seed(31000,Config(2,2,2,1,4))
    for arm in Arm:
        mon = row["arms"][arm.value]["monotonicity"]
        assert mon["falls"] == mon["falls_before_delay"] + mon["falls_during_delay"]
    assert row["arms"]["FLAT"]["monotonicity"]["falls_before_delay"] == 24
