from training.experiments.readout_trial.audit import replay_seed, compare_saved
from training.experiments.readout_trial.trial import Config, run_seed


def test_targeted_replay_matches_saved_small_trial():
    cfg = Config(2,3,2,1,4)
    saved = run_seed(31000,cfg)
    audit = replay_seed(31000,cfg,include_delay=True)
    assert compare_saved(saved,audit) == []
    assert audit["arms"]["CMEM"]["positive_proposals"] == 960
    assert "survival" not in audit
    assert "accuracy" not in audit["arms"]["CMEM"]
    saved["arms"]["CMEM"]["fanout"]["rate"] = 1.0
    assert "CMEM fanout rate" in compare_saved(saved,audit)


def test_no_delay_does_not_run_delayed_recall_or_full_monotonicity():
    audit = replay_seed(31000,Config(2,3,2,1,4),include_delay=False)
    assert "contamination" not in audit
    assert "flat_monotonicity" not in audit
    assert audit["arms"]["FLAT"]["falls_before_delay"] == 24
