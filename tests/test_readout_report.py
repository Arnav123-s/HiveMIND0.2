from training.experiments.readout_trial.report import paired_ci, render
from training.experiments.readout_trial.trial import run_seed, Config
from training.experiments.readout_trial.runner import main
import json

def test_paired_ci_uses_seed_differences():
    assert paired_ci([.8,.4,.7],[.7,.3,.6]) == (.1,.1,.1)
    assert paired_ci([.8],[.7]) == (.1,None,None)

def test_report_includes_all_measurements():
    result = run_seed(1,Config(1,3,2,1,8))
    report = render({"mode":"smoke","seeds":[result]})
    for heading in ["Delayed held-out", "Monotonicity", "Survival", "Correlated", "Latent", "Contamination", "Composition", "Pre-screens", "paired 95%"]:
        assert heading in report

def test_runner_writes_json_and_markdown(tmp_path):
    main(["--smoke","--output",str(tmp_path)])
    data = json.loads((tmp_path/"results.json").read_text())
    assert data["mode"] == "smoke" and len(data["seeds"]) == 1
    assert (tmp_path/"report.md").is_file()


def test_report_separates_metric_headers_and_validates_fanout_counts():
    import pytest
    data = {"mode":"smoke","seeds":[run_seed(1,Config(1,3,2,1,8))]}
    report = render(data)
    assert "| Seed | FLAT accuracy | CMEM accuracy | CMEM-PAIRS accuracy |" in report
    assert "| Seed | FLAT affirmative falls | CMEM affirmative falls | CMEM-PAIRS affirmative falls |" in report
    assert "| Seed | FLAT composition accuracy | CMEM composition accuracy | CMEM-PAIRS composition accuracy |" in report
    assert "Pooled refused / attempted" in report
    assert "Single-input rival excess scores" in report
    assert "CMEM clean subtype recall" in report
    data["seeds"][0]["arms"]["CMEM"]["fanout"]["rate"] = 1.0
    with pytest.raises(ValueError, match="fanout"):
        render(data)


def test_report_preserves_raw_score_units_and_histograms():
    data = {"mode":"smoke","seeds":[run_seed(1,Config(1,3,2,1,4))]}
    row = data["seeds"][0]
    row["latent"]["CMEM"] = [0,0,53,53]
    report = render(data)
    assert "0: 2, 53: 2" in report
    assert "| CMEM | 4 | 0.00000 | 26.50000 | 26.50000 | 53.00000 | 53 |" in report
