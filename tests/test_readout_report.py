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
