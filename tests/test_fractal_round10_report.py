"""Verify the committed round-10 measurements, including actual byte artifacts."""
import json
from pathlib import Path

from training.fractal import round9, round10
from training.fractal.round10_stream import decode_stream, evaluate

REPORTS = Path(__file__).resolve().parents[1] / "training" / "reports"


def _saved():
    return json.loads((REPORTS / "fractal_round10.json").read_text())


def test_saved_report_reproducible_and_frontiers():
    report = _saved()
    data = report["measurement"]
    runs = report["reproducibility"]["runs"]
    assert report["reproducibility"]["all_non_runtime_equal"]
    assert len(runs) == 2 and all(r["sha256"] == round10.digest(data) for r in runs)
    assert data["base_commit"] == round10.BASE
    menus = data["streams"]["S1"]["menus"]
    old = menus["round9"]["indexed"]["frontier"]
    control = data["streams"]["S1_single_state_control"]["menus"]["augmented"]["indexed"]["frontier"]
    aug = menus["augmented"]["indexed"]["frontier"]
    assert old == control
    assert old["147"] == 2555 and old["160"] == 3340
    assert all(aug[k] <= old[k] for k in old)
    assert all(aug[str(s)] <= aug[str(s+1)] for s in range(160))
    assert menus["augmented"]["indexed"]["best"]["exact_pattern_scales"] == 156
    assert data["streams"]["S3"]["menus"]["augmented"]["indexed"]["best"]["exact_pattern_scales"] == 160
    for key in old:
        assert menus["augmented"]["physical"]["frontier"][key] == ((aug[key]+256+7)//8)*8
    for t in data["stage1_diagnostic"]["shuffle"]["tests"].values():
        assert len(t["null_gains_bits"]) == 999
        assert t["p_value"] == (1 + sum(g >= t["actual_gain_bits"] for g in t["null_gains_bits"]))/1000


def test_saved_actual_bytes_decode_and_account_every_bit():
    data = _saved()["measurement"]
    streams = round9.streams()
    for name, result in data["streams"].items():
        source = streams["S1" if name.endswith("_control") else name]
        for menu in ("round9", "augmented", "Frozen3", "Frozen24"):
            for framing in ("indexed", "physical"):
                best = result["menus"][menu][framing]["best"]
                wire = bytes.fromhex(best["accounting"]["hex"])
                parsed = decode_stream(wire, count=len(source), force_single=name.endswith("_control"))
                verified = evaluate(parsed, source)
                assert parsed.accounting == best["accounting"]
                assert verified["exact_pattern_scales"] == best["exact_pattern_scales"]
                assert verified["partial_by_scale"] == best["partial_by_scale"]
                assert verified["partial_credit"] == best["partial_credit"]
                assert sum(best["record_field_totals"].values()) == parsed.accounting["record_bits"]
                assert parsed.accounting[f"{framing}_bits"] <= round10.BUDGET
                assert len(wire)*8 == (parsed.accounting["record_bits"] + parsed.accounting["table_bits"]
                                        + parsed.accounting["frame_directory_bits"] + parsed.accounting["byte_padding_bits"])
                assert result["menus"][menu][framing]["frontier"][str(verified["exact_pattern_scales"])] <= parsed.accounting[f"{framing}_bits"]


def test_markdown_disclaimer_is_last_section():
    text = (REPORTS / "FRACTAL_ROUND10.md").read_text()
    assert text.rsplit("\n## ", 1)[-1].startswith("Disclaimer\n")
