"""Human-readable single-look report; all source records remain in results.json."""
from .decision import metrics
from .protocol import ARMS, RETENTION_ENDPOINTS, WIDTHS


def number(value, digits=2):
    return "—" if value is None else f"{float(value):.{digits}f}"


def accuracy(score):
    return number(score.get("accuracy_pp")) if score else "—"


def display_record(entry):
    """Descriptive measurements only; no interval calculation here."""
    result = entry.get("result") or {}
    if not result or result.get("arm") not in ARMS:
        return ["—"] * 9
    try:
        m = metrics(result)
        return [accuracy(result["A_end"]),
                accuracy(result["phases"]["B"]["checkpoints"]["1000"]["B-exception"]),
                accuracy(result["phases"]["C"]["checkpoints"]["1000"]["C"]),
                number(m["B_exception"]), number(m["C"]), number(m["primary"]),
                *[number(m[name]) for name in RETENTION_ENDPOINTS]]
    except (AssertionError, KeyError, TypeError, ValueError, ZeroDivisionError):
        return ["—"] * 9


def render(summary):
    decision, selection = summary["decision"], summary["selection"]
    lines = [f"# R7: {decision['verdict']}", "", summary["scope"], "",
             f"Pinned base: `{summary['base']['commit']}`. CPU: {summary['cpu']['model']} "
             f"(logical CPU {summary['cpu']['logical_cpu']}, one thread; 0 GPU-hours).", "",
             f"## Excluded calibration (seed {selection['pilot_seed']})", "", selection["reason"],
             f"Pilot elapsed including setup: {number(selection['elapsed_seconds'])} s.",
             f"Selected main seeds: {selection['selected_seeds'] or 'none'}.",
             f"Projected total seconds (including pilot and analysis reserve): {selection['projected_seconds'] or 'not available'}.",
             f"R calibration learnability: {selection['validity']['R_learnability']}.", "",
             "Arm | Status | Charged A-to-C wall s | Charged training s | Peak RSS bytes",
             ":---: | --- | ---: | ---: | ---:"]
    for arm in ARMS:
        entry = summary["pilot"]["arms"][arm]
        lines.append(" | ".join([arm, entry["status"], number(entry.get("charged_wall_seconds")),
                                 number(entry.get("charged_training_seconds")), str(entry.get("peak_rss_bytes") or "—")]))
    lines += ["",
             "## Frozen decision", "", *[f"- {reason}" for reason in decision["reasons"]], ""]
    validity = decision.get("validity")
    if validity and "random_passed" in validity:
        lines += [f"Random learnability: {validity['random_passed']}/{decision['n']}; required {validity['random_required']}/{decision['n']}.",
                  f"Missing pairs/arms: {decision['missing_pairs'] or 'none'}.", "",
                  "Seed | R learnable | Verified pairing | Other validity issues",
                  "---: | :---: | :---: | ---"]
        for audit in validity["all_seed_audits"]:
            lines.append(f"{audit['seed']} | {audit['R_learnability']['pass']} | {audit['pairing_valid']} | "
                         + ("; ".join(audit["issues"]) or "—"))
        lines.append("")
    lines += ["## All main seeds (percentage points; no pilot observations in intervals)", "",
              "Seed | Arm | Status | A end | B-exc end | C end | B-exc mean | C mean | Primary | A after B | A after C | B after C | Train s | Wall s | Peak RSS bytes | Votes",
              "---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:"]
    for seed_record in summary["main"]:
        for arm in ARMS:
            entry = seed_record["arms"][arm]
            lines.append(" | ".join([str(seed_record["seed"]), arm, entry["status"], *display_record(entry),
                                     number(entry.get("charged_training_seconds")), number(entry.get("charged_wall_seconds")),
                                     str(entry.get("peak_rss_bytes") or "—"), str((entry.get("result") or {}).get("votes_total", "—"))]))
    if not summary["main"]:
        lines.append("No main grid was launched.")
    lines += ["", "## Paired two-sided 95% Student-t intervals (P minus control, pp)", "",
              "Control | Metric | n | df | Mean | Sample SD | 95% lower | 95% upper",
              "--- | --- | ---: | ---: | ---: | ---: | ---: | ---:"]
    for control, comparison in decision.get("comparisons", {}).items():
        for metric, interval in comparison["intervals"].items():
            lines.append(" | ".join([control, metric, str(interval["n"]), str(interval["df"]),
                                     *[number(interval[k], 4) for k in ("mean_pp", "sample_sd_pp", "lower_pp", "upper_pp")]]))
    if not decision.get("comparisons"):
        lines.append("No complete valid grid of paired accuracy differences; no partial intervals.")
    for control, comparison in decision.get("comparisons", {}).items():
        lines.append(f"\n- {control}: median paired training-time ratio = {number(comparison['median_paired_training_time_ratio'], 4)}.")
    lines += ["", "## Actual candidate proposals and accepted votes by width and third", "",
              "Triplet counts are ordered width 2/4/6. A is a single shared training run per seed. Partial progress for stopped workers is in their phase progress JSON.", "",
              "Group | Seed | Arm | Phase | Third | Rows observed | Proposals 2/4/6 | Accepts 2/4/6",
              "--- | ---: | :---: | :---: | ---: | ---: | --- | ---"]
    all_records = [("pilot", summary["pilot"])] + [("main", row) for row in summary["main"]]
    for group, record in all_records:
        for arm, entry in [("A", record["A"]), *record["arms"].items()]:
            for phase, log in (entry.get("result") or {}).get("phases", {}).items():
                for third in log["thirds"]:
                    counts = ["/".join(str(third[key][str(w)]) for w in WIDTHS)
                              for key in ("proposed_by_width", "accepted_by_width")]
                    lines.append(" | ".join(map(str, [group, record["seed"], arm, phase, third["third"], third["rows_processed"], *counts])))
    lines += ["", "## First 90% crossings (diagnostics, including original composition strata)", "",
              "Crossings are checked at phase start and every accepted vote; censored is not a measured crossing cost.", ""]
    for group, record in all_records:
        for arm, entry in [("A", record["A"]), *record["arms"].items()]:
            for phase, log in (entry.get("result") or {}).get("phases", {}).items():
                pieces = []
                for target, crossing in log["first90"].items():
                    if crossing["status"] == "crossed":
                        pieces.append(f"{target}: row {crossing['at_row']}, {crossing['phase_votes']} phase votes")
                    else:
                        pieces.append(f"{target}: censored at row {crossing['censored_after_rows']}")
                lines.append(f"- {group} seed {record['seed']} {arm}/{phase}: " + "; ".join(pieces))
    lines += ["", "See `results.json` for paired seed differences, exact score counts, learnability starts and ends, all hashes, full timing/RSS, and width-profile histograms. `ledger.json` and the per-seed records identify any missing pairs; `timing.json` measures the total after report generation.", ""]
    return "\n".join(lines)
