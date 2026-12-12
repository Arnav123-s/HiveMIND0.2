"""Recompute historical last-block metrics from the filed S-W9b final/sessions.json."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

SHA256 = "c24e60e0142826dc3ee714fe49b206b133b1ecd4de0ac37cb1909e21cba82a13"


def summarize(rows):
    gains = [r["local_gain_bpb"] for r in rows]
    drifts = [r["cumulative_drift_bpb"] for r in rows]
    times = [r["wall_s"] for r in rows]
    improving = sum(g > 0 for g in gains)
    last = rows[-1]
    final_bpb = last["held_bpb"] if "held_bpb" in last else last["after"]["held_bpb"]
    return dict(
        sessions=len(rows), median_gain_bpb=median(gains), mean_gain_bpb=mean(gains),
        improving=improving, improving_fraction=improving / len(rows),
        gains_ge_0_001=sum(g >= .001 for g in gains), last_gain_bpb=gains[-1],
        peak_gain_bpb=max(gains), peak_gain_session=gains.index(max(gains)) + 1,
        peak_drift_bpb=max(drifts), peak_session=drifts.index(max(drifts)) + 1,
        final_drift_bpb=drifts[-1], final_bpb=final_bpb,
        median_wall_s=median(times), mean_wall_s=mean(times), max_wall_s=max(times),
        slowest_session=times.index(max(times)) + 1,
        peak_rss_bytes=max(r["peak_rss_bytes"] for r in rows),
        cycle_peak_rss_bytes=max(r["cycle_peak_rss_bytes"] for r in rows),
        store=rows[-1]["disk"],
        store_peak_bytes=max(max(r["disk"]["bytes"], r["disk"]["allocated_bytes"])
                             for r in rows))


def historical(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("expected the original S-W9b guarded sessions.json")
    rows = json.loads(raw)
    base = rows[0]["before"]["held_bpb"]
    for n, row in enumerate(rows, 1):
        if (row["session"] != n or (n > 1 and row["before"] != rows[n-2]["after"])
                or row["local_before_bpb"] - row["local_after_bpb"] != row["local_gain_bpb"]
                or row["after"]["held_bpb"] - base != row["cumulative_drift_bpb"]):
            raise ValueError(f"broken S-W9b trajectory at session {n}")
    return dict(
        revision="e30c3271fa45166f4128fac3dca6a9b0fd8dcf84",
        source="hivemind-team/speed-w9b-100sess/final/sessions.json", sha256=SHA256,
        folder="https://drive.google.com/drive/folders/1vi_4f1Om7RJ6FC7hY9RrbqIVALNhxJsb",
        mode="S-W9b guarded last block, projections 45–47, persistent Adam, fixed bits",
        host="AMD EPYC 9V45, four CPU threads", p3b_bpb=base,
        scope="The first 25 are a prefix of 100 on different streams from S-W12b.",
        timing="Each cycle includes incoming reload through durable save. "
               "The next process checks the outgoing checkpoint. "
               "Interpreter startup and offline scoring are excluded.",
        loss="Gain is incoming minus outgoing on the next 1024 targets. "
             "Drift is outgoing minus frozen P3b on 256 blocks of 511 targets.",
        parity_from_return_100=dict(reload_max_bpb_gap=0, rollback_max_bpb_gap=0,
                                    rollback_sessions=[50, 12, 1, 0]),
        first_25=summarize(rows[:25]), all_100=summarize(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    print(json.dumps(historical(parser.parse_args().sessions), indent=2, allow_nan=False))
