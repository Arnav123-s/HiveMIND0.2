"""Opt-in Kineto capture for consecutive chassis training steps.

All times are microseconds. CPU self time is exclusive of nested PyTorch
events; CUDA time is the inclusive sum of attributed device activities (not
elapsed time). Neither should be added to wall time.
"""
from bisect import bisect_right
import json

import torch

WARMUP_STEPS = 3
RANGES = ("data", "forward", "backward", "optimizer")
STEP = "training_step"


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def _trace_times(trace, count, cuda):
    """Measure inclusive host intervals minus the union of GPU busy intervals.

    This is temporal non-overlap, not a causal/critical-path estimate: a range
    may wait on GPU work launched by another range. Do not sum GPU durations
    (streams may overlap). With no usable CUDA activity, fail closed.
    """
    events = trace["traceEvents"]
    regions = {name: [] for name in (*RANGES, STEP)}
    gpu = []
    for e in events:
        if e.get("ph") != "X":
            continue
        start, duration = e.get("ts"), e.get("dur")
        if not isinstance(start, (int, float)) or not isinstance(duration, (int, float)) or duration < 0:
            continue
        interval = (start, start + duration)
        if e.get("cat") == "user_annotation" and e.get("name") in regions:
            regions[e["name"]].append(interval)
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu.append(interval)
    if any(len(regions[name]) != count for name in regions):
        return None, {name: None for name in RANGES}, "Missing or duplicated training range events."
    wall = sum(end - start for start, end in regions[STEP])
    if cuda and not gpu:
        return wall, {name: None for name in RANGES}, "No CUDA activity intervals in trace; overlap unavailable."
    # CPU-only traces have no GPU overlap by definition.
    busy = _union(gpu) if cuda else []
    busy_ends = [end for _, end in busy]
    exposed = {}
    for name in RANGES:
        total = 0.0
        for start, end in regions[name]:
            overlap = 0.0
            for i in range(bisect_right(busy_ends, start), len(busy)):
                a, b = busy[i]
                if a >= end:
                    break
                overlap += max(0, min(end, b) - max(start, a))
            total += max(0, end - start - overlap)
        exposed[name] = total / count
    return wall, exposed, ("Host range duration minus the union of recorded CUDA kernel/copy/set "
                           "intervals on all streams; temporal estimate, not critical-path attribution. "
                           "Unrecorded GPU work (e.g. in-flight warmup kernels) is not included."
                           if cuda else "CPU-only: inclusive host range duration (no CUDA overlap).")


class StepProfiler:
    def __init__(self, steps, device, out, arm):
        self.steps = steps
        self.cuda = device == "cuda"
        self.summary_path = out / f"profile_{arm}_summary.json"
        self.trace_path = out / f"profile_{arm}_trace.json"
        self.profile = None

    def start(self):
        activities = [torch.profiler.ProfilerActivity.CPU]
        if self.cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        self.profile = torch.profiler.profile(activities=activities)
        self.profile.start()

    def stop(self):
        prof, self.profile = self.profile, None
        prof.stop()
        prof.export_chrome_trace(str(self.trace_path))
        wall, exposed, reason = _trace_times(
            json.loads(self.trace_path.read_text()), self.steps, self.cuda)
        averages = {e.key: e for e in prof.key_averages()}
        rows = {}
        for name in RANGES:
            event = averages[name]
            rows[name] = {
                "self_cpu_us_per_step": event.self_cpu_time_total / self.steps,
                "cuda_us_per_step": (event.device_time_total / self.steps if self.cuda else 0.0),
                "calls_per_step": event.count / self.steps,
                "exposed_host_us_per_step": exposed[name],
            }
        summary = {
            "device": "cuda" if self.cuda else "cpu",
            "warmup_steps": WARMUP_STEPS,
            "profiled_steps": self.steps,
            "first_step": WARMUP_STEPS + 1,
            "last_step": WARMUP_STEPS + self.steps,
            "total_step_wall_us": wall,
            "step_wall_us_per_step": None if wall is None else wall / self.steps,
            "wall_time_note": ("Sum of training_step host intervals, excluding evaluation and capture "
                               "setup/export; CUDA work is asynchronous, not synchronized per step."),
            "exposed_time_note": reason,
            "cuda_time_note": "Inclusive attributed device activity sum, not elapsed wall time.",
            "trace": self.trace_path.name,
            "ranges": rows,
        }
        self.summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        print("Step profile (averages per step, microseconds)")
        print(f"{'range':<12} {'self CPU':>12} {'CUDA':>12} {'calls':>8} {'exposed host':>14}")
        for name, r in rows.items():
            value = r["exposed_host_us_per_step"]
            exposure = "n/a" if value is None else f"{value:.2f}"
            print(f"{name:<12} {r['self_cpu_us_per_step']:12.2f} "
                  f"{r['cuda_us_per_step']:12.2f} {r['calls_per_step']:8.2f} {exposure:>14}")
        if wall is not None:
            print(f"Training-step host wall: {wall / self.steps:.2f} us/step")
        print(f"Profile summary: {self.summary_path}; trace: {self.trace_path}", flush=True)

    def abort(self):
        """Release the profiler on a failed/incomplete training run."""
        if self.profile is not None:
            prof, self.profile = self.profile, None
            prof.stop()
