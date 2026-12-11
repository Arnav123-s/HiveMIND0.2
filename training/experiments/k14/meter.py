"""K13 tree watchdog with a separate stream of arm-local *live* child RSS."""

from pathlib import Path

from .. import k14_contract as c
from ..k13.data import require
from ..k13.resources import ProcessTreeJob


class SeedJob(ProcessTreeJob):
    """Never carry a persistent worker's lifetime high-water mark between arms.

    An atomic phase marker brackets each arm. Only samples entirely inside
    that interval are attributed to it. All samples (including transitions,
    supervisor and wait4 peaks) still count against the whole job.
    """

    marker = None

    def phase(self):
        if self.marker is None:
            return None
        try:
            return self.marker.read_text()
        except FileNotFoundError:
            return None

    def _sample(self, worker):
        before = self.phase()
        children = super()._sample(worker)
        if before and children and self.phase() == before:
            require(before in ("A", *c.ARMS), "unknown child phase")
            # VmHWM and wait4 are lifetime maxima. For an arm use concurrent
            # RSS from smaps_rollup/smaps, including any live descendants.
            rss = sum(r.rss_bytes for r in children)
            entry = self.phases.setdefault(before, {"peak_bytes": 0, "samples": 0})
            entry["peak_bytes"] = max(entry["peak_bytes"], rss)
            entry["samples"] += 1
        return children

    def seed_child(self, label, command, directory):
        self.phases = {}
        self.marker = Path(directory) / "phase"
        try:
            result = self.child(label, command, Path(directory) / "worker.log")
            result["child_phases"] = self.phases
            return result
        finally:
            self.marker = None


def peaks(result):
    phases = result["child_phases"]
    require(
        set(phases) == {"A", *c.ARMS}
        and result["measurement_verified"]
        and all(v["samples"] > 0 and v["peak_bytes"] > 0 for v in phases.values()),
        "incomplete child-worker measurements",
    )
    return {a: v["peak_bytes"] for a, v in phases.items()}
