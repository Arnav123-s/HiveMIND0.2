"""K13 production interfaces used by the executable pre-flight."""
from .data import verified_data, train_starts
from .verdict import fixture_verdict

# Keep the coordinator lightweight. It launches the Torch workers only after
# moving them into the fresh child cgroup, so native allocations are charged.
def __getattr__(name):
    if name in ("lock_mask", "sham_mask", "score", "toy_receipt"):
        from . import engine
        return getattr(engine, name)
    raise AttributeError(name)
