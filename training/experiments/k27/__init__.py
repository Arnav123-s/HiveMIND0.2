"""K27 local retention pilot. No changes to W13 inference or the deployed store."""

ARMS = ("reservoir", "simhash")
SEED = 4101
HORIZON = 400
BLOCK = 80
WIDTH = 128
STEPS = 8
CAPACITY = 128
REPLAY = 2
PANEL_TARGETS = 32_768


def fresh_count(session):
    """Zero-based session number. The first session has no earlier data."""
    return STEPS if session == 0 else STEPS - REPLAY
