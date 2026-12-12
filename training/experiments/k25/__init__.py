"""K25 keyed binary residual memory. No production hooks or remote runner."""

ARMS = "STRH"
CONTROLS = "SRH"
SEEDS = tuple(range(4101, 4113))
STEPS = (256, 160, 32)
PROBE = (8, 16, 24, 32)
TARGETS = 64 * 512


def require(condition, message):
    if not condition:
        raise ValueError(message)


def order(seed):
    # Balanced position and carry-over across twelve pairs (Williams design).
    return ("STHR", "TRSH", "RHTS", "HSRT")[SEEDS.index(seed) % 4]
