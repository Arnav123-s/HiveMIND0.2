"""K25 keyed binary residual memory. No production hooks or remote runner."""

ARMS = "STRHF"
CONTROLS = "SRHF"
SEEDS = tuple(range(4101, 4113))
STEPS = (256, 160, 32)
PROBE = (8, 16, 24, 32)
TARGETS = 64 * 512


def require(condition, message):
    if not condition:
        raise ValueError(message)


def order(seed):
    # Five-arm Williams design, then two rows with disjoint positions and
    # directed transitions. Each position and predecessor occurs 2 or 3 times.
    return ("STFRH", "TRSHF", "RHTFS", "HFRST", "FSHTR",
            "HRFTS", "FHSRT", "SFTHR", "TSRFH", "RTHSF",
            "STFRH", "TRSHF")[SEEDS.index(seed)]
