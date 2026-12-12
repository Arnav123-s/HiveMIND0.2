"""K24 signed evidence screen. Keep the supervising process free of Torch."""

SEEDS = tuple(range(3101, 3113))  # Two complete cycles of the six S/T/H orders.
CONTROLS = "SMRH"
ARMS = "STMRH"
PROBE = (8, 16, 24, 32)
STEPS = (256, 160, 32)
TARGETS = 64 * 512


def order(seed):
    # Preserve the audit's S/T/H cycling. Rotate the two extra controls.
    i = SEEDS.index(seed)
    sequence = list(("STH", "THS", "HST", "HTS", "TSH", "SHT")[i % 6])
    sequence.insert(i % 4, "M")
    sequence.insert((i + 2) % 5, "R")
    return "".join(sequence)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)
