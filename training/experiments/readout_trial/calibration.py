"""Thresholds and calibration-bank replacement."""
from math import comb
from functools import lru_cache

CAPACITY = 64
BASE = 11
P = .05
BANK_SIZE = 1024


@lru_cache(maxsize=1)
def flat_threshold():
    """Smallest integer reaching the specified binomial tail, floored at BASE."""
    return next(t for t in range(BASE, CAPACITY + 1)
                if sum(comb(CAPACITY, k)*P**k*(1-P)**(CAPACITY-k)
                       for k in range(t, CAPACITY+1)) <= 5e-5)


def bank_threshold(counts):
    return max(BASE, max(counts))


def contaminate(bank, positives, rng):
    """Replace nearest integer to 1% of rows, independently sampled positives."""
    result = list(bank)
    for index in rng.sample(range(len(bank)), round(.01*len(bank))):
        result[index] = rng.choice(positives)
    return tuple(result)
