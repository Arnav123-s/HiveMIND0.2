"""One signed scorer, with interchangeable side reducers."""
from enum import Enum


class Arm(str, Enum):
    FLAT = "FLAT"
    CMEM = "CMEM"
    PAIRS = "CMEM-PAIRS"


class Side:
    def __init__(self):
        self.total = self.first = self.second = 0

    def add(self, excess):
        self.total += excess
        if excess >= self.first:
            self.first, self.second = excess, self.first
        elif excess > self.second:
            self.second = excess

    def score(self, arm):
        if arm == Arm.FLAT:
            return self.total
        if arm == Arm.CMEM:
            return self.first
        return self.first + self.second


class Scores:
    def __init__(self, arm):
        self.arm = arm
        self.affirmative, self.inhibitory = Side(), Side()

    def add(self, excess, inhibitory=False):
        (self.inhibitory if inhibitory else self.affirmative).add(excess)

    @property
    def score(self):
        return self.affirmative.score(self.arm) - self.inhibitory.score(self.arm)


def score_excesses(arm, affirmative, inhibitory=()):
    state = Scores(arm)
    for e in affirmative:
        state.add(e)
    for e in inhibitory:
        state.add(e, True)
    return state.score


def predict(scores):
    """A tied best score is an error, not a privileged class-ID tie break."""
    best = max(scores)
    return scores.index(best) if scores.count(best) == 1 else None
