"""Opt-in byte-level addition data controls and paired recovery probes.

Columns are numbered from zero (units); each step is `column:digitcarry;`.
For example, 17+25=0:21;1:50;!1:40;=42 is a retry (wrong tens
digit); its matched clean target is 0:21;1:40;c:100;=42.
The error marker is the single ASCII byte '!'; the clean carry summary
has the same byte length as the repair. Ordinary examples remain a+b=sum.
All targets include one supervised newline in their exposure counts.
"""
import random
import re
from dataclasses import dataclass

import torch

DATA_MIXES = ("plain", "active", "passive")
TRAIN_TEMPLATE = "digit_plus_one"
HELD_TEMPLATE = "digit_minus_one"
# Legacy addition exhausts all 1–3-column carry patterns in its support.
# Reserve a four-column ripple pattern, outside that support, for the probe.
HELD_CARRY = (1, 1, 1, 1)


def columns(a, b):
    carry = 0
    out = []
    for i in range(max(len(str(a)), len(str(b)))):
        carry, digit = divmod(a % 10 + b % 10 + carry, 10)
        out.append((digit, carry))
        a //= 10
        b //= 10
    return tuple(out)


def step(i, value):
    return f"{i}:{value[0]}{value[1]};"


@dataclass(frozen=True)
class Worked:
    a: int
    b: int
    location: int
    template: str = TRAIN_TEMPLATE

    @property
    def family(self):
        return len(str(self.a)), len(str(self.b))

    @property
    def correct(self):
        return columns(self.a, self.b)

    @property
    def carry(self):
        return tuple(c for _, c in self.correct)

    @property
    def answer(self):
        return str(self.a + self.b)

    @property
    def problem(self):
        return f"{self.a}+{self.b}"

    @property
    def attempted(self):
        values = list(self.correct)
        digit, carry = values[self.location]
        delta = {TRAIN_TEMPLATE: 1, HELD_TEMPLATE: -1}[self.template]
        values[self.location] = ((digit + delta) % 10, carry)
        return tuple(values)

    @property
    def attempt_text(self):
        return "".join(step(i, v) for i, v in enumerate(self.attempted))

    @property
    def fix(self):
        return "!" + step(self.location, self.correct[self.location])

    def target(self, arm):
        if arm == "active":
            return self.attempt_text + self.fix + "=" + self.answer
        if arm == "passive":
            clean = "".join(step(i, v) for i, v in enumerate(self.correct))
            # A clean carry summary (zero padded to three columns) has the
            # same six bytes as a correction, without naming a wrong step.
            return clean + "c:" + "".join(map(str, self.carry)).ljust(3, "0") + ";=" + self.answer
        raise ValueError(arm)


def exposure():
    return dict(worked_examples=0, ordinary_examples=0, retry_target_tokens=0,
                clean_worked_target_tokens=0, displaced_ordinary_target_tokens=0,
                ordinary_target_tokens=0)


def mixed_example(problem, answer, rng, arm, counts):
    """One independent Bernoulli draw; matched draws for active/passive."""
    if rng.random() >= .15:
        counts["ordinary_examples"] += 1
        counts["ordinary_target_tokens"] += len(answer) + 1
        return problem, answer
    a, b = map(int, problem.split("+"))
    item = Worked(a, b, rng.randrange(len(columns(a, b))))
    assert item.carry != HELD_CARRY
    target = item.target(arm)
    counts["worked_examples"] += 1
    counts["displaced_ordinary_target_tokens"] += len(answer) + 1
    key = "retry_target_tokens" if arm == "active" else "clean_worked_target_tokens"
    counts[key] += len(target) + 1
    return problem, target


def probe_pairs(n=32, seed=9101):
    """n distinct operand pairs per split, two different error locations each."""
    rng = random.Random(seed)
    seen = set()
    for split, template, held_carry in (
        ("seen", TRAIN_TEMPLATE, False),
        ("held_template", HELD_TEMPLATE, False),
        ("held_carry", TRAIN_TEMPLATE, True),
        ("held_template_and_carry", HELD_TEMPLATE, True),
    ):
        for _ in range(n):
            while True:
                lo, hi = (1000, 9999) if held_carry else (0, 999)
                a, b = rng.randint(lo, hi), rng.randint(lo, hi)
                pattern = tuple(c for _, c in columns(a, b))
                if (len(pattern) >= 2 and (pattern == HELD_CARRY) == held_carry
                        and (a, b) not in seen):
                    seen.add((a, b))
                    break
            i, j = rng.sample(range(len(pattern)), 2)
            yield split, (Worked(a, b, i, template), Worked(a, b, j, template))


def score_continuation(item, continuation, terminated):
    """Independent local scores; final answer must end at newline."""
    match = re.match(r"!([0-9]):([0-9][01]);", continuation)
    identification = re.match(r"!([0-9]):", continuation)
    location = bool(identification and int(identification[1]) == item.location)
    corrected = bool(location and match and match[2] == "".join(map(str, item.correct[item.location])))
    final = terminated and continuation.rsplit("=", 1)[-1] == item.answer and "=" in continuation
    return dict(first_wrong_column=location, corrected_local_step=corrected, final_exact_match=final)


@torch.no_grad()
def recovery_probe(model, n=32, seed=9101):
    """Greedy continuation from the flawed attempt, with no fix supplied."""
    if n < 1:
        raise ValueError("n must be positive")
    was_training = model.training
    model.eval()
    results = {}
    try:
        for split, pair in probe_pairs(n, seed):
            row = results.setdefault(split, dict(items=0, pairs=0, first_wrong_column=0,
                corrected_local_step=0, final_exact_match=0, both_locations_correct=0))
            scores = []
            for item in pair:
                prompt = item.problem + "=" + item.attempt_text
                cur = torch.tensor([list(prompt.encode("ascii"))], device=next(model.parameters()).device)
                out = []
                terminated = False
                for _ in range(len(item.fix) + 1 + len(item.answer) + 1):
                    t = int(model(cur)[0, -1].argmax())
                    if t == 10:
                        terminated = True
                        break
                    out.append(t)
                    cur = torch.cat((cur, cur.new_tensor([[t]])), dim=1)
                score = score_continuation(item, bytes(out).decode("ascii", "replace"), terminated)
                scores.append(score)
                row["items"] += 1
                for key, value in score.items():
                    row[key] += int(value)
            row["pairs"] += 1
            row["both_locations_correct"] += int(all(s["first_wrong_column"] for s in scores))
    finally:
        model.train(was_training)
    for row in results.values():
        row["rates"] = {k: row[k] / row["items"] for k in
                        ("first_wrong_column", "corrected_local_step", "final_exact_match")}
        row["rates"]["both_locations_correct"] = row["both_locations_correct"] / row["pairs"]
    return results
