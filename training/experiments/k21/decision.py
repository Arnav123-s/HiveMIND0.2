"""K21 paired design. The caller checks provenance, execution and costs first."""
import math
from statistics import mean, stdev

SEEDS = tuple(range(2101, 2125))
ARMS = ("control", "k21")
T95 = 1.713871527747048  # one-sided Student t with 23 df
PASS_BPB, KILL_BPB, A_CAP = .030, .015, .020
DESIGN_SD = .019


def block_order(order, index):
    """Zero-based ABBA pattern. Each group of four cancels a linear time trend."""
    return order[::-1] if index % 4 in (1, 2) else order


def schedule():
    """Pair starter alternates in the same ABBA pattern as blocks within a pair."""
    return tuple((seed, block_order(ARMS, i)) for i, seed in enumerate(SEEDS))


def _tail(distance):
    """Noncentral t survival at T95 for a mean 'distance' beyond its line.

    Under normal iid paired differences R = sample SD / true SD is independent
    of the standard normal Z. Integrate P(Z + ncp >= T95 * R) against its
    scaled chi density by midpoint quadrature. For 23 df P(R > 4) < 1e-60.
    """
    df = len(SEEDS) - 1
    ncp = distance * math.sqrt(len(SEEDS)) / DESIGN_SD
    constant = 2 * (df / 2) ** (df / 2) / math.gamma(df / 2)
    step = 4 / 1024
    terms = []
    for i in range(1024):
        r = (i + .5) * step
        density = constant * r ** (df - 1) * math.exp(-df * r * r / 2)
        terms.append(density * .5 * math.erfc((T95 * r - ncp) / math.sqrt(2)))
    return step * math.fsum(terms)


def power():
    """Conditional design calculations. The kill test reflects the gain's sign."""
    radius = T95 * DESIGN_SD / math.sqrt(len(SEEDS))
    guard = _tail(A_CAP)
    # Assuming both A contrasts have mean zero and SD DESIGN_SD, requiring
    # both to clear even when F is inactive gives a conservative union bound.
    joint = _tail(.040 - PASS_BPB) - 2 * (1 - guard)
    result = dict(n=len(SEEDS), df=len(SEEDS)-1, paired_sd=DESIGN_SD, t95=T95,
                  pass_lower_gte=PASS_BPB, kill_upper_lt=KILL_BPB, a_upper_lte=A_CAP,
                  excess_enforced_if="mean final A penalty > 0",
                  half_width=radius, boundary_probability=_tail(0),
                  pass_at_045=_tail(.045 - PASS_BPB), kill_at_000=_tail(KILL_BPB),
                  pass_at_040=_tail(.040 - PASS_BPB), kill_at_005=_tail(KILL_BPB - .005),
                  each_guard_at_zero=guard, joint_pass_lower_at_040_zero_a=joint)
    if (not 2 * radius < PASS_BPB - KILL_BPB or
            not min(joint, result["kill_at_005"]) >= .8 or
            not math.isclose(result["boundary_probability"], .05, abs_tol=1e-12)):
        raise ValueError("underpowered design or incorrect critical value")
    return result


def _limits(values):
    center, sd = mean(values), stdev(values)
    radius = T95 * sd / math.sqrt(len(SEEDS))
    lower, upper = center - radius, center + radius
    if not (math.isfinite(lower) and math.isfinite(upper)):
        raise ValueError("nonfinite paired limits")
    return dict(mean=center, sd=sd, lower=lower, upper=upper, paired=values)


def decide(records):
    """One row per seed and arm with positive bpb fields a_after_a, a_after_b, b_after_b."""
    rows = {}
    for r in records:
        if not all(k in r for k in ("seed", "arm", "a_after_a", "a_after_b", "b_after_b")):
            raise ValueError("missing arm evidence")
        key = r["seed"], r["arm"]
        if (type(r["seed"]) is not int or r["seed"] not in SEEDS or
                r["arm"] not in ARMS or key in rows):
            raise ValueError("unexpected or duplicate arm")
        scores = (r["a_after_a"], r["a_after_b"], r["b_after_b"])
        if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in scores):
            raise ValueError("invalid bpb")
        rows[key] = scores
    if len(rows) != 2 * len(SEEDS):
        raise ValueError("incomplete screen")

    gains, final, excess = [], [], []
    for seed in SEEDS:
        ca, cab, cb = rows[seed, "control"]
        ta, tab, tb = rows[seed, "k21"]
        gains.append(cb - tb)
        final.append(tab - cab)
        excess.append((tab - cab) - (ta - ca))
    gain = _limits(gains)
    penalty, forgetting = _limits(final), _limits(excess)
    # Erosion of an early lead alone cannot disqualify a model that is
    # still ahead on Emma. Report F and its bounds even when inactive.
    forgetting["enforced"] = penalty["mean"] > 0
    guards = (penalty, forgetting) if forgetting["enforced"] else (penalty,)
    primary = "INCONCLUSIVE"
    if gain["upper"] < KILL_BPB:
        primary = "KILL"
    elif gain["lower"] >= PASS_BPB:
        primary = "PASS"

    verdict = primary
    if primary != "KILL" and any(g["lower"] > A_CAP for g in guards):
        verdict = "RETENTION_VETO"
    elif primary == "PASS" and any(g["upper"] > A_CAP for g in guards):
        verdict = "INCONCLUSIVE"
    return dict(verdict=verdict, primary=primary, gain=gain, final_penalty=penalty,
                excess_forgetting=forgetting)
