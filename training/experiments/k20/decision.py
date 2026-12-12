"""K20 paired design. The caller checks provenance, execution and costs first."""
import math
from statistics import mean, stdev

SEEDS = tuple(range(2001, 2025))
ARMS = ("control", "k20")
T95 = 1.713871527747048  # one-sided Student t with 23 df
PASS_BPB, KILL_BPB, A_CAP = .030, .015, .020
DESIGN_SD = .019


def schedule():
    """Index by wave, then lane. Run both first arms before both second arms."""
    # CT, TC, TC, CT on lane 0 cancels a linear time trend in first-arm
    # assignments within each four-wave block. Lane 1 always has the reverse.
    return tuple(
        tuple((SEEDS[2 * wave + lane], ARMS[::-1] if reverse ^ lane else ARMS)
              for lane in range(2))
        for wave, reverse in enumerate((0, 1, 1, 0) * 3)
    )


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
    # With each A contrast centered at zero at DESIGN_SD, a union bound
    # allows arbitrary correlation among the three paired contrasts.
    joint = _tail(.040 - PASS_BPB) - 2 * (1 - guard)
    result = dict(n=len(SEEDS), df=len(SEEDS)-1, paired_sd=DESIGN_SD, t95=T95,
                  pass_lower_gte=PASS_BPB, kill_upper_lt=KILL_BPB, a_upper_lte=A_CAP,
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
        ta, tab, tb = rows[seed, "k20"]
        gains.append(cb - tb)
        final.append(tab - cab)
        excess.append((tab - cab) - (ta - ca))
    gain = _limits(gains)
    penalty, forgetting = _limits(final), _limits(excess)
    guards = (penalty, forgetting)
    if gain["upper"] < KILL_BPB:
        verdict = "KILL"
    elif any(g["lower"] > A_CAP for g in guards):
        verdict = "RETENTION_VETO"
    elif gain["lower"] >= PASS_BPB and all(g["upper"] <= A_CAP for g in guards):
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    return dict(verdict=verdict, gain=gain, final_penalty=penalty, excess_forgetting=forgetting)
