"""The registered experiment. No alternate sizes, seeds or GPU code path."""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
BASE = "6ac3084f049e617dff1137cafa87e3cebab28da2"
K1 = "736ec1bec118f8e7a6153eb19014108840ae6e84"
REFERENCE = "8068cf3bb2279e68841e68eae5b1ef3e91c77b12"
MANIFEST = HERE / "core_k11_corpus_manifest.json"
MANIFEST_SHA = "dd2fdfc4775366a6f7d9cea56849091088f2c2961c2a7bac6a8fbb51843a120a"
ARCHIVE_SHA = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
ARCHIVE_URL = ("https://raw.githubusercontent.com/nltk/nltk_data/"
               "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip")
PINNED_FILES = {
    "micro_lab.py": "69cf564a4bfaafc946ae0b0ec2c9b75ce4cad8742d0e8d00a9f8029f65cf7553",
    "core_k1.py": "f81f985a01655b2c9a6c0183c76056f603ec5d1d8a3e3f4a387706b21ffb96b9",
    "core_k1_manifest.json": "4a02e3d6416c50cad60005efbdde4c74c7f36065cd1935bea1bae844b1a40c7e",
}
SEEDS = (101, 202, 303, 404, 505, 606, 707, 808)
ARMS = ("N", "L", "H", "R")
HORIZONS = (3, 32, 128, 512)
A_STEPS, B_STEPS = 400, 512
TOTAL_STEPS = A_STEPS + B_STEPS
DIM, LAYERS, HEADS, VOCAB = 128, 3, 4, 256
CONTEXT, WIDTH, BATCH = 8, 9, 64
SWITCHES, MASK_BYTES = 589824, 73728
TRAIN_END, STREAM_END, PANEL_SIZE = 408005, 466292, 8192
TRAIN_STARTS = TRAIN_END - CONTEXT  # 407997 possible starts, last 407996
CAPACITY, REPLAY_DRAW = 4096, 4
RNG_OFFSETS = {"A": 10000, "B": 20000, "insert": 30000, "draw": 40000,
               "sham": 50000, "lock": 55000, "diagnostic": 60000}
JOB_BYTES, LOCK_BYTES, LOCK_EXTRA_BYTES = 10_000_000_000, 1_000_000_000, 50_000_000
LOCK_TIME_RATIO = 1.20
TIMING_GATE_S, HARD_SECONDS = 3 * 3600, 4 * 3600
T_CRITICAL = 1.894579
MIN_ACQUIRED, MIN_LOSSES, MIN_B_GAIN = 256, 64, .05
METRICS = ("recovery", "recovery_minus_sham", "L_minus_max_N_H",
           "L_minus_R", "N_B_bpb_minus_L_B_bpb")
LINES = (.50, .20, .03, -.01, -.02)


def arm_order(seed):
    shift = SEEDS.index(seed) % len(ARMS)
    return ARMS[shift:] + ARMS[:shift]


def preset():
    return {
        "endpoint_B_update": B_STEPS,
        "seeds": list(SEEDS), "one_sided_t": T_CRITICAL,
        "PASS": {
            "all_lower_limits_gte": dict(zip(METRICS, LINES)),
            "L_peak_minus_N_peak_lte_bytes_per_seed": LOCK_EXTRA_BYTES,
            "L_peak_lt_bytes": LOCK_BYTES, "sum_charged_L_over_N_lte": LOCK_TIME_RATIO,
        },
        "KILL": "any upper limit strictly below its line on valid data, or verified lock resource breach",
        "INCONCLUSIVE": "otherwise; missing seeds, broken controls or budget stop invalidate affected comparisons",
        "qualification": {"acquired_per_seed": MIN_ACQUIRED, "losses_per_seed": MIN_LOSSES,
                          "ordinary_B_gain_per_seed_bpb": MIN_B_GAIN},
        "overall": "PASS iff both PASS; KILL iff either KILL; otherwise INCONCLUSIVE",
        "self_falsifier": "recovery PASS and upper(L-max(N,H)) < .03; B penalty > .02 defeats practical claim",
        "job_ceiling_bytes": JOB_BYTES, "swap_bytes": 0,
        "timing_abort_above_CPU_hours": 3, "hard_CPU_hours": 4, "hard_wall_hours": 4,
        "audit_PASS": "0 unresolved MAJORS", "audit_KILL": ">=1 unresolved MAJOR",
    }
