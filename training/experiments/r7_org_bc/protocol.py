"""Frozen R7 protocol (stdlib only). No training or data generation at import."""
from pathlib import Path
import hashlib
import subprocess

BASE_COMMIT = "0280e1adb7178a418d8508bb14fea0ec1e47cb54"
BASE_DIR = "training/experiments/switch_org"
# Both Git's blob IDs and byte-level SHA-256 hashes are from BASE_COMMIT,
# not from whatever files happen to be in the current checkout.
BASE_HASHES = {
    "__init__.py": (
        "fa5d41048bb0e55c59a0bd8502330c5f931a2f3a",
        "47ec8342af564fb9b8c9c12ada2c2a9959915b9a4c0c83b0f02acbce31994bab",
    ),
    "data.py": (
        "e47f19d5bc0205ca8439b849ed28c395292b46f5",
        "a6452bfabaf84d8c79b51779d8b33931be86ba5361a58db1c49b991e4d5914b9",
    ),
    "machine.py": (
        "413612842c0655d58771b138a1586b50f1efcff2",
        "ea6cf1e58984de366a8ee9bf60c92ab4f75e2d4a3e379bb6921c2392c965169d",
    ),
    "run.py": (
        "102c79d0300c4281d1555c631a3c33b9072c980e",
        "e7588063394dd1d4af96fcbbb1b70c3babd9d1d8c1ff8957534cd810e4f8ef75",
    ),
    "REPORT.md": (
        "2cf3b1f3199fa40a5e1c82f20ad08b914c36d89e",
        "31e31932d1685b0839584f61fa7bb51b8d5b06b54b1779177d01a67c095b2575",
    ),
}

# The first six are exactly the review's proposed seeds. The two extensions
# and the excluded calibration seed are predeclared, not selected by results.
PILOT_SEED = 17
SEEDS_6 = (83, 97, 109, 127, 149, 167)
SEEDS_8 = (83, 97, 109, 127, 149, 167, 173, 179)
ARMS = ("R", "P", "H")
PILOT_ORDER = ("R", "P", "H")
ARM_ORDERS = (
    ("R", "P", "H"), ("R", "H", "P"), ("P", "R", "H"),
    ("P", "H", "R"), ("H", "R", "P"), ("H", "P", "R"),
    ("R", "P", "H"), ("P", "H", "R"),
)
LEARNABILITY_REQUIRED = {6: 5, 8: 7}
# Two-sided 95% Student-t critical values, df=5 and df=7 respectively.
T_CRITICAL_95 = {6: 2.570581835636314, 8: 2.3646242515927844}

PHASES = ("A", "B", "C")
INPUT_WIRES, EARLY_WIRES, LATE_WIRES = 32, 20, 12
TRAIN_ROWS, GUARD_ROWS, ASSESS_ROWS = 1000, 100, 200
CANDIDATES, VOTE_BUDGET = 128, 3000
CHECKPOINTS = (250, 500, 750, 1000)
WIDTHS = (2, 4, 6)
RANDOM_PROFILE = (4,)
PYRAMID_PROFILES = ((2, 2, 2, 4, 6), (2, 4, 4, 4, 6), (2, 4, 6, 6, 6))
PROPOSAL_SALT, SHUFFLE_SALT = 911, 1701
MASTERY_PP = 90
A_MIN_PP, LEARN_MIN_PP, LEARN_MAX_PP, LEARN_GAIN_PP = 60, 40, 90, 5
PRIMARY_GAIN_PP, RETENTION_MARGIN_PP = 3, -2
TIME_RATIO_LIMIT = 1.10
TOTAL_SECONDS = 3600
PILOT_SECONDS = 288  # 0.08 CPU-hour; strictly within five minutes
PILOT_EIGHT_ARM_SECONDS = 120
ARM_WALL_SECONDS = 180
RSS_LIMIT_BYTES = 10_000_000_000  # strictly below this byte count
ANALYSIS_RESERVE_SECONDS = 60
RETENTION_ENDPOINTS = ("A_after_B", "A_after_C", "B_after_C")

# Canonical final wording: the review's decision table with ONLY the gate's
# required amendments, plus the operational calibration / resource validity
# lines. The notebook displays and prints these exact strings before launch.
FROZEN_LINES = (
    "Validity: Require identical A-state and split hashes within each triple. In at least seven of eight R seeds (or five of six on the fallback), require A-end accuracy ≥60% and both B-exception and C end accuracy in [40%, 90%], each ≥5 points above its own phase start. Chance is 25%. This checks that random can learn both new distributions and leaves room to improve. Use a single predeclared look after all eight triples (or all six on the fallback). A failed data or learnability gate yields UNRESOLVED. Check these gates on all chosen seeds before issuing a performance verdict.",
    "Validity (calibration): Run one excluded seed (17) first, for at most 288 s (0.08 CPU-hour) within the same 1.0 CPU-hour total budget. Verify all three charged A-to-C wall times and R's learnability gate. Use eight paired seeds only if each pilot arm is ≤120 s and the projected grid fits the remaining budget; otherwise use the six predeclared seeds only if the completed, learnable pilot demonstrates that the six-seed grid fits. An incomplete, unlearnable, over-limit or unaffordable pilot yields UNRESOLVED, without a main grid.",
    "Validity (resources): CPU only, one named CPU, one thread. Include the pilot, setup and final analysis in the 1.0 CPU-hour cap. Use the same per-arm limits for R, P and H. A logged P-only time/RAM breach can be judged only with both matched controls inside their limits, verified pairing, and the random-arm learnability gate checked over the entire chosen seed set.",
    "PASS: Against each control, the primary gain's 95% lower bound is ≥+3 points. Mean gains on B and C separately are nonnegative. At all three retention endpoints, the P−control difference's 95% lower bound is ≥−2 points. P's median paired training-time ratio is ≤1.10 against each control. Every P run finishes within 180 s end to end and below 10,000,000,000 bytes peak RSS.",
    "KILL: Either control rules out the material gain (primary 95% upper bound <+3 points), or any retention endpoint's upper bound is <−2 points against either control. Also kill for this CPU budget if P exceeds the 1.10 median time ratio against either control. A logged P-only time/RAM breach with both matched controls inside their limits is sufficient for a resource kill, even when that P run has no final accuracy. A win over R with a ruled-out gain over H closes the ordering claim.",
    "UNRESOLVED: Any other interval pattern, shared resource failure, incomplete pairing for reasons other than the specified P-only breach, or exhausted overall budget. Publish all eight seed results or identify missing pairs (all six on the fallback). No replacement seeds, changed floor, extra looks or post-run threshold selection.",
)
FROZEN_TEXT = "\n\n".join(FROZEN_LINES)
SCOPE = (
    "During B/C, the pyramid should learn new structure faster than both the original four-wire random baseline and a random schedule with the same mix of widths. "
    "This tests small-to-large arity scheduling, including front-loading the motif-matched two-wire proposals, not a claim that six-wire proposals caused the gain. "
    "The 32-wire fixture keeps twelve two-bit motifs and two noncolliding selector wires, a 6.3× distractor reduction (38 → 6) from the 64-wire fixture, increasing the signal-wire share from 40.6% to 81.3%. "
    "It is a deliberately easier synthetic fixture; indefinite retention, full-trainer transfer and performance on other devices remain open."
)


def third_index(example_index):
    """The original registered floor(3*i/n) boundary: 334/333/333 rows."""
    assert 0 <= example_index < TRAIN_ROWS
    return min(2, 3 * example_index // TRAIN_ROWS)


def assert_frozen():
    if not __debug__:
        raise RuntimeError("Run R7 without -O: frozen assertions must be enabled")
    assert BASE_COMMIT == "0280e1adb7178a418d8508bb14fea0ec1e47cb54"
    assert PILOT_SEED == 17
    assert SEEDS_6 == (83, 97, 109, 127, 149, 167)
    assert SEEDS_8 == (83, 97, 109, 127, 149, 167, 173, 179)
    assert SEEDS_6 == SEEDS_8[:6] and len(set(SEEDS_8)) == 8
    assert not set(SEEDS_8) & {PILOT_SEED, 11, 23, 37, 53, 71}
    assert len(set(ARM_ORDERS[:6])) == 6 and len(ARM_ORDERS) == 8
    assert all(set(order) == set(ARMS) and len(order) == 3 for order in ARM_ORDERS)
    assert LEARNABILITY_REQUIRED == {6: 5, 8: 7}
    assert T_CRITICAL_95 == {6: 2.570581835636314, 8: 2.3646242515927844}
    assert (A_MIN_PP, LEARN_MIN_PP, LEARN_MAX_PP, LEARN_GAIN_PP, MASTERY_PP) == (60, 40, 90, 5, 90)
    assert (PRIMARY_GAIN_PP, RETENTION_MARGIN_PP, TIME_RATIO_LIMIT) == (3, -2, 1.10)
    assert (PROPOSAL_SALT, SHUFFLE_SALT) == (911, 1701)
    assert INPUT_WIRES == EARLY_WIRES + LATE_WIRES == 32
    assert (TRAIN_ROWS, GUARD_ROWS, ASSESS_ROWS, CANDIDATES, VOTE_BUDGET) == (1000, 100, 200, 128, 3000)
    assert (CHECKPOINTS, RANDOM_PROFILE, PYRAMID_PROFILES) == (
        (250, 500, 750, 1000), (4,), ((2, 2, 2, 4, 6), (2, 4, 4, 4, 6), (2, 4, 6, 6, 6)),
    )
    assert (TOTAL_SECONDS, PILOT_SECONDS, PILOT_EIGHT_ARM_SECONDS, ARM_WALL_SECONDS,
            RSS_LIMIT_BYTES, ANALYSIS_RESERVE_SECONDS) == (3600, 288, 120, 180, 10_000_000_000, 60)


def verify_base_hashes(root):
    """Fail closed if any byte differs from the exact pinned v3 harness.

    The portable notebook embeds those bytes; a real checkout additionally
    verifies the pinned commit and its blob IDs against Git's object database.
    """
    assert_frozen()
    root = Path(root)
    for filename, (blob, sha256) in BASE_HASHES.items():
        rel = f"{BASE_DIR}/{filename}"
        raw = (root / rel).read_bytes()
        actual_blob = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
        assert actual_blob == blob, f"Pinned Git blob mismatch: {rel}"
        assert hashlib.sha256(raw).hexdigest() == sha256, f"Pinned SHA-256 mismatch: {rel}"
        if (root / ".git").exists():
            actual = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", f"{BASE_COMMIT}:{rel}"], text=True,
            ).strip()
            assert actual == blob, f"Pinned commit tree mismatch: {rel}"
    if (root / ".git").exists():
        actual = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", f"{BASE_COMMIT}^{{commit}}"], text=True,
        ).strip()
        assert actual == BASE_COMMIT
        subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor", BASE_COMMIT, "HEAD"], check=True)
    return {"commit": BASE_COMMIT, "files": BASE_HASHES}
