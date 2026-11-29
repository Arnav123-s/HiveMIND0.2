"""Compare four g81 cells at identical, teacher-forced answer positions. See docs/specs/jsd_clone_check.md."""
import argparse
import hashlib
import itertools
import json
import math
import os
import re
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


STORE = "asrinna118/hivemind-cells"
STORE_REVISION = "71f3b5baad9042e785bca254e0190cbebb7de60f"
BASE_REPO = "prism-ml/Ternary-Bonsai-8B-unpacked"
BASE_REVISION = "ac20f03fc62e872399218b659c8e949dfca05769"
EXPECTED_CELLS = {role: f"g81{role}" for role in ("sources", "code", "data", "words")}


def select_cells(registry=None):
    """Resolve the g81 answer-time roster with lineage.members' same-generation name tie-break."""
    from training import lineage

    if registry is None:
        registry = json.loads((ROOT / "cells" / "body.json").read_text())
    roster = registry["cells"]
    if (registry.get("generation") != 81 or registry.get("dna") != "t80"
            or not isinstance(roster, list)
            or not all(isinstance(cell, str) and re.fullmatch(lineage.CELL, cell) for cell in roster)
            or len(roster) != len(set(roster))):
        raise ValueError("cells/body.json: expected a valid g81 t80 roster")
    # The g81 registry has two siblings per role and no committed studied-step map.
    # Freeze that tie-break so an optional local cells/studied.json cannot change subjects.
    members = lineage.members("t80", registry, few=True, steps={})
    cells = {lineage.organ_of(cell): cell for cell in members if lineage.organ_of(cell)}
    if cells != EXPECTED_CELLS:
        raise ValueError(f"cells/body.json: the g81 role cells changed: {cells}")
    return cells


def fetch_inputs(cells, cache_dir, *, download=None):
    """Return verified checkpoints by cell, the training archive for exclusion, and SHA receipts."""
    from scripts import verify_store
    from training import hf_store

    if download is None:
        from huggingface_hub import hf_hub_download as download
    digests = verify_store.expected()
    files = {cell: f"t80.{cell}.safetensors" for cell in cells.values()}
    files["rows"] = "rows.jsonl"
    verified, receipts = {}, {}
    for key, name in files.items():
        store_path = hf_store.path_in_store(name)
        expected = digests.get(store_path)
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError(f"missing or malformed SHA-256 for {store_path} in manifests/r1-files.json")
        try:
            path = Path(download(repo_id=STORE, revision=STORE_REVISION, repo_type="model",
                                 filename=store_path, cache_dir=str(cache_dir), token=os.environ.get("HF_TOKEN")))
        except Exception as exc:
            raise RuntimeError(f"HF download failed for {store_path} at {STORE_REVISION} ({type(exc).__name__})") from None
        actual = verify_store.sha(path)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {store_path}: {actual} != {expected}")
        verified[key] = path
        receipts[key] = {"path": store_path, "expected_sha256": expected, "sha256": actual}
    rows = verified.pop("rows")
    return verified, rows, receipts


def load_backbone():
    """Use one CPU t80 backbone, tokenizer and set of replaceable adapters for the entire panel."""
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    from scripts.verify_store import sha
    from training import ternary_base

    info = HfApi().model_info(BASE_REPO, revision=BASE_REVISION, files_metadata=True)
    if info.sha != BASE_REVISION:
        raise ValueError("base DNA revision differs from the fixed t80 snapshot")
    shards = {f.rfilename: f.lfs.sha256 for f in info.siblings
              if f.rfilename.endswith(".safetensors") and f.lfs}
    src = Path(snapshot_download(BASE_REPO, revision=BASE_REVISION,
                                 allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"]))
    local_shards = {p.name for p in src.glob("*.safetensors")}
    if not shards or local_shards != set(shards):
        raise ValueError("missing base DNA shards or SHA-256 metadata")
    for name, digest in shards.items():
        if sha(src / name) != digest:
            raise ValueError(f"base DNA SHA-256 mismatch for {name}")

    tokenizer = AutoTokenizer.from_pretrained(src, local_files_only=True)
    config = AutoConfig.from_pretrained(src, local_files_only=True)
    os.environ["HIVE_TERNARY_VNNI"] = "1"  # ternary_base: four frozen weights per byte
    # g81 used the last 14 layers and the joined cell's rank 16 / alpha 32
    # (archive/workflows/grow.yml train and training/merge.py join/write).
    model, adapter = ternary_base.load(src, rank=16, alpha=32, dropout=0.0,
                                       layers=range(config.num_hidden_layers - 14, config.num_hidden_layers),
                                       dtype=torch.float32)
    if len(adapter.layers) != 14 * len(ternary_base.TARGETS):
        raise ValueError("base DNA did not expose all seven LoRA projections in each of the last 14 layers")
    model.config.use_cache = False
    model.requires_grad_(False)
    model.eval()
    return tokenizer, model, adapter


def adapter_params(adapter):
    return {f"base_model.model.{layer}.{name}.weight": getattr(module, name)
            for layer, module in adapter.layers.items() for name in ("lora_A", "lora_B")}


def read_adapter(adapter, checkpoint):
    """Validate the entire edit once; an incomplete edit must never inherit another cell's factors."""
    import torch
    from safetensors.torch import load_file

    factors = load_file(str(checkpoint), device="cpu")
    params = adapter_params(adapter)
    if not params or set(params) != set(factors):
        raise ValueError(f"{checkpoint.name}: missing or unexpected LoRA factor keys")
    for name, tensor in factors.items():
        if (tensor.shape != params[name].shape or not tensor.is_floating_point()
                or not torch.isfinite(tensor).all().item()):
            raise ValueError(f"{checkpoint.name}: invalid LoRA shape, dtype or values in {name}")
    return factors


def activate_cell(adapter, factors):
    """Replace every active projection, at native scaling, before this cell's forward pass."""
    import torch

    with torch.no_grad():
        for name, param in adapter_params(adapter).items():
            param.copy_(factors[name])


EXAM_SOURCE = "training/exam.py::held_exam(per=2)"
# SHA-256 of the ordered fixed exam IDs and texts, joined with NUL separators.
EXAM_SHA256 = "b58d13e0ad68d8cdf2e71ed0840e0df2e24aced82c4da2b6b99a8f2f15358851"

# Handwritten beginnings of member-style answers. The same prefix is forced for
# every cell on that task. No snippet or live exam checker is executed.
ANSWER_PREFIXES = {
    "x_h_edit_0": 'def prepare_people(rows):\n    eligible = [row for row in rows if int(row["age"]) >= 25]',
    "x_h_edit_1": 'def prepare_people(rows):\n    eligible = [row for row in rows if int(row["age"]) >= 38]',
    "x_h_prog_queue_0": 'def priority_key(customer):\n    name, arrival, priority, duration = customer\n    return priority, arrival, name',
    "x_h_prog_queue_1": 'def priority_key(customer):\n    name, arrival, priority, duration = customer\n    return -priority, arrival, name',
    "x_h_prog_wrap_0": 'def wrap(text, width):\n    lines = []\n    for word in text.split():',
    "x_h_prog_wrap_1": 'def justify(text, width):\n    lines = wrap(text, width)\n    for index, line in enumerate(lines[:-1]):',
    "x_h_quotes_0": 'from collections import Counter\nfrom bs4 import BeautifulSoup\ncounts = Counter()\nfor page in range(1, 3):',
    "x_h_quotes_1": 'from collections import Counter\nfrom bs4 import BeautifulSoup\ncounts = Counter()\nfor page in range(1, 4):',
    "x_h_sim_0": 'balance = 996\nrefused = 0\nmoves = [("deposit", 51), ("withdraw", 266),',
    "x_h_sim_1": 'x, y = 0, 0\ndirections = [(0, 1), (1, 0), (0, -1), (-1, 0)]\nfacing = 0',
    "x_h_tab_dates_0": 'import csv\nfrom datetime import date, datetime\nstart, end = date(2026, 6, 24), date(2026, 8, 2)',
    "x_h_tab_dates_1": 'import csv\nfrom datetime import date, datetime\nstart, end = date(2026, 9, 9), date(2026, 10, 13)',
    "x_h_tab_topn_0": 'import csv\nfrom collections import defaultdict\nby_team = defaultdict(list)\nwith open("scores.csv") as scores:',
    "x_h_tab_topn_1": 'import csv\nfrom collections import defaultdict\nby_shop = defaultdict(list)\nwith open("shops.csv") as shops:',
    "x_h_two_0": 'import json\nfrom urllib.request import urlopen\npackages = ("flask", "sqlalchemy")\nfor package in packages:',
    "x_h_two_1": 'import json\nfrom urllib.request import urlopen\npackages = ("sqlalchemy", "pydantic")\nfor package in packages:',
    "x_h_txt_ini_0": 'from configparser import ConfigParser\nconfig = ConfigParser(strict=False)\nsection_name = "cache"',
    "x_h_txt_ini_1": 'from configparser import ConfigParser\nconfig = ConfigParser(strict=False)\nsection_name = "mail"',
    "x_h_txt_redact_0": 'import re\n\ndef mask_groups(groups, separator):\n    return separator.join(["****"] * 3 + [groups[-1]])',
    "x_h_txt_redact_1": 'import re\n\ndef redact(match):\n    number = match.group(0)\n    return re.sub(r"\\d", "*", number[:-4]) + number[-4:]',
}


def build_prompts():
    """Materialize the fixed exam. Training rows are never a source of prompts."""
    from training import exam, kinds

    prompts = []
    for prompt_id, _, kind, text, check in exam.held_exam(per=2):
        module = kinds.get(check.maker)
        if not (module.HELD_OUT and module.HARD):
            raise ValueError(f"exam prompt {prompt_id} is outside the hard held-out split")
        prompts.append({"id": prompt_id, "text": text, "source": EXAM_SOURCE, "kind": kind,
                        "generator": f"training/kinds/{check.maker}.py", "maker": check.maker,
                        "seed": check.rseed, "answer": "```python\n" + ANSWER_PREFIXES[prompt_id]})
    if len(prompts) != 20 or {p["id"] for p in prompts} != set(ANSWER_PREFIXES) or len({p["text"] for p in prompts}) != 20:
        raise ValueError("fixed held-out exam must have the 20 registered IDs and 20 distinct texts")
    fingerprint = "\0".join(value for prompt in prompts for value in (prompt["id"], prompt["text"]))
    if hashlib.sha256(fingerprint.encode("utf-8")).hexdigest() != EXAM_SHA256:
        raise ValueError("fixed held-out exam changed (prompt IDs and texts must match the published SHA-256)")
    return prompts


def physical_cpu_ids(allowed, cpu_root=Path("/sys/devices/system/cpu")):
    """Choose the lowest allowed hardware thread from each Linux-reported core."""
    chosen = {}
    for cpu in sorted(allowed):
        topology = cpu_root / f"cpu{cpu}" / "topology"
        package = int((topology / "physical_package_id").read_text())
        core = int((topology / "core_id").read_text())
        if min(package, core) < 0:
            raise ValueError(f"CPU {cpu} has unknown physical topology")
        chosen.setdefault((package, core), cpu)
    if not chosen:
        raise ValueError("empty CPU affinity mask")
    return sorted(chosen.values())


def pin_physical_cores():
    """Limit the CLI and its worker threads to one allowed CPU per physical core."""
    cpus = physical_cpu_ids(os.sched_getaffinity(0))
    mask = set(cpus)
    os.sched_setaffinity(0, mask)
    # Affinity is per Linux thread. New workers inherit it, existing workers need it set.
    for task in Path("/proc/self/task").iterdir():
        try:
            os.sched_setaffinity(int(task.name), mask)
            if os.sched_getaffinity(int(task.name)) != mask:
                raise RuntimeError(f"CPU affinity verification failed for thread {task.name}")
        except ProcessLookupError:
            continue  # The worker exited during enumeration.
    if os.sched_getaffinity(0) != mask:
        raise RuntimeError("CPU affinity verification failed for the main thread")
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[setting] = str(len(cpus))
    return cpus


# The g81 record was written on this date. Keeping it fixed freezes the short orders.
FIXED_TODAY = "2026-11-25 (Wednesday)"
CLONE_THRESHOLD_BITS = 1e-4


def encode_prompt(tokenizer, prompt):
    """Build the independent member's first turn, then encode the fixed answer separately."""
    from team import solo

    task, answer = prompt["text"], prompt["answer"]
    if not task.strip() or not answer.strip():
        raise ValueError("empty task or teacher-forced answer")
    with tempfile.TemporaryDirectory() as directory:
        file_note = solo.note(solo.give(task, directory, skip=solo.wanted(task)))
    messages = [
        {"role": "system", "content": solo.orders("t80+g81code", today=FIXED_TODAY)},
        {"role": "user", "content": f"TASK: {task}{file_note}"},
    ]
    header = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    prompt_ids = tokenizer(header, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    if not prompt_ids or not answer_ids:
        raise ValueError("empty encoded prompt or answer")
    return prompt_ids, answer_ids


def answer_logits(model, prompt_ids, answer_ids):
    """Row i predicts answer[i] given exactly the header and answer[:i]."""
    import torch

    if model.training:
        raise ValueError("model must be in evaluation mode")
    if not prompt_ids or not answer_ids:
        raise ValueError("empty prompt or answer token sequence")
    vocab_size = model.config.vocab_size
    if any(type(token) is not int or not 0 <= token < vocab_size for token in itertools.chain(prompt_ids, answer_ids)):
        raise ValueError("invalid token ID for model vocabulary")
    input_ids = [*prompt_ids, *answer_ids[:-1]]
    if len(input_ids) > model.config.max_position_embeddings:
        raise ValueError("teacher-forced input exceeds model context")
    with torch.inference_mode():
        logits = model(input_ids=torch.tensor([input_ids], dtype=torch.long), use_cache=False,
                       logits_to_keep=len(answer_ids)).logits
    if tuple(logits.shape) != (1, len(answer_ids), vocab_size):
        raise ValueError("unexpected answer logits shape or incomplete vocabulary")
    return logits[0]


def pair_token_metrics(left_logits, right_logits):
    """Return full-vocabulary, equal-weight JSD in bits and greedy disagreement per position."""
    import torch

    if (left_logits.shape != right_logits.shape or left_logits.ndim != 2
            or left_logits.shape[0] < 1 or left_logits.shape[1] < 2):
        raise ValueError("unaligned or empty pair logits")
    if not (torch.is_floating_point(left_logits) and torch.is_floating_point(right_logits)):
        raise ValueError("pair logits must be floating point")
    bits, disagreement = [], []
    log_two = math.log(2.0)
    with torch.inference_mode():
        # Bound the double-precision working set for the large t80 vocabulary.
        for start in range(0, left_logits.shape[0], 4):
            left = left_logits[start:start + 4].double()
            right = right_logits[start:start + 4].double()
            if not (left.isfinite().all() and right.isfinite().all()):
                raise ValueError("non-finite logits")
            lp, lq = left.log_softmax(-1), right.log_softmax(-1)
            lm = torch.logaddexp(lp, lq) - log_two
            js = ((lp.exp() * (lp - lm)).sum(-1) + (lq.exp() * (lq - lm)).sum(-1)) / (2 * log_two)
            if not js.isfinite().all() or (js < -1e-12).any() or (js > 1.0 + 1e-12).any():
                raise ValueError("non-finite or out-of-range Jensen-Shannon divergence")
            bits.extend(js.clamp(0.0, 1.0).tolist())  # only trim floating-point roundoff
            disagreement.extend((left.argmax(-1) != right.argmax(-1)).tolist())
    return bits, disagreement


def summarize_pairs(cells, samples):
    """Pool token observations within pairs, then give each pair equal weight in the headline."""
    if len(cells) != 4 or len(set(cells)) != 4:
        raise ValueError("summary requires four distinct cells")
    pairs = list(itertools.combinations(cells, 2))
    if set(samples) != set(pairs):
        raise ValueError("summary requires all six expected pairs")
    reports = []
    expected_count = len(samples[pairs[0]][0])
    for left, right in pairs:
        bits, disagreement = samples[left, right]
        if not bits or len(bits) != len(disagreement) or len(bits) != expected_count:
            raise ValueError(f"missing or unaligned token observations for {left}/{right}")
        if (any(not math.isfinite(x) or not 0 <= x <= 1 for x in bits)
                or any(type(x) is not bool for x in disagreement)):
            raise ValueError(f"invalid token observations for {left}/{right}")
        ordered = sorted(bits)
        # Type-7 quantile: a linear interpolation between adjacent order statistics.
        position = (len(ordered) - 1) * 0.90
        low, high = ordered[math.floor(position)], ordered[math.ceil(position)]
        reports.append({
            "cells": [left, right],
            "median_jsd_bits": statistics.median(ordered),
            "p90_jsd_bits": low + (high - low) * (position - math.floor(position)),
            "argmax_disagreement_rate": sum(disagreement) / len(disagreement),
            "token_count": len(ordered),
        })
    headline = statistics.median(pair["median_jsd_bits"] for pair in reports)
    return {"pairs": reports, "headline_median_jsd_bits": headline,
            "threshold_bits": CLONE_THRESHOLD_BITS,
            "verdict": "CLONES" if headline <= CLONE_THRESHOLD_BITS else "DIFFERENTIATED"}




def audit_training_rows(path, prompts, quarantine_path=None):
    """Audit the preserved archive for leakage. No row becomes an input to a model."""
    from training import quarantine

    bad = quarantine.keys(quarantine_path)
    kinds = {p["kind"] for p in prompts}
    needles = {" ".join(p["text"].casefold().split()): p["id"] for p in prompts}
    eligible = removed = 0
    with Path(path).open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            try:
                row = json.loads(raw)
                messages = row["messages"]
                if not isinstance(messages, list) or not messages:
                    raise ValueError("missing message list")
                contents = [message["content"] for message in messages]
                if row.get("task") is not None:
                    contents.append(row["task"])
                text = "\n".join(" ".join(field.casefold().split()) for field in contents)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                raise ValueError(f"training archive line {line}: invalid row ({type(exc).__name__})") from None
            # Audit even excluded rows: quarantining an old example cannot erase prior exposure.
            overlap = next((tid for needle, tid in needles.items() if needle in text), None)
            if overlap:
                raise ValueError(f"exam prompt {overlap} overlaps training archive at line {line}")
            if quarantine.key(row) in bad:
                removed += 1
                continue
            if row.get("kind") in kinds:
                raise ValueError(f"held-out kind in eligible training archive at line {line}: {row['kind']}")
            eligible += 1
    if not eligible:
        raise ValueError("training archive has no eligible rows after quarantine")
    return {"archive_rows": eligible + removed, "quarantine_keys": len(bad), "quarantined_rows": removed,
            "eligible_rows": eligible, "prompt_source": EXAM_SOURCE}


def write_result(path, result):
    """Readers see a complete JSON document on every update, including interrupted runs."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def run(args):
    path = args.out / "results.json"
    # Subjects and prompt IDs are the planned panel. Each successful preflight fills its evidence.
    result = {"status": "NOT MEASURED", "verdict": "NOT MEASURED", "blocker": "startup",
              "store": STORE, "store_revision": STORE_REVISION, "base_repo": BASE_REPO, "base_revision": BASE_REVISION,
              "cells": EXPECTED_CELLS, "registry_verified": False,
              "prompts": [{"id": tid, "source": EXAM_SOURCE} for tid in ANSWER_PREFIXES],
              "threshold_bits": CLONE_THRESHOLD_BITS, "threads_used": None, "thread_setting": "torch.set_num_threads",
              "pairs": [], "headline_median_jsd_bits": None}

    def stage(name):
        result["blocker"] = f"interrupted during {name}"
        write_result(path, result)

    try:
        stage("registry and fixed exam")
        cells = select_cells()
        result.update(cells=cells, registry_verified=True)
        prompts = build_prompts()
        result["prompts"] = prompts
        stage("physical CPU affinity and PyTorch thread setup")
        cpus = pin_physical_cores()
        import torch

        torch.set_num_threads(len(cpus))
        torch.set_num_interop_threads(1)
        if torch.get_num_threads() != len(cpus) or torch.get_num_interop_threads() != 1:
            raise RuntimeError("PyTorch did not apply the requested thread counts")
        result.update(threads_used=len(cpus), cpu_ids=cpus, interop_threads=1)
        stage("pinned HF store download and SHA-256 verification")
        paths, archive, result["store_files"] = fetch_inputs(cells, args.cache_dir)
        stage("training archive and quarantine audit")
        result["quarantine"] = audit_training_rows(archive, prompts)
        stage("t80 base DNA and tokenizer load")
        tokenizer, model, adapter = load_backbone()
        factors = {}
        for name, checkpoint in paths.items():
            stage(f"adapter load for {name}")
            factors[name] = read_adapter(adapter, checkpoint)
        names = tuple(cells.values())
        samples = {pair: ([], []) for pair in itertools.combinations(names, 2)}
        for prompt in prompts:
            stage(f"teacher forcing on {prompt['id']}")
            header, answer = encode_prompt(tokenizer, prompt)
            prompt["prompt_tokens"], prompt["answer_tokens"] = len(header), len(answer)
            logits = {}
            for name in names:
                activate_cell(adapter, factors[name])
                logits[name] = answer_logits(model, header, answer)
            for (left, right), (bits, disagreements) in samples.items():
                distances, flags = pair_token_metrics(logits[left], logits[right])
                bits.extend(distances)
                disagreements.extend(flags)
            del logits
        stage("pair aggregation")
        summary = summarize_pairs(names, samples)
        expected = sum(prompt["answer_tokens"] for prompt in prompts)
        if any(pair["token_count"] != expected for pair in summary["pairs"]):
            raise ValueError("incomplete answer-token coverage")
        success = dict(result, **summary, status="MEASURED", blocker=None)
        write_result(path, success)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        result["blocker"] = f"{result['blocker'].removeprefix('interrupted during ')}: {type(exc).__name__}: {exc}"
        print(f"NOT MEASURED — {result['blocker']}", file=sys.stderr)
        write_result(path, result)
        return 1
    print(f"{summary['verdict']} — median of six pair medians = {summary['headline_median_jsd_bits']:.10g} bits "
          f"(CLONES at or below {CLONE_THRESHOLD_BITS:g} bits)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "jsd_clone_check")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "runs" / "jsd_clone_check_store",
                        help="Hugging Face cache for the pinned cell files and exclusion archive")
    args = parser.parse_args(argv)
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        # One writer per output directory. The kernel releases the lock even after a hard kill.
        import fcntl
        with (args.out / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(args)
    except (ImportError, OSError) as exc:
        print(f"NOT MEASURED — output directory {args.out}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
