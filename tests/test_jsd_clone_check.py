"""Offline checks for answer-time JSD. Only synthetic tensors enter the metric tests."""
import json
import math

import pytest
import torch

from scripts import jsd_clone_check as probe


def test_full_vocab_jsd_in_bits_and_argmax_disagreement():
    # The third pair shifts mass in the tail while retaining the same greedy answer.
    p = torch.tensor([[0.9, 0.05, 0.05], [0.3, 0.4, 0.3], [0.5, 0.4, 0.1]], dtype=torch.float64)
    q = torch.tensor([[0.05, 0.9, 0.05], [0.3, 0.4, 0.3], [0.5, 0.1, 0.4]], dtype=torch.float64)
    expected = []
    for left, right in zip(p.tolist(), q.tolist()):
        mixture = [(a + b) / 2 for a, b in zip(left, right)]
        expected.append(sum(x * math.log2(x / m) / 2 for row in (left, right) for x, m in zip(row, mixture)))
    for left, right in [(p, q), (q, p)]:
        bits, different = probe.pair_token_metrics(left.log() + 23, right.log() - 19)
        assert list(bits) == pytest.approx(expected, abs=1e-12)
        assert list(different) == [True, False, False]


def test_jsd_handles_disjoint_mass_without_overflow():
    logits = torch.tensor([[1000.0, -1000.0]])
    bits, different = probe.pair_token_metrics(logits, -logits)
    assert list(bits) == pytest.approx([1.0])
    assert list(different) == [True]


@pytest.mark.parametrize("bad", [torch.empty(0, 2), torch.zeros(2, 3), torch.tensor([[0.0, float("nan")]])])
def test_invalid_logits_are_rejected(bad):
    with pytest.raises((ValueError, RuntimeError)):
        probe.pair_token_metrics(torch.zeros(1, 2), bad)


def test_prompt_manifest_is_the_fixed_twenty_hard_held_out_tasks():
    from training import exam, kinds

    prompts = probe.build_prompts()
    fixed = exam.held_exam(per=2)
    assert len(prompts) == len({p["id"] for p in prompts}) == 20
    assert {p["maker"] for p in prompts} == kinds.HELD_OUT
    for prompt, (tid, _, _, text, check) in zip(prompts, fixed):
        assert (prompt["id"], prompt["text"], prompt["maker"]) == (tid, text, check.maker)
        assert kinds.get(check.maker).HARD and kinds.get(check.maker).HELD_OUT
        assert "held_exam" in prompt["source"]


def test_core_selection_respects_affinity_smt_and_package(tmp_path):
    # CPU 0 (the other sibling of CPU 2) is outside this process's cpuset.
    for cpu, package, core in [(1, 0, 1), (2, 0, 0), (3, 0, 1), (4, 1, 0)]:
        topology = tmp_path / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "physical_package_id").write_text(str(package))
        (topology / "core_id").write_text(str(core))
    assert probe.physical_cpu_ids({1, 2, 3, 4}, tmp_path) == [1, 2, 4]
    with pytest.raises((ValueError, OSError)):
        probe.physical_cpu_ids({1, 2, 5}, tmp_path)


def test_registry_subjects_and_pinned_byte_hashes(tmp_path, monkeypatch):
    import hashlib

    from scripts import verify_store

    cells = probe.select_cells()
    assert cells == {role: "g81" + role for role in ("sources", "code", "data", "words")}
    names = [f"g81/t80.{cell}.safetensors" for cell in cells.values()] + ["shared/rows.jsonl"]
    digests = {}
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((name + "\n").encode())
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(verify_store, "expected", lambda: digests)
    calls = []

    def download(**args):
        assert args["repo_id"] == "asrinna118/hivemind-cells"
        assert args["revision"] == "71f3b5baad9042e785bca254e0190cbebb7de60f"
        calls.append(args["filename"])
        return tmp_path / args["filename"]

    paths, rows, receipts = probe.fetch_inputs(cells, tmp_path, download=download)
    assert set(calls) == set(names)
    assert set(paths) == set(cells.values()) and rows == tmp_path / "shared/rows.jsonl"
    assert receipts
    paths["g81code"].write_bytes(b"corrupted after download")
    with pytest.raises((ValueError, RuntimeError), match="(?i)sha|digest"):
        probe.fetch_inputs(cells, tmp_path, download=download)


def test_only_answer_positions_are_predicted_from_the_shared_prefix():
    from types import SimpleNamespace

    class Trace(torch.nn.Module):
        config = SimpleNamespace(vocab_size=10, max_position_embeddings=32)

        def forward(self, input_ids, use_cache, logits_to_keep):
            assert input_ids.tolist() == [[1, 2, 3, 6, 7]]
            assert not use_cache
            # A token at index i "predicts" its own id; this exposes which
            # positions the probe selected, including the assistant boundary.
            logits = torch.nn.functional.one_hot(input_ids, self.config.vocab_size).float()
            return SimpleNamespace(logits=logits[:, -logits_to_keep:, :])

    selected = probe.answer_logits(Trace().eval(), [1, 2, 3], [6, 7, 8])
    assert selected.argmax(-1).tolist() == [3, 6, 7]


def test_encoding_preserves_member_turn_and_assistant_boundary():
    from team import solo

    class Tokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
            assert not tokenize and add_generation_prompt and not enable_thinking
            assert messages == [
                {"role": "system", "content": solo.SHORT.format(today=probe.FIXED_TODAY)},
                {"role": "user", "content": "TASK: Add two numbers."},
            ]
            return "header"

        def __call__(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return {"input_ids": {"header": [7, 8], "answer": [9, 10]}[text]}

    assert probe.encode_prompt(Tokenizer(), {"text": "Add two numbers.", "answer": "answer"}) == ([7, 8], [9, 10])


def test_quantiles_rates_and_median_of_six_pair_medians():
    from itertools import combinations

    cells = ["a", "b", "c", "d"]
    pairs = list(combinations(cells, 2))
    samples = {
        pair: ([0.0, center, 1.0], [False, npair % 2 == 0, True])
        for npair, (pair, center) in enumerate(zip(pairs, [0.04, 0.05, 0.1, 0.3, 0.4, 0.9]))
    }
    summary = probe.summarize_pairs(cells, samples)
    assert len(summary["pairs"]) == 6
    for result in summary["pairs"]:
        jsds, disagreements = samples[tuple(result["cells"])]
        assert result["token_count"] == 3
        assert result["median_jsd_bits"] == pytest.approx(jsds[1])
        assert result["p90_jsd_bits"] == pytest.approx(jsds[1] * 0.2 + 0.8)
        assert result["argmax_disagreement_rate"] == pytest.approx(sum(disagreements) / 3)
    assert summary["headline_median_jsd_bits"] == pytest.approx(0.2)
    assert summary["verdict"] == "DIFFERENTIATED"
    samples.pop(pairs[0])
    with pytest.raises((ValueError, RuntimeError)):
        probe.summarize_pairs(cells, samples)


def test_clone_boundary_is_inclusive():
    from itertools import combinations

    cells = ["a", "b", "c", "d"]
    for distance, expected in [(0.0, "CLONES"), (0.0001, "CLONES"), (0.000101, "DIFFERENTIATED")]:
        samples = {pair: ([distance], [False]) for pair in combinations(cells, 2)}
        summary = probe.summarize_pairs(cells, samples)
        assert summary["verdict"] == expected
        assert summary["headline_median_jsd_bits"] == pytest.approx(distance)


def test_infra_failure_replaces_prior_verdict_with_named_blocker(tmp_path, monkeypatch, capsys):
    def fail_affinity():
        raise OSError("fixture topology unavailable")

    (tmp_path / "results.json").write_text('{"verdict":"CLONES","headline_median_jsd_bits":0.0}')
    monkeypatch.setattr(probe, "pin_physical_cores", fail_affinity)
    assert probe.main(["--out", str(tmp_path)]) != 0
    report = json.loads((tmp_path / "results.json").read_text())
    assert report["status"] == "NOT MEASURED" and "fixture topology unavailable" in report["blocker"]
    assert report["pairs"] == [] and report["headline_median_jsd_bits"] is None
    assert "NOT MEASURED" in "".join(capsys.readouterr())


def test_partial_checkpoint_cannot_reuse_the_previous_cells_factors(tmp_path):
    from types import SimpleNamespace

    from safetensors.torch import save_file

    layer = SimpleNamespace(lora_A=torch.zeros(1, 3), lora_B=torch.zeros(2, 1))
    adapter = SimpleNamespace(layers={"block": layer})
    a_key, b_key = "base_model.model.block.lora_A.weight", "base_model.model.block.lora_B.weight"
    tensors = {a_key: torch.ones(1, 3), b_key: torch.ones(2, 1) * 2}
    checkpoint = tmp_path / "synthetic.safetensors"
    save_file(tensors, str(checkpoint))
    probe.activate_cell(adapter, probe.read_adapter(adapter, checkpoint))
    assert torch.equal(layer.lora_A, tensors[a_key]) and torch.equal(layer.lora_B, tensors[b_key])
    save_file({a_key: -tensors[a_key]}, str(checkpoint))
    with pytest.raises(ValueError, match="LoRA"):
        probe.read_adapter(adapter, checkpoint)


def test_quarantine_and_contamination_checks(tmp_path):
    from training import quarantine

    prompts = [{"id": "fixture", "text": "Held out task.", "kind": "held puzzle", "maker": "h_fixture"}]
    rows, ledger = tmp_path / "rows.jsonl", tmp_path / "QUARANTINE.jsonl"

    def row(text):
        return {"type": "first", "kind": "ordinary", "task": text,
                "messages": [{"role": "user", "content": text}], "output": "ordinary reply"}

    blocked, clean = row("Exclude this row"), row("Practice task")
    ledger.write_text(json.dumps({"sha256": quarantine.key(blocked)}) + "\n")
    rows.write_text("\n".join(json.dumps(r) for r in (blocked, clean)) + "\n")
    receipt = probe.audit_training_rows(rows, prompts, quarantine_path=ledger)
    assert (receipt["archive_rows"], receipt["quarantined_rows"], receipt["eligible_rows"]) == (2, 1, 1)
    rows.write_text(json.dumps(dict(clean, kind="held puzzle")))
    with pytest.raises(ValueError, match="held-out kind"):
        probe.audit_training_rows(rows, prompts, quarantine_path=ledger)
    rows.write_text(json.dumps(row("Held out task.")))
    with pytest.raises((ValueError, RuntimeError)):
        probe.audit_training_rows(rows, prompts, quarantine_path=ledger)
    rows.write_text("{broken\n")
    with pytest.raises((ValueError, RuntimeError)):
        probe.audit_training_rows(rows, prompts, quarantine_path=ledger)
    rows.write_text(json.dumps(clean))
    ledger.write_text("")
    with pytest.raises((ValueError, RuntimeError)):
        probe.audit_training_rows(rows, prompts, quarantine_path=ledger)


def test_cli_writes_completed_panel_from_synthetic_logits(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    cells = probe.select_cells()
    prompts = [{"id": f"fixture-{i}", "text": f"task {i}", "answer": "A", "source": "fixture"}
               for i in range(20)]
    monkeypatch.setattr(probe, "build_prompts", lambda: prompts)
    monkeypatch.setattr(probe, "pin_physical_cores", lambda: [0])
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: 1)
    monkeypatch.setattr(probe, "fetch_inputs",
                        lambda *_: ({name: i for i, name in enumerate(cells.values())}, None, {}))
    monkeypatch.setattr(probe, "audit_training_rows", lambda *_: {"eligible_rows": 1})
    state = SimpleNamespace(active=None)
    monkeypatch.setattr(probe, "load_backbone", lambda: (None, state, state))
    monkeypatch.setattr(probe, "read_adapter", lambda _, checkpoint: checkpoint)
    monkeypatch.setattr(probe, "activate_cell", lambda adapter, i: setattr(adapter, "active", i))
    monkeypatch.setattr(probe, "encode_prompt", lambda _, p: ([int(p["id"].split("-")[1])], [0]))

    seen = []

    def logits(model, header, answer):
        seen.append((header[0], model.active))
        return torch.eye(4)[model.active].reshape(1, 4) * 7

    monkeypatch.setattr(probe, "answer_logits", logits)
    assert probe.main(["--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "results.json").read_text())
    assert seen == [(i, j) for i in range(20) for j in range(4)]
    assert report["status"] == "MEASURED" and report["blocker"] is None
    assert report["verdict"] == "DIFFERENTIATED" and report["headline_median_jsd_bits"] > 0.9
    assert len(report["pairs"]) == 6
    assert all(p["token_count"] == 20 and p["argmax_disagreement_rate"] == 1 for p in report["pairs"])
    assert report["cells"] == cells and report["prompts"] == prompts
    assert report["threads_used"] == 1 and report["thread_setting"] == "torch.set_num_threads"
    assert report["store_revision"] == "71f3b5baad9042e785bca254e0190cbebb7de60f"
    stdout = capsys.readouterr().out
    assert "DIFFERENTIATED" in stdout and format(report["headline_median_jsd_bits"], ".10g") in stdout
