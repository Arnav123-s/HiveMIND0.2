"""Gate 0 raw, blinded capture; no scoring."""
import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import secrets
import sys
import urllib.request
import urllib.error
from pathlib import Path

# Supplied fast_gate.py v1.2.4 (723f223), server client.
# ====================================================================================
# Server clients. Interface:
#   health() -> bool
#   set_adapter(adapter) -> None (globally select the LoRA adapter via
#       POST /lora-adapters; adapter=None = bare base; raises InfraError)
#   adapter_readback() -> [{"id","scale","path"}] (v1.2.2: raises InfraError
#       when unreadable or malformed — switches fail closed on it)
#   stream(adapter, prompt, cap, slot, temperature, seed, cache_prompt)
#       -> iterator of (piece, is_final, stats) ; stats on the final item carries
#          {"tokens": int, "prompt_tokens": int, "finish": "eos"|"cap"|...}
#       raises InfraError on any transport/server failure.
#   erase_slot(slot) -> None (flush a slot's KV via /slots/{id}?action=erase;
#       used on adapter switches)
# ====================================================================================
class InfraError(Exception):
    """A transport/server failure. `detail` carries the full diagnostic
    string (exception type + message, and for HTTP failures the status code
    and a response-body excerpt) — v1.2.1: an INFRA failure must never lose
    its underlying error, so the detail is persisted on the row.
    v1.2.2: `operation` / `endpoint` name what was being attempted when it
    failed (adapter_switch, adapter_readback, slot_erase, completion,
    stream, ...) so an attempt record can say WHERE it died, not just how."""

    def __init__(self, message, detail=None, operation=None, endpoint=None):
        super().__init__(message)
        self.detail = detail if detail is not None else str(message)
        self.operation = operation
        self.endpoint = endpoint


def _read_error_body(e, limit=8192):
    """Read at most `limit` bytes of an HTTP error body (v1.2.2). Returns
    (text, read_error): whatever partial body was obtained, and — when the
    read itself failed — that failure's own description. The v1.2.1 code
    read the WHOLE body before truncating and discarded a failed read's
    exception along with any partial body (audit finding).
    v1.2.3: the read stops at EXACTLY `limit` bytes (the loop previously
    admitted limit+1), and when the failing read is an IncompleteRead the
    partial bytes it carried are kept in the returned body — they are
    often the whole diagnosis (loop-close audit, partial items)."""
    chunks, total, read_err = [], 0, None
    try:
        while total < limit:
            chunk = e.read(min(4096, limit - total))
            if not chunk:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", "replace")
            chunks.append(chunk)
            total += len(chunk)
    except Exception as re_:  # noqa: BLE001 - the read failure IS evidence
        read_err = f"{type(re_).__name__}: {re_}"
        partial = getattr(re_, "partial", None)
        if partial:
            if isinstance(partial, str):
                partial = partial.encode("utf-8", "replace")
            chunks.append(partial)
    raw = b"".join(chunks)[:limit]
    return raw.decode("utf-8", "replace"), read_err


def describe_error(e):
    """The diagnostic detail string for an exception: type + message, plus
    — for HTTP errors — the status code and up to ~500 chars of the
    response body. An InfraError that already carries a detail returns it
    unchanged. v1.2.2: the body read is bounded (_read_error_body) and a
    failed read keeps its own exception in the detail; non-HTTP failures
    keep their type, message and (for URLError) reason — no failure is
    ever flattened to a bare 'HTTP error'."""
    if isinstance(e, InfraError) and e.detail:
        return e.detail
    parts = [f"{type(e).__name__}: {e}"]
    if isinstance(e, urllib.error.HTTPError):
        parts.append(f"HTTP status {e.code}")
        body, read_err = _read_error_body(e)
        if body:
            parts.append(f"response body: {body[:500]}")
        if read_err:
            parts.append(f"response body read failed: {read_err}")
    elif isinstance(e, urllib.error.URLError) and getattr(e, "reason", None):
        parts.append(f"reason: {e.reason}")
    return " | ".join(parts)


def _readback_mismatch(adapter, lora_ids, readback, expected_paths=None):
    """Compare a server's reported adapter state against the switch that was
    requested. `readback` is the normalized form: a list of
    {"id": int, "scale": float, "path": str|None}. Returns None when the
    active set matches the request exactly, else a description carrying
    the readback itself — the caller turns it into an INFRA failure with
    this as its detail.

    v1.2.2 strictness (audit section 2): the comparison NEVER raises and
    NEVER filters evidence away — a malformed entry is a mismatch
    description, a NEGATIVE scale counts as active evidence (the v1.2.1
    `scale > 0` filter let target 1.0 + other -1.0 pass, and a bad scale
    value crashed out of the comparison entirely), and when
    `expected_paths` binds ids to adapter FILES, a readback entry serving
    a different file under an id is a mismatch — matching ids alone do
    not establish adapter identity.
    v1.2.3 (loop-close audit, blocker 1): numeric overflow (int(infinity))
    is a mismatch description too — it previously escaped as an
    OverflowError with no INFRA record — and a bound path the server OMITS
    from a later readback is a mismatch, not a skip: once an id is bound
    to a file, every readback must account for that file."""
    raw = json.dumps(readback, default=str)[:500]
    try:
        entries = [(int(en["id"]), float(en["scale"]), en.get("path"))
                   for en in readback]
    except (TypeError, ValueError, KeyError, AttributeError,
            OverflowError) as e:
        return (f"adapter readback unparseable for requested {adapter!r}: "
                f"{type(e).__name__}: {e}; readback={raw}")
    active = {i: s for i, s, _p in entries if s != 0.0}
    expected = {} if adapter is None else {lora_ids[adapter]: 1.0}
    problems = []
    if set(active) != set(expected):
        problems.append(f"active set {active} != expected {expected}")
    elif any(abs(active[i] - s) > 1e-6 for i, s in expected.items()):
        problems.append(f"active scales {active} != expected {expected}")
    if expected_paths:
        served = {i: p for i, _s, p in entries}
        for i, want in expected_paths.items():
            if want is None:
                continue
            got = served.get(i)
            if got is None:
                problems.append(f"adapter id {i} readback omits the file "
                                f"it is bound to (expected {want!r})")
            elif str(got) != str(want):
                problems.append(f"adapter id {i} serves file {got!r}, "
                                f"expected {want!r}")
    if problems:
        return (f"adapter readback mismatch: requested {adapter!r} "
                f"({' ; '.join(problems)}); readback={raw}")
    return None


class LlamaServerClient:
    """Talks to a stock ik_llama.cpp llama-server over HTTP.

    Adapter switching uses the mechanism verified on the pinned build by live
    probe (2026-12-01): POST /lora-adapters with the full id/scale list
    (target at 1.0, everything else 0.0; empty list = bare base) — the same
    semantics as gate0_run.swap_adapter. No restart is needed and the output
    verifiably changes with the adapter. The switch is GLOBAL (all slots), so
    the runner only ever runs one adapter's generations at a time: batched
    batches are single-adapter by construction, and Stage 0 groups its
    concurrent pass by adapter. stream() therefore sends NO per-request lora
    payload — set_adapter() must have selected the adapter first.

    Adapter-switch correctness rule (consult rank 2, load-bearing): whenever
    the adapter requested on a slot differs from the adapter that slot last
    served, the runner calls erase_slot() and passes cache_prompt=False for
    the next request on that slot. llama-server otherwise silently reuses
    prompt KV cached under the previous adapter and contaminates the new
    arm's outputs.
    """

    def __init__(self, base_url, lora_ids, timeout=1800, expected_paths=None):
        self.base = base_url.rstrip("/")
        self.lora_ids = lora_ids
        self.timeout = timeout
        self.last_adapter_readback = None  # normalized readback of last switch
        # v1.2.2: adapter id -> adapter FILE binding. Seeded by the caller
        # and/or learned from the server's own readback at gate start
        # (run_gate); enforced on every readback thereafter — an id that
        # suddenly serves a different file is a different adapter, whatever
        # its scale says.
        self.adapter_paths = {int(k): v for k, v in
                              (expected_paths or {}).items()}
        self.last_health_detail = None     # describe_error of last health failure
        self.last_identity_detail = None   # v1.2.3: describe_error of the last
                                           # served_identity probe failure

    def _post(self, path, payload):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=self.timeout)

    def health(self):
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=30) as r:
                ok = r.status == 200
                if not ok:
                    self.last_health_detail = f"HTTP status {r.status}"
                return ok
        except Exception as e:
            # v1.2.2: the failure's diagnostic is kept, not flattened to a
            # bare False the caller can only report as "health check failed".
            self.last_health_detail = describe_error(e)
            return False

    def served_identity(self):
        """The identity of the model the server is ACTUALLY serving, read back
        from the server itself (v1.2, audit #4): /props' model path/alias,
        falling back to the first /v1/models id. Returns None when the server
        offers neither — the caller then falls back to the caller-supplied
        base id, and the ledger key records that weaker identity."""
        try:
            with urllib.request.urlopen(self.base + "/props", timeout=30) as r:
                props = json.loads(r.read())
            ident = props.get("model_path") or props.get("model_alias") or \
                props.get("model")
            if ident:
                return str(ident)
        except Exception as e:
            # v1.2.3: a failed identity probe is recorded, not swallowed —
            # run_gate surfaces it in run_config.json when the run falls
            # back to the caller-supplied identity.
            self.last_identity_detail = describe_error(e)
        try:
            with urllib.request.urlopen(self.base + "/v1/models", timeout=30) as r:
                data = json.loads(r.read())
            models = data.get("data") or []
            if models and models[0].get("id"):
                return str(models[0]["id"])
        except Exception as e:
            self.last_identity_detail = describe_error(e)
        return None

    def adapter_readback(self):
        """Read back which adapters the server reports as loaded/active
        (GET /lora-adapters), normalized to [{"id": int, "scale": float,
        "path": str|None}] and stored on last_adapter_readback.

        v1.2.2 FAIL-CLOSED (audit section 2): the v1.2.1 version returned
        None on any transport error and the switch then PASSED unverified
        — a readback timeout let a switch succeed while the previous
        adapter was still active. Now an unreadable readback RAISES
        InfraError, and a malformed payload (not a list / object with an
        'adapters' list; entries without a parseable id+scale) raises too:
        unverifiable is failed, never passed. An empty dict is malformed,
        not an empty adapter list."""
        try:
            with urllib.request.urlopen(self.base + "/lora-adapters",
                                        timeout=30) as r:
                data = json.loads(r.read())
        except Exception as e:
            detail = f"adapter readback failed: {describe_error(e)}"
            raise InfraError(detail,
                             detail=detail, operation="adapter_readback",
                             endpoint="GET /lora-adapters")
        if isinstance(data, list):
            entries = data
        elif isinstance(data, dict) and isinstance(data.get("adapters"), list):
            entries = data["adapters"]
        else:
            detail = (f"adapter readback malformed: expected a list or an "
                      f"object with an 'adapters' list, got "
                      f"{json.dumps(data, default=str)[:300]}")
            raise InfraError(detail, detail=detail,
                             operation="adapter_readback",
                             endpoint="GET /lora-adapters")
        norm = []
        seen_ids = set()
        for en in entries:
            try:
                path = en.get("path")
                raw_id, raw_scale = en["id"], en["scale"]
                # v1.2.3 (loop-close audit, blocker 1): the parser is the
                # trust boundary for adapter identity — ids must be exact
                # integers (a fractional id previously truncated silently
                # via int()), scales must be finite numbers (a "NaN" scale
                # previously passed and compared as neither active nor
                # inactive), and an id may appear at most once (duplicate
                # entries previously collapsed unpredictably downstream).
                if isinstance(raw_id, bool) or \
                        not isinstance(raw_id, (int, float)) or \
                        (isinstance(raw_id, float) and
                         (not math.isfinite(raw_id) or
                          raw_id != int(raw_id))):
                    raise ValueError(f"adapter id {raw_id!r} is not an "
                                     f"integer")
                # v1.2.4 (loop-close audit of v1.2.3): a JSON integer
                # scale of 10**400 makes float() raise OverflowError,
                # which is in the except set below — it fails closed as
                # an unparseable-entry INFRA record like the rest.
                if isinstance(raw_scale, bool) or \
                        not isinstance(raw_scale, (int, float)) or \
                        not math.isfinite(float(raw_scale)):
                    raise ValueError(f"adapter scale {raw_scale!r} is not "
                                     f"a finite number")
                idv = int(raw_id)
                if idv in seen_ids:
                    raise ValueError(f"duplicate adapter id {idv} in "
                                     f"readback")
                seen_ids.add(idv)
                norm.append({"id": idv,
                             "scale": float(raw_scale),
                             "path": str(path) if path is not None else None})
            except (TypeError, ValueError, KeyError, AttributeError,
                    OverflowError) as e:
                detail = (f"adapter readback entry unparseable: "
                          f"{type(e).__name__}: {e}; entry="
                          f"{json.dumps(en, default=str)[:300]}")
                raise InfraError(detail, detail=detail,
                                 operation="adapter_readback",
                                 endpoint="GET /lora-adapters")
        self.last_adapter_readback = norm
        return norm

    def set_adapter(self, adapter):
        """Globally select the active LoRA adapter via POST /lora-adapters
        (verified mechanism). adapter=None unloads all adapters (bare base).
        The switch is verified by readback: after the POST, the server's
        reported active adapters must match the request AND the recorded
        id->file binding, else the switch is an InfraError whose detail
        carries the readback. v1.2.2: a readback that cannot be obtained
        at all fails the switch too (fail closed) — it no longer returns
        normally on an unverified switch.
        Raises InfraError on any failure, like every other transport call."""
        if adapter is None:
            body = []
        else:
            if adapter not in self.lora_ids:
                raise InfraError(
                    f"unknown adapter {adapter!r} (no lora id configured)",
                    operation="adapter_switch", endpoint="POST /lora-adapters")
            target = self.lora_ids[adapter]
            body = [{"id": i, "scale": 1.0 if i == target else 0.0}
                    for i in sorted(set(self.lora_ids.values()))]
        try:
            with self._post("/lora-adapters", body) as r:
                r.read()
        except InfraError:
            raise
        except Exception as e:
            detail = describe_error(e)
            raise InfraError(f"adapter switch to {adapter!r} failed: {detail}",
                             detail=detail, operation="adapter_switch",
                             endpoint="POST /lora-adapters")
        readback = self.adapter_readback()
        mismatch = _readback_mismatch(adapter, self.lora_ids, readback,
                                      expected_paths=self.adapter_paths)
        if mismatch:
            raise InfraError(mismatch, detail=mismatch,
                             operation="adapter_readback",
                             endpoint="GET /lora-adapters")

    def erase_slot(self, slot):
        """Flush a slot's KV. v1.2.2: the route is /slots/{id} (PLURAL) —
        the v1.2.1 client called /slot/{id}, which upstream ik_llama.cpp
        does not register at all; upstream registers the plural route
        ONLY when the server is launched with a slot-save path, so a 404
        here names that likely missing configuration in its detail. The
        run config records the launch requirement (run_gate).
        v1.2.3: the success body is VERIFIED, not discarded (loop-close
        audit, partial items). The pinned build answers a successful
        erase with {"id_slot": <slot>, "n_erased": <count>} (confirmed
        against the real server, 2026-12-02 reproduction): the ack must
        name the REQUESTED slot and carry a non-negative integer count.
        A mismatched ack, a malformed body, or an empty body is an
        InfraError — an erase whose effect is unconfirmed leaves the
        slot's state unknown, exactly like a failed erase.
        v1.2.4 (loop-close audit of v1.2.3, the release fix): a JSON null
        body parses successfully to None — the old `if ack is not None:`
        guard skipped ALL validation for it, so a null acknowledgment
        counted as a verified erase. The guard is now `if problem is
        None:`, sending every successfully parsed value, null included,
        through the object check below."""
        endpoint = f"POST /slots/{slot}?action=erase"
        try:
            req = urllib.request.Request(
                f"{self.base}/slots/{slot}?action=erase",
                data=b"", headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
        except Exception as e:  # best-effort but never silent: caller logs it
            detail = describe_error(e)
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                detail += (f" | no /slots/{slot} erase route on this "
                           "server: upstream ik_llama.cpp registers it "
                           "only when the server is launched with a "
                           "slot-save path (--slot-save-path) — the "
                           "pinned server was likely launched without one")
            raise InfraError(f"slot erase failed for slot {slot}: {detail}",
                             detail=detail, operation="slot_erase",
                             endpoint=endpoint)
        ack_text = raw.decode("utf-8", "replace").strip() if raw else ""
        problem = None
        if not ack_text:
            problem = "empty acknowledgment body (erase unconfirmed)"
        else:
            try:
                ack = json.loads(ack_text)
            except ValueError:
                ack = None
                problem = f"acknowledgment is not JSON: {ack_text[:200]!r}"
            if problem is None:
                if not isinstance(ack, dict):
                    problem = (f"acknowledgment is not an object: "
                               f"{ack_text[:200]!r}")
                elif ack.get("id_slot") != slot or \
                        isinstance(ack.get("id_slot"), bool):
                    problem = (f"acknowledgment names slot "
                               f"{ack.get('id_slot')!r}, erase was "
                               f"requested for slot {slot}")
                else:
                    n_erased = ack.get("n_erased")
                    if isinstance(n_erased, bool) or \
                            not isinstance(n_erased, int) or n_erased < 0:
                        problem = (f"acknowledgment carries no valid "
                                   f"n_erased count: {ack_text[:200]!r}")
        if problem:
            detail = f"slot erase for slot {slot} unconfirmed: {problem}"
            raise InfraError(detail, detail=detail,
                             operation="slot_erase", endpoint=endpoint)

    def stream(self, adapter, prompt, cap, slot, temperature, seed, cache_prompt):
        # No per-request lora payload: the adapter is selected globally via
        # set_adapter() (the verified mechanism) before this call.
        payload = {"prompt": prompt, "n_predict": cap, "temperature": temperature,
                   "seed": seed, "stream": True, "cache_prompt": cache_prompt,
                   "id_slot": slot}
        try:
            resp = self._post("/completion", payload)
        except InfraError:
            raise
        except Exception as e:
            detail = describe_error(e)
            raise InfraError(f"completion request failed: {detail}",
                             detail=detail, operation="completion",
                             endpoint="POST /completion")
        n_pieces = 0
        event_name = None
        try:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("event:"):
                    # SSE named event: it qualifies the NEXT data frame.
                    event_name = line[len("event:"):].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                payload_text = line[5:].strip()
                # v1.2.2 (audit section 1): SSE evidence is never silently
                # skipped. A malformed data line or an error frame ends the
                # generation as INFRA with the offending content in the
                # detail — v1.2.1 `continue`d past both, so a stream could
                # end with no output and no diagnostic either.
                try:
                    obj = json.loads(payload_text)
                except ValueError:
                    detail = (f"malformed SSE data line from server: "
                              f"{payload_text[:200]!r}")
                    raise InfraError(detail, detail=detail,
                                     operation="stream",
                                     endpoint="POST /completion")
                if not isinstance(obj, dict):
                    detail = (f"malformed SSE frame (not an object): "
                              f"{payload_text[:200]!r}")
                    raise InfraError(detail, detail=detail,
                                     operation="stream",
                                     endpoint="POST /completion")
                # v1.2.3 (loop-close audit, partial items): a NAMED
                # `event: error` frame is an error even when its data
                # carries a message without an "error" key — v1.2.2 only
                # checked the key, so such a frame followed by a normal
                # stop scored PASS with zero failure events.
                if event_name == "error" or obj.get("error"):
                    err_obj = obj.get("error") or obj.get("message") or \
                        payload_text
                    detail = (f"server sent an SSE error frame: "
                              f"{json.dumps(err_obj, default=str)[:500]}")
                    raise InfraError(detail, detail=detail,
                                     operation="stream",
                                     endpoint="POST /completion")
                event_name = None
                piece = obj.get("content", "")
                # v1.2.3: frame fields are validated BEFORE anything is
                # yielded — a non-string content piece previously escaped
                # at the caller's piece.strip() with no row and no event.
                if not isinstance(piece, str):
                    detail = (f"malformed SSE frame: content is "
                              f"{type(piece).__name__}, expected a string: "
                              f"{payload_text[:200]!r}")
                    raise InfraError(detail, detail=detail,
                                     operation="stream",
                                     endpoint="POST /completion")
                if obj.get("stop"):
                    t = obj.get("timings", {})
                    stats = {"tokens": t.get("predicted_n", 0),
                             "prompt_tokens": t.get("prompt_n", 0),
                             "finish": "cap" if t.get("predicted_n", 0) >= cap else "eos"}
                    yield piece, True, stats
                    return
                if piece:
                    n_pieces += 1
                    yield piece, False, None
        except InfraError:
            raise
        except Exception as e:
            detail = describe_error(e)
            raise InfraError(f"stream broke: {detail}", detail=detail,
                             operation="stream", endpoint="POST /completion")
        finally:
            # v1.2 (B3 residual): explicitly close the response on every exit
            # path — a broken or halted stream must not leave the slot's
            # server-side state dangling for the next request.
            try:
                resp.close()
            except Exception:
                pass
        detail = (f"stream ended without a stop object "
                  f"({n_pieces} content pieces received)")
        raise InfraError(detail, detail=detail, operation="stream",
                         endpoint="POST /completion")


# Capture layer. Adapter selection is serial and exclusively owned by this run.
MEMBERS = ("trunk", "sources", "code", "data", "words")
ARMS = ("B0", *MEMBERS, "COLLECTIVE")
SEED = 42
CAP = 1024
TEMPERATURE = 0
SLOT = 0
CACHE_PROMPT = False


def load_panel(exam_py):
    """Load trusted runtime exam Python; retain only id and bare prompt."""
    path = Path(exam_py).resolve()
    spec = importlib.util.spec_from_file_location("_gate0_exam", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
        rows = module.held_exam(per=3)
    finally:
        sys.path.pop(0)
    tasks = []
    seen = set()
    for row in rows:
        if isinstance(row, dict):
            tid, prompt = row["id"], row["prompt"]
        else:
            tid, _, _, prompt, _ = row
        if not isinstance(tid, str) or not isinstance(prompt, str) or tid in seen:
            raise ValueError("Invalid or duplicate task id / prompt")
        seen.add(tid)
        tasks.append((tid, prompt))
    if len(tasks) != 30:
        raise ValueError("Expected 30 tasks from held_exam(per=3)")
    return tasks


def member_paths(directory):
    """Exactly five GGUFs, with the role as the filename's terminal component."""
    files = sorted(Path(directory).resolve().glob("*.gguf"))
    if len(files) != len(MEMBERS):
        raise ValueError("Expected exactly five member GGUF files")
    paths = {}
    for i, name in enumerate(MEMBERS):
        matches = [p for p in files if p.is_file() and
                   re.search(r"(?:^|[0-9+._-])" + name + r"$", p.stem)]
        if len(matches) != 1:
            raise ValueError("Cannot uniquely bind all five member files")
        paths[i] = str(matches[0].resolve())
    if len(set(paths.values())) != len(MEMBERS):
        raise ValueError("Member files are not one-to-one")
    return paths


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def append_json(path, obj):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=True) + "\n")


def collective_select(first, second, third):
    """Exact text agreement only. None denotes unavailable, not empty text."""
    if first is None or second is None:
        return None, "infra-failure"
    if first == second:
        return first, "agreed"
    if third is None:
        return None, "infra-failure"
    if third == first:
        return first, "code-matched-trunk"
    if third == second:
        return second, "code-matched-sources"
    return None, "no-consensus"


def routing_consistency(first, second, third, selected, route, code_called):
    """Audit capture routing, never the content or correctness of an answer.

    Independently compare the selected card text to the witness bytes. Missing
    witnesses are infrastructure outcomes, not members of the disagreement set.
    """
    def raw(text):
        return None if text is None else text.encode("utf-8")

    a, b, c, answer = map(raw, (first, second, third, selected))
    disagreement = a is not None and b is not None and a != b
    if a is None or b is None:
        valid = not code_called and c is None and answer == b"" and route == "infra-failure"
    elif not disagreement:
        valid = not code_called and c is None and answer == a == b and route == "agreed"
    elif c is None:
        valid = code_called and answer == b"" and route == "infra-failure"
    elif c == a:
        valid = code_called and answer == c == a and route == "code-matched-trunk"
    elif c == b:
        valid = code_called and answer == c == b and route == "code-matched-sources"
    else:
        valid = code_called and answer == b"" and route == "no-consensus"
    return {"passed": valid, "byte_disagreement": disagreement,
            "frozen_rule_evaluable": a is not None and b is not None and
            (not disagreement or c is not None)}


class Capture:
    def __init__(self, client, out):
        self.client = client
        self.out = out
        self.tasks_done = self.generations = self.failures = 0
        self.serial = 0

    def progress(self):
        print(f"tasks done: {self.tasks_done}; generations done: {self.generations}; "
              f"failures so far: {self.failures}", flush=True)

    def identity_first(self, base_id=None):
        identity = self.client.served_identity()
        healthy = self.client.health()
        try:
            with urllib.request.urlopen(self.client.base + "/props", timeout=30) as response:
                props = json.loads(response.read())
            settings = props.get("default_generation_settings")
        except Exception as exc:
            raise InfraError(f"Initial props readback failed: {describe_error(exc)}") from exc
        readback = self.client.adapter_readback()
        write_json(self.out / "records/initial_readback.json", {
            "served_identity": identity, "health": healthy,
            "default_generation_settings": settings,
            "adapter_readback": readback,
        })
        if identity is None or (base_id is not None and identity != base_id):
            raise InfraError("Initial base identity missing or mismatched")
        if not healthy:
            raise InfraError("Initial server health check failed")
        expected = self.client.adapter_paths
        if {entry["id"]: entry["path"] for entry in readback} != expected:
            raise InfraError("Initial adapter file binding mismatch")
        mismatch = _readback_mismatch(None, self.client.lora_ids, readback, expected)
        if mismatch:
            raise InfraError(mismatch)

    def capture(self, tid, prompt, label, adapter, retry_budget):
        """Cold switch before every attempt; retain even partial failed streams."""
        self.serial += 1
        request_id = f"R{self.serial:06d}"
        for attempt in (1, 2):
            row = {
                "task_id": tid, "label": label, "request_id": request_id,
                "effective_prompt_hash": digest(prompt.encode("utf-8")),
                "temperature": TEMPERATURE, "seed": SEED, "cap": CAP,
                "cache_prompt": CACHE_PROMPT, "adapter_readback": None,
                "slot_erase_confirmed": False, "clean_context_confirmed": False,
                "generation_completed": False,
                "finish": None, "tokens": None, "prompt_tokens": None,
                "attempt": attempt, "failure_detail": None,
                "generation_requested": False,
            }
            pieces = []
            self.client.last_adapter_readback = None
            fatal = False
            try:
                self.client.set_adapter(adapter)
                self.client.erase_slot(SLOT)
                # The audited client's normal return means its erase ACK was
                # validated; an absent/malformed ACK raises InfraError.
                row["slot_erase_confirmed"] = True
                row["clean_context_confirmed"] = (
                    row["slot_erase_confirmed"] and row["cache_prompt"] is False)
                if not row["clean_context_confirmed"]:
                    raise InfraError("Clean context not confirmed: cache_prompt must be false",
                                     operation="clean_context")
                row["generation_requested"] = True
                for piece, final, stats in self.client.stream(
                        adapter, prompt, CAP, SLOT, TEMPERATURE, SEED, row["cache_prompt"]):
                    pieces.append(piece)
                    if final:
                        row.update(stats)
                # Completion (including cap, empty text or any quality of
                # answer) is terminal. Only InfraError can consume a retry.
                row["generation_completed"] = True
                row["status"] = "success"
            except InfraError as exc:
                self.failures += 1
                row.update(status="failure", failure_detail=exc.detail,
                           operation=exc.operation, endpoint=exc.endpoint)
                # A bare-base readback that could not establish all-off is a
                # run-level abort, not an answer to be graded.
                fatal = adapter is None and exc.operation == "adapter_readback"
            finally:
                row["adapter_readback"] = self.client.last_adapter_readback
                if row["generation_completed"]:
                    self.generations += 1
                text = "".join(pieces)
                row["attempt_file"] = f"{request_id}-{attempt}.json"
                write_json(self.out / "records" / row["attempt_file"],
                           {"raw_output": text, "status": row.get("status", "interrupted")})
                append_json(self.out / "records/requests.jsonl", row)
            if fatal:
                self.progress()
                raise InfraError("Bare-base adapter readback could not be verified")
            if row["status"] == "success":
                return text, request_id
            if not retry_budget[0] or attempt == 2:
                break
            retry_budget[0] -= 1
        return None, request_id


def run(server, members, tasks, out, *, shuffle_seed=None, base_id=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output directory must be empty")
    for directory in ("records", "mapping", "blinded.partial"):
        (out / directory).mkdir(mode=0o700)
    paths = member_paths(members)
    ids = dict(zip(MEMBERS, range(len(MEMBERS))))
    client = LlamaServerClient(server, ids, expected_paths=paths)
    capture = Capture(client, out)
    try:
        capture.identity_first(base_id)
    except InfraError as exc:
        write_json(out / "records/startup_failure.json", {"failure_detail": exc.detail})
        raise

    # The shuffle seed belongs only in the sealed mapping; revealing it would
    # allow the mapping to be reconstructed before reading.
    if shuffle_seed is None:
        shuffle_seed = secrets.randbits(128)
    rng = random.Random(shuffle_seed)
    mapping = {"shuffle_seed": shuffle_seed, "labels": {}}
    identical = {}
    for index, (tid, prompt) in enumerate(tasks, 1):
        order = list(ARMS)
        rng.shuffle(order)
        labels = {arm: f"T{index:02d}-ANS-{i}" for i, arm in enumerate(order, 1)}
        outputs = {}
        for arm in ARMS[:-1]:
            label = labels[arm]
            outputs[label], _ = capture.capture(
                tid, prompt, label, None if arm == "B0" else arm, [1])
        label = labels["COLLECTIVE"]
        budget = [1]
        first, first_id = capture.capture(tid, prompt, label, "trunk", budget)
        second, second_id = capture.capture(tid, prompt, label, "sources", budget)
        third = third_id = None
        if first is not None and second is not None and first != second:
            third, third_id = capture.capture(tid, prompt, label, "code", budget)
        selected, route = collective_select(first, second, third)
        # All unavailable text is rendered as an ordinary empty card; the
        # identical index must use these same displayed bytes.
        outputs[label] = selected if selected is not None else ""
        consistency = routing_consistency(first, second, third, outputs[label],
                                          route, third_id is not None)
        append_json(out / "records/collective.jsonl", {
            "task_id": tid, "label": label, "consistency": consistency,
            "selected_text": outputs[label],
            "route": route, "outcome": "NO_CONSENSUS" if route == "no-consensus" else route,
            "witnesses": {"trunk": {"raw_output": first, "request_id": first_id},
                          "sources": {"raw_output": second, "request_id": second_id},
                          "code": {"raw_output": third, "request_id": third_id}},
        })
        if not consistency["passed"]:
            raise InfraError("Capture routing consistency audit failed")
        groups = {}
        for arm in order:
            opaque = labels[arm]
            raw = outputs[opaque] if outputs[opaque] is not None else ""
            mapping["labels"][opaque] = arm
            write_json(out / "blinded.partial" / f"{opaque}.json",
                       {"task_id": tid, "prompt": prompt, "raw_output": raw})
            groups.setdefault(raw.encode("utf-8"), []).append(opaque)
        identical[tid] = [group for group in groups.values() if len(group) > 1]
        capture.tasks_done += 1
        capture.progress()

    write_json(out / "blinded.partial/identical_index.json", identical)
    mapping_path = out / "mapping/mapping.json"
    write_json(mapping_path, mapping)
    commitment = digest(mapping_path.read_bytes())
    records = out / "records"
    manifest_path = out / "records_manifest.json"
    write_json(manifest_path, {
        path.relative_to(records).as_posix(): digest(path.read_bytes())
        for path in sorted(records.rglob("*")) if path.is_file()
    })
    manifest_hash = digest(manifest_path.read_bytes())
    (out / "RECORDS_MANIFEST_HASH.txt").write_text(manifest_hash + "\n", encoding="ascii")
    (out / "MAPPING_COMMITMENT.txt").write_text(commitment + "\n", encoding="ascii")
    (out / "blinded.partial").rename(out / "blinded")
    print(commitment, flush=True)
    print(manifest_hash, flush=True)
    return commitment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--members", required=True, type=Path)
    parser.add_argument("--exam-py", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--base-id", help="Expected exact served model identity")
    args = parser.parse_args()
    try:
        run(args.server, args.members, load_panel(args.exam_py), args.out, base_id=args.base_id)
    except (InfraError, ValueError, OSError):
        # Diagnostics may identify an arm; the sealed records are for the
        # operator after the blind read, not the grading console.
        print("Capture aborted; inspect sealed records.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
