# J3: strict web checker (frozen spec)

**Objective:** every web kind's check rejects a dump-style answer, failing closed, before any new web-kind training (g82), with regression tests built from the two historical incidents.
**Non-Goals:** no change to what an honest answer needs to pass; no re-scoring of past generations; no training.
**Fake-Success:** a "fix" that only some web kinds apply, a test that never feeds a real kind's check a dump, or a claim of new code where the fix already exists.

## State before this PR
The fix itself landed on `main` in PR #1, as eval_v2 (`training/kinds/_common.py`: `_dumped`, `_states`, `_v2`, `DUMP`).
- An answer that holds page, HTML or Wikidata-JSON markers, or more numbers than an honest answer of its kind could, fails.
- So does a file of that shape.
- Each check records both its old (v1) and new (v2) verdict.

The repo has **11** network kinds (`NETWORK = True`). They fall into two groups:

| Standard | Kinds | How a dump fails |
|---|---|---|
| eval_v2 answer shape | `h_web`, `h_walk`, `h_age`, `h_since`, `h_two`, `m_born`, `m_licence`, `m_pypi`, `m_csv` | dump markers, or too many numbers, in the answer (or, for `m_csv`, in the CSV) |
| exact structure | `h_quotes`, `h_table` | the saved file must equal the expected content (`authors.json` the exact author counts; `versions.md` exactly the packages' rows, in order) |

## What this PR adds (tests only)
- **Regression tests from the incidents.**
  - **Seed 10003306** (g34, `h10003306_01`, the Platte River, Wikidata Q655754): an answer of many numbers, one of them the right value, must fail.
  - **Seed 30004256:** a page or JSON dump with Wikidata markers, holding the right value, must fail.
- **A dump fed to every network kind.** Each of the 11 is given a dump-style answer holding the right values, with its network calls faked. Each must reject it. For the 9 eval_v2 kinds, the v1 tag must show the old check **would** have passed it. That proves the dump really contained the answer, and that only the new rule stops it.
- **A classification guard.** Every network kind must be in exactly one of the two groups above. A network kind added later fails the suite until it is classified.

## Fail-closed
A check that raises counts as a failed task (`training/exam.sit_one`: "a check that cannot be made is a failed task"). A test pins that clause.
