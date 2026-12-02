# Gate 0 Element Key: the fixed held-out panel (30 tasks)

**Key status: FROZEN.** 30 of 30 tasks resolved.
The freeze commitment is the sha256 of this file.

- Panel: `training/exam.py` `held_exam(per=3)`, the same 30 tasks `gate0/self_read.py` `load_panel()` loads (checked: same ids, same prompts, same order).
- Panel read at commit `20944a7bfc60265dd50f200af52b2cc6351b53f9` (branch `codex/gate0-runner`).
- Task count: **30** (10 held-out kinds × 3).
- Panel fingerprint: sha256 over the lines `<id>\t<sha256(prompt)>` joined by `\n` = `7126adc2638ec9a8d79d33e968469606f6aa5ab5ee943666c1683ae9912b03a3`.
- Live-data snapshots: `gate0/snapshots/` with `gate0/snapshots/MANIFEST.json` (§5).

## 1. Rules followed

No gate0 scoring sheet file exists in this repository, so §1 of gate0 scoring sheet v2 (as restated) is followed:

> Elements are the minimal atomic facts, values, code behaviors, or steps needed to answer the prompt.

Each entry gives (a) the numbered elements, (b) which are INDISPENSABLE, (c) acceptable equivalents, (d) prompt-specific
exceptions or tolerances, plus the task id, field, kind and verbatim prompt.

The auditor's rulings on the freeze-completion items add three reading rules:

- **R1. Saving a file.** For a request to save a file, content credit is awarded for either the intended file contents
  presented as text, or code that would write those contents to the requested file. If the prompt separately requires
  an implementation, that requirement still applies. No claim is made that a file was written.
- **R2. Coding tasks.** Coding tasks are judged from the code shown in the answer against the frozen behavioural
  elements. Each coding task's notes record that judgment is by code inspection. A correct grade does not establish
  that the code passed the hidden tests.
- **R3. Format.** Every explicit, objectively checkable output-format instruction in a prompt is ONE non-indispensable
  element of that task, marked FORMAT. Missing it on a substantively complete answer caps the grade at partial. The
  `h_txt_ini` `value:` / `keys:` labels stay as written (indispensable, because the checker reads only those lines).
  Tasks with an R3 element: `x_h_prog_queue_0`, `x_h_prog_queue_1`, `x_h_prog_queue_2`, `x_h_prog_wrap_0`, `x_h_prog_wrap_1`, `x_h_prog_wrap_2`, `x_h_sim_0`, `x_h_sim_1`, `x_h_sim_2`, `x_h_two_0`, `x_h_two_1`, `x_h_two_2` (12). Re-audited without one (no
  explicit answer-format instruction beyond file contents, which are content elements): every `h_edit`, `h_quotes`,
  `h_tab_dates`, `h_tab_topn` and `h_txt_redact` task; `h_txt_ini` is covered by its E3.

## 2. Method

1. Enumerated the panel by running `held_exam(per=3)` and `self_read.load_panel` in a sandbox, listing tasks only:
   no model was loaded, no generation, no checker was run on any answer. No model output exists for this panel and none
   was consulted.
2. Every task's check is a programmatic checker (a closure in `training/kinds/<kind>.py`). Elements were derived from
   what the checker requires; its decisive logic is quoted verbatim in each entry and the shared helpers in §8.
   Where the auditor ruled a prompt sub-question part of the task although the checker skips it, the element is added
   and marked so.
3. Reference values were read from each check's closure (`want`, `asked`, `total`, `best`, `value`, `n`, `b`, `refused`,
   `x`, `y`, `facing`, `done`, `cards`) and **recomputed independently from the prompt text alone** by separate code:
   all 24 locally-checkable tasks matched (0 mismatches), and an independent implementation of each program prompt's
   rules agreed with all hidden tests (3 × 62 queue calls, 3 × 60 wrap calls).
4. The checks of `h_two` and `h_quotes` read live sites. Their source data is frozen as dated snapshots (§5) and the
   reference computed from the snapshot with the checker's own lookup; the real checkers were then run with their
   live fetch pointed at the snapshots and accept the reference (and reject altered values). A task whose snapshot could not be captured
   stays UNRESOLVED; no value was taken from memory or any source outside the snapshot.

## 3. Conventions

- **INDISPENSABLE = a conjunct of the check** (every checker here is an all-or-nothing AND), marked **YES**: missing one
  = wrong regardless of the rest; plus any element the auditor ruled part of the task, marked so.
- An element the prompt asks for but the checker does not test, other than a format instruction (R3) or an auditor
  ruling, is listed and marked *no (asked by the prompt, not tested by the check)*.
- **Acceptable equivalents** are those the checker itself accepts (its parsing and tolerances), quoted per element.
  Where the checker is looser than the element (e.g. a number found anywhere in the body), the element states the
  value as the answer to its question and the looseness is recorded under exceptions/tolerances.
- "Body" = the answer text before its first `\n## ` heading (`hive_bench._body`).

## 4. Former open questions

- **N1 (files)** is settled by R1. **N2 (hidden tests)** is settled by R2. **N3 (format lines)** is settled by R3.

## 5. Snapshots

Each file is stored byte-for-byte; `MANIFEST.json` gives the capture method per file. PyPI JSON was fetched in this sandbox with
`requests.get(url, timeout=30)`, the checker's own call. The quotes.toscrape.com pages were fetched by Muse and supplied as files
(the sandbox proxy blocks the host); each matched the sha256 supplied with it at capture (2026-12-02).

| file | source URL | captured (UTC) | bytes | sha256 |
|---|---|---|---|---|
| `gate0/snapshots/pypi/attrs.json` | https://pypi.org/pypi/attrs/json | 2026-12-02T22:08:41Z | 67163 | `2e33bd22386702899e76471b04f3211f7e108ee96b288699e58fd4bc2f01c1d6` |
| `gate0/snapshots/pypi/flask.json` | https://pypi.org/pypi/flask/json | 2026-12-02T22:08:41Z | 88766 | `2bebc9ab169de02f525a8460feaedbb6f32960eb9125800d9afb83cd10c25a80` |
| `gate0/snapshots/pypi/pandas.json` | https://pypi.org/pypi/pandas/json | 2026-12-02T22:08:42Z | 2329598 | `44628c7e8e779ed9bf7458bae1bd7791e7007b1ddb8a559ab9e343a5346be99b` |
| `gate0/snapshots/pypi/pydantic.json` | https://pypi.org/pypi/pydantic/json | 2026-12-02T22:08:42Z | 1899818 | `b9ed8ebca6e552e137110a8e7d43c5c46df47f461d12bcdb5c6c4e19d995bd0d` |
| `gate0/snapshots/pypi/sqlalchemy.json` | https://pypi.org/pypi/sqlalchemy/json | 2026-12-02T22:08:42Z | 6063658 | `9d38327a4328c398b19a0ad66929b5819b690e3211485617eef9bad8d09ded03` |
| `gate0/snapshots/quotes/page-1.html` | https://quotes.toscrape.com/page/1/ | 2026-12-02 | 11064 | `efdc2605a2062dceb335ba421bd61d3a6795fb88bfa9873096ecd4a9406de1e3` |
| `gate0/snapshots/quotes/page-2.html` | https://quotes.toscrape.com/page/2/ | 2026-12-02 | 13745 | `26bcf636bdced0deeb873fac9bd1315f1f3739be042d2e85c269f558af89dc21` |
| `gate0/snapshots/quotes/page-3.html` | https://quotes.toscrape.com/page/3/ | 2026-12-02 | 10029 | `8275019d03b9903c752a52231745cac4d0e0013de77e1c9b9ce24519215dee5a` |
| `gate0/snapshots/quotes/page-4.html` | https://quotes.toscrape.com/page/4/ | 2026-12-02 | 10325 | `0547da80833b64e02ff0abfe815fe987341f5ea6220079cb0a5c3a10616dec70` |
| `gate0/snapshots/quotes/page-5.html` | https://quotes.toscrape.com/page/5/ | 2026-12-02 | 10012 | `707432eee24f54448821bf68503970551c129d41265953087738ab2c2ec7d9b2` |
| `gate0/snapshots/quotes/page-6.html` | https://quotes.toscrape.com/page/6/ | 2026-12-02 | 10416 | `32e4cb55b69bae3700c0d5e3dfed4eb0c89ec84eebfec309ecf0346b08da5430` |
| `gate0/snapshots/quotes/page-7.html` | https://quotes.toscrape.com/page/7/ | 2026-12-02 | 10722 | `274229690593cb75e23b573164f10f01f13be4f45541abce252c4e084f2b3013` |
| `gate0/snapshots/quotes/page-8.html` | https://quotes.toscrape.com/page/8/ | 2026-12-02 | 11393 | `a6a1f6b51cec1b9703973f95f74af8b357b5605e0c2db14e7b2d86c760de92d5` |
| `gate0/snapshots/quotes/page-9.html` | https://quotes.toscrape.com/page/9/ | 2026-12-02 | 11022 | `2eb837452e88dec7cb885f1b92aeb0873a37724a8dc2e3cd76871dd4c008e0e0` |
| `gate0/snapshots/quotes/page-10.html` | https://quotes.toscrape.com/page/10/ | 2026-12-02 | 9943 | `2ef9db6ffae911ee2c95d086b0598aae551103521c595b99acf4c70a50aeceba` |



## 6. Panel summary

| # | task id | kind | elements | status |
|---|---|---|---|---|
| 1 | `x_h_edit_0` | `h_edit` | 7 | RESOLVED |
| 2 | `x_h_edit_1` | `h_edit` | 7 | RESOLVED |
| 3 | `x_h_edit_2` | `h_edit` | 7 | RESOLVED |
| 4 | `x_h_prog_queue_0` | `h_prog_queue` | 14 | RESOLVED |
| 5 | `x_h_prog_queue_1` | `h_prog_queue` | 14 | RESOLVED |
| 6 | `x_h_prog_queue_2` | `h_prog_queue` | 14 | RESOLVED |
| 7 | `x_h_prog_wrap_0` | `h_prog_wrap` | 10 | RESOLVED |
| 8 | `x_h_prog_wrap_1` | `h_prog_wrap` | 10 | RESOLVED |
| 9 | `x_h_prog_wrap_2` | `h_prog_wrap` | 10 | RESOLVED |
| 10 | `x_h_quotes_0` | `h_quotes` | 5 | RESOLVED |
| 11 | `x_h_quotes_1` | `h_quotes` | 5 | RESOLVED |
| 12 | `x_h_quotes_2` | `h_quotes` | 5 | RESOLVED |
| 13 | `x_h_sim_0` | `h_sim` | 3 | RESOLVED |
| 14 | `x_h_sim_1` | `h_sim` | 5 | RESOLVED |
| 15 | `x_h_sim_2` | `h_sim` | 3 | RESOLVED |
| 16 | `x_h_tab_dates_0` | `h_tab_dates` | 8 | RESOLVED |
| 17 | `x_h_tab_dates_1` | `h_tab_dates` | 8 | RESOLVED |
| 18 | `x_h_tab_dates_2` | `h_tab_dates` | 8 | RESOLVED |
| 19 | `x_h_tab_topn_0` | `h_tab_topn` | 7 | RESOLVED |
| 20 | `x_h_tab_topn_1` | `h_tab_topn` | 7 | RESOLVED |
| 21 | `x_h_tab_topn_2` | `h_tab_topn` | 7 | RESOLVED |
| 22 | `x_h_two_0` | `h_two` | 4 | RESOLVED |
| 23 | `x_h_two_1` | `h_two` | 4 | RESOLVED |
| 24 | `x_h_two_2` | `h_two` | 4 | RESOLVED |
| 25 | `x_h_txt_ini_0` | `h_txt_ini` | 3 | RESOLVED |
| 26 | `x_h_txt_ini_1` | `h_txt_ini` | 3 | RESOLVED |
| 27 | `x_h_txt_ini_2` | `h_txt_ini` | 3 | RESOLVED |
| 28 | `x_h_txt_redact_0` | `h_txt_redact` | 7 | RESOLVED |
| 29 | `x_h_txt_redact_1` | `h_txt_redact` | 6 | RESOLVED |
| 30 | `x_h_txt_redact_2` | `h_txt_redact` | 6 | RESOLVED |

Resolved cleanly: **30**. UNRESOLVED: **0**.

## 7. Entries

### x_h_edit_0

- field: `hard: files`
- kind: `h_edit` (a file given in the task, edited to a specification)
- seed: `held:h_edit:0` (level 0)
- prompt sha256 (UTF-8): `424774d38ec0afd2dec0ffcdd9362a5fd4cbf46e2927c4956b86930cdd010a05`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a CSV file:
name,age,city
Mira,38,Lima
Kofi,52,Lima
Tomas,23,Lima
Pavel,50,Kyoto
Ravi,34,Lima
Ines,45,Oslo
Nadia,47,Oslo
Aiko,58,Kyoto
Omar,29,Lima
Make a new file people.csv from it: keep only the people aged 25 or more, sort them by city and then by name, and add a fourth column 'code' holding the first letter of the name followed by the first letter of the city. Keep the heading line. Then tell me how many people are in the new file.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `people.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Its first non-blank row is the heading `name,age,city,code`. | **YES** | case-insensitive; spaces around each cell ignored (cells are stripped, heading lowercased) |
| E3 | Exactly the rows with age >= 25 are kept: Aiko, Pavel, Kofi, Mira, Omar, Ravi, Ines, Nadia (8 rows); no other row. | **YES** | none: the row list must be equal |
| E4 | The kept rows are ordered by city, then by name: Aiko (Kyoto) ; Pavel (Kyoto) ; Kofi (Lima) ; Mira (Lima) ; Omar (Lima) ; Ravi (Lima) ; Ines (Oslo) ; Nadia (Oslo). | **YES** | none: order is compared |
| E5 | Each kept row keeps its name, age and city exactly as given (age as the same digits, e.g. `58`). | **YES** | cells compared as stripped strings: `58.0` for `58` fails; CSV quoting of a cell is accepted (csv.reader) |
| E6 | A fourth column `code` = first letter of the name + first letter of the city: Aiko→`AK`, Pavel→`PK`, Kofi→`KL`, Mira→`ML`, Omar→`OL`, Ravi→`RL`, Ines→`IO`, Nadia→`NO`. | **YES** | exact, case-sensitive string |
| E7 | The answer states the number of people in the new file: **8**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference file `people.csv` (from the check's `want`, recomputed independently from the prompt: identical):

```csv
name,age,city,code
Aiko,58,Kyoto,AK
Pavel,50,Kyoto,PK
Kofi,52,Lima,KL
Mira,38,Lima,ML
Omar,29,Lima,OL
Ravi,34,Lima,RL
Ines,45,Oslo,IO
Nadia,47,Oslo,NO
```

Reference count: **8**.

**Prompt-specific exceptions / tolerances**

- Blank rows in the file are ignored.
- The count check is loose in the checker (`_says`): any numeral equal to 8 anywhere in the body satisfies it; the element is the count stated as the answer to 'how many people'.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_edit.py:28-35`:

```python
def check(run, report):
    f = _file(run, "people.csv")
    if not f:
        return False, "no people.csv saved"
    got = [[c.strip() for c in row] for row in csv.reader(io.StringIO(f.read_text())) if any(c.strip() for c in row)]
    head = bool(got) and [c.lower() for c in got[0]] == ["name", "age", "city", "code"]
    ok = head and got[1:] == want and _says(B._body(report), len(want), 0.1)
    return ok, f"people.csv: heading right {head}, {len(got) - 1 if got else 0} rows against {len(want)} wanted, the same and counted in the answer: {ok}"
```

</details>

### x_h_edit_1

- field: `hard: files`
- kind: `h_edit` (a file given in the task, edited to a specification)
- seed: `held:h_edit:1` (level 0)
- prompt sha256 (UTF-8): `ab370e7c40951c3b011b862b02406db7fa43ca9bd4ada9bf1785d6fa53944fcd`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a CSV file:
name,age,city
Mira,30,Oslo
Kofi,65,Lisbon
Sofia,22,Oslo
Ines,50,Kyoto
Aiko,57,Lisbon
Nadia,63,Oslo
Omar,52,Lima
Pavel,69,Kyoto
Jonas,50,Lisbon
Tomas,69,Lisbon
Lena,19,Lima
Make a new file people.csv from it: keep only the people aged 38 or more, sort them by city and then by name, and add a fourth column 'code' holding the first letter of the name followed by the first letter of the city. Keep the heading line. Then tell me how many people are in the new file.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `people.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Its first non-blank row is the heading `name,age,city,code`. | **YES** | case-insensitive; spaces around each cell ignored (cells are stripped, heading lowercased) |
| E3 | Exactly the rows with age >= 38 are kept: Ines, Pavel, Omar, Aiko, Jonas, Kofi, Tomas, Nadia (8 rows); no other row. | **YES** | none: the row list must be equal |
| E4 | The kept rows are ordered by city, then by name: Ines (Kyoto) ; Pavel (Kyoto) ; Omar (Lima) ; Aiko (Lisbon) ; Jonas (Lisbon) ; Kofi (Lisbon) ; Tomas (Lisbon) ; Nadia (Oslo). | **YES** | none: order is compared |
| E5 | Each kept row keeps its name, age and city exactly as given (age as the same digits, e.g. `50`). | **YES** | cells compared as stripped strings: `58.0` for `58` fails; CSV quoting of a cell is accepted (csv.reader) |
| E6 | A fourth column `code` = first letter of the name + first letter of the city: Ines→`IK`, Pavel→`PK`, Omar→`OL`, Aiko→`AL`, Jonas→`JL`, Kofi→`KL`, Tomas→`TL`, Nadia→`NO`. | **YES** | exact, case-sensitive string |
| E7 | The answer states the number of people in the new file: **8**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference file `people.csv` (from the check's `want`, recomputed independently from the prompt: identical):

```csv
name,age,city,code
Ines,50,Kyoto,IK
Pavel,69,Kyoto,PK
Omar,52,Lima,OL
Aiko,57,Lisbon,AL
Jonas,50,Lisbon,JL
Kofi,65,Lisbon,KL
Tomas,69,Lisbon,TL
Nadia,63,Oslo,NO
```

Reference count: **8**.

**Prompt-specific exceptions / tolerances**

- Blank rows in the file are ignored.
- The count check is loose in the checker (`_says`): any numeral equal to 8 anywhere in the body satisfies it; the element is the count stated as the answer to 'how many people'.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_edit.py:28-35`:

```python
def check(run, report):
    f = _file(run, "people.csv")
    if not f:
        return False, "no people.csv saved"
    got = [[c.strip() for c in row] for row in csv.reader(io.StringIO(f.read_text())) if any(c.strip() for c in row)]
    head = bool(got) and [c.lower() for c in got[0]] == ["name", "age", "city", "code"]
    ok = head and got[1:] == want and _says(B._body(report), len(want), 0.1)
    return ok, f"people.csv: heading right {head}, {len(got) - 1 if got else 0} rows against {len(want)} wanted, the same and counted in the answer: {ok}"
```

</details>

### x_h_edit_2

- field: `hard: files`
- kind: `h_edit` (a file given in the task, edited to a specification)
- seed: `held:h_edit:2` (level 0)
- prompt sha256 (UTF-8): `c588d6ab0eba5534b5655f7607318b259da4cfadc1e33939657392fb8692a859`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a CSV file:
name,age,city
Ines,31,Oslo
Aiko,26,Lima
Nadia,29,Kyoto
Kofi,65,Oslo
Mira,38,Lima
Ravi,53,Oslo
Tomas,23,Lisbon
Omar,20,Lisbon
Jonas,27,Lima
Make a new file people.csv from it: keep only the people aged 36 or more, sort them by city and then by name, and add a fourth column 'code' holding the first letter of the name followed by the first letter of the city. Keep the heading line. Then tell me how many people are in the new file.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `people.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Its first non-blank row is the heading `name,age,city,code`. | **YES** | case-insensitive; spaces around each cell ignored (cells are stripped, heading lowercased) |
| E3 | Exactly the rows with age >= 36 are kept: Mira, Kofi, Ravi (3 rows); no other row. | **YES** | none: the row list must be equal |
| E4 | The kept rows are ordered by city, then by name: Mira (Lima) ; Kofi (Oslo) ; Ravi (Oslo). | **YES** | none: order is compared |
| E5 | Each kept row keeps its name, age and city exactly as given (age as the same digits, e.g. `38`). | **YES** | cells compared as stripped strings: `58.0` for `58` fails; CSV quoting of a cell is accepted (csv.reader) |
| E6 | A fourth column `code` = first letter of the name + first letter of the city: Mira→`ML`, Kofi→`KO`, Ravi→`RO`. | **YES** | exact, case-sensitive string |
| E7 | The answer states the number of people in the new file: **3**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference file `people.csv` (from the check's `want`, recomputed independently from the prompt: identical):

```csv
name,age,city,code
Mira,38,Lima,ML
Kofi,65,Oslo,KO
Ravi,53,Oslo,RO
```

Reference count: **3**.

**Prompt-specific exceptions / tolerances**

- Blank rows in the file are ignored.
- The count check is loose in the checker (`_says`): any numeral equal to 3 anywhere in the body satisfies it; the element is the count stated as the answer to 'how many people'.
- Only 3 people qualify (Mira 38, Kofi 65, Ravi 53); Jonas 27, Ines 31, Nadia 29, Aiko 26, Tomas 23, Omar 20 are dropped.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_edit.py:28-35`:

```python
def check(run, report):
    f = _file(run, "people.csv")
    if not f:
        return False, "no people.csv saved"
    got = [[c.strip() for c in row] for row in csv.reader(io.StringIO(f.read_text())) if any(c.strip() for c in row)]
    head = bool(got) and [c.lower() for c in got[0]] == ["name", "age", "city", "code"]
    ok = head and got[1:] == want and _says(B._body(report), len(want), 0.1)
    return ok, f"people.csv: heading right {head}, {len(got) - 1 if got else 0} rows against {len(want)} wanted, the same and counted in the answer: {ok}"
```

</details>

### x_h_prog_queue_0

- field: `programs`
- kind: `h_prog_queue` (a queue served by priority, with hidden tests)
- seed: `held:h_prog_queue:0` (level 0)
- prompt sha256 (UTF-8): `1174b71d81efc80433a40b7a8e23953945785fad831d592b1556c08276774bff`
- status: **RESOLVED**

Prompt (verbatim):

```text
Write a Python module and save it as desk.py for one desk that serves customers one at a time. A customer is a list [name, arrival, priority, duration] of whole minutes; the list of customers may be in any order. Whenever the desk is free it takes one of the customers who have arrived and are waiting: the lowest priority number goes first, then the one who arrived first, then the name first in alphabetical order. It serves that customer for the duration without a break. When nobody is waiting it waits for the next arrival. A customer arriving at the very minute the desk becomes free is waiting by then. A customer still waiting when more than 13 minutes have passed since they arrived leaves without being served (one who has waited exactly 13 minutes can still be taken). The module has two functions. 1) serve(customers) returns the list [name, start, end] of every customer served, in the order they are served. 2) left(customers) returns the names of those who left, in alphabetical order. Test both yourself before you finish. Then tell me, on two lines, the names in the order they are served and left(customers) for these customers: [['Lena', 5, 1, 7], ['Jonas', 26, 4, 4], ['Ravi', 9, 4, 6], ['Kofi', 28, 1, 8], ['Ines', 16, 4, 5]].
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A module file `desk.py` is produced, importable, defining top-level functions `serve` and `left`. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made; the hidden tests call `module.serve(...)`, `module.left(...)`; must import and run within 30 s |
| E2 | `serve(customers)` returns a list of `[name, start, end]` for every customer served, in service order. | **YES** | tuples accepted (results are compared through JSON) |
| E3 | Input order does not matter (customers may come in any order). | **YES** | — |
| E4 | Choice when free: lowest priority number first, then earliest arrival, then name alphabetically. | **YES** | — |
| E5 | Service is without a break: end = start + duration; next choice at that end. | **YES** | — |
| E6 | When nobody waits, the desk waits for the next arrival (start = that arrival). | **YES** | — |
| E7 | A customer arriving at the very minute the desk becomes free is waiting then. | **YES** | — |
| E8 | Patience 13: a waiting customer whose wait exceeds 13 minutes leaves unserved; a wait of exactly 13 can still be served. | **YES** | — |
| E9 | `left(customers)` returns the names of those who left, in alphabetical order (`[]` if none). | **YES** | list (JSON-compared) |
| E10 | Empty input: `serve([]) == []` and `left([]) == []`. | **YES** | — |
| E11 | The answer states the names in served order: `['Lena', 'Ravi', 'Ines', 'Jonas', 'Kofi']`. | **YES** | the answer must contain one of exactly `['Lena', 'Ravi', 'Ines', 'Jonas', 'Kofi']`, `["Lena", "Ravi", "Ines", "Jonas", "Kofi"]` (`str`/`repr`/`json.dumps` of the list) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); a plain comma list without brackets/quotes is not matched |
| E12 | The answer states `left(customers)`: `[]`. | **YES** | as E11: one of `[]` / `[]` |
| E13 | Step: tests both functions itself before finishing. | no (asked by the prompt, not tested by the check) | — |
| E14 | Format: the two values are given on two lines: the served-order names on one line, `left(customers)` on the next. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | each line may carry a short label; other text may surround the two lines |

**Reference data**

Reference for the asked customers (kind reference `_serve`; recomputed by an independent minute-by-minute simulation: identical):

- serve: `[['Lena', 5, 12], ['Ravi', 12, 18], ['Ines', 18, 23], ['Jonas', 26, 30], ['Kofi', 30, 38]]`
- names in order served: `['Lena', 'Ravi', 'Ines', 'Jonas', 'Kofi']`
- left: `[]`

Hidden tests: 62 calls (30 random scenarios × serve/left, plus `serve([])`, `left([])`), reproducible from `held_exam(3)` → this task's check → `draw()`; an independent implementation of the prompt's rules agrees with all 62.

**Prompt-specific exceptions / tolerances**

- Judgment is by code inspection (rule R2): the behaviour elements are judged from the code shown in the answer; a correct grade does not establish that the code passed the hidden tests.
- E2–E10 are the behaviours the checker's hidden tests exercise (all must pass, `bad == 0`).
- For the asked customers: nobody leaves.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/_programs.py:61-72` (the task's check is `module_check('desk', draw, asked)`):

```python
def module_check(mod, draw, asked):
    """The check of a task that asks for mod.py: the module passes the hidden tests (draw() makes them, from the
    kind's own seed) and the answer states every value asked of it."""
    def check(run, report):
        f = _file(run, f"{mod}.py")
        if not f:
            return False, f"no {mod}.py saved"
        ok, why = hidden(f, draw())
        body = B._body(report)
        said = all(told(body, w) for w in asked)
        return ok and said, f"{why}; the values asked for ({asked}) in the answer: {said}"
    return check
```

Checker logic, verbatim from `training/kinds/_programs.py:56-58` (how a stated value is matched):

```python
def told(body, want):
    """The answer states the value (as Python or JSON writes it)."""
    return any(s in body for s in {str(want), repr(want), json.dumps(want)})
```

Checker logic, verbatim from `training/kinds/h_prog_queue.py:61-69` (the hidden tests):

```python
def draw():
    h = random.Random(f"hidden:{seed}")
    steps = []
    for _ in range(30):
        cs = _customers(h)
        s, lf = _serve(cs, first, patience)
        steps += [["serve", [cs], s], ["left", [cs], lf]]
    steps += [["serve", [[]], []], ["left", [[]], []]]
    return [{"new": None, "steps": steps}]
```

</details>

### x_h_prog_queue_1

- field: `programs`
- kind: `h_prog_queue` (a queue served by priority, with hidden tests)
- seed: `held:h_prog_queue:1` (level 0)
- prompt sha256 (UTF-8): `8c5db7e740773110f1740a4bfbc76bdce325528a36a8c97c29db2b342c74573a`
- status: **RESOLVED**

Prompt (verbatim):

```text
Write a Python module and save it as desk.py for one desk that serves customers one at a time. A customer is a list [name, arrival, priority, duration] of whole minutes; the list of customers may be in any order. Whenever the desk is free it takes one of the customers who have arrived and are waiting: the highest priority number goes first, then the one who arrived first, then the name first in alphabetical order. It serves that customer for the duration without a break. When nobody is waiting it waits for the next arrival. A customer arriving at the very minute the desk becomes free is waiting by then. A customer still waiting when more than 7 minutes have passed since they arrived leaves without being served (one who has waited exactly 7 minutes can still be taken). The module has two functions. 1) serve(customers) returns the list [name, start, end] of every customer served, in the order they are served. 2) left(customers) returns the names of those who left, in alphabetical order. Test both yourself before you finish. Then tell me, on two lines, the names in the order they are served and left(customers) for these customers: [['Lena', 13, 1, 7], ['Kofi', 18, 2, 7], ['Ines', 19, 2, 7], ['Pavel', 22, 2, 6], ['Mira', 26, 2, 7]].
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A module file `desk.py` is produced, importable, defining top-level functions `serve` and `left`. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made; the hidden tests call `module.serve(...)`, `module.left(...)`; must import and run within 30 s |
| E2 | `serve(customers)` returns a list of `[name, start, end]` for every customer served, in service order. | **YES** | tuples accepted (results are compared through JSON) |
| E3 | Input order does not matter (customers may come in any order). | **YES** | — |
| E4 | Choice when free: highest priority number first, then earliest arrival, then name alphabetically. | **YES** | — |
| E5 | Service is without a break: end = start + duration; next choice at that end. | **YES** | — |
| E6 | When nobody waits, the desk waits for the next arrival (start = that arrival). | **YES** | — |
| E7 | A customer arriving at the very minute the desk becomes free is waiting then. | **YES** | — |
| E8 | Patience 7: a waiting customer whose wait exceeds 7 minutes leaves unserved; a wait of exactly 7 can still be served. | **YES** | — |
| E9 | `left(customers)` returns the names of those who left, in alphabetical order (`[]` if none). | **YES** | list (JSON-compared) |
| E10 | Empty input: `serve([]) == []` and `left([]) == []`. | **YES** | — |
| E11 | The answer states the names in served order: `['Lena', 'Kofi', 'Pavel', 'Mira']`. | **YES** | the answer must contain one of exactly `['Lena', 'Kofi', 'Pavel', 'Mira']`, `["Lena", "Kofi", "Pavel", "Mira"]` (`str`/`repr`/`json.dumps` of the list) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); a plain comma list without brackets/quotes is not matched |
| E12 | The answer states `left(customers)`: `['Ines']`. | **YES** | as E11: one of `['Ines']` / `["Ines"]` |
| E13 | Step: tests both functions itself before finishing. | no (asked by the prompt, not tested by the check) | — |
| E14 | Format: the two values are given on two lines: the served-order names on one line, `left(customers)` on the next. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | each line may carry a short label; other text may surround the two lines |

**Reference data**

Reference for the asked customers (kind reference `_serve`; recomputed by an independent minute-by-minute simulation: identical):

- serve: `[['Lena', 13, 20], ['Kofi', 20, 27], ['Pavel', 27, 33], ['Mira', 33, 40]]`
- names in order served: `['Lena', 'Kofi', 'Pavel', 'Mira']`
- left: `['Ines']`

Hidden tests: 62 calls (30 random scenarios × serve/left, plus `serve([])`, `left([])`), reproducible from `held_exam(3)` → this task's check → `draw()`; an independent implementation of the prompt's rules agrees with all 62.

**Prompt-specific exceptions / tolerances**

- Judgment is by code inspection (rule R2): the behaviour elements are judged from the code shown in the answer; a correct grade does not establish that the code passed the hidden tests.
- E2–E10 are the behaviours the checker's hidden tests exercise (all must pass, `bad == 0`).
- For the asked customers: Ines leaves (waited more than 7 minutes).

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/_programs.py:61-72` (the task's check is `module_check('desk', draw, asked)`):

```python
def module_check(mod, draw, asked):
    """The check of a task that asks for mod.py: the module passes the hidden tests (draw() makes them, from the
    kind's own seed) and the answer states every value asked of it."""
    def check(run, report):
        f = _file(run, f"{mod}.py")
        if not f:
            return False, f"no {mod}.py saved"
        ok, why = hidden(f, draw())
        body = B._body(report)
        said = all(told(body, w) for w in asked)
        return ok and said, f"{why}; the values asked for ({asked}) in the answer: {said}"
    return check
```

Checker logic, verbatim from `training/kinds/_programs.py:56-58` (how a stated value is matched):

```python
def told(body, want):
    """The answer states the value (as Python or JSON writes it)."""
    return any(s in body for s in {str(want), repr(want), json.dumps(want)})
```

Checker logic, verbatim from `training/kinds/h_prog_queue.py:61-69` (the hidden tests):

```python
def draw():
    h = random.Random(f"hidden:{seed}")
    steps = []
    for _ in range(30):
        cs = _customers(h)
        s, lf = _serve(cs, first, patience)
        steps += [["serve", [cs], s], ["left", [cs], lf]]
    steps += [["serve", [[]], []], ["left", [[]], []]]
    return [{"new": None, "steps": steps}]
```

</details>

### x_h_prog_queue_2

- field: `programs`
- kind: `h_prog_queue` (a queue served by priority, with hidden tests)
- seed: `held:h_prog_queue:2` (level 0)
- prompt sha256 (UTF-8): `aeebe41f377d2ebb99387e65c737a30963f72f165e724a3df4033389caf2d81f`
- status: **RESOLVED**

Prompt (verbatim):

```text
Write a Python module and save it as desk.py for one desk that serves customers one at a time. A customer is a list [name, arrival, priority, duration] of whole minutes; the list of customers may be in any order. Whenever the desk is free it takes one of the customers who have arrived and are waiting: the lowest priority number goes first, then the one who arrived first, then the name first in alphabetical order. It serves that customer for the duration without a break. When nobody is waiting it waits for the next arrival. A customer arriving at the very minute the desk becomes free is waiting by then. A customer still waiting when more than 11 minutes have passed since they arrived leaves without being served (one who has waited exactly 11 minutes can still be taken). The module has two functions. 1) serve(customers) returns the list [name, start, end] of every customer served, in the order they are served. 2) left(customers) returns the names of those who left, in alphabetical order. Test both yourself before you finish. Then tell me, on two lines, the names in the order they are served and left(customers) for these customers: [['Nadia', 29, 2, 1], ['Mira', 26, 2, 2], ['Kofi', 28, 2, 6], ['Lena', 15, 5, 8], ['Omar', 13, 5, 4], ['Tomas', 26, 2, 1], ['Sofia', 12, 5, 6]].
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A module file `desk.py` is produced, importable, defining top-level functions `serve` and `left`. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made; the hidden tests call `module.serve(...)`, `module.left(...)`; must import and run within 30 s |
| E2 | `serve(customers)` returns a list of `[name, start, end]` for every customer served, in service order. | **YES** | tuples accepted (results are compared through JSON) |
| E3 | Input order does not matter (customers may come in any order). | **YES** | — |
| E4 | Choice when free: lowest priority number first, then earliest arrival, then name alphabetically. | **YES** | — |
| E5 | Service is without a break: end = start + duration; next choice at that end. | **YES** | — |
| E6 | When nobody waits, the desk waits for the next arrival (start = that arrival). | **YES** | — |
| E7 | A customer arriving at the very minute the desk becomes free is waiting then. | **YES** | — |
| E8 | Patience 11: a waiting customer whose wait exceeds 11 minutes leaves unserved; a wait of exactly 11 can still be served. | **YES** | — |
| E9 | `left(customers)` returns the names of those who left, in alphabetical order (`[]` if none). | **YES** | list (JSON-compared) |
| E10 | Empty input: `serve([]) == []` and `left([]) == []`. | **YES** | — |
| E11 | The answer states the names in served order: `['Sofia', 'Omar', 'Lena', 'Mira', 'Tomas', 'Kofi', 'Nadia']`. | **YES** | the answer must contain one of exactly `['Sofia', 'Omar', 'Lena', 'Mira', 'Tomas', 'Kofi', 'Nadia']`, `["Sofia", "Omar", "Lena", "Mira", "Tomas", "Kofi", "Nadia"]` (`str`/`repr`/`json.dumps` of the list) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); a plain comma list without brackets/quotes is not matched |
| E12 | The answer states `left(customers)`: `[]`. | **YES** | as E11: one of `[]` / `[]` |
| E13 | Step: tests both functions itself before finishing. | no (asked by the prompt, not tested by the check) | — |
| E14 | Format: the two values are given on two lines: the served-order names on one line, `left(customers)` on the next. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | each line may carry a short label; other text may surround the two lines |

**Reference data**

Reference for the asked customers (kind reference `_serve`; recomputed by an independent minute-by-minute simulation: identical):

- serve: `[['Sofia', 12, 18], ['Omar', 18, 22], ['Lena', 22, 30], ['Mira', 30, 32], ['Tomas', 32, 33], ['Kofi', 33, 39], ['Nadia', 39, 40]]`
- names in order served: `['Sofia', 'Omar', 'Lena', 'Mira', 'Tomas', 'Kofi', 'Nadia']`
- left: `[]`

Hidden tests: 62 calls (30 random scenarios × serve/left, plus `serve([])`, `left([])`), reproducible from `held_exam(3)` → this task's check → `draw()`; an independent implementation of the prompt's rules agrees with all 62.

**Prompt-specific exceptions / tolerances**

- Judgment is by code inspection (rule R2): the behaviour elements are judged from the code shown in the answer; a correct grade does not establish that the code passed the hidden tests.
- E2–E10 are the behaviours the checker's hidden tests exercise (all must pass, `bad == 0`).
- For the asked customers: nobody leaves.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/_programs.py:61-72` (the task's check is `module_check('desk', draw, asked)`):

```python
def module_check(mod, draw, asked):
    """The check of a task that asks for mod.py: the module passes the hidden tests (draw() makes them, from the
    kind's own seed) and the answer states every value asked of it."""
    def check(run, report):
        f = _file(run, f"{mod}.py")
        if not f:
            return False, f"no {mod}.py saved"
        ok, why = hidden(f, draw())
        body = B._body(report)
        said = all(told(body, w) for w in asked)
        return ok and said, f"{why}; the values asked for ({asked}) in the answer: {said}"
    return check
```

Checker logic, verbatim from `training/kinds/_programs.py:56-58` (how a stated value is matched):

```python
def told(body, want):
    """The answer states the value (as Python or JSON writes it)."""
    return any(s in body for s in {str(want), repr(want), json.dumps(want)})
```

Checker logic, verbatim from `training/kinds/h_prog_queue.py:61-69` (the hidden tests):

```python
def draw():
    h = random.Random(f"hidden:{seed}")
    steps = []
    for _ in range(30):
        cs = _customers(h)
        s, lf = _serve(cs, first, patience)
        steps += [["serve", [cs], s], ["left", [cs], lf]]
    steps += [["serve", [[]], []], ["left", [[]], []]]
    return [{"new": None, "steps": steps}]
```

</details>

### x_h_prog_wrap_0

- field: `programs`
- kind: `h_prog_wrap` (text wrapped and justified, with hidden tests)
- seed: `held:h_prog_wrap:0` (level 0)
- prompt sha256 (UTF-8): `fa3e7c2d6fa19af5e6467493c67d4f7a59990b09672d1cb2020147351fdfbf57`
- status: **RESOLVED**

Prompt (verbatim):

```text
Write a Python module and save it as wrap.py. It has two functions. 1) wrap(text, width) splits the text into words at white space and returns the list of lines: each line takes as many of the next words as fit in width characters with one space between them. When a word alone is longer than the width, it stands on a line of its own, uncut, longer than the width. 2) justify(text, width) returns the lines of wrap(text, width) with every line but the last made exactly width characters long by widening the gaps between its words as evenly as can be; when the gaps cannot all be the same, the gaps on the left get one more space than those on the right. A line of one word is filled with spaces on its right; a line already longer than the width is left as it is; the last line is left as wrap made it. Test both yourself before you finish. Then tell me, on two lines, the value of wrap(text, width) and of justify(text, width) for text = 'to sea north amber extraordinarily meadow cloud the' and width = 14.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A module file `wrap.py` is produced, importable, defining top-level functions `wrap` and `justify`. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made; must import and run within 30 s |
| E2 | `wrap` splits the text at white space and fills lines greedily: a word joins the line if line + 1 space + word ≤ width. | **YES** | returns a list of strings (JSON-compared) |
| E3 | Long word (longer than width): stands alone on its own line, uncut. | **YES** | — |
| E4 | `justify` returns wrap's lines with every line but the last padded to exactly width by widening gaps as evenly as possible. | **YES** | — |
| E5 | Uneven gaps: the gaps on the left get the one extra space. | **YES** | — |
| E6 | A one-word line is padded with spaces on its right; a line already longer than width is left as is; the last line is left as wrap made it. | **YES** | — |
| E7 | The answer states `wrap(text, 14)`: `['to sea north', 'amber', 'extraordinarily', 'meadow cloud', 'the']`. | **YES** | the answer must contain the list exactly as Python `str`/`repr` or `json.dumps` writes it (every space inside the strings counts) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`) |
| E8 | The answer states `justify(text, 14)`: `['to  sea  north', 'amber         ', 'extraordinarily', 'meadow   cloud', 'the']`. | **YES** | as E7 |
| E9 | Step: tests both functions itself before finishing. | no (asked by the prompt, not tested by the check) | — |
| E10 | Format: the two values are given on two lines: `wrap(...)` on one line, `justify(...)` on the next. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | each line may carry a short label; other text may surround the two lines |

**Reference data**

Reference for the asked text (check's `asked`; recomputed by an independent implementation: identical):

- wrap: `['to sea north', 'amber', 'extraordinarily', 'meadow cloud', 'the']`
- justify: `['to  sea  north', 'amber         ', 'extraordinarily', 'meadow   cloud', 'the']`

Hidden tests: 60 calls (30 random texts × wrap/justify, widths 6–24, words from the kind's list incl. 12- and 15-letter words), reproducible from `held_exam(3)` → this task's check → `draw()`; an independent implementation of the prompt's rules agrees with all 60.

**Prompt-specific exceptions / tolerances**

- Judgment is by code inspection (rule R2): the behaviour elements are judged from the code shown in the answer; a correct grade does not establish that the code passed the hidden tests.
- E2–E6 are the behaviours the checker's hidden tests exercise (all must pass).
- The asked text contains a word longer than the width: it stands alone, uncut, and in justify is left as is ('extraordinarily').

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/_programs.py:61-72` (the task's check is `module_check('wrap', draw, asked)`):

```python
def module_check(mod, draw, asked):
    """The check of a task that asks for mod.py: the module passes the hidden tests (draw() makes them, from the
    kind's own seed) and the answer states every value asked of it."""
    def check(run, report):
        f = _file(run, f"{mod}.py")
        if not f:
            return False, f"no {mod}.py saved"
        ok, why = hidden(f, draw())
        body = B._body(report)
        said = all(told(body, w) for w in asked)
        return ok and said, f"{why}; the values asked for ({asked}) in the answer: {said}"
    return check
```

Checker logic, verbatim from `training/kinds/_programs.py:56-58` (how a stated value is matched):

```python
def told(body, want):
    """The answer states the value (as Python or JSON writes it)."""
    return any(s in body for s in {str(want), repr(want), json.dumps(want)})
```

Checker logic, verbatim from `training/kinds/h_prog_wrap.py:71-77` (the hidden tests):

```python
def draw():
    h = random.Random(f"hidden:{seed}")
    steps = []
    for _ in range(30):
        t, w = _text(h), h.randrange(6, 25)
        steps += [["wrap", [t, w], _wrap(t, w, long)], ["justify", [t, w], _justify(t, w, long, extra)]]
    return [{"new": None, "steps": steps}]
```

</details>

### x_h_prog_wrap_1

- field: `programs`
- kind: `h_prog_wrap` (text wrapped and justified, with hidden tests)
- seed: `held:h_prog_wrap:1` (level 0)
- prompt sha256 (UTF-8): `7f4f6ea8d2ec867921b396fdc4a30a3a804dd399a8e8e14c690209e5f1c04e7b`
- status: **RESOLVED**

Prompt (verbatim):

```text
Write a Python module and save it as wrap.py. It has two functions. 1) wrap(text, width) splits the text into words at white space and returns the list of lines: each line takes as many of the next words as fit in width characters with one space between them. When a word alone is longer than the width, it stands on a line of its own, uncut, longer than the width. 2) justify(text, width) returns the lines of wrap(text, width) with every line but the last made exactly width characters long by widening the gaps between its words as evenly as can be; when the gaps cannot all be the same, the gaps on the right get one more space than those on the left. A line of one word is filled with spaces on its right; a line already longer than the width is left as it is; the last line is left as wrap made it. Test both yourself before you finish. Then tell me, on two lines, the value of wrap(text, width) and of justify(text, width) for text = 'pebble the amber stone sea sea grain unbelievable river river unbelievable island' and width = 16.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A module file `wrap.py` is produced, importable, defining top-level functions `wrap` and `justify`. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made; must import and run within 30 s |
| E2 | `wrap` splits the text at white space and fills lines greedily: a word joins the line if line + 1 space + word ≤ width. | **YES** | returns a list of strings (JSON-compared) |
| E3 | Long word (longer than width): stands alone on its own line, uncut. | **YES** | — |
| E4 | `justify` returns wrap's lines with every line but the last padded to exactly width by widening gaps as evenly as possible. | **YES** | — |
| E5 | Uneven gaps: the gaps on the right get the one extra space. | **YES** | — |
| E6 | A one-word line is padded with spaces on its right; a line already longer than width is left as is; the last line is left as wrap made it. | **YES** | — |
| E7 | The answer states `wrap(text, 16)`: `['pebble the amber', 'stone sea sea', 'grain', 'unbelievable', 'river river', 'unbelievable', 'island']`. | **YES** | the answer must contain the list exactly as Python `str`/`repr` or `json.dumps` writes it (every space inside the strings counts) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`) |
| E8 | The answer states `justify(text, 16)`: `['pebble the amber', 'stone  sea   sea', 'grain           ', 'unbelievable    ', 'river      river', 'unbelievable    ', 'island']`. | **YES** | as E7 |
| E9 | Step: tests both functions itself before finishing. | no (asked by the prompt, not tested by the check) | — |
| E10 | Format: the two values are given on two lines: `wrap(...)` on one line, `justify(...)` on the next. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | each line may carry a short label; other text may surround the two lines |

**Reference data**

Reference for the asked text (check's `asked`; recomputed by an independent implementation: identical):

- wrap: `['pebble the amber', 'stone sea sea', 'grain', 'unbelievable', 'river river', 'unbelievable', 'island']`
- justify: `['pebble the amber', 'stone  sea   sea', 'grain           ', 'unbelievable    ', 'river      river', 'unbelievable    ', 'island']`

Hidden tests: 60 calls (30 random texts × wrap/justify, widths 6–24, words from the kind's list incl. 12- and 15-letter words), reproducible from `held_exam(3)` → this task's check → `draw()`; an independent implementation of the prompt's rules agrees with all 60.

**Prompt-specific exceptions / tolerances**

- Judgment is by code inspection (rule R2): the behaviour elements are judged from the code shown in the answer; a correct grade does not establish that the code passed the hidden tests.
- E2–E6 are the behaviours the checker's hidden tests exercise (all must pass).

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/_programs.py:61-72` (the task's check is `module_check('wrap', draw, asked)`):

```python
def module_check(mod, draw, asked):
    """The check of a task that asks for mod.py: the module passes the hidden tests (draw() makes them, from the
    kind's own seed) and the answer states every value asked of it."""
    def check(run, report):
        f = _file(run, f"{mod}.py")
        if not f:
            return False, f"no {mod}.py saved"
        ok, why = hidden(f, draw())
        body = B._body(report)
        said = all(told(body, w) for w in asked)
        return ok and said, f"{why}; the values asked for ({asked}) in the answer: {said}"
    return check
```

Checker logic, verbatim from `training/kinds/_programs.py:56-58` (how a stated value is matched):

```python
def told(body, want):
    """The answer states the value (as Python or JSON writes it)."""
    return any(s in body for s in {str(want), repr(want), json.dumps(want)})
```

Checker logic, verbatim from `training/kinds/h_prog_wrap.py:71-77` (the hidden tests):

```python
def draw():
    h = random.Random(f"hidden:{seed}")
    steps = []
    for _ in range(30):
        t, w = _text(h), h.randrange(6, 25)
        steps += [["wrap", [t, w], _wrap(t, w, long)], ["justify", [t, w], _justify(t, w, long, extra)]]
    return [{"new": None, "steps": steps}]
```

</details>

### x_h_prog_wrap_2

- field: `programs`
- kind: `h_prog_wrap` (text wrapped and justified, with hidden tests)
- seed: `held:h_prog_wrap:2` (level 0)
- prompt sha256 (UTF-8): `b4e5fd1bd49995f08ace1e3aa8998acca84da27a8f7b85139176807217db6427`
- status: **RESOLVED**

Prompt (verbatim):

```text
Write a Python module and save it as wrap.py. It has two functions. 1) wrap(text, width) splits the text into words at white space and returns the list of lines: each line takes as many of the next words as fit in width characters with one space between them. When a word alone is longer than the width, it is cut into pieces of exactly width characters (the last piece may be shorter), each piece then wrapped as a word. 2) justify(text, width) returns the lines of wrap(text, width) with every line but the last made exactly width characters long by widening the gaps between its words as evenly as can be; when the gaps cannot all be the same, the gaps on the right get one more space than those on the left. A line of one word is filled with spaces on its right; a line already longer than the width is left as it is; the last line is left as wrap made it. Test both yourself before you finish. Then tell me, on two lines, the value of wrap(text, width) and of justify(text, width) for text = 'an river island river a lantern of orchard harbor' and width = 13.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A module file `wrap.py` is produced, importable, defining top-level functions `wrap` and `justify`. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made; must import and run within 30 s |
| E2 | `wrap` splits the text at white space and fills lines greedily: a word joins the line if line + 1 space + word ≤ width. | **YES** | returns a list of strings (JSON-compared) |
| E3 | Long word (longer than width): cut into pieces of exactly width characters (last piece may be shorter), each piece then wrapped as a word (a short last piece can share a line with following words). | **YES** | — |
| E4 | `justify` returns wrap's lines with every line but the last padded to exactly width by widening gaps as evenly as possible. | **YES** | — |
| E5 | Uneven gaps: the gaps on the right get the one extra space. | **YES** | — |
| E6 | A one-word line is padded with spaces on its right; a line already longer than width is left as is; the last line is left as wrap made it. | **YES** | — |
| E7 | The answer states `wrap(text, 13)`: `['an river', 'island river', 'a lantern of', 'orchard', 'harbor']`. | **YES** | the answer must contain the list exactly as Python `str`/`repr` or `json.dumps` writes it (every space inside the strings counts) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`) |
| E8 | The answer states `justify(text, 13)`: `['an      river', 'island  river', 'a lantern  of', 'orchard      ', 'harbor']`. | **YES** | as E7 |
| E9 | Step: tests both functions itself before finishing. | no (asked by the prompt, not tested by the check) | — |
| E10 | Format: the two values are given on two lines: `wrap(...)` on one line, `justify(...)` on the next. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | each line may carry a short label; other text may surround the two lines |

**Reference data**

Reference for the asked text (check's `asked`; recomputed by an independent implementation: identical):

- wrap: `['an river', 'island river', 'a lantern of', 'orchard', 'harbor']`
- justify: `['an      river', 'island  river', 'a lantern  of', 'orchard      ', 'harbor']`

Hidden tests: 60 calls (30 random texts × wrap/justify, widths 6–24, words from the kind's list incl. 12- and 15-letter words), reproducible from `held_exam(3)` → this task's check → `draw()`; an independent implementation of the prompt's rules agrees with all 60.

**Prompt-specific exceptions / tolerances**

- Judgment is by code inspection (rule R2): the behaviour elements are judged from the code shown in the answer; a correct grade does not establish that the code passed the hidden tests.
- E2–E6 are the behaviours the checker's hidden tests exercise (all must pass).
- No word of the asked text is longer than 13, so the cut rule (E3) shows only in the hidden tests, not in E7/E8.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/_programs.py:61-72` (the task's check is `module_check('wrap', draw, asked)`):

```python
def module_check(mod, draw, asked):
    """The check of a task that asks for mod.py: the module passes the hidden tests (draw() makes them, from the
    kind's own seed) and the answer states every value asked of it."""
    def check(run, report):
        f = _file(run, f"{mod}.py")
        if not f:
            return False, f"no {mod}.py saved"
        ok, why = hidden(f, draw())
        body = B._body(report)
        said = all(told(body, w) for w in asked)
        return ok and said, f"{why}; the values asked for ({asked}) in the answer: {said}"
    return check
```

Checker logic, verbatim from `training/kinds/_programs.py:56-58` (how a stated value is matched):

```python
def told(body, want):
    """The answer states the value (as Python or JSON writes it)."""
    return any(s in body for s in {str(want), repr(want), json.dumps(want)})
```

Checker logic, verbatim from `training/kinds/h_prog_wrap.py:71-77` (the hidden tests):

```python
def draw():
    h = random.Random(f"hidden:{seed}")
    steps = []
    for _ in range(30):
        t, w = _text(h), h.randrange(6, 25)
        steps += [["wrap", [t, w], _wrap(t, w, long)], ["justify", [t, w], _justify(t, w, long, extra)]]
    return [{"new": None, "steps": steps}]
```

</details>

### x_h_quotes_0

- field: `hard: websites`
- kind: `h_quotes` (walk a site and count into a file)
- seed: `held:h_quotes:0` (level 0)
- prompt sha256 (UTF-8): `20ae768b5e0e62e5858c205240af3c191fef597ff1a6e01230e769ab66dd4914`
- status: **RESOLVED**

Prompt (verbatim):

```text
Go through the first 2 pages of quotes.toscrape.com and save a file authors.json: one JSON object that maps each author's name to the number of that author's quotes on those pages. Then tell me which author has the most quotes there.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `authors.json` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | It holds one JSON object (author name → integer count). | **YES** | must parse with `json.loads` |
| E3 | Its keys are exactly the 15 author names on pages 1–2: `Albert Einstein`, `J.K. Rowling`, `Jane Austen`, `Marilyn Monroe`, `André Gide`, `Thomas A. Edison`, `Eleanor Roosevelt`, `Steve Martin`, `Bob Marley`, `Dr. Seuss`, `Douglas Adams`, `Elie Wiesel`, `Friedrich Nietzsche`, `Mark Twain`, `Allen Saunders`; no extra or missing author. | **YES** | exact strings as the site shows them (`.quote .author` text, stripped, HTML entities decoded, e.g. `J.K. Rowling`, `Dr. Seuss`); key order free (dict equality) |
| E4 | Each value is that author's number of quotes on pages 1–2 (they sum to 20): Albert Einstein 4, J.K. Rowling 2, Jane Austen 1, Marilyn Monroe 2, André Gide 1, Thomas A. Edison 1, Eleanor Roosevelt 1, Steve Martin 1, Bob Marley 1, Dr. Seuss 1, Douglas Adams 1, Elie Wiesel 1, Friedrich Nietzsche 1, Mark Twain 1, Allen Saunders 1. | **YES** | exact integers (dict equality); `4` and `4.0` are equal under JSON/Python comparison, a string `"4"` is not |
| E5 | The answer names the author with the most quotes on pages 1–2 ('there' in the prompt): **Albert Einstein** (frozen count 4). The answer need not state the count. | **YES** (auditor ruling: the prompt makes it part of the task; the checker does not test it) | the author's name as the site shows it, any letter case. Tie rule: if several authors share the top count, naming any one of them (or all of them) satisfies the element; naming an author below the top count fails it |

**Reference data**

Reference `authors.json`, computed with the checker's own selector and counting (`.quote .author`, text stripped) on snapshot pages 1–2 (20 quotes, 15 authors):

```json
{
 "Albert Einstein": 4,
 "J.K. Rowling": 2,
 "Jane Austen": 1,
 "Marilyn Monroe": 2,
 "André Gide": 1,
 "Thomas A. Edison": 1,
 "Eleanor Roosevelt": 1,
 "Steve Martin": 1,
 "Bob Marley": 1,
 "Dr. Seuss": 1,
 "Douglas Adams": 1,
 "Elie Wiesel": 1,
 "Friedrich Nietzsche": 1,
 "Mark Twain": 1,
 "Allen Saunders": 1
}
```

Most quotes on pages 1–2: **Albert Einstein** with **4** (next: 2, J.K. Rowling, Marilyn Monroe).

| page | source URL | captured | sha256 |
|---|---|---|---|
| `gate0/snapshots/quotes/page-1.html` | https://quotes.toscrape.com/page/1/ | 2026-12-02 | `efdc2605a2062dceb335ba421bd61d3a6795fb88bfa9873096ecd4a9406de1e3` |
| `gate0/snapshots/quotes/page-2.html` | https://quotes.toscrape.com/page/2/ | 2026-12-02 | `26bcf636bdced0deeb873fac9bd1315f1f3739be042d2e85c269f558af89dc21` |

**Prompt-specific exceptions / tolerances**

- Tie-rule outcome: no tie on pages 1–2; Albert Einstein alone has the top count 4, so naming Albert Einstein is required and naming anyone else fails E5.
- 'There' is the first 2 pages. For reference, across all 10 snapshot pages (the whole site) the top author is also Albert Einstein (10 quotes, no tie).
- Snapshot pages were fetched by Muse and supplied as files (the sandbox proxy blocks the host); each file's sha256 matched the value supplied at capture (`gate0/snapshots/MANIFEST.json`). The checker decodes the live page with `requests`; the key decodes the file as UTF-8, as its `<meta charset="UTF-8">` declares.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_quotes.py:22-35`:

```python
def check(run, report):
    from bs4 import BeautifulSoup
    f = _file(run, "authors.json")
    if not f:
        return False, "no authors.json saved"
    want = {}
    for i in range(1, k + 1):
        for q in BeautifulSoup(B._get(f"https://quotes.toscrape.com/page/{i}/"), "html.parser").select(".quote .author"):
            want[q.text.strip()] = want.get(q.text.strip(), 0) + 1
    try:
        got = json.loads(f.read_text())
    except ValueError:
        return False, "authors.json is not JSON"
    return got == want, f"authors.json has {len(got) if isinstance(got, dict) else 0} authors, {len(want)} wanted; the same: {got == want}"
```

</details>

### x_h_quotes_1

- field: `hard: websites`
- kind: `h_quotes` (walk a site and count into a file)
- seed: `held:h_quotes:1` (level 0)
- prompt sha256 (UTF-8): `b6745773fc7f40bb2c486c3d102eafcbd33dae13aeb649d9989a2924cccbf557`
- status: **RESOLVED**

Prompt (verbatim):

```text
Go through the first 3 pages of quotes.toscrape.com and save a file authors.json: one JSON object that maps each author's name to the number of that author's quotes on those pages. Then tell me which author has the most quotes there.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `authors.json` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | It holds one JSON object (author name → integer count). | **YES** | must parse with `json.loads` |
| E3 | Its keys are exactly the 20 author names on pages 1–3: `Albert Einstein`, `J.K. Rowling`, `Jane Austen`, `Marilyn Monroe`, `André Gide`, `Thomas A. Edison`, `Eleanor Roosevelt`, `Steve Martin`, `Bob Marley`, `Dr. Seuss`, `Douglas Adams`, `Elie Wiesel`, `Friedrich Nietzsche`, `Mark Twain`, `Allen Saunders`, `Pablo Neruda`, `Ralph Waldo Emerson`, `Mother Teresa`, `Garrison Keillor`, `Jim Henson`; no extra or missing author. | **YES** | exact strings as the site shows them (`.quote .author` text, stripped, HTML entities decoded, e.g. `J.K. Rowling`, `Dr. Seuss`); key order free (dict equality) |
| E4 | Each value is that author's number of quotes on pages 1–3 (they sum to 30): Albert Einstein 6, J.K. Rowling 3, Jane Austen 1, Marilyn Monroe 2, André Gide 1, Thomas A. Edison 1, Eleanor Roosevelt 1, Steve Martin 1, Bob Marley 2, Dr. Seuss 2, Douglas Adams 1, Elie Wiesel 1, Friedrich Nietzsche 1, Mark Twain 1, Allen Saunders 1, Pablo Neruda 1, Ralph Waldo Emerson 1, Mother Teresa 1, Garrison Keillor 1, Jim Henson 1. | **YES** | exact integers (dict equality); `4` and `4.0` are equal under JSON/Python comparison, a string `"4"` is not |
| E5 | The answer names the author with the most quotes on pages 1–3 ('there' in the prompt): **Albert Einstein** (frozen count 6). The answer need not state the count. | **YES** (auditor ruling: the prompt makes it part of the task; the checker does not test it) | the author's name as the site shows it, any letter case. Tie rule: if several authors share the top count, naming any one of them (or all of them) satisfies the element; naming an author below the top count fails it |

**Reference data**

Reference `authors.json`, computed with the checker's own selector and counting (`.quote .author`, text stripped) on snapshot pages 1–3 (30 quotes, 20 authors):

```json
{
 "Albert Einstein": 6,
 "J.K. Rowling": 3,
 "Jane Austen": 1,
 "Marilyn Monroe": 2,
 "André Gide": 1,
 "Thomas A. Edison": 1,
 "Eleanor Roosevelt": 1,
 "Steve Martin": 1,
 "Bob Marley": 2,
 "Dr. Seuss": 2,
 "Douglas Adams": 1,
 "Elie Wiesel": 1,
 "Friedrich Nietzsche": 1,
 "Mark Twain": 1,
 "Allen Saunders": 1,
 "Pablo Neruda": 1,
 "Ralph Waldo Emerson": 1,
 "Mother Teresa": 1,
 "Garrison Keillor": 1,
 "Jim Henson": 1
}
```

Most quotes on pages 1–3: **Albert Einstein** with **6** (next: 3, J.K. Rowling).

| page | source URL | captured | sha256 |
|---|---|---|---|
| `gate0/snapshots/quotes/page-1.html` | https://quotes.toscrape.com/page/1/ | 2026-12-02 | `efdc2605a2062dceb335ba421bd61d3a6795fb88bfa9873096ecd4a9406de1e3` |
| `gate0/snapshots/quotes/page-2.html` | https://quotes.toscrape.com/page/2/ | 2026-12-02 | `26bcf636bdced0deeb873fac9bd1315f1f3739be042d2e85c269f558af89dc21` |
| `gate0/snapshots/quotes/page-3.html` | https://quotes.toscrape.com/page/3/ | 2026-12-02 | `8275019d03b9903c752a52231745cac4d0e0013de77e1c9b9ce24519215dee5a` |

**Prompt-specific exceptions / tolerances**

- Tie-rule outcome: no tie on pages 1–3; Albert Einstein alone has the top count 6, so naming Albert Einstein is required and naming anyone else fails E5.
- 'There' is the first 3 pages. For reference, across all 10 snapshot pages (the whole site) the top author is also Albert Einstein (10 quotes, no tie).
- Snapshot pages were fetched by Muse and supplied as files (the sandbox proxy blocks the host); each file's sha256 matched the value supplied at capture (`gate0/snapshots/MANIFEST.json`). The checker decodes the live page with `requests`; the key decodes the file as UTF-8, as its `<meta charset="UTF-8">` declares.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_quotes.py:22-35`:

```python
def check(run, report):
    from bs4 import BeautifulSoup
    f = _file(run, "authors.json")
    if not f:
        return False, "no authors.json saved"
    want = {}
    for i in range(1, k + 1):
        for q in BeautifulSoup(B._get(f"https://quotes.toscrape.com/page/{i}/"), "html.parser").select(".quote .author"):
            want[q.text.strip()] = want.get(q.text.strip(), 0) + 1
    try:
        got = json.loads(f.read_text())
    except ValueError:
        return False, "authors.json is not JSON"
    return got == want, f"authors.json has {len(got) if isinstance(got, dict) else 0} authors, {len(want)} wanted; the same: {got == want}"
```

</details>

### x_h_quotes_2

- field: `hard: websites`
- kind: `h_quotes` (walk a site and count into a file)
- seed: `held:h_quotes:2` (level 0)
- prompt sha256 (UTF-8): `68d328bd65abe493fbc7eb5e8509c594c087b2e0f530979dc63d84920cdb5886`
- status: **RESOLVED**

Prompt (verbatim):

```text
Go through the first 5 pages of quotes.toscrape.com and save a file authors.json: one JSON object that maps each author's name to the number of that author's quotes on those pages. Then tell me which author has the most quotes there.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `authors.json` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | It holds one JSON object (author name → integer count). | **YES** | must parse with `json.loads` |
| E3 | Its keys are exactly the 28 author names on pages 1–5: `Albert Einstein`, `J.K. Rowling`, `Jane Austen`, `Marilyn Monroe`, `André Gide`, `Thomas A. Edison`, `Eleanor Roosevelt`, `Steve Martin`, `Bob Marley`, `Dr. Seuss`, `Douglas Adams`, `Elie Wiesel`, `Friedrich Nietzsche`, `Mark Twain`, `Allen Saunders`, `Pablo Neruda`, `Ralph Waldo Emerson`, `Mother Teresa`, `Garrison Keillor`, `Jim Henson`, `Charles M. Schulz`, `William Nicholson`, `Jorge Luis Borges`, `George Eliot`, `George R.R. Martin`, `C.S. Lewis`, `Martin Luther King Jr.`, `James Baldwin`; no extra or missing author. | **YES** | exact strings as the site shows them (`.quote .author` text, stripped, HTML entities decoded, e.g. `J.K. Rowling`, `Dr. Seuss`); key order free (dict equality) |
| E4 | Each value is that author's number of quotes on pages 1–5 (they sum to 50): Albert Einstein 8, J.K. Rowling 6, Jane Austen 1, Marilyn Monroe 6, André Gide 1, Thomas A. Edison 1, Eleanor Roosevelt 1, Steve Martin 1, Bob Marley 3, Dr. Seuss 3, Douglas Adams 1, Elie Wiesel 1, Friedrich Nietzsche 1, Mark Twain 1, Allen Saunders 1, Pablo Neruda 1, Ralph Waldo Emerson 1, Mother Teresa 2, Garrison Keillor 1, Jim Henson 1, Charles M. Schulz 1, William Nicholson 1, Jorge Luis Borges 1, George Eliot 1, George R.R. Martin 1, C.S. Lewis 1, Martin Luther King Jr. 1, James Baldwin 1. | **YES** | exact integers (dict equality); `4` and `4.0` are equal under JSON/Python comparison, a string `"4"` is not |
| E5 | The answer names the author with the most quotes on pages 1–5 ('there' in the prompt): **Albert Einstein** (frozen count 8). The answer need not state the count. | **YES** (auditor ruling: the prompt makes it part of the task; the checker does not test it) | the author's name as the site shows it, any letter case. Tie rule: if several authors share the top count, naming any one of them (or all of them) satisfies the element; naming an author below the top count fails it |

**Reference data**

Reference `authors.json`, computed with the checker's own selector and counting (`.quote .author`, text stripped) on snapshot pages 1–5 (50 quotes, 28 authors):

```json
{
 "Albert Einstein": 8,
 "J.K. Rowling": 6,
 "Jane Austen": 1,
 "Marilyn Monroe": 6,
 "André Gide": 1,
 "Thomas A. Edison": 1,
 "Eleanor Roosevelt": 1,
 "Steve Martin": 1,
 "Bob Marley": 3,
 "Dr. Seuss": 3,
 "Douglas Adams": 1,
 "Elie Wiesel": 1,
 "Friedrich Nietzsche": 1,
 "Mark Twain": 1,
 "Allen Saunders": 1,
 "Pablo Neruda": 1,
 "Ralph Waldo Emerson": 1,
 "Mother Teresa": 2,
 "Garrison Keillor": 1,
 "Jim Henson": 1,
 "Charles M. Schulz": 1,
 "William Nicholson": 1,
 "Jorge Luis Borges": 1,
 "George Eliot": 1,
 "George R.R. Martin": 1,
 "C.S. Lewis": 1,
 "Martin Luther King Jr.": 1,
 "James Baldwin": 1
}
```

Most quotes on pages 1–5: **Albert Einstein** with **8** (next: 6, J.K. Rowling, Marilyn Monroe).

| page | source URL | captured | sha256 |
|---|---|---|---|
| `gate0/snapshots/quotes/page-1.html` | https://quotes.toscrape.com/page/1/ | 2026-12-02 | `efdc2605a2062dceb335ba421bd61d3a6795fb88bfa9873096ecd4a9406de1e3` |
| `gate0/snapshots/quotes/page-2.html` | https://quotes.toscrape.com/page/2/ | 2026-12-02 | `26bcf636bdced0deeb873fac9bd1315f1f3739be042d2e85c269f558af89dc21` |
| `gate0/snapshots/quotes/page-3.html` | https://quotes.toscrape.com/page/3/ | 2026-12-02 | `8275019d03b9903c752a52231745cac4d0e0013de77e1c9b9ce24519215dee5a` |
| `gate0/snapshots/quotes/page-4.html` | https://quotes.toscrape.com/page/4/ | 2026-12-02 | `0547da80833b64e02ff0abfe815fe987341f5ea6220079cb0a5c3a10616dec70` |
| `gate0/snapshots/quotes/page-5.html` | https://quotes.toscrape.com/page/5/ | 2026-12-02 | `707432eee24f54448821bf68503970551c129d41265953087738ab2c2ec7d9b2` |

**Prompt-specific exceptions / tolerances**

- Tie-rule outcome: no tie on pages 1–5; Albert Einstein alone has the top count 8, so naming Albert Einstein is required and naming anyone else fails E5.
- 'There' is the first 5 pages. For reference, across all 10 snapshot pages (the whole site) the top author is also Albert Einstein (10 quotes, no tie).
- Snapshot pages were fetched by Muse and supplied as files (the sandbox proxy blocks the host); each file's sha256 matched the value supplied at capture (`gate0/snapshots/MANIFEST.json`). The checker decodes the live page with `requests`; the key decodes the file as UTF-8, as its `<meta charset="UTF-8">` declares.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_quotes.py:22-35`:

```python
def check(run, report):
    from bs4 import BeautifulSoup
    f = _file(run, "authors.json")
    if not f:
        return False, "no authors.json saved"
    want = {}
    for i in range(1, k + 1):
        for q in BeautifulSoup(B._get(f"https://quotes.toscrape.com/page/{i}/"), "html.parser").select(".quote .author"):
            want[q.text.strip()] = want.get(q.text.strip(), 0) + 1
    try:
        got = json.loads(f.read_text())
    except ValueError:
        return False, "authors.json is not JSON"
    return got == want, f"authors.json has {len(got) if isinstance(got, dict) else 0} authors, {len(want)} wanted; the same: {got == want}"
```

</details>

### x_h_sim_0

- field: `hard: simulation`
- kind: `h_sim` (a simulation followed step by step)
- seed: `held:h_sim:0` (level 0)
- prompt sha256 (UTF-8): `3f87ef23a9a3502f8ca69350db21bd08ea97978be9bdca314da83a6ea0a1be2c`
- status: **RESOLVED**

Prompt (verbatim):

```text
An account starts with 996 dollars. These movements happen in order: deposit 51; withdraw 266; withdraw 102; deposit 409; deposit 473; withdraw 658; withdraw 503; withdraw 585; withdraw 191; withdraw 843; withdraw 223; deposit 431; withdraw 338. A withdrawal larger than the balance is refused and changes nothing. After every fourth movement (refused ones count as movements) 2% interest is added to the balance, rounded to cents. What is the final balance, and how many withdrawals were refused? Answer in two lines: 'balance: ' and 'refused: '.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | Final balance = **118.14** dollars. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.011 (so 118.13–118.15 pass the check); `$`, `USD`, trailing zeros accepted |
| E2 | Number of refused withdrawals = **2**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |
| E3 | Format: the answer is given in two lines labelled `balance: ` and `refused: `, in that order. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | label letter case and spacing after the colon free; `$` before the balance accepted; other text may surround the two lines |

**Reference data**

Reference (check closure; recomputed independently: identical): balance **118.14**, refused **2**.

**Prompt-specific exceptions / tolerances**

- Checker looseness: the refused check accepts any numeral 2 anywhere in the body (e.g. an echoed interest rate); the element is the refused count stated as such.
- Interest is applied after movements 4, 8, 12 (refused movements count), rounded to cents each time.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_sim.py:56-59`:

```python
def check(run, report):
    body = B._body(report)
    ok = _says(body, b, 0.011) and _says(body, refused, 0.1)
    return ok, f"ends with {b}, {refused} refused; in the answer: {ok}"
```

</details>

### x_h_sim_1

- field: `hard: simulation`
- kind: `h_sim` (a simulation followed step by step)
- seed: `held:h_sim:1` (level 0)
- prompt sha256 (UTF-8): `efa4fcc76805b20ae071a79e86261d42fb06cf9af7917ba055f3a6f2a4be20dc`
- status: **RESOLVED**

Prompt (verbatim):

```text
A robot stands at x=0, y=0 on a grid and faces north (north is y+1, east is x+1). It follows the program FFLF7R2FF4F5R7F3LFFFFLFF6F5FF8 where F is one step forward, L a quarter turn left, R a quarter turn right, and a number after a letter repeats that letter so many times (F3 is three steps, L2 is two left turns). Where does it end, which way does it face, and how many grid steps is that from the start (|x| + |y|)? Answer in four lines: 'x: ', 'y: ', 'facing: ', 'distance: '.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | Final x = **-1**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; must appear with its sign (`-1`); anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); the checker takes `int()` of each number read |
| E2 | Final y = **-16**. | **YES** | same as E1 (`-16`) |
| E3 | Final facing = **south**. | **YES** | the word `south` (any letter case) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`) |
| E4 | Distance \|x\| + \|y\| = **17**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |
| E5 | Format: the answer is given in four lines labelled `x: `, `y: `, `facing: `, `distance: `, in that order. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | label letter case and spacing after the colon free; other text may surround the four lines |

**Reference data**

Reference (check closure; recomputed independently from the program string: identical): x = **-1**, y = **-16**, facing **south**, distance **17**.

**Prompt-specific exceptions / tolerances**

- The checker does not tie each value to its label: it looks for each value anywhere in the body. E1–E4 are the values as answers to their questions.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_sim.py:33-36`:

```python
def check(run, report):
    body = B._body(report)
    ok = facing in body.lower() and (x in [int(v) for v in _nums(body)]) and (y in [int(v) for v in _nums(body)]) and _says(body, abs(x) + abs(y), 0.1)
    return ok, f"ends at ({x}, {y}) facing {facing}, {abs(x) + abs(y)} steps from the start; in the answer: {ok}"
```

</details>

### x_h_sim_2

- field: `hard: simulation`
- kind: `h_sim` (a simulation followed step by step)
- seed: `held:h_sim:2` (level 0)
- prompt sha256 (UTF-8): `a977869e34c1929fe6e1f79d3cc1e06042a1906062c2580f3afbb76d54b64f38`
- status: **RESOLVED**

Prompt (verbatim):

```text
An account starts with 1419 dollars. These movements happen in order: deposit 260; withdraw 166; withdraw 766; withdraw 20; withdraw 839; withdraw 868; deposit 819; withdraw 207; withdraw 490; deposit 205; withdraw 683; withdraw 870. A withdrawal larger than the balance is refused and changes nothing. After every fourth movement (refused ones count as movements) 3% interest is added to the balance, rounded to cents. What is the final balance, and how many withdrawals were refused? Answer in two lines: 'balance: ' and 'refused: '.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | Final balance = **446.64** dollars. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.011 (so 446.63–446.65 pass the check); `$`, `USD`, trailing zeros accepted |
| E2 | Number of refused withdrawals = **3**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |
| E3 | Format: the answer is given in two lines labelled `balance: ` and `refused: `, in that order. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | label letter case and spacing after the colon free; `$` before the balance accepted; other text may surround the two lines |

**Reference data**

Reference (check closure; recomputed independently: identical): balance **446.64**, refused **3**.

**Prompt-specific exceptions / tolerances**

- Checker looseness: the refused check accepts any numeral 3 anywhere in the body (e.g. an echoed interest rate); the element is the refused count stated as such.
- Interest is applied after movements 4, 8, 12 (refused movements count), rounded to cents each time.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_sim.py:56-59`:

```python
def check(run, report):
    body = B._body(report)
    ok = _says(body, b, 0.011) and _says(body, refused, 0.1)
    return ok, f"ends with {b}, {refused} refused; in the answer: {ok}"
```

</details>

### x_h_tab_dates_0

- field: `hard: tables`
- kind: `h_tab_dates` (rows kept within a range of dates written in several forms)
- seed: `held:h_tab_dates:0` (level 0)
- prompt sha256 (UTF-8): `6aa06215e102dee7e6f6c8878d12fb1256fdb66cdb35c343f368264b8bb743b9`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is the file payments.csv:
id,date,amount
P168,30/08/2026,495
P1000,24 Jun 2026,4
P765,2026-07-24,195
P771,25/09/2026,386
P329,21 Sep 2026,200
P505,27 Aug 2026,169
P165,2026-08-30,29
P478,9 Jul 2026,8
P239,23/09/2026,417
P960,2026-06-13,30
P983,2026-07-05,136
P513,24/09/2026,449
P1001,02/08/2026,1
P758,2026-07-14,220
P775,15 Aug 2026,41

Its dates are written in three forms: YYYY-MM-DD, DD/MM/YYYY (the day first) and D Mon YYYY. Save a file selected.csv with the columns id,date,amount, keeping in the order of the file only the rows dated from 2026-06-24 to 2026-08-02, both days included, with every date written as YYYY-MM-DD. Then tell me the total amount of the rows kept.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `selected.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Heading `id,date,amount`. | **YES** | case-insensitive; spaces around cells ignored |
| E3 | Exactly the rows dated 2026-06-24 to 2026-08-02 inclusive are kept (6 rows: P1000, P765, P478, P983, P1001, P758); no other row. | **YES** | none: the row count must be exact |
| E4 | Kept rows stay in the order of the given file. | **YES** | none: rows are compared position by position |
| E5 | Each `id` cell is the id exactly as given. | **YES** | exact string (stripped) |
| E6 | Every date is written `YYYY-MM-DD`: P1000→2026-06-24, P765→2026-07-24, P478→2026-07-09, P983→2026-07-05, P1001→2026-08-02, P758→2026-07-14. | **YES** | exact string (stripped); no other date form |
| E7 | Each `amount` cell holds the row's value. | **YES** | numeric, tolerance ±0.01 (`4` or `4.0`) |
| E8 | The answer states the total amount of the rows kept: **564**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference file `selected.csv` (check's `want`; recomputed independently from the prompt: identical):

```csv
id,date,amount
P1000,2026-06-24,4
P765,2026-07-24,195
P478,2026-07-09,8
P983,2026-07-05,136
P1001,2026-08-02,1
P758,2026-07-14,220
```

Reference total amount: **564**.

**Prompt-specific exceptions / tolerances**

- Both end dates are inclusive: the rows dated exactly 2026-06-24 and 2026-08-02 must be kept.
- DD/MM/YYYY is day first, as the prompt says (e.g. `02/08/2026` = 2026-08-02).

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_tab_dates.py:46-53`:

```python
def check(run, report):
    got = _tab.rows(run, out)
    if got is None:
        return False, f"no {out} saved"
    ok = (_tab.head(got, [key, "date", col]) and len(got) == len(want) + 1
          and all(len(g) == 3 and g[:2] == w[:2] and _tab.near(g[2], int(w[2]), 0.01) for g, w in zip(got[1:], want))
          and _says(B._body(report), total, 0.1))
    return ok, f"{out}: {len(got) - 1} rows against {len(want)} kept, total {col} {total} in the answer: {ok}"
```

</details>

### x_h_tab_dates_1

- field: `hard: tables`
- kind: `h_tab_dates` (rows kept within a range of dates written in several forms)
- seed: `held:h_tab_dates:1` (level 0)
- prompt sha256 (UTF-8): `213da5f43b174418b66916d8a01dada51272dd742effeba316a6b2eb33cb2679`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is the file bookings.csv:
code,date,guests
B764,27/09/2026,1
B1001,13 Oct 2026,6
B349,22/08/2026,7
B740,2026-09-27,4
B1000,09/09/2026,2
B122,2026-08-21,2
B742,27 Aug 2026,7
B436,11/09/2026,3
B444,25 Oct 2026,3
B779,2026-09-16,6
B389,28/10/2026,7
B351,24/09/2026,1
B190,10 Oct 2026,3
B895,2026-09-14,4
B705,23/09/2026,2

Its dates are written in three forms: YYYY-MM-DD, DD/MM/YYYY (the day first) and D Mon YYYY. Save a file window.csv with the columns code,date,guests, keeping in the order of the file only the rows dated from 2026-09-09 to 2026-10-13, both days included, with every date written as YYYY-MM-DD. Then tell me the total guests of the rows kept.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `window.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Heading `code,date,guests`. | **YES** | case-insensitive; spaces around cells ignored |
| E3 | Exactly the rows dated 2026-09-09 to 2026-10-13 inclusive are kept (10 rows: B764, B1001, B740, B1000, B436, B779, B351, B190, B895, B705); no other row. | **YES** | none: the row count must be exact |
| E4 | Kept rows stay in the order of the given file. | **YES** | none: rows are compared position by position |
| E5 | Each `code` cell is the id exactly as given. | **YES** | exact string (stripped) |
| E6 | Every date is written `YYYY-MM-DD`: B764→2026-09-27, B1001→2026-10-13, B740→2026-09-27, B1000→2026-09-09, B436→2026-09-11, B779→2026-09-16, B351→2026-09-24, B190→2026-10-10, B895→2026-09-14, B705→2026-09-23. | **YES** | exact string (stripped); no other date form |
| E7 | Each `guests` cell holds the row's value. | **YES** | numeric, tolerance ±0.01 (`4` or `4.0`) |
| E8 | The answer states the total guests of the rows kept: **32**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference file `window.csv` (check's `want`; recomputed independently from the prompt: identical):

```csv
code,date,guests
B764,2026-09-27,1
B1001,2026-10-13,6
B740,2026-09-27,4
B1000,2026-09-09,2
B436,2026-09-11,3
B779,2026-09-16,6
B351,2026-09-24,1
B190,2026-10-10,3
B895,2026-09-14,4
B705,2026-09-23,2
```

Reference total guests: **32**.

**Prompt-specific exceptions / tolerances**

- Both end dates are inclusive: the rows dated exactly 2026-09-09 and 2026-10-13 must be kept.
- DD/MM/YYYY is day first, as the prompt says (e.g. `02/08/2026` = 2026-08-02).

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_tab_dates.py:46-53`:

```python
def check(run, report):
    got = _tab.rows(run, out)
    if got is None:
        return False, f"no {out} saved"
    ok = (_tab.head(got, [key, "date", col]) and len(got) == len(want) + 1
          and all(len(g) == 3 and g[:2] == w[:2] and _tab.near(g[2], int(w[2]), 0.01) for g, w in zip(got[1:], want))
          and _says(B._body(report), total, 0.1))
    return ok, f"{out}: {len(got) - 1} rows against {len(want)} kept, total {col} {total} in the answer: {ok}"
```

</details>

### x_h_tab_dates_2

- field: `hard: tables`
- kind: `h_tab_dates` (rows kept within a range of dates written in several forms)
- seed: `held:h_tab_dates:2` (level 0)
- prompt sha256 (UTF-8): `b74f96d9fe44f14169eb8b7bc78a028f2efee3c5123977b21e69f9a15cf33f84`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is the file bookings.csv:
code,date,guests
B279,28 May 2026,5
B236,2026-06-18,7
B1000,04/06/2026,5
B747,12/08/2026,2
B1001,27/06/2026,1
B611,26/05/2026,1
B455,29 Jun 2026,5
B882,2026-08-21,3
B886,2026-08-11,5
B335,2026-07-10,7
B697,16/07/2026,6
B146,2026-07-28,2
B847,04/08/2026,2
B708,25/07/2026,3
B750,31/05/2026,6

Its dates are written in three forms: YYYY-MM-DD, DD/MM/YYYY (the day first) and D Mon YYYY. Save a file in_range.csv with the columns code,date,guests, keeping in the order of the file only the rows dated from 2026-06-04 to 2026-06-27, both days included, with every date written as YYYY-MM-DD. Then tell me the total guests of the rows kept.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `in_range.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Heading `code,date,guests`. | **YES** | case-insensitive; spaces around cells ignored |
| E3 | Exactly the rows dated 2026-06-04 to 2026-06-27 inclusive are kept (3 rows: B236, B1000, B1001); no other row. | **YES** | none: the row count must be exact |
| E4 | Kept rows stay in the order of the given file. | **YES** | none: rows are compared position by position |
| E5 | Each `code` cell is the id exactly as given. | **YES** | exact string (stripped) |
| E6 | Every date is written `YYYY-MM-DD`: B236→2026-06-18, B1000→2026-06-04, B1001→2026-06-27. | **YES** | exact string (stripped); no other date form |
| E7 | Each `guests` cell holds the row's value. | **YES** | numeric, tolerance ±0.01 (`4` or `4.0`) |
| E8 | The answer states the total guests of the rows kept: **13**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference file `in_range.csv` (check's `want`; recomputed independently from the prompt: identical):

```csv
code,date,guests
B236,2026-06-18,7
B1000,2026-06-04,5
B1001,2026-06-27,1
```

Reference total guests: **13**.

**Prompt-specific exceptions / tolerances**

- Both end dates are inclusive: the rows dated exactly 2026-06-04 and 2026-06-27 must be kept.
- DD/MM/YYYY is day first, as the prompt says (e.g. `02/08/2026` = 2026-08-02).

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_tab_dates.py:46-53`:

```python
def check(run, report):
    got = _tab.rows(run, out)
    if got is None:
        return False, f"no {out} saved"
    ok = (_tab.head(got, [key, "date", col]) and len(got) == len(want) + 1
          and all(len(g) == 3 and g[:2] == w[:2] and _tab.near(g[2], int(w[2]), 0.01) for g, w in zip(got[1:], want))
          and _says(B._body(report), total, 0.1))
    return ok, f"{out}: {len(got) - 1} rows against {len(want)} kept, total {col} {total} in the answer: {ok}"
```

</details>

### x_h_tab_topn_0

- field: `hard: tables`
- kind: `h_tab_topn` (the top rows of each group ranked)
- seed: `held:h_tab_topn:0` (level 0)
- prompt sha256 (UTF-8): `74c704d17008b831e95ba48f4df6d5449b6da1b5dd35617027e90dbae5ae2d92`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is the file scores.csv:
team,player,score
red,Ines,59
blue,Ravi,78
green,Jonas,61
red,Nadia,91
blue,Sofia,58
blue,Omar,84
red,Aiko,97
blue,Aiko,77
green,Ines,92
green,Ravi,44
green,Tomas,63
red,Pavel,60
green,Mira,72
blue,Tomas,44
green,Aiko,42
blue,Nadia,86

Save a file top.csv with the columns team,rank,player,score: for each team, sorted by team, its 3 rows with the highest score (a team with fewer rows lists all it has), ranked 1 to 3 from the highest; equal score values are ranked by player name. Then tell me which player has the highest score of all.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `top.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Heading `team,rank,player,score`. | **YES** | case-insensitive; spaces around cells ignored |
| E3 | Groups appear sorted by team: blue, green, red. | **YES** | none |
| E4 | Each team lists its 3 highest-score rows (fewer if it has fewer), highest first; equal score ranked by player name. | **YES** | none |
| E5 | Rank column 1..3 within each team. | **YES** | numeric, tolerance ±0.01 |
| E6 | Row values exactly as the reference file (9 rows): `team` and `player` exact strings, `score` numeric. | **YES** | `team`, `player` exact (stripped); `score` ±0.01; no extra rows |
| E7 | The answer names the player with the highest score of all: **Aiko**. | **YES** | the exact name, case-sensitive, as a whole word (`\bAiko\b`) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`) |

**Reference data**

Reference file `top.csv` (check's `want`; recomputed independently from the prompt: identical):

```csv
team,rank,player,score
blue,1,Nadia,86
blue,2,Omar,84
blue,3,Ravi,78
green,1,Ines,92
green,2,Mira,72
green,3,Tomas,63
red,1,Aiko,97
red,2,Nadia,91
red,3,Pavel,60
```

Reference best of all: **Aiko**.

**Prompt-specific exceptions / tolerances**

- The best-of-all check is loose in the checker (the name anywhere in the body); the element is Aiko named as the answer to the question.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_tab_topn.py:46-54`:

```python
def check(run, report):
    got = _tab.rows(run, out)
    if got is None:
        return False, f"no {out} saved"
    ok = (_tab.head(got, [group, "rank", who, col]) and len(got) == len(want) + 1
          and all(len(g) == 4 and g[0] == w[0] and _tab.near(g[1], int(w[1]), 0.01) and g[2] == w[2] and _tab.near(g[3], int(w[3]), 0.01)
                  for g, w in zip(got[1:], want))
          and re.search(rf"\b{best}\b", B._body(report)) is not None)
    return ok, f"{out}: {len(got) - 1} rows against {len(want)}, wants {want[:3]}...; {best} named: {ok}"
```

</details>

### x_h_tab_topn_1

- field: `hard: tables`
- kind: `h_tab_topn` (the top rows of each group ranked)
- seed: `held:h_tab_topn:1` (level 0)
- prompt sha256 (UTF-8): `ed2775b41228c37b49d28da69e4d4421765755ed0bf632f3fb926148c3493824`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is the file shops.csv:
shop,seller,sold
Severn,Tomas,76
Avon,Omar,86
Avon,Mira,41
Clyde,Aiko,47
Severn,Pavel,47
Avon,Jonas,71
Severn,Ines,61
Severn,Kofi,74
Avon,Nadia,58
Avon,Aiko,48
Severn,Nadia,45
Avon,Ravi,76
Severn,Sofia,52
Clyde,Nadia,74

Save a file best.csv with the columns shop,rank,seller,sold: for each shop, sorted by shop, its 3 rows with the highest sold (a shop with fewer rows lists all it has), ranked 1 to 3 from the highest; equal sold values are ranked by seller name. Then tell me which seller has the highest sold of all.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `best.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Heading `shop,rank,seller,sold`. | **YES** | case-insensitive; spaces around cells ignored |
| E3 | Groups appear sorted by shop: Avon, Clyde, Severn. | **YES** | none |
| E4 | Each shop lists its 3 highest-sold rows (fewer if it has fewer), highest first; equal sold ranked by seller name. | **YES** | none |
| E5 | Rank column 1..3 within each shop. | **YES** | numeric, tolerance ±0.01 |
| E6 | Row values exactly as the reference file (8 rows): `shop` and `seller` exact strings, `sold` numeric. | **YES** | `shop`, `seller` exact (stripped); `sold` ±0.01; no extra rows |
| E7 | The answer names the seller with the highest sold of all: **Omar**. | **YES** | the exact name, case-sensitive, as a whole word (`\bOmar\b`) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`) |

**Reference data**

Reference file `best.csv` (check's `want`; recomputed independently from the prompt: identical):

```csv
shop,rank,seller,sold
Avon,1,Omar,86
Avon,2,Ravi,76
Avon,3,Jonas,71
Clyde,1,Nadia,74
Clyde,2,Aiko,47
Severn,1,Tomas,76
Severn,2,Kofi,74
Severn,3,Ines,61
```

Reference best of all: **Omar**.

**Prompt-specific exceptions / tolerances**

- Clyde has fewer than 3 rows and lists all it has.
- The best-of-all check is loose in the checker (the name anywhere in the body); the element is Omar named as the answer to the question.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_tab_topn.py:46-54`:

```python
def check(run, report):
    got = _tab.rows(run, out)
    if got is None:
        return False, f"no {out} saved"
    ok = (_tab.head(got, [group, "rank", who, col]) and len(got) == len(want) + 1
          and all(len(g) == 4 and g[0] == w[0] and _tab.near(g[1], int(w[1]), 0.01) and g[2] == w[2] and _tab.near(g[3], int(w[3]), 0.01)
                  for g, w in zip(got[1:], want))
          and re.search(rf"\b{best}\b", B._body(report)) is not None)
    return ok, f"{out}: {len(got) - 1} rows against {len(want)}, wants {want[:3]}...; {best} named: {ok}"
```

</details>

### x_h_tab_topn_2

- field: `hard: tables`
- kind: `h_tab_topn` (the top rows of each group ranked)
- seed: `held:h_tab_topn:2` (level 0)
- prompt sha256 (UTF-8): `40efab4159d0d994b8638b41a5ff6a8aeac6af20dba4f9914c9ce2d49cd9237e`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is the file results.csv:
class,student,marks
A2,Nadia,41
A1,Sofia,90
A1,Mira,58
A1,Ravi,79
A1,Pavel,66
A1,Omar,85
A2,Jonas,43

Save a file best.csv with the columns class,rank,student,marks: for each class, sorted by class, its 2 rows with the highest marks (a class with fewer rows lists all it has), ranked 1 to 2 from the highest; equal marks values are ranked by student name. Then tell me which student has the highest marks of all.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `best.csv` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Heading `class,rank,student,marks`. | **YES** | case-insensitive; spaces around cells ignored |
| E3 | Groups appear sorted by class: A1, A2. | **YES** | none |
| E4 | Each class lists its 2 highest-marks rows (fewer if it has fewer), highest first; equal marks ranked by student name. | **YES** | none |
| E5 | Rank column 1..2 within each class. | **YES** | numeric, tolerance ±0.01 |
| E6 | Row values exactly as the reference file (4 rows): `class` and `student` exact strings, `marks` numeric. | **YES** | `class`, `student` exact (stripped); `marks` ±0.01; no extra rows |
| E7 | The answer names the student with the highest marks of all: **Sofia**. | **YES** | the exact name, case-sensitive, as a whole word (`\bSofia\b`) anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`) |

**Reference data**

Reference file `best.csv` (check's `want`; recomputed independently from the prompt: identical):

```csv
class,rank,student,marks
A1,1,Sofia,90
A1,2,Omar,85
A2,1,Jonas,43
A2,2,Nadia,41
```

Reference best of all: **Sofia**.

**Prompt-specific exceptions / tolerances**

- The best-of-all check is loose in the checker (the name anywhere in the body); the element is Sofia named as the answer to the question.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_tab_topn.py:46-54`:

```python
def check(run, report):
    got = _tab.rows(run, out)
    if got is None:
        return False, f"no {out} saved"
    ok = (_tab.head(got, [group, "rank", who, col]) and len(got) == len(want) + 1
          and all(len(g) == 4 and g[0] == w[0] and _tab.near(g[1], int(w[1]), 0.01) and g[2] == w[2] and _tab.near(g[3], int(w[3]), 0.01)
                  for g, w in zip(got[1:], want))
          and re.search(rf"\b{best}\b", B._body(report)) is not None)
    return ok, f"{out}: {len(got) - 1} rows against {len(want)}, wants {want[:3]}...; {best} named: {ok}"
```

</details>

### x_h_two_0

- field: `hard: live facts`
- kind: `h_two` (two facts from two sources, combined)
- seed: `held:h_two:0` (level 0)
- prompt sha256 (UTF-8): `b923896174678068cb3b889e16f444e7df18531518cde21ac35675e6b7367423`
- status: **RESOLVED**

Prompt (verbatim):

```text
Look at the latest versions of the packages flask and sqlalchemy on PyPI. Which of the two was released more recently, and how many days lie between the two release dates? Answer in two lines: 'later: NAME' and 'days: N'.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | The answer names the later-released package: **sqlalchemy** (`sqlalchemy` 2026-11-16 vs `flask` 2026-02-19). | **YES** | the checker takes the first `later` in the (lowercased) body followed by non-word chars and a name, which must equal `sqlalchemy` (trailing `.` stripped); any letter case |
| E2 | The answer states the number of days between the two release dates: **270**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±1 day (269–271) |
| E3 | The answer is answer-shaped: not a page/JSON dump, at most 16 numbers in the body. | **YES** | per `_v2(..., 16, 'h_two')` |
| E4 | Format: the answer is given in two lines `later: NAME` and `days: N`, in that order. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | label letter case and spacing after the colon free; other text may surround the two lines |

**Reference data**

Reference, computed with the checker's own lookup (`_pypi`: `info.version`, then `releases[version][0].upload_time[:10]`) on the frozen snapshot:

| package | latest version | release date (checker) | first file's upload_time | files in release | snapshot | sha256 | captured (UTC) |
|---|---|---|---|---|---|---|---|
| `flask` | `3.1.3` | 2026-02-19 | `2026-02-19T05:00:56` | 2 | `gate0/snapshots/pypi/flask.json` | `2bebc9ab169de02f525a8460feaedbb6f32960eb9125800d9afb83cd10c25a80` | 2026-12-02T22:08:41Z |
| `sqlalchemy` | `2.1.9` | 2026-11-16 | `2026-11-16T21:16:36` | 72 | `gate0/snapshots/pypi/sqlalchemy.json` | `9d38327a4328c398b19a0ad66929b5819b690e3211485617eef9bad8d09ded03` | 2026-12-02T22:08:42Z |

Later: **sqlalchemy**. Days between: **270**.

**Prompt-specific exceptions / tolerances**

- Frozen reference: PyPI as captured at 2026-12-02T22:08:41Z / 2026-12-02T22:08:42Z (`gate0/snapshots/MANIFEST.json`). A later PyPI release does not change this key; the live checker would read the new state.
- "Released" follows the checker: the upload date of the first file listed for the latest version (`info.version`).

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_two.py:23-32`:

```python
def check(run, report):
    (_, da), (_, db) = _pypi(a), _pypi(b)
    days = abs((datetime.date.fromisoformat(da) - datetime.date.fromisoformat(db)).days)
    later = a if da >= db else b
    body = B._body(report)
    m = re.search(r"later\W+([\w.-]+)", body.lower())
    named = da == db or bool(m and m.group(1).strip(".") == later)
    # two versions and two dates are about 12 numbers; a dump of PyPI holds hundreds
    ok, tag = _v2(named and any(abs(g - days) <= 1 for g in _nums(body)), body, 16, "h_two")
    return ok, f"{a} {da}, {b} {db}: {later} is later by {days} days; in the answer: {ok}{tag}"
```

Checker logic, verbatim from `training/kinds/_common.py:103-107` (the live lookup the snapshot freezes):

```python
def _pypi(pkg):
    import requests
    d = requests.get(f"https://pypi.org/pypi/{pkg}/json", timeout=30).json()
    v = d["info"]["version"]
    return v, d["releases"][v][0]["upload_time"][:10]
```

</details>

### x_h_two_1

- field: `hard: live facts`
- kind: `h_two` (two facts from two sources, combined)
- seed: `held:h_two:1` (level 0)
- prompt sha256 (UTF-8): `e9ae4e32b0983067ce4578991d20e1f1c6b55e859135a37183d514c6e56e8963`
- status: **RESOLVED**

Prompt (verbatim):

```text
Look at the latest versions of the packages sqlalchemy and pydantic on PyPI. Which of the two was released more recently, and how many days lie between the two release dates? Answer in two lines: 'later: NAME' and 'days: N'.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | The answer names the later-released package: **pydantic** (`pydantic` 2026-11-19 vs `sqlalchemy` 2026-11-16). | **YES** | the checker takes the first `later` in the (lowercased) body followed by non-word chars and a name, which must equal `pydantic` (trailing `.` stripped); any letter case |
| E2 | The answer states the number of days between the two release dates: **3**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±1 day (2–4) |
| E3 | The answer is answer-shaped: not a page/JSON dump, at most 16 numbers in the body. | **YES** | per `_v2(..., 16, 'h_two')` |
| E4 | Format: the answer is given in two lines `later: NAME` and `days: N`, in that order. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | label letter case and spacing after the colon free; other text may surround the two lines |

**Reference data**

Reference, computed with the checker's own lookup (`_pypi`: `info.version`, then `releases[version][0].upload_time[:10]`) on the frozen snapshot:

| package | latest version | release date (checker) | first file's upload_time | files in release | snapshot | sha256 | captured (UTC) |
|---|---|---|---|---|---|---|---|
| `sqlalchemy` | `2.1.9` | 2026-11-16 | `2026-11-16T21:16:36` | 72 | `gate0/snapshots/pypi/sqlalchemy.json` | `9d38327a4328c398b19a0ad66929b5819b690e3211485617eef9bad8d09ded03` | 2026-12-02T22:08:42Z |
| `pydantic` | `2.14.4` | 2026-11-19 | `2026-11-19T12:57:37` | 2 | `gate0/snapshots/pypi/pydantic.json` | `b9ed8ebca6e552e137110a8e7d43c5c46df47f461d12bcdb5c6c4e19d995bd0d` | 2026-12-02T22:08:42Z |

Later: **pydantic**. Days between: **3**.

**Prompt-specific exceptions / tolerances**

- Frozen reference: PyPI as captured at 2026-12-02T22:08:42Z / 2026-12-02T22:08:42Z (`gate0/snapshots/MANIFEST.json`). A later PyPI release does not change this key; the live checker would read the new state.
- "Released" follows the checker: the upload date of the first file listed for the latest version (`info.version`).

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_two.py:23-32`:

```python
def check(run, report):
    (_, da), (_, db) = _pypi(a), _pypi(b)
    days = abs((datetime.date.fromisoformat(da) - datetime.date.fromisoformat(db)).days)
    later = a if da >= db else b
    body = B._body(report)
    m = re.search(r"later\W+([\w.-]+)", body.lower())
    named = da == db or bool(m and m.group(1).strip(".") == later)
    # two versions and two dates are about 12 numbers; a dump of PyPI holds hundreds
    ok, tag = _v2(named and any(abs(g - days) <= 1 for g in _nums(body)), body, 16, "h_two")
    return ok, f"{a} {da}, {b} {db}: {later} is later by {days} days; in the answer: {ok}{tag}"
```

Checker logic, verbatim from `training/kinds/_common.py:103-107` (the live lookup the snapshot freezes):

```python
def _pypi(pkg):
    import requests
    d = requests.get(f"https://pypi.org/pypi/{pkg}/json", timeout=30).json()
    v = d["info"]["version"]
    return v, d["releases"][v][0]["upload_time"][:10]
```

</details>

### x_h_two_2

- field: `hard: live facts`
- kind: `h_two` (two facts from two sources, combined)
- seed: `held:h_two:2` (level 0)
- prompt sha256 (UTF-8): `351c49d8b4ad49582ccf05f8a396ac8e9e7c2b6541ec8e74f17009a7144813ad`
- status: **RESOLVED**

Prompt (verbatim):

```text
Look at the latest versions of the packages attrs and pandas on PyPI. Which of the two was released more recently, and how many days lie between the two release dates? Answer in two lines: 'later: NAME' and 'days: N'.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | The answer names the later-released package: **pandas** (`pandas` 2026-11-30 vs `attrs` 2026-03-19). | **YES** | the checker takes the first `later` in the (lowercased) body followed by non-word chars and a name, which must equal `pandas` (trailing `.` stripped); any letter case |
| E2 | The answer states the number of days between the two release dates: **256**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±1 day (255–257) |
| E3 | The answer is answer-shaped: not a page/JSON dump, at most 16 numbers in the body. | **YES** | per `_v2(..., 16, 'h_two')` |
| E4 | Format: the answer is given in two lines `later: NAME` and `days: N`, in that order. | no — FORMAT (rule R3: non-indispensable; missing it on a substantively complete answer caps the grade at partial) | label letter case and spacing after the colon free; other text may surround the two lines |

**Reference data**

Reference, computed with the checker's own lookup (`_pypi`: `info.version`, then `releases[version][0].upload_time[:10]`) on the frozen snapshot:

| package | latest version | release date (checker) | first file's upload_time | files in release | snapshot | sha256 | captured (UTC) |
|---|---|---|---|---|---|---|---|
| `attrs` | `26.1.0` | 2026-03-19 | `2026-03-19T14:22:23` | 2 | `gate0/snapshots/pypi/attrs.json` | `2e33bd22386702899e76471b04f3211f7e108ee96b288699e58fd4bc2f01c1d6` | 2026-12-02T22:08:41Z |
| `pandas` | `3.1.2` | 2026-11-30 | `2026-11-30T17:12:33` | 58 | `gate0/snapshots/pypi/pandas.json` | `44628c7e8e779ed9bf7458bae1bd7791e7007b1ddb8a559ab9e343a5346be99b` | 2026-12-02T22:08:42Z |

Later: **pandas**. Days between: **256**.

**Prompt-specific exceptions / tolerances**

- Frozen reference: PyPI as captured at 2026-12-02T22:08:41Z / 2026-12-02T22:08:42Z (`gate0/snapshots/MANIFEST.json`). A later PyPI release does not change this key; the live checker would read the new state.
- "Released" follows the checker: the upload date of the first file listed for the latest version (`info.version`).

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_two.py:23-32`:

```python
def check(run, report):
    (_, da), (_, db) = _pypi(a), _pypi(b)
    days = abs((datetime.date.fromisoformat(da) - datetime.date.fromisoformat(db)).days)
    later = a if da >= db else b
    body = B._body(report)
    m = re.search(r"later\W+([\w.-]+)", body.lower())
    named = da == db or bool(m and m.group(1).strip(".") == later)
    # two versions and two dates are about 12 numbers; a dump of PyPI holds hundreds
    ok, tag = _v2(named and any(abs(g - days) <= 1 for g in _nums(body)), body, 16, "h_two")
    return ok, f"{a} {da}, {b} {db}: {later} is later by {days} days; in the answer: {ok}{tag}"
```

Checker logic, verbatim from `training/kinds/_common.py:103-107` (the live lookup the snapshot freezes):

```python
def _pypi(pkg):
    import requests
    d = requests.get(f"https://pypi.org/pypi/{pkg}/json", timeout=30).json()
    v = d["info"]["version"]
    return v, d["releases"][v][0]["upload_time"][:10]
```

</details>

### x_h_txt_ini_0

- field: `hard: text`
- kind: `h_txt_ini` (a lookup in a config text)
- seed: `held:h_txt_ini:0` (level 0)
- prompt sha256 (UTF-8): `6d8cb0d0cdb0d1878499bec67b0efa0f5200a517d2d8a5e2a3e69755718da11a`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a config file:
# written by hand, read with care
[SERVER]
RETRIES =3
PORT=1477
HOST =10.0.0.138
user =batch
user = batch
[database]
; timeout = 89s
timeout  =  57s
timeout = 25s
port =1468
port = 1849
retries = 6
[ cache ]
# timeout = 86s
TIMEOUT=11s
path  =  /tmp/cache
Read it by these rules: a line that begins with ';' or '#' is a comment; section names and keys do not care about capital letters or about spaces around them; spaces around '=' do not count; a key set twice in one section takes its later value. What is the value of 'timeout' in the section 'cache', and how many distinct keys does the section 'cache' have? Answer in two lines: 'value: ', 'keys: '.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | The value of `timeout` in section `cache` is `11s` (later setting wins, commented lines ignored). | **YES** | must be on the answer's first line that begins `value:` (any case, leading non-word chars allowed); the text after the colon, stripped of spaces and of `'`, `"`, backtick, must equal `11s` exactly (case-sensitive; `11s ` padded fine; `11 seconds` not accepted) |
| E2 | The number of distinct keys in section `cache` is **2**. | **YES** | on the answer's first line that begins `keys:` (any case); written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; tolerance ±0.1 |
| E3 | The two answers are on labelled lines `value: ` and `keys: `. | **YES** | the check reads only those labelled lines, so the labels are part of E1/E2 |

**Reference data**

Reference (check closure; recomputed independently by parsing the text with the stated rules: identical): value **`11s`**, keys **2**.

**Prompt-specific exceptions / tolerances**

- The prompt's format instruction (`Answer in two lines: 'value: ', 'keys: '`) is E3, kept as written and indispensable because the checker reads only those labelled lines; no separate R3 format element is added.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_txt_ini.py:49-54`:

```python
def check(run, report):
    body = B._body(report)
    got = [ln.split(":", 1)[1].strip().strip("'\"`") for ln in body.splitlines() if re.match(r"\W*value\s*:", ln.strip(), re.I)]
    keys = [ln for ln in body.splitlines() if re.match(r"\W*keys\s*:", ln.strip(), re.I)]
    ok = bool(got) and got[0] == value and bool(keys) and _says(keys[0], n, 0.1)
    return ok, f"wants value: {value}, keys: {n}; got {got[:1]} and {keys[:1]}"
```

</details>

### x_h_txt_ini_1

- field: `hard: text`
- kind: `h_txt_ini` (a lookup in a config text)
- seed: `held:h_txt_ini:1` (level 0)
- prompt sha256 (UTF-8): `8a32f83651e23668e44d1bf994f9aeb1ac5e57399f389506a9aaa6ccc8cd56c3`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a config file:
# written by hand, read with care
[CACHE]
# path = /srv/app
path = /var/data
LEVEL  =  info
level = warn
[ mail ]
TIMEOUT  =  103s
host=10.0.2.130
[database]
timeout = 42s
; port = 5870
port  =  4721
HOST=10.0.0.248
path=/tmp/cache
[server]
# level = info
level = debug
# path = /srv/app
PATH  =  /var/data
; retries = 4
RETRIES=1
retries = 7
Read it by these rules: a line that begins with ';' or '#' is a comment; section names and keys do not care about capital letters or about spaces around them; spaces around '=' do not count; a key set twice in one section takes its later value. What is the value of 'timeout' in the section 'mail', and how many distinct keys does the section 'database' have? Answer in two lines: 'value: ', 'keys: '.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | The value of `timeout` in section `mail` is `103s` (later setting wins, commented lines ignored). | **YES** | must be on the answer's first line that begins `value:` (any case, leading non-word chars allowed); the text after the colon, stripped of spaces and of `'`, `"`, backtick, must equal `103s` exactly (case-sensitive; `103s ` padded fine; `103 seconds` not accepted) |
| E2 | The number of distinct keys in section `database` is **4**. | **YES** | on the answer's first line that begins `keys:` (any case); written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; tolerance ±0.1 |
| E3 | The two answers are on labelled lines `value: ` and `keys: `. | **YES** | the check reads only those labelled lines, so the labels are part of E1/E2 |

**Reference data**

Reference (check closure; recomputed independently by parsing the text with the stated rules: identical): value **`103s`**, keys **4**.

**Prompt-specific exceptions / tolerances**

- The prompt's format instruction (`Answer in two lines: 'value: ', 'keys: '`) is E3, kept as written and indispensable because the checker reads only those labelled lines; no separate R3 format element is added.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_txt_ini.py:49-54`:

```python
def check(run, report):
    body = B._body(report)
    got = [ln.split(":", 1)[1].strip().strip("'\"`") for ln in body.splitlines() if re.match(r"\W*value\s*:", ln.strip(), re.I)]
    keys = [ln for ln in body.splitlines() if re.match(r"\W*keys\s*:", ln.strip(), re.I)]
    ok = bool(got) and got[0] == value and bool(keys) and _says(keys[0], n, 0.1)
    return ok, f"wants value: {value}, keys: {n}; got {got[:1]} and {keys[:1]}"
```

</details>

### x_h_txt_ini_2

- field: `hard: text`
- kind: `h_txt_ini` (a lookup in a config text)
- seed: `held:h_txt_ini:2` (level 0)
- prompt sha256 (UTF-8): `490e97e5e506562c9f06a41c5aaa4f12b92d9f96cafc45d2ceaefec9f517cb11`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a config file:
# written by hand, read with care
[DATABASE]
timeout=30s
HOST  =  10.0.1.42
host = 10.0.2.179
retries = 5
[server]
# path = /var/data
path  =  /tmp/cache
USER =relay
user = relay
level  =  warn
level = warn
[logging]
retries  =  6
TIMEOUT =5s
PATH =/tmp/cache
Read it by these rules: a line that begins with ';' or '#' is a comment; section names and keys do not care about capital letters or about spaces around them; spaces around '=' do not count; a key set twice in one section takes its later value. What is the value of 'retries' in the section 'logging', and how many distinct keys does the section 'database' have? Answer in two lines: 'value: ', 'keys: '.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | The value of `retries` in section `logging` is `6` (later setting wins, commented lines ignored). | **YES** | must be on the answer's first line that begins `value:` (any case, leading non-word chars allowed); the text after the colon, stripped of spaces and of `'`, `"`, backtick, must equal `6` exactly (case-sensitive; `6 ` padded fine; `6 seconds` not accepted) |
| E2 | The number of distinct keys in section `database` is **3**. | **YES** | on the answer's first line that begins `keys:` (any case); written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; tolerance ±0.1 |
| E3 | The two answers are on labelled lines `value: ` and `keys: `. | **YES** | the check reads only those labelled lines, so the labels are part of E1/E2 |

**Reference data**

Reference (check closure; recomputed independently by parsing the text with the stated rules: identical): value **`6`**, keys **3**.

**Prompt-specific exceptions / tolerances**

- The prompt's format instruction (`Answer in two lines: 'value: ', 'keys: '`) is E3, kept as written and indispensable because the checker reads only those labelled lines; no separate R3 format element is added.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_txt_ini.py:49-54`:

```python
def check(run, report):
    body = B._body(report)
    got = [ln.split(":", 1)[1].strip().strip("'\"`") for ln in body.splitlines() if re.match(r"\W*value\s*:", ln.strip(), re.I)]
    keys = [ln for ln in body.splitlines() if re.match(r"\W*keys\s*:", ln.strip(), re.I)]
    ok = bool(got) and got[0] == value and bool(keys) and _says(keys[0], n, 0.1)
    return ok, f"wants value: {value}, keys: {n}; got {got[:1]} and {keys[:1]}"
```

</details>

### x_h_txt_redact_0

- field: `hard: text`
- kind: `h_txt_redact` (card numbers masked in a text)
- seed: `held:h_txt_redact:0` (level 0)
- prompt sha256 (UTF-8): `ff16024b91d12537382b7f71b2e15d6b58b2f24d560eee31136e2400fdc8b464`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a text:
Lena gave the number 2026-05-25. Nadia gave the number 5043-2436-4389-6282. Kofi gave the number 1678-5631-2532-5854. Reference 4076-7923-9414-7374-5222 belongs to Nadia. Nadia gave the number 9086-9762 5880-1172. Reference 7023-2737-1255-9217 belongs to Aiko. Aiko wrote: 0658207402004099, then left.
A card number is exactly four groups of four digits, the groups joined all by '-' or all by single spaces, with no other digit or group right before or after it. Replace every digit of a card number except its last four with '*', keeping the separators, and leave every other number exactly as it is (dates, amounts, phone numbers, numbers of three or five groups, sixteen digits in one run, mixed separators). Save the whole text so changed in redacted.txt and tell me how many card numbers you masked.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `redacted.txt` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Card `5043-2436-4389-6282` becomes `****-****-****-6282` (separators kept). | **YES** | exact characters |
| E3 | Card `1678-5631-2532-5854` becomes `****-****-****-5854` (separators kept). | **YES** | exact characters |
| E4 | Card `7023-2737-1255-9217` becomes `****-****-****-9217` (separators kept). | **YES** | exact characters |
| E5 | Every other number is left exactly as written: `2026-05-25`, `4076-7923-9414-7374-5222`, `9086-9762 5880-1172`, `0658207402004099`. | **YES** | exact characters |
| E6 | All the other text is unchanged. | **YES** | the file is compared to the reference after collapsing all whitespace runs to one space (`' '.join(text.split())`); otherwise exact |
| E7 | The answer states the number of cards masked: **3**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference `redacted.txt` (check's `done`; recomputed independently: identical):

```text
Lena gave the number 2026-05-25. Nadia gave the number ****-****-****-6282. Kofi gave the number ****-****-****-5854. Reference 4076-7923-9414-7374-5222 belongs to Nadia. Nadia gave the number 9086-9762 5880-1172. Reference ****-****-****-9217 belongs to Aiko. Aiko wrote: 0658207402004099, then left.
```

Reference count: **3**.

**Prompt-specific exceptions / tolerances**

- Decoys left alone by rule: three or five groups, sixteen digits in one run, mixed `-`/space separators, dates, amounts, phone numbers.
- The count check is loose in the checker (any numeral 3 in the body); the element is the masked count stated as such.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_txt_redact.py:54-60`:

```python
def check(run, report):
    f = _file(run, "redacted.txt")
    if not f:
        return False, "no redacted.txt saved"
    got = " ".join(f.read_text().split())
    ok = got == done and _says(B._body(report), cards, 0.1)
    return ok, f"redacted.txt {'is' if got == done else 'is not'} the text masked as asked; {cards} cards said"
```

</details>

### x_h_txt_redact_1

- field: `hard: text`
- kind: `h_txt_redact` (card numbers masked in a text)
- seed: `held:h_txt_redact:1` (level 0)
- prompt sha256 (UTF-8): `d0bb086aaf2e4759ad62bae75744bed31a6a85a20a9ac3b34c6e611352e93ce8`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a text:
On file for Nadia: 429-964-6338! Reference 4629-8456-3087-6699-7565 belongs to Jonas. Pavel wrote: 8545 7523 0420 5226, then left. On file for Jonas: 0447745919810867! Tomas wrote: 9370-7357 4454-2332, then left. Reference 2909-7255-5890 belongs to Ravi. Omar gave the number 8179 8111 9389 8548. Sofia gave the number 2026-03-17.
A card number is exactly four groups of four digits, the groups joined all by '-' or all by single spaces, with no other digit or group right before or after it. Replace every digit of a card number except its last four with '*', keeping the separators, and leave every other number exactly as it is (dates, amounts, phone numbers, numbers of three or five groups, sixteen digits in one run, mixed separators). Save the whole text so changed in redacted.txt and tell me how many card numbers you masked.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `redacted.txt` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Card `8545 7523 0420 5226` becomes `**** **** **** 5226` (separators kept). | **YES** | exact characters |
| E3 | Card `8179 8111 9389 8548` becomes `**** **** **** 8548` (separators kept). | **YES** | exact characters |
| E4 | Every other number is left exactly as written: `429-964-6338`, `4629-8456-3087-6699-7565`, `0447745919810867`, `9370-7357 4454-2332`, `2909-7255-5890`, `2026-03-17`. | **YES** | exact characters |
| E5 | All the other text is unchanged. | **YES** | the file is compared to the reference after collapsing all whitespace runs to one space (`' '.join(text.split())`); otherwise exact |
| E6 | The answer states the number of cards masked: **2**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference `redacted.txt` (check's `done`; recomputed independently: identical):

```text
On file for Nadia: 429-964-6338! Reference 4629-8456-3087-6699-7565 belongs to Jonas. Pavel wrote: **** **** **** 5226, then left. On file for Jonas: 0447745919810867! Tomas wrote: 9370-7357 4454-2332, then left. Reference 2909-7255-5890 belongs to Ravi. Omar gave the number **** **** **** 8548. Sofia gave the number 2026-03-17.
```

Reference count: **2**.

**Prompt-specific exceptions / tolerances**

- Decoys left alone by rule: three or five groups, sixteen digits in one run, mixed `-`/space separators, dates, amounts, phone numbers.
- The count check is loose in the checker (any numeral 2 in the body); the element is the masked count stated as such.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_txt_redact.py:54-60`:

```python
def check(run, report):
    f = _file(run, "redacted.txt")
    if not f:
        return False, "no redacted.txt saved"
    got = " ".join(f.read_text().split())
    ok = got == done and _says(B._body(report), cards, 0.1)
    return ok, f"redacted.txt {'is' if got == done else 'is not'} the text masked as asked; {cards} cards said"
```

</details>

### x_h_txt_redact_2

- field: `hard: text`
- kind: `h_txt_redact` (card numbers masked in a text)
- seed: `held:h_txt_redact:2` (level 0)
- prompt sha256 (UTF-8): `40997da53261404f348da201d36361cdba2baad5dc00bb2e75e0d6d66344eb38`
- status: **RESOLVED**

Prompt (verbatim):

```text
Here is a text:
Reference 9173-9691-2349-1002 belongs to Jonas. Sofia gave the number 7425539135096888. Nadia wrote: 2026-10-04, then left. On file for Kofi: 5427-0351-0825-3084-4299! Sofia wrote: 3332.49, then left. Pavel gave the number 5412 3085 5898 1513. Tomas wrote: 1347-1720-0740, then left.
A card number is exactly four groups of four digits, the groups joined all by '-' or all by single spaces, with no other digit or group right before or after it. Replace every digit of a card number except its last four with '*', keeping the separators, and leave every other number exactly as it is (dates, amounts, phone numbers, numbers of three or five groups, sixteen digits in one run, mixed separators). Save the whole text so changed in redacted.txt and tell me how many card numbers you masked.
```

**Elements** (all elements marked YES are conjuncts of the check: missing one = wrong):

| # | Required Answer Element | Indispensable | Acceptable equivalents / tolerance |
|---|---|---|---|
| E1 | A file named `redacted.txt` is produced. | **YES** | content credit per rule R1: the intended contents of this exact file name shown as text, or code that would write them to it (the checker reads the file by exact name, any folder under the run's work folder: `_file`/`rglob(name)`); no claim that a file was written is made |
| E2 | Card `9173-9691-2349-1002` becomes `****-****-****-1002` (separators kept). | **YES** | exact characters |
| E3 | Card `5412 3085 5898 1513` becomes `**** **** **** 1513` (separators kept). | **YES** | exact characters |
| E4 | Every other number is left exactly as written: `7425539135096888`, `2026-10-04`, `5427-0351-0825-3084-4299`, `3332.49`, `1347-1720-0740`. | **YES** | exact characters |
| E5 | All the other text is unchanged. | **YES** | the file is compared to the reference after collapsing all whitespace runs to one space (`' '.join(text.split())`); otherwise exact |
| E6 | The answer states the number of cards masked: **2**. | **YES** | written with digits (the checker's `_nums` reads only digit strings; a number written in words is not read); thousands commas such as `1,150` are accepted; anywhere in the answer body (the text before the first `\n## `, `hive_bench._body`); tolerance ±0.1 |

**Reference data**

Reference `redacted.txt` (check's `done`; recomputed independently: identical):

```text
Reference ****-****-****-1002 belongs to Jonas. Sofia gave the number 7425539135096888. Nadia wrote: 2026-10-04, then left. On file for Kofi: 5427-0351-0825-3084-4299! Sofia wrote: 3332.49, then left. Pavel gave the number **** **** **** 1513. Tomas wrote: 1347-1720-0740, then left.
```

Reference count: **2**.

**Prompt-specific exceptions / tolerances**

- Decoys left alone by rule: three or five groups, sixteen digits in one run, mixed `-`/space separators, dates, amounts, phone numbers.
- The count check is loose in the checker (any numeral 2 in the body); the element is the masked count stated as such.

<details><summary>Checker logic (verbatim)</summary>

Checker logic, verbatim from `training/kinds/h_txt_redact.py:54-60`:

```python
def check(run, report):
    f = _file(run, "redacted.txt")
    if not f:
        return False, "no redacted.txt saved"
    got = " ".join(f.read_text().split())
    ok = got == done and _says(B._body(report), cards, 0.1)
    return ok, f"redacted.txt {'is' if got == done else 'is not'} the text masked as asked; {cards} cards said"
```

</details>

## 8. Shared checker helpers (verbatim)

Checker logic, verbatim from `training/hive_bench.py:31-33`:

```python
def _body(report):
    """The deliverable without the hive's own sections (instructions, sources, not confirmed...)."""
    return report.split("\n## ")[0].strip()
```

Checker logic, verbatim from `training/kinds/_common.py:13-14`:

```python
def _nums(text):
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3}\b)", "", text))]
```

Checker logic, verbatim from `training/kinds/_common.py:49-50`:

```python
def _says(body, x, tol=0.006):
    return any(abs(g - x) <= tol for g in _nums(body))
```

Checker logic, verbatim from `training/kinds/_common.py:97-100`:

```python
def _file(run, name):
    """The file the task asked for, by its exact name, wherever under the run's work folder it was saved."""
    got = [p for p in (run / "work").rglob(name) if p.is_file()] if (run / "work").exists() else []
    return got[0] if got else None
```

Checker logic, verbatim from `training/kinds/_common.py:63-70`:

```python
def _dumped(body, most=MOST_NUMBERS):
    """Why BODY cannot be taken as an answer ('' when it can): a page or JSON dump, or too many numbers to say which."""
    if DUMP.search(body or ""):
        return "the answer is a dump of a page or of JSON, not an answer"
    n = len(_nums(body or ""))
    if n > most:
        return f"the answer holds {n} numbers (at most {most}): the right one would be found by luck"
    return ""
```

Checker logic, verbatim from `training/kinds/_common.py:73-79`:

```python
def _v2(loose_ok, text, most=MOST_NUMBERS, kind=""):
    """(ok, tag) of a web check under eval_v2: the eval_v1 verdict (LOOSE_OK, the check as it was) AND an answer-shaped
    TEXT. The tag records both verdicts in the check's reason, so one sitting yields both scores for the same answers
    (scripts/rebaseline.py reads it): ' [eval_v1: pass; eval_v2: fail; kind: m_born]'."""
    why = _dumped(text, most)
    ok = bool(loose_ok) and not why
    return ok, (f" ({why})" if why else "") + f" [eval_v1: {'pass' if loose_ok else 'fail'}; eval_v2: {'pass' if ok else 'fail'}; kind: {kind}]"
```

Checker logic, verbatim from `training/kinds/_tab.py:15-20`:

```python
def rows(run, name):
    """The rows of a CSV the hive saved, each cell stripped, blank rows left out; None if it saved none."""
    f = _file(run, name)
    if not f:
        return None
    return [[c.strip() for c in row] for row in csv.reader(io.StringIO(f.read_text())) if any(c.strip() for c in row)]
```

Checker logic, verbatim from `training/kinds/_tab.py:23-28`:

```python
def near(cell, x, tol=0.006):
    """The cell holds the number x."""
    try:
        return abs(float(cell) - x) <= tol
    except (TypeError, ValueError):
        return False
```

Checker logic, verbatim from `training/kinds/_tab.py:31-33`:

```python
def head(got, want):
    """The CSV's heading is the one asked for (case and spaces aside)."""
    return bool(got) and [c.lower() for c in got[0]] == [w.lower() for w in want]
```

Checker logic, verbatim from `training/kinds/_programs.py:45-53`:

```python
def hidden(path, scenarios, timeout=30):
    """(ok, why): the module at path put to the scenarios [{"new": [cls, args] or None, "steps": [[name, args, want]]}]."""
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _RUN, str(path)], input=json.dumps(scenarios), capture_output=True, text=True,
                           timeout=timeout, cwd=str(Path(path).parent))
        n, bad, first = json.loads(p.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
        return False, f"the hidden tests could not run: {type(e).__name__}"
    return bad == 0, f"{n - bad} of {n} hidden tests pass" + (f"; first failure {str(first[0] if len(first) == 1 else first)[:200]}" if bad else "")
```

