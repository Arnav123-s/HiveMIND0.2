# Agent-facing text inventory — HiveMIND0.2

**Audited revision:** `edc550fae8cac1378d33feea304f834c0c7c24b9` (local HEAD and remote `main` matched at the start of the audit). **Date:** 2026-12-04. **Scope:** tracked files in `Arnav123-s/HiveMIND0.2`, not the private recovery archive or the original disabled repository. Source, tests, workflows and artifacts were inspected read-only; no tests, workflow dispatches, training or external archive access were performed.

## Executive summary

- 1,041 tracked paths; 311 Markdown files. The inventory below includes **134 paths** (133 Markdown files plus the instruction-bearing TSV header), including historical and generated guidance. 68 other Markdown files are listed as evidence/template/vendor exclusions and 110 model-card templates are listed separately. Every tracked Markdown path is accounted for exactly once.
- Approximate, grouped claim counts across the included files: **A 388, B 530, C 395**. These are occurrences, not unique rules; repeated and historic text is deliberately counted per file. Do not interpret this as a line count or percentage of removable text.
- Highest-risk drift: the post-recovery Actions prohibition in `docs/REPO-POLICY.md` supersedes the old automatic-generation instructions in the root agent contract, startup prompt, handoff and maps. `docs/RESUME-G81.md` is the more recent migration runbook. No attempt was made to revive the old line.
- Best candidates for mechanical consolidation: task-kind API and invariants, workflow absence and size policy, branch/claim/log formats, frozen evaluation manifests and score gates. Preserve owner intent, empirical rationale, experimental design decisions and judgment about failure causes.

## Scope and counting method

I enumerated the Git tree (including dotfiles), checked suffixes and filenames for agent rules, docs, skill/prompt names, plans, specifications, handoffs and instructions, then inspected the prose candidates including the older handoffs, experiment protocols and report notes. Sizes are **exact Git blob bytes**, not words or checkout-dependent newline counts. There are two AGENTS.md files, one CLAUDE.md, no tracked SKILL.md, .cursor/rules, .cursorrules, .claude/rules, .github/copilot-instructions.md or equivalent standalone editor rules. There is no tracked standalone evolved .txt prompt. The filename screen also covered .txt, .rst, .mdc, .adoc, extensionless files, and notebook/config/data containers.

**Unit:** a semantic claim cluster (a related set of assertions or prescriptions about one interface, requirement, policy, experiment, or judgment). For example, unique ORDER and its exception are one cluster; seed determinism is another. Repeated sentences inside a file are grouped, as are tightly related numeric thresholds and diagram/table rows about the same rule. The counts are manual estimates, with illustrative examples rather than an exhaustive atomized claim ledger. A generated read uses a fixed coarse unit: verdict/measurement definitions, report generation semantics, and the computed next-piece decision (when present). Do not count task outputs, historical scores, dates, bibliographies, or raw empirical observations as prescriptions merely because an agent may read them.

- **A — already in code/types:** a descriptive claim substantially expressible from current source, tests or configuration (archived code only where explicitly historical). For generated reads, the rule/format is already in the generator, not the measured score. A stale description of a mechanism is marked in status; A examples are representative, not assertions that every sentence is currently true.
- **B — mechanically enforceable:** a remaining requirement/proposed invariant with an objective acceptance predicate (lint, compiler/type check, API, test, repository policy check, reproducible benchmark or structured manifest). Some checks already exist; stronger requirements may need a new check. An objectively checkable requirement belongs in B when the prose goes beyond what code already guarantees.
- **C — irreducible judgment:** the residual choice of what to build, how to interpret noisy evidence, what generalizes, whether work is worthwhile, or whether communication serves the owner. A metric may inform that choice, not settle it. Where one sentence mixes B and C, separate its testable condition from its residual judgment. A takes precedence over B for a plain restatement; each cluster has one primary bucket.

The A/B/C counts aim to convey scale and relative mix, not measurement precision. In particular, for lengthy historical logs and research documents, the counts are deliberately coarse and omit timestamped observations and cited claims about the outside world. A zero means no cluster assigned under this definition; it does not prove absence of prose.

## 1. Per-file inventory and classification

The count columns are approximate claim clusters; examples illustrate nonzero buckets. A status of historical does not mean the file should be deleted. Runtime example tasks are included as boundary cases, separately identified. Generated reads are included because AGENTS/CLAUDE explicitly direct maintainers to consult them for next-piece guidance.
### 1.1 Entry points, policy, architecture and project context

| Path | Bytes | Purpose | A | B | C | Short claim examples | Duplication / currency |
|---|---:|---|---:|---:|---:|---|---|
| `AGENTS.md` | 11835 | Shared agent contract, code map, bars, roles and empirical exclusions. | 8 | 15 | 13 | A: 24-cell cap, pull default, merge helper, exam paths; B: score bars, isolated changes, test/PR proof; C: anti-wrapper vision, experimental exclusions, prioritize causes. | Superseded Actions instructions; stale line numbers and pairs status; overlaps CLAUDE, MAP, PLAN and TRUE_ARCHITECTURE. |
| `BACKUP-INVENTORY.md` | 4400 | Recovery contents, verification and named unavailable artifacts. | 0 | 4 | 1 | B: inventory coverage, checksum verification, artifact location; C: interpret losses/what to recover. | Recovery evidence, not independently verified against private archive. |
| `CLAUDE.md` | 4132 | Builder/worker session procedure and loop ownership. | 2 | 15 | 8 | A: cycle/board scripts; B: claim timeout, branch isolation, full suite, one change; C: choose biggest cause, cheapest proof, plain language. | Imports AGENTS intentionally; old wake/Actions loop and full-suite requirement need reconciliation with RESUME-G81. |
| `FOR_MUSE.md` | 8118 | Research commission to Muse, prioritizing measurement and requests for evidence. | 1 | 6 | 8 | A: exam locations; B: matched arms, report code and counts; C: which failure modes and model sizes to investigate. | Dated Nov 13–14; early runtime/model questions superseded by later research. |
| `LOCAL-DEVELOPMENT.md` | 473 | Recovered-checkout compute and artifact constraints. | 1 | 2 | 0 | A: archived definitions; B: no hosted Actions, keep external artifacts out. | Consistent with current tree and policy. |
| `NEXT_SESSION.md` | 8830 | Latest old-compute handoff with trial queue, results and traps. | 4 | 12 | 11 | A: pull/pairs switches, release store; B: isolated timed switch trials, paired metrics; C: interpret noisy gains, prioritize held-out failures. | Nov 26 old repo; in-flight/dispatch/restart instructions superseded by RESUME-G81/REPO-POLICY. |
| `README.md` | 99931 | Mixed public overview, architecture, installation, interfaces, constraints and historical experiments. | 24 | 13 | 9 | A: CLI/team components, cells, memory and APIs; B: explicit order checks, no unsupported numbers, testable limits; C: use smallest capable specialist, choose research path. | Explicit older section; live Actions directions historical under policy; don't treat archived scores as live. |
| `RECOVERY.md` | 1986 | Recovery archive pointers, privacy and standing compute policy. | 1 | 3 | 2 | A: archived workflow location; B: no scheduled Actions, local/authorized compute, archive privacy; C: seek clarification before republication. | Substantial overlap REPO-POLICY and BACKUP-INVENTORY; archive figures not independently verified. |
| `demo/README.md` | 10716 | Demo walkthrough and lessons from a partially completed task. | 2 | 4 | 2 | A: checking and rerouting behavior; B: supported numbers, size limit, measurement sanity; C: recognize partial delivery, prefer verified results. | Historical run, not live status; mixed generated trace and manual commentary. |
| `demo/TASK.md` | 653 | Example task addressed to the runtime hive, not a maintainer. | 0 | 5 | 2 | B: CPU/no cost, parameter limit, three candidates, ten questions, measured outputs; C: best candidate and ranked recommendation. | Exact copy in demo/run/TASK.md; reference-only task fixture. |
| `demo/run/TASK.md` | 653 | Copy of demo runtime task. | 0 | 5 | 2 | B: same constraints as demo/TASK.md; C: rank best candidates. | Exact duplicate. |
| `docs/AGENTS.md` | 105236 | Nested agent joining, claim protocol, merge procedure and append-only coordination log. | 2 | 12 | 8 | A: claim parsing/board, knowledge tooling; B: one live claim, one branch, test and record proof, log shape; C: assign ownership, judge sufficient proof, interpret log findings. | Nov 16 seats and extensive dated log are history; overlaps root contract; no claim inferred live. |
| `docs/DECISIONS.md` | 14306 | Orchestrator rulings, generation verdict and investigation sequence. | 5 | 10 | 9 | A: generator steps, record/read scripts; B: thresholds, phase order, gate measurements; C: why transfer fails, which cause merits next work. | Nov 17–18 baseline and workflow orders historic; verdict partly implemented in training/reads.py. |
| `docs/KERNELS.md` | 7878 | CPU matmul, stream cliff and training-memory engineering notes. | 5 | 3 | 4 | A: native dequant, batched cells, trainer path; B: measure fixed streams/memory/time; C: select worthwhile bottleneck, interpret profiling. | Measurements tied to dated hardware; not guarantees at present pin. |
| `docs/KINDS.md` | 5401 | Contributor specification for independent exam-kind files. | 10 | 6 | 2 | A: registry defaults, unique ORDER, sample, holdout exclusion; B: deterministic RNG, no network in maker, golden-test compatibility, no model names; C: independently useful kind and shared-helper design. | Strong code/test overlap; example order ranges historical. |
| `docs/KNOWLEDGE.md` | 53067 | Generated knowledge map, cause ledger and learned rules for agents. | 8 | 5 | 7 | A: script-generated diagrams, verdict and component map; B: regenerate rather than edit, log/schema and thresholds; C: root-cause prioritization and interpretation. | Generated from knowledge.json; old Actions loop; owner-approval diagram conflicts with CLAUDE merge instruction. |
| `docs/LOOP.md` | 3724 | Old maintainer cycle and lessons from failures. | 2 | 7 | 6 | A: cycle script, parsing test; B: log rows, rerun failing examples, artifact presence; C: group causes, fix runtime before training, read member programs. | Explicitly superseded by CLAUDE; owner's go-ahead differs from later no-approval rule; dispatch instructions historical. |
| `docs/MAP.md` | 21252 | Repository ownership, component, workflow and environment-variable map. | 16 | 3 | 2 | A: source files, archived job topology and flags; B: path existence, job coverage, ask before editing another piece; C: assign ownership/identify old parts. | Live .github paths absent; dated owners; overlaps root map, README and OVERVIEW. |
| `docs/OVERVIEW.md` | 7802 | Concise goal, five bars, loop, memory and lessons. | 5 | 6 | 6 | A: component/generation topology; B: measured bars, repeatable proof; C: design goal, prioritization, lessons from failure. | Old workflow/live compute description; overlaps PLAN and AGENTS. |
| `docs/PLAN.md` | 16156 | Goal metrics, decision table, stages and actionable board. | 6 | 13 | 11 | A: exam/lesson structure, read generator, runtime settings; B: thresholds, stage gates, replay and regression tests; C: choose interventions, decide generalization and scope. | Nov 18 g45 snapshot; board statuses and Actions plan historical; older numeric baselines not a contradiction if dated. |
| `docs/PROGRESS.md` | 2579 | Generated progress graphs and guidance on weak kinds. | 2 | 0 | 1 | A: progress generator and measured dimensions; C: interpret weakest lesson kinds. | Latest historical g83 read, not current running generation. |
| `docs/REPO-POLICY.md` | 1313 | Standing post-recovery repository compute and storage rules. | 1 | 5 | 1 | A: archive placement; B: absent workflows, forbidden triggers, allowed training venues, file size cap, private data exclusion; C: assess what is appropriate for authorized infrastructure. | Current authority; explicitly marks old Actions language historical. |
| `docs/RESEARCH.md` | 25511 | Research-backed design alternatives for learning, cells, engrams and speed. | 3 | 4 | 12 | A: existing DNA/learning paths; B: compare retention, runtime and matched evaluations; C: research selection, architecture suitability and interpretation. | Historical hypotheses; overlap RESEARCH_SYNTHESIS, some experiments superseded. |
| `docs/RESEARCH_SYNTHESIS.md` | 31002 | Owner vision, research synthesis and negative-result ledger for future design. | 3 | 12 | 16 | A: referenced current mechanisms/CPU constraints; B: isolated trials, latency/quality budgets and acceptance gates; C: choose scientific hypotheses, interpret falsification, balance architecture tradeoffs. | Dated research proposals, not implementation; repeats kill ledger in AGENTS and spec stages. |
| `docs/RESUME-G81.md` | 32105 | Post-recovery staged compute migration, safety gates and evidence runbook. | 9 | 19 | 10 | A: existing trainer GPU path, store/audit/preflight scripts, body metadata; B: R1–R7 gates, frozen baseline, quarantine, lean suite and score floors; C: choose compute staging, interpret capability/evidence, manager go-ahead. | Current working runbook dated Nov 28; status claims about private store not independently verified. |
| `docs/START_PROMPT.md` | 2374 | Copy-paste startup prompts for loop holder or worker. | 2 | 9 | 5 | A: cycle/board scripts; B: claim, branch scope, suite, PR and log; C: choose biggest cause, communicate simply, judge proof. | Near-duplicate condensation of CLAUDE; old repo name/live Actions and scheduled wake obsolete. |
| `docs/TERNARY_VNNI_PR171.md` | 3973 | Corrected design history, blocked original and merged pivot. | 3 | 2 | 2 | A: packed-storage/dequant path and flags; B: compare exact implementation with commit evidence, benchmark controls; C: distinguish blocked design vs shipped pivot, interpret evidence limits. | Correction explicitly recorded; old PR/Drive history not independently checked. |
| `docs/TRUE_ARCHITECTURE.md` | 4896 | Target architecture and ordered experimental stages. | 3 | 12 | 6 | A: base pin, lineage and engram modules; B: rank/pull/pool constraints, timing, isolated acceptance trials; C: organism vision, candidate geometry and curriculum tradeoffs. | Target not live state: 1,000+ cells vs 24 cap, engram fold opt-in; obsolete Actions/archive assumptions; overlap root contract and research. |
| `memory/README.md` | 907 | Memory file ownership and credential separation. | 4 | 2 | 0 | A: memory paths, ignore rule, approval states; B: exclude private memory and credentials from git. | Ignore rule corroborated; runtime details may evolve. |
| `team/evolved/README.md` | 275 | Explains file-based promoted prompt overrides. | 2 | 0 | 0 | A: override naming and loader in team/prompts.py; lineage records. | No standalone evolved prompt files tracked. |
| `tests/LEAN-DESELECT.tsv` | 11700 | Structured exception list with an explicit maintainer-facing comment header. | 1 | 3 | 1 | A: lean_tests.py consumes list; B: one line/reason, stale entries, nonlisted failure regression; C: retire/rewrite tests rather than restore workflows. | Current recovery-related procedure; list itself kept as data. |

### 1.2 Historical agent instructions and handoffs

| Path | Bytes | Purpose | A | B | C | Short claim examples | Duplication / currency |
|---|---:|---|---:|---:|---:|---|---|
| `docs/history/CLAUDE_2026-11-21.md` | 7820 | Archived prior session contract. | 3 | 10 | 7 | A: cycle/board, generation machinery; B: claims, tests, branch/PR rules; C: choose cause, interpret evidence, communicate. | Historical predecessor of CLAUDE/AGENTS. |
| `docs/history/HANDOFF_B_2026-11-17.md` | 3294 | Archived training/line handoff. | 3 | 4 | 4 | A: training and exam paths; B: reproduce measurements and validate changes; C: choose next bottleneck. | Historical g39-era snapshot. |
| `docs/history/NEXT_SESSION_2026-11-14-evening.md` | 22145 | Archived builder handoff and new DNA/lineage direction. | 4 | 8 | 9 | A: modules and run status; B: limits, paired exams, tests; C: architecture direction and open problems. | Historical superseded handoff. |
| `docs/history/NEXT_SESSION_2026-11-14-night.md` | 10027 | Archived lead-builder scope, state and communication. | 2 | 6 | 6 | A: relevant code map; B: proof/approval/merge rules; C: choose work, communicate results. | Historical superseded handoff. |
| `docs/history/NEXT_SESSION_2026-11-14.md` | 27031 | Layered older session resume with multiple chronological corrections. | 5 | 10 | 11 | A: code map, model choices; B: controlled experiments, evidence, resource limits; C: revised goals, avoid dead ends. | Historical; internal overrides explicitly marked. |
| `docs/history/NEXT_SESSION_2026-11-17.md` | 10604 | Archived plan and inter-agent handoff around g38. | 4 | 7 | 7 | A: line and exam map; B: role boundaries, recorded proof and tests; C: choose next issue from g38. | Historical superseded handoff. |
| `docs/history/NEXT_SESSION_2026-11-23_E.md` | 5110 | Archived g70 handoff and researcher queue. | 3 | 7 | 6 | A: implemented pair/pull paths; B: isolated trials and comparisons; C: judge queue and past results. | Historical superseded by root NEXT_SESSION. |
| `docs/history/old/BITNET_MISSION.md` | 7512 | Original mission and collaboration prompts for a successor. | 2 | 6 | 10 | A: existing training/test map; B: resource constraints, commit/verify, branch scope; C: owner goal, research freedom and communications. | Historical mission; not current compute authority. |
| `docs/history/old/HANDOFF.md` | 67429 | Large multi-date handoff, owner instructions and failure history. | 8 | 14 | 16 | A: older runtime, exam and code maps; B: controlled tests, approvals and evidence; C: interpret failures and evolving goals, division of work. | Historical; layers explicitly supersede one another; old remote/compute instructions retired. |
| `docs/history/old/NEW_SESSION.md` | 1937 | Older cloud/session boot instructions and starting prompt. | 2 | 4 | 2 | A: setup and repository paths; B: setup checks and session startup; C: resume without restarting. | Historical environment, credentials/setup not confirmed. |
| `docs/history/old/SPEC.md` | 16354 | Original product specification and checklist across multiple rounds. | 7 | 12 | 6 | A: team/guard/cells interfaces; B: strict ordering, scope and output requirements; C: usefulness of swarm, quality of general work. | Historical architecture and compute assumptions. |

### 1.3 Generated generation reads (agent decision inputs)

| Path | Bytes | Purpose | A | B | C | Short claim examples | Duplication / currency |
|---|---:|---|---:|---:|---:|---|---|
| `docs/reads/g38.md` | 4484 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T4: shorter lessons”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g39.md` | 4152 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T4: shorter lessons”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g41.md` | 4186 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T4: shorter lessons”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g42.md` | 5019 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“K1: then K2 (wider) and M1 (the talk exam)”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g43.md` | 6215 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“K1: then K2 (wider) and M1 (the talk exam)”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g44.md` | 6870 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T4: shorter lessons”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g45.md` | 7077 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T4: shorter lessons”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g47.md` | 8024 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g48.md` | 9089 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T3: read 10 of its programs first; then the key lines weigh more”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g49.md` | 9913 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T3: read 10 of its programs first; then the key lines weigh more”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g50.md` | 10013 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g51.md` | 10741 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g52.md` | 10253 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g53.md` | 11374 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g54.md` | 10282 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g55.md` | 9923 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g56.md` | 10463 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g57.md` | 10382 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T3: read 10 of its programs first; then the key lines weigh more”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g59.md` | 10410 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T3: read 10 of its programs first; then the key lines weigh more”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g60.md` | 10104 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g61.md` | 9975 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g62.md` | 10429 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T3: read 10 of its programs first; then the key lines weigh more”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g63.md` | 10063 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“T3: read 10 of its programs first; then the key lines weigh more”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g67.md` | 11178 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g69.md` | 11153 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g70.md` | 10642 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g71.md` | 11656 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g72.md` | 11620 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g73.md` | 11624 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g74.md` | 11032 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g75.md` | 8258 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“none”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g77.md` | 11128 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g79.md` | 11204 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g80.md` | 12116 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g81.md` | 11230 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Historical record, not an instruction to dispatch compute. |
| `docs/reads/g83.md` | 10508 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Latest alias duplicates this file; Historical record, not an instruction to dispatch compute. |
| `docs/reads/latest.md` | 10508 | Generated generation read: comparison, performance and next-piece verdict. | 3 | 0 | 0 | A: generation verdict/metric definitions and generated next-piece rule (“dose: one change a generation: raw reading and judged pairs off; slices weighed by steps; the one-line trial”). | Byte-identical alias of g83.md; Historical record, not an instruction to dispatch compute. |

### 1.4 Experiment designs, protocols and reproduction guides

| Path | Bytes | Purpose | A | B | C | Short claim examples | Duplication / currency |
|---|---:|---|---:|---:|---:|---|---|
| `training/experiments/astra_cpu/README.md` | 8072 | CPU training experiment constraints and limits. | 3 | 6 | 4 | A: trainer switches and paths; B: memory/time budget, matched measurement; C: select safe training change. | Dated runner context. |
| `training/experiments/astra_cpu/budget.md` | 6386 | Generation wall-time and optimizer budget study. | 2 | 4 | 3 | A: clock/budget accounting; B: measure update time, quality rollback; C: decide whether budget tradeoff pays. | Historical observations. |
| `training/experiments/astra_cpu/five_kinds/README.md` | 3566 | Five verified programming workloads and actual CPU training. | 2 | 4 | 2 | A: trainer/export artifacts; B: fixed workload and grade, record updates; C: interpret transfer. | Historical experiment. |
| `training/experiments/astra_cpu/five_kinds/protocol.md` | 2030 | Frozen five-kind acceptance procedure. | 0 | 6 | 1 | B: fix arms, rows, checks and reporting; C: decide sufficiency of bounded acceptance evidence. | Protocol, not general policy. |
| `training/experiments/astra_cpu/five_kinds/transfer/README.md` | 6366 | Transfer experiment results and reproduction. | 2 | 4 | 3 | A: scripts/graded outputs; B: five independent tasks, paired evaluation; C: interpret gain and limitations. | Historical report with reproducibility guidance. |
| `training/experiments/astra_cpu/five_kinds/transfer/protocol.md` | 2296 | Frozen test of new programming questions after five updates. | 0 | 5 | 1 | B: independent prompts, fixed updates and grading; C: scope inference to measured transfer. | Protocol. |
| `training/experiments/astra_cpu/handoff_audit/README.md` | 12438 | Handoff-ticket feasibility and paired stopping study. | 3 | 5 | 6 | A: archived grade processing; B: freeze evidence, paired decisions; C: identify what evidence establishes, prioritize tickets. | Historical audit; not new instructions to start runs. |
| `training/experiments/astra_cpu/handoff_audit/extension.md` | 374 | Extension describing additional archived grade evidence. | 0 | 2 | 0 | B: include extra named input files and provenance. | Historical data references. |
| `training/experiments/astra_cpu/handoff_audit/protocol.md` | 1595 | Replay protocol for historic fresh gate. | 0 | 5 | 1 | B: matched cases, frozen grading and recorded outcomes; C: limit inference to replay. | Protocol. |
| `training/experiments/astra_cpu/measurement.md` | 5194 | Actual CPU update/admission measurement. | 2 | 4 | 2 | A: trainer admission and update paths; B: compare skip counts and complete update; C: distinguish measured from hypothetical improvements. | Historical evidence. |
| `training/experiments/astra_cpu/memory_admission.md` | 4202 | Row admission and activation checkpoint design. | 3 | 3 | 2 | A: memory accounting and checkpoint code; B: admission bounds and controlled checks; C: decide acceptable memory tradeoff. | Historical experiment. |
| `training/experiments/astra_cpu/native-replay.md` | 4143 | Instructions to replay real 8B updates. | 2 | 4 | 1 | A: existing replay entrypoint and flags; B: prepared inputs, exact arm outputs, capture errors; C: limit conclusions. | Artifact dependencies external. |
| `training/experiments/astra_cpu/protocol.md` | 1813 | Matched CPU microbenchmark preregistration. | 0 | 8 | 2 | B: token ranges, hash tiebreak, frozen checkpoint/threads, two passes, metrics, kept-back exclusion; C: restrict interpretation to sample and observed admissions. | Protocol. |
| `training/experiments/astra_cpu/shards.md` | 6145 | Slice balance and training-stop evidence. | 2 | 4 | 3 | A: shard replay and timing scripts; B: reproduce and quantify balance/stopping; C: judge plateau vs inadequate evidence. | Historical. |
| `training/experiments/astra_transfer/README.md` | 6277 | Matched file-pattern transfer study and rerun guide. | 2 | 4 | 3 | A: selected hint logic and scripts; B: exact independent grades and role panel; C: distinguish role accuracy from task success. | Historical. |
| `training/experiments/astra_transfer/helpers/README.md` | 4879 | Recurring worker method admission and reproduction. | 2 | 3 | 2 | A: persisted-method code; B: recurrence evidence, rerun; C: decide what is generalizable. | Historical. |
| `training/experiments/astra_transfer/helpers/protocol.md` | 1776 | Frozen method-selection and evidence constraints. | 0 | 5 | 2 | B: fixed witnesses, selection and held-back evaluation; C: distinguish reusable method from copied answer. | Protocol. |
| `training/experiments/astra_transfer/protocol.md` | 1574 | Frozen transfer test, allowed hints and scoring. | 0 | 9 | 2 | B: three witnesses, hash tie-break, 180-token cap, protected prompts, matched worker and exact grades; C: abstractions of I/O mechanics, interpret transfer claims. | Protocol. |
| `training/experiments/fieldwork/PROTOCOL.md` | 2368 | CPU fieldwork evaluation and independent test design. | 1 | 9 | 2 | A: isolated execution and host interfaces; B: fixed splits, no private feedback, thresholds and outcome metrics; C: judge substantive scientific claims and limits. | Protocol. |
| `training/llama_cpp_convert/README.md` | 307 | Local integration note for vendored llama.cpp/gguf conversion. | 2 | 0 | 0 | A: conversion script and package location. | Vendored provenance; supplementary developer-facing note. |

### 1.5 Reports containing design recommendations, lessons or reproduction guidance

| Path | Bytes | Purpose | A | B | C | Short claim examples | Duplication / currency |
|---|---:|---|---:|---:|---:|---|---|
| `training/reports/cells/SUMMARY.md` | 5220 | Cell test results with selection/admission methodology. | 2 | 2 | 1 | A: shared base plus delta and guard use; B: select on development, report test, compare incumbent; C: interpret group vs individual admission. | Historical measured snapshot. |
| `training/reports/cells/de_grammar_notes.md` | 2285 | German grammar specialist design and cost/quality lessons. | 1 | 3 | 3 | A: grammar classifier path; B: threshold and comparable accuracy/time; C: decide if smallest specialist pays. | Historical. |
| `training/reports/cells/hive_check/run4_writer_fix/NOTES.md` | 1452 | Fresh-clone run observations and writer fix evidence. | 1 | 3 | 2 | A: cells build and writer path; B: keep attempts comparable, verify report structure; C: distinguish writer vs critic failures. | Historical. |
| `training/reports/cells/thresholds_and_cascade.md` | 4015 | Threshold calibration and small-cell cascade methodology. | 2 | 4 | 2 | A: dev/test calibration and cascade; B: held-out frames, threshold/accuracy targets; C: judge whether dev distribution adequate. | Historical. |
| `training/reports/checked-delivery/reproduce.md` | 10271 | Reproduction guide for verified worker-file delivery. | 3 | 5 | 3 | A: delivery replay code; B: exact independently checked files, matched wording and reruns; C: interpret transfer and limits. | Historical. |
| `training/reports/checked-repair/README.md` | 7849 | Recovery of useful worker computation and assessment. | 2 | 4 | 3 | A: checked repair paths; B: test retained calculation against independent cases; C: decide when repair useful. | Historical. |
| `training/reports/checked-repair/free-proposal/README.md` | 2788 | Free-proposal variant of checked repair experiment. | 1 | 3 | 2 | A: runner/grade records; B: frozen comparisons and verified outcomes; C: judge independent proposal quality. | Historical. |
| `training/reports/checked-work.md` | 10211 | Synthesis on verified delivery, repair and specialization. | 3 | 5 | 5 | A: delivery and verification mechanisms; B: compare actual files and outcomes, reproducible evidence; C: prioritize promising approaches and explain limits. | Historical design guidance. |
| `training/reports/hive_bench/heldout2_notes.md` | 3087 | Second held-out failure analysis and follow-up guidance. | 2 | 3 | 2 | A: translator/check path; B: frozen run and contamination check, matched re-evaluation; C: distinguish specialist from checker failures. | Historical. |
| `training/reports/hive_bench/heldout3_notes.md` | 1795 | Third held-out failure notes. | 2 | 2 | 2 | A: fixes after freeze; B: frozen run and independent contamination checks; C: interpret remaining failures. | Historical. |
| `training/reports/hive_bench/heldout_notes.md` | 5639 | First held-out failure analysis. | 2 | 3 | 2 | A: calculator/verifier behavior; B: freeze, test both components and replay; C: infer shared causes. | Historical. |
| `training/reports/hive_bench/new2_notes.md` | 1306 | Development-run findings and later fixes. | 2 | 2 | 1 | A: fixed checklist and prompt paths; B: rerun all tasks, report freeze; C: interpret failure causes. | Historical. |
| `training/reports/hive_bench/new3_notes.md` | 1544 | Frozen modified-development task analysis. | 2 | 2 | 1 | A: fixes to given-data and sources paths; B: freeze and count outcomes; C: assess transfer. | Historical. |
| `training/reports/hive_bench/new4_notes.md` | 1590 | Whole development rerun after fixes. | 2 | 2 | 1 | A: changed check/CSV paths; B: freeze and compare tasks; C: explain timing and remaining failure. | Historical. |
| `training/reports/hive_bench/new6_notes.md` | 1109 | Final frozen development rerun and follow-up. | 2 | 2 | 1 | A: tests for subsequent fixes; B: report before/after separately; C: interpret residual gaps. | Historical. |
| `training/reports/hive_bench/new_notes.md` | 3303 | Development task failures and fixes. | 2 | 2 | 2 | A: checklist/data handling; B: regression cases and frozen baseline; C: distinguish material from requirements. | Historical. |
| `training/reports/hive_bench/small_only_notes.md` | 10399 | Small-only benchmark failure analysis and fix guidance. | 2 | 3 | 2 | A: runtime switches and gap rules; B: program failure overrides approval, paired measurements; C: interpret small-model limitations. | Historical. |
| `training/reports/packing-hive/README.md` | 7598 | Packing collaboration experiment and follow-up design. | 2 | 5 | 3 | A: packing simulation and evaluation; B: freeze development, independently test and reproduce; C: interpret external failure and choose refit. | Historical. |
| `training/reports/packing-hive/eval-confirmation-protocol.md` | 2162 | Preregistered independent confirmation of constrained refit. | 0 | 5 | 1 | B: fixed seeds and comparisons, success criteria; C: interpret bounded confirmation. | Protocol. |
| `training/reports/packing-hive/eval-confirmation-results.md` | 2525 | Fresh packing confirmation results with rerun guidance. | 1 | 2 | 1 | A: packing_confirmation entrypoint; B: verify feasibility and compare matched streams; C: bound interpretation to measured workloads. | Historical. |
| `training/reports/packing-hive/eval-protocol.md` | 2431 | Independent online packing evaluation protocol. | 0 | 5 | 1 | B: fixed test conditions, grading and comparisons; C: distinguish learning from fit. | Protocol. |
| `training/reports/packing-hive/eval-results.md` | 3273 | Independent packing results with reproduction instructions. | 1 | 2 | 1 | A: packing_grade entrypoint; B: hash-checked inputs and independent feasibility grading; C: do not infer general optimality. | Historical. |
| `training/reports/research_eval_notes.md` | 2721 | Frozen research-hive vs single-worker failure analysis. | 2 | 3 | 2 | A: research aggregation paths; B: paired fresh questions, source verification; C: evaluate sourcing vs latency. | Historical. |
| `training/reports/retained-skills/README.md` | 6430 | Retained/corrected method learning results and rerun guidance. | 2 | 4 | 4 | A: saved method and ordinary-chat path; B: paired old/new method evaluation; C: interpret unchanged scores and generalization. | Historical. |
| `training/reports/retained-skills/shipping-eval/README.md` | 2929 | Fresh shipping evaluation and reproduction. | 1 | 4 | 1 | A: score and runner scripts; B: exact fee grades and frozen fresh inputs; C: scope transfer inference. | Historical. |
| `training/reports/rule_lab/README.md` | 16834 | CPU hive study and next-design recommendations. | 3 | 5 | 5 | A: fixed comparison and runner; B: reproducible evaluation, resource metrics; C: select next growth mechanism. | Historical. |
| `training/reports/rule_lab/constructs-and-surgery.md` | 27044 | Neural-cell memory, transfer, repair and future experiment design. | 4 | 6 | 8 | A: experiment mechanisms; B: matched comparisons, interference/retention tests; C: decide what knowledge to pass, value of interventions. | Historical design proposals. |
| `training/reports/rule_lab/continual-learning-and-speed.md` | 17233 | Continual-learning and CPU performance design notes. | 4 | 5 | 6 | A: runtime/kernel paths; B: measure speed and retention; C: choose kernel and learning investments. | Historical. |
| `training/reports/rule_lab/design.md` | 3897 | Calibration experiment specification and follow-up. | 2 | 5 | 3 | A: experiment simulation structure; B: fixed comparison and evaluation; C: interpret interaction case and decide next test. | Historical. |
| `training/reports/rule_lab/engrams-and-bitnets.md` | 22286 | Memory-based model rebuild and engram research roadmap. | 4 | 6 | 7 | A: experimental reconstruction code; B: compare outputs and retention; C: choose representation, assess what transfers. | Historical. |
| `training/reports/rule_lab/field-work.md` | 20506 | Scientific/coding fieldwork evidence and future changes. | 3 | 5 | 5 | A: experimental execution/evidence paths; B: independent grading and CPU measurements; C: interpret real capability and prioritize next changes. | Historical. |
| `training/reports/rule_lab/fieldwork/reproduce.md` | 9269 | Fieldwork reproduction and evidence instructions. | 2 | 5 | 1 | A: scripts and artifacts; B: rerun frozen cases and graders; C: interpret result scope. | Historical. |
| `training/reports/rule_lab/hive-growth.md` | 11459 | Cooperation, population growth and candidate experiments. | 2 | 5 | 7 | A: replay and population experiments; B: comparable controlled trials and measurements; C: choose from six growth changes. | Historical. |
| `training/reports/rule_lab/hive-telepathy.md` | 7535 | Sub-hive communication experiments and scaling design. | 2 | 4 | 5 | A: experimental signal and routing; B: compare conditions and results; C: choose how sub-hives communicate. | Historical. |
| `training/reports/rule_lab/scaling-the-hive.md` | 18315 | Scaling, recruitment, newborn training and engram research. | 3 | 5 | 6 | A: existing experiments and speed path; B: skill-per-CPU and transfer measures; C: prioritize scaling investment. | Historical. |

## 2. Code cross-checks and drift triage

| Finding | Evidence at audited revision | Assessment |
|---|---|---|
| Actions loop is not live | Git tree has no .github/workflows/ or .github/actions/; eight YAML definitions under archive/workflows/ and archive/actions/. docs/REPO-POLICY.md, RECOVERY.md and LOCAL-DEVELOPMENT.md explicitly prohibit Actions compute. | Confirmed contradiction of present-tense/live instructions in AGENTS, CLAUDE, NEXT_SESSION, MAP, OVERVIEW, START_PROMPT, PLAN, DECISIONS, KNOWLEDGE and the front of README; archived descriptions are historically valid, not operational. |
| Full suite as a blanket merge bar | scripts/lean_tests.py:1–8, :18, :48–62; tests/LEAN-DESELECT.tsv header and entries identify workflow and unavailable Drive dependencies plus preexisting failures. docs/RESUME-G81.md §8 specifies the lean procedure. | Older full pytest requirement is in tension with the recovered snapshot. The listed exceptions are evidence, not permission to hide new failures. No suite executed. |
| Task kinds are a typed/testable interface | training/kinds/__init__.py:35–74, :92 defines defaults, loads required fields, rejects duplicate ORDER in an exam, excludes HELD_OUT from SOLVERS and supports sampling. tests/test_kinds.py:24–52 and tests/test_kinds_same_exams.py:86–140 check metadata and golden behavior. | Strong A evidence for KINDS. Additional B candidates: ban nondeterministic maker inputs, test portability, require explicit network marker. Whether a kind is meaningful/generalizable is C. |
| Root code-map line/status drift | training/grow.py:2258 has --pull default 0.1 and explicit --pairs/--orpo flag wiring; :1531 says ORPO off by default. AGENTS says pairs built-but-off, NEXT_SESSION says pairs on since g69 and TRUE_ARCHITECTURE says live in old line. | CLI flag presence and old workflow usage are distinct; root line numbers and unqualified “off” are stale/ambiguous, not proof of present live settings. |
| Lineage specification not fully implemented | training/lineage.py:39 MOST_CELLS=24; :212 grown_body defaults to that cap. training/hive_engram.py:17 states nothing calls this unless asked. team/ternary.py:52 pin still 7aa7e014…. | TRUE_ARCHITECTURE 1,000+ cells and automatic sleep fold are target design, not current code. The pin claim is corroborated; upstream flash-attention issue was not externally verified. |
| Member delivery map | team/solo.py:43 MEMBER and :72 SHORT, :787 same_files; team/deliverables.py:321 inspect. | AGENTS code map points same_files to a pair of files but the function itself lives in solo.py. Current code is the source of truth; shape checks do not establish semantic correctness. |
| Claims and coordination | scripts/agents_log.py:28 CLAIM regex, :35 parse_entries, :113 claims and :140 format_claims. | Claim format/board are machine-readable; exclusive ownership, authorization, fair assignment and whether evidence suffices remain partly social. No live holders inferred from old session logs. |
| Generated next-piece text | training/reads.py:19 describes first applicable rule; :932–934 emits next piece, :1033 reads it. scripts/knowledge.py:317 still emits the old GitHub loop text. | Exact formula/format is A; source metrics are evidence. Generated prose can perpetuate stale assumptions even when regenerated. |
| Memory and prompt overrides |  .gitignore:8–9 excludes memory except README; team/prompts.py:204 onward and team/evolve.py:12 describe promoted overrides. | Memory README and evolved README substantially duplicate current code/config; intentional documentation of interface. |
| Approval conflict | docs/LOOP.md says merge only with owner go-ahead; docs/KNOWLEDGE.md diagram includes owner yes; CLAUDE.md and docs/AGENTS.md state no separate yes needed for proven PR. docs/RESUME-G81.md requires manager go-ahead at named gates. | Different date and scope, not universally interchangeable: historical merge approval vs present migration launch approval. Do not read old permission as current authorization. |

### Duplicate and overlapping files

Exact duplicate groups were computed by Git blob identity (equivalent content), not filenames:
- `demo/TASK.md`, `demo/run/TASK.md`. Identical content; distinct historical/fixture locations may be intentional.
- `docs/reads/g83.md`, `docs/reads/latest.md`. Intentional latest pointer.
- `training/reports/cells/hive_check/run3_fresh_clone/REPORT.md`, `training/reports/cells/hive_check/run3_fresh_clone/REPORT_writer_replay.md`. Identical content; distinct historical/fixture locations may be intentional.
- All 110 adapter model cards have identical Markdown bodies after removing YAML frontmatter (metadata differs; some are exact blob duplicates too). These are generated PEFT template placeholders, not coding-agent instructions.
- Near-duplicates, not identical: root AGENTS + CLAUDE + START_PROMPT + LOOP + nested AGENTS overlap in onboarding, ownership and verification; root AGENTS + MAP + README + OVERVIEW overlap in code map; PLAN + DECISIONS + read-generator rules overlap in next-piece decision; RESEARCH + RESEARCH_SYNTHESIS + TRUE_ARCHITECTURE + NEXT_SESSION overlap in research decisions/negative results. History is a predecessor chain, not a redundant live contract.
- REPO-POLICY + RECOVERY + LOCAL-DEVELOPMENT + RESUME-G81 repeat the new compute rule. This redundancy is currently protective, unlike the contradicted old directions. Dates, past scores, archived reports and explicit target designs alone do not establish staleness.

## 3. Boundary files and exclusions (complete Markdown accounting)

These files are not independently instructing a repository-maintenance agent. They are listed to make the scope auditable. Their A/B/C counts are **0/0/0 under the maintenance-guidance definition**, not a judgment that their facts or runtime prompts have no value. Where a report contains actual reproduction/design guidance it was included above instead.

| Path | Bytes | Purpose / exclusion reason |
|---|---:|---|
| `cells/LIFE.md` | 2992 | Generated cell lifecycle log with clipped runtime prompt examples. |
| `demo/run/REPORT.before-number-check.md` | 3363 | Demo runtime output or trace, not instructions to maintainers. |
| `demo/run/REPORT.md` | 2957 | Demo runtime output or trace, not instructions to maintainers. |
| `demo/run/TRACE.md` | 4639 | Demo runtime output or trace, not instructions to maintainers. |
| `docs/reads/talk_smoke.md` | 932 | Generated conversation smoke transcript (historical example). |
| `training/llama_cpp_convert/gguf-py/README.md` | 3339 | Upstream vendored GGUF package usage README, not project-specific guidance. |
| `training/reports/SUMMARY.md` | 300 | Generated specialist score summary. |
| `training/reports/cells/hive_check/run1_before_fixes/REPORT.md` | 418 | Historical generated task delivery; not an agent instruction. |
| `training/reports/cells/hive_check/run2_final/REPORT.md` | 952 | Historical generated task delivery; not an agent instruction. |
| `training/reports/cells/hive_check/run3_fresh_clone/REPORT.md` | 491 | Historical generated task delivery; not an agent instruction. |
| `training/reports/cells/hive_check/run3_fresh_clone/REPORT_writer_replay.md` | 491 | Historical generated task delivery; not an agent instruction. |
| `training/reports/cells/hive_check/run4_writer_fix/REPORT.md` | 1142 | Historical generated task delivery; not an agent instruction. |
| `training/reports/exams/315_members2_trial.md` | 1704 | Historical exam score/checker output. |
| `training/reports/exams/9001_members_first.md` | 2004 | Historical exam score/checker output. |
| `training/reports/exams/9001_roles.md` | 1830 | Historical exam score/checker output. |
| `training/reports/exams/9002_members_alone_library.md` | 2171 | Historical exam score/checker output. |
| `training/reports/exams/9003_members_alone_library.md` | 1797 | Historical exam score/checker output. |
| `training/reports/exams/9003_members_alone_nothing_learned.md` | 1767 | Historical exam score/checker output. |
| `training/reports/exams/9004_roles_alone_nothing_learned.md` | 1966 | Historical exam score/checker output. |
| `training/reports/exams/9005_members_alone_nothing_learned_21bb4dd.md` | 1778 | Historical exam score/checker output. |
| `training/reports/exams/9005_members_alone_nothing_learned_baabc10.md` | 1766 | Historical exam score/checker output. |
| `training/reports/exams/9006_members_alone_nothing_learned_baabc10.md` | 1782 | Historical exam score/checker output. |
| `training/reports/exams/9007_members_alone_nothing_learned.md` | 1765 | Historical exam score/checker output. |
| `training/reports/exams/9007_members_first_nothing_learned.md` | 1808 | Historical exam score/checker output. |
| `training/reports/exams/9007_roles_alone_nothing_learned.md` | 1953 | Historical exam score/checker output. |
| `training/reports/exams/9010_members_alone_nothing_learned.md` | 1894 | Historical exam score/checker output. |
| `training/reports/exams/9010_members_alone_nothing_learned_local_gguf.md` | 1790 | Historical exam score/checker output. |
| `training/reports/exams/9011_members_alone_real_engine.md` | 1703 | Historical exam score/checker output. |
| `training/reports/exams/9011_members_first_real_engine.md` | 1700 | Historical exam score/checker output. |
| `training/reports/exams/9011_roles_alone_real_engine.md` | 1803 | Historical exam score/checker output. |
| `training/reports/exams/9012_members_alone_real_engine.md` | 1770 | Historical exam score/checker output. |
| `training/reports/exams/9012_members_first_real_engine.md` | 1769 | Historical exam score/checker output. |
| `training/reports/exams/9012_roles_alone_real_engine.md` | 1946 | Historical exam score/checker output. |
| `training/reports/hive_bench/baseline.md` | 2688 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/heldout.md` | 2143 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/heldout2.md` | 2052 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/heldout2_asrun.md` | 2037 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/heldout3.md` | 2031 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/heldout_after.md` | 2083 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/new.md` | 1993 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/new2.md` | 2102 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/new2b.md` | 294 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/new3.md` | 1300 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/new4.md` | 2008 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/new6.md` | 1996 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/normal_after.md` | 1990 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/normal_arxiv.md` | 318 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/normal_code.md` | 591 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/normal_reg.md` | 549 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/normal_reg2.md` | 537 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/normal_reg3.md` | 454 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/normal_reg4.md` | 463 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small10.md` | 610 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small11.md` | 450 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small2.md` | 1087 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small3.md` | 394 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small4.md` | 448 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small5.md` | 481 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small6.md` | 481 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small7.md` | 1994 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small8.md` | 524 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/hive_bench/small9.md` | 577 | Historical benchmark outcome table (notes with lessons classified above). |
| `training/reports/research_eval.md` | 994 | Generated research comparison outcome table. |
| `training/reports/weights_browser.md` | 1645 | Generated weight edit results and model metrics. |
| `training/reports/weights_coordinator.md` | 1649 | Generated weight edit results and model metrics. |
| `training/reports/weights_researcher.md` | 1648 | Generated weight edit results and model metrics. |
| `training/reports/weights_verifier.md` | 1635 | Generated weight edit results and model metrics. |
| `training/reports/weights_writer.md` | 1633 | Generated weight edit results and model metrics. |

### Adapter model-card templates

All rows below contain generated PEFT template/model metadata, not maintenance claims (A/B/C = 0/0/0). Placeholder comments such as “Provide a quick summary” are intended for a model-card author, not a repo agent. Body duplicates are intentional template output; metadata identifies different adapter bases. Exact byte sizes retained for completeness.

| Path | Bytes | Purpose |
|---|---:|---|
| `adapters/.rejected/coordinator/README.md` | 5184 | Adapter model-card template |
| `adapters/.rejected/translator/README.md` | 5184 | Adapter model-card template |
| `adapters/browser/README.md` | 5184 | Adapter model-card template |
| `adapters/coder_school/README.md` | 5218 | Adapter model-card template |
| `adapters/coordinator_school/README.md` | 5184 | Adapter model-card template |
| `adapters/coordinator_school2/README.md` | 5184 | Adapter model-card template |
| `adapters/order_reader/README.md` | 5184 | Adapter model-card template |
| `adapters/researcher/README.md` | 5184 | Adapter model-card template |
| `adapters/verifier/README.md` | 5184 | Adapter model-card template |
| `adapters/writer/README.md` | 5184 | Adapter model-card template |
| `cells/adapters/answers_q/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/claim_support/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/claims_agree/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/de_grammar/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/element_match/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/family_topic/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/gate/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/json_repair/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/licence_open/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/next_move/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/orders_any/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/orders_delete/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/orders_login/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/orders_send/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/orders_signup/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/orders_spend/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/pick_element/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/pick_source/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/quote_pick/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/result_relevant/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/route_step/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/sp_verifier_75e567/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/split_orders/README.md` | 5224 | Adapter model-card template |
| `cells/adapters/task_kind/README.md` | 5224 | Adapter model-card template |
| `cells/variants/answers_q/all_r2_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/claim_support/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/claim_support/all_r8/README.md` | 5224 | Adapter model-card template |
| `cells/variants/claim_support/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/claim_support/random23/README.md` | 5224 | Adapter model-card template |
| `cells/variants/claim_support/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/claims_agree/all_r2_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/de_grammar/all_r2_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/de_grammar/qwen05_r2_300/README.md` | 5206 | Adapter model-card template |
| `cells/variants/element_match/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/element_match/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/element_match/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/family_topic/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/family_topic/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/family_topic/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/gate/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/gate/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/gate/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/json_repair/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/json_repair/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/json_repair/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/licence_open/clone_orders_spend/README.md` | 5224 | Adapter model-card template |
| `cells/variants/licence_open/scratch/README.md` | 5224 | Adapter model-card template |
| `cells/variants/next_move/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/next_move/mlp_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/next_move/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/next_move/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_any/clone_route_step/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_any/scratch/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_delete/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_delete/all_r2_questions/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_delete/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_delete/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_login/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_login/all_r2_questions/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_login/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_login/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_send/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_send/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_send/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_signup/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_signup/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_signup/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_signup/thin_questions/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_spend/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_spend/all_r2_questions/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_spend/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/orders_spend/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/pick_element/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/pick_element/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/pick_element/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/pick_source/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/pick_source/clean_all_r2_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/pick_source/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/pick_source/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/quote_pick/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/quote_pick/all_r8/README.md` | 5224 | Adapter model-card template |
| `cells/variants/quote_pick/clean_all_r2_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/quote_pick/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/quote_pick/random27/README.md` | 5224 | Adapter model-card template |
| `cells/variants/quote_pick/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/result_relevant/all_r2_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/route_step/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/route_step/mlp_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/route_step/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/route_step/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/sp_verifier_75e567/sp162p150_smol135_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/sp_verifier_75e567/sp72p150_smol135_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/split_orders/all_r2/README.md` | 5224 | Adapter model-card template |
| `cells/variants/split_orders/pick/README.md` | 5224 | Adapter model-card template |
| `cells/variants/split_orders/thin/README.md` | 5224 | Adapter model-card template |
| `cells/variants/task_kind/all_r2_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/task_kind/clean_all_r2_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/task_kind/clone_element_match/README.md` | 5224 | Adapter model-card template |
| `cells/variants/task_kind/clone_element_match_300/README.md` | 5224 | Adapter model-card template |
| `cells/variants/task_kind/scratch/README.md` | 5224 | Adapter model-card template |

### Non-Markdown boundary

- Python source (554 files), including `team/prompts.py`, `team/cells/skills.py`, `team/solo.py`, specialist modules, training prompt construction and tests: executable code with embedded natural-language **runtime** instructions, not standalone maintainer text files. Treating them as equivalent to AGENTS would conflate repo governance with the program being developed. `team/evolved/README.md` explains external prompt replacement; no tracked override payloads.
- Structured JSON/JSONL, CSV/TSV, notebooks, TOML/YAML, shell scripts, C++, SVG and `requirements.txt`: data, code, config, dependency declarations, graphics or embedded examples, not standalone unstructured maintainer prose. `docs/knowledge.json` is particularly relevant structured findings input for KNOWLEDGE, not a second unstructured file. `tests/LEAN-DESELECT.tsv` is included above because its comment header explicitly instructs maintainers. Notebook narrative cells and embedded source comments were not atomically classified; their containers are code/data.
- No separate editor rule or skill directory is tracked in this revision. Dotfiles are .gitattributes and .gitignore; no hidden rules were found in the Git tree. Licenses are legal terms, not project agent guidance. No untracked files appeared in the initial non-ignored Git status. Ignored local files, the private Drive archive, other branches and previous revisions outside tracked history docs are outside scope.

## 4. Recommendations (observations only; no changes proposed in this commit)

1. **A:** generate a small live code map from source and link to it; retain the why and the old dated evidence. Generate the current decision-rule reference alongside training/reads.py. Leave archived handoffs identifiable as archives.
2. **B:** express the standing no-workflow and file-size rules as repository checks, use one typed task-kind contract and existing golden tests, validate a structured claim/gate/evaluation record, and distinguish the reviewed lean-suite exclusions from new failures. None of these checks requires hosted Actions. A test should never become an excuse to restore an archived workflow.
3. **C:** retain the owner goal, the tradeoffs behind target architecture, evidence limits, negative-result rationale, prioritization and communication norms. A test can bound regressions but cannot prove an intervention is the best research investment; a factual record is not a substitute for judgment.

## Disclaimer

- **Assumptions:** the requested repository means the tracked checkout at the audited commit, not every historical Git object or private archive; “agent-facing” means maintenance, design, experiments or coordination, with explicit boundary cases included for review. Dated handoff claims are not present authorization. Byte counts are exact for the baseline blobs; claim counts are approximate semantic clusters. The new inventory is excluded from its own inventory.
- **Alternatives rejected:** counting every sentence or word would confuse tables, examples and observed outcomes with requirements; counting only AGENTS and CLAUDE would miss specs, handoffs and experimental protocols; counting every generated card, log or program prompt as policy would inflate the result with fixtures. Removing duplicate prose or editing stale references would violate the read-only brief. Running tests or training would not improve textual coverage and might create artifacts or trigger prohibited compute; code was read instead.
- **What could be wrong:** grouping granularity and audience can shift counts substantially; historical A claims may describe a previous revision rather than current code, and some code-map details may have moved. Representative examples and source cross-checks are not exhaustive proof of every statement. Some purely factual reports or structured records may be used as instructions by a downstream agent, and a seemingly judgmental rule might become checkable after formalization. A mechanically checkable proxy is not necessarily a faithful test of intent. No remote runtime status, private archive, historical PR, cited paper, branch protection or external approval was independently verified.
- **Evidence that would change the classification:** a complete machine-readable contract or tests enforcing a documented rule would move B to A if the text merely restates it; an explicit acceptance predicate could move part of C to B. A current owner ruling or updated runbook could settle approval/compute ambiguities; different actual tracked prompt usage, additional skill/rule files, newer code or archived provenance could change audience, duplicate or drift findings. A reproducible benchmark on the same model/hardware could revise the empirical rationale; a contrary result is not by itself proof that a historical measurement was false.
- This is an inventory and static review, not authorization to edit existing text, change code, delete artifacts, run training or revive Actions. No such action was taken.
