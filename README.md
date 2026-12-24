# TASTE Pack 2 — Semantic-Heavy Variant: Hybrid RRF Retrieval + LLM-Judge Taste Engine (FastAPI + MCP + CLI)

Pack 2 of the public TASTE cohort: the **semantic-heavy** permutation of the taste engine, which
captures personal or organizational rationale — what you prefer and why — as retrievable standards,
then scores candidate output with a frontier-model judge instead of deterministic rules.

[![repo](https://img.shields.io/badge/repo-DGFcorporations%2Ftaste--2--public-blue)](https://github.com/DGFcorporations/taste-2-public)
[![version](https://img.shields.io/badge/version-0.1.0-informational)](pyproject.toml)
[![python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

## Video walkthrough

**Not recorded yet.** Replace `https://youtu.be/REPLACE_WITH_VIDEO_ID` below once footage exists.

> https://youtu.be/REPLACE_WITH_VIDEO_ID

What to film: `taste ingest <file.md>` extracting rich standards (rule + examples + counterexamples),
`taste packet --type=write_doc` showing few-shot exemplars as the primary packet signal, and one
`/score` call with `TASTE_JUDGE_MODEL` set versus unset — to make the judge-to-rules degradation visible.

## What this pack is

This is a **Python engine repository**, not a prompt pack or a skills folder. It ships the mechanics:
source modules, an ASGI API, an MCP stdio server, an operator CLI, and a contract test suite.

| Field | Value | Evidence in this repo |
|---|---|---|
| Pack number | 2 of 3 (the semantic-heavy permutation) | `VARIANT.md` — "VARIANT: taste-2 — semantic-heavy" |
| Category | Reference implementation — LLM output-personalization engine | `taste/core.py`, `taste/inject.py`, `taste/score.py` |
| Axes under test | D2 (LLM judge), diverging A2 · B2 · C2 · E4 · F2 · G2 · H5 · I2 · J2 from the control | `VARIANT.md`, `taste/__init__.py` docstring |
| Interfaces | HTTP (FastAPI over a Unix domain socket), MCP stdio, `taste` CLI | `taste/api.py`, `taste/mcp_server.py`, `taste/cli.py` |
| Storage | LanceDB columnar table with a vector column and versioned snapshots per cycle | `taste/store.py` |
| Embeddings | Qwen3-Embedding-0.6B via fastembed (local, 1024-dim), hashing fallback | `taste/embed.py` |
| Retrieval | Hybrid RRF — reciprocal-rank fusion of a vector lane and an FTS/BM25 lane | `taste/core.py` |
| Scorer | LLM judge returning `{score, violations[], one_line_why}`, degrading to a rules scorer | `taste/score.py` |
| Package version | `0.1.0` | `pyproject.toml` |
| Maturity | Early mechanics release — importable package with a test suite, no packaging artifacts or license file | `pyproject.toml`, `tests/` |

**The cohort:** pack 1 is the control, [taste-1-public](https://github.com/DGFcorporations/taste-1-public),
[taste-3-public](https://github.com/DGFcorporations/taste-3-public) tests a temporal knowledge graph.
Each repo is an independent implementation; the shared contract is what makes them comparable.

## Component inventory

Every path below is tracked in this repository. Purposes are taken from each file's own docstring.

### Engine modules (`taste/`)

| Module | Path | Purpose (from the file itself) |
|---|---|---|
| Package root | `taste/__init__.py` | Declares the variant and its ten permutation axes; re-exports `create_app`, `StandardsEngine`, `Store` |
| Contract API | `taste/api.py` | The contract surface over UDS/Granian/FastAPI; every endpoint maps 1:1 to the shared contract; `create_app()` is the conformance entry point |
| Operator CLI | `taste/cli.py` | Operator surface: `ingest`, `standards`, `confirm`, `packet`, `feedback`, `queue`, `snapshots`, `serve` |
| Restatement | `taste/comprehend.py` | Restatement protocol — a new layer is restated as concrete implications and confirmed or corrected by the owner |
| Standards engine | `taste/core.py` | A2 rich docs + B2 hybrid RRF + H5 confidence math; the provisional → active → superseded\|retired state machine and the RRF fusion formula |
| Embedding | `taste/embed.py` | C2 permutation — Qwen3-Embedding-0.6B via fastembed, 1024 dimensions, with a deterministic 1024-dim hashing fallback |
| Feedback | `taste/feedback.py` | One owner-feedback write path shared by HTTP and MCP; a decision record needs rationale before it is written |
| Hone | `taste/hone.py` | F2 permutation — critique-revise (generate 1 → self-critique against directives → revise → score), fewer tokens, single lineage |
| Ingest | `taste/ingest.py` | Cold-start pipeline extended for A2: extracts examples and counterexamples into `variant_meta`; good/bad phrasing pairs land as exemplars |
| Inject | `taste/inject.py` | I2 permutation — packet compiler carrying `exemplars` (winning texts + why) as the primary signal and directives as secondary |
| Interview | `taste/interview.py` | E4 permutation — lazy interview firing only when coverage gaps exist and confidence is below 0.7 or retrieved layers conflict |
| LLM client | `taste/llm.py` | One small chat-JSON client shared by the judge (D2) and hone (F2); provider chosen by `TASTE_JUDGE_MODEL`, keys read-only, never logged |
| MCP server | `taste/mcp_server.py` | The fleet interface: four contract tools calling the same functions as their HTTP routes; importing does not open LanceDB |
| Mirror | `taste/mirror.py` | Intent echo before execution, plus an elimination filter flagging active never-rules violated by the task context |
| Wire models | `taste/models.py` | Contract-v1 wire shapes with the A2 extension: `Standard` + `examples[]` + `counterexamples[]` in `variant_meta` |
| Score | `taste/score.py` | D2 permutation — LLM-judge scorer that degrades to deterministic rules when the judge is unset or fails |
| Segments | `taste/segments.py` | J2 permutation — dynamic task decomposition proposing 3–5 segments from `task_ctx`, persisted per task for audit |
| Store | `taste/store.py` | G2 permutation — LanceDB columnar storage with versioned snapshots, mirroring the control's `Store` interface |

### Test suite (`tests/`)

| File | Path | Covers |
|---|---|---|
| Package marker | `tests/__init__.py` | Makes `tests/` an importable package |
| Fixture setup | `tests/conftest.py` | Shared fixtures for the suite |
| Conformance | `tests/test_conformance.py` | Delegates to the bench suite via `TASTE_APP` / `TASTE_APP_FACTORY`, so `pytest tests/` stays green standalone |
| Edge cases | `tests/test_edge_cases.py` | Empty-corpus behaviour, candidate boundaries, confidence clamping to [0.0, 1.0], rationale validation, NEVER-rule verification |
| Engine smoke | `tests/test_engine.py` | The whole loop end to end, in-process, offline on the hashing embedder |
| Hone budget | `tests/test_hone_budget.py` | Contract bound: hone stops after 15 calls for one task |
| Import approval | `tests/test_import_approval.py` | Imported active declarations do not apply until local confirmation |
| Variant checks | `tests/test_variant.py` | RRF fusion picking the union correctly, judge-fallback to rules, lazy-interview thresholds, dynamic 3–5 segments |

### Repository files

| File | Path | Purpose |
|---|---|---|
| README | `README.md` | This document |
| Variant record | `VARIANT.md` | The thesis under test and the A–J permutation table with the divergence from the control per axis |
| Project metadata | `pyproject.toml` | Package `taste-2` v0.1.0, dependencies (FastAPI, LanceDB, pyarrow, fastembed, mcp, httpx), `taste` console script, `[serve]`/`[dev]` extras, `slow` pytest marker |
| Placement law | `AGENTS.md` | Root-scoped file placement law for agents working in this repo |
| Ignore rules | `.gitignore` | Keeps secrets, databases, the corpus, virtualenvs, and scratch out of Git |

## How to use it

<details>
<summary><b>Install and run the engine</b></summary>

```bash
pip install .            # engine + its runtime dependencies
pip install -e ".[dev]"  # editable, plus pytest and httpx
```

```bash
taste serve              # prints the ASGI start command (default socket: ./taste2.sock)
```

```bash
taste ingest docs/example.md
taste standards --state=provisional
taste confirm <std_id>            # only owner confirmation activates
taste packet --type=write_doc     # compile the context packet
taste feedback --pick=A --why="..."
taste queue
taste snapshots
taste --help
```

To enable the LLM judge rather than the rules fallback, set a judge model for a provider whose key is
available in the process environment or in the file named by `TASTE_ENV_FILE`:

```bash
export TASTE_JUDGE_MODEL=<model-id>
```

Environment variables read by the engine: `TASTE2_DB` (store location), `TASTE_JUDGE_MODEL`,
`TASTE_LLM_TIMEOUT`, `TASTE_EMBED` (set `hash` to force the offline embedder fallback),
`TASTE_ENV_FILE`. The conformance harness additionally passes `TASTE_APP` / `TASTE_APP_FACTORY`
when running the bench suite against `create_app()` — see `tests/test_conformance.py`.

</details>

<details>
<summary><b>(a) Clone the whole repository</b></summary>

```bash
git clone https://github.com/DGFcorporations/taste-2-public.git
```

</details>

<details>
<summary><b>(b) Clone with the GitHub CLI</b></summary>

```bash
gh repo clone DGFcorporations/taste-2-public
```

</details>

<details>
<summary><b>(c) Download as a ZIP</b></summary>

On <https://github.com/DGFcorporations/taste-2-public>, click the green **Code** button →
**Download ZIP**. No git required.

</details>

<details>
<summary><b>(d) Sparse-checkout just the engine source</b></summary>

Grabs only the `taste/` package without the test suite:

```bash
git clone --no-checkout --filter=blob:none https://github.com/DGFcorporations/taste-2-public.git
cd taste-2-public
git sparse-checkout init --cone
git sparse-checkout set taste
git checkout main
```

Any tracked top-level directory works as the target — `taste` or `tests`.

</details>

<details>
<summary><b>(e) Download one file raw</b></summary>

```bash
curl -LO https://raw.githubusercontent.com/DGFcorporations/taste-2-public/main/VARIANT.md
```

Substitute any tracked path for `VARIANT.md` — for example
`https://raw.githubusercontent.com/DGFcorporations/taste-2-public/main/taste/score.py`.

</details>

<details>
<summary><b>Wire the MCP server into an agent</b></summary>

The MCP server exposes exactly four contract tools — `taste_packet`, `taste_score`,
`taste_feedback`, `taste_recall` — and importing the module does not open LanceDB; running it does.
Anchor retrieval stays inside `compile_packet` and `score_candidates`.

```bash
python -m taste.mcp_server    # stdio transport; set TASTE2_DB to select the store
```

Register it as a stdio MCP server in your agent's own MCP server configuration file (consult that
product's docs for the location and schema). This repository does not prescribe or ship an agent
config path — it only provides the server command above.

</details>

## Frequently asked questions

<details>
<summary><b>Is this a skills / prompt pack I can drop into an agent?</b></summary>

No. It is a Python package that runs as a service. The agent-facing surface is the MCP stdio server
(`python -m taste.mcp_server`) or the HTTP API; the value returned to the agent is the compiled
*context packet* from `taste_packet` / `POST /packet`, which leads with `exemplars` as its primary
signal and carries directives secondarily.

</details>

<details>
<summary><b>Does the LLM judge make scoring mandatory to have a key?</b></summary>

No — that degradation is an explicit test target. If `TASTE_JUDGE_MODEL` is unset or the call fails,
`taste/score.py` falls back to the deterministic rules scorer rather than raising, and
`tests/test_variant.py` pins that behaviour. Judge confidence is reported as `judge_conf` in the
score breakdown.

</details>

<details>
<summary><b>Why is there no corpus, no database, and no example standards?</b></summary>

Deliberate. `.gitignore` excludes `data/`, `*.db`, `*.db-wal`, and `*.db-shm`, and this repository
ships engine source and documentation only. The actual data corpus — standards, decision records,
rationale, persona layers — is intentionally kept in a separate private repository, so the mechanics
can be public without exposing personal data.

</details>

## Scope of this repository

This repository contains only the public mechanics of the system: the engine source code and
documentation.

**Note on privacy:** the actual data corpus (standards, decision records, rationale, and persona
layers) is intentionally excluded. That learned knowledge lives in a separate, private repository,
ensuring the engine mechanics can be shared publicly without exposing personal data.

Some tests are marked `slow` in `pyproject.toml` because they load the real Qwen3 embedding model;
they are skipped when it is unavailable.

---

**Part of the public TASTE cohort** — [taste-1-public](https://github.com/DGFcorporations/taste-1-public)
(control) · [taste-2-public](https://github.com/DGFcorporations/taste-2-public) (semantic-heavy) ·
[taste-3-public](https://github.com/DGFcorporations/taste-3-public) (temporal graph)

More from the owner: <https://github.com/DGFcorporations>

*This repository currently contains no `LICENSE` file, so no reuse rights are granted by it.*
