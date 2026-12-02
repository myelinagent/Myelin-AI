# Myelin-AI `graph` Branch vs `baseline-1.6.0` (`v1.7.0` PR 7 Gate Report)

Measured on macOS arm64 (`Python 3.12.13`) comparing the `graph` branch against `baseline-1.6.0` (`33582ab3b0e47fedc1940b8f88b472295d1e4235`) for all 9 release gates before merging to `main`.

## 1. Gate Summary

| # | Gate | Status | Result Summary | Location |
|---|---|---|---|---|
| 1 | No regression | PASS | `564 passed, 4 skipped` (torch/mem0 optional extras) | `tests/` |
| 2 | Migration | PASS | `6 passed` (1.6.0 DB opens cleanly; idempotent migration) | `tests/test_schema_migration.py` |
| 3 | Retrieval unchanged | PASS | LongMemEval-S identical (`0.9085 all@context`); LoCoMo lexical & hybrid match baseline | `bench/longmemeval.py`, `bench/locomo.py` |
| 4 | Scale unchanged | PASS | 200k lexical p50 `24 ms` vs `23 ms`; hybrid p50 `41 ms` vs `42 ms` | `bench/scale.py` |
| 5 | Sync | PASS | `12 passed` (batch sync equivalence, backfilled `as_of`, 600 pages `< 2.0s`) | `tests/test_page_sync.py` |
| 6 | Tools | PASS | `16 passed` (`entity`, `neighbors`, `flag`, `recall(about=...)`, isolation) | `tests/test_mcp_server.py` |
| 7 | Scopes | PASS | `24 passed` (`memory:read`, `memory:write`, `memory:flag` OAuth enforcement) | `tests/test_mcp_oauth.py` |
| 8 | Graph latency | PASS | At 2.5k entities / 50k memories hybrid: `neighbors_d2` p50 `8.63 ms`, `recall(about=...)` p50 `7.28 ms` | `bench/scale.py` (`--graph`), `tests/test_bench_scale.py` |
| 9 | Usefulness | PASS | 30-question domain benchmark (`10/10` single-fact, `10/10` multi-hop, `10/10` temporal; `96.7%` MCP / `100.0%` w/ OKF) | Companion private repo `eval/` |

*(Per Gate 9 note: testing against real backfilled domain pages exposed and verified a `parse_page()`/`sync_pages()` precedence fix so `generated` timestamps fall back after `min(earliest_incident_edge, generated)`, lifting `time_dependent` temporal checks from `3/10` to `10/10`.)*

---

## 2. Gate 3 — Retrieval Comparison (`baseline-1.6.0` vs `graph`)

All retrieval runs leave graph tables empty/unused and verify zero regression (`token_budget=6000`).

### LoCoMo (`locomo10.json`, 1,540 questions, 1,531 with evidence, 300-token excerpts, 3 whole turns)

| Configuration | Branch | Evidence All | Evidence Share | Mean Context Turns | Mean Retrieve (ms) |
|---|---|---:|---:|---:|---:|
| Lexical | `baseline-1.6.0` (`33582ab`) | 0.7681 | 0.8315 | 176.96 | 1.21 |
| Lexical | `graph` | **0.7688** | **0.8321** | 176.96 | 1.22 |
| Hybrid (`potion-retrieval-32M`) | `baseline-1.6.0` (`33582ab`) | 0.8021 | 0.8688 | 190.63 | 2.14 |
| Hybrid (`potion-retrieval-32M`) | `graph` | **0.8027** | **0.8689** | 190.63 | 2.11 |

### LongMemEval-S (`longmemeval_s_cleaned.json`, 500 questions, 470 with evidence, lexical)

| Metric | `baseline-1.6.0` (`33582ab`) | `graph` |
|---|---:|---:|
| `all@context` | **0.9085** | **0.9085** |
| `evidence_turns_all@context` | 0.7766 | 0.7766 |
| `evidence_turns_share@context` | 0.8492 | 0.8492 |
| `all@5` / `all@10` / `all@50` | 0.7489 / 0.8596 / 0.9702 | 0.7489 / 0.8596 / 0.9702 |
| `any@5` / `any@10` / `any@50` | 0.9489 / 0.9787 / 0.9957 | 0.9489 / 0.9787 / 0.9957 |
| Mean retrieve latency (ms) | 1.16 | 1.23 |

---

## 3. Gate 4 — Scale Comparison (`bench.scale --sizes 5000 50000 200000`)

### Lexical (no embedder)

| Memories | `baseline-1.6.0` Adds/s | `graph` Adds/s | `baseline` p50 / p95 (ms) | `graph` p50 / p95 (ms) | DB (MB) |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 72,677 | 59,032 | 1 / 3 | 1 / 3 | 4–5 |
| 50,000 | 51,377 | 37,933 | 7 / 28 | 9 / 31 | 43 |
| 200,000 | 33,678 | 33,970 | **23 / 98** | **24 / 107** | 168 |

### Hybrid (`minishlab/potion-retrieval-32M`)

| Memories | `baseline-1.6.0` Adds/s | `graph` Adds/s | `baseline` p50 / p95 (ms) | `graph` p50 / p95 (ms) | DB (MB) |
|---:|---:|---:|---:|---:|---:|
| 5,000 | 6,397 | 5,424 | 3 / 6 | 4 / 7 | 25 |
| 50,000 | 9,428 | 9,062 | 15 / 44 | 15 / 41 | 251 |
| 200,000 | 8,142 | 8,299 | **42 / 146** | **41 / 146** | 1,003 |

*(Both remain well within the `83 ms` hybrid median reference point in `bench/results/scale.md`.)*

---

## 4. Gate 8 — Graph Latency (`python -m bench.scale --graph`)

Measured on synthetic graphs with `2.5` edges/entity (~10% closed with `t_invalid`) and `link_mentions()` run across all memories (`100` random entity/query trials per cell, `token_budget=6000`):

### Fixture A: `1,000` entities / `2,500` edges / `25,000` memories (`25,000` mentions)

| Operation | Lexical p50 / p95 (ms) | Hybrid p50 / p95 (ms) |
|---|---:|---:|
| `entity` | 0.61 / 0.77 | 0.64 / 0.74 |
| `neighbors_d1` | 0.94 / 1.15 | 0.94 / 1.06 |
| `neighbors_d2` | 3.71 / 5.27 | 3.59 / 4.89 |
| `recall_about` | 2.69 / 10.13 | 3.47 / 10.98 |
| `recall_plain` | 3.23 / 12.82 | 7.32 / 17.96 |

### Fixture B: `2,500` entities / `6,250` edges / `50,000` memories (`50,000` mentions)

| Operation | Lexical p50 / p95 (ms) | Hybrid p50 / p95 (ms) |
|---|---:|---:|
| `entity` | 1.28 / 1.45 | 1.32 / 1.56 |
| `neighbors_d1` | 2.17 / 2.59 | 2.21 / 2.52 |
| `neighbors_d2` | 9.05 / 12.03 | 8.63 / 11.73 |
| `recall_about` | 5.83 / 20.12 | 7.28 / 22.26 |
| `recall_plain` | 6.28 / 23.49 | 12.36 / 33.39 |

- **Observation:** `recall(about=...)` is noticeably faster than plain `recall()` (`7.28 ms` vs `12.36 ms` hybrid p50 at 50k memories) because scoping by `mentions` narrows both FTS5 and vector scoring to entity-linked candidates.
- **Target set for 2.5k-entity / 50k-memory graphs:** `neighbors(depth=2)` p50 `< 15 ms` / p95 `< 25 ms`; `recall(about=...)` p50 `< 20 ms` / p95 `< 50 ms` (over 4x faster than the `83 ms` 200k hybrid recall baseline).
