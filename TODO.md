# coderag — TODO

Prioritized backlog. Work items through the loop in `AGENTS.md`
(consult `MEMORY.md` first; harvest into it after). Dated scorecards live at
the bottom.

## Next

1. **Per-grammar footprint audit and default-language policy** — the slim-build
   measurement showed all-language binaries are much larger than rust-only.
   Break that cost down per grammar (binary-size contribution and, where
   practical, compile time), then decide/document which grammars belong in the
   default CLI versus opt-in language packs. *Success criterion:* per-grammar
   measurements recorded, an explicit default-language policy written in
   README/TODO, and any policy change covered by feature-forwarding plus
   golden-corpus tests.

## Brainstorm (not scheduled)

- **Length-normalized cosine correction** — alternative/complement to IDF
  for the same short-chunk cosine bias.

- **fastembed provider** — local ONNX embeddings (bge-small/all-MiniLM) as a
  third `EmbeddingProvider`; would make "offline" mean *neural* offline.
  Heavy dep → cargo feature.
- **MCP server** — expose `index`/`search`/`status` as MCP tools (stdio
  JSON-RPC) so editor agents can query the index directly.
- **Cross-encoder reranker** — rerank top-50 hybrid hits (feature-gated).
- **Per-provider embedding cache** — key embeddings by blake3(chunk_id +
  provider:model:dim) so switching providers back and forth doesn't re-bill.
- **LLM-written outline summaries** — optional chat-provider seam that upgrades
  deterministic structural node summaries/rollups without changing the tree or
  storage format.
- **Query language** — quoted phrases, `symbol:foo`, negation in the query box.
- **Incremental tree editing** — reuse previous tree-sitter trees via edit
  scripts for very large files (only worth it if profiling says so).
- **Windows CI leg** — notify backends differ (ReadDirectoryChangesW); needs
  a smoke test.

## Done

- [x] **Quality/performance experiment harnesses** (2026-12-14): three measurement examples — `bench_quality` (scoring ablation: hybrid dominates single channels at symbol granularity, MRR 0.965 vs 0.947/0.939), `bench_scaling` (measured linear scaling 540→8,640 chunks, latency ratio 2.04–2.12×/doubling), `bench_chunking` (syntax vs naive lines A/B: recall parity — honest negative — but −32% context bytes per correct hit). New `index.chunker` strategy seam (`syntax`/`lines`) with byte-coverage unit tests. Golden expectations extracted to shared `goldens.rs`. Thesis updated with all three experiments.



- 2026-12-10 — Grammar footprint measurement + slim builds: the CLI now
  forwards every `lang-*` feature to the library, with the workspace
  dependency inheriting `default-features = false`; default CLI behavior
  remains all-language while slim builds can opt into exactly one grammar.
  A static manifest test guards forwarding and default completeness, and
  clippy passes for CLI no-default, CLI rust-only, library no-default, and
  library single-language builds. Release measurement on this machine (thin
  LTO, stripped symbols, fresh temporary target): rust-only cold build
  302.60s and 9.57MiB; enabling all grammars in the same target cost another
  132.94s (+44% of the rust-only baseline) and produced a 35.67MiB binary.
  That is +26.10MiB, or 3.73× the rust-only size. README now documents the
  rust-only install command; `cargo tree` verifies the rust-only build
  contains only the Rust grammar.
- 2026-12-10 — More grammars: added feature-gated Ruby, C#, PHP, Kotlin,
  Zig, Swift, and Lua support to the tree-sitter registry, default feature
  set, `coderag languages` output, and per-language chunker tests. Kotlin uses
  `tree-sitter-kotlin-ng` because the original crate links an incompatible
  older tree-sitter runtime. The golden retrieval corpus now covers all 16
  compiled-in languages with 27 golden queries (26 strict top-1 path); ANN and
  brute-force remain bit-exact on that corpus. Expanding the corpus exposed
  and fixed a real shared symbol-resolver bug: nested C/C++ declarator fields
  are now searched before the whole-node fallback, so
  `compact_embedding_slots` is no longer misnamed `size_t`. Feature-gating is
  verified with `--no-default-features` clippy; coverage is 90.93% total
  lines, 98.70% for `langs.rs`, and 95.69% for `chunking.rs`. Cost: seven
  additional grammar crates are compiled into the default binary, making
  footprint the next weakest dimension.
- 2026-12-10 — Search-time IDF benchmark + optimization: added the
  dependency-free pinned-corpus harness `examples/bench_search.rs` (180 files,
  1080 chunks, median search latency plus record-load/text-scan/df diagnostics).
  Baseline wall-clock averages were 12.398ms exact-rare, 16.344ms exact-common,
  and 14.190ms filtered-rare. Measurement showed SQLite record loading was only
  ~0.7ms while a serial query-df tokenization pass cost ~6.6ms, so the cheapest
  correct optimization was parallel document-frequency collection plus reuse of
  each chunk's small query-overlap set during scoring — no dependency, schema
  migration, or persistent lexicon cache. Filtered/ANN paths now use the
  id-bearing lexical row scan so corpus df and candidate overlap come from the
  same single tokenization pass. Final medians: 4.698ms exact-rare, 5.209ms
  exact-common, 5.054ms filtered-rare. Golden retrieval and ANN parity remain
  green; ranking semantics and deterministic float accumulation are unchanged.
  Regression coverage was then hardened further: overlap/df unit coverage
  proves one count per document, and the controlled corpus includes a
  symbol-less common-term chunk while bitwise lexical scores are compared
  across exact, language-filtered, symbols-only, and path-filtered searches.
- 2026-12-10 — IDF-weighted lexical scoring: lexical coverage is now
  normalized BM25-style inverse-document-frequency weighting over indexed
  chunks, so rare identifiers outweigh ubiquitous syntax/shared terms while
  remaining a `0..=1` explainable component. Corpus df is independent of SQL
  filters and the ANN candidate pool; exact scans reuse loaded rows and subset
  paths use a text-only store scan. Regression coverage proves a rare term
  beats ubiquitous terms, filtered/unfiltered lexical scores remain identical,
  golden retrieval passes, and ANN/brute-force parity is bit-exact. The parity
  harness caught randomized `HashSet` iteration causing one-bit floating-point
  differences, fixed by deterministic query-term ordering. Coverage is now
  89.32% total lines; engine coverage rose to 87.77%.
- 2026-12-10 — CLI + OpenAI coverage harness: hermetic binary integration
  tests now drive init/index/search/outline/status/config/languages over
  temp projects, including human and `--json` output, invalid invocations,
  filters, and absolute-path normalization. OpenAI provider unit tests use a
  local loopback HTTP server to verify request shape, batching, response
  reordering, retryable-vs-hard statuses, result-count validation, and
  dimensionality validation without network or API keys. Coverage targets
  exceeded: 89.01% total lines, 75.55% CLI lines, 95.06% OpenAI provider
  lines. The new tests exposed and fixed two real CLI bugs: `--full` search
  output still stopped after eight preview lines, and absolute paths under
  symlinked project roots (notably macOS `/var` → `/private/var`) failed to
  normalize for `coderag outline`.
- 2026-12-10 — Transactional index-format migrations: schema ownership moved
  out of the engine into `store/migrations.rs`, with the v1 baseline plus an
  ordered migration chain (`1→2` outline nodes) applied to new and existing
  databases alike. Migration DDL and `meta.format_version` update in one
  transaction; unknown future versions fail before index-table mutation; synthetic
  future-migration tests cover indexed-column upgrades and rollback. The v1
  integration test now drops the pre-migration table, verifies unchanged-file
  backfill, correct search results, and format advancement.
- 2026-12-10 — Hierarchical symbol outlines + parent rollups: every indexed
  file is parsed into a nested definition tree; nodes carry deterministic
  structural summaries and parents store direct-child rollups (ported from
  coderag-web's core RAG idea). Persisted in the additive index format v2
  `outline_nodes` table with transactional replacement, v1 backfill without
  re-embedding, `Engine::file_outline` / `coderag::parse_outline`, a
  `coderag outline` CLI command, and search hits hydrated with relevant
  rollup context. Tests cover nested parents, storage round-trips/cascade,
  search hydration, and v1→v2 backfill migration.
- 2026-11-15 — Release: `coderag 0.1.0` published to crates.io (Apache-2.0,
  verified from a scratch consumer project: add → index → search). The CLI
  crate is repo-only (`publish = false`); its 0.1.0 upload was removed by
  crates.io itself (index entry carries a delete-marker), so the registry
  carries the library alone. Docs updated (install paths, license).
- 2026-11-15 — Housekeeping: license switched MIT → Apache-2.0 (LICENSE
  added, manifests + README updated, repository URL pointed at
  yingkitw/coderag); GitHub Actions workflow removed — the Step 3 gate is
  now local-only and must run before every push; AGENTS.md and MEMORY.md
  are local-only (untracked + gitignored) — TODO.md stays published as the
  public roadmap; .gitignore extended (build artifacts, index DBs, env
  files, editor dirs).
- 2026-11-15 — ANN backend (feature `ann`, off by default): sqlite-vec 0.1.9
  vec0 mirror transactionally synced with `chunks` (write/delete in the
  same tx), hex TEXT PKs, meta-tracked dimensionality with drop/recreate on
  change, KNN candidate retrieval + hybrid rerank with recomputed exact
  cosine. Research: chose sqlite-vec over usearch (same-file transactions,
  pure C, no separate index to sync). Acceptance: golden queries return
  identical results to brute force (parity test); synthetic 1.2k-chunk
  corpus: recall@10 0.94 / top-1 0.85 vs brute force — documented as
  two-stage rerank divergence (MEMORY §5), floor 0.90. CI runs the ann
  feature matrix. Two real bugs found by its own tests: extension
  registration race, vec0 DDL dimension pinning.
- 2026-11-15 — Search filters: `--lang` (exact language, SQL-level
  pushdown), `--path <glob>` (globset, matched against relative paths,
  invalid globs are config errors), `--symbols-only` (SQL `symbol IS NOT
  NULL`). Library surface: `SearchOptions { language, path_glob,
  symbols_only }`; store gained `all_records_filtered` via a private
  `records_query` (extend-don't-edit). Filter integration tests against the
  golden corpus; dogfooded on this repo.
- 2026-11-15 — Golden retrieval benchmark: multi-language corpus (9 files,
  rust/python/ts/go) with 15 golden queries (13 strict top-1 path), fixed
  top-3 symbol window, ≥50%-strict honesty gate, multi-language index
  check, and a key-gated `#[ignore]` OpenAI hits@1/hits@3 report. Found and
  documented the short-chunk cosine bias (MEMORY.md §5) → IDF brainstorm
  item. `examples/dump_chunks.rs` now takes a real file argument.
- 2026-11-15 — Initial release: workspace (lib + CLI), tree-sitter chunker for
  9 languages with oversized-definition decomposition and no-byte-loss gap
  blocks; local (offline, deterministic) + OpenAI-compatible embedding
  providers with batching/retries; SQLite store (WAL, FK cascade, signature
  guard); incremental indexing (blake3 diff, honest accounting); hybrid
  search (cosine + lexical + symbol bonus, per-file diversity cap); watch
  mode; 24 tests; CI (fmt/clippy/test, ubuntu+macos); README/AGENTS/TODO/
  MEMORY + docs_sync enforcement.

## Scorecards

| Date | Correctness | Retrieval | Maintainability | Docs | Wiring | Footprint | Total /30 | Weakest → action |
|---|---|---|---|---|---|---|---|---|
| 2026-11-15 | 4 (24 tests green, coverage unmeasured) | 3 (dogfood good; no golden fixture yet) | 4 (clippy-clean, chunker is the hot spot) | 5 (docs_sync enforced) | 4 (json everywhere; no search filters) | 4 (dep-light; 9 grammars default-on) | 24 | Retrieval → item Next#1 |
| 2026-11-15 (b) | 4 (26 tests green, coverage unmeasured) | 4 (golden harness: 13/15 strict top-1, dogfood good; openai hits@k unmeasured — needs a key) | 4 (clippy-clean, chunker is the hot spot) | 5 (docs_sync enforced) | 4 (json everywhere; no search filters) | 4 (dep-light; 9 grammars default-on) | 25 | Wiring → item Next#1 (search filters) |
| 2026-11-15 (c) | 4 (28 tests green, coverage unmeasured) | 4 (golden harness: 13/15 strict top-1, dogfood good; openai hits@k unmeasured — needs a key) | 4 (clippy-clean, chunker is the hot spot) | 5 (docs_sync enforced) | 5 (filters + json everywhere; library options mirror CLI flags) | 4 (dep-light; globset reused via ignore's tree; 9 grammars default-on) | 26 | Correctness/Maintainability/Retrieval tie at 4 → coverage run (llvm-cov) next, then IDF lexical (feeds both Retrieval and Correctness) |
| 2026-11-15 (d) | 4 (27 default + 30 ann tests green, coverage unmeasured) | 4 (same as (c); ANN parity proven on goldens, 0.94 recall on synthetic documented) | 4 (clippy-clean on both feature sets; one audited unsafe site) | 5 (docs_sync enforced; CI covers feature matrix) | 5 (filters, --no-ann, ann line in status) | 4 (default build unchanged: sqlite-vec fully optional; ann build +1 C dep) | 26 | Coverage measurement (llvm-cov) is the un-run evidence → next: run it, then act on the weakest measured dimension |
| 2026-11-15 (e) | 4 (unchanged; gate re-run green post-housekeeping) | 4 (unchanged) | 4 (unchanged) | 5 (docs_sync enforced locally; NOTE: hosted CI removed — gate is a pre-push manual step now, slight regression in enforcement) | 5 (unchanged) | 4 (unchanged) | 26 | Docs enforcement weakened by CI removal → compensate: run the full gate (Step 3) before every push; revisit hosted CI if lapses occur |
| 2026-11-15 (f) | 4 (unchanged; 27 default + 30 ann tests green) | 4 (unchanged) | 4 (unchanged) | 5 (license/install docs accurate; library published and consumer-verified) | 5 (unchanged) | 4 (crates.io carries the library only; CLI build-from-repo) | 26 | Coverage still unmeasured → next action remains a coverage run, then the weakest measured dimension |
| 2026-12-10 | 4 (32 default + 35 ann tests green incl. v1→v2 backfill; coverage unmeasured) | 4 (goldens + ANN parity unchanged; rollup context added but not yet measured as a retrieval feature) | 4 (clippy-clean; sqlite.rs is now the main hotspot alongside chunker) | 5 (docs_sync green; README/TODO/MEMORY updated) | 5 (library parse/outline APIs, hit rollups, CLI outline human+json) | 4 (no new deps; indexing now does a second tree-sitter parse per changed file) | 26 | Coverage still unmeasured → next action remains a coverage run; then assess outline retrieval value with golden queries |
| 2026-12-10 (b) | 4 (39 default + 42 ann tests green; llvm-cov 76% total/~86% library lines, but CLI + OpenAI provider 0%) | 4 (goldens + ANN parity unchanged; rollup retrieval value still unmeasured) | 4 (clippy-clean; schema versioning now isolated in migrations.rs, chunker/sqlite remain hotspots) | 5 (docs_sync green; README/TODO/MEMORY/AGENTS updated) | 5 (migration is automatic inside existing open/index path; no CLI surface needed) | 4 (no new deps; migration cost is one small transaction on open) | 26 | Correctness coverage gaps are now measured → Next#1 CLI + OpenAI coverage harness |
| 2026-12-10 (c) | 5 (48 unit/integration tests green in the llvm-cov run; 89.01% total lines, 75.55% CLI, 95.06% OpenAI provider; two CLI bugs fixed by coverage) | 4 (goldens unchanged; rollup retrieval value still unmeasured; short-chunk cosine bias still open) | 4 (clippy-clean; main.rs/chunker/sqlite remain hotspots) | 5 (docs_sync green; CLI tests are outside its current scan root — limitation recorded in MEMORY) | 5 (coverage exercises every non-watch CLI command in human/json modes) | 4 (no runtime deps added; tests reuse tempfile/serde_json already in tree) | 27 | Correctness gap closed; weakest-user-impact dimension is Retrieval → IDF-weighted lexical scoring promoted to Next#1 |
| 2026-12-10 (d) | 5 (51 unit/integration tests green in the llvm-cov run plus doc tests; 89.32% total lines, 87.77% engine) | 5 (goldens green; rare-term IDF regression strict top-1; filtered df invariant; ANN/brute-force bit-exact) | 4 (clippy-clean; scoring helpers isolated, but engine remains a hotspot) | 5 (README/TODO/MEMORY updated; docs_sync green) | 5 (no CLI/config surface needed; existing weight now uses IDF semantics) | 3 (no new deps, but search-time df adds corpus tokenization work and latency is unmeasured) | 27 | Retrieval improved; Footprint is now weakest → benchmark and optimize search-time IDF |
| 2026-12-10 (e) | 5 (default+ANN gates green; llvm-cov 89.67% total lines, 89.49% engine) | 5 (ranking semantics unchanged; parity still bit-exact) | 4 (clippy-clean; preparation helper is parallel but engine remains a hotspot) | 5 (README/TODO/MEMORY/AGENTS updated; docs_sync green) | 5 (benchmark is a documented example; no CLI/config surface needed) | 4 (no deps/schema; median search latency ~5ms vs ~12–16ms baseline on pinned corpus; cold corpus-text cost remains) | 28 | Footprint improved; next scheduled product gap is language coverage → more grammars |
| 2026-12-10 (f) | 5 (44 lib tests + workspace/ANN gates green; llvm-cov 90.93% total lines, 98.70% langs, 95.69% chunking) | 5 (27 goldens across all 16 languages, 26 strict; ANN/brute-force parity bit-exact; C++ symbol bug fixed) | 4 (clippy-clean including no-default-features; registry remains simple data but langs.rs is large) | 5 (README/TODO/MEMORY updated; docs_sync green) | 5 (all grammars feature-gated and visible through `coderag languages`; CLI test asserts the new ids) | 3 (seven new grammar crates default-on; compile time/binary cost not yet measured) | 27 | Footprint regressed with language breadth → measure and shrink grammar footprint |
| 2026-12-10 (g) | 5 (workspace/default + feature-matrix clippy green; coverage unchanged at 90.93% total lines) | 5 (golden corpus/ANN parity unchanged; no ranking changes) | 4 (feature forwarding is repetitive but guarded by a manifest test; registry/chunker remain hotspots) | 5 (README slim-build docs, TODO measurements, MEMORY updated) | 5 (CLI now forwards every language feature; rust-only and all-language outputs verified) | 4 (default cost now measured: 35.67MiB vs 9.57MiB rust-only, +44% marginal build time; slim opt-out works and is documented) | 28 | Footprint improved but still tied-weakest → per-grammar audit/default policy |
