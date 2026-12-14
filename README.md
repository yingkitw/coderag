# coderag

**The retrieval engine for coding agents.** Syntax-aware chunking, hybrid
vector+lexical search, and hierarchical outline context — as an embeddable
Rust library and CLI. Works offline in seconds with zero API keys and zero
model downloads. One SQLite file, no servers.

## Jumpstart

```console
$ cargo install --path crates/coderag-cli     # CLI is repo-only
$ cd your-project
$ coderag init && coderag index
discovered 19 candidate files
indexed 19 files: 15 new, 0 changed, 0 unchanged, 0 removed

$ coderag search "cosine similarity between query and chunk vectors"
0.484  crates/coderag/src/engine.rs:120-129  SearchHit  [rust]
  outline: File `engine.rs` with 15 top-level symbols: ... — Children: ...
  │ pub struct SearchHit {
  │     /// Final blended score in `0.0..=1.0` (approximately).
```

As a library — `cargo add coderag`, then:

```rust,ignore
use coderag::config::CodeRagConfig;
use coderag::engine::{Engine, IndexOptions, SearchOptions};

let mut engine = Engine::open(project_dir, CodeRagConfig::default())?; // offline
engine.index(IndexOptions::default()).await?;
let hits = engine.search("retry backoff delay", SearchOptions::default()).await?;
```

## Why CodeRAG?

Code retrieval today comes in three flavors, none built to be *embedded*:

- **Demo scripts** line-chunk files and assume an OpenAI key — retrieval
  quality is an afterthought.
- **Platforms** (Sourcegraph, Copilot, tabby) want to own your workflow:
  servers, dashboards, accounts.
- **Local neural engines** start with a model download and often hold no
  durable index.

CodeRAG is the missing piece: the retrieval layer as a library. Drop it into
your agent, CLI, or IDE plugin and get retrieval treated as an engineering
problem:

- **Chunks respect the grammar.** Tree-sitter parses every file; chunks are
  definitions, not line ranges. Oversized definitions decompose into nested
  ones carrying the parent header (`impl Engine {`) as context. Doc comments
  stay attached, the file preamble rides along, and *no byte is silently
  dropped* — leftovers become explicit `block` chunks.
- **Parents know their children.** Every file is also parsed into a symbol
  tree where each parent stores a rollup of its children's structural
  summaries. Search hits carry that rollup as RAG context — one level up
  tells you what the next level down does, with no second lookup. No other
  retrieval tool does this.
- **Truly zero-setup offline.** The default embedder is a deterministic
  hashed bag-of-words: no API key, no model download, stable vectors forever,
  hermetic tests. Upgrade to real neural semantics via any OpenAI-compatible
  endpoint (OpenAI, Ollama, vLLM, LM Studio) with one flag.
- **Incremental and durable.** Files are blake3-hashed; unchanged files cost
  nothing, edits re-embed only that file, deletions cascade. The index is a
  single SQLite file that migrates transactionally across format versions.
- **Hybrid and explainable.** `score = 0.85·cosine + 0.15·lexical + symbol
  bonus`, with lexical coverage IDF-weighted so rare identifiers outweigh
  ubiquitous syntax tokens. Every hit reports its components; per-file
  diversity caps keep one file from flooding results.

## How it compares

| | What it is | Retrieval | Offline, zero downloads | Durable incremental index | Hierarchical context |
|---|---|---|---|---|---|
| **coderag** | Rust library + CLI | hybrid vector + IDF lexical | ✅ deterministic hashed embedder | ✅ one SQLite file, transactional migrations | ✅ parent rollups |
| aider repo map | feature of the aider assistant | none — signature list ranked by PageRank | ✅ | n/a (recomputed per run) | ❌ flat signatures |
| LangChain / LlamaIndex | Python frameworks | DIY: wire your own embedder + vector DB | ❌ needs an embedding API or model | DIY | ❌ |
| ripvec, semtree, soma (Rust crates) | local neural search engines | neural embeddings ± BM25/rerank | ⚠️ after one-time model download | varies — e.g. ripvec is in-memory per session | ❌ |
| Sourcegraph, tabby | server platforms | ✅ | ❌ server + models | ✅ | ❌ |

Different niches, not zero-sum: if you want a managed platform, use one. If
you're *building* the agent and want retrieval as a dependency instead of an
infrastructure project, that's coderag.

## CLI

| Command | What it does |
|---|---|
| `coderag init [--provider local\|openai] [--model M] [--dimensions N]` | create `.coderag/` (config + empty index) |
| `coderag index [--rebuild] [--json]` | incremental index pass |
| `coderag search QUERY [-k N] [--max-per-file N] [--min-score F] [--full] [--json]` | hybrid search; hits include rollup context |
| `coderag outline PATH [--json]` | print a file's symbol tree with child summaries |
| `coderag status [--json]` | files, chunks, languages, provider signature, db size |
| `coderag watch` | re-index on change (debounced) |
| `coderag config [--json]` / `coderag languages` | effective configuration / compiled-in grammars |

Global flag `--project DIR` selects the project root (default: cwd).

## Configuration

`.coderag/config.toml` — generated by `coderag init`:

```toml
[embedding]
provider = "local"          # or "openai" (any /v1/embeddings endpoint)
dimensions = 256            # fixed per index; changing requires --rebuild
batch_size = 64
# base_url = "https://api.openai.com/v1"   # or OPENAI_BASE_URL env
# api_key_env = "OPENAI_API_KEY"

[index]
max_chunk_chars = 1600
min_chunk_chars = 24
preamble_chars = 512
max_file_bytes = 1500000
skip_dirs = ["target", "node_modules", "dist", "build", ...]
chunker = "syntax"          # or "lines": naive fixed-window baseline (evaluation only)

[search]
top_k = 8
max_per_file = 3
lexical_weight = 0.15       # 0 = pure vector, 1 = pure lexical
min_score = 0.0
```

The index records a provider signature (`provider:model:dimensions`) and
fails fast with a `--rebuild` hint rather than silently mixing vector spaces.

### OpenAI, Ollama, vLLM, ...

```console
$ export OPENAI_API_KEY=sk-...
$ coderag init --provider openai --dimensions 1536 --force
$ coderag index --rebuild
```

For a local server, point `OPENAI_BASE_URL` (or `base_url` in config) at
e.g. `http://localhost:11434/v1`. Batching and backoff retries on 429/5xx
are built in.

### Hierarchical outlines

```console
$ coderag outline crates/coderag/src/engine.rs
engine.rs [file:1-719] — File `engine.rs` with 15 top-level symbols: ... — Children: ...
  Engine [struct_item:170-176] — Type `Engine` — pub struct Engine — 7 lines
  impl Engine [impl_item:178-...] — Impl `Engine` — ... — Children: open: ..., search: ...
```

Summaries are structural (kind, name, signature, first doc sentence), not
LLM-written — deterministic and offline. `--json` exposes stable node ids,
parents, ranges, and rollups for agents; the library exposes
`Engine::file_outline(path)` and `coderag::parse_outline(path, source)`.
Search hits carry `rollup` automatically. Indexes upgrade in place through
transactional migrations — additive changes backfill without re-embedding.

### Optional: sqlite-vec ANN mirror

Build with `--features ann` to route unfiltered queries through a
[sqlite-vec](https://github.com/asg017/sqlite-vec) `vec0` table kept
transactionally in sync, instead of loading every embedding into Rust.
`--no-ann` forces the exact scan anytime; filtered queries always use the
SQL scan path. Measured recall@10 ≈ 0.94 vs. the exact scan on a 1.2k-chunk
corpus — identical on the golden benchmark.

## Languages

Rust, Python, JavaScript, TypeScript, TSX, Go, Java, C, C++, Ruby, C#, PHP,
Kotlin, Zig, Swift, Lua — each behind a cargo feature (`lang-rust`,
`lang-python`, `lang-c-sharp`, ...). `coderag languages` lists what your
binary has. Slim builds forward through the CLI:

```console
$ cargo install --path crates/coderag-cli --no-default-features --features lang-rust
```

The all-language default binary measures 35.7 MiB; a Rust-only build is
9.6 MiB. (`lang-typescript` includes TSX.)

## Honest limits

- **Vector search is brute-force cosine** over SQLite-resident vectors —
  exact and fast at codebase scale (tens of thousands of chunks in
  milliseconds with rayon). ANN indexes are the upgrade path past ~10⁶
  chunks; the store module is the seam.
- **The local provider is lexical**, not neural: it matches vocabulary, not
  meaning. It exists so the tool works with zero setup and tests stay
  hermetic. Use the OpenAI provider for semantic quality.
- **IDF is computed at search time** so it always reflects the current
  corpus, independent of filters or ANN candidate pools. The scan is
  parallel and tokenizes each chunk once per search, but cold-search cost
  stays proportional to corpus text.
- Chunking is heuristic around the edges (anonymous functions, giant match
  arms) — but it never loses bytes and never splits mid-line.
- Outline summaries do not infer intent beyond signature and first doc
  sentence; LLM-written summaries are a possible future provider seam.

## Development

```console
cargo test --workspace        # unit + integration (offline, temp dirs)
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all
cargo run --release -p coderag --example bench_search     # search-latency signal
cargo run --release -p coderag --example bench_scaling    # measured linear scaling, 540..8640 chunks
cargo run --release -p coderag --example bench_quality    # scoring ablation: vector/lexical/hybrid
cargo run --release -p coderag --example bench_chunking   # chunking A/B: syntax vs naive line windows
cargo run -p coderag-cli -- search "chunker"              # dogfood
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
