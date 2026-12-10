//! End-to-end tests exercising the engine against a temp project using the
//! offline local embedding provider (no network, fully hermetic).

use std::fs;
use std::path::Path;

use coderag::config::{CodeRagConfig, ProviderKind};
use coderag::engine::{Engine, IndexOptions, SearchOptions};
use tempfile::TempDir;

const FIB_RS: &str = r#"use std::collections::Vec;

/// Computes the n-th Fibonacci number iteratively.
pub fn fibonacci(n: u64) -> u64 {
    let (mut a, mut b) = (0u64, 1u64);
    for _ in 0..n {
        let next = a + b;
        a = b;
        b = next;
    }
    a
}
"#;

const HTTP_RS: &str = r#"/// Retry policy for HTTP requests with exponential backoff.
pub struct HttpRetryPolicy {
    pub max_attempts: u32,
}

impl HttpRetryPolicy {
    pub fn backoff_delay(&self, attempt: u32) -> u64 {
        1u64 << attempt.min(self.max_attempts)
    }
}
"#;

fn setup_project() -> (TempDir, CodeRagConfig) {
    let dir = TempDir::new().unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(dir.path().join("src/fib.rs"), FIB_RS).unwrap();
    fs::write(dir.path().join("src/http.rs"), HTTP_RS).unwrap();
    (dir, CodeRagConfig::default())
}

async fn lexical_scores_by_id(
    engine: &Engine,
    query: &str,
    options: SearchOptions,
) -> std::collections::HashMap<[u8; 16], f32> {
    engine
        .search(query, options)
        .await
        .unwrap()
        .into_iter()
        .map(|hit| (hit.chunk.id, hit.lexical))
        .collect()
}

fn assert_filtered_lexical_matches_exact(
    exact: &std::collections::HashMap<[u8; 16], f32>,
    filtered: &std::collections::HashMap<[u8; 16], f32>,
) {
    assert!(
        !filtered.is_empty(),
        "filter unexpectedly matched no chunks"
    );
    for (id, filtered_lexical) in filtered {
        let exact_lexical = exact
            .get(id)
            .expect("filtered hit should also appear in the broad exact search");
        assert_eq!(
            filtered_lexical.to_bits(),
            exact_lexical.to_bits(),
            "filtered lexical score differs from corpus-wide exact score"
        );
    }
}

fn broad_options() -> SearchOptions {
    SearchOptions {
        top_k: Some(50),
        min_score: Some(0.0),
        use_ann: Some(false),
        ..Default::default()
    }
}

#[tokio::test]
async fn indexes_and_retrieves_relevant_code() {
    let (dir, config) = setup_project();
    let mut engine = Engine::open(dir.path(), config).unwrap();

    let report = engine.index(IndexOptions::default()).await.unwrap();
    assert_eq!(report.files_new, 2);
    assert_eq!(report.files_skipped_unknown, 0);
    assert!(report.chunks_embedded > 0);
    assert!(report.errors.is_empty(), "{:?}", report.errors);

    let hits = engine
        .search(
            "fibonacci number sequence computation",
            SearchOptions::default(),
        )
        .await
        .unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0].chunk.path, "src/fib.rs");
    assert_eq!(hits[0].chunk.symbol.as_deref(), Some("fibonacci"));

    let hits = engine
        .search("http retry backoff delay", SearchOptions::default())
        .await
        .unwrap();
    assert_eq!(hits[0].chunk.path, "src/http.rs");
}

#[tokio::test]
async fn incremental_index_only_touches_changes() {
    let (dir, config) = setup_project();
    let mut engine = Engine::open(dir.path(), config).unwrap();

    let first = engine.index(IndexOptions::default()).await.unwrap();
    let total_first = first.chunks_embedded;

    // Touch one file with new content.
    let fib_path = dir.path().join("src/fib.rs");
    let mut updated = String::from(FIB_RS);
    updated.push_str("\npub fn lucas(n: u64) -> u64 {\n    fibonacci(n) + fibonacci(n + 1)\n}\n");
    fs::write(&fib_path, updated).unwrap();

    let second = engine.index(IndexOptions::default()).await.unwrap();
    assert_eq!(second.files_changed, 1);
    assert_eq!(second.files_unchanged, 1);
    assert_eq!(second.files_new, 0);
    assert!(
        second.chunks_embedded < total_first,
        "expected a partial re-embed: {} vs {total_first}",
        second.chunks_embedded
    );
    assert!(second.chunks_embedded > 0);

    // Delete a file.
    fs::remove_file(dir.path().join("src/http.rs")).unwrap();
    let third = engine.index(IndexOptions::default()).await.unwrap();
    assert_eq!(third.files_removed, 1);
    assert_eq!(third.files_unchanged, 1);
    assert_eq!(third.chunks_embedded, 0);

    // Deleted code is no longer retrievable.
    let hits = engine
        .search("http retry backoff delay", SearchOptions::default())
        .await
        .unwrap();
    assert!(hits.is_empty() || !hits.iter().any(|h| h.chunk.path == "src/http.rs"));

    let status = engine.status().unwrap();
    assert_eq!(status.files, 1);
}

#[tokio::test]
async fn switching_embedding_setup_requires_rebuild() {
    let (dir, config) = setup_project();
    {
        let mut engine = Engine::open(dir.path(), config.clone()).unwrap();
        engine.index(IndexOptions::default()).await.unwrap();
    }

    let mut other = config;
    other.embedding.dimensions = 128;

    let mut engine = Engine::open(dir.path(), other).unwrap();
    let err = engine.index(IndexOptions::default()).await.unwrap_err();
    assert!(matches!(err, coderag::Error::IndexMismatch { .. }), "{err}");

    let report = engine
        .index(IndexOptions {
            rebuild: true,
            ..Default::default()
        })
        .await
        .unwrap();
    assert!(report.rebuilt);
    assert_eq!(report.files_new, 2);
}

#[tokio::test]
async fn idf_weighting_prefers_rare_query_terms_over_ubiquitous_tokens() {
    let dir = TempDir::new().unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    fs::write(
        dir.path().join("src/aaa_parse.rs"),
        "pub fn parse() -> u64 { 0 }\n",
    )
    .unwrap();
    for index in 0..5 {
        fs::write(
            dir.path().join(format!("src/filler{index}.rs")),
            format!("pub fn parse_noise{index}() -> u64 {{ 0 }}\n"),
        )
        .unwrap();
    }
    fs::write(
        dir.path().join("src/zzz_target.rs"),
        "pub fn quuxification() -> u64 { 0 }\n",
    )
    .unwrap();
    fs::create_dir_all(dir.path().join("scripts")).unwrap();
    for index in 0..3 {
        fs::write(
            dir.path().join(format!("scripts/parse_noise{index}.py")),
            format!("def parse_noise{index}():\n    return 0\n"),
        )
        .unwrap();
    }
    // A symbol-less chunk containing a common query term must still affect
    // corpus df even when SQL filters exclude it from the candidate set.
    fs::write(
        dir.path().join("src/notes.rs"),
        "// parse noise parse noise parse noise parse noise parse noise\n",
    )
    .unwrap();

    let mut engine = Engine::open(dir.path(), CodeRagConfig::default()).unwrap();
    engine.index(IndexOptions::default()).await.unwrap();

    let hits = engine
        .search(
            "pub fn parse quuxification",
            SearchOptions {
                top_k: Some(10),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        hits.first().and_then(|hit| hit.chunk.symbol.as_deref()),
        Some("quuxification"),
        "rare query term should outrank ubiquitous syntax/shared terms; got {:?}",
        hits.iter()
            .map(|hit| {
                format!(
                    "{}:{:.3}:lex{:.3}",
                    hit.chunk.symbol.as_deref().unwrap_or("-"),
                    hit.score,
                    hit.lexical
                )
            })
            .collect::<Vec<_>>()
    );

    let broad_hits = engine
        .search("pub fn parse quuxification", broad_options())
        .await
        .unwrap();
    assert!(
        broad_hits
            .iter()
            .any(|hit| hit.chunk.path == "src/notes.rs" && hit.chunk.symbol.is_none()),
        "fixture should include the symbol-less parse-noise chunk"
    );
    let symbol_hits = engine
        .search(
            "pub fn parse quuxification",
            SearchOptions {
                symbols_only: true,
                ..broad_options()
            },
        )
        .await
        .unwrap();
    assert!(
        symbol_hits.iter().all(|hit| hit.chunk.symbol.is_some()),
        "symbols_only leaked a symbol-less chunk"
    );

    // IDF is a corpus statistic and overlap reuse must be equivalent for the
    // exact scan, SQL-subset scans, and post-candidate path filtering. Compare
    // bit patterns rather than tolerances: the same corpus statistics and
    // deterministic accumulation should produce exactly the same lexical score.
    for query in [
        "pub fn parse quuxification",
        "parse quuxification absentterm",
        "parse_noise quuxification",
    ] {
        let exact = lexical_scores_by_id(&engine, query, broad_options()).await;

        let language_filtered = lexical_scores_by_id(
            &engine,
            query,
            SearchOptions {
                language: Some("rust".into()),
                ..broad_options()
            },
        )
        .await;
        assert_filtered_lexical_matches_exact(&exact, &language_filtered);

        let symbols_filtered = lexical_scores_by_id(
            &engine,
            query,
            SearchOptions {
                symbols_only: true,
                ..broad_options()
            },
        )
        .await;
        assert_filtered_lexical_matches_exact(&exact, &symbols_filtered);

        let path_filtered = lexical_scores_by_id(
            &engine,
            query,
            SearchOptions {
                path_glob: Some("src/zzz_target.rs".into()),
                ..broad_options()
            },
        )
        .await;
        assert_filtered_lexical_matches_exact(&exact, &path_filtered);
    }
}

#[tokio::test]
async fn search_respects_top_k_and_max_per_file() {
    let dir = TempDir::new().unwrap();
    fs::create_dir_all(dir.path().join("src")).unwrap();
    for i in 0..6 {
        let src = format!(
            "/// Widget number {i} for the widget bench.\npub fn widget_{i}_refresh(x: u32) -> u32 {{\n    x + {i}\n}}\n"
        );
        fs::write(dir.path().join(format!("src/widget{i}.rs")), src).unwrap();
    }

    let mut engine = Engine::open(dir.path(), CodeRagConfig::default()).unwrap();
    engine.index(IndexOptions::default()).await.unwrap();

    let hits = engine
        .search(
            "widget refresh",
            SearchOptions {
                top_k: Some(4),
                max_per_file: Some(1),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(hits.len() <= 4);
    let mut paths = std::collections::HashSet::new();
    for hit in &hits {
        assert!(
            paths.insert(hit.chunk.path.clone()),
            "duplicate file in results"
        );
    }
}

#[tokio::test]
async fn indexes_hierarchical_parent_rollups() {
    let (dir, config) = setup_project();
    let mut engine = Engine::open(dir.path(), config).unwrap();
    engine.index(IndexOptions::default()).await.unwrap();

    let root = engine
        .file_outline("src/http.rs")
        .unwrap()
        .expect("http.rs outline");
    assert!(root.rollup.contains("HttpRetryPolicy"));
    let implementation = root
        .children
        .iter()
        .find(|node| node.kind == "impl_item")
        .expect("impl node");
    assert!(implementation.rollup.contains("backoff_delay"));
    assert!(implementation.rollup.contains("pub fn backoff_delay"));

    let hits = engine
        .search("http retry backoff delay", SearchOptions::default())
        .await
        .unwrap();
    assert!(
        hits.iter().any(|hit| hit
            .rollup
            .as_deref()
            .is_some_and(|rollup| rollup.contains("backoff_delay"))),
        "expected at least one hit hydrated with a hierarchical rollup"
    );
}

#[tokio::test]
async fn v1_index_migrates_and_backfills_without_reembedding() {
    let (dir, config) = setup_project();
    {
        let mut engine = Engine::open(dir.path(), config.clone()).unwrap();
        engine.index(IndexOptions::default()).await.unwrap();
    }

    // Simulate an index created before outline nodes existed.
    let conn = rusqlite::Connection::open(dir.path().join(".coderag/index.db")).unwrap();
    conn.execute("DROP TABLE outline_nodes", []).unwrap();
    conn.execute(
        "UPDATE meta SET value = '1' WHERE key = 'format_version'",
        [],
    )
    .unwrap();
    drop(conn);

    let mut engine = Engine::open(dir.path(), config).unwrap();
    let report = engine.index(IndexOptions::default()).await.unwrap();
    assert_eq!(report.files_unchanged, 2);
    assert_eq!(report.outlines_backfilled, 2);
    assert!(engine.file_outline("src/http.rs").unwrap().is_some());
    let hits = engine
        .search("http retry backoff delay", SearchOptions::default())
        .await
        .unwrap();
    assert_eq!(hits[0].chunk.path, "src/http.rs");
    let conn = rusqlite::Connection::open(dir.path().join(".coderag/index.db")).unwrap();
    let version: String = conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'format_version'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(version, "2");
}

#[tokio::test]
async fn unsupported_future_format_fails_at_open() {
    let (dir, config) = setup_project();
    {
        let mut engine = Engine::open(dir.path(), config.clone()).unwrap();
        engine.index(IndexOptions::default()).await.unwrap();
    }
    let conn = rusqlite::Connection::open(dir.path().join(".coderag/index.db")).unwrap();
    conn.execute(
        "UPDATE meta SET value = '99' WHERE key = 'format_version'",
        [],
    )
    .unwrap();
    drop(conn);

    let err = match Engine::open(dir.path(), config) {
        Err(err) => err,
        Ok(_) => panic!("expected future format version to fail"),
    };
    assert!(
        err.to_string()
            .contains("unsupported index format version 99"),
        "{err}"
    );
}

#[tokio::test]
async fn openai_provider_without_key_fails_clearly() {
    // Ensure the var is not set for this test process.
    std::env::remove_var("OPENAI_API_KEY");
    let mut config = CodeRagConfig::default();
    config.embedding.provider = ProviderKind::OpenAi;
    let dir = TempDir::new().unwrap();
    let err = match Engine::open(Path::new(dir.path()), config) {
        Err(e) => e,
        Ok(_) => panic!("expected open without OPENAI_API_KEY to fail"),
    };
    let msg = err.to_string();
    assert!(msg.contains("OPENAI_API_KEY"), "{msg}");
}
