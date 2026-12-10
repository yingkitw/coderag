//! Repeatable search-latency harness on a pinned synthetic corpus.
//!
//! Run with `cargo run --release -p coderag --example bench_search`. This is
//! deliberately dependency-free: it is a regression signal for relative
//! before/after measurements, not a statistically rigorous criterion suite.

use std::hint::black_box;
use std::time::Instant;

use coderag::config::CodeRagConfig;
use coderag::engine::{Engine, IndexOptions, SearchOptions};
use coderag::error::Result;
use coderag::store::SqliteStore;
use coderag::tokens;
use tempfile::TempDir;

const FILES: usize = 180;
const FUNCTIONS_PER_FILE: usize = 6;
const QUERIES_PER_KIND: usize = 4;
const ITERATIONS: usize = 50;

fn write_corpus(root: &std::path::Path) -> Result<()> {
    std::fs::create_dir_all(root.join("src"))?;
    for file in 0..FILES {
        let mut source = String::new();
        for function in 0..FUNCTIONS_PER_FILE {
            source.push_str(&format!(
                "pub fn alpha_{file}_{function}(input: u64) -> u64 {{\n    let parse = input + {file};\n    let cache = parse ^ {function};\n    cache.rotate_left((input % 17) as u32)\n}}\n\n"
            ));
        }
        std::fs::write(root.join("src").join(format!("module{file:03}.rs")), source)?;
    }
    Ok(())
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn measure_ms<T, F>(iterations: usize, mut operation: F) -> f64
where
    F: FnMut() -> Result<T>,
{
    for _ in 0..3 {
        black_box(operation().expect("benchmark measurement failed"));
    }
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let started = Instant::now();
        black_box(operation().expect("benchmark measurement failed"));
        samples.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    median(&mut samples)
}

async fn median_search_ms(
    engine: &Engine,
    queries: &[String],
    options: SearchOptions,
    iterations: usize,
) -> Result<f64> {
    for query in queries {
        black_box(engine.search(query, options.clone()).await?);
    }
    let mut samples = Vec::with_capacity(iterations * queries.len());
    for _ in 0..iterations {
        for query in queries {
            let started = Instant::now();
            let hits = engine.search(query, options.clone()).await?;
            black_box(hits.len());
            samples.push(started.elapsed().as_secs_f64() * 1000.0);
        }
    }
    Ok(median(&mut samples))
}

#[tokio::main]
async fn main() -> Result<()> {
    let dir = TempDir::new()?;
    write_corpus(dir.path())?;
    let config = CodeRagConfig::default();
    let dimensions = config.embedding.dimensions;
    let mut engine = Engine::open(dir.path(), config)?;
    let index_started = Instant::now();
    let report = engine.index(IndexOptions::default()).await?;
    let index_ms = index_started.elapsed().as_secs_f64() * 1000.0;

    let rare_queries: Vec<String> = (0..QUERIES_PER_KIND)
        .map(|index| {
            let file = index * 37;
            format!("pub fn alpha_{file}_3 parse cache")
        })
        .collect();
    let common_queries: Vec<String> = (0..QUERIES_PER_KIND)
        .map(|index| format!("pub fn parse cache rotate input {index}"))
        .collect();

    let store = SqliteStore::open(&dir.path().join(".coderag").join("index.db"))?;
    let record_load_ms = measure_ms(ITERATIONS, || store.all_records(dimensions));
    let lexical_scan_ms = measure_ms(ITERATIONS, || store.lexical_document_texts());
    let corpus_texts = store.lexical_document_texts()?;
    let df_probe_query = rare_queries[0].clone();
    let serial_rare_df_ms = measure_ms(ITERATIONS, || {
        let query_tokens = tokens::unique_tokens(&df_probe_query);
        let mut document_frequency = std::collections::HashMap::<String, usize>::new();
        for text in &corpus_texts {
            let doc_tokens = tokens::unique_tokens(text);
            for token in &query_tokens {
                if doc_tokens.contains(token) {
                    *document_frequency.entry(token.clone()).or_insert(0) += 1;
                }
            }
        }
        Ok(document_frequency)
    });

    let exact_ms = median_search_ms(
        &engine,
        &rare_queries,
        SearchOptions {
            top_k: Some(10),
            ..Default::default()
        },
        ITERATIONS,
    )
    .await?;
    let exact_common_ms = median_search_ms(
        &engine,
        &common_queries,
        SearchOptions {
            top_k: Some(10),
            ..Default::default()
        },
        ITERATIONS,
    )
    .await?;
    let filtered_ms = median_search_ms(
        &engine,
        &rare_queries,
        SearchOptions {
            top_k: Some(10),
            language: Some("rust".into()),
            ..Default::default()
        },
        ITERATIONS,
    )
    .await?;

    println!(
        "pinned corpus: {FILES} files, {} chunks",
        report.chunks_indexed
    );
    println!("index_ms={index_ms:.3}");
    println!("record_load_median_ms={record_load_ms:.3}");
    println!("lexical_scan_median_ms={lexical_scan_ms:.3}");
    println!("serial_rare_df_median_ms={serial_rare_df_ms:.3}");
    println!("exact_rare_median_ms={exact_ms:.3}");
    println!("exact_common_median_ms={exact_common_ms:.3}");
    println!("filtered_rare_median_ms={filtered_ms:.3}");
    println!("queries_per_kind={QUERIES_PER_KIND} iterations={ITERATIONS}");
    Ok(())
}
