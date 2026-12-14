//! Scaling harness: search and indexing latency across corpus sizes.
//!
//! Run with `cargo run --release -p coderag --example bench_scaling`.
//!
//! Generates synthetic Rust corpora of geometrically increasing size
//! (540..8,640 chunks) with the same shape as `bench_search`, measures
//! cold indexing wall time and median exact-search latency at each size,
//! and reports the observed scaling ratios so linearity is *measured*
//! rather than asserted.

use std::hint::black_box;
use std::time::Instant;

use coderag::config::CodeRagConfig;
use coderag::engine::{Engine, IndexOptions, SearchOptions};
use coderag::error::Result;
use tempfile::TempDir;

const FUNCTIONS_PER_FILE: usize = 6;
const QUERIES: usize = 4;
const ITERATIONS: usize = 100;

fn write_corpus(root: &std::path::Path, files: usize) -> Result<()> {
    std::fs::create_dir_all(root.join("src"))?;
    for file in 0..files {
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

async fn measure_size(files: usize) -> Result<(usize, f64, f64)> {
    let dir = TempDir::new()?;
    write_corpus(dir.path(), files)?;

    let index_started = Instant::now();
    let mut engine = Engine::open(dir.path(), CodeRagConfig::default())?;
    let report = engine.index(IndexOptions::default()).await?;
    let index_ms = index_started.elapsed().as_secs_f64() * 1000.0;

    let opts = SearchOptions {
        top_k: Some(5),
        ..Default::default()
    };
    // Distinct rare-token queries so each measurement hits real work.
    let queries: Vec<String> = (0..QUERIES)
        .map(|i| format!("alpha_{}_{} parse cache", files / 2, i))
        .collect();

    // Warmup, then timed iterations rotating over the queries.
    for query in &queries {
        black_box(engine.search(query, opts.clone()).await?);
    }
    let mut samples = Vec::with_capacity(ITERATIONS);
    for iteration in 0..ITERATIONS {
        let query = &queries[iteration % queries.len()];
        let started = Instant::now();
        black_box(engine.search(query, opts.clone()).await?);
        samples.push(started.elapsed().as_secs_f64() * 1000.0);
    }

    Ok((report.chunks_embedded, index_ms, median(&mut samples)))
}

#[tokio::main]
async fn main() -> Result<()> {
    println!(
        "{:>8} {:>8} {:>12} {:>12} {:>14} {:>12}",
        "files", "chunks", "index_ms", "search_ms", "ms/1k_chunks", "size_ratio"
    );
    let mut previous: Option<(usize, f64)> = None;
    for files in [90usize, 180, 360, 720, 1440] {
        let (chunks, index_ms, search_ms) = measure_size(files).await?;
        let per_k = search_ms / (chunks as f64 / 1000.0);
        let ratio = match previous {
            Some((prev_chunks, prev_ms)) => format!(
                "{:.2}x/{:.2}x",
                chunks as f64 / prev_chunks as f64,
                search_ms / prev_ms
            ),
            None => "-".to_string(),
        };
        println!(
            "{:>8} {:>8} {:>12.1} {:>12.3} {:>14.3} {:>12}",
            files, chunks, index_ms, search_ms, per_k, ratio
        );
        previous = Some((chunks, search_ms));
    }
    println!("\nsize_ratio column: chunk-count ratio / search-latency ratio vs previous row.");
    println!("linearity evidence: latency ratio tracks size ratio; ms/1k_chunks stays constant.");
    Ok(())
}
