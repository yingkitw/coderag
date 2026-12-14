//! Chunking-strategy comparison: the master-hypothesis experiment.
//!
//! Run with `cargo run --release -p coderag --example bench_chunking`.
//!
//! Indexes the golden corpus twice — once with syntax-aligned chunking
//! (the production default) and once with naive fixed line windows under
//! the *same* byte budget, embedder, and scoring — then evaluates the
//! same golden queries against both. Everything is held constant except
//! how chunk boundaries respect the syntax tree, so any quality delta is
//! attributable to structure fidelity alone.
//!
//! Metrics:
//! - path-level hits@1/@3 and MRR (correct file retrieved)
//! - definition localization: rank of the first hit whose content
//!   contains the expected symbol's name — the line-window analogue of
//!   symbol-level retrieval, measurable uniformly across both strategies.

use coderag::chunking::ChunkStrategy;
use coderag::config::CodeRagConfig;
use coderag::engine::{Engine, IndexOptions, SearchOptions};
use coderag::error::Result;
use tempfile::TempDir;

#[path = "../tests/retrieval_fixtures/corpus.rs"]
mod corpus;
#[path = "../tests/retrieval_fixtures/goldens.rs"]
mod goldens;

#[allow(clippy::type_complexity)]
async fn evaluate(
    dir: &std::path::Path,
    strategy: ChunkStrategy,
) -> Result<(usize, usize, f64, usize, usize, f64, usize, f64)> {
    let mut config = CodeRagConfig::default();
    config.index.chunker = strategy;
    let mut engine = Engine::open(dir, config)?;
    engine.index(IndexOptions::default()).await?;

    let opts = SearchOptions {
        top_k: Some(10),
        min_score: Some(0.0),
        ..Default::default()
    };
    let (mut hits1, mut hits3, mut total) = (0usize, 0usize, 0usize);
    let mut rr_sum = 0.0f64;
    let (mut def1, mut def3, mut def_total) = (0usize, 0usize, 0usize);
    let mut def_rr_sum = 0.0f64;
    let mut correct_bytes = 0.0f64;

    for golden in goldens::goldens() {
        total += 1;
        let hits = engine.search(golden.query, opts.clone()).await?;
        let rank = hits
            .iter()
            .position(|h| h.chunk.path == golden.expect_path)
            .map(|p| p + 1);
        if let Some(rank) = rank {
            rr_sum += 1.0 / rank as f64;
            if rank <= 3 {
                hits3 += 1;
            }
            if rank == 1 {
                hits1 += 1;
            }
        }
        if let Some(symbol) = golden.expect_symbol {
            def_total += 1;
            let drank = hits
                .iter()
                .position(|h| h.chunk.content.contains(symbol))
                .map(|p| p + 1);
            if let Some(drank) = drank {
                def_rr_sum += 1.0 / drank as f64;
                // Precision economics: what the consumer actually pays for
                // the correct answer — bytes of the first hit containing it.
                correct_bytes += hits[drank - 1].chunk.content.len() as f64;
                if drank <= 3 {
                    def3 += 1;
                }
                if drank == 1 {
                    def1 += 1;
                }
            }
        }
    }
    Ok((
        hits1,
        hits3,
        rr_sum / total.max(1) as f64,
        def1,
        def3,
        def_rr_sum / def_total.max(1) as f64,
        def_total,
        correct_bytes / def_total.max(1) as f64,
    ))
}

#[tokio::main]
async fn main() -> Result<()> {
    let total = goldens::goldens().len();
    println!(
        "{:<22} {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8} {:>8}",
        "chunking", "hits@1", "hits@3", "MRR", "def@1", "def@3", "def-MRR", "bytes/hit"
    );
    for (name, strategy) in [
        ("syntax (production)", ChunkStrategy::Syntax),
        ("lines (naive)", ChunkStrategy::Lines),
    ] {
        let dir = TempDir::new()?;
        corpus::write(dir.path());
        let (h1, h3, mrr, d1, d3, dmrr, dtotal, bytes) = evaluate(dir.path(), strategy).await?;
        println!(
            "{:<22} {:>5}/{} {:>5}/{} {:>8.3} | {:>5}/{} {:>5}/{} {:>8.3} {:>8.0}",
            name, h1, total, h3, total, mrr, d1, dtotal, d3, dtotal, dmrr, bytes
        );
    }
    println!("\npath-level: correct file in top-k. def-level: first hit containing the target definition.");
    println!("same embedder, scoring, byte budget — only chunk-boundary alignment differs.");
    Ok(())
}
