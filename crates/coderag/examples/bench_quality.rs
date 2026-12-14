//! Retrieval-quality ablation harness on the golden corpus.
//!
//! Run with `cargo run --release -p coderag --example bench_quality`.
//!
//! Indexes the golden retrieval corpus once, then evaluates the same 27
//! golden queries under three scoring configurations by reopening the
//! engine with different `search.lexical_weight` values (a search-time
//! knob; stored embeddings are unchanged):
//!
//! - `vector-only`  (w = 0.0): cosine over hashed-BoW embeddings — every
//!   token weighted uniformly, no IDF channel at all.
//! - `hybrid`       (w = 0.15): the production default.
//! - `lexical-only` (w = 1.0): the IDF-weighted coverage channel alone.
//!
//! Because the offline provider is a *uniformly weighted* bag of hashed
//! tokens, contrasting vector-only against hybrid isolates exactly what
//! the IDF-weighted lexical channel contributes to ranking quality.
//!
//! Metrics per arm: path-level hits@1/@3/@5 and mean reciprocal rank.

use coderag::config::CodeRagConfig;
use coderag::engine::{Engine, IndexOptions, SearchOptions};
use coderag::error::Result;
use tempfile::TempDir;

#[path = "../tests/retrieval_fixtures/corpus.rs"]
mod corpus;
#[path = "../tests/retrieval_fixtures/goldens.rs"]
mod goldens;

struct Arm {
    name: &'static str,
    lexical_weight: f32,
}

#[allow(clippy::type_complexity)]
async fn evaluate(
    dir: &std::path::Path,
    arm: &Arm,
) -> Result<(usize, usize, usize, f64, usize, usize, usize, f64)> {
    let mut config = CodeRagConfig::default();
    config.search.lexical_weight = arm.lexical_weight;
    let engine = Engine::open(dir, config)?;
    let opts = SearchOptions {
        top_k: Some(10),
        min_score: Some(0.0),
        ..Default::default()
    };

    let (mut hits1, mut hits3, mut hits5) = (0usize, 0usize, 0usize);
    let mut reciprocal_rank_sum = 0.0f64;
    let mut total = 0usize;
    // Symbol-level: rank of the correct *symbol chunk*, the discriminating
    // measurement — path-level hits ceiling out on this corpus.
    let (mut sym1, mut sym3, mut sym_total) = (0usize, 0usize, 0usize);
    let mut sym_rr_sum = 0.0f64;
    for golden in goldens::goldens() {
        total += 1;
        let hits = engine.search(golden.query, opts.clone()).await?;
        let rank = hits
            .iter()
            .position(|h| h.chunk.path == golden.expect_path)
            .map(|p| p + 1);
        if let Some(rank) = rank {
            reciprocal_rank_sum += 1.0 / rank as f64;
            if rank <= 5 {
                hits5 += 1;
            }
            if rank <= 3 {
                hits3 += 1;
            }
            if rank == 1 {
                hits1 += 1;
            }
        }
        if let Some(symbol) = golden.expect_symbol {
            sym_total += 1;
            let srank = hits
                .iter()
                .position(|h| h.chunk.symbol.as_deref() == Some(symbol))
                .map(|p| p + 1);
            if let Some(srank) = srank {
                sym_rr_sum += 1.0 / srank as f64;
                if srank <= 3 {
                    sym3 += 1;
                }
                if srank == 1 {
                    sym1 += 1;
                }
            }
        }
    }
    Ok((
        hits1,
        hits3,
        hits5,
        reciprocal_rank_sum / total.max(1) as f64,
        sym1,
        sym3,
        sym_total,
        sym_rr_sum / sym_total.max(1) as f64,
    ))
}

#[tokio::main]
async fn main() -> Result<()> {
    let dir = TempDir::new()?;
    corpus::write(dir.path());

    // Index once with the default config; scoring weights are search-time.
    let mut engine = Engine::open(dir.path(), CodeRagConfig::default())?;
    let report = engine.index(IndexOptions::default()).await?;
    println!(
        "indexed: {} files seen, {} chunks embedded\n",
        report.files_seen, report.chunks_embedded
    );
    drop(engine);

    let arms = [
        Arm {
            name: "vector-only  (w=0.00)",
            lexical_weight: 0.0,
        },
        Arm {
            name: "hybrid       (w=0.15)",
            lexical_weight: 0.15,
        },
        Arm {
            name: "lexical-only (w=1.00)",
            lexical_weight: 1.0,
        },
    ];

    let total = goldens::goldens().len();
    println!("path-level (correct file anywhere in the file's chunks):");
    println!(
        "{:<24} {:>8} {:>8} {:>8} {:>8}",
        "scoring arm", "hits@1", "hits@3", "hits@5", "MRR"
    );
    let mut rows = Vec::new();
    for arm in &arms {
        let r = evaluate(dir.path(), arm).await?;
        println!(
            "{:<24} {:>5}/{} {:>5}/{} {:>5}/{} {:>8.3}",
            arm.name, r.0, total, r.1, total, r.2, total, r.3
        );
        rows.push((arm.name, r));
    }
    println!("\nsymbol-level (correct symbol chunk — the discriminating measurement):");
    println!(
        "{:<24} {:>8} {:>8} {:>8}",
        "scoring arm", "hits@1", "hits@3", "MRR"
    );
    for (name, r) in &rows {
        println!(
            "{:<24} {:>5}/{} {:>5}/{} {:>8.3}",
            name, r.4, r.6, r.5, r.6, r.7
        );
    }
    println!("\ngolden queries evaluated: {total}");
    Ok(())
}
