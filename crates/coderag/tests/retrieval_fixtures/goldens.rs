//! Golden query expectations, shared between the regression test
//! (`main.rs`) and the quality-measurement example
//! (`examples/bench_quality.rs`). The assertions live in the test; the
//! example turns the same expectations into recall/MRR metrics.

/// One golden expectation.
#[allow(dead_code)] // fields are shared infrastructure: the test uses all of them, examples a subset
pub struct Golden {
    pub query: &'static str,
    pub expect_path: &'static str,
    /// Symbol that must appear on the top-1 hit (strict mode only).
    pub expect_symbol: Option<&'static str>,
    /// Strict: expected path at rank 1. Loose: within the top 3.
    pub strict: bool,
}

pub fn goldens() -> Vec<Golden> {
    use Golden as G;
    vec![
        // --- strict: distinctive vocabulary, stable top-1 -------------------
        G {
            query: "http retry exponential backoff delay",
            expect_path: "src/retry.rs",
            expect_symbol: Some("compute_backoff_delay"),
            strict: true,
        },
        G {
            query: "binary search tree insert node",
            expect_path: "src/btree.rs",
            expect_symbol: Some("binary_search_tree_insert"),
            strict: true,
        },
        G {
            query: "inorder traversal collect sorted values",
            expect_path: "src/btree.rs",
            expect_symbol: Some("inorder_traversal"),
            strict: true,
        },
        G {
            query: "parse toml configuration file",
            expect_path: "src/config_loader.rs",
            expect_symbol: Some("parse_toml_config"),
            strict: true,
        },
        G {
            query: "event bus subscribe publish listeners",
            expect_path: "src/event_bus.rs",
            expect_symbol: Some("EventBus"),
            strict: true,
        },
        G {
            query: "median absolute deviation outliers",
            expect_path: "scripts/stats.py",
            expect_symbol: Some("median_absolute_deviation"),
            strict: true,
        },
        G {
            query: "polygon area vertices",
            expect_path: "src/geometry.rs",
            expect_symbol: Some("polygon_area"),
            strict: true,
        },
        G {
            query: "reconcile invoice total cents ledger adjustments",
            expect_path: "billing/reconcile.rb",
            expect_symbol: Some("reconcile_invoice_total_cents"),
            strict: true,
        },
        G {
            query: "cache warmer prewarm catalog entries cold reads",
            expect_path: "cache/CacheWarmer.cs",
            expect_symbol: Some("CacheWarmer"),
            strict: true,
        },
        G {
            query: "render product feed merchandising stock labels",
            expect_path: "catalog/ProductFeed.php",
            expect_symbol: Some("render_product_feed"),
            strict: true,
        },
        G {
            query: "sample telemetry batch duplicate heartbeat latency",
            expect_path: "telemetry/TelemetrySampler.kt",
            expect_symbol: Some("sampleTelemetryBatch"),
            strict: true,
        },
        G {
            query: "advance ring buffer cursor slots capacity",
            expect_path: "memory/ring_buffer.zig",
            expect_symbol: Some("advanceRingBufferCursor"),
            strict: true,
        },
        G {
            query: "bookmark store archives note reading positions",
            expect_path: "notes/BookmarkStore.swift",
            expect_symbol: Some("BookmarkStore"),
            strict: true,
        },
        G {
            query: "enqueue retry job exponential delay webhook failures",
            expect_path: "jobs/retry_queue.lua",
            expect_symbol: Some("enqueue_retry_job"),
            strict: true,
        },
        G {
            query: "route planner resolve navigation path history state",
            expect_path: "web/router.js",
            expect_symbol: Some("RoutePlanner"),
            strict: true,
        },
        G {
            query: "render chart panel series peak title",
            expect_path: "web/ChartPanel.tsx",
            expect_symbol: Some("renderChartPanel"),
            strict: true,
        },
        G {
            query: "invoice parser settlement rows malformed ledger",
            expect_path: "java/InvoiceParser.java",
            expect_symbol: Some("InvoiceParser"),
            strict: true,
        },
        G {
            query: "count scanner whitespace delimited tokens input",
            expect_path: "c/token_counter.c",
            expect_symbol: Some("count_scanner_tokens"),
            strict: true,
        },
        G {
            query: "compact vector embedding slots tombstoned entries",
            expect_path: "cpp/vector_index.cpp",
            expect_symbol: Some("compact_embedding_slots"),
            strict: true,
        },
        // --- loose: shared vocabulary, top-3 containment -------------------
        G {
            query: "retry policy attempts exhausted give up",
            expect_path: "src/retry.rs",
            expect_symbol: None,
            strict: true,
        },
        G {
            query: "merge default config values missing fields",
            expect_path: "src/config_loader.rs",
            expect_symbol: None,
            strict: false,
        },
        G {
            query: "triangle centroid average of vertices",
            expect_path: "src/geometry.rs",
            expect_symbol: None,
            strict: true,
        },
        G {
            query: "data pipeline transform records stages",
            expect_path: "scripts/pipeline.py",
            expect_symbol: None,
            strict: true,
        },
        G {
            query: "api client fetch json request timeout",
            expect_path: "web/api-client.ts",
            expect_symbol: None,
            strict: true,
        },
        G {
            query: "refresh session token expired renewal",
            expect_path: "web/api-client.ts",
            expect_symbol: None,
            strict: true,
        },
        G {
            query: "process job queue worker loop",
            expect_path: "queue/worker.go",
            expect_symbol: None,
            strict: true,
        },
        G {
            query: "drain pending jobs batch",
            expect_path: "queue/worker.go",
            expect_symbol: None,
            strict: true,
        },
    ]
}
