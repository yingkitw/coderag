//! SQLite schema migration runner.
//!
//! The baseline schema is format v1. Every database — new or existing — is
//! brought from its recorded `meta.format_version` to the current version by
//! running the ordered migration chain. Migrations must be additive or
//! lossless; destructive embedding changes still belong behind the embedding
//! signature/rebuild guard.

use rusqlite::{params, Connection, OptionalExtension};

use crate::error::{Error, Result};

/// Current on-disk index format version.
pub(crate) const INDEX_FORMAT_VERSION: &str = "2";

type ApplyMigration = fn(&Connection) -> Result<()>;

/// One lossless schema upgrade step.
struct Migration {
    /// Version this migration starts from.
    from_version: &'static str,
    /// Version this migration produces.
    to_version: &'static str,
    /// Short human-readable description for errors and debugging.
    description: &'static str,
    /// Schema transformation. It must be safe to run inside one transaction
    /// with the format-version update.
    apply: ApplyMigration,
}

const META_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS meta(
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);";

const BASELINE_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS files(
    path       TEXT PRIMARY KEY,
    hash       BLOB NOT NULL,
    size       INTEGER NOT NULL,
    chunks     INTEGER NOT NULL,
    indexed_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks(
    id        BLOB PRIMARY KEY,
    path      TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    language  TEXT NOT NULL,
    symbol    TEXT,
    kind      TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line  INTEGER NOT NULL,
    content   TEXT NOT NULL,
    context   TEXT NOT NULL DEFAULT '',
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chunks_path ON chunks(path);";

const OUTLINE_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS outline_nodes(
    id          TEXT PRIMARY KEY,
    path        TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    parent_id   TEXT,
    symbol_path TEXT NOT NULL,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    start_line  INTEGER NOT NULL,
    end_line    INTEGER NOT NULL,
    depth       INTEGER NOT NULL,
    ordinal     INTEGER NOT NULL,
    summary     TEXT NOT NULL,
    rollup      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_outline_nodes_path ON outline_nodes(path);
CREATE INDEX IF NOT EXISTS ix_outline_nodes_parent ON outline_nodes(parent_id);";

fn migrate_v1_to_v2(conn: &Connection) -> Result<()> {
    conn.execute_batch(OUTLINE_SCHEMA)?;
    Ok(())
}

/// Ordered production migration chain.
const MIGRATIONS: &[Migration] = &[Migration {
    from_version: "1",
    to_version: "2",
    description: "add hierarchical outline nodes",
    apply: migrate_v1_to_v2,
}];

/// Creates the v1 baseline objects missing from a new database, then runs
/// all migrations needed to reach [`INDEX_FORMAT_VERSION`].
pub(crate) fn ensure_schema(conn: &mut Connection) -> Result<()> {
    conn.execute_batch(META_SCHEMA)?;
    if let Some(current) = meta_value(conn, "format_version")? {
        migrate(conn, &current, INDEX_FORMAT_VERSION, MIGRATIONS)?;
        return Ok(());
    }

    conn.execute_batch(BASELINE_SCHEMA)?;
    migrate(conn, "1", INDEX_FORMAT_VERSION, MIGRATIONS)?;
    Ok(())
}

/// Runs the migration chain from `current` to `target`, updating
/// `meta.format_version` in the same transaction as the schema changes.
fn migrate(
    conn: &mut Connection,
    current: &str,
    target: &str,
    migrations: &[Migration],
) -> Result<()> {
    if current == target {
        return Ok(());
    }

    let tx = conn.transaction()?;
    let mut version = current.to_string();
    let mut applied = 0usize;

    while version != target {
        if applied > migrations.len() {
            return Err(Error::Config(format!(
                "migration chain from index format {current} to {target} contains a cycle"
            )));
        }
        let Some(step) = migrations
            .iter()
            .find(|migration| migration.from_version == version)
        else {
            return Err(Error::Config(format!(
                "unsupported index format version {version}; no migration path to {target}"
            )));
        };
        (step.apply)(&tx).map_err(|err| {
            Error::Config(format!(
                "index migration {}→{} ({}) failed: {err}",
                step.from_version, step.to_version, step.description
            ))
        })?;
        version = step.to_version.to_string();
        applied += 1;
        set_format_version(&tx, &version)?;
    }

    tx.commit()?;
    Ok(())
}

fn meta_value(conn: &Connection, key: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row(
            "SELECT value FROM meta WHERE key = ?1",
            params![key],
            |row| row.get::<_, String>(0),
        )
        .optional()?)
}

fn set_format_version(conn: &Connection, version: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO meta(key, value) VALUES ('format_version', ?1)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        params![version],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn migration_adds_file_weight(conn: &Connection) -> Result<()> {
        conn.execute_batch(
            "ALTER TABLE files ADD COLUMN weight REAL NOT NULL DEFAULT 0.0;
             CREATE INDEX IF NOT EXISTS ix_files_weight ON files(weight);",
        )?;
        Ok(())
    }

    fn failing_migration(conn: &Connection) -> Result<()> {
        conn.execute("CREATE TABLE rollback_probe(id INTEGER)", [])?;
        Err(Error::Config("intentional migration failure".into()))
    }

    #[test]
    fn fresh_databases_reach_the_latest_format() {
        let mut conn = Connection::open_in_memory().unwrap();
        ensure_schema(&mut conn).unwrap();
        assert_eq!(
            meta_value(&conn, "format_version").unwrap().as_deref(),
            Some(INDEX_FORMAT_VERSION)
        );
        conn.query_row("SELECT COUNT(*) FROM outline_nodes", [], |row| {
            row.get::<_, i64>(0)
        })
        .unwrap();
    }

    #[test]
    fn runner_applies_sequential_additive_migrations() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(META_SCHEMA).unwrap();
        conn.execute_batch(BASELINE_SCHEMA).unwrap();
        conn.execute(
            "INSERT INTO files(path, hash, size, chunks, indexed_at)
             VALUES ('a.rs', x'01', 10, 1, 123)",
            [],
        )
        .unwrap();
        set_format_version(&conn, "1").unwrap();

        let migrations = [
            Migration {
                from_version: "1",
                to_version: "2",
                description: "test outline step",
                apply: migrate_v1_to_v2,
            },
            Migration {
                from_version: "2",
                to_version: "3",
                description: "test indexed column step",
                apply: migration_adds_file_weight,
            },
        ];

        migrate(&mut conn, "1", "3", &migrations).unwrap();
        assert_eq!(
            meta_value(&conn, "format_version").unwrap().as_deref(),
            Some("3")
        );
        let indexed_at: i64 = conn
            .query_row(
                "SELECT indexed_at FROM files WHERE path = 'a.rs'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(indexed_at, 123);
        let weight: f64 = conn
            .query_row("SELECT weight FROM files WHERE path = 'a.rs'", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(weight, 0.0);
        let weight_indexes: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'index' AND name = 'ix_files_weight'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(weight_indexes, 1);
        conn.query_row("SELECT COUNT(*) FROM outline_nodes", [], |row| {
            row.get::<_, i64>(0)
        })
        .unwrap();
    }

    #[test]
    fn failed_migrations_roll_back_schema_and_version() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(META_SCHEMA).unwrap();
        conn.execute_batch(BASELINE_SCHEMA).unwrap();
        set_format_version(&conn, "1").unwrap();
        let migrations = [Migration {
            from_version: "1",
            to_version: "2",
            description: "failing test step",
            apply: failing_migration,
        }];

        let err = migrate(&mut conn, "1", "2", &migrations).unwrap_err();
        assert!(err.to_string().contains("failing test step"), "{err}");
        assert_eq!(
            meta_value(&conn, "format_version").unwrap().as_deref(),
            Some("1")
        );
        let probe_tables: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'rollback_probe'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(probe_tables, 0);
    }

    #[test]
    fn cyclic_migration_chains_fail_instead_of_looping() {
        fn cyclic_migration(_conn: &Connection) -> Result<()> {
            Ok(())
        }

        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(META_SCHEMA).unwrap();
        conn.execute_batch(BASELINE_SCHEMA).unwrap();
        let migrations = [Migration {
            from_version: "1",
            to_version: "1",
            description: "cyclic test step",
            apply: cyclic_migration,
        }];
        let err = migrate(&mut conn, "1", "2", &migrations).unwrap_err();
        assert!(err.to_string().contains("contains a cycle"), "{err}");
    }

    #[test]
    fn unknown_versions_fail_before_changing_schema() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(META_SCHEMA).unwrap();
        conn.execute_batch(BASELINE_SCHEMA).unwrap();
        let err = migrate(&mut conn, "99", INDEX_FORMAT_VERSION, MIGRATIONS).unwrap_err();
        assert!(err.to_string().contains("no migration path"), "{err}");
    }

    #[test]
    fn unsupported_future_databases_are_not_mutated() {
        let mut conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(META_SCHEMA).unwrap();
        set_format_version(&conn, "99").unwrap();

        let err = ensure_schema(&mut conn).unwrap_err();
        assert!(err.to_string().contains("no migration path"), "{err}");
        assert_eq!(
            meta_value(&conn, "format_version").unwrap().as_deref(),
            Some("99")
        );
        let baseline_tables: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name IN ('files', 'chunks')",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(baseline_tables, 0);
    }
}
