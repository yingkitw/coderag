//! Hermetic end-to-end tests for the `coderag` binary.

use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;
use tempfile::TempDir;

const LIB_RS: &str = r#"/// Computes the n-th Fibonacci number iteratively.
pub fn fibonacci(n: u64) -> u64 {
    let mut a = 0u64;
    let mut b = 1u64;
    let mut i = 0u64;
    while i < n {
        let next = a + b;
        a = b;
        b = next;
        i += 1;
    }
    a
}
"#;

fn coderag(project: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_coderag"))
        .arg("--project")
        .arg(project)
        .args(args)
        .env_remove("OPENAI_API_KEY")
        .env_remove("OPENAI_BASE_URL")
        .output()
        .unwrap()
}

fn stdout_success(output: &Output) -> String {
    assert!(
        output.status.success(),
        "command failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn stderr_failure(output: &Output) -> String {
    assert!(
        !output.status.success(),
        "command unexpectedly succeeded\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stderr.clone()).unwrap()
}

fn project_with_rust_file() -> TempDir {
    let dir = TempDir::new().unwrap();
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("src/lib.rs"), LIB_RS).unwrap();
    dir
}

fn init_and_index(project: &Path) {
    let output = coderag(project, &["init", "--dimensions", "32"]);
    assert!(stdout_success(&output).contains("initialized"));
    let output = coderag(project, &["index", "--json"]);
    let stdout = stdout_success(&output);
    let report: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(report["files_new"], 1);
    assert!(report["chunks_embedded"].as_u64().unwrap() > 0);
}

#[test]
fn cli_round_trip_covers_data_commands() {
    let dir = project_with_rust_file();
    init_and_index(dir.path());

    let output = coderag(dir.path(), &["search", "fibonacci sequence", "--json"]);
    let stdout = stdout_success(&output);
    let hits: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(hits[0]["chunk"]["path"], "src/lib.rs");
    assert_eq!(hits[0]["chunk"]["symbol"], "fibonacci");

    let output = coderag(
        dir.path(),
        &[
            "search",
            "fibonacci sequence",
            "--full",
            "--no-ann",
            "--symbols-only",
            "--lang",
            "rust",
            "--path",
            "src/**/*.rs",
            "-k",
            "3",
            "--max-per-file",
            "2",
            "--min-score",
            "0",
        ],
    );
    let stdout = stdout_success(&output);
    assert!(stdout.contains("fibonacci"), "{stdout}");
    assert!(stdout.contains("outline:"), "{stdout}");
    assert!(stdout.contains("b = next;"), "{stdout}");

    let output = coderag(dir.path(), &["outline", "src/lib.rs", "--json"]);
    let stdout = stdout_success(&output);
    let outline: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(outline["kind"], "file");
    assert!(outline["children"]
        .as_array()
        .unwrap()
        .iter()
        .any(|node| node["name"] == "fibonacci"));

    let absolute = dir.path().join("src/lib.rs");
    let output = coderag(dir.path(), &["outline", absolute.to_str().unwrap()]);
    let stdout = stdout_success(&output);
    assert!(stdout.contains("fibonacci"), "{stdout}");

    let project_name = dir.path().file_name().unwrap();
    let noncanonical = dir.path().join("..").join(project_name).join("src/lib.rs");
    let output = coderag(dir.path(), &["outline", noncanonical.to_str().unwrap()]);
    let stdout = stdout_success(&output);
    assert!(stdout.contains("fibonacci"), "{stdout}");

    let output = coderag(dir.path(), &["status", "--json"]);
    let stdout = stdout_success(&output);
    let status: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(status["files"], 1);
    assert!(status["chunks"].as_u64().unwrap() > 0);

    let output = coderag(dir.path(), &["status"]);
    assert!(stdout_success(&output).contains("embedding :"));

    let output = coderag(dir.path(), &["config", "--json"]);
    let stdout = stdout_success(&output);
    let config: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(config["embedding"]["dimensions"], 32);

    let output = coderag(dir.path(), &["config"]);
    assert!(stdout_success(&output).contains("[embedding]"));

    let output = coderag(dir.path(), &["languages"]);
    let stdout = stdout_success(&output);
    for language in [
        "rust", "ruby", "csharp", "php", "kotlin", "zig", "swift", "lua",
    ] {
        assert!(stdout.contains(language), "missing {language}: {stdout}");
    }

    let output = coderag(dir.path(), &["index"]);
    let stdout = stdout_success(&output);
    assert!(stdout.contains("0 new"), "{stdout}");
    assert!(stdout.contains("1 unchanged"), "{stdout}");
}

#[test]
fn language_features_forward_to_library() {
    let cli_manifest: toml::Value = toml::from_str(include_str!("../Cargo.toml")).unwrap();
    let features = cli_manifest["features"].as_table().unwrap();
    let library_manifest: toml::Value =
        toml::from_str(include_str!("../../coderag/Cargo.toml")).unwrap();
    let mut languages: Vec<&str> = library_manifest["features"]
        .as_table()
        .unwrap()
        .keys()
        .filter_map(|feature| feature.strip_prefix("lang-"))
        .collect();
    languages.sort_unstable();
    assert!(!languages.is_empty());

    for language in languages {
        let feature = format!("lang-{language}");
        let forwarded = format!("coderag/lang-{language}");
        assert!(
            features[feature.as_str()]
                .as_array()
                .is_some_and(|deps| deps.iter().any(|dep| dep.as_str() == Some(&forwarded))),
            "missing feature forwarding for {feature}"
        );
        assert!(
            features["default"]
                .as_array()
                .is_some_and(|deps| deps.iter().any(|dep| dep.as_str() == Some(&feature))),
            "default CLI build missing {feature}"
        );
    }

    let workspace: toml::Value = toml::from_str(include_str!("../../../Cargo.toml")).unwrap();
    assert_eq!(
        workspace["workspace"]["dependencies"]["coderag"]["default-features"].as_bool(),
        Some(false),
        "CLI must inherit the library with default grammars disabled"
    );
}

#[test]
fn init_requires_force_and_openai_needs_a_key() {
    let dir = project_with_rust_file();
    let output = coderag(dir.path(), &["init"]);
    stdout_success(&output);

    let output = coderag(dir.path(), &["init"]);
    let stderr = stderr_failure(&output);
    assert!(stderr.contains("use --force"), "{stderr}");

    let output = coderag(dir.path(), &["init", "--force", "--model", "local-test"]);
    assert!(stdout_success(&output).contains("local-test"));

    let output = coderag(dir.path(), &["init", "--force", "--provider", "openai"]);
    let stderr = stderr_failure(&output);
    assert!(stderr.contains("OPENAI_API_KEY"), "{stderr}");
}

#[test]
fn uninitialized_and_invalid_commands_fail_cleanly() {
    let dir = project_with_rust_file();

    let output = coderag(dir.path(), &["search", "fibonacci"]);
    assert!(stderr_failure(&output).contains("run `coderag init` first"));

    let output = coderag(dir.path(), &["status"]);
    assert!(stderr_failure(&output).contains("run `coderag init` first"));

    init_and_index(dir.path());

    let output = coderag(dir.path(), &["outline", "src/missing.rs"]);
    assert!(stderr_failure(&output).contains("no indexed outline"));

    let output = coderag(dir.path(), &["search", "fibonacci", "--path", "["]);
    assert!(stderr_failure(&output).contains("invalid path glob"));

    let missing = dir.path().join("missing");
    let output = coderag(&missing, &["status"]);
    assert!(stderr_failure(&output).contains("project dir"));
}
