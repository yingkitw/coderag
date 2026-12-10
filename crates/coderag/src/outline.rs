//! Hierarchical symbol outlines with deterministic summaries.
//!
//! The outline is the structural RAG view of a file: every definition is a
//! node, nested definitions stay nested, and every parent carries a **rollup**
//! made from its own summary plus the one-line summaries of its direct
//! children. Agents can therefore read one level up and learn what the next
//! level down does without opening every source span.

use serde::Serialize;
use tree_sitter::{Node, Parser};

use crate::error::{Error, Result};
use crate::langs::{self, LangDef};

/// One node in a file's symbol tree.
#[derive(Debug, Clone, Serialize)]
pub struct CodeNode {
    /// Deterministic id, stable across line shifts when sibling order is unchanged.
    pub id: String,
    /// Parent node id (`None` only for the file root).
    pub parent_id: Option<String>,
    /// Project-relative file path.
    pub path: String,
    /// Dotted path within the file (`HttpRetryPolicy.backoff_delay`), empty
    /// for the file root.
    pub symbol_path: String,
    /// Best-effort symbol name.
    pub name: String,
    /// Tree-sitter node kind, or `file` for the root.
    pub kind: String,
    /// 1-based inclusive start line.
    pub start_line: u32,
    /// 1-based inclusive end line.
    pub end_line: u32,
    /// Nesting depth; the file root is depth 0.
    pub depth: u32,
    /// Definition ordinal among its siblings.
    pub ordinal: u32,
    /// Deterministic structural summary of this node.
    pub summary: String,
    /// Own summary plus one summary line per direct child.
    pub rollup: String,
    /// Direct children in source order.
    pub children: Vec<CodeNode>,
}

/// A parsed hierarchical outline for one source file.
#[derive(Debug, Clone, Serialize)]
pub struct FileOutline {
    /// Project-relative file path.
    pub path: String,
    /// Language id (`rust`, `python`, ...).
    pub language: String,
    /// Synthetic file-root node; its children are the top-level definitions.
    pub root: CodeNode,
}

/// Parses `src` into a hierarchical, summarized symbol outline.
pub fn parse_file(path: &str, src: &str) -> Result<FileOutline> {
    let lang = langs::by_extension(std::path::Path::new(path))
        .ok_or_else(|| Error::UnsupportedLanguage(std::path::PathBuf::from(path)))?;
    let mut parser = Parser::new();
    parser
        .set_language(&lang.language)
        .map_err(|e| Error::Parse {
            path: path.into(),
            message: e.to_string(),
        })?;
    let tree = parser.parse(src, None).ok_or_else(|| Error::Parse {
        path: path.into(),
        message: "parser returned no tree".to_string(),
    })?;

    let mut builders = Vec::new();
    collect_definitions(tree.root_node(), lang, src, &mut builders);

    let file_name = std::path::Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path)
        .to_string();
    let end_line = src.lines().count().max(1) as u32;
    let root_builder = NodeBuilder {
        name: file_name,
        kind: "file".to_string(),
        signature: String::new(),
        doc: None,
        start_line: 1,
        end_line,
        children: builders,
    };
    let root = finish_node(&root_builder, path, None, "", 0, 0, true);
    Ok(FileOutline {
        path: path.to_string(),
        language: lang.name.to_string(),
        root,
    })
}

struct NodeBuilder {
    name: String,
    kind: String,
    signature: String,
    doc: Option<String>,
    start_line: u32,
    end_line: u32,
    children: Vec<NodeBuilder>,
}

fn collect_definitions(node: Node<'_>, lang: &LangDef, src: &str, out: &mut Vec<NodeBuilder>) {
    let mut cursor = node.walk();
    for child in node.children(&mut cursor) {
        if !child.is_named() {
            continue;
        }
        if lang.is_definition(child.kind()) {
            out.push(definition_builder(child, lang, src));
        } else {
            // Unlike the chunker, the outline looks through every
            // intermediate node. Nested declarations remain children even
            // when a grammar wraps them in blocks, export statements, or
            // other syntax scaffolding.
            collect_definitions(child, lang, src, out);
        }
    }
}

fn definition_builder(node: Node<'_>, lang: &LangDef, src: &str) -> NodeBuilder {
    let mut children = Vec::new();
    collect_definitions(node, lang, src, &mut children);
    NodeBuilder {
        name: langs::symbol_name(node, lang, src).unwrap_or_else(|| "(anonymous)".to_string()),
        kind: node.kind().to_string(),
        signature: signature_of(&src[node.byte_range()]),
        doc: doc_of(node, src),
        start_line: node.start_position().row as u32 + 1,
        end_line: node.end_position().row as u32 + 1,
        children,
    }
}

fn finish_node(
    builder: &NodeBuilder,
    path: &str,
    parent_id: Option<String>,
    parent_symbol_path: &str,
    depth: u32,
    ordinal: u32,
    is_root: bool,
) -> CodeNode {
    let symbol_path = if is_root {
        String::new()
    } else if parent_symbol_path.is_empty() {
        builder.name.clone()
    } else {
        format!("{parent_symbol_path}.{}", builder.name)
    };
    let id = node_id(
        path,
        parent_id.as_deref(),
        ordinal,
        &builder.kind,
        &builder.name,
    );
    let children: Vec<CodeNode> = builder
        .children
        .iter()
        .enumerate()
        .map(|(index, child)| {
            finish_node(
                child,
                path,
                Some(id.clone()),
                &symbol_path,
                depth + 1,
                index as u32,
                false,
            )
        })
        .collect();
    let summary = if is_root {
        file_summary(builder, path)
    } else {
        structural_summary(builder)
    };
    let rollup = rollup_of(&summary, &children);
    CodeNode {
        id,
        parent_id,
        path: path.to_string(),
        symbol_path,
        name: builder.name.clone(),
        kind: builder.kind.clone(),
        start_line: builder.start_line,
        end_line: builder.end_line,
        depth,
        ordinal,
        summary,
        rollup,
        children,
    }
}

fn structural_summary(node: &NodeBuilder) -> String {
    let mut bits = vec![format!("{} `{}`", kind_label(&node.kind), node.name)];
    if !node.signature.is_empty() && node.signature != node.name {
        bits.push(node.signature.clone());
    }
    if let Some(doc) = &node.doc {
        let sentence = first_sentence(doc);
        if !sentence.is_empty() {
            bits.push(sentence);
        }
    }
    let lines = node.end_line.saturating_sub(node.start_line) + 1;
    bits.push(format!("{lines} line{}", if lines == 1 { "" } else { "s" }));
    bits.join(" — ")
}

fn file_summary(node: &NodeBuilder, path: &str) -> String {
    let file_name = std::path::Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);
    let count = node.children.len();
    let head = format!(
        "File `{file_name}` with {count} top-level symbol{}",
        if count == 1 { "" } else { "s" }
    );
    let top: Vec<String> = node
        .children
        .iter()
        .take(12)
        .map(|child| {
            format!(
                "{} ({})",
                child.name,
                kind_label(&child.kind).to_lowercase()
            )
        })
        .collect();
    if top.is_empty() {
        head
    } else {
        format!("{head}: {}.", top.join(", "))
    }
}

fn rollup_of(own: &str, children: &[CodeNode]) -> String {
    if children.is_empty() {
        return own.to_string();
    }
    let child_lines = children
        .iter()
        .map(|child| format!("{}: {}", child.name, child.summary))
        .collect::<Vec<_>>()
        .join(" | ");
    truncate_chars(&format!("{own} — Children: {child_lines}"), 2000)
}

fn kind_label(kind: &str) -> &'static str {
    if kind == "file" {
        "File"
    } else if kind.contains("method") || kind.contains("constructor") {
        "Method"
    } else if kind.contains("function") || kind.contains("macro") {
        "Function"
    } else if kind.contains("class") || kind.contains("struct") || kind.contains("record") {
        "Type"
    } else if kind.contains("interface") || kind.contains("trait") || kind.contains("protocol") {
        "Interface"
    } else if kind.contains("enum") || kind.contains("union") {
        "Enum"
    } else if kind.contains("impl") || kind.contains("extension") {
        "Impl"
    } else if kind.contains("mod") || kind.contains("namespace") {
        "Module"
    } else if kind.contains("type") || kind.contains("alias") {
        "Type"
    } else if kind.contains("const") || kind.contains("static") {
        "Constant"
    } else {
        "Symbol"
    }
}

fn signature_of(text: &str) -> String {
    let mut depth = 0i32;
    let mut out = String::new();
    for ch in text.chars() {
        if matches!(ch, '(' | '[') {
            depth += 1;
        } else if matches!(ch, ')' | ']') {
            depth -= 1;
        }
        if depth <= 0 && matches!(ch, '{' | ';' | ':') {
            break;
        }
        out.push(ch);
        if out.chars().count() >= 300 {
            break;
        }
    }
    let collapsed = out.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, 180)
}

fn doc_of(node: Node<'_>, src: &str) -> Option<String> {
    let mut rows = Vec::new();
    let mut probe = node;
    while let Some(prev) = probe.prev_sibling() {
        if !matches!(
            prev.kind(),
            "comment" | "line_comment" | "block_comment" | "doc_comment" | "documentation_comment"
        ) {
            break;
        }
        if prev.end_position().row + 1 < probe.start_position().row {
            break;
        }
        rows.push(&src[prev.byte_range()]);
        probe = prev;
    }
    if rows.is_empty() {
        return None;
    }
    rows.reverse();
    Some(rows.join("\n"))
}

fn first_sentence(text: &str) -> String {
    let cleaned = text
        .lines()
        .map(clean_comment_line)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let end = cleaned
        .find(['.', '!', '?'])
        .map(|index| index + 1)
        .unwrap_or(cleaned.len());
    truncate_chars(&cleaned[..end], 220)
}

fn clean_comment_line(line: &str) -> &str {
    let mut text = line.trim();
    while text.starts_with('/') || text.starts_with('#') || text.starts_with('*') {
        text = text[1..].trim_start();
    }
    text.trim_end_matches("*/").trim_end()
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

fn node_id(path: &str, parent: Option<&str>, ordinal: u32, kind: &str, name: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(path.as_bytes());
    hasher.update(b"\0");
    hasher.update(parent.unwrap_or("").as_bytes());
    hasher.update(&ordinal.to_le_bytes());
    hasher.update(kind.as_bytes());
    hasher.update(name.as_bytes());
    let hex = hasher.finalize().to_hex();
    hex[..32].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    const RUST: &str = r#"/// Retry policy for HTTP requests.
pub struct HttpRetryPolicy {
    pub max_attempts: u32,
}

impl HttpRetryPolicy {
    /// Computes the delay for one retry attempt.
    pub fn backoff_delay(&self, attempt: u32) -> u64 {
        1u64 << attempt.min(self.max_attempts)
    }

    pub fn should_retry(&self, attempt: u32) -> bool {
        attempt < self.max_attempts
    }
}
"#;

    #[test]
    fn parent_rollup_contains_direct_child_summaries() {
        let outline = parse_file("src/http.rs", RUST).unwrap();
        let root = &outline.root;
        assert!(root.rollup.contains("HttpRetryPolicy"));
        assert!(root.rollup.contains("impl"));

        let implementation = root
            .children
            .iter()
            .find(|node| node.kind == "impl_item")
            .expect("impl node");
        assert_eq!(implementation.children.len(), 2);
        assert!(implementation.rollup.contains("backoff_delay"));
        assert!(implementation.rollup.contains("should_retry"));
        assert!(implementation.rollup.contains("Computes the delay"));
    }

    #[test]
    fn nested_functions_stay_nested() {
        let src = "pub fn outer() {\n    fn inner() {}\n    inner();\n}\n";
        let outline = parse_file("src/nested.rs", src).unwrap();
        let outer = &outline.root.children[0];
        assert_eq!(outer.name, "outer");
        assert_eq!(outer.children[0].name, "inner");
        assert_eq!(outer.children[0].symbol_path, "outer.inner");
    }

    #[test]
    fn node_ids_survive_line_shifts() {
        let before = "pub fn outer() {\n    fn inner() {}\n}\n";
        let after = "\n\npub fn outer() {\n    fn inner() {}\n}\n";
        let before = parse_file("src/nested.rs", before).unwrap();
        let after = parse_file("src/nested.rs", after).unwrap();
        assert_eq!(before.root.id, after.root.id);
        assert_eq!(before.root.children[0].id, after.root.children[0].id);
        assert_eq!(
            before.root.children[0].children[0].id,
            after.root.children[0].children[0].id
        );
    }
}
