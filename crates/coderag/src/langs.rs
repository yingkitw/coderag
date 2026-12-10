//! Tree-sitter language registry.
//!
//! Each entry declares, per language:
//! - which node kinds count as *definitions* (things that become chunks),
//! - which node kinds are *containers* to look through (e.g. `export`
//!   wrappers), and
//! - which fields hold a definition's name.
//!
//! Grammar support is feature-gated (`lang-rust`, `lang-python`, ...) so
//! downstream users can compile a slim binary.

use std::sync::OnceLock;

use tree_sitter::{Language, Node};

/// Static description of one supported language.
pub struct LangDef {
    /// Lowercase language id, e.g. `rust`.
    pub name: &'static str,
    /// Compiled tree-sitter grammar.
    pub language: Language,
    /// File extensions (without the dot, lowercase).
    pub extensions: &'static [&'static str],
    /// Node kinds that produce chunks.
    pub definitions: &'static [&'static str],
    /// Node kinds that are transparent for definition lookup.
    pub containers: &'static [&'static str],
    /// Fields probed, in order, to extract a symbol name.
    pub name_fields: &'static [&'static str],
}

impl LangDef {
    /// Whether a node kind is a definition.
    pub fn is_definition(&self, kind: &str) -> bool {
        self.definitions.contains(&kind)
    }

    /// Whether a node kind is a transparent container.
    pub fn is_container(&self, kind: &str) -> bool {
        self.containers.contains(&kind)
    }
}

/// Extracts a best-effort symbol name for a definition node.
pub(crate) fn symbol_name(node: Node<'_>, lang: &LangDef, src: &str) -> Option<String> {
    for field in lang.name_fields {
        if let Some(name_node) = node.child_by_field_name(field) {
            if let Some(name) = find_name_like(name_node, src) {
                return Some(name);
            }
        }
    }
    find_name_like(node, src)
}

// Depth-limited BFS for identifier-ish nodes (handles Go type specs,
// C declarators, TS interfaces, ...).
fn find_name_like(root: Node<'_>, src: &str) -> Option<String> {
    if is_name_like(root.kind()) {
        let text = &src[root.byte_range()];
        if text.len() <= 128 {
            return Some(text.to_string());
        }
    }
    let mut frontier = vec![root];
    for _ in 0..3 {
        let mut next = Vec::new();
        for current in &frontier {
            let mut cursor = current.walk();
            for child in current.children(&mut cursor) {
                if is_name_like(child.kind()) {
                    let text = &src[child.byte_range()];
                    if text.len() <= 128 {
                        return Some(text.to_string());
                    }
                }
                next.push(child);
            }
        }
        if next.is_empty() {
            return None;
        }
        frontier = next;
    }
    None
}

fn is_name_like(kind: &str) -> bool {
    matches!(
        kind,
        "identifier"
            | "type_identifier"
            | "field_identifier"
            | "property_identifier"
            | "nested_identifier"
            | "simple_identifier"
            | "constant"
            | "scope_resolution"
            | "qualified_name"
            | "dot_index_expression"
            | "method_index_expression"
            | "name"
    )
}

/// Returns the registry of all languages compiled into this build.
pub fn registry() -> &'static [LangDef] {
    static REGISTRY: OnceLock<Vec<LangDef>> = OnceLock::new();
    REGISTRY.get_or_init(build_registry)
}

/// Names of every compiled-in language.
pub fn supported_names() -> Vec<&'static str> {
    registry().iter().map(|l| l.name).collect()
}

/// Finds the language definition for a path, by extension.
pub fn by_extension(path: &std::path::Path) -> Option<&'static LangDef> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    registry()
        .iter()
        .find(|l| l.extensions.contains(&ext.as_str()))
}

#[allow(clippy::vec_init_then_push)]
fn build_registry() -> Vec<LangDef> {
    #[allow(unused_mut)]
    let mut langs = Vec::new();
    #[cfg(feature = "lang-rust")]
    langs.push(rust());
    #[cfg(feature = "lang-python")]
    langs.push(python());
    #[cfg(feature = "lang-javascript")]
    langs.push(javascript());
    #[cfg(feature = "lang-typescript")]
    {
        langs.push(typescript());
        langs.push(tsx());
    }
    #[cfg(feature = "lang-go")]
    langs.push(go());
    #[cfg(feature = "lang-java")]
    langs.push(java());
    #[cfg(feature = "lang-c")]
    langs.push(c());
    #[cfg(feature = "lang-cpp")]
    langs.push(cpp());
    #[cfg(feature = "lang-ruby")]
    langs.push(ruby());
    #[cfg(feature = "lang-c-sharp")]
    langs.push(c_sharp());
    #[cfg(feature = "lang-php")]
    langs.push(php());
    #[cfg(feature = "lang-kotlin")]
    langs.push(kotlin());
    #[cfg(feature = "lang-zig")]
    langs.push(zig());
    #[cfg(feature = "lang-swift")]
    langs.push(swift());
    #[cfg(feature = "lang-lua")]
    langs.push(lua());
    langs
}

#[cfg(feature = "lang-rust")]
fn rust() -> LangDef {
    LangDef {
        name: "rust",
        language: tree_sitter_rust::LANGUAGE.into(),
        extensions: &["rs"],
        definitions: &[
            "function_item",
            "struct_item",
            "enum_item",
            "union_item",
            "trait_item",
            "type_item",
            "impl_item",
            "mod_item",
            "macro_definition",
            "const_item",
            "static_item",
        ],
        containers: &["declaration_list"],
        name_fields: &["name", "type"],
    }
}

#[cfg(feature = "lang-python")]
fn python() -> LangDef {
    LangDef {
        name: "python",
        language: tree_sitter_python::LANGUAGE.into(),
        extensions: &["py", "pyi"],
        definitions: &["function_definition", "class_definition"],
        containers: &["decorated_definition", "block"],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-javascript")]
fn javascript() -> LangDef {
    LangDef {
        name: "javascript",
        language: tree_sitter_javascript::LANGUAGE.into(),
        extensions: &["js", "mjs", "cjs", "jsx"],
        definitions: &[
            "function_declaration",
            "generator_function_declaration",
            "class_declaration",
            "method_definition",
        ],
        containers: &["export_statement", "class_body"],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-typescript")]
fn typescript() -> LangDef {
    LangDef {
        name: "typescript",
        language: tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
        extensions: &["ts", "mts", "cts"],
        definitions: &[
            "function_declaration",
            "generator_function_declaration",
            "class_declaration",
            "abstract_class_declaration",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "method_definition",
        ],
        containers: &["export_statement", "ambient_declaration", "class_body"],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-typescript")]
fn tsx() -> LangDef {
    LangDef {
        name: "tsx",
        language: tree_sitter_typescript::LANGUAGE_TSX.into(),
        extensions: &["tsx"],
        definitions: &[
            "function_declaration",
            "generator_function_declaration",
            "class_declaration",
            "abstract_class_declaration",
            "interface_declaration",
            "type_alias_declaration",
            "enum_declaration",
            "method_definition",
        ],
        containers: &["export_statement", "class_body"],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-go")]
fn go() -> LangDef {
    LangDef {
        name: "go",
        language: tree_sitter_go::LANGUAGE.into(),
        extensions: &["go"],
        definitions: &[
            "function_declaration",
            "method_declaration",
            "type_declaration",
        ],
        containers: &[],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-java")]
fn java() -> LangDef {
    LangDef {
        name: "java",
        language: tree_sitter_java::LANGUAGE.into(),
        extensions: &["java"],
        definitions: &[
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
            "annotation_type_declaration",
            "method_declaration",
            "constructor_declaration",
        ],
        containers: &["class_body", "interface_body", "enum_body_declarations"],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-c")]
fn c() -> LangDef {
    LangDef {
        name: "c",
        language: tree_sitter_c::LANGUAGE.into(),
        extensions: &["c", "h"],
        definitions: &[
            "function_definition",
            "struct_specifier",
            "union_specifier",
            "enum_specifier",
            "type_definition",
        ],
        containers: &["declaration_list", "field_declaration_list"],
        name_fields: &["name", "declarator"],
    }
}

#[cfg(feature = "lang-cpp")]
fn cpp() -> LangDef {
    LangDef {
        name: "cpp",
        language: tree_sitter_cpp::LANGUAGE.into(),
        extensions: &["cpp", "cc", "cxx", "c++", "hpp", "hh", "hxx", "ipp"],
        definitions: &[
            "function_definition",
            "class_specifier",
            "struct_specifier",
            "union_specifier",
            "enum_specifier",
            "type_definition",
            "alias_declaration",
            "template_declaration",
        ],
        containers: &[
            "namespace_definition",
            "extern_declaration",
            "declaration",
            "declaration_list",
            "field_declaration_list",
        ],
        name_fields: &["name", "declarator"],
    }
}

#[cfg(feature = "lang-ruby")]
fn ruby() -> LangDef {
    LangDef {
        name: "ruby",
        language: tree_sitter_ruby::LANGUAGE.into(),
        extensions: &["rb"],
        definitions: &["method", "singleton_method", "class", "module"],
        containers: &["body_statement"],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-c-sharp")]
fn c_sharp() -> LangDef {
    LangDef {
        name: "csharp",
        language: tree_sitter_c_sharp::LANGUAGE.into(),
        extensions: &["cs"],
        definitions: &[
            "class_declaration",
            "struct_declaration",
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
            "method_declaration",
            "constructor_declaration",
            "destructor_declaration",
            "property_declaration",
            "local_function_statement",
        ],
        containers: &[
            "namespace_declaration",
            "declaration_list",
            "global_statement",
            "block",
        ],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-php")]
fn php() -> LangDef {
    LangDef {
        name: "php",
        language: tree_sitter_php::LANGUAGE_PHP.into(),
        extensions: &["php", "phtml"],
        definitions: &[
            "function_definition",
            "method_declaration",
            "class_declaration",
            "interface_declaration",
            "trait_declaration",
            "enum_declaration",
        ],
        containers: &[
            "namespace_definition",
            "declaration_list",
            "enum_declaration_list",
            "compound_statement",
        ],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-kotlin")]
fn kotlin() -> LangDef {
    LangDef {
        name: "kotlin",
        language: tree_sitter_kotlin_ng::LANGUAGE.into(),
        extensions: &["kt", "kts"],
        definitions: &[
            "function_declaration",
            "class_declaration",
            "object_declaration",
            "companion_object",
            "property_declaration",
            "type_alias",
        ],
        containers: &[
            "class_body",
            "enum_class_body",
            "class_member_declaration",
            "block",
        ],
        name_fields: &["name", "type"],
    }
}

#[cfg(feature = "lang-zig")]
fn zig() -> LangDef {
    LangDef {
        name: "zig",
        language: tree_sitter_zig::LANGUAGE.into(),
        extensions: &["zig"],
        definitions: &[
            "function_declaration",
            "test_declaration",
            "variable_declaration",
        ],
        containers: &[
            "expression",
            "struct_declaration",
            "enum_declaration",
            "union_declaration",
            "block",
        ],
        name_fields: &["name", "type"],
    }
}

#[cfg(feature = "lang-swift")]
fn swift() -> LangDef {
    LangDef {
        name: "swift",
        language: tree_sitter_swift::LANGUAGE.into(),
        extensions: &["swift"],
        definitions: &[
            "class_declaration",
            "protocol_declaration",
            "function_declaration",
            "protocol_function_declaration",
            "init_declaration",
            "deinit_declaration",
            "subscript_declaration",
            "typealias_declaration",
        ],
        containers: &["class_body", "enum_class_body", "protocol_body"],
        name_fields: &["name"],
    }
}

#[cfg(feature = "lang-lua")]
fn lua() -> LangDef {
    LangDef {
        name: "lua",
        language: tree_sitter_lua::LANGUAGE.into(),
        extensions: &["lua"],
        definitions: &["function_declaration", "function_definition"],
        containers: &[
            "block",
            "variable_declaration",
            "assignment_statement",
            "expression_list",
            "table_constructor",
            "field",
        ],
        name_fields: &["name"],
    }
}
