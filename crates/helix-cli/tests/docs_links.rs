//! Open-source readiness: the README's documentation links and the docs
//! index resolve, and the project files a reader expects exist.

use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Extract relative markdown link targets `](target)` from `text`, skipping
/// http(s)/mailto links, anchors, and image sources (checked separately by
/// the charts test).
fn relative_links(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while let Some(pos) = text[i..].find("](") {
        let start = i + pos + 2;
        let Some(end_rel) = text[start..].find(')') else {
            break;
        };
        let end = start + end_rel;
        let is_image = start >= 2 && &text[start - 2..start] == "![";
        let target = text[start..end].split('#').next().unwrap_or("").trim();
        if !is_image
            && !target.is_empty()
            && !target.starts_with("http")
            && !target.starts_with("mailto:")
        {
            out.push(target.to_string());
        }
        i = end + 1;
        if i >= bytes.len() {
            break;
        }
    }
    out
}

#[test]
fn readme_doc_links_resolve() {
    let root = repo_root();
    for file in [
        "README.md",
        "CONTRIBUTING.md",
        "THREAT_MODEL.md",
        "docs/README.md",
        "docs/arrays.md",
        "docs/list-comprehensions.md",
        "docs/bytecode.md",
    ] {
        let path = root.join(file);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{file}: {e}"));
        let base = Path::new(file).parent().unwrap_or(Path::new(""));
        for target in relative_links(&text) {
            let resolved = base.join(&target);
            assert!(
                root.join(&resolved).exists(),
                "{file}: link target {target:?} does not resolve ({})",
                resolved.display()
            );
        }
    }
}

#[test]
fn readme_links_the_documentation_index_and_key_docs() {
    let root = repo_root();
    let readme = std::fs::read_to_string(root.join("README.md")).expect("README.md");
    for target in [
        "docs/README.md",
        "docs/arrays.md",
        "docs/list-comprehensions.md",
        "docs/bytecode.md",
        "THREAT_MODEL.md",
        "CONTRIBUTING.md",
        "LICENSE",
    ] {
        assert!(
            readme.contains(&format!("]({target})")),
            "README.md must link {target}"
        );
    }
    // The docs index points at every topic doc and the project docs.
    let index = std::fs::read_to_string(root.join("docs/README.md")).expect("docs/README.md");
    for target in [
        "arrays.md",
        "list-comprehensions.md",
        "bytecode.md",
        "../THREAT_MODEL.md",
        "../CONTRIBUTING.md",
        "../LICENSE",
        "../README.md",
    ] {
        assert!(index.contains(&format!("]({target})")), "docs/README.md must link {target}");
    }
}

#[test]
fn open_source_files_exist() {
    let root = repo_root();
    for file in [
        "LICENSE",
        "CONTRIBUTING.md",
        "docs/README.md",
        "docs/bytecode.md",
        ".github/workflows/ci.yml",
    ] {
        let path = root.join(file);
        assert!(path.exists(), "missing {file}");
        assert!(
            std::fs::metadata(&path).unwrap().len() > 0,
            "{file} is empty"
        );
    }
    let license = std::fs::read_to_string(root.join("LICENSE")).expect("LICENSE");
    assert!(license.contains("MIT License"), "LICENSE must be MIT");
    assert!(license.contains("Copyright (c) 2026"), "LICENSE copyright line missing");
    // The CI workflow builds and runs the full suite on macOS and Ubuntu,
    // and has no GPU steps.
    let ci = std::fs::read_to_string(root.join(".github/workflows/ci.yml")).expect("ci.yml");
    assert!(ci.contains("macos-latest"), "CI must include a macOS runner");
    assert!(ci.contains("ubuntu-latest"), "CI must include an Ubuntu runner");
    assert!(ci.contains("cargo build --release --workspace"), "CI must build the workspace");
    assert!(ci.contains("cargo test --release --workspace"), "CI must run the full suite");
    assert!(!ci.contains("gpu/") && !ci.contains("nvidia"), "CI must not run GPU steps");
}
