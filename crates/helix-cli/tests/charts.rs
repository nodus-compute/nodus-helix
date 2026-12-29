//! README benchmark charts: the static SVGs exist, are well-formed XML,
//! label the log axis, and are embedded in the README.

use std::path::PathBuf;

const CHARTS: [&str; 4] = ["dot.svg", "matmul.svg", "softmax.svg", "speedup_vs_cpython.svg"];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Minimal XML well-formedness check: balanced tags, quoted attribute
/// values, no bare `<` or `&` in text, and a single root element.
fn check_xml(text: &str) -> Result<(), String> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<String> = Vec::new();
    let mut roots = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if text[i..].starts_with("<?") {
                let end = text[i..].find("?>").ok_or("unterminated processing instruction")?;
                i += end + 2;
                continue;
            }
            if text[i..].starts_with("<!--") {
                let end = text[i..].find("-->").ok_or("unterminated comment")?;
                i += end + 3;
                continue;
            }
            if text[i..].starts_with("<![CDATA[") {
                let end = text[i..].find("]]>").ok_or("unterminated CDATA")?;
                i += end + 3;
                continue;
            }
            if text[i..].starts_with("<!") {
                let end = text[i..].find('>').ok_or("unterminated declaration")?;
                i += end + 1;
                continue;
            }
            let end = text[i..].find('>').ok_or("unterminated tag")?;
            let inner = &text[i + 1..i + end];
            i += end + 1;
            if let Some(name) = inner.strip_prefix('/') {
                let name = name.trim();
                let open = stack.pop().ok_or_else(|| format!("closing </{name}> with no open tag"))?;
                if open != name {
                    return Err(format!("closing </{name}> does not match <{open}>"));
                }
                continue;
            }
            let self_closing = inner.ends_with('/');
            let body = if self_closing { &inner[..inner.len() - 1] } else { inner };
            let mut chars = body.char_indices();
            let name_end = chars
                .find(|(_, c)| c.is_whitespace())
                .map(|(idx, _)| idx)
                .unwrap_or(body.len());
            let name = &body[..name_end];
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == ':') {
                return Err(format!("bad tag name {name:?}"));
            }
            // Attributes: name="value" pairs, quoted.
            let mut rest = body[name_end..].trim();
            while !rest.is_empty() {
                let eq = rest.find('=').ok_or_else(|| format!("attribute without '=' in <{name}>"))?;
                let attr = rest[..eq].trim();
                if attr.is_empty() || !attr.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == ':') {
                    return Err(format!("bad attribute name {attr:?} in <{name}>"));
                }
                let after = rest[eq + 1..].trim_start();
                let quote = after.chars().next().ok_or_else(|| format!("missing value for {attr}"))?;
                if quote != '"' && quote != '\'' {
                    return Err(format!("unquoted attribute {attr} in <{name}>"));
                }
                let close = after[1..].find(quote).ok_or_else(|| format!("unterminated attribute {attr}"))?;
                rest = after[1 + close + 1..].trim_start();
            }
            if stack.is_empty() {
                roots += 1;
            }
            if !self_closing {
                stack.push(name.to_string());
            }
        } else {
            let next = text[i..].find('<').map(|p| i + p).unwrap_or(bytes.len());
            let chunk = &text[i..next];
            if let Some(pos) = chunk.find('&') {
                let after = &chunk[pos..];
                let semi = after.find(';').ok_or("bare '&' in text")?;
                let entity = &after[1..semi];
                let ok = matches!(entity, "amp" | "lt" | "gt" | "quot" | "apos")
                    || (entity.starts_with('#') && entity[1..].chars().all(|c| c.is_ascii_digit() || c == 'x' || c == 'X'));
                if !ok {
                    return Err(format!("unknown entity &{entity};"));
                }
            }
            i = next;
        }
    }
    if !stack.is_empty() {
        return Err(format!("unclosed tags: {stack:?}"));
    }
    if roots != 1 {
        return Err(format!("expected one root element, found {roots}"));
    }
    Ok(())
}

#[test]
fn readme_charts_exist_and_parse_as_xml() {
    let dir = repo_root().join("benchmarks/xlang/charts");
    for name in CHARTS {
        let path = dir.join(name);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(text.starts_with("<svg "), "{name}: must start with <svg");
        assert!(text.trim_end().ends_with("</svg>"), "{name}: must end with </svg>");
        check_xml(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(text.contains("log scale"), "{name}: must label the log axis");
        assert!(text.contains("Helix"), "{name}: must label Helix");
    }
    // The README embeds all four charts and points at the generator.
    let readme = std::fs::read_to_string(repo_root().join("README.md")).expect("README.md");
    for name in CHARTS {
        let tag = format!("benchmarks/xlang/charts/{name}");
        assert!(readme.contains(&tag), "README must embed {name}");
    }
    assert!(readme.contains("benchmarks/xlang/charts/generate_charts.py"), "README must point at the generator");
    assert!(dir.join("generate_charts.py").exists(), "chart generator missing");
}
