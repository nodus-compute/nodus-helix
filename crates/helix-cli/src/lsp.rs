//! G4: `helix lsp` — a Language Server Protocol server over stdio.
//!
//! Capabilities: full-document sync, live diagnostics (parse errors as
//! errors; contract verification rungs as hints), hover (a function's
//! signature, contract text, and verification status), go-to-definition, and
//! document symbols. The protocol layer is a small JSON-RPC 2.0 loop with
//! `Content-Length` framing; `Server::handle` is pure message-in /
//! messages-out so it is testable in-process as well as over a pipe.

use helix_check::check_program;
use helix_core::ast::{FunctionDef, Program, Stmt};
use helix_core::error::{ClauseKind, HelixError};
use helix_core::span::Span;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Read, Write};

pub struct Server {
    documents: HashMap<String, String>,
    shutdown_requested: bool,
}

impl Default for Server {
    fn default() -> Self {
        Self::new()
    }
}

impl Server {
    pub fn new() -> Server {
        Server {
            documents: HashMap::new(),
            shutdown_requested: false,
        }
    }

    /// Handle one incoming JSON-RPC message. Returns the outgoing messages
    /// and whether the process should exit.
    pub fn handle(&mut self, msg: &Value) -> (Vec<Value>, bool) {
        let method = msg.get("method").and_then(|m| m.as_str());
        let id = msg.get("id").cloned();
        let params = msg.get("params").cloned().unwrap_or(Value::Null);
        let Some(method) = method else {
            // A response to a server-initiated request (we send none).
            return (Vec::new(), false);
        };
        match method {
            "initialize" => {
                let result = json!({
                    "capabilities": {
                        "textDocumentSync": 1,
                        "hoverProvider": true,
                        "definitionProvider": true,
                        "documentSymbolProvider": true,
                    },
                    "serverInfo": { "name": "helix", "version": env!("CARGO_PKG_VERSION") },
                });
                (vec![response(id, result)], false)
            }
            "initialized" => (Vec::new(), false),
            "shutdown" => {
                self.shutdown_requested = true;
                (vec![response(id, Value::Null)], false)
            }
            "exit" => (Vec::new(), true),
            "textDocument/didOpen" => {
                let uri = params["textDocument"]["uri"].as_str().unwrap_or("").to_string();
                let text = params["textDocument"]["text"].as_str().unwrap_or("").to_string();
                self.documents.insert(uri.clone(), text);
                (vec![self.publish_diagnostics(&uri)], false)
            }
            "textDocument/didChange" => {
                let uri = params["textDocument"]["uri"].as_str().unwrap_or("").to_string();
                if let Some(changes) = params["contentChanges"].as_array() {
                    if let Some(last) = changes.last() {
                        if let Some(text) = last["text"].as_str() {
                            self.documents.insert(uri.clone(), text.to_string());
                        }
                    }
                }
                (vec![self.publish_diagnostics(&uri)], false)
            }
            "textDocument/didClose" => {
                let uri = params["textDocument"]["uri"].as_str().unwrap_or("").to_string();
                self.documents.remove(&uri);
                (
                    vec![json!({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": { "uri": uri, "diagnostics": [] },
                    })],
                    false,
                )
            }
            "textDocument/hover" => {
                let uri = params["textDocument"]["uri"].as_str().unwrap_or("");
                let line = params["position"]["line"].as_u64().unwrap_or(0) as usize;
                let character = params["position"]["character"].as_u64().unwrap_or(0) as usize;
                (vec![response(id, self.hover(uri, line, character))], false)
            }
            "textDocument/definition" => {
                let uri = params["textDocument"]["uri"].as_str().unwrap_or("");
                let line = params["position"]["line"].as_u64().unwrap_or(0) as usize;
                let character = params["position"]["character"].as_u64().unwrap_or(0) as usize;
                (vec![response(id, self.definition(uri, line, character))], false)
            }
            "textDocument/documentSymbol" => {
                let uri = params["textDocument"]["uri"].as_str().unwrap_or("");
                (vec![response(id, self.document_symbols(uri))], false)
            }
            "$/cancelRequest" | "workspace/didChangeConfiguration" => (Vec::new(), false),
            _ => {
                if let Some(id) = id {
                    (
                        vec![json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "error": { "code": -32601, "message": format!("method not found: {method}") },
                        })],
                        false,
                    )
                } else {
                    (Vec::new(), false)
                }
            }
        }
    }

    fn publish_diagnostics(&self, uri: &str) -> Value {
        let text = self.documents.get(uri).map(|s| s.as_str()).unwrap_or("");
        json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": { "uri": uri, "diagnostics": diagnostics_for(text) },
        })
    }

    fn hover(&self, uri: &str, line: usize, character: usize) -> Value {
        let Some(text) = self.documents.get(uri) else {
            return Value::Null;
        };
        let offset = offset_of(text, line, character);
        let Some((ident, span)) = ident_at(text, offset) else {
            return Value::Null;
        };
        if let Some(program) = parse_doc(text) {
            if let Some(func) = last_def(&program, &ident) {
                let report = check_program(&program, text);
                let fr = report.functions.iter().rev().find(|f| f.name == ident);
                let mut md = String::new();
                md.push_str("```helix\n");
                md.push_str(&format!("def {}({})\n", func.name, func.params.join(", ")));
                md.push_str("```\n");
                for clause in &func.contracts {
                    let raw = text
                        .get(clause.span.start..clause.span.end)
                        .unwrap_or("")
                        .trim();
                    md.push_str(&format!("\n`{raw}`\n"));
                }
                match fr {
                    Some(fr) if fr.clauses.is_empty() => {
                        md.push_str("\nno contracts (unchecked)\n");
                    }
                    Some(fr) => {
                        let parts: Vec<String> = fr
                            .clauses
                            .iter()
                            .map(|c| {
                                let mut s = format!(
                                    "{} #{} {}",
                                    c.clause.as_str(),
                                    c.ordinal,
                                    c.status.label()
                                );
                                if let Some(d) = c.status.detail() {
                                    s.push_str(&format!(" ({d})"));
                                }
                                s
                            })
                            .collect();
                        md.push_str(&format!("\n**Verification:** {}\n", parts.join("; ")));
                    }
                    None => {}
                }
                return json!({
                    "contents": { "kind": "markdown", "value": md },
                    "range": span_to_range(text, span),
                });
            }
        }
        if helix_core::builtins::lookup(&ident).is_some() {
            return json!({
                "contents": { "kind": "markdown", "value": format!("`{ident}` — builtin function") },
                "range": span_to_range(text, span),
            });
        }
        Value::Null
    }

    fn definition(&self, uri: &str, line: usize, character: usize) -> Value {
        let Some(text) = self.documents.get(uri) else {
            return Value::Null;
        };
        let offset = offset_of(text, line, character);
        let Some((ident, _)) = ident_at(text, offset) else {
            return Value::Null;
        };
        let Some(program) = parse_doc(text) else {
            return Value::Null;
        };
        let Some(func) = last_def(&program, &ident) else {
            return Value::Null;
        };
        let span = def_name_span(text, func);
        json!({ "uri": uri, "range": span_to_range(text, span) })
    }

    fn document_symbols(&self, uri: &str) -> Value {
        let Some(text) = self.documents.get(uri) else {
            return json!([]);
        };
        let Some(program) = parse_doc(text) else {
            return json!([]);
        };
        let mut syms = Vec::new();
        for stmt in &program.items {
            if let Stmt::Def { func, .. } = stmt {
                let name_span = def_name_span(text, func);
                syms.push(json!({
                    "name": func.name,
                    "kind": 12,
                    "range": span_to_range(text, func.span),
                    "selectionRange": span_to_range(text, name_span),
                    "detail": format!("def {}({})", func.name, func.params.join(", ")),
                }));
            }
        }
        Value::Array(syms)
    }
}

fn response(id: Option<Value>, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id.unwrap_or(Value::Null), "result": result })
}

fn parse_doc(text: &str) -> Option<Program> {
    let tokens = helix_core::lexer::lex(text).ok()?;
    helix_core::parser::parse(tokens).ok()
}

fn last_def<'a>(program: &'a Program, name: &str) -> Option<&'a FunctionDef> {
    program.items.iter().rev().find_map(|s| match s {
        Stmt::Def { func, .. } if func.name == name => Some(func),
        _ => None,
    })
}

/// Diagnostics: a lex/parse error is an Error; every contract clause carries
/// its verification rung as a Hint.
fn diagnostics_for(text: &str) -> Vec<Value> {
    let tokens = match helix_core::lexer::lex(text) {
        Ok(t) => t,
        Err(e) => return vec![error_diag(text, &e)],
    };
    let program = match helix_core::parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => return vec![error_diag(text, &e)],
    };
    let report = check_program(&program, text);
    let mut out = Vec::new();
    for stmt in &program.items {
        let Stmt::Def { func, .. } = stmt else {
            continue;
        };
        let Some(fr) = report.functions.iter().rev().find(|f| f.name == func.name) else {
            continue;
        };
        let mut req_n = 0usize;
        let mut ens_n = 0usize;
        for clause in &func.contracts {
            let ordinal = match clause.kind {
                ClauseKind::Requires => {
                    req_n += 1;
                    req_n
                }
                ClauseKind::Ensures => {
                    ens_n += 1;
                    ens_n
                }
            };
            let Some(cr) = fr
                .clauses
                .iter()
                .find(|c| c.clause == clause.kind && c.ordinal == ordinal)
            else {
                continue;
            };
            let label = cr.status.label();
            let mut msg = format!("{} #{}: {}", clause.kind.as_str(), ordinal, label);
            if let Some(d) = cr.status.detail() {
                msg.push_str(&format!(" — {d}"));
            }
            out.push(json!({
                "range": span_to_range(text, clause.span),
                "severity": 4,
                "source": "helix",
                "code": label,
                "message": msg,
            }));
        }
    }
    out
}

fn error_diag(text: &str, e: &HelixError) -> Value {
    json!({
        "range": span_to_range(text, e.span),
        "severity": 1,
        "source": "helix",
        "message": e.message,
    })
}

fn span_to_range(text: &str, span: Span) -> Value {
    json!({
        "start": position_of(text, span.start),
        "end": position_of(text, span.end),
    })
}

fn position_of(text: &str, offset: usize) -> Value {
    let mut offset = offset.min(text.len());
    while offset > 0 && !text.is_char_boundary(offset) {
        offset -= 1;
    }
    let mut line = 0usize;
    let mut line_start = 0usize;
    for (i, b) in text.bytes().enumerate() {
        if i >= offset {
            break;
        }
        if b == b'\n' {
            line += 1;
            line_start = i + 1;
        }
    }
    let character = text[line_start..offset].encode_utf16().count();
    json!({ "line": line, "character": character })
}

fn offset_of(text: &str, line: usize, character: usize) -> usize {
    let mut cur_line = 0usize;
    let mut line_start = 0usize;
    for (i, b) in text.bytes().enumerate() {
        if b == b'\n' {
            if cur_line == line {
                return line_start + utf16_to_byte(&text[line_start..i], character);
            }
            cur_line += 1;
            line_start = i + 1;
        }
    }
    if cur_line == line {
        line_start + utf16_to_byte(&text[line_start..], character)
    } else {
        text.len()
    }
}

fn utf16_to_byte(s: &str, units: usize) -> usize {
    let mut u = 0usize;
    let mut b = 0usize;
    for ch in s.chars() {
        if u >= units {
            break;
        }
        u += ch.len_utf16();
        b += ch.len_utf8();
    }
    b
}

fn ident_at(text: &str, offset: usize) -> Option<(String, Span)> {
    let bytes = text.as_bytes();
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut start = if offset < bytes.len() && is_ident(bytes[offset]) {
        offset
    } else if offset > 0 && is_ident(bytes[offset - 1]) {
        offset - 1
    } else {
        return None;
    };
    let mut end = start + 1;
    while start > 0 && is_ident(bytes[start - 1]) {
        start -= 1;
    }
    while end < bytes.len() && is_ident(bytes[end]) {
        end += 1;
    }
    Some((text[start..end].to_string(), Span::new(start, end)))
}

fn def_name_span(text: &str, func: &FunctionDef) -> Span {
    let start = func.span.start.min(text.len());
    let end = func.span.end.min(text.len());
    let rest = &text[start..end];
    if let Some(pos) = rest.find("def") {
        let after = &rest[pos + 3..];
        let ws = after.len() - after.trim_start().len();
        let name_start = start + pos + 3 + ws;
        let name_end = (name_start + func.name.len()).min(text.len());
        if name_start < name_end {
            return Span::new(name_start, name_end);
        }
    }
    func.span
}

// ---- transport -------------------------------------------------------------

fn read_message<R: BufRead>(reader: &mut R) -> Result<Option<Value>, String> {
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).map_err(|e| format!("lsp: read: {e}"))?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
            content_length = rest.trim().parse::<usize>().ok();
        }
    }
    let Some(len) = content_length else {
        return Err("lsp: message without Content-Length".into());
    };
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(|e| format!("lsp: read body: {e}"))?;
    let msg: Value = serde_json::from_slice(&buf).map_err(|e| format!("lsp: bad JSON: {e}"))?;
    Ok(Some(msg))
}

fn write_message<W: Write>(out: &mut W, msg: &Value) -> Result<(), String> {
    let body = serde_json::to_string(msg).map_err(|e| format!("lsp: encode: {e}"))?;
    write!(out, "Content-Length: {}\r\n\r\n{}", body.len(), body)
        .map_err(|e| format!("lsp: write: {e}"))?;
    out.flush().map_err(|e| format!("lsp: flush: {e}"))
}

/// Serve the LSP over stdin/stdout until `exit` or EOF.
pub fn run_lsp() -> Result<(), String> {
    let stdin = std::io::stdin();
    let mut reader = std::io::BufReader::new(stdin.lock());
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut server = Server::new();
    loop {
        let Some(msg) = read_message(&mut reader)? else {
            break;
        };
        let (outgoing, exit) = server.handle(&msg);
        for m in outgoing {
            write_message(&mut out, &m)?;
        }
        if exit {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOC: &str = "\
@requires(n >= 0)
@ensures(result == sum(i, 0, n, a[i]))
def total(a, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i]
        i = i + 1
    return acc

print(total([1.0, 2.0], 2))
";

    fn open(server: &mut Server, uri: &str, text: &str) -> Vec<Value> {
        let (msgs, _) = server.handle(&json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": { "textDocument": { "uri": uri, "languageId": "helix", "version": 1, "text": text } },
        }));
        msgs
    }

    #[test]
    fn initialize_advertises_capabilities() {
        let mut s = Server::new();
        let (msgs, exit) = s.handle(&json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }));
        assert!(!exit);
        let caps = &msgs[0]["result"]["capabilities"];
        assert_eq!(caps["hoverProvider"], true);
        assert_eq!(caps["definitionProvider"], true);
        assert_eq!(caps["documentSymbolProvider"], true);
        assert_eq!(caps["textDocumentSync"], 1);
    }

    #[test]
    fn diagnostics_report_rungs_as_hints() {
        let mut s = Server::new();
        let msgs = open(&mut s, "file:///a.hx", DOC);
        let diags = msgs[0]["params"]["diagnostics"].as_array().unwrap();
        assert_eq!(diags.len(), 2, "{diags:?}");
        for d in diags {
            assert_eq!(d["severity"], 4);
            assert_eq!(d["source"], "helix");
        }
        assert!(diags[0]["message"].as_str().unwrap().contains("requires #1"));
        assert!(diags[1]["message"].as_str().unwrap().contains("ensures #1: VERIFIED"));
        assert_eq!(diags[1]["code"], "VERIFIED");
    }

    #[test]
    fn diagnostics_report_parse_errors_as_errors() {
        let mut s = Server::new();
        let msgs = open(&mut s, "file:///bad.hx", "def f(:\n    pass\n");
        let diags = msgs[0]["params"]["diagnostics"].as_array().unwrap();
        assert_eq!(diags.len(), 1);
        assert_eq!(diags[0]["severity"], 1);
        assert!(diags[0]["message"].as_str().unwrap().contains("expected a parameter name"));
    }

    #[test]
    fn hover_shows_signature_contract_and_status() {
        let mut s = Server::new();
        open(&mut s, "file:///a.hx", DOC);
        // Hover on `total` at the call site (line 11, col 6).
        let (msgs, _) = s.handle(&json!({
            "jsonrpc": "2.0", "id": 2, "method": "textDocument/hover",
            "params": { "textDocument": { "uri": "file:///a.hx" }, "position": { "line": 10, "character": 7 } },
        }));
        let md = msgs[0]["result"]["contents"]["value"].as_str().unwrap();
        assert!(md.contains("def total(a, n)"), "{md}");
        assert!(md.contains("@requires(n >= 0)"), "{md}");
        assert!(md.contains("@ensures(result == sum(i, 0, n, a[i]))"), "{md}");
        assert!(md.contains("ensures #1 VERIFIED"), "{md}");
    }

    #[test]
    fn definition_points_at_the_def() {
        let mut s = Server::new();
        open(&mut s, "file:///a.hx", DOC);
        let (msgs, _) = s.handle(&json!({
            "jsonrpc": "2.0", "id": 3, "method": "textDocument/definition",
            "params": { "textDocument": { "uri": "file:///a.hx" }, "position": { "line": 10, "character": 7 } },
        }));
        let loc = &msgs[0]["result"];
        assert_eq!(loc["uri"], "file:///a.hx");
        assert_eq!(loc["range"]["start"]["line"], 2);
        assert_eq!(loc["range"]["start"]["character"], 4);
        assert_eq!(loc["range"]["end"]["character"], 9);
    }

    #[test]
    fn document_symbols_list_functions() {
        let mut s = Server::new();
        open(&mut s, "file:///a.hx", DOC);
        let (msgs, _) = s.handle(&json!({
            "jsonrpc": "2.0", "id": 4, "method": "textDocument/documentSymbol",
            "params": { "textDocument": { "uri": "file:///a.hx" } },
        }));
        let syms = msgs[0]["result"].as_array().unwrap();
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0]["name"], "total");
        assert_eq!(syms[0]["kind"], 12);
        assert_eq!(syms[0]["selectionRange"]["start"]["line"], 2);
    }

    #[test]
    fn did_change_updates_diagnostics() {
        let mut s = Server::new();
        open(&mut s, "file:///a.hx", "def f(x):\n    return x\n");
        let (msgs, _) = s.handle(&json!({
            "jsonrpc": "2.0", "method": "textDocument/didChange",
            "params": {
                "textDocument": { "uri": "file:///a.hx", "version": 2 },
                "contentChanges": [{ "text": "@requires(x > 0)\ndef f(x):\n    return x\n" }],
            },
        }));
        let diags = msgs[0]["params"]["diagnostics"].as_array().unwrap();
        assert_eq!(diags.len(), 1);
        assert!(diags[0]["message"].as_str().unwrap().contains("requires #1"));
    }

    #[test]
    fn shutdown_then_exit() {
        let mut s = Server::new();
        let (msgs, exit) = s.handle(&json!({ "jsonrpc": "2.0", "id": 9, "method": "shutdown" }));
        assert!(!exit);
        assert!(msgs[0]["result"].is_null());
        let (_, exit) = s.handle(&json!({ "jsonrpc": "2.0", "method": "exit" }));
        assert!(exit);
    }
}
