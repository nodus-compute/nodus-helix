//! G4: a scripted JSON-RPC client over stdio for `helix lsp`.
//!
//! Drives the real binary through initialize → didOpen → diagnostics →
//! hover → definition → documentSymbol → didChange → shutdown → exit.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Client {
    fn start() -> Client {
        let mut child = Command::new(env!("CARGO_BIN_EXE_helix"))
            .arg("lsp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn helix lsp");
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Client { child, stdin, stdout }
    }

    fn send(&mut self, msg: &Value) {
        let body = serde_json::to_string(msg).unwrap();
        write!(self.stdin, "Content-Length: {}\r\n\r\n{}", body.len(), body).unwrap();
        self.stdin.flush().unwrap();
    }

    fn recv(&mut self) -> Value {
        let mut len: Option<usize> = None;
        loop {
            let mut line = String::new();
            let n = self.stdout.read_line(&mut line).unwrap();
            assert!(n > 0, "server closed stdout");
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some(rest) = trimmed.strip_prefix("Content-Length:") {
                len = Some(rest.trim().parse().unwrap());
            }
        }
        let len = len.expect("Content-Length header");
        let mut buf = vec![0u8; len];
        self.stdout.read_exact(&mut buf).unwrap();
        serde_json::from_slice(&buf).unwrap()
    }

    fn request(&mut self, id: i64, method: &str, params: Value) -> Value {
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }));
        loop {
            let msg = self.recv();
            if msg.get("id").and_then(|v| v.as_i64()) == Some(id) {
                return msg;
            }
        }
    }

    fn notify(&mut self, method: &str, params: Value) {
        self.send(&json!({ "jsonrpc": "2.0", "method": method, "params": params }));
    }
}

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

#[test]
fn lsp_session_over_stdio() {
    let mut c = Client::start();
    let uri = "file:///session.hx";

    // initialize
    let init = c.request(1, "initialize", json!({ "processId": null, "rootUri": null, "capabilities": {} }));
    let caps = &init["result"]["capabilities"];
    assert_eq!(caps["hoverProvider"], true);
    assert_eq!(caps["definitionProvider"], true);
    assert_eq!(caps["documentSymbolProvider"], true);
    assert_eq!(caps["textDocumentSync"], 1);
    c.notify("initialized", json!({}));

    // didOpen → publishDiagnostics with the two rungs as hints
    c.notify(
        "textDocument/didOpen",
        json!({ "textDocument": { "uri": uri, "languageId": "helix", "version": 1, "text": DOC } }),
    );
    let diags_msg = c.recv();
    assert_eq!(diags_msg["method"], "textDocument/publishDiagnostics");
    assert_eq!(diags_msg["params"]["uri"], uri);
    let diags = diags_msg["params"]["diagnostics"].as_array().unwrap();
    assert_eq!(diags.len(), 2, "{diags:?}");
    assert_eq!(diags[0]["severity"], 4);
    assert!(diags[0]["message"].as_str().unwrap().contains("requires #1"));
    assert!(diags[1]["message"].as_str().unwrap().contains("ensures #1: VERIFIED"));
    assert_eq!(diags[1]["code"], "VERIFIED");

    // hover on the call site of `total` (line 10, character 7)
    let hover = c.request(
        2,
        "textDocument/hover",
        json!({ "textDocument": { "uri": uri }, "position": { "line": 10, "character": 7 } }),
    );
    let md = hover["result"]["contents"]["value"].as_str().unwrap();
    assert!(md.contains("def total(a, n)"), "{md}");
    assert!(md.contains("@requires(n >= 0)"), "{md}");
    assert!(md.contains("@ensures(result == sum(i, 0, n, a[i]))"), "{md}");
    assert!(md.contains("ensures #1 VERIFIED"), "{md}");

    // go-to-definition on the same call site
    let def = c.request(
        3,
        "textDocument/definition",
        json!({ "textDocument": { "uri": uri }, "position": { "line": 10, "character": 7 } }),
    );
    assert_eq!(def["result"]["uri"], uri);
    assert_eq!(def["result"]["range"]["start"]["line"], 2);
    assert_eq!(def["result"]["range"]["start"]["character"], 4);
    assert_eq!(def["result"]["range"]["end"]["character"], 9);

    // document symbols
    let syms = c.request(4, "textDocument/documentSymbol", json!({ "textDocument": { "uri": uri } }));
    let arr = syms["result"].as_array().unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["name"], "total");
    assert_eq!(arr[0]["kind"], 12);

    // didChange to a syntax error → an Error diagnostic
    c.notify(
        "textDocument/didChange",
        json!({
            "textDocument": { "uri": uri, "version": 2 },
            "contentChanges": [{ "text": "def f(:\n    pass\n" }],
        }),
    );
    let diags_msg = c.recv();
    let diags = diags_msg["params"]["diagnostics"].as_array().unwrap();
    assert_eq!(diags.len(), 1);
    assert_eq!(diags[0]["severity"], 1);
    assert!(diags[0]["message"].as_str().unwrap().contains("expected a parameter name"));

    // shutdown + exit
    let shutdown = c.request(5, "shutdown", json!(null));
    assert!(shutdown["result"].is_null());
    c.notify("exit", json!(null));
    let status = c.child.wait().expect("wait");
    assert!(status.success(), "lsp exited with {status}");
}
