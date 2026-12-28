//! G3: the `helix repl` command over piped stdin — the same evaluator as
//! `helix run`, live contract checks, verification status per definition,
//! multiline input, and errors that never end the session.

use std::io::Write;
use std::process::{Command, Stdio};

fn run_repl(input: &str) -> (i32, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_helix"))
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn helix repl");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(input.as_bytes())
        .expect("write stdin");
    let out = child.wait_with_output().expect("wait");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
    )
}

#[test]
fn repl_evaluates_expressions_and_keeps_state() {
    let (code, out, err) = run_repl("1 + 2\nx = 10\nx * 2\nprint(\"hi\")\n:quit\n");
    assert_eq!(code, 0, "{err}");
    assert_eq!(out, "3\n20\nhi\n");
    assert_eq!(err, "");
}

#[test]
fn repl_multiline_definition_with_contracts() {
    let input = "\
@requires(n >= 0)
@ensures(result == sum(i, 0, n, a[i]))
def total(a, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i]
        i = i + 1
    return acc

total([1.0, 2.0, 3.0], 3)
total([1.0, 2.0, 3.0], -1)
:quit
";
    let (code, out, err) = run_repl(input);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("total: requires #1"), "{out}");
    assert!(out.contains("ensures #1 VERIFIED"), "{out}");
    assert!(out.contains("6.0\n"), "{out}");
    // The second call violates the requires clause; the session continues.
    assert!(err.contains("error[contract-violation]"), "{err}");
    assert!(err.contains("requires #1 of 'total' failed"), "{err}");
}

#[test]
fn repl_survives_errors_and_continues() {
    let input = "x = = 1\n1 / 0\nmissing\nprint(\"alive\")\n:quit\n";
    let (code, out, err) = run_repl(input);
    assert_eq!(code, 0, "{err}");
    assert_eq!(out, "alive\n");
    assert!(err.contains("error[syntax]"), "{err}");
    assert!(err.contains("error[zero-division]"), "{err}");
    assert!(err.contains("error[name]"), "{err}");
}

#[test]
fn repl_help_and_clear() {
    let (code, out, err) = run_repl("x = 5\n:help\n:clear\nx\n:quit\n");
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("helix repl"), "{out}");
    assert!(out.contains("(session cleared)"), "{out}");
    assert!(err.contains("name 'x' is not defined"), "{err}");
}

#[test]
fn repl_eof_evaluates_pending_input() {
    let (code, out, err) = run_repl("def f(x):\n    return x + 1\n\nf(41)\n");
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("42\n"), "{out}");
}
