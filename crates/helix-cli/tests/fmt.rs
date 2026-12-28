//! G2: the `helix fmt` command — in place, --check, --stdout, and refusal of
//! invalid programs.

use std::path::PathBuf;
use std::process::Command;

fn helix() -> Command {
    Command::new(env!("CARGO_BIN_EXE_helix"))
}

fn temp_file(name: &str, content: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("helix-fmt-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join(format!("{name}.hx"));
    std::fs::write(&path, content).expect("write");
    path
}

const MESSY: &str = "def f(a,b):\n  x=a+b\n  return x\n\n\nprint( f(1,2) )\n";
const CLEAN: &str = "def f(a, b):\n    x = a + b\n    return x\n\nprint(f(1, 2))\n";

#[test]
fn fmt_stdout_prints_canonical_source() {
    let path = temp_file("stdout", MESSY);
    let out = helix().arg("fmt").arg("--stdout").arg(&path).output().expect("helix fmt");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), CLEAN);
    // --stdout does not modify the file.
    assert_eq!(std::fs::read_to_string(&path).unwrap(), MESSY);
}

#[test]
fn fmt_in_place_and_check() {
    let path = temp_file("inplace", MESSY);
    let check = helix().arg("fmt").arg("--check").arg(&path).output().expect("check");
    assert_eq!(check.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&check.stderr).contains("is not formatted"));

    let run = helix().arg("fmt").arg(&path).output().expect("fmt");
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), CLEAN);

    let check = helix().arg("fmt").arg("--check").arg(&path).output().expect("check");
    assert!(check.status.success());

    // Formatting in place is idempotent.
    let again = helix().arg("fmt").arg(&path).output().expect("fmt again");
    assert!(again.status.success());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), CLEAN);

    // The formatted program runs identically.
    let run = helix().arg("run").arg(&path).output().expect("run");
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(String::from_utf8_lossy(&run.stdout), "3\n");
}

#[test]
fn fmt_refuses_syntax_errors_with_the_normal_diagnostic() {
    let path = temp_file("bad", "def f(:\n    pass\n");
    let out = helix().arg("fmt").arg(&path).output().expect("fmt bad");
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("error["), "{err}");
    assert!(err.contains("-->"), "{err}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "def f(:\n    pass\n");
}
