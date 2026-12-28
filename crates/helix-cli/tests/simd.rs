//! C2: the vectorized (reassociated) axpy loop is opt-in and labeled.
//! Default: the native path is scalar and byte-identical to the evaluator.
//! With HELIX_SIMD_REASSOC=1: the counted dot loop runs in the vectorized
//! helper (four accumulators, reassociated sum), so the result is compared
//! with a tolerance (max relative error < 1e-12), never claimed byte-identical.

use std::path::PathBuf;
use std::process::Command;

fn helix() -> Command {
    Command::new(env!("CARGO_BIN_EXE_helix"))
}

const DOT: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0)
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

n = 1024
xs = [0.0] * n
ys = [0.0] * n
i = 0
while i < n:
    xs[i] = ((i * 13) % 29) * 0.1 - 1.4
    ys[i] = ((i * 7) % 23) * 0.07 + 0.3
    i = i + 1
print(dot(xs, ys, n))
";

fn write_prog(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("helix-c2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let p = dir.join(name);
    std::fs::write(&p, DOT).expect("write program");
    p
}

#[test]
fn default_path_is_scalar_and_byte_identical() {
    let prog = write_prog("dot_default.hx");
    let eval = helix().arg("run").arg(&prog).output().expect("evaluator");
    assert!(eval.status.success());
    let vm = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env_remove("HELIX_SIMD_REASSOC")
        .output()
        .expect("vm");
    assert!(vm.status.success());
    assert_eq!(vm.stdout, eval.stdout, "default native path must stay byte-identical");
    let _ = std::fs::remove_file(&prog);
}

#[test]
fn reassoc_path_is_opt_in_and_tolerance_only() {
    let prog = write_prog("dot_reassoc.hx");
    let scalar = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env_remove("HELIX_SIMD_REASSOC")
        .output()
        .expect("scalar");
    assert!(scalar.status.success());
    let reassoc = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env("HELIX_SIMD_REASSOC", "1")
        .env("HELIX_NATIVE_DEBUG", "1")
        .output()
        .expect("reassoc");
    assert!(reassoc.status.success(), "reassoc run failed:\n{}", String::from_utf8_lossy(&reassoc.stderr));
    let dbg = String::from_utf8_lossy(&reassoc.stderr);
    assert!(
        dbg.contains("axpy vectorized loop"),
        "vectorized path was not taken:\n{dbg}"
    );
    let a: f64 = String::from_utf8_lossy(&scalar.stdout).trim().parse().expect("scalar float");
    let b: f64 = String::from_utf8_lossy(&reassoc.stdout).trim().parse().expect("reassoc float");
    let rel = (a - b).abs() / a.abs().max(b.abs()).max(1e-300);
    assert!(rel < 1e-12, "reassociated dot differs beyond tolerance: {a} vs {b} (rel {rel:e})");
    let _ = std::fs::remove_file(&prog);
}

const ARR_DOT: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0)
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

n = 1024
xs = zeros(n)
ys = zeros(n)
i = 0
while i < n:
    xs[i] = ((i * 13) % 29) * 0.1 - 1.4
    ys[i] = ((i * 7) % 23) * 0.07 + 0.3
    i = i + 1
print(dot(xs, ys, n))
";

#[test]
fn array_dot_vectorized_path_is_opt_in_and_tolerance_only() {
    let dir = std::env::temp_dir().join(format!("helix-d2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let prog = dir.join("arr_dot.hx");
    std::fs::write(&prog, ARR_DOT).expect("write");
    let scalar = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env_remove("HELIX_SIMD_REASSOC")
        .output()
        .expect("scalar");
    assert!(scalar.status.success());
    let reassoc = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env("HELIX_SIMD_REASSOC", "1")
        .env("HELIX_NATIVE_DEBUG", "1")
        .output()
        .expect("reassoc");
    assert!(reassoc.status.success());
    let dbg = String::from_utf8_lossy(&reassoc.stderr);
    assert!(dbg.contains("axpy vectorized loop"), "vectorized path not taken:\n{dbg}");
    let a: f64 = String::from_utf8_lossy(&scalar.stdout).trim().parse().expect("scalar float");
    let b: f64 = String::from_utf8_lossy(&reassoc.stdout).trim().parse().expect("reassoc float");
    let rel = (a - b).abs() / a.abs().max(b.abs()).max(1e-300);
    assert!(rel < 1e-12, "reassociated array dot differs beyond tolerance: {a} vs {b} (rel {rel:e})");
    let _ = std::fs::remove_dir_all(&dir);
}
