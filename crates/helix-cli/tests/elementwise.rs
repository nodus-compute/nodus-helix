//! I1a: exact elementwise loops over arrays run in the raw-buffer helper by
//! default (no flag, no tolerance gate); the output is byte-identical to
//! the scalar native loop (`HELIX_NO_ARRAY_HELPERS=1`) and the evaluator.

use std::process::Command;

fn helix() -> Command {
    Command::new(env!("CARGO_BIN_EXE_helix"))
}

const EW: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0)
def saxpy(a, b, s, n):
    out = zeros(n)
    i = 0
    while i < n:
        out[i] = a[i] * s + b[i]
        i = i + 1
    return out

@requires(len(a) == n and len(b) == n and n >= 0)
def add(a, b, n):
    out = zeros(n)
    i = 0
    while i < n:
        out[i] = a[i] + b[i]
        i = i + 1
    return out

@requires(len(a) == n and n >= 0)
def scale(a, n):
    out = zeros(n)
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out

n = 64
xs = zeros(n)
ys = zeros(n)
i = 0
while i < n:
    xs[i] = ((i * 13) % 29) * 0.1 - 1.4
    ys[i] = ((i * 7) % 23) * 0.07 + 0.3
    i = i + 1
print(saxpy(xs, ys, 1.5, n))
print(add(xs, ys, n))
print(scale(xs, n))
";

#[test]
fn elementwise_helper_is_default_exact_and_labeled() {
    let dir = std::env::temp_dir().join(format!("helix-i1a-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let prog = dir.join("ew.hx");
    std::fs::write(&prog, EW).expect("write");
    let eval = helix().arg("run").arg(&prog).output().expect("evaluator");
    assert!(eval.status.success());
    let vm = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env("HELIX_NATIVE_DEBUG", "1")
        .output()
        .expect("vm");
    assert!(vm.status.success());
    let dbg = String::from_utf8_lossy(&vm.stderr);
    assert!(dbg.contains("elementwise array loop"), "helper not taken:\n{dbg}");
    assert_eq!(vm.stdout, eval.stdout, "default path must be byte-identical");
    let scalar = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env("HELIX_NO_ARRAY_HELPERS", "1")
        .output()
        .expect("scalar");
    assert!(scalar.status.success());
    assert_eq!(vm.stdout, scalar.stdout, "helper vs scalar loop must be byte-identical");
    let _ = std::fs::remove_file(&prog);
}
