//! I1b: integer reductions reassociate only where the overflow discharge
//! proves the sum cannot overflow i64 under the function's contracts. The
//! discharged loop runs the vectorized integer helper (labeled); unproved
//! loops stay scalar; both are byte-identical to the evaluator.

use std::process::Command;

fn helix() -> Command {
    Command::new(env!("CARGO_BIN_EXE_helix"))
}

const PROVED: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0 and n <= 1000000)
@requires(forall(i, 0, n, a[i] >= 0 and a[i] <= 1000 and b[i] >= 0 and b[i] <= 1000))
def dot_int(a, b, n):
    acc = 0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

xs = [0] * 64
ys = [0] * 64
i = 0
while i < 64:
    xs[i] = (i * 7) % 13
    ys[i] = (i * 5) % 11
    i = i + 1
print(dot_int(xs, ys, 64))
";

const UNPROVED: &str = "\
def dot_plain(a, b, n):
    acc = 0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

xs = [0] * 64
ys = [0] * 64
i = 0
while i < 64:
    xs[i] = (i * 7) % 13
    ys[i] = (i * 5) % 11
    i = i + 1
print(dot_plain(xs, ys, 64))
";

fn write(name: &str, src: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("helix-i1b-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let p = dir.join(name);
    std::fs::write(&p, src).expect("write");
    p
}

#[test]
fn proved_integer_reduction_is_vectorized_and_byte_identical() {
    let prog = write("proved.hx", PROVED);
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
    assert!(
        dbg.contains("int axpy vectorized loop") && dbg.contains("overflow discharged"),
        "vectorized integer path not taken:\n{dbg}"
    );
    assert_eq!(vm.stdout, eval.stdout, "discharged path must be byte-identical");
    let nonative = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env("HELIX_NO_NATIVE", "1")
        .output()
        .expect("no native");
    assert!(nonative.status.success());
    assert_eq!(vm.stdout, nonative.stdout);
    let _ = std::fs::remove_file(&prog);
}

#[test]
fn unproved_integer_reduction_stays_scalar_and_byte_identical() {
    let prog = write("unproved.hx", UNPROVED);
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
    assert!(
        !dbg.contains("int axpy vectorized loop"),
        "unproved loop must stay scalar:\n{dbg}"
    );
    assert!(dbg.contains("integer reduction stays scalar"), "{dbg}");
    assert_eq!(vm.stdout, eval.stdout);
    let _ = std::fs::remove_file(&prog);
}
