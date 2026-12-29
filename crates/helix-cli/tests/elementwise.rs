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

// K2: counted elementwise loops over list outputs. The compile log labels
// the accept/reject boundary (fresh unshared output list vs parameter,
// alias, captured, or unknown origin), the raw-buffer list helper runs the
// accepted loops by default, and every loop stays byte-identical to the
// evaluator and the scalar path (including the runtime bails: non-float
// elements, zero divisors, bounds errors).
const K2_PROG: &str = "\
def scale(a, n):
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out

def add(a, b, n):
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = a[i] + b[i]
        i = i + 1
    return out

def inplace(a, n):
    i = 0
    while i < n:
        a[i] = a[i] * 2.0
        i = i + 1
    return a

def shared(a, n):
    out = [0.0] * n
    alias = out
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out

def captured(a, n):
    out = [0.0] * n
    rows = [] + [out]
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out

def fromcall(a, n):
    out = scale(a, n)
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out

def selftwice(n):
    xs = [1.0] * n
    i = 0
    while i < n:
        xs[i] = xs[i] * 2.0
        i = i + 1
    return xs

def arr_scale(a, n):
    out = zeros(n)
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out

n = 64
xs = [0.0] * n
ys = [0.0] * n
i = 0
while i < n:
    xs[i] = ((i * 13) % 29) * 0.1 - 1.4
    ys[i] = ((i * 7) % 23) * 0.07 + 0.3
    i = i + 1
print(scale(xs, n))
print(add(xs, ys, n))
print(inplace(xs, n))
print(shared(xs, n))
print(captured(xs, n))
print(fromcall(xs, n))
print(selftwice(4))
print(scale([1, 2, 3], 3))
zs = zeros(n)
print(arr_scale(zs, n))
";

#[test]
fn k2_list_elementwise_boundary_is_labeled_and_byte_identical() {
    let dir = std::env::temp_dir().join(format!("helix-k2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let prog = dir.join("k2.hx");
    std::fs::write(&prog, K2_PROG).expect("write");
    let eval = helix().arg("run").arg(&prog).output().expect("evaluator");
    assert!(eval.status.success(), "eval failed: {}", String::from_utf8_lossy(&eval.stderr));
    let vm = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env("HELIX_NATIVE_DEBUG", "1")
        .output()
        .expect("vm");
    assert!(vm.status.success(), "vm failed: {}", String::from_utf8_lossy(&vm.stderr));
    let err = String::from_utf8_lossy(&vm.stderr);
    // Accept boundary: fresh, unshared local lists run the raw-buffer helper.
    assert!(
        err.contains("raw-buffer list loop (fresh unshared list 'out')"),
        "accepted list loop label missing:\n{err}"
    );
    assert!(
        err.contains("raw-buffer list loop (fresh unshared list 'xs')"),
        "in-place fresh list label missing:\n{err}"
    );
    assert!(err.contains("list elementwise: 3 of 7 loops on the raw-buffer path"), "summary label wrong:\n{err}");
    // Reject boundary: each shared/aliased/captured/unknown output is labeled.
    assert!(
        err.contains("list loop stays scalar (output 'a' is a parameter (aliased argument))"),
        "parameter output label missing:\n{err}"
    );
    assert!(
        err.contains("list loop stays scalar (output 'out' is shared (aliased by another name))"),
        "shared output label missing:\n{err}"
    );
    assert!(
        err.contains("list loop stays scalar (output 'out' is captured (stored in another list or passed to a call))"),
        "captured output label missing:\n{err}"
    );
    assert!(
        err.contains("list loop stays scalar (output 'out' is not a proven fresh local list)"),
        "unknown-origin label missing:\n{err}"
    );
    // The array loop is not a list site (the array helper owns it).
    assert!(err.contains("native: elementwise array loop"), "array loop label missing:\n{err}");
    assert!(
        err.matches("native: elementwise list loop").count() >= 3,
        "list helper not taken for the accepted loops:\n{err}"
    );
    assert_eq!(vm.stdout, eval.stdout, "K2 list path must be byte-identical to the evaluator");
    let scalar = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env("HELIX_NO_ARRAY_HELPERS", "1")
        .output()
        .expect("scalar");
    assert!(scalar.status.success());
    assert_eq!(vm.stdout, scalar.stdout, "K2 list helper vs scalar loops must be byte-identical");
    let vm_only = helix()
        .arg("run")
        .arg("--vm")
        .arg(&prog)
        .env("HELIX_NO_NATIVE", "1")
        .output()
        .expect("vm only");
    assert!(vm_only.status.success());
    assert_eq!(vm.stdout, vm_only.stdout, "K2 list helper vs bytecode VM must be byte-identical");
    // `helix verify` shows the same list-elementwise report.
    let verify = helix().arg("verify").arg(&prog).output().expect("verify");
    assert!(verify.status.success());
    let vout = String::from_utf8_lossy(&verify.stdout);
    assert!(vout.contains("list elementwise: 3 of 7 loops on the raw-buffer path"), "verify report missing:\n{vout}");
    let _ = std::fs::remove_file(&prog);
}

#[test]
fn k2_list_elementwise_errors_match_the_vm() {
    let cases = [
        // Non-float element in a list input: pre-scan bails to the VM error.
        "def scale(a, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(scale([\"a\"], 1))\n",
        // Zero divisor in a list input: divisor pre-scan bails, no writes.
        "def div(a, b, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] / b[i]\n        i = i + 1\n    return out\n\nprint(div([1.0, 2.0], [1.0, 0.0], 2))\n",
        // Bounds error in a list loop (n larger than the input list).
        "def scale(a, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(scale([1.0, 2.0], 3))\n",
    ];
    let dir = std::env::temp_dir().join(format!("helix-k2-err-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    for (i, src) in cases.iter().enumerate() {
        let prog = dir.join(format!("err{i}.hx"));
        std::fs::write(&prog, src).expect("write");
        let eval = helix().arg("run").arg(&prog).output().expect("eval");
        let vm = helix().arg("run").arg("--vm").arg(&prog).output().expect("vm");
        assert!(!eval.status.success(), "case {i}: evaluator should fail");
        assert!(!vm.status.success(), "case {i}: VM should fail");
        assert_eq!(vm.stdout, eval.stdout, "case {i}: stdout differs");
        // The runtime error line is identical (the compile log precedes it).
        let tail = |bytes: &[u8]| -> String {
            let text = String::from_utf8_lossy(bytes).to_string();
            match text.find("error[") {
                Some(p) => text[p..].to_string(),
                None => text,
            }
        };
        assert_eq!(tail(&vm.stderr), tail(&eval.stderr), "case {i}: error differs");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
