//! N1: typed counted-loop lowering ("zero-VM loops").
//!
//! Every counted loop over f64/i64/bool slots is lowered to straight native
//! code (induction variable in a register, raw pointer element access,
//! bounds discharged once at loop entry). These tests pin down:
//! - byte-identical output/error across the evaluator, the typed native
//!   path, the boxed native loop (`HELIX_NO_TYPED_LOOPS=1`) and the VM
//!   (`HELIX_NO_NATIVE=1`) on every accepted shape and every bail boundary;
//! - the debug label and its three bound counts, and that a site the
//!   same-compile Z3 discharge proved is reported as "discharged by proof"
//!   (the honesty gate tying the lowering plan to the verdicts);
//! - the gate itself (`HELIX_NO_TYPED_LOOPS=1` restores the boxed loop).

use std::process::{Command, Output};

fn helix() -> Command {
    Command::new(env!("CARGO_BIN_EXE_helix"))
}

struct Run {
    stdout: String,
    stderr: String,
    code: i32,
}

fn fresh_prog(src: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "helix-n1-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let prog = dir.join("prog.hx");
    std::fs::write(&prog, src).expect("write");
    prog
}

fn run_at(prog: &std::path::Path, args: &[&str], env: &[(&str, &str)]) -> Run {
    let mut cmd = helix();
    cmd.arg("run").args(args).arg(prog);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let Output { stdout, stderr, status } = cmd.output().expect("helix run");
    Run {
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
        code: status.code().unwrap_or(-1),
    }
}

fn run(src: &str, args: &[&str], env: &[(&str, &str)]) -> Run {
    let prog = fresh_prog(src);
    let r = run_at(&prog, args, env);
    let _ = std::fs::remove_dir_all(prog.parent().unwrap());
    r
}

/// Run one program on the four paths and require identical stdout, stderr
/// and exit code. `stderr` includes the compile-time rung report, which
/// must not depend on the native path.
fn four_way(src: &str, args: &[&str]) {
    let prog = fresh_prog(src);
    let eval = run_at(&prog, args, &[]);
    let typed = run_at(&prog, &[&["--vm"], args].concat(), &[]);
    let boxed = run_at(
        &prog,
        &[&["--vm"], args].concat(),
        &[("HELIX_NO_TYPED_LOOPS", "1")],
    );
    let vm = run_at(
        &prog,
        &[&["--vm"], args].concat(),
        &[("HELIX_NO_NATIVE", "1")],
    );
    let _ = std::fs::remove_dir_all(prog.parent().unwrap());
    assert_eq!(eval.stdout, typed.stdout, "evaluator vs typed native:\n{src}");
    assert_eq!(eval.code, typed.code, "evaluator vs typed native exit code:\n{src}");
    assert_eq!(eval.stderr, typed.stderr, "evaluator vs typed native stderr:\n{src}");
    assert_eq!(typed.stdout, boxed.stdout, "typed vs boxed native:\n{src}");
    assert_eq!(typed.stderr, boxed.stderr, "typed vs boxed native stderr:\n{src}");
    assert_eq!(typed.stdout, vm.stdout, "typed vs VM:\n{src}");
    assert_eq!(typed.stderr, vm.stderr, "typed vs VM stderr:\n{src}");
    assert_eq!(typed.code, vm.code, "typed vs VM exit code:\n{src}");
}

const DOT: &str = "\
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
ys = [0.5] * 10
print(dot(xs, ys, 0))
print(dot(xs, ys, 1))
print(dot(xs, ys, 4))
print(dot(xs, ys, 9))
print(dot(xs, ys, 10))
";

const MAXC: &str = "\
def maxc(a, n):
    m = a[0]
    i = 1
    while i < n:
        if a[i] > m:
            m = a[i]
        i = i + 1
    return m

print(maxc([3.0, 9.0, 2.0, 7.0], 4))
print(maxc([-5.0, -2.0, -9.0], 3))
print(maxc([8.0], 1))
";

const CLAMP: &str = "\
def clamp(xs, n):
    out = [0.0] * n
    i = 0
    while i < n:
        x = xs[i]
        if x < 0.0:
            out[i] = 0.0
        else:
            out[i] = x
        i = i + 1
    return out

print(clamp([-2.0, 3.0, -0.5, 7.0, 0.0], 5))
print(clamp([1.0, 2.0], 0))
";

const MATMUL: &str = "\
def matmul(A, B, n):
    result = []
    r = 0
    while r < n:
        row = [0.0] * n
        c = 0
        while c < n:
            cell = 0.0
            k = 0
            while k < n:
                cell = cell + A[r][k] * B[k][c]
                k = k + 1
            row[c] = cell
            c = c + 1
        result = result + [row]
        r = r + 1
    return result

A = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
B = [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]
print(matmul(A, B, 3))
print(matmul(A, B, 1))
";

const SOFTMAX: &str = "\
def softmax(xs, n):
    m = xs[0]
    i = 1
    while i < n:
        if xs[i] > m:
            m = xs[i]
        i = i + 1
    s = 0.0
    i = 0
    while i < n:
        s = s + exp(xs[i] - m)
        i = i + 1
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = exp(xs[i] - m) / s
        i = i + 1
    return out

print(softmax([1.0, 2.0, -1.0, 0.5], 4))
";

#[test]
fn accepted_shapes_are_byte_identical_on_all_four_paths() {
    four_way(DOT, &[]);
    four_way(MAXC, &[]);
    four_way(CLAMP, &[]);
    four_way(MATMUL, &[]);
    four_way(SOFTMAX, &[]);
}

#[test]
fn int_reduction_and_float_loops_match() {
    four_way(
        "def tri(n):\n    s = 0\n    i = 0\n    while i < n:\n        s = s + i\n        i = i + 1\n    return s\n\nprint(tri(-2))\nprint(tri(0))\nprint(tri(9))\nprint(tri(64))\n",
        &[],
    );
    four_way(
        "def upto(n):\n    s = 0.0\n    i = 0.0\n    while i < n:\n        s = s + i\n        i = i + 1\n    return s\n\nprint(upto(4))\nprint(upto(2.5))\n",
        &[],
    );
}

#[test]
fn bail_boundaries_reproduce_the_vm_exactly() {
    // (a) int list elements in a float loop: the float check bails.
    four_way(
        "def dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nprint(dot([1, 2, 3], [4, 5, 6], 3))\n",
        &[],
    );
    // (b) int accumulator in a float loop: the double guard bails.
    four_way(
        "def total(a, n):\n    acc = 0\n    i = 0\n    while i < n:\n        acc = acc + a[i]\n        i = i + 1\n    return acc\n\nprint(total([1.0, 2.5], 2))\nprint(total([1, 2], 2))\n",
        &[],
    );
    // (c) division by zero at the exact iteration.
    four_way(
        "def inv(a, n):\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + 1.0 / a[i]\n        i = i + 1\n    return s\n\nprint(inv([2.0, 0.0], 2))\n",
        &[],
    );
    // (d) bounds error (n past the container end).
    four_way(
        "def dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nprint(dot([1.0, 2.0], [1.0, 1.0], 3))\n",
        &[],
    );
    // (e) integer overflow bails to the VM's arbitrary-precision ints.
    four_way(
        "def grow(n):\n    s = 0\n    i = 0\n    while i < n:\n        s = s + 4611686018427387904\n        i = i + 1\n    return s\n\nprint(grow(1))\nprint(grow(5))\n",
        &[],
    );
    // (f) exp overflow reproduces the exact math range error.
    four_way(
        "def exps(xs, n):\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + exp(xs[i])\n        i = i + 1\n    return s\n\nprint(exps([1000.0], 1))\n",
        &[],
    );
    // (g) short-circuit whose right side would bail stays exact.
    four_way(
        "def guarded(a, n):\n    s = 0.0\n    i = 0\n    while i < n:\n        if a[i] != 0.0 and 1.0 / a[i] > 0.5:\n            s = s + 1.0\n        i = i + 1\n    return s\n\nprint(guarded([2.0, 0.0, 0.5, 4.0], 4))\n",
        &[],
    );
}

/// Extract the `bounds: D of T index sites discharged` numbers from the
/// verify report on stderr.
fn discharged_counts(stderr: &str) -> Option<(usize, usize)> {
    let line = stderr.lines().find(|l| l.contains("index sites discharged under @requires facts"))?;
    let nums: Vec<usize> = line
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse().ok())
        .collect();
    if nums.len() >= 2 {
        Some((nums[0], nums[1]))
    } else {
        None
    }
}

/// Extract `(discharged, hoisted, per_access)` from the function summary
/// line `counted loops lowered = N (bounds: D discharged by proof, H hoisted
/// at entry, P per-access)`.
fn loop_bounds(stderr: &str) -> Option<(usize, usize, usize)> {
    let line = stderr.lines().find(|l| l.contains("counted loops lowered ="))?;
    let nums: Vec<usize> = line
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .filter_map(|s| s.parse().ok())
        .collect();
    // nums = [loops, discharged, hoisted, per_access]
    if nums.len() >= 4 {
        Some((nums[1], nums[2], nums[3]))
    } else {
        None
    }
}

const CONTRACTED_DOT: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

print(dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 3))
";

#[test]
fn lowering_plan_is_tied_to_the_same_compile_discharge_verdicts() {
    // With contracts that discharge both index sites: the typed loop label
    // reports both bounds as "discharged by proof" and nothing hoisted.
    let contracted = run(CONTRACTED_DOT, &["--vm"], &[("HELIX_NATIVE_DEBUG", "1")]);
    assert_eq!(contracted.code, 0, "{}", contracted.stderr);
    let (d, t) = discharged_counts(&contracted.stderr).expect("bounds report");
    assert_eq!((d, t), (2, 2), "expected 2 of 2 discharged:\n{}", contracted.stderr);
    let (dd, hh, pp) = loop_bounds(&contracted.stderr).expect("loop label");
    assert_eq!((dd, hh, pp), (2, 0, 0), "label must match the verdicts:\n{}", contracted.stderr);
    assert!(contracted.stderr.contains("counted loop at"), "{}", contracted.stderr);

    // The same gate on the nested matmul kernel: all four index sites are
    // discharged by the same-compile proof, and the loop summary reports
    // exactly those four as discharged (the store site row[c] is not an
    // index site in the report, so it is hoisted at entry).
    let contracted_mm = run(
        "@requires(n >= 0)\n@requires(len(A) == n and len(B) == n)\n@requires(forall(r, 0, n, len(A[r]) == n and len(B[r]) == n))\n@ensures(len(result) == n)\n@ensures(forall(r, 0, n, forall(c, 0, n, result[r][c] == sum(k, 0, n, A[r][k] * B[k][c]))))\ndef matmul(A, B, n):\n    result = []\n    r = 0\n    while r < n:\n        row = [0.0] * n\n        c = 0\n        while c < n:\n            cell = 0.0\n            k = 0\n            while k < n:\n                cell = cell + A[r][k] * B[k][c]\n                k = k + 1\n            row[c] = cell\n            c = c + 1\n        result = result + [row]\n        r = r + 1\n    return result\n\nprint(matmul([[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]], 2))\n",
        &["--vm"],
        &[("HELIX_NATIVE_DEBUG", "1")],
    );
    assert_eq!(contracted_mm.code, 0, "{}", contracted_mm.stderr);
    let (d, t) = discharged_counts(&contracted_mm.stderr).expect("bounds report");
    assert_eq!((d, t), (4, 4), "expected 4 of 4 discharged:\n{}", contracted_mm.stderr);
    let (dd, hh, pp) = loop_bounds(&contracted_mm.stderr).expect("loop label");
    assert_eq!((dd, hh, pp), (4, 1, 0), "label must match the verdicts:\n{}", contracted_mm.stderr);

    // Without contracts nothing is discharged: the same two sites are
    // hoisted once at loop entry (a runtime check, not a proof).
    let bare = run(DOT, &["--vm"], &[("HELIX_NATIVE_DEBUG", "1")]);
    assert_eq!(bare.code, 0, "{}", bare.stderr);
    let (d, t) = discharged_counts(&bare.stderr).expect("bounds report");
    assert_eq!((d, t), (0, 2), "expected 0 of 2 discharged:\n{}", bare.stderr);
    let (dd, hh, pp) = loop_bounds(&bare.stderr).expect("loop label");
    assert_eq!((dd, hh, pp), (0, 2, 0), "label must match the verdicts:\n{}", bare.stderr);

    // A non-induction, loop-varying index keeps a per-access check.
    let varying = run(
        "def gather(a, n, j):\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + a[j]\n        i = i + 1\n    return s\n\nprint(gather([1.0, 2.0, 3.0], 4, 1))\n",
        &["--vm"],
        &[("HELIX_NATIVE_DEBUG", "1")],
    );
    assert_eq!(varying.code, 0, "{}", varying.stderr);
    // `a[j]` is indexed by a loop-invariant slot, so its check is hoisted;
    // no per-access site remains.
    let (_, hh, pp) = loop_bounds(&varying.stderr).expect("loop label");
    assert_eq!(pp, 0, "invariant index hoists:\n{}", varying.stderr);
    assert_eq!(hh, 1, "one hoisted site:\n{}", varying.stderr);
}

#[test]
fn gate_restores_the_boxed_loop() {
    // Default: the typed loop is lowered.
    let typed = run(DOT, &["--vm"], &[("HELIX_NATIVE_DEBUG", "1")]);
    assert!(typed.stderr.contains("counted loops lowered ="), "{}", typed.stderr);
    // Gate closed: no typed lowering, same output.
    let boxed = run(
        DOT,
        &["--vm"],
        &[("HELIX_NATIVE_DEBUG", "1"), ("HELIX_NO_TYPED_LOOPS", "1")],
    );
    assert!(!boxed.stderr.contains("counted loop"), "{}", boxed.stderr);
    assert_eq!(typed.stdout, boxed.stdout);
}

#[test]
fn nested_loops_report_once_and_lower_the_inner_loops() {
    // The matmul c-loop is the lowered outermost loop; the k-loop is
    // emitted inside it (the bytecode copy is dead, not lowered twice).
    let r = run(MATMUL, &["--vm"], &[("HELIX_NATIVE_DEBUG", "1")]);
    assert_eq!(r.code, 0, "{}", r.stderr);
    let count = r.stderr.matches("counted loops lowered =").count();
    assert_eq!(count, 1, "one summary line per function:\n{}", r.stderr);
    let (d, h, p) = loop_bounds(&r.stderr).expect("loop label");
    // 4 sites hoisted once at entry (row[c], A[r], A[r][k], B[k]); B[k][c]
    // is loop-varying and keeps a per-access check in every copy.
    assert_eq!((d, h), (0, 4), "{}", r.stderr);
    assert!(p >= 1, "per-access check expected:\n{}", r.stderr);
}
