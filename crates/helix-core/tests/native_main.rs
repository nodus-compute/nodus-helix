//! Wave H tests: the module chunk (driver loop) compiles to native code and
//! calls eligible functions directly; anything outside the native subset
//! bails to the VM at a statement boundary with the globals synced, and the
//! observable result (output or error) matches the evaluator.

mod common;

use common::run_pair;
use helix_core::compile::{compile, compile_with_verified};
use helix_core::error::ClauseKind;
use helix_core::interp::{collecting_sink, Limits};
use helix_core::native;
use helix_core::verify::VerifiedClauses;
use helix_core::{run_source_with_verified, Backend};

fn main_is_native(src: &str) -> bool {
    let program = common::parse(src);
    let module = compile(&program, src);
    native::lookup_main(&module).is_some()
}

fn run_vm_with_plan(src: &str, verified: &VerifiedClauses) -> Result<String, String> {
    let (sink, buf) = collecting_sink();
    let r = run_source_with_verified(src, "test.hx", Backend::Vm, Limits::default(), sink, verified);
    let out = buf.borrow().join("");
    r.map(|_| out).map_err(|e| helix_core::error::render_error_full(&e, src, "test.hx"))
}

const DRIVER: &str = "\
def dot(a, b, n):
    s = 0.0
    i = 0
    while i < n:
        s = s + a[i] * b[i]
        i = i + 1
    return s

a = [1.0, 2.0, 3.0, 4.0]
b = [4.0, 3.0, 2.0, 1.0]
total = 0.0
k = 0
while k < 10:
    total = total + dot(a, b, 4)
    k = k + 1
print(total)
";

#[test]
fn driver_loop_runs_native_and_matches_evaluator() {
    assert!(main_is_native(DRIVER));
    let (interp, vm) = run_pair(DRIVER);
    assert_eq!(interp, vm);
    assert_eq!(vm.unwrap(), "200.0\n");
}

#[test]
fn fallback_cases_match_evaluator() {
    let cases: &[(&str, &str)] = &[
        (
            "print and string const",
            "x = 1\nprint(\"hi\")\nprint(x)\n",
        ),
        (
            "out-of-bounds store",
            "xs = [1.0, 2.0]\ni = 0\nwhile i < 3:\n    xs[i] = 1.0\n    i = i + 1\nprint(xs)\n",
        ),
        (
            "division by zero",
            "a = 1\nb = 0\nc = a // b\nprint(c)\n",
        ),
        (
            "contracted callee kept on VM",
            "@requires(x >= 0.0)\ndef pos(x):\n    return x + 1.0\n\ns = 0.0\ni = 0\nwhile i < 3:\n    s = s + pos(i)\n    i = i + 1\nprint(s)\n",
        ),
        (
            "call before definition",
            "def caller(x):\n    return later(x)\n\ndef later(x):\n    return x + 1.0\n\nprint(caller(2.0))\n",
        ),
        (
            "function name rebound before call",
            "def f():\n    return 1\n\nf = 2\nh = f()\nprint(h)\n",
        ),
        (
            "comprehension locals in main",
            "xs = [1.0, -2.0, 3.0]\nys = [x for x in xs if x > 0.0]\nprint(ys)\n",
        ),
        (
            "recursion limit from native main",
            "def down(n):\n    if n == 0:\n        return 0\n    return down(n - 1)\n\nr = down(100)\nprint(r)\n",
        ),
        (
            "short-circuit conditions in main",
            "i = 0\nn = 0\nwhile i < 10:\n    if i % 2 == 0 and i > 2:\n        n = n + 1\n    i = i + 1\nprint(n)\n",
        ),
        (
            "undefined name in main",
            "x = 1\ny = x + z\nprint(y)\n",
        ),
    ];
    for (label, src) in cases {
        assert!(main_is_native(src), "{label}: main should compile natively");
        let (interp, vm) = run_pair(src);
        assert_eq!(interp, vm, "{label}: interp vs vm");
    }
}

#[test]
fn contracted_callee_elided_is_called_natively() {
    let src = "\
@requires(x >= 0.0)
def pos(x):
    return x + 1.0

s = 0.0
i = 0
while i < 3:
    s = s + pos(i)
    i = i + 1
print(s)
";
    let program = common::parse(src);
    let mut verified = VerifiedClauses::new();
    verified.insert("pos", ClauseKind::Requires, 1);
    let module = compile_with_verified(&program, src, &verified);
    assert!(native::lookup_main(&module).is_some());
    let proto = module.funcs.iter().find(|f| f.name == "pos").unwrap();
    assert!(native::lookup(proto, &module).is_some());
    let out = run_vm_with_plan(src, &verified).unwrap();
    assert_eq!(out, "6.0\n");
    // Without the elision plan the contract is kept: the call bails to the
    // VM, which checks it; the passing call still gives the same output.
    let (interp, vm) = run_pair(src);
    assert_eq!(interp, vm);
    assert_eq!(vm.unwrap(), "6.0\n");
    // A failing precondition is caught on the VM path.
    let bad = "\
@requires(x >= 0.0)
def pos(x):
    return x + 1.0

s = 0.0
i = 0
while i < 2:
    s = s + pos(i - 1.0)
    i = i + 1
print(s)
";
    let (interp, vm) = run_pair(bad);
    assert_eq!(interp, vm);
    let err = vm.unwrap_err();
    assert!(err.contains("requires #1 of 'pos' failed"), "{err}");
}
