//! Native-codegen tests for user-defined calls (stage N1): a helper call and
//! self-recursion compile to native code, produce the same output as the
//! evaluator, and bail out to the VM with the exact recursion error when the
//! depth limit is reached.

mod common;

use common::run_pair;
use helix_core::compile::compile;
use helix_core::native;

fn lookup_named(src: &str, name: &str) -> bool {
    let program = common::parse(src);
    let module = compile(&program, src);
    let proto = module
        .funcs
        .iter()
        .find(|f| f.name == name)
        .expect("function exists");
    native::lookup(proto, &module).is_some()
}

const HELPER: &str = "def sq(x):\n    return x * x\n\n\
@requires(n >= 0)\n@ensures(result >= 0.0)\n\
def sumsq(xs, n):\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + sq(xs[i])\n        i = i + 1\n    return s\n\n\
print(sumsq([1.0, 2.0, 3.0, 4.0], 4))\n";

const FIB: &str = "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nprint(fib(15))\n";

const DEPTH: &str = "def down(n):\n    if n == 0:\n        return 0\n    return down(n - 1)\n\nprint(down(100))\n";

#[test]
fn helper_call_compiles_and_matches_evaluator() {
    assert!(lookup_named(HELPER, "sq"));
    assert!(lookup_named(HELPER, "sumsq"));
    let (interp, vm) = run_pair(HELPER);
    assert_eq!(interp, vm);
    assert_eq!(vm.unwrap(), "30.0\n");
}

#[test]
fn self_recursion_compiles_and_matches_evaluator() {
    assert!(lookup_named(FIB, "fib"));
    let (interp, vm) = run_pair(FIB);
    assert_eq!(interp, vm);
    assert_eq!(vm.unwrap(), "610\n");
}

#[test]
fn depth_limit_bails_to_vm_with_exact_error() {
    let (interp, vm) = run_pair(DEPTH);
    assert_eq!(interp, vm);
    let err = vm.unwrap_err();
    assert!(err.contains("recursion limit exceeded (64 nested calls) calling 'down'"), "{err}");
}

#[test]
fn callee_with_contracts_or_defined_later_stays_on_vm() {
    let contracted = "@requires(x >= 0)\ndef pos(x):\n    return x + 1.0\n\ndef caller(x):\n    return pos(x)\n\nprint(caller(2.0))\n";
    assert!(!lookup_named(contracted, "caller"));
    let later = "def caller(x):\n    return later(x)\n\ndef later(x):\n    return x + 1.0\n\nprint(caller(2.0))\n";
    assert!(!lookup_named(later, "caller"));
    assert_eq!(run_pair(contracted).0, run_pair(contracted).1);
    assert_eq!(run_pair(later).0, run_pair(later).1);
}
