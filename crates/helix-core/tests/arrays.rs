//! D1: dense typed arrays — surface, semantics, errors, and backend
//! agreement (evaluator, VM, and the native path with the VM fallback).

mod common;

use common::run_backend;
use helix_core::Backend;

fn both(src: &str) -> String {
    let i = run_backend(src, Backend::Interp);
    let v = run_backend(src, Backend::Vm);
    assert_eq!(i, v, "evaluator and VM disagree on:\n{src}");
    i.unwrap_or_else(|e| panic!("program failed:\n{src}\n{e}"))
}

#[test]
fn zeros_len_index_assign_print() {
    let out = both(
        "a = zeros(4)\na[0] = 1.5\na[1] = 2\na[2] = a[0] + a[1]\nprint(len(a))\nprint(a)\nprint(a[2])\n",
    );
    assert_eq!(out, "4\n[1.5, 2.0, 3.5, 0.0]\n3.5\n");
}

#[test]
fn zero_length_array() {
    let out = both("a = zeros(0)\nprint(len(a))\nprint(a)\n");
    assert_eq!(out, "0\n[]\n");
}

#[test]
fn arrays_alias_and_compare_by_value() {
    let out = both(
        "a = zeros(3)\nb = a\nb[1] = 7.5\nprint(a)\nprint(a == b)\nprint(a == zeros(3))\n",
    );
    assert_eq!(out, "[0.0, 7.5, 0.0]\nTrue\nFalse\n");
}

#[test]
fn array_bounds_errors_match_between_backends() {
    for (src, needle) in [
        ("a = zeros(3)\nprint(a[3])\n", "array index 3 is out of bounds for length 3"),
        ("a = zeros(3)\nprint(a[-1])\n", "array index -1 is negative; indices run from 0 to 2"),
        ("a = zeros(3)\na[3] = 1.0\n", "array index 3 is out of bounds for length 3"),
        ("a = zeros(3)\nprint(a[1.5])\n", "array index must be an int, got float"),
        ("a = zeros(3)\na[0] = \"x\"\n", "array element must be a number, got str"),
        ("print(zeros(-1))\n", "zeros() length must be non-negative, got -1"),
        ("print(zeros(1.5))\n", "zeros() expects an int length, got float"),
        ("a = zeros(2)\nprint(a + a)\n", "unsupported operand"),
        ("a = zeros(2)\nprint(a * 2)\n", "unsupported operand"),
    ] {
        let i = run_backend(src, Backend::Interp);
        let v = run_backend(src, Backend::Vm);
        assert_eq!(i, v, "error text differs on:\n{src}");
        let e = i.unwrap_err();
        assert!(e.contains(needle), "expected {needle:?} in:\n{e}");
    }
}

#[test]
fn array_contracts_discharge_and_check() {
    let out = both(
        "@requires(len(a) == n and len(b) == n and n >= 0)\n@ensures(result == sum(i, 0, n, a[i] * b[i]))\ndef dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = zeros(4)\nys = zeros(4)\ni = 0\nwhile i < 4:\n    xs[i] = i * 1.0\n    ys[i] = 2.0\n    i = i + 1\nprint(dot(xs, ys, 4))\n",
    );
    assert_eq!(out, "12.0\n");
    // A violated array requires is caught at the call boundary.
    let bad_src = "@requires(len(a) == n)\ndef f(a, n):\n    return n\n\nprint(f(zeros(2), 3))\n";
    let bad_i = run_backend(bad_src, Backend::Interp).unwrap_err();
    let bad_v = run_backend(bad_src, Backend::Vm).unwrap_err();
    assert_eq!(bad_i, bad_v);
    assert!(bad_i.contains("requires"), "{bad_i}");
}

#[test]
fn array_forall_ensures_checks() {
    let out = both(
        "@requires(len(a) == n and n >= 0)\n@ensures(forall(i, 0, n, result[i] == a[i] * 2.0))\ndef scale(a, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nxs = zeros(3)\nxs[0] = 1.0\nxs[1] = -2.0\nxs[2] = 0.5\nprint(scale(xs, 3))\n",
    );
    assert_eq!(out, "[2.0, -4.0, 1.0]\n");
}

#[test]
fn heap_layout_includes_arrays() {
    assert!(helix_core::value::heap_layout_ok());
}
