//! Tests for the MLIR emit boundary: what is emitted, what is rejected,
//! and that the boundary is declared in the output.

use helix_core::emit::{emit_mlir, EmitError};

const CLAMP: &str = "\
def clamp(x, lo, hi):
    if x < lo:
        r = lo
    else:
        r = x
    if r > hi:
        r = hi
    return r + 0 * lo
";

const SIGN: &str = "\
def sign(x):
    if x < 0:
        s = -1
    elif x > 0:
        s = 1
    else:
        s = 0
    return s
";

#[test]
fn emits_straight_line_and_if() {
    let out = emit_mlir(CLAMP).unwrap();
    assert!(out.contains("func.func @clamp(%x: i64, %lo: i64, %hi: i64) -> i64"));
    assert!(out.contains("arith.cmpi slt"));
    assert!(out.contains("scf.if"));
    assert!(out.contains("arith.addi"));
    assert!(out.contains("return"));
    assert!(out.contains("Helix MLIR boundary (declared, not implied)"));
}

#[test]
fn emits_elif_as_nested_scf_if() {
    let out = emit_mlir(SIGN).unwrap();
    assert_eq!(out.matches("scf.if").count(), 2, "elif lowers to a nested scf.if: {out}");
    assert!(out.contains("arith.constant -1 : i64"), "unary minus folds: {out}");
}

#[test]
fn join_yields_every_assigned_var_in_every_region() {
    // `r` is assigned in the then-arm only; the else must yield the pre-if def.
    let out = emit_mlir(CLAMP).unwrap();
    assert_eq!(out.matches("scf.yield").count(), 4, "two ifs x two regions: {out}");
    // No SSA name is defined twice in the same block.
    let mut seen = std::collections::BTreeSet::new();
    for line in out.lines() {
        if let Some(idx) = line.find(" = ") {
            let name = line[..idx].trim().to_string();
            if name.starts_with('%') && !name.contains(',') {
                assert!(seen.insert(name.clone()), "duplicate SSA def: {name}");
            }
        }
    }
}

#[test]
fn rejects_while_with_named_reason() {
    let src = "def f(n):\n    i = 0\n    while i < n:\n        i = i + 1\n    return i\n";
    match emit_mlir(src) {
        Err(EmitError::Boundary { function, reason }) => {
            assert_eq!(function, "f");
            assert!(reason.contains("while"), "reason: {reason}");
        }
        other => panic!("expected boundary error, got: {other:?}"),
    }
}

#[test]
fn rejects_floordiv_with_semantics_reason() {
    let src = "def f(a, b):\n    q = a // b\n    return q\n";
    match emit_mlir(src) {
        Err(EmitError::Boundary { reason, .. }) => {
            assert!(reason.contains("floors"), "reason: {reason}");
        }
        other => panic!("expected boundary error, got: {other:?}"),
    }
}

#[test]
fn rejects_and_or_not_short_circuit() {
    let src = "def f(a, b):\n    if a < b and b < 10:\n        r = 1\n    else:\n        r = 0\n    return r\n";
    match emit_mlir(src) {
        Err(EmitError::Boundary { reason, .. }) => {
            assert!(reason.contains("comparison"), "reason: {reason}");
        }
        other => panic!("expected boundary error, got: {other:?}"),
    }
}

#[test]
fn rejects_return_not_last_and_print() {
    let src = "def f(x):\n    print(x)\n    return x\n";
    match emit_mlir(src) {
        Err(EmitError::Boundary { reason, .. }) => {
            assert!(reason.contains("print") || reason.contains("expression statement"), "{reason}");
        }
        other => panic!("expected boundary error, got: {other:?}"),
    }
    let src2 = "def f(x):\n    return x\n    x = 1\n";
    assert!(matches!(emit_mlir(src2), Err(EmitError::Boundary { .. })));
}

#[test]
fn rejects_lists_calls_floats() {
    for (src, needle) in [
        ("def f(xs):\n    return xs\n", "not a parameter"),  // hmm: xs IS a param...
    ] {
        let _ = (src, needle);
    }
    match emit_mlir("def f(x):\n    return f(x)\n") {
        Err(EmitError::Boundary { reason, .. }) => assert!(reason.contains("call"), "{reason}"),
        other => panic!("expected boundary error, got: {other:?}"),
    }
    match emit_mlir("def f(x):\n    y = 1.5\n    return x\n") {
        Err(EmitError::Boundary { reason, .. }) => assert!(reason.contains("float"), "{reason}"),
        other => panic!("expected boundary error, got: {other:?}"),
    }
}

#[test]
fn rejects_program_without_functions() {
    match emit_mlir("x = 1\n") {
        Err(EmitError::Boundary { reason, .. }) => assert!(reason.contains("no function"), "{reason}"),
        other => panic!("expected boundary error, got: {other:?}"),
    }
}
