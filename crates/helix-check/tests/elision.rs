//! Stage V1 acceptance tests: verification is the compiler's default.
//!
//! 1. The elision plan contains exactly the VERIFIED, total clauses of the
//!    same-compile discharge report; the honesty gate rejects any elision
//!    not backed by an unsat verdict in that report.
//! 2. Elided clauses have no runtime check chunk in the compiled module
//!    (VM and native paths); CHECKED, UNSUPPORTED, and VERIFIED-but-not-
//!    total clauses keep theirs.
//! 3. A VERIFIED clause whose runtime evaluation can raise (overflow,
//!    index-out-of-bounds) is NOT elided, so the error still fires.

use helix_check::{
    assert_elision_backed, check_program, verified_clauses, CheckReport, DischargeStatus,
};
use helix_core::ast::Program;
use helix_core::error::ClauseKind;
use helix_core::interp::{collecting_sink, Limits};
use helix_core::{run_program_ast_with_verified, Backend, VerifiedClauses};

fn parse(src: &str) -> Program {
    let tokens = helix_core::lexer::lex(src).expect("lex");
    helix_core::parser::parse(tokens).expect("parse")
}

fn check(src: &str) -> (Program, CheckReport) {
    let program = parse(src);
    let report = check_program(&program, src);
    (program, report)
}

fn run_with(
    program: &Program,
    src: &str,
    backend: Backend,
    plan: &VerifiedClauses,
) -> Result<String, String> {
    let (sink, buf) = collecting_sink();
    let result = run_program_ast_with_verified(
        program,
        src,
        "test.hx",
        backend,
        Limits::default(),
        sink,
        plan,
    );
    let out = buf.borrow().join("");
    result
        .map(|_| out)
        .map_err(|e| helix_core::error::render_error_full(&e, src, "test.hx"))
}

fn example(name: &str) -> String {
    std::fs::read_to_string(format!("../../examples/{name}.hx")).unwrap()
}

#[test]
fn plan_is_exactly_the_verified_total_clauses() {
    for name in ["dot", "matmul", "softmax", "bsearch", "relu", "clamp"] {
        let src = example(name);
        let (_, report) = check(&src);
        let plan = verified_clauses(&report);
        assert_elision_backed(&report, &plan).unwrap_or_else(|e| panic!("{name}: {e}"));
        for f in &report.functions {
            for c in &f.clauses {
                let expected = matches!(c.status, DischargeStatus::Verified) && c.elidable;
                assert_eq!(
                    plan.is_verified(&f.name, c.clause, c.ordinal),
                    expected,
                    "{name}: {} {} #{} plan mismatch",
                    f.name,
                    c.clause.as_str(),
                    c.ordinal
                );
            }
        }
    }
}

#[test]
fn honesty_gate_rejects_unbacked_elision() {
    let src = "@requires(n > 0)\ndef f(n):\n    return n\n\nprint(f(0))\n";
    let (_, report) = check(src);
    let plan = verified_clauses(&report);
    assert!(plan.is_empty(), "a CHECKED clause must not be elided");
    let mut forged = VerifiedClauses::new();
    forged.insert("f", ClauseKind::Requires, 1);
    let err = assert_elision_backed(&report, &forged).unwrap_err();
    assert!(err.contains("not backed"), "{err}");
    let mut bogus = VerifiedClauses::new();
    bogus.insert("f", ClauseKind::Ensures, 1);
    assert!(assert_elision_backed(&report, &bogus).is_err());
}

#[test]
fn verified_total_clauses_are_compiled_out() {
    let src = "@requires(n >= 0)\ndef f(n):\n    return n + 1\n\nprint(f(1))\n";
    let (program, report) = check(src);
    let plan = verified_clauses(&report);
    assert_eq!(plan.len(), 1, "requires #1 is VERIFIED and total");
    let plain = helix_core::compile::compile(&program, src);
    let elided = helix_core::compile::compile_with_verified(&program, src, &plan);
    assert_eq!(plain.funcs[0].contracts.len(), 1);
    assert!(
        elided.funcs[0].contracts.is_empty(),
        "the VERIFIED requires clause must have no runtime check chunk"
    );
    assert!(!elided.funcs[0].has_ensures);
    for backend in [Backend::Interp, Backend::Vm] {
        assert_eq!(
            run_with(&program, src, backend, &plan).unwrap(),
            "2\n"
        );
    }
}

#[test]
fn non_total_verified_clauses_keep_their_runtime_check() {
    // VERIFIED over mathematical integers, but the clause's own evaluation
    // overflows at runtime: eliding it would swallow the overflow error.
    let src = "@requires(x + 1 > x)\ndef f(x):\n    return x\n\nprint(f(9223372036854775807))\n";
    let (program, report) = check(src);
    let c = &report.functions[0].clauses[0];
    assert!(matches!(c.status, DischargeStatus::Verified), "{:?}", c.status);
    assert!(!c.elidable, "integer arithmetic is not total");
    let plan = verified_clauses(&report);
    assert!(plan.is_empty());
    for backend in [Backend::Interp, Backend::Vm] {
        let err = run_with(&program, src, backend, &plan).unwrap_err();
        assert!(err.contains("overflow"), "{backend:?}: {err}");
    }

    // Out-of-bounds indexing is not total and the checker must not prove a
    // false clause: the clause is CHECKED, never elided.
    let src = "@requires(xs[5] > 0)\ndef f(xs):\n    return 1\n\nprint(f([1, 2]))\n";
    let (program, report) = check(src);
    let c = &report.functions[0].clauses[0];
    assert!(!matches!(c.status, DischargeStatus::Verified), "{:?}", c.status);
    assert!(!c.elidable, "indexing is not total");
    let plan = verified_clauses(&report);
    assert!(plan.is_empty());
    for backend in [Backend::Interp, Backend::Vm] {
        let err = run_with(&program, src, backend, &plan).unwrap_err();
        assert!(err.contains("index-out-of-bounds"), "{backend:?}: {err}");
    }

    // old() in a requires clause is invalid at runtime; the checker must not
    // label it VERIFIED (it is outside the valid contract fragment).
    let src = "@requires(old(x) > 0)\ndef f(x):\n    return x\n\nprint(f(1))\n";
    let (program, report) = check(src);
    let c = &report.functions[0].clauses[0];
    assert!(!matches!(c.status, DischargeStatus::Verified), "{:?}", c.status);
    let plan = verified_clauses(&report);
    assert!(plan.is_empty());
    for backend in [Backend::Interp, Backend::Vm] {
        let err = run_with(&program, src, backend, &plan).unwrap_err();
        assert!(err.contains("old(x)"), "{backend:?}: {err}");
    }
}

#[test]
fn checked_and_unsupported_clauses_keep_runtime_checks() {
    // CHECKED: call-site counterexample.
    let src = "@requires(n > 0)\ndef f(n):\n    return n\n\nprint(f(0))\n";
    let (program, report) = check(src);
    let plan = verified_clauses(&report);
    assert!(plan.is_empty());
    for backend in [Backend::Interp, Backend::Vm] {
        let err = run_with(&program, src, backend, &plan).unwrap_err();
        assert!(err.contains("contract-violation"), "{backend:?}: {err}");
    }

    // UNSUPPORTED: a global read in an ensures clause, violated at runtime.
    let src = "k = 2.0\n@ensures(result == x * k)\ndef f(x):\n    return x\n\nprint(f(3.0))\n";
    let (program, report) = check(src);
    let c = &report.functions[0].clauses[0];
    assert!(matches!(c.status, DischargeStatus::Unsupported { .. }), "{:?}", c.status);
    let plan = verified_clauses(&report);
    assert!(plan.is_empty());
    for backend in [Backend::Interp, Backend::Vm] {
        let err = run_with(&program, src, backend, &plan).unwrap_err();
        assert!(err.contains("contract-violation"), "{backend:?}: {err}");
    }
}
