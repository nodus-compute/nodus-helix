//! Stage T1 acceptance tests: totality proofs for definitional clauses.
//!
//! The proof obligation is "the clause's runtime evaluation is total AND
//! the property holds". Totality is proved (i64 overflow obligations,
//! in-bounds indexing, non-empty maxof, division by zero, partial
//! builtins), not assumed from syntax; only VERIFIED + total clauses are
//! elided. The pinned cases: `x + 1 > x` is VERIFIED but not total (the
//! overflow is modeled as an error obligation), `old(x) > 0` in requires
//! is UNSUPPORTED with the precise reason.

use helix_check::{check_program, verified_clauses, DischargeStatus, Totality};
use helix_core::ast::Program;
use helix_core::error::ClauseKind;
use helix_core::interp::{collecting_sink, Limits};
use helix_core::{run_program_ast_with_plans, Backend, BoundsElision, VerifiedClauses};

fn parse(src: &str) -> Program {
    let tokens = helix_core::lexer::lex(src).expect("lex");
    helix_core::parser::parse(tokens).expect("parse")
}

fn example(name: &str) -> String {
    std::fs::read_to_string(format!("../../examples/{name}.hx")).unwrap()
}

fn clause<'a>(
    report: &'a helix_check::CheckReport,
    func: &str,
    kind: ClauseKind,
    ordinal: usize,
) -> &'a helix_check::ClauseReport {
    report
        .functions
        .iter()
        .find(|f| f.name == func)
        .unwrap_or_else(|| panic!("no function {func}"))
        .clauses
        .iter()
        .find(|c| c.clause == kind && c.ordinal == ordinal)
        .unwrap_or_else(|| panic!("no clause {kind:?} #{ordinal} of {func}"))
}

fn run_with(
    program: &Program,
    src: &str,
    backend: Backend,
    plan: &VerifiedClauses,
) -> Result<String, String> {
    let (sink, buf) = collecting_sink();
    let result = run_program_ast_with_plans(
        program,
        src,
        "test.hx",
        backend,
        Limits::default(),
        sink,
        plan,
        &BoundsElision::new(),
    );
    let out = buf.borrow().join("");
    result
        .map(|_| out)
        .map_err(|e| helix_core::error::render_error_full(&e, src, "test.hx"))
}

#[test]
fn definitional_clauses_discharge_where_total() {
    // dot: both clauses VERIFIED and total -> both elided.
    let src = example("dot");
    let program = parse(&src);
    let report = check_program(&program, &src);
    let plan = verified_clauses(&report);
    for (kind, ord) in [(ClauseKind::Requires, 1), (ClauseKind::Ensures, 1)] {
        let c = clause(&report, "dot", kind, ord);
        assert!(matches!(c.status, DischargeStatus::Verified), "{c:?}");
        assert_eq!(c.totality, Totality::Total, "{c:?}");
        assert!(c.elidable, "{c:?}");
        assert!(plan.is_verified("dot", kind, ord));
    }
    let module = helix_core::compile::compile_with_plans(
        &program,
        &src,
        &plan,
        &helix_core::BoundsElision::new(),
    );
    assert!(
        module.funcs[0].contracts.is_empty(),
        "dot's VERIFIED, total clauses must have no runtime check chunks"
    );

    // matmul: requires #3 (forall over rows) is total and elided; ensures
    // #2 (nested forall/sum) is UNSUPPORTED and not total (result[r][c]
    // is not provably in bounds).
    let src = example("matmul");
    let program = parse(&src);
    let report = check_program(&program, &src);
    let plan = verified_clauses(&report);
    let c = clause(&report, "matmul", ClauseKind::Requires, 3);
    assert!(matches!(c.status, DischargeStatus::Verified), "{c:?}");
    assert_eq!(c.totality, Totality::Total, "{c:?}");
    assert!(c.elidable);
    let c = clause(&report, "matmul", ClauseKind::Ensures, 2);
    assert!(matches!(c.status, DischargeStatus::Unsupported { .. }), "{c:?}");
    assert!(!c.totality.is_total(), "{c:?}");
    assert!(!c.elidable);

    // bsearch: requires #1 (sortedness forall) and ensures #2 (hit
    // postcondition with short-circuit bounds) are total and elided.
    let src = example("bsearch");
    let program = parse(&src);
    let report = check_program(&program, &src);
    let plan = verified_clauses(&report);
    for (kind, ord) in [(ClauseKind::Requires, 1), (ClauseKind::Ensures, 2)] {
        let c = clause(&report, "bsearch", kind, ord);
        assert!(matches!(c.status, DischargeStatus::Verified), "{c:?}");
        assert_eq!(c.totality, Totality::Total, "{c:?}");
        assert!(c.elidable);
        assert!(plan.is_verified("bsearch", kind, ord));
    }

    // relu: ensures #2 is total but CHECKED (property not proven) -> kept.
    let src = example("relu");
    let program = parse(&src);
    let report = check_program(&program, &src);
    let c = clause(&report, "relu", ClauseKind::Ensures, 2);
    assert!(matches!(c.status, DischargeStatus::Checked { .. }), "{c:?}");
    assert_eq!(c.totality, Totality::Total, "{c:?}");
    assert!(!c.elidable);

    // under_contracted: requires #2 (forall xs[i] >= 0.0) is total and
    // elided; ensures #1 is CHECKED.
    let src = example("under_contracted");
    let program = parse(&src);
    let report = check_program(&program, &src);
    let plan = verified_clauses(&report);
    let c = clause(&report, "mean", ClauseKind::Requires, 2);
    assert!(matches!(c.status, DischargeStatus::Verified), "{c:?}");
    assert_eq!(c.totality, Totality::Total, "{c:?}");
    assert!(c.elidable);
    assert!(plan.is_verified("mean", ClauseKind::Requires, 2));

    // softmax: the definitional ensures use exp(), a partial builtin ->
    // UNSUPPORTED and not total.
    let src = example("softmax");
    let program = parse(&src);
    let report = check_program(&program, &src);
    for ord in [1, 2] {
        let c = clause(&report, "softmax", ClauseKind::Ensures, ord);
        assert!(matches!(c.status, DischargeStatus::Unsupported { .. }), "{c:?}");
        assert!(!c.totality.is_total(), "{c:?}");
        assert!(!c.elidable);
    }
}

#[test]
fn overflow_is_modeled_as_an_error_obligation() {
    // VERIFIED over mathematical integers, but x + 1 overflows at i64::MAX:
    // the totality obligation fails, the check stays, and the overflow
    // error still fires.
    let src = "@requires(x + 1 > x)\ndef f(x):\n    return x\n\nprint(f(9223372036854775807))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let c = clause(&report, "f", ClauseKind::Requires, 1);
    assert!(matches!(c.status, DischargeStatus::Verified), "{c:?}");
    assert!(!c.totality.is_total(), "{c:?}");
    assert!(
        c.totality.reason().unwrap().contains("overflow"),
        "{:?}",
        c.totality
    );
    assert!(!c.elidable);
    assert!(plan.is_empty());
    for backend in [Backend::Interp, Backend::Vm] {
        let err = run_with(&program, src, backend, &plan).unwrap_err();
        assert!(err.contains("overflow"), "{backend:?}: {err}");
    }

    // The same clause with a bounded parameter is total and elided.
    let src = "@requires(x >= 0 and x < 100)\n@requires(x + 1 > x)\ndef f(x):\n    return x\n\nprint(f(5))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let c = clause(&report, "f", ClauseKind::Requires, 2);
    assert!(matches!(c.status, DischargeStatus::Verified), "{c:?}");
    assert_eq!(c.totality, Totality::Total, "{c:?}");
    assert!(c.elidable);
    assert!(plan.is_verified("f", ClauseKind::Requires, 2));
}

#[test]
fn old_in_requires_is_unsupported_with_the_precise_reason() {
    let src = "@requires(old(x) > 0)\ndef f(x):\n    return x\n\nprint(f(1))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let c = clause(&report, "f", ClauseKind::Requires, 1);
    match &c.status {
        DischargeStatus::Unsupported { reason } => {
            assert!(reason.contains("old(x) is only available in ensures clauses"), "{reason}")
        }
        other => panic!("expected UNSUPPORTED, got {other:?}"),
    }
    assert!(!c.totality.is_total(), "{c:?}");
    assert!(!c.elidable);
    assert!(plan.is_empty());
    for backend in [Backend::Interp, Backend::Vm] {
        let err = run_with(&program, src, backend, &plan).unwrap_err();
        assert!(err.contains("old(x)"), "{backend:?}: {err}");
    }
}

#[test]
fn unbacked_symbolic_sum_is_not_total() {
    // A sum over a symbolic range with no matching body accumulator loop
    // cannot be proved overflow-free.
    let src = "@requires(n >= 0 and len(a) == n)\n@ensures(result == sum(i, 0, n, a[i]))\ndef f(a, n):\n    return 0.0\n\nprint(f([1.0, 2.0], 2))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let c = clause(&report, "f", ClauseKind::Ensures, 1);
    assert!(!c.totality.is_total(), "{c:?}");
    assert!(
        c.totality.reason().unwrap().contains("no matching body accumulator loop"),
        "{:?}",
        c.totality
    );
    assert!(!c.elidable);
}

#[test]
fn integer_sum_with_float_body_accumulator_is_not_total() {
    // The body's accumulator is 0.0 (float), so the body's loop never
    // overflows; the clause's sum starts at int 0 and is integer arithmetic
    // when the elements are ints, so it can overflow. Not total.
    let src = "@requires(len(a) == n and n >= 0)\n@ensures(result == sum(i, 0, n, a[i]))\ndef f(a, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i]\n        i = i + 1\n    return acc\n\nprint(f([1, 2], 2))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let c = clause(&report, "f", ClauseKind::Ensures, 1);
    assert!(!c.totality.is_total(), "{c:?}");
    assert!(
        c.totality.reason().unwrap().contains("sum accumulator may overflow"),
        "{:?}",
        c.totality
    );
    assert!(!c.elidable);
}
