//! D4: verification over dense arrays — bounds discharge, clause elision,
//! and the bounds report on array index sites.

#[test]
fn array_bounds_discharge_report() {
    let src = "@requires(len(a) == n and n >= 0)\ndef total(a, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i]\n        i = i + 1\n    return acc\n";
    let tokens = helix_core::lexer::lex(src).expect("lex");
    let program = helix_core::parser::parse(tokens).expect("parse");
    let report = helix_check::discharge_bounds(&program, src);
    assert_eq!(report.total(), 1);
    assert_eq!(report.discharged(), 1, "array index site should be discharged under len(a) == n");
}

#[test]
fn array_clauses_discharge_and_elide() {
    let src = "@requires(len(a) == n and len(b) == n and n >= 0)\n@ensures(result == sum(i, 0, n, a[i] * b[i]))\ndef dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = zeros(4)\nys = zeros(4)\nprint(dot(xs, ys, 4))\n";
    let tokens = helix_core::lexer::lex(src).expect("lex");
    let program = helix_core::parser::parse(tokens).expect("parse");
    let report = helix_check::check_program(&program, src);
    let plan = helix_check::verified_clauses(&report);
    assert_eq!(report.summary.verified, 2, "requires and ensures both VERIFIED");
    assert_eq!(report.summary.checked, 0);
    assert_eq!(report.summary.unsupported, 0);
    assert_eq!(plan.len(), 1, "requires is VERIFIED and total -> elided; ensures kept (not total)");
    helix_check::assert_elision_backed(&report, &plan).expect("elision backed");
}

#[test]
fn array_zeros_in_body_is_modeled() {
    let src = "@requires(n >= 0)\n@ensures(len(result) == n)\ndef make(n):\n    return zeros(n)\n";
    let tokens = helix_core::lexer::lex(src).expect("lex");
    let program = helix_core::parser::parse(tokens).expect("parse");
    let report = helix_check::check_program(&program, src);
    let ensures = report.functions[0]
        .clauses
        .iter()
        .find(|c| c.clause == helix_core::error::ClauseKind::Ensures)
        .expect("ensures clause");
    assert!(
        matches!(ensures.status, helix_check::DischargeStatus::Verified),
        "len(zeros(n)) == n should discharge, got {:?}",
        ensures.status
    );
}
