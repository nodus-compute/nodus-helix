//! Stage T2 acceptance tests: the whole-module verification report.

use helix_check::{
    bounds_elision, check_program, discharge_bounds, module_summary, verified_clauses,
};

fn parse(src: &str) -> helix_core::ast::Program {
    let tokens = helix_core::lexer::lex(src).expect("lex");
    helix_core::parser::parse(tokens).expect("parse")
}

#[test]
fn module_summary_counts_and_coverage() {
    let src = std::fs::read_to_string("../../examples/dot.hx").unwrap();
    let program = parse(&src);
    let report = check_program(&program, &src);
    let plan = verified_clauses(&report);
    let bounds = discharge_bounds(&program, &src);
    let s = module_summary(&report, &plan, &bounds);
    assert_eq!(s.functions, 1);
    assert_eq!(s.functions_with_contracts, 1);
    assert_eq!(s.clauses, 2);
    assert_eq!(s.verified, 2);
    assert_eq!(s.elided, 2);
    assert_eq!(s.checked, 0);
    assert_eq!(s.unsupported, 0);
    assert_eq!(s.bounds_total, 2);
    assert_eq!(s.bounds_discharged, 2);
    assert_eq!(s.coverage_pct(), Some(100.0));
    assert_eq!(s.elision_pct(), Some(100.0));
    let text = s.render("examples/dot.hx", &report, &plan);
    assert!(text.contains("Helix verification report — examples/dot.hx"), "{text}");
    assert!(text.contains("functions: 1 (1 with contracts, 0 unchecked)"), "{text}");
    assert!(
        text.contains("clauses: 2 — 2 VERIFIED (2 elided at runtime), 0 CHECKED, 0 UNSUPPORTED"),
        "{text}"
    );
    assert!(text.contains("bounds: 2 of 2 index sites discharged"), "{text}");
    assert!(text.contains("coverage: 100% of clauses proven (2/2); 100% elided at runtime (2/2)"), "{text}");
    assert!(text.contains("dot  VERIFIED 2/2 (elided)"), "{text}");
}

#[test]
fn module_summary_reports_partial_coverage_and_unchecked() {
    let src = std::fs::read_to_string("../../examples/bsearch.hx").unwrap();
    let program = parse(&src);
    let report = check_program(&program, &src);
    let plan = verified_clauses(&report);
    let bounds = discharge_bounds(&program, &src);
    let s = module_summary(&report, &plan, &bounds);
    assert_eq!((s.clauses, s.verified, s.elided, s.checked), (3, 2, 2, 1));
    assert_eq!(s.coverage_pct(), Some(200.0 / 3.0));
    let text = s.render("examples/bsearch.hx", &report, &plan);
    assert!(text.contains("67% of clauses proven (2/3)"), "{text}");
    assert!(text.contains("bsearch  2/3 VERIFIED (2 elided), 1 kept at runtime"), "{text}");

    let src = "def f(n):\n    return n\n\nprint(f(1))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let bounds = discharge_bounds(&program, src);
    let s = module_summary(&report, &plan, &bounds);
    assert_eq!(s.functions, 1);
    assert_eq!(s.functions_with_contracts, 0);
    assert_eq!(s.clauses, 0);
    assert_eq!(s.coverage_pct(), None);
    let text = s.render("unchecked.hx", &report, &plan);
    assert!(text.contains("functions: 1 (0 with contracts, 1 unchecked)"), "{text}");
    assert!(text.contains("coverage: no contracts (unchecked)"), "{text}");
    assert!(text.contains("f  unchecked (no contracts)"), "{text}");
}

#[test]
fn module_summary_counts_all_examples() {
    let mut total_clauses = 0;
    let mut total_elided = 0;
    for name in ["dot", "matmul", "softmax", "bsearch", "relu", "clamp", "under_contracted"] {
        let src = std::fs::read_to_string(format!("../../examples/{name}.hx")).unwrap();
        let program = parse(&src);
        let report = check_program(&program, &src);
        let plan = verified_clauses(&report);
        let bounds = discharge_bounds(&program, &src);
        let s = module_summary(&report, &plan, &bounds);
        assert_eq!(s.clauses, s.verified + s.checked + s.unsupported, "{name}");
        assert!(s.elided <= s.verified, "{name}");
        total_clauses += s.clauses;
        total_elided += s.elided;
    }
    assert_eq!(total_clauses, 19);
    assert_eq!(total_elided, 13);
}
