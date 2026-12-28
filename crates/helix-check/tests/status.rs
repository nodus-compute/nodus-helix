//! Stage V3 acceptance tests: a function's verified status is part of its
//! identity in tool output (dis headers, error notes, bench labels), and
//! unverified (no-contract) functions are labeled plainly.

use helix_check::{check_program, clause_note, function_statuses, verified_clauses};
use helix_core::error::ClauseKind;

fn parse(src: &str) -> helix_core::ast::Program {
    let tokens = helix_core::lexer::lex(src).expect("lex");
    helix_core::parser::parse(tokens).expect("parse")
}

fn example(name: &str) -> String {
    std::fs::read_to_string(format!("../../examples/{name}.hx")).unwrap()
}

#[test]
fn function_status_labels() {
    let src = example("dot");
    let program = parse(&src);
    let report = check_program(&program, &src);
    let plan = verified_clauses(&report);
    let statuses = function_statuses(&report, &plan);
    assert_eq!(statuses.get("dot").unwrap(), "VERIFIED 2/2 (elided)");

    let src = "def f(n):\n    return n\n\nprint(f(1))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let statuses = function_statuses(&report, &plan);
    assert_eq!(statuses.get("f").unwrap(), "unchecked (no contracts)");

    let src = "@requires(n > 0)\ndef f(n):\n    return n\n\nprint(f(0))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let statuses = function_statuses(&report, &plan);
    assert_eq!(
        statuses.get("f").unwrap(),
        "0/1 VERIFIED, kept at runtime (1 CHECKED)"
    );
}

#[test]
fn clause_note_names_the_rung() {
    let src = "@requires(n > 0)\ndef f(n):\n    return n\n\nprint(f(0))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let note = clause_note(&report, &plan, "f", ClauseKind::Requires, 1).unwrap();
    assert!(note.contains("'f' is 0/1 VERIFIED"), "{note}");
    assert!(note.contains("this clause is CHECKED, kept at runtime"), "{note}");

    // A VERIFIED clause whose evaluation can overflow keeps its runtime
    // check; the note says so.
    let src = "@requires(x + 1 > x)\ndef f(x):\n    return x\n\nprint(f(1))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let note = clause_note(&report, &plan, "f", ClauseKind::Requires, 1).unwrap();
    assert!(note.contains("this clause is VERIFIED but not total, kept at runtime"), "{note}");
}

#[test]
fn dis_header_carries_the_status() {
    let src = example("dot");
    let program = parse(&src);
    let report = check_program(&program, &src);
    let plan = verified_clauses(&report);
    let bounds_report = helix_check::discharge_bounds(&program, &src);
    let bounds = helix_check::bounds_elision(&bounds_report);
    let statuses = function_statuses(&report, &plan);
    let text = helix_core::disassemble_with_plans(&src, &plan, &bounds, &statuses).unwrap();
    assert!(text.contains("== fn dot [VERIFIED 2/2 (elided)]"), "{text}");

    let src = "def f(n):\n    return n\n\nprint(f(1))\n";
    let program = parse(src);
    let report = check_program(&program, src);
    let plan = verified_clauses(&report);
    let bounds_report = helix_check::discharge_bounds(&program, src);
    let bounds = helix_check::bounds_elision(&bounds_report);
    let statuses = function_statuses(&report, &plan);
    let text = helix_core::disassemble_with_plans(src, &plan, &bounds, &statuses).unwrap();
    assert!(text.contains("== fn f [unchecked (no contracts)]"), "{text}");
}
