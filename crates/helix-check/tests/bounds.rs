//! Stage V2 acceptance tests: @requires facts feed the compiler.
//!
//! 1. Bounds checks (`0 <= idx < len(obj)`) are discharged under the
//!    function's `@requires` facts and the path condition at the site; the
//!    counts per example kernel are pinned.
//! 2. A site that can go out of bounds is never discharged (bsearch's
//!    `a[mid]`/`a[lo]`), and the honesty gate rejects an unbacked elision.
//! 3. The corpus is byte-identical with and without the bounds plan on both
//!    backends. This is the miscompile guard: if the discharge were unsound
//!    (eliding a guard that can fire), the native path would skip the
//!    bounds check and the differential run would diverge from the
//!    evaluator; the corpus's out-of-bounds programs would catch it.

use helix_check::{
    assert_bounds_backed, bounds_elision, discharge_bounds, BoundsReport,
};
use helix_core::ast::Program;
use helix_core::interp::{collecting_sink, Limits};
use helix_core::{run_program_ast_with_plans, Backend, BoundsElision, VerifiedClauses};

fn parse(src: &str) -> Program {
    let tokens = helix_core::lexer::lex(src).expect("lex");
    helix_core::parser::parse(tokens).expect("parse")
}

fn example(name: &str) -> String {
    std::fs::read_to_string(format!("../../examples/{name}.hx")).unwrap()
}

fn bounds_of(src: &str) -> BoundsReport {
    let program = parse(src);
    discharge_bounds(&program, src)
}

fn run_with(
    program: &Program,
    src: &str,
    backend: Backend,
    bounds: &BoundsElision,
) -> Result<String, String> {
    let (sink, buf) = collecting_sink();
    let result = run_program_ast_with_plans(
        program,
        src,
        "test.hx",
        backend,
        Limits::default(),
        sink,
        &VerifiedClauses::new(),
        bounds,
    );
    let out = buf.borrow().join("");
    result
        .map(|_| out)
        .map_err(|e| helix_core::error::render_error_full(&e, src, "test.hx"))
}

#[test]
fn example_bounds_counts() {
    let expected = [
        ("dot", 2, 2),
        ("matmul", 4, 4),
        ("softmax", 5, 5),
        ("relu", 2, 2),
        ("bsearch", 0, 2),
        ("clamp", 0, 0),
    ];
    for (name, discharged, total) in expected {
        let src = example(name);
        let report = bounds_of(&src);
        assert_eq!(
            (report.discharged(), report.total()),
            (discharged, total),
            "{name}: bounds discharge counts\n{}",
            report.render()
        );
        let elision = bounds_elision(&report);
        assert_bounds_backed(&report, &elision).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(elision.len(), discharged);
    }
}

#[test]
fn out_of_bounds_sites_are_never_discharged() {
    // bsearch's requires only says the list is sorted; lo/hi/mid are not
    // bounded by len(a), so both index sites keep their runtime check.
    let src = example("bsearch");
    let report = bounds_of(&src);
    assert_eq!(report.discharged(), 0);
    for s in &report.sites {
        assert!(!s.discharged, "{}[{}] must not be discharged", s.obj_text, s.index_text);
    }

    // A program that indexes out of bounds: no site is discharged and the
    // runtime error still fires with the plan applied.
    let src = "def f(xs, i):\n    return xs[i]\n\nprint(f([1, 2], 5))\n";
    let program = parse(src);
    let report = discharge_bounds(&program, src);
    assert_eq!(report.discharged(), 0);
    let elision = bounds_elision(&report);
    for backend in [Backend::Interp, Backend::Vm] {
        let err = run_with(&program, src, backend, &elision).unwrap_err();
        assert!(err.contains("index-out-of-bounds"), "{backend:?}: {err}");
    }
}

#[test]
fn bounds_gate_rejects_unbacked_elision() {
    let src = example("bsearch");
    let report = bounds_of(&src);
    let mut forged = BoundsElision::new();
    let site = &report.sites[0];
    forged.insert(site.span_start, site.span_end);
    let err = assert_bounds_backed(&report, &forged).unwrap_err();
    assert!(err.contains("not backed"), "{err}");
}

#[test]
fn bounds_plan_keeps_examples_byte_identical() {
    for name in ["dot", "matmul", "softmax", "relu", "bsearch", "clamp"] {
        let src = example(name);
        let program = parse(&src);
        let report = discharge_bounds(&program, &src);
        let elision = bounds_elision(&report);
        for backend in [Backend::Interp, Backend::Vm] {
            let plain = run_with(&program, &src, backend, &BoundsElision::new());
            let planned = run_with(&program, &src, backend, &elision);
            assert_eq!(plain, planned, "{name} {backend:?} differs with bounds elision");
        }
    }
}
