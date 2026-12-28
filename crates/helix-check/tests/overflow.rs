//! I1b: integer-reduction overflow discharge. A counted integer accumulator
//! loop is discharged only when Z3 proves |acc0| + trip * max|g| <= i64::MAX
//! under the function's @requires facts; unprovable loops stay scalar.

use helix_check::{assert_overflow_backed, discharge_overflow, overflow_elision};
use helix_core::lexer::lex;
use helix_core::parser::parse;

fn report(src: &str) -> helix_check::OverflowReport {
    let tokens = lex(src).expect("lex");
    let program = parse(tokens).expect("parse");
    discharge_overflow(&program, src)
}

const PROVED: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0 and n <= 1000000)
@requires(forall(i, 0, n, a[i] >= 0 and a[i] <= 1000 and b[i] >= 0 and b[i] <= 1000))
def dot_int(a, b, n):
    acc = 0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc
";

const UNPROVED: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0)
def dot_int(a, b, n):
    acc = 0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc
";

const TOO_BIG: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0 and n <= 1000000000000)
@requires(forall(i, 0, n, a[i] >= 0 and a[i] <= 1000000000 and b[i] >= 0 and b[i] <= 1000000000))
def dot_int(a, b, n):
    acc = 0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc
";

#[test]
fn proved_overflow_free_reduction_is_discharged() {
    let r = report(PROVED);
    assert_eq!(r.total(), 1, "{:?}", r.sites);
    assert_eq!(r.discharged(), 1, "{:?}", r.sites);
    let site = &r.sites[0];
    assert_eq!(site.max_abs, Some(1_000_000));
    let plan = overflow_elision(&r);
    assert_eq!(plan.len(), 1);
    assert!(assert_overflow_backed(&r, &plan).is_ok());
    assert!(r.render().contains("OVERFLOW DISCHARGED"));
}

#[test]
fn unproved_reduction_stays_scalar() {
    let r = report(UNPROVED);
    assert_eq!(r.total(), 1);
    assert_eq!(r.discharged(), 0, "{:?}", r.sites);
    assert!(overflow_elision(&r).is_empty());
    assert!(r.render().contains("stays scalar"));
}

#[test]
fn bound_exceeding_i64_is_not_discharged() {
    let r = report(TOO_BIG);
    assert_eq!(r.total(), 1);
    assert_eq!(r.discharged(), 0, "{:?}", r.sites);
    assert!(r.sites[0].reason.as_deref().unwrap_or("").contains("counterexample"));
}

#[test]
fn honesty_gate_rejects_unbacked_elision() {
    let r = report(UNPROVED);
    let mut plan = helix_core::OverflowElision::new();
    plan.insert(0, 10);
    assert!(assert_overflow_backed(&r, &plan).is_err());
}
