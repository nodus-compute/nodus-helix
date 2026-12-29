//! K2: freshness analysis for counted elementwise loops over list outputs.
//! A loop is discharged only when the output list is provably a fresh,
//! unshared local list (never a parameter, alias, or captured reference);
//! every rejected case carries a compile-log label with the reason.

use helix_check::{
    assert_list_elementwise_backed, discharge_list_elementwise, list_elementwise_elision,
};
use helix_core::lexer::lex;
use helix_core::parser::parse;

fn report(src: &str) -> helix_check::ListElementwiseReport {
    let tokens = lex(src).expect("lex");
    let program = parse(tokens).expect("parse");
    discharge_list_elementwise(&program, src)
}

const ACCEPT: &str = "\
def scale(a, n):
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out
";

const ACCEPT_INPLACE: &str = "\
def dbl(n):
    xs = [1.0] * n
    i = 0
    while i < n:
        xs[i] = xs[i] * 2.0
        i = i + 1
    return xs
";

const ACCEPT_BRANCH: &str = "\
def pick(c, a, n):
    if c:
        out = [0.0] * n
    else:
        out = [1.0] * n
    i = 0
    while i < n:
        out[i] = a[i] * 3.0
        i = i + 1
    return out
";

const REJECT_PARAM: &str = "\
def scale_into(a, n):
    i = 0
    while i < n:
        a[i] = a[i] * 2.0
        i = i + 1
    return a
";

const REJECT_ALIAS: &str = "\
def shared(a, n):
    out = [0.0] * n
    alias = out
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out
";

const REJECT_CAPTURED_LIST: &str = "\
def captured(a, n):
    out = [0.0] * n
    rows = [] + [out]
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out
";

const REJECT_CAPTURED_CALL: &str = "\
def keep(x, n):
    return x

def captured(a, n):
    out = [0.0] * n
    tmp = keep(out, n)
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out
";

const REJECT_UNKNOWN: &str = "\
def make(a, n):
    return [0.0] * n

def fromcall(a, n):
    out = make(a, n)
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out
";

const REJECT_BRANCH_MEET: &str = "\
def maybe(c, a, n):
    out = [0.0] * n
    if c:
        alias = out
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out
";

const ARRAY_OUT: &str = "\
def scale(a, n):
    out = zeros(n)
    i = 0
    while i < n:
        out[i] = a[i] * 2.0
        i = i + 1
    return out
";

const NOT_ELEMENTWISE: &str = "\
def relu(xs, n):
    out = [0.0] * n
    i = 0
    while i < n:
        if xs[i] > 0.0:
            out[i] = xs[i]
        else:
            out[i] = 0.0
        i = i + 1
    return out
";

#[test]
fn fresh_unshared_output_list_is_discharged() {
    for src in [ACCEPT, ACCEPT_INPLACE, ACCEPT_BRANCH] {
        let r = report(src);
        assert_eq!(r.total(), 1, "{:?}", r.sites);
        assert_eq!(r.discharged(), 1, "{:?}", r.sites);
        let plan = list_elementwise_elision(&r);
        assert_eq!(plan.len(), 1);
        assert!(assert_list_elementwise_backed(&r, &plan).is_ok());
        let text = r.render();
        assert!(text.contains("raw-buffer list loop (fresh unshared list '"), "{text}");
        assert!(text.contains("list elementwise: 1 of 1 loops on the raw-buffer path"), "{text}");
    }
}

#[test]
fn rejected_cases_carry_reasons_and_no_plan() {
    let cases: [(&str, &str, &str); 6] = [
        (REJECT_PARAM, "parameter (aliased argument)", "a"),
        (REJECT_ALIAS, "shared (aliased by another name)", "out"),
        (REJECT_CAPTURED_LIST, "captured (stored in another list or passed to a call)", "out"),
        (REJECT_CAPTURED_CALL, "captured (stored in another list or passed to a call)", "out"),
        (REJECT_UNKNOWN, "not a proven fresh local list", "out"),
        (REJECT_BRANCH_MEET, "shared (aliased by another name)", "out"),
    ];
    for (src, want, out) in cases {
        let r = report(src);
        assert_eq!(r.total(), 1, "{:?}", r.sites);
        assert_eq!(r.discharged(), 0, "{:?}", r.sites);
        assert!(list_elementwise_elision(&r).is_empty());
        let reason = r.sites[0].reason.clone().unwrap_or_default();
        assert!(reason.contains(want), "reason {reason:?} missing {want:?}");
        assert!(reason.contains(&format!("'{out}'")), "reason {reason:?} missing {out:?}");
        let text = r.render();
        assert!(text.contains("list loop stays scalar"), "{text}");
        assert!(text.contains("list elementwise: 0 of 1 loops on the raw-buffer path"), "{text}");
    }
}

#[test]
fn array_outputs_and_other_loops_are_not_list_sites() {
    assert_eq!(report(ARRAY_OUT).total(), 0, "{:?}", report(ARRAY_OUT).sites);
    assert_eq!(report(NOT_ELEMENTWISE).total(), 0, "{:?}", report(NOT_ELEMENTWISE).sites);
}

#[test]
fn honesty_gate_rejects_unbacked_elision() {
    let r = report(REJECT_PARAM);
    let mut plan = helix_core::ListElementwiseElision::new();
    plan.insert(0, 10);
    assert!(assert_list_elementwise_backed(&r, &plan).is_err());
    let ok = report(ACCEPT);
    let plan = list_elementwise_elision(&ok);
    assert!(assert_list_elementwise_backed(&ok, &plan).is_ok());
}
