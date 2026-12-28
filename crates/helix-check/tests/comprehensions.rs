//! G1 acceptance tests: contracts over list comprehensions.
//!
//! `len([x for x in xs if c])` discharges against the exact conditional-count
//! loop walked in the body (or against the comprehension itself when the body
//! returns one), and stays UNSUPPORTED/CHECKED whenever the body does not
//! witness the count — the checker never guesses a comprehension's length.

use helix_check::{check_program, CallSiteReport, CheckReport, DischargeStatus};

fn check_src(src: &str) -> CheckReport {
    let tokens = helix_core::lexer::lex(src).expect("lex");
    let program = helix_core::parser::parse(tokens).expect("parse");
    check_program(&program, src)
}

fn clause<'a>(
    report: &'a CheckReport,
    func: &str,
    kind: &str,
    ordinal: usize,
) -> &'a DischargeStatus {
    let f = report
        .functions
        .iter()
        .find(|f| f.name == func)
        .unwrap_or_else(|| panic!("no function {func}"));
    f.clauses
        .iter()
        .find(|c| format!("{:?}", c.clause).to_lowercase().contains(kind) && c.ordinal == ordinal)
        .map(|c| &c.status)
        .unwrap_or_else(|| panic!("no clause {kind} #{ordinal} of {func}"))
}

fn site<'r>(report: &'r CheckReport, callee: &str) -> &'r CallSiteReport {
    report
        .call_sites
        .iter()
        .find(|c| c.callee == callee)
        .unwrap_or_else(|| panic!("no call site of {callee}"))
}

fn assert_verified(s: &DischargeStatus, what: &str) {
    assert!(
        matches!(s, DischargeStatus::Verified),
        "{what} must be VERIFIED (got {s:?})"
    );
}

fn assert_not_verified(s: &DischargeStatus, what: &str) {
    assert!(
        !matches!(s, DischargeStatus::Verified),
        "{what} must not be VERIFIED (got {s:?})"
    );
}

const COUNTING_LOOPS: &str = "\
@requires(len(xs) == n and n >= 0)
@ensures(result == len([x for x in xs if x > 0.0]))
def count_pos(xs, n):
    c = 0
    i = 0
    while i < n:
        if xs[i] > 0.0:
            c = c + 1
        i = i + 1
    return c

@requires(len(xs) == n and n >= 0)
@ensures(result == len([x for x in xs]))
def total(xs, n):
    c = 0
    i = 0
    while i < n:
        c = c + 1
        i = i + 1
    return c

xs = [1.0, -2.0, 3.0, 0.0]
print(count_pos(xs, 4))
print(total(xs, 4))
";

#[test]
fn len_over_comprehension_discharges_against_counting_loops() {
    let report = check_src(COUNTING_LOOPS);
    assert_verified(clause(&report, "count_pos", "ensures", 1), "count_pos ensures");
    assert_verified(clause(&report, "total", "ensures", 1), "total ensures");
    assert_eq!(report.summary.verified, 4, "{}", report.render(COUNTING_LOOPS));
    assert_eq!(report.summary.checked, 0, "{}", report.render(COUNTING_LOOPS));
    assert_eq!(report.summary.unsupported, 0, "{}", report.render(COUNTING_LOOPS));
    for callee in ["count_pos", "total"] {
        let s = site(&report, callee);
        assert_verified(&s.requires[0].1, &format!("{callee} call-site requires"));
        assert_verified(&s.ensures[0].1, &format!("{callee} call-site ensures"));
    }
}

const COMPREHENSION_RETURNS: &str = "\
@requires(len(xs) == n and n >= 0)
@ensures(len(result) == len([x for x in xs if x > 0.0]))
def positives(xs, n):
    return [x for x in xs if x > 0.0]

@requires(len(xs) == n and n >= 0)
@ensures(len(result) == len(xs))
def copy_all(xs, n):
    return [x for x in xs]

xs = [1.0, -2.0, 3.0, -4.0]
print(len(positives(xs, 4)))
print(len(copy_all(xs, 4)))
";

#[test]
fn comprehension_return_length_contract_verifies() {
    let report = check_src(COMPREHENSION_RETURNS);
    assert_verified(clause(&report, "positives", "ensures", 1), "positives ensures");
    assert_verified(clause(&report, "copy_all", "ensures", 1), "copy_all ensures");
    assert_eq!(report.summary.verified, 4, "{}", report.render(COMPREHENSION_RETURNS));
    assert_eq!(report.summary.unsupported, 0, "{}", report.render(COMPREHENSION_RETURNS));
    for callee in ["positives", "copy_all"] {
        let s = site(&report, callee);
        assert_verified(&s.ensures[0].1, &format!("{callee} call-site ensures"));
    }
}

const SYMBOLIC_LENGTH: &str = "\
@requires(len(xs) == n and n >= 0)
@ensures(len(result) == len([x for x in xs if x > 0.0]))
def positives(xs, n):
    return [x for x in xs if x > 0.0]

@requires(len(xs) == n and n >= 0)
def wrapper(xs, n):
    return positives(xs, n)

@requires(len(xs) == n and n >= 0)
@ensures(len(result) == len([x for x in xs if x < 0.0]))
def negatives(xs, n):
    return [x for x in xs if x < 0.0]

xs = [1.0, -2.0, 3.0, -4.0]
print(len(wrapper(xs, 4)))
print(len(negatives(xs, 4)))
";

#[test]
fn symbolic_length_comprehension_matches_its_own_count() {
    let report = check_src(SYMBOLIC_LENGTH);
    assert_verified(clause(&report, "positives", "ensures", 1), "positives ensures");
    assert_verified(clause(&report, "negatives", "ensures", 1), "negatives ensures");
    // The call inside `wrapper` passes a list of symbolic length; the
    // comprehension's own counting loop supplies the sum function, so the
    // bounded ensures at the call site discharges.
    let s = site(&report, "positives");
    assert_verified(&s.ensures[0].1, "positives call-site ensures (symbolic length)");
}

const WRONG_CLAIMS: &str = "\
@requires(len(xs) == n and n >= 0)
@ensures(len(result) == len([x for x in xs if x > 0.0]))
def wrong_body(xs, n):
    return xs

@requires(len(xs) == n and n >= 0)
@ensures(len(result) == len([x for x in xs if x > 0.0]))
def wrong_filter(xs, n):
    return [x for x in xs if x < 0.0]

@requires(len(xs) == n and n >= 0)
@ensures(result == [x for x in xs if x > 0.0])
def element_claim(xs, n):
    return [x for x in xs if x > 0.0]

print(len(wrong_body([1.0, -2.0, 3.0], 3)))
print(len(wrong_filter([1.0, -2.0, 3.0], 3)))
print(element_claim([1.0, -2.0, 3.0], 3))
";

#[test]
fn wrong_comprehension_contracts_stay_unverified() {
    let report = check_src(WRONG_CLAIMS);
    for func in ["wrong_body", "wrong_filter", "element_claim"] {
        assert_not_verified(
            clause(&report, func, "ensures", 1),
            &format!("{func} ensures"),
        );
        assert_not_verified(
            &site(&report, func).ensures[0].1,
            &format!("{func} call-site ensures"),
        );
    }
    assert_eq!(report.summary.verified, 3, "{}", report.render(WRONG_CLAIMS));
}
