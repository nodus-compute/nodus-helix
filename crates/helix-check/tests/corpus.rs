//! Stage-2 acceptance tests for the static checker.
//!
//! Three gates, all matching the design study's honesty rules:
//!
//! 1. `corpus_labels` pins the honest label of every clause in the example
//!    corpus. A VERIFIED here is backed by an actual Z3 unsat answer inside
//!    `check_program`; CHECKED/UNSUPPORTED carry their reasons.
//! 2. `mutant_agreement_matrix` injects falsifying contract mutations and
//!    asserts (a) the checker never labels a mutated clause VERIFIED and
//!    (b) the VM runtime rejects the mutated program — checker and runtime
//!    agree that the contract is broken.
//! 3. `verified_implies_runtime_clean` runs every program that carries at
//!    least one VERIFIED label on the VM and asserts no contract violation
//!    fires: a VERIFIED label must never contradict the runtime.

use helix_check::{check_program, CallSiteReport, CheckReport, DischargeStatus};

fn check_src(src: &str) -> CheckReport {
    let tokens = helix_core::lexer::lex(src).expect("lex");
    let program = helix_core::parser::parse(tokens).expect("parse");
    check_program(&program, src)
}

fn example(name: &str) -> (String, CheckReport) {
    let path = format!("../../examples/{name}.hx");
    let src = std::fs::read_to_string(&path).unwrap();
    let report = check_src(&src);
    (src, report)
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

fn site<'r>(report: &'r CheckReport, line: usize) -> &'r CallSiteReport {
    report
        .call_sites
        .iter()
        .find(|c| c.line == line)
        .unwrap_or_else(|| panic!("no call site at line {line}"))
}

fn assert_not_verified(s: &DischargeStatus, what: &str) {
    assert!(
        !matches!(s, DischargeStatus::Verified),
        "{what} must not be VERIFIED (got {:?})",
        s
    );
}

fn run_vm(src: &str) -> Result<String, String> {
    let (sink, buf) = helix_core::interp::collecting_sink();
    let result = helix_core::run_source(
        src,
        "test.hx",
        helix_core::Backend::Vm,
        helix_core::interp::Limits::default(),
        sink,
    );
    let out = buf.borrow().join("");
    result.map(|_| out).map_err(|e| {
        helix_core::error::render_error_full(&e, src, "test.hx")
    })
}

#[test]
fn corpus_labels() {
    let (_, dot) = example("dot");
    assert!(matches!(clause(&dot, "dot", "requires", 1), DischargeStatus::Verified));
    assert!(matches!(clause(&dot, "dot", "ensures", 1), DischargeStatus::Verified));
    let s = site(&dot, 19);
    assert!(matches!(s.requires[0].1, DischargeStatus::Verified));
    assert!(matches!(s.ensures[0].1, DischargeStatus::Verified));

    let (_, matmul) = example("matmul");
    assert!(matches!(clause(&matmul, "matmul", "ensures", 1), DischargeStatus::Verified));
    let cell_clause = clause(&matmul, "matmul", "ensures", 2);
    assert_not_verified(cell_clause, "matmul ensures #2 (symbolic sum nested in a summarized loop)");
    assert!(cell_clause.detail().unwrap().contains("runtime-checked"));
    let s = site(&matmul, 33);
    for (k, st) in &s.requires {
        assert!(matches!(st, DischargeStatus::Verified), "matmul site requires #{k}");
    }
    for (k, st) in &s.ensures {
        assert!(matches!(st, DischargeStatus::Verified), "matmul site ensures #{k} must hold for the concrete driver arguments");
    }

    let (_, softmax) = example("softmax");
    for k in [1usize, 2] {
        let c = clause(&softmax, "softmax", "ensures", k);
        assert!(matches!(c, DischargeStatus::Unsupported { .. }), "softmax ensures #{k}");
        assert!(c.detail().unwrap().contains("transcendental"));
    }

    let (_, relu) = example("relu");
    assert!(matches!(clause(&relu, "relu", "ensures", 1), DischargeStatus::Verified));
    assert!(matches!(clause(&relu, "relu", "ensures", 2), DischargeStatus::Checked { .. }));
    let s = site(&relu, 21);
    assert!(matches!(s.ensures[0].1, DischargeStatus::Verified));
    assert!(matches!(s.ensures[1].1, DischargeStatus::Verified));

    let (_, bsearch) = example("bsearch");
    assert!(matches!(clause(&bsearch, "bsearch", "requires", 1), DischargeStatus::Verified));
    // The miss postcondition is genuinely beyond the fragment (it needs an
    // absence argument over a symbolic array); the hit postcondition is
    // discharged from the path conditions at the two returns.
    assert!(matches!(clause(&bsearch, "bsearch", "ensures", 1), DischargeStatus::Checked { .. }));
    assert!(matches!(clause(&bsearch, "bsearch", "ensures", 2), DischargeStatus::Verified));

    let (_, mean) = example("under_contracted");
    // The weak contract is CHECKED at the function level and verified only
    // for the concrete driver arguments — the under-contracting story.
    assert!(matches!(clause(&mean, "mean", "ensures", 1), DischargeStatus::Checked { .. }));
    assert!(matches!(site(&mean, 22).ensures[0].1, DischargeStatus::Verified));
}

/// Contract mutations that make a clause FALSE. For each: the checker must
/// stop labeling it VERIFIED, and the VM must raise a contract violation.
const MUTANTS: &[(&str, &str, &str, &str, usize)] = &[
    // (file, old text, new text, function, clause ordinal)
    (
        "dot",
        "result == sum(i, 0, n, a[i] * b[i])",
        "result != sum(i, 0, n, a[i] * b[i])",
        "dot",
        1,
    ),
    (
        "dot",
        "len(a) == n and len(b) == n",
        "len(a) == n and len(b) != n",
        "dot",
        1,
    ),
    (
        "relu",
        "result[i] == max(old(xs)[i], 0.0)",
        "result[i] > max(old(xs)[i], 0.0)",
        "relu",
        2,
    ),
    (
        "under_contracted",
        "result >= 0.0",
        "result > 100.0",
        "mean",
        1,
    ),
];

#[test]
fn mutant_agreement_matrix() {
    for (file, old, new, func, ordinal) in MUTANTS {
        let (src, _) = example(file);
        let mutated = src.replace(old, new);
        assert_ne!(src, mutated, "mutation did not apply: {old}");
        let report = check_src(&mutated);
        let kind = if src
            .lines()
            .any(|l| l.trim_start().starts_with("@requires(") && l.contains(old))
        {
            "requires"
        } else {
            "ensures"
        };
        let status = clause(&report, func, kind, *ordinal);
        assert_not_verified(status, &format!("{file} mutant ({old} -> {new})"));
        // The runtime must agree the contract is broken.
        let run = run_vm(&mutated);
        let err = run.expect_err("mutated program must fail its contract at runtime");
        assert!(
            err.contains("requires") || err.contains("ensures"),
            "mutation {old} -> {new} failed without a contract violation: {err}"
        );
    }
}

#[test]
fn verified_implies_runtime_clean() {
    for name in ["dot", "matmul", "softmax", "relu", "bsearch", "under_contracted"] {
        let (src, report) = example(name);
        let has_verified = report.functions.iter().any(|f| {
            f.clauses
                .iter()
                .any(|c| matches!(c.status, DischargeStatus::Verified))
        }) || report
            .call_sites
            .iter()
            .any(|c| c.requires.iter().chain(c.ensures.iter()).any(|(_, s)| matches!(s, DischargeStatus::Verified)));
        if !has_verified {
            continue;
        }
        let out = run_vm(&src)
            .unwrap_or_else(|e| panic!("{name} carries VERIFIED labels but the VM rejects it: {e}"));
        let _ = out;
    }
}

#[test]
fn violated_call_site_is_not_verified() {
    // A driver that violates dot's precondition: the checker must refuse to
    // verify the requires clause at that site, and the runtime must agree.
    let src = r#"
@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

print(dot([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0], 4))
"#;
    let report = check_src(src);
    let s = site(&report, 12);
    assert_not_verified(&s.requires[0].1, "mismatched-length call site");
    let err = run_vm(src).expect_err("mismatched lengths must violate the requires clause");
    assert!(err.contains("requires"), "expected a requires violation, got: {err}");
}
