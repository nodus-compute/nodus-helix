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

#[test]
fn array_bounds_discharge_counts_across_kernels() {
    // D4/D5: bounds discharge counts on the array kernels (same shape as
    // the list kernels): dot 2/2, relu 2/2, softmax 5/5, matmul 4/4.
    let dot = "@requires(len(a) == n and len(b) == n and n >= 0)\ndef dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n";
    let relu = "@requires(len(xs) == n and n >= 0)\ndef relu(xs, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        if xs[i] > 0.0:\n            out[i] = xs[i]\n        else:\n            out[i] = 0.0\n        i = i + 1\n    return out\n";
    let softmax = "@requires(len(xs) == n and n >= 1)\ndef softmax(xs, n):\n    m = xs[0]\n    i = 1\n    while i < n:\n        if xs[i] > m:\n            m = xs[i]\n        i = i + 1\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + exp(xs[i] - m)\n        i = i + 1\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = exp(xs[i] - m) / s\n        i = i + 1\n    return out\n";
    let matmul = "@requires(n >= 0)\n@requires(len(A) == n and len(B) == n)\n@requires(forall(r, 0, n, len(A[r]) == n and len(B[r]) == n))\ndef matmul(A, B, n):\n    result = []\n    r = 0\n    while r < n:\n        row = zeros(n)\n        c = 0\n        while c < n:\n            cell = 0.0\n            k = 0\n            while k < n:\n                cell = cell + A[r][k] * B[k][c]\n                k = k + 1\n            row[c] = cell\n            c = c + 1\n        result = result + [row]\n        r = r + 1\n    return result\n";
    for (name, src, total, discharged) in [
        ("dot", dot, 2, 2),
        ("relu", relu, 2, 2),
        ("softmax", softmax, 5, 5),
        ("matmul", matmul, 4, 4),
    ] {
        let tokens = helix_core::lexer::lex(src).expect("lex");
        let program = helix_core::parser::parse(tokens).expect("parse");
        let report = helix_check::discharge_bounds(&program, src);
        assert_eq!(report.total(), total, "{name}: bounds sites");
        assert_eq!(report.discharged(), discharged, "{name}: discharged sites");
    }
}
