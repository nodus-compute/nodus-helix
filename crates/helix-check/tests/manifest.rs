//! R3: manifest builder — SHA-256 vectors, determinism, and completeness
//! (every clause and bounds site appears with its evidence).

use helix_check::manifest::{build_manifest, compare_manifest, sha256_hex};

#[test]
fn sha256_known_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn manifest_is_deterministic_and_complete() {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/dot.hx"
    ))
    .expect("dot.hx");
    let tokens = helix_core::lexer::lex(&src).expect("lex");
    let program = helix_core::parser::parse(tokens).expect("parse");
    let report = helix_check::check_program(&program, &src);
    let bounds = helix_check::discharge_bounds(&program, &src);
    let plan = helix_check::verified_clauses(&report);
    let native_plan = vec![("dot".to_string(), true)];
    let a = build_manifest("examples/dot.hx", &src, &report, &plan, &bounds, &native_plan);
    let b = build_manifest("examples/dot.hx", &src, &report, &plan, &bounds, &native_plan);
    assert_eq!(a, b, "manifest must be deterministic");
    assert!(compare_manifest(&a, &b).is_ok());
    assert!(compare_manifest(&a, &a.replace("VERIFIED", "CHECKED")).is_err());
    // Every clause of every function is listed.
    for f in &report.functions {
        for c in &f.clauses {
            assert!(
                a.contains(&format!("\"kind\": \"{}\", \"ordinal\": {}", c.clause.as_str(), c.ordinal)),
                "clause {} #{} missing from manifest",
                c.clause.as_str(),
                c.ordinal
            );
        }
    }
    // Every bounds site is listed.
    for site in &bounds.sites {
        assert!(
            a.contains(&format!("\"span\": [{}, {}]", site.span_start, site.span_end)),
            "bounds site at {}..{} missing from manifest",
            site.span_start,
            site.span_end
        );
    }
    assert!(a.contains(&format!("\"bounds_total\": {}", bounds.total())));
    assert!(a.contains(&format!("\"bounds_discharged\": {}", bounds.discharged())));
    assert!(a.contains(&format!("\"elided\": {}", plan.len())));
}
