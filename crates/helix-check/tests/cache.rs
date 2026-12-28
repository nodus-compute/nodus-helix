//! Stage T3 acceptance tests: the discharge cache is keyed on the exact
//! source text plus the checker/Z3 versions, returns the same verdicts as
//! a fresh compile, and invalidates on any source change.

use helix_check::{cached_check_in, check_program, discharge_bounds};

fn parse(src: &str) -> helix_core::ast::Program {
    let tokens = helix_core::lexer::lex(src).expect("lex");
    helix_core::parser::parse(tokens).expect("parse")
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "helix-cache-test-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cache_hit_matches_a_fresh_compile() {
    let src = std::fs::read_to_string("../../examples/matmul.hx").unwrap();
    let program = parse(&src);
    let dir = tmp_dir("hit");
    let (r1, b1) = cached_check_in(&dir, &program, &src);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "one cache entry");
    let (r2, b2) = cached_check_in(&dir, &program, &src);
    let fresh = check_program(&program, &src);
    let fresh_bounds = discharge_bounds(&program, &src);
    assert_eq!(r1.to_json(), fresh.to_json());
    assert_eq!(r2.to_json(), fresh.to_json());
    assert_eq!(b1.render(), fresh_bounds.render());
    assert_eq!(b2.render(), fresh_bounds.render());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn any_source_change_invalidates_the_entry() {
    let src = std::fs::read_to_string("../../examples/dot.hx").unwrap();
    let dir = tmp_dir("invalidate");
    let p1 = parse(&src);
    let (r1, _) = cached_check_in(&dir, &p1, &src);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);

    // A one-byte change (a comment) is a different key: a new entry, and
    // the verdicts are recomputed for the new source.
    let changed = format!("{src}\n# one more comment\n");
    let p2 = parse(&changed);
    let (r2, _) = cached_check_in(&dir, &p2, &changed);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    assert_eq!(r1.to_json(), check_program(&p1, &src).to_json());
    assert_eq!(r2.to_json(), check_program(&p2, &changed).to_json());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cache_roundtrip_preserves_totality_and_bounds() {
    let src = std::fs::read_to_string("../../examples/bsearch.hx").unwrap();
    let program = parse(&src);
    let dir = tmp_dir("roundtrip");
    let (r1, b1) = cached_check_in(&dir, &program, &src);
    let (r2, b2) = cached_check_in(&dir, &program, &src);
    for (a, b) in r1.functions.iter().zip(r2.functions.iter()) {
        for (ca, cb) in a.clauses.iter().zip(b.clauses.iter()) {
            assert_eq!(ca.status, cb.status);
            assert_eq!(ca.totality, cb.totality);
            assert_eq!(ca.elidable, cb.elidable);
            assert_eq!(ca.expr_text, cb.expr_text);
        }
    }
    assert_eq!(b1.sites.len(), b2.sites.len());
    for (sa, sb) in b1.sites.iter().zip(b2.sites.iter()) {
        assert_eq!(sa.discharged, sb.discharged);
        assert_eq!(sa.span_start, sb.span_start);
        assert_eq!(sa.span_end, sb.span_end);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
