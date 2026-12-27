//! Rattle emission tests (stage N3): the five integer list-kernel templates
//! emit exactly the handoff's golden Rattle functions, the scalar integer
//! fragment emits Rattle with contracts carried across, float/list examples
//! are rejected with a named reason, the validator rejects tampered output,
//! and the committed rattle/emitted files match the emitter.

use helix_core::emit::EmitError;
use helix_core::emit_rattle::{emit_rattle, validate_rattle, RATTLE_BOUNDARY_HEADER};

fn read(path: &str) -> String {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    std::fs::read_to_string(format!("{dir}/{path}")).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn golden_block(name: &str) -> String {
    let lib = read("rattle/golden/lib.rt");
    let start = lib
        .find(&format!("pub fn {name}("))
        .unwrap_or_else(|| panic!("golden {name}"));
    let start = lib[..start].rfind("#[total]").unwrap();
    let end = lib[start..].find("\n}").unwrap() + start + 2;
    lib[start..end].to_string()
}

fn emitted_block(src: &str, name: &str) -> String {
    let start = src.find(&format!("pub fn {name}(")).unwrap_or_else(|| panic!("emitted {name}"));
    let start = src[..start].rfind("#[total]").unwrap();
    let end = src[start..].find("\n}").unwrap() + start + 2;
    src[start..end].to_string()
}

#[test]
fn list_kernels_match_the_golden_handoff_sources() {
    for (input, golden) in [
        ("sum", "sum"),
        ("dot", "dot"),
        ("clamp", "clamp"),
        ("relu", "relu"),
        ("bsearch", "bsearch"),
    ] {
        let src = read(&format!("rattle/inputs/{input}.hx"));
        let out = emit_rattle(&src).unwrap_or_else(|e| panic!("{input}: {e:?}"));
        assert!(out.starts_with(RATTLE_BOUNDARY_HEADER));
        validate_rattle(&out).unwrap_or_else(|e| panic!("{input}: {e}"));
        assert_eq!(
            emitted_block(&out, golden),
            golden_block(golden),
            "{input}: emitted Rattle differs from the golden handoff source"
        );
    }
}

#[test]
fn scalar_integer_fragment_carries_contracts() {
    let out = emit_rattle(&read("rattle/inputs/inc.hx")).unwrap();
    assert!(out.contains("pub fn inc(x: i64) -> i64"));
    assert!(out.contains("requires { (x < 255) }"));
    assert!(out.contains("ensures { (result ≡ (x + 1)) }"));
    assert!(out.contains("    (x + 1)\n}"));
    validate_rattle(&out).unwrap();
}

#[test]
fn float_and_list_examples_are_outside_the_boundary() {
    for example in ["relu", "dot", "bsearch"] {
        let src = read(&format!("examples/{example}.hx"));
        match emit_rattle(&src) {
            Err(EmitError::Boundary { function, reason }) => {
                assert_eq!(function, example);
                assert!(reason.contains("Rattle integer fragment"), "{reason}");
            }
            other => panic!("{example}: expected boundary error, got {other:?}"),
        }
    }
}

#[test]
fn validator_rejects_tampered_output() {
    let good = emit_rattle(&read("rattle/inputs/sum.hx")).unwrap();
    validate_rattle(&good).unwrap();
    assert!(validate_rattle(&good.replace("#[total]", "#[partial]")).is_err());
    let no_contracts = good.replace("requires {", "assume {").replace("ensures {", "assume {");
    assert!(validate_rattle(&no_contracts).is_err());
    assert!(validate_rattle(&good.replace("pub fn sum(", "pub fn sum((")).is_err());
    assert!(validate_rattle(&good.replace(RATTLE_BOUNDARY_HEADER, "# no header")).is_err());
    assert!(validate_rattle(&good.replace("let mut total", "axiom let mut total")).is_err());
}

#[test]
fn committed_emitted_files_match_the_emitter() {
    for input in ["inc", "sum", "dot", "clamp", "relu", "bsearch", "kernels"] {
        let committed = read(&format!("rattle/emitted/{input}.rt"));
        let emitted = emit_rattle(&read(&format!("rattle/inputs/{input}.hx"))).unwrap();
        assert_eq!(committed, emitted, "rattle/emitted/{input}.rt is stale");
    }
}
