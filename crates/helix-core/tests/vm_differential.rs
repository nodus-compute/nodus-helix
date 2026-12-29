//! Differential tests: the bytecode VM must behave exactly like the
//! tree-walking evaluator — same stdout bytes, same errors, byte-identical
//! diagnostics — across a corpus covering every language feature, every
//! contract mechanism, and every example kernel.

mod common;

use helix_core::{disassemble, Backend};
use common::run_backend;

use common::corpus::CORPUS;

#[test]
fn vm_matches_evaluator_on_corpus() {
    for (i, src) in CORPUS.iter().enumerate() {
        let interp = run_backend(src, Backend::Interp);
        let vm = run_backend(src, Backend::Vm);
        match (&interp, &vm) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a, b, "corpus[{i}] outputs differ:\n{src}");
            }
            (Err(a), Err(b)) => {
                assert_eq!(a, b, "corpus[{i}] errors differ:\n{src}\ninterp: {a}\nvm: {b}");
                assert!(!a.is_empty());
            }
            (Ok(a), Err(b)) => panic!("corpus[{i}] evaluator ok ({a:?}) but VM failed:\n{b}\n{src}"),
            (Err(a), Ok(b)) => panic!("corpus[{i}] evaluator failed:\n{a}\nbut VM ok ({b:?})\n{src}"),
        }
    }
}

#[test]
fn vm_matches_evaluator_on_examples() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("examples dir")
        .filter_map(|e| {
            let p = e.unwrap().path();
            if p.extension()?.to_str()? == "hx" {
                Some(p.file_name().unwrap().to_string_lossy().to_string())
            } else {
                None
            }
        })
        .collect();
    names.sort();
    assert!(names.len() >= 6, "expected the six example kernels");
    for name in &names {
        let path = format!("{dir}/{name}");
        let src = std::fs::read_to_string(&path).unwrap();
        let interp = run_backend(&src, Backend::Interp);
        let vm = run_backend(&src, Backend::Vm);
        match (&interp, &vm) {
            (Ok(a), Ok(b)) => assert_eq!(a, b, "{name}: outputs differ"),
            (Err(a), Err(b)) => assert_eq!(a, b, "{name}: errors differ"),
            _ => panic!("{name}: one backend failed: {interp:?} vs {vm:?}"),
        }
        assert!(!interp.unwrap_or_default().trim().is_empty(), "{name}: no output");
    }
}

#[test]
fn disassembly_renders_every_opcode_shape() {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/softmax.hx"
    ))
    .unwrap();
    let text = disassemble(&src).expect("dis");
    // Module, function, and contract chunks all appear.
    assert!(text.contains("== <module>"), "{text}");
    assert!(text.contains("== fn softmax"), "{text}");
    assert!(text.contains("== contract softmax requires #1"), "{text}");
    assert!(text.contains("== contract softmax ensures #1"), "{text}");
    assert!(text.contains("== contract softmax ensures #2"), "{text}");
    // A representative spread of opcodes with arguments and comments.
    for op in [
        "LoadName", "StoreName", "LoadLocal", "StoreLocal", "MakeList", "GetIndex",
        "Call", "Jump", "JumpIfFalsePop", "BoolCheck", "Ret", "MakeFunc",
        // Fused superinstructions (this kernel exercises all five shapes).
        "IncLocal", "OpLocal", "GetIndexLL", "SetIndexLL", "CmpLocalJump",
    ] {
        assert!(text.contains(op), "missing {op} in disassembly:\n{text}");
    }
    // Constants and slot tables render.
    assert!(text.contains("consts:"), "{text}");
    assert!(text.contains("slots:"), "{text}");
    assert!(text.contains("Str \"exp\""), "{text}");

    // The stacked-object fused index appears where an inner index reads a
    // slot while the object itself was just computed (`A[r][k]`).
    let matmul_src =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/matmul.hx"))
            .unwrap();
    let matmul_text = disassemble(&matmul_src).expect("dis matmul");
    assert!(matmul_text.contains("GetIndexSL"), "{matmul_text}");
}

/// K2: the freshness-gated list elementwise plan must keep the whole
/// corpus byte-identical. Accepted loops run the raw-buffer list helper
/// (native path), rejected loops and runtime bails fall back to the scalar
/// VM loop; both must match the evaluator's stdout or error byte for byte.
#[test]
fn list_elementwise_plan_keeps_corpus_byte_identical() {
    let run_with = |program: &helix_core::ast::Program,
                    src: &str,
                    backend: Backend,
                    plan: &helix_core::ListElementwiseElision|
     -> Result<String, String> {
        let (sink, buf) = helix_core::interp::collecting_sink();
        let result = helix_core::run_program_ast_with_all_plans(
            program,
            src,
            "test.hx",
            backend,
            helix_core::interp::Limits::default(),
            sink,
            &helix_core::VerifiedClauses::new(),
            &helix_core::BoundsElision::new(),
            &helix_core::OverflowElision::new(),
            plan,
        );
        let out = buf.borrow().join("");
        result
            .map(|_| out)
            .map_err(|e| helix_core::error::render_error_full(&e, src, "test.hx"))
    };
    let mut elided_total = 0usize;
    let mut rejected_total = 0usize;
    for (i, src) in CORPUS.iter().enumerate() {
        let program = match helix_core::lexer::lex(src)
            .ok()
            .and_then(|t| helix_core::parser::parse(t).ok())
        {
            Some(p) => p,
            None => continue,
        };
        let report = helix_check::discharge_list_elementwise(&program, src);
        let plan = helix_check::list_elementwise_elision(&report);
        helix_check::assert_list_elementwise_backed(&report, &plan).expect("honesty gate");
        elided_total += plan.len();
        rejected_total += report.total() - report.discharged();
        let interp = run_with(&program, src, Backend::Interp, &helix_core::ListElementwiseElision::new());
        let vm = run_with(&program, src, Backend::Vm, &plan);
        match (&interp, &vm) {
            (Ok(a), Ok(b)) => assert_eq!(a, b, "corpus[{i}] outputs differ with the K2 plan:\n{src}"),
            (Err(a), Err(b)) => {
                assert_eq!(a, b, "corpus[{i}] errors differ with the K2 plan:\n{src}");
            }
            (Ok(a), Err(b)) => panic!("corpus[{i}] evaluator ok ({a:?}) but VM failed with the K2 plan:\n{b}\n{src}"),
            (Err(a), Ok(b)) => panic!("corpus[{i}] evaluator failed:\n{a}\nbut VM ok ({b:?}) with the K2 plan\n{src}"),
        }
    }
    assert!(
        elided_total >= 8,
        "the corpus must exercise the raw-buffer list path (only {elided_total} accepted loops)"
    );
    assert!(
        rejected_total >= 5,
        "the corpus must exercise the reject boundary (only {rejected_total} rejected loops)"
    );
}

/// Verification is the compiler's default: with the same-compile Z3
/// discharge plan, VERIFIED clauses lose their runtime checks. The corpus
/// must stay byte-identical with and without the plan on both backends.
#[test]
fn elision_keeps_corpus_byte_identical() {
    let parse_opt = |src: &str| -> Option<helix_core::ast::Program> {
        let tokens = helix_core::lexer::lex(src).ok()?;
        helix_core::parser::parse(tokens).ok()
    };
    let run_with = |program: &helix_core::ast::Program,
                    src: &str,
                    backend: Backend,
                    plan: &helix_core::VerifiedClauses,
                    bounds: &helix_core::BoundsElision|
     -> Result<String, String> {
        let (sink, buf) = helix_core::interp::collecting_sink();
        let result = helix_core::run_program_ast_with_plans(
            program,
            src,
            "test.hx",
            backend,
            helix_core::interp::Limits::default(),
            sink,
            plan,
            bounds,
        );
        let out = buf.borrow().join("");
        result
            .map(|_| out)
            .map_err(|e| helix_core::error::render_error_full(&e, src, "test.hx"))
    };
    let mut elided_total = 0usize;
    for (i, src) in CORPUS.iter().enumerate() {
        let Some(program) = parse_opt(src) else {
            continue;
        };
        let report = helix_check::check_program(&program, src);
        let plan = helix_check::verified_clauses(&report);
        helix_check::assert_elision_backed(&report, &plan).expect("honesty gate");
        let bounds_report = helix_check::discharge_bounds(&program, src);
        let bounds = helix_check::bounds_elision(&bounds_report);
        helix_check::assert_bounds_backed(&bounds_report, &bounds).expect("bounds honesty gate");
        elided_total += plan.len();
        for backend in [Backend::Interp, Backend::Vm] {
            let plain = run_with(
                &program,
                src,
                backend,
                &helix_core::VerifiedClauses::new(),
                &helix_core::BoundsElision::new(),
            );
            let elided = run_with(&program, src, backend, &plan, &bounds);
            assert_eq!(
                plain, elided,
                "corpus[{i}] {backend:?} differs with elision:\n{src}"
            );
        }
    }
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("examples dir")
        .filter_map(|e| {
            let p = e.unwrap().path();
            if p.extension()?.to_str()? == "hx" {
                Some(p.file_name().unwrap().to_string_lossy().to_string())
            } else {
                None
            }
        })
        .collect();
    names.sort();
    for name in &names {
        let src = std::fs::read_to_string(format!("{dir}/{name}")).unwrap();
        let program = parse_opt(&src).expect("example parses");
        let report = helix_check::check_program(&program, &src);
        let plan = helix_check::verified_clauses(&report);
        helix_check::assert_elision_backed(&report, &plan).expect("honesty gate");
        let bounds_report = helix_check::discharge_bounds(&program, &src);
        let bounds = helix_check::bounds_elision(&bounds_report);
        helix_check::assert_bounds_backed(&bounds_report, &bounds).expect("bounds honesty gate");
        elided_total += plan.len();
        for backend in [Backend::Interp, Backend::Vm] {
            let plain = run_with(
                &program,
                &src,
                backend,
                &helix_core::VerifiedClauses::new(),
                &helix_core::BoundsElision::new(),
            );
            let elided = run_with(&program, &src, backend, &plan, &bounds);
            assert_eq!(plain, elided, "{name} {backend:?} differs with elision");
        }
    }
    assert!(
        elided_total > 0,
        "corpus and examples should exercise at least one VERIFIED elision"
    );
}
