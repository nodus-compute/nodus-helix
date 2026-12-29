//! Top-level run glue: source → tokens → AST → backend, plus the
//! disassembler entry point.

use crate::compile;
use crate::error::HelixError;
use crate::interp::{Interp, Limits, SharedSink};
use crate::parser;
use crate::vm::Vm;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Tree-walking evaluator (the executable specification).
    Interp,
    /// Bytecode compiler + stack VM.
    Vm,
}

/// Run a source file on the chosen backend. Output goes through `sink`.
pub fn run_source(
    src: &str,
    filename: &str,
    backend: Backend,
    limits: Limits,
    sink: SharedSink,
) -> Result<(), HelixError> {
    run_source_with_verified(
        src,
        filename,
        backend,
        limits,
        sink,
        &crate::verify::VerifiedClauses::new(),
    )
}

/// Run a source file with a static-discharge elision plan: clauses the
/// same-compile Z3 discharge proved (VERIFIED) are not checked at runtime.
pub fn run_source_with_verified(
    src: &str,
    filename: &str,
    backend: Backend,
    limits: Limits,
    sink: SharedSink,
    verified: &crate::verify::VerifiedClauses,
) -> Result<(), HelixError> {
    let tokens = crate::lexer::lex(src)?;
    let program = parser::parse(tokens)?;
    run_program_ast_with_verified(&program, src, filename, backend, limits, sink, verified)
}

/// Run an already-parsed program (used by the mutation harness, which runs
/// mutated ASTs against the original source for error text and spans).
pub fn run_program_ast(
    program: &crate::ast::Program,
    src: &str,
    filename: &str,
    backend: Backend,
    limits: Limits,
    sink: SharedSink,
) -> Result<(), HelixError> {
    run_program_ast_with_verified(
        program,
        src,
        filename,
        backend,
        limits,
        sink,
        &crate::verify::VerifiedClauses::new(),
    )
}

/// Run an already-parsed program with a static-discharge elision plan.
pub fn run_program_ast_with_verified(
    program: &crate::ast::Program,
    src: &str,
    filename: &str,
    backend: Backend,
    limits: Limits,
    sink: SharedSink,
    verified: &crate::verify::VerifiedClauses,
) -> Result<(), HelixError> {
    run_program_ast_with_plans(
        program,
        src,
        filename,
        backend,
        limits,
        sink,
        verified,
        &crate::verify::BoundsElision::new(),
    )
}

/// Run an already-parsed program with both elision plans: VERIFIED contract
/// clauses (no runtime checks) and discharged bounds checks (no native
/// bounds guard).
pub fn run_program_ast_with_plans(
    program: &crate::ast::Program,
    src: &str,
    filename: &str,
    backend: Backend,
    limits: Limits,
    sink: SharedSink,
    verified: &crate::verify::VerifiedClauses,
    bounds: &crate::verify::BoundsElision,
) -> Result<(), HelixError> {
    run_program_ast_with_all_plans(
        program,
        src,
        filename,
        backend,
        limits,
        sink,
        verified,
        bounds,
        &crate::verify::OverflowElision::new(),
        &crate::verify::ListElementwiseElision::new(),
    )
}

/// Run an already-parsed program with all four elision plans: VERIFIED
/// contract clauses, discharged bounds checks, discharged overflow-free
/// integer reductions (I1b), and proven fresh/unshared list elementwise
/// loops (K2).
pub fn run_program_ast_with_all_plans(
    program: &crate::ast::Program,
    src: &str,
    filename: &str,
    backend: Backend,
    limits: Limits,
    sink: SharedSink,
    verified: &crate::verify::VerifiedClauses,
    bounds: &crate::verify::BoundsElision,
    overflow: &crate::verify::OverflowElision,
    list_ew: &crate::verify::ListElementwiseElision,
) -> Result<(), HelixError> {
    match backend {
        Backend::Interp => {
            let mut interp = Interp::with_verified(
                src,
                filename.to_string(),
                limits,
                sink,
                verified.clone(),
            );
            interp.run(program)
        }
        Backend::Vm => {
            let module = compile::compile_with_all_plans(program, src, verified, bounds, overflow, list_ew);
            let vm = Vm::new(src, filename.to_string(), limits, sink, module);
            vm.run()?;
            Ok(())
        }
    }
}

/// Compile and return the disassembly listing.
pub fn disassemble(src: &str) -> Result<String, HelixError> {
    let tokens = crate::lexer::lex(src)?;
    let program = parser::parse(tokens)?;
    let module = compile::compile(&program, src);
    Ok(crate::dis::disassemble_source(&module, src))
}

/// Compile with the elision plans and return the disassembly listing with
/// each function's verification status in its header.
pub fn disassemble_with_plans(
    src: &str,
    verified: &crate::verify::VerifiedClauses,
    bounds: &crate::verify::BoundsElision,
    statuses: &std::collections::HashMap<String, String>,
) -> Result<String, HelixError> {
    let tokens = crate::lexer::lex(src)?;
    let program = parser::parse(tokens)?;
    let module = compile::compile_with_plans(&program, src, verified, bounds);
    Ok(crate::dis::disassemble_source_with_status(
        &module, src, statuses,
    ))
}
