//! Top-level run glue: source → tokens → AST → backend, plus the
//! disassembler entry point.

use crate::compile;
use crate::error::BraidError;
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
) -> Result<(), BraidError> {
    let tokens = crate::lexer::lex(src)?;
    let program = parser::parse(tokens)?;
    run_program_ast(&program, src, filename, backend, limits, sink)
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
) -> Result<(), BraidError> {
    match backend {
        Backend::Interp => {
            let mut interp = Interp::new(src, filename.to_string(), limits, sink);
            interp.run(program)
        }
        Backend::Vm => {
            let module = compile::compile(program, src);
            let vm = Vm::new(src, filename.to_string(), limits, sink, module);
            vm.run()?;
            Ok(())
        }
    }
}

/// Compile and return the disassembly listing.
pub fn disassemble(src: &str) -> Result<String, BraidError> {
    let tokens = crate::lexer::lex(src)?;
    let program = parser::parse(tokens)?;
    let module = compile::compile(&program, src);
    Ok(crate::dis::disassemble_source(&module, src))
}
