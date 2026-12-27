//! Shared helpers for Braid integration tests.

use braid_core::error::render_error_full;
use braid_core::interp::{collecting_sink, Limits};
use braid_core::{run_program_ast, run_source, Backend};

/// Run source on one backend, returning joined stdout or the rendered error.
pub fn run_backend(src: &str, backend: Backend) -> Result<String, String> {
    run_backend_named(src, "test.bra", backend)
}

pub fn run_backend_named(src: &str, filename: &str, backend: Backend) -> Result<String, String> {
    let (sink, buf) = collecting_sink();
    let result = run_source(src, filename, backend, Limits::default(), sink);
    let out = buf.borrow().join("");
    result.map(|_| out).map_err(|e| render_error_full(&e, src, filename))
}

/// Run an already-parsed (possibly mutated) program on one backend.
pub fn run_program_on(
    program: &braid_core::ast::Program,
    src: &str,
    backend: Backend,
) -> Result<String, String> {
    let (sink, buf) = collecting_sink();
    let result = run_program_ast(program, src, "test.bra", backend, Limits::default(), sink);
    let out = buf.borrow().join("");
    result.map(|_| out).map_err(|e| render_error_full(&e, src, "test.bra"))
}

/// Parse source into a program (test helper).
pub fn parse(src: &str) -> braid_core::ast::Program {
    let tokens = braid_core::lexer::lex(src).expect("lex");
    braid_core::parser::parse(tokens).expect("parse")
}

/// Convenience: output of an interpreter/VM pair as (interp, vm).
pub fn run_pair(src: &str) -> (Result<String, String>, Result<String, String>) {
    (run_backend(src, Backend::Interp), run_backend(src, Backend::Vm))
}
