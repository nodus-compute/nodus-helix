//! Helix core: lexer, parser, contracts, tree-walking evaluator, bytecode
//! compiler, and stack VM. One AST, two backends, one set of value semantics.

pub mod ast;
pub mod builtins;
pub mod compile;
pub mod dis;
pub mod emit;
pub mod emit_triton;
pub mod error;
pub mod fmt;
pub mod interp;
pub mod lexer;
pub mod mutate;
pub mod native;
pub mod parser;
pub mod program;
pub mod span;
pub mod token;
pub mod value;
pub mod verify;
pub mod vm;

pub use error::{HelixError, ClauseKind, ErrorKind};
pub use interp::Limits;
pub use program::{
    disassemble, disassemble_with_plans, run_program_ast, run_program_ast_with_all_plans,
    run_program_ast_with_plans, run_program_ast_with_verified, run_source,
    run_source_with_verified, Backend,
};
pub use verify::{BoundsElision, ListElementwiseElision, OverflowElision, VerifiedClauses};
