//! Errors and their rendering. A single error type serves both execution
//! backends, so a contract violation reported by the interpreter renders
//! byte-identically to one reported by the VM.

use crate::span::{SourceMap, Span};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    Lex,
    Parse,
    Name,
    Type,
    ZeroDivision,
    IndexBounds,
    Overflow,
    Contract,
    Recursion,
    StepBudget,
}

impl ErrorKind {
    pub fn tag(self) -> &'static str {
        match self {
            ErrorKind::Lex => "syntax",
            ErrorKind::Parse => "syntax",
            ErrorKind::Name => "name",
            ErrorKind::Type => "type",
            ErrorKind::ZeroDivision => "zero-division",
            ErrorKind::IndexBounds => "index-out-of-bounds",
            ErrorKind::Overflow => "overflow",
            ErrorKind::Contract => "contract-violation",
            ErrorKind::Recursion => "recursion-limit",
            ErrorKind::StepBudget => "step-budget",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClauseKind {
    Requires,
    Ensures,
}

impl ClauseKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ClauseKind::Requires => "requires",
            ClauseKind::Ensures => "ensures",
        }
    }
}

/// Which contract failed, for precise `contract-violation` reporting.
#[derive(Clone, Debug, PartialEq)]
pub struct ContractInfo {
    pub function: String,
    pub clause: ClauseKind,
    /// 1-based ordinal among that kind's clauses on the function.
    pub ordinal: usize,
    /// Source text of the failing contract expression.
    pub expr_text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HelixError {
    pub kind: ErrorKind,
    pub span: Span,
    pub message: String,
    pub contract: Option<ContractInfo>,
}

impl HelixError {
    pub fn new(kind: ErrorKind, span: Span, message: impl Into<String>) -> HelixError {
        HelixError {
            kind,
            span,
            message: message.into(),
            contract: None,
        }
    }

    /// Raw constructor (used before a source map exists).
    pub fn raw(kind: ErrorKind, span: Span, message: impl Into<String>) -> HelixError {
        HelixError::new(kind, span, message)
    }

    /// Attach contract context to this error.
    pub fn with_contract(mut self, info: ContractInfo) -> HelixError {
        self.contract = Some(info);
        self
    }
}

/// Build an `Err(HelixError)` for use with `?`-free early returns.
pub fn err<T>(kind: ErrorKind, span: Span, message: impl Into<String>) -> Result<T, HelixError> {
    Err(HelixError::new(kind, span, message))
}

/// Render an error with a source excerpt and caret, e.g.
///
/// ```text
/// error[contract-violation]: ensures #1 of 'dot' failed: result == sum(i, 0, n, a[i] * b[i]) is false
///   --> examples/dot.hx:5:14
///    |
///  5 | @ensures(result == sum(i, 0, n, a[i] * b[i]))
///    |              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
/// ```
pub fn render_error(e: &HelixError, src: &str, filename: &str) -> String {
    let map = SourceMap::new(src);
    let (line, col) = map.line_col(e.span.start);
    let line_text = map.line_text(src, e.span.start);

    let header = match &e.contract {
        Some(c) => format!(
            "error[{}]: {} #{} of '{}' failed: {} is false",
            e.kind.tag(),
            c.clause.as_str(),
            c.ordinal,
            c.function,
            c.expr_text
        ),
        None => format!("error[{}]: {}", e.kind.tag(), e.message),
    };

    let mut out = String::new();
    out.push_str(&header);
    out.push('\n');
    out.push_str(&format!("  --> {filename}:{line}:{col}\n"));
    let line_no_str = line.to_string();
    let gutter = line_no_str.len();
    out.push_str(&format!("{} |\n", " ".repeat(gutter + 1)));
    out.push_str(&format!("{line_no_str} | {line_text}\n"));
    // Caret under the offending span, clamped to this line.
    let caret_start = e.span.start.saturating_sub(map_line_start(&map, e.span.start));
    let span_on_line = e
        .span
        .end
        .saturating_sub(e.span.start)
        .max(1)
        .min(line_text.len().saturating_sub(caret_start).max(1));
    out.push_str(&format!(
        "{} | {}{}\n",
        " ".repeat(gutter + 1),
        " ".repeat(caret_start),
        "^".repeat(span_on_line)
    ));
    out
}

fn map_line_start(map: &SourceMap, offset: usize) -> usize {
    let (_, col) = map.line_col(offset);
    offset.saturating_sub(col - 1)
}

/// Full rendering including the contract note line when present.
pub fn render_error_full(e: &HelixError, src: &str, filename: &str) -> String {
    let mut base = render_error(e, src, filename);
    if let Some(c) = &e.contract {
        base.push_str(&format!(
            "\nnote: failing clause: {} #{} of function '{}'",
            c.clause.as_str(),
            c.ordinal,
            c.function
        ));
    }
    base
}
