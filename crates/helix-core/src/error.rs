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
    /// An explicit `help:` suggestion; when absent, `help_for` supplies one
    /// from the message where a suggestion exists.
    pub help: Option<String>,
}

impl HelixError {
    pub fn new(kind: ErrorKind, span: Span, message: impl Into<String>) -> HelixError {
        HelixError {
            kind,
            span,
            message: message.into(),
            contract: None,
            help: None,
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

    /// Attach an explicit `help:` suggestion to this error.
    pub fn with_help(mut self, help: impl Into<String>) -> HelixError {
        self.help = Some(help.into());
        self
    }

    /// The help line for this error: the explicit suggestion if one was
    /// attached, otherwise the message-derived suggestion (if any).
    pub fn help_text(&self) -> Option<String> {
        self.help
            .clone()
            .or_else(|| help_for(self.kind, &self.message))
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
    if let Some(help) = e.help_text() {
        out.push_str(&format!("help: {help}\n"));
    }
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

/// Plain-English `help:` suggestions derived from an error message. Kept in
/// one place so the evaluator and the VM render identical help text.
pub fn help_for(kind: ErrorKind, message: &str) -> Option<String> {
    let m = message;
    if kind == ErrorKind::Contract {
        return Some("the contract is the specification: fix the body or the contract".into());
    }
    // Lexer.
    if m.starts_with("tabs are not allowed in indentation") {
        return Some("replace the tab with spaces (4 per block level)".into());
    }
    if m.starts_with("unindent does not match") {
        return Some("align the line with an enclosing block's indentation".into());
    }
    if m.starts_with("unexpected character '!'") {
        return Some("use 'not' for logical negation; Helix has no '!' operator".into());
    }
    if m.starts_with("unexpected character") {
        return Some("remove the character or check for a typo".into());
    }
    if m.starts_with("unterminated string literal") {
        return Some("close the string with a matching quote on the same line".into());
    }
    if m.starts_with("integer literal does not fit") {
        return Some("Helix integers are 64-bit signed; there is no arbitrary-precision promotion".into());
    }
    if m.starts_with("invalid float literal") {
        return Some("write a float like 1.5 or 1e-3".into());
    }
    // Parser.
    if m.starts_with("unexpected indent at top level") {
        return Some("remove the leading spaces; only blocks after ':' are indented".into());
    }
    if m.starts_with("nested function definitions") {
        return Some("move the inner `def` to the top level".into());
    }
    if m.starts_with("'return' outside of a function") {
        return Some("`return` can only appear inside a `def` body".into());
    }
    if m.starts_with("contract decorators are only allowed") {
        return Some("place @requires/@ensures directly above a top-level `def`".into());
    }
    if m.starts_with("cannot assign to this expression") {
        return Some("assign to a name (`x = ...`) or an index (`xs[i] = ...`)".into());
    }
    if m.starts_with("unknown decorator") {
        return Some("use @requires(...) or @ensures(...)".into());
    }
    if m.starts_with("'") && m.contains("is a reserved builtin or contract binder") {
        return Some("choose a different function name".into());
    }
    if m.starts_with("duplicate parameter name") {
        return Some("rename one of the parameters".into());
    }
    if m.starts_with("expected an indented block after ':'") {
        return Some("indent the body by 4 spaces".into());
    }
    if m.starts_with("unexpected end of file inside an indented block") {
        return Some("the block is not finished; add its body or remove the ':'".into());
    }
    if m.starts_with("chained comparisons are not supported") {
        return Some("combine with `and`: `1 < 2 and 2 < 3`".into());
    }
    if m.starts_with("a list comprehension needs 'for' before 'if'") {
        return Some("write `[expr for x in xs if cond]`".into());
    }
    if m.starts_with("a trailing comma before ']'") {
        return Some("remove the comma after the last element".into());
    }
    if m.starts_with("multiple 'for' clauses in a list comprehension") {
        return Some("use one `for` clause; nest comprehensions for multiple loops".into());
    }
    if m.starts_with("expected ':'") {
        return Some("block headers (def/if/elif/else/while) end with ':'".into());
    }
    if m.starts_with("expected a parameter name") {
        return Some("write `def name(a, b):` with parameter names separated by commas".into());
    }
    if m.starts_with("expected an expression") {
        return Some("check for a stray operator or a missing operand".into());
    }
    if m.starts_with("expected a function name after 'def'") {
        return Some("write `def name(...):`".into());
    }
    if m.starts_with("expected end of line") {
        return Some("one statement per line; remove the extra tokens".into());
    }
    if m.starts_with("expected a loop variable name after 'for'") {
        return Some("write `[expr for x in xs]`".into());
    }
    if m.starts_with("expected 'in' after the comprehension loop variable") {
        return Some("write `[expr for x in xs]`".into());
    }
    if m.starts_with("first argument of ") {
        return Some("the binder is a name: `forall(i, lo, hi, body)`".into());
    }
    if m.starts_with("old(x) takes the name of a parameter") {
        return Some("old(...) takes a parameter name, e.g. `old(x)`".into());
    }
    if m.starts_with("old(x) takes exactly 1 argument") {
        return Some("write `old(x)` with one parameter name".into());
    }
    // Runtime.
    if m.starts_with("name '") && m.ends_with("' is not defined") {
        return Some("assign it before use, or check the spelling".into());
    }
    if m.starts_with("unknown function '") {
        return Some("define it with `def` before calling it, or check the spelling".into());
    }
    if m.starts_with("'") && m.ends_with("' is not a function and cannot be called") {
        return Some("only defined functions and builtins can be called".into());
    }
    if m.starts_with("function '") && m.contains("cannot be used as a value") {
        return Some("call it instead, e.g. `f(...)`; functions are not first-class".into());
    }
    if m.starts_with("builtin '") && m.contains("cannot be used as a value") {
        return Some("call it instead, e.g. `len(xs)`".into());
    }
    if m.contains("must be a bool, got") {
        return Some("Helix has no truthiness; compare explicitly, e.g. `x != 0`".into());
    }
    if m.starts_with("left operand of") || m.starts_with("right operand of") {
        return Some("Helix has no truthiness; compare explicitly, e.g. `x != 0`".into());
    }
    if m.starts_with("list index") && m.contains("is negative") {
        return Some("Helix has no negative indexing; use `xs[len(xs) - 1]`".into());
    }
    if m.starts_with("list index") && m.contains("is out of bounds") {
        return Some("valid indices are 0 to len(xs) - 1".into());
    }
    if m.starts_with("array index") && m.contains("is negative") {
        return Some("Helix has no negative indexing; use `a[len(a) - 1]`".into());
    }
    if m.starts_with("array index") && m.contains("is out of bounds") {
        return Some("valid indices are 0 to len(a) - 1".into());
    }
    if m.starts_with("list index must be an int") || m.starts_with("array index must be an int") {
        return Some("indices are integers; convert with `// 1` if needed".into());
    }
    if m.contains("division by zero") || m.contains("modulo by zero") {
        return Some("guard the divisor, e.g. `if d != 0:`".into());
    }
    if m.starts_with("integer overflow in") {
        return Some("Helix integers are 64-bit signed; there is no arbitrary-precision promotion".into());
    }
    if m.starts_with("math domain error in sqrt()") {
        return Some("sqrt() needs a non-negative argument".into());
    }
    if m.starts_with("math domain error in log()") {
        return Some("log() needs a positive argument".into());
    }
    if m.starts_with("math range error in exp()") {
        return Some("exp() overflows above about 709.78".into());
    }
    if m.starts_with("len() expects") {
        return Some("len() works on lists, arrays, and strings".into());
    }
    if m.starts_with("zeros() length must be non-negative") {
        return Some("pass a length >= 0".into());
    }
    if m.starts_with("zeros() expects an int length") {
        return Some("pass an integer length, e.g. `zeros(n)`".into());
    }
    if m.starts_with("list comprehension expects a list") {
        return Some("comprehensions iterate over lists; use a list literal or a list variable".into());
    }
    if m.starts_with("array element must be a number") {
        return Some("dense arrays hold floats; assign a number".into());
    }
    if m.starts_with("cannot order") {
        return Some("compare values of the same kind (numbers with numbers, strings with strings)".into());
    }
    if m.starts_with("unary '-' expects a number") {
        return Some("unary '-' needs an int or float".into());
    }
    if m.starts_with("min() expects numbers") || m.starts_with("max() expects numbers") {
        return Some("min()/max() take two numbers of the same kind".into());
    }
    if m.starts_with("list replication count must be non-negative") {
        return Some("use a count >= 0".into());
    }
    if m.starts_with("list replication requires an int count") {
        return Some("use an integer count, e.g. `[0.0] * n`".into());
    }
    if m.starts_with("cannot index-assign into") {
        return Some("only lists and arrays support index assignment".into());
    }
    if m.ends_with("is not indexable") {
        return Some("only lists, arrays, and strings can be indexed".into());
    }
    if m.starts_with("recursion limit exceeded") {
        return Some("check the base case; the limit is 64 nested calls".into());
    }
    if m.starts_with("step budget exceeded") {
        return Some("check the loop condition; the step budget guards against infinite loops".into());
    }
    if m.starts_with("old(") && m.contains("is only available in ensures clauses") {
        return Some("move old(...) to an @ensures clause".into());
    }
    if m.starts_with("'result' names the return value") {
        return Some("move `result` to an @ensures clause".into());
    }
    if m.starts_with("old(") && m.contains("which is not a parameter") {
        return Some("old(...) takes the name of one of the function's parameters".into());
    }
    if m.starts_with("user-defined functions may not be called inside contract expressions") {
        return Some("contracts are pure expressions over the function's parameters".into());
    }
    if m.starts_with("maxof() over an empty range") {
        return Some("guard with a requires clause that lo < hi".into());
    }
    if m.contains("unsupported operand types") {
        return Some("check the operand types; '+' adds numbers or concatenates lists/strings".into());
    }
    if m.contains("expects a number") || m.contains("expects numbers") {
        return Some("pass numbers (int or float) of the same kind".into());
    }
    if m.contains("argument(s), found") {
        return Some("check the call's argument count".into());
    }
    if m.contains("range bound must be an int") {
        return Some("range bounds (lo, hi) are integers".into());
    }
    None
}

/// Closest candidate name within a small edit distance, for "did you mean"
/// suggestions. Deterministic: smallest distance, then alphabetical.
pub fn suggest_name<'a, I: IntoIterator<Item = &'a str>>(name: &str, candidates: I) -> Option<String> {
    if name.len() < 3 {
        return None;
    }
    let mut best: Option<(usize, String)> = None;
    for cand in candidates {
        if cand == name || cand.len() < 2 {
            continue;
        }
        let d = edit_distance(name, cand);
        if d > 2 {
            continue;
        }
        let first_same = name.chars().next() == cand.chars().next();
        if d > 1 && !first_same {
            continue;
        }
        let better = match &best {
            None => true,
            Some((bd, bc)) => d < *bd || (d == *bd && cand < bc.as_str()),
        };
        if better {
            best = Some((d, cand.to_string()));
        }
    }
    best.map(|(_, c)| c)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}
