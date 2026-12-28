//! The Helix formatter (stage G2): deterministic, idempotent, comment-preserving.
//!
//! The formatter is token-based: it re-emits the program's tokens with
//! canonical spacing and 4-space indentation, keeps comments and blank lines
//! (collapsing runs of blank lines to one), places contract clauses directly
//! above the `def` they decorate, and wraps lines longer than [`LINE_WIDTH`]
//! at the outermost comma-separated bracket group. Formatting never changes
//! what a program does: the token stream (and therefore the AST) is
//! preserved, and the differential tests run the whole corpus before and
//! after formatting.

use crate::error::HelixError;
use crate::lexer;
use crate::parser;
use crate::token::{Keyword, Tok, Token};

pub const LINE_WIDTH: usize = 100;
const INDENT: usize = 4;

enum Logical {
    Blank,
    Comment {
        indent: usize,
        text: String,
    },
    Code {
        indent: usize,
        text: String,
        trailing: Option<String>,
        inner_comments: Vec<String>,
    },
}

struct CodeBuilder {
    indent: usize,
    text: String,
    trailing: Option<String>,
    inner_comments: Vec<String>,
}

/// Format a Helix program. Refuses to format a program that does not lex and
/// parse: the diagnostic is the normal syntax error.
pub fn format_source(src: &str) -> Result<String, HelixError> {
    let tokens = lexer::lex(src)?;
    parser::parse(tokens)?;
    let logical = scan_logical_lines(src);
    let mut out: Vec<String> = Vec::new();
    let mut levels: Vec<usize> = vec![0];
    let mut pending_blank = false;
    let mut in_contract_block = false;
    for item in logical {
        match item {
            Logical::Blank => {
                pending_blank = true;
            }
            Logical::Comment { indent, text } => {
                let level = comment_level(&levels, indent);
                if pending_blank && !out.is_empty() && !in_contract_block {
                    out.push(String::new());
                }
                pending_blank = false;
                out.push(format!("{}{}", " ".repeat(level * INDENT), text));
            }
            Logical::Code {
                indent,
                text,
                trailing,
                inner_comments,
            } => {
                while indent < *levels.last().unwrap() {
                    levels.pop();
                }
                if indent > *levels.last().unwrap() {
                    levels.push(indent);
                }
                let level = levels.len() - 1;
                let ind = level * INDENT;
                let line_src = format!("{text}\n");
                let toks: Vec<Token> = lexer::lex(&line_src)?
                    .into_iter()
                    .filter(|t| !matches!(t.kind, Tok::Newline | Tok::Eof))
                    .collect();
                let is_contract = matches!(toks.first().map(|t| &t.kind), Some(Tok::At));
                let is_def = matches!(toks.first().map(|t| &t.kind), Some(Tok::Kw(Keyword::Def)));
                let suppress_blank = in_contract_block && (is_contract || is_def);
                if pending_blank && !out.is_empty() && !suppress_blank {
                    out.push(String::new());
                }
                pending_blank = false;
                for c in &inner_comments {
                    out.push(format!("{}{}", " ".repeat(ind), c));
                }
                let rendered = render_tokens(&toks, &line_src);
                let mut lines = if ind + rendered.len() > LINE_WIDTH {
                    wrap_tokens(&toks, &line_src, ind)
                } else {
                    vec![format!("{}{}", " ".repeat(ind), rendered)]
                };
                if let Some(c) = &trailing {
                    if let Some(last) = lines.last_mut() {
                        last.push_str("  ");
                        last.push_str(c);
                    }
                }
                out.extend(lines.drain(..));
                in_contract_block = is_contract;
            }
        }
    }
    while out.last().map_or(false, |l| l.is_empty()) {
        out.pop();
    }
    if out.is_empty() {
        Ok(String::new())
    } else {
        let mut s = out.join("\n");
        s.push('\n');
        Ok(s)
    }
}

fn comment_level(levels: &[usize], indent: usize) -> usize {
    let mut lvl = 0;
    for (i, &lv) in levels.iter().enumerate() {
        if lv <= indent {
            lvl = i;
        }
    }
    if indent > *levels.last().unwrap() {
        lvl = levels.len();
    }
    lvl
}

/// Split the source into logical lines: blank lines, comment-only lines, and
/// code lines (with bracket continuations joined, trailing comments split
/// off, and comments inside continuations collected).
fn scan_logical_lines(src: &str) -> Vec<Logical> {
    let mut out: Vec<Logical> = Vec::new();
    let mut depth: i32 = 0;
    let mut cur: Option<CodeBuilder> = None;
    let mut i = 0usize;
    let bytes = src.as_bytes();
    while i < bytes.len() {
        let line_start = i;
        let mut j = i;
        while j < bytes.len() && bytes[j] != b'\n' {
            j += 1;
        }
        let line = src[line_start..j].trim_end_matches('\r');
        let next = if j < bytes.len() { j + 1 } else { j };
        i = next;
        let indent = line.bytes().take_while(|b| *b == b' ').count();
        let rest = &line[indent..];
        if depth == 0 && cur.is_none() {
            if rest.trim().is_empty() {
                out.push(Logical::Blank);
                continue;
            }
            if rest.starts_with('#') {
                out.push(Logical::Comment {
                    indent,
                    text: rest.trim_end().to_string(),
                });
                continue;
            }
        }
        // Split the code part from a trailing comment, tracking strings and
        // bracket depth (the lexer's string rule: no escapes, quote ends it).
        let rb = rest.as_bytes();
        let mut k = 0usize;
        let mut in_str: Option<u8> = None;
        let mut comment: Option<String> = None;
        while k < rb.len() {
            let b = rb[k];
            if let Some(q) = in_str {
                if b == q {
                    in_str = None;
                }
                k += 1;
                continue;
            }
            match b {
                b'"' | b'\'' => in_str = Some(b),
                b'#' => {
                    comment = Some(rest[k..].trim_end().to_string());
                    break;
                }
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                _ => {}
            }
            k += 1;
        }
        let code = rest[..k].trim();
        match &mut cur {
            None => {
                let mut b = CodeBuilder {
                    indent,
                    text: code.to_string(),
                    trailing: comment,
                    inner_comments: Vec::new(),
                };
                if depth == 0 {
                    out.push(Logical::Code {
                        indent: b.indent,
                        text: std::mem::take(&mut b.text),
                        trailing: b.trailing.take(),
                        inner_comments: std::mem::take(&mut b.inner_comments),
                    });
                } else {
                    cur = Some(b);
                }
            }
            Some(b) => {
                if !code.is_empty() {
                    b.text.push(' ');
                    b.text.push_str(code);
                }
                if let Some(c) = comment {
                    b.inner_comments.push(c);
                }
                if depth == 0 {
                    let b = cur.take().unwrap();
                    out.push(Logical::Code {
                        indent: b.indent,
                        text: b.text,
                        trailing: b.trailing,
                        inner_comments: b.inner_comments,
                    });
                }
            }
        }
    }
    if let Some(b) = cur {
        out.push(Logical::Code {
            indent: b.indent,
            text: b.text,
            trailing: b.trailing,
            inner_comments: b.inner_comments,
        });
    }
    out
}

fn is_atom_end(t: &Tok) -> bool {
    matches!(
        t,
        Tok::Int(_)
            | Tok::Float(_)
            | Tok::Str(_)
            | Tok::Ident(_)
            | Tok::Kw(Keyword::True)
            | Tok::Kw(Keyword::False)
            | Tok::Kw(Keyword::None_)
            | Tok::RParen
            | Tok::RBracket
    )
}

fn is_unary_minus(tokens: &[Token], idx: usize) -> bool {
    is_unary_minus_ctx(tokens, idx, false)
}

fn is_unary_minus_ctx(tokens: &[Token], idx: usize, lead_binary: bool) -> bool {
    if !matches!(tokens[idx].kind, Tok::Minus) {
        return false;
    }
    if idx == 0 {
        return !lead_binary;
    }
    !is_atom_end(&tokens[idx - 1].kind)
}

fn token_text(t: &Token, src: &str) -> String {
    match &t.kind {
        Tok::Int(_) | Tok::Float(_) => src[t.span.start..t.span.end].to_string(),
        Tok::Str(s) => {
            if s.contains('"') {
                format!("'{s}'")
            } else {
                format!("\"{s}\"")
            }
        }
        Tok::Ident(n) => n.clone(),
        Tok::Kw(k) => k.as_str().to_string(),
        Tok::Plus => "+".into(),
        Tok::Minus => "-".into(),
        Tok::Star => "*".into(),
        Tok::Slash => "/".into(),
        Tok::SlashSlash => "//".into(),
        Tok::Percent => "%".into(),
        Tok::Eq => "==".into(),
        Tok::Ne => "!=".into(),
        Tok::Lt => "<".into(),
        Tok::Le => "<=".into(),
        Tok::Gt => ">".into(),
        Tok::Ge => ">=".into(),
        Tok::Assign => "=".into(),
        Tok::LParen => "(".into(),
        Tok::RParen => ")".into(),
        Tok::LBracket => "[".into(),
        Tok::RBracket => "]".into(),
        Tok::Comma => ",".into(),
        Tok::Colon => ":".into(),
        Tok::At => "@".into(),
        Tok::Newline | Tok::Indent | Tok::Dedent | Tok::Eof => String::new(),
    }
}

fn space_between(tokens: &[Token], i: usize, lead_binary: bool) -> bool {
    if i == 0 {
        return false;
    }
    let prev = &tokens[i - 1].kind;
    let cur = &tokens[i].kind;
    if matches!(cur, Tok::Comma | Tok::Colon | Tok::RParen | Tok::RBracket) {
        return false;
    }
    if matches!(cur, Tok::LParen) {
        return !matches!(prev, Tok::Ident(_) | Tok::RParen | Tok::RBracket);
    }
    if matches!(cur, Tok::LBracket) {
        return !matches!(
            prev,
            Tok::Ident(_)
                | Tok::RParen
                | Tok::RBracket
                | Tok::Str(_)
                | Tok::LParen
                | Tok::LBracket
                | Tok::At
        );
    }
    if matches!(prev, Tok::LParen | Tok::LBracket | Tok::At) {
        return false;
    }
    if matches!(prev, Tok::Minus) && is_unary_minus_ctx(tokens, i - 1, lead_binary) {
        return false;
    }
    true
}

fn render_tokens(tokens: &[Token], src: &str) -> String {
    render_tokens_ctx(tokens, src, false)
}

fn render_tokens_ctx(tokens: &[Token], src: &str, lead_binary: bool) -> String {
    let mut out = String::new();
    for (i, t) in tokens.iter().enumerate() {
        if space_between(tokens, i, lead_binary) {
            out.push(' ');
        }
        out.push_str(&token_text(t, src));
    }
    out
}

/// Render a token slice at `indent`. Lines longer than [`LINE_WIDTH`] wrap
/// at the outermost bracket group with at least two comma-separated items
/// (one item per line); an item that is still too long breaks at its
/// shallowest binary operator first, then at its own bracket groups.
fn wrap_tokens(tokens: &[Token], src: &str, indent: usize) -> Vec<String> {
    wrap_tokens_mode(tokens, src, indent, false, false)
}

fn wrap_tokens_mode(
    tokens: &[Token],
    src: &str,
    indent: usize,
    prefer_ops: bool,
    lead_binary: bool,
) -> Vec<String> {
    let flat = render_tokens_ctx(tokens, src, lead_binary);
    if indent + flat.len() <= LINE_WIDTH {
        return vec![format!("{}{}", " ".repeat(indent), flat)];
    }
    if prefer_ops {
        if let Some((idx, after)) = find_break_op(tokens) {
            return break_at_op(tokens, src, indent, idx, after);
        }
    }
    if let Some((open, close)) = find_wrap_group(tokens) {
        let mut lines: Vec<String> = Vec::new();
        let head = render_tokens_ctx(&tokens[..=open], src, lead_binary);
        lines.push(format!("{}{}", " ".repeat(indent), head));
        let items = split_items(&tokens[open + 1..close]);
        let inner_indent = indent + INDENT;
        for (k, item) in items.iter().enumerate() {
            let is_last = k + 1 == items.len();
            let mut item_lines = wrap_tokens_mode(item, src, inner_indent, true, false);
            if !is_last {
                if let Some(last) = item_lines.last_mut() {
                    last.push(',');
                }
            }
            lines.extend(item_lines);
        }
        let tail = render_tokens(&tokens[close..], src);
        lines.push(format!("{}{}", " ".repeat(indent), tail));
        return lines;
    }
    if let Some((idx, after)) = find_break_op(tokens) {
        return break_at_op(tokens, src, indent, idx, after);
    }
    vec![format!("{}{}", " ".repeat(indent), flat)]
}

fn break_at_op(
    tokens: &[Token],
    src: &str,
    indent: usize,
    idx: usize,
    after: bool,
) -> Vec<String> {
    let (head, cont): (&[Token], &[Token]) = if after {
        (&tokens[..=idx], &tokens[idx + 1..])
    } else {
        (&tokens[..idx], &tokens[idx..])
    };
    let mut lines = wrap_tokens_mode(head, src, indent, true, false);
    lines.extend(wrap_tokens_mode(cont, src, indent + INDENT, true, !after));
    lines
}

/// Precedence rank of a breakable token (lower binds looser); `None` for
/// tokens that are not break points.
fn break_precedence(tokens: &[Token], idx: usize) -> Option<(u8, bool)> {
    let t = &tokens[idx].kind;
    let rank = match t {
        Tok::Assign => (0, true),
        Tok::Kw(Keyword::Implies) => (1, false),
        Tok::Kw(Keyword::Or) => (2, false),
        Tok::Kw(Keyword::And) => (3, false),
        Tok::Eq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge => (4, false),
        Tok::Plus => (5, false),
        Tok::Minus => {
            if is_unary_minus(tokens, idx) {
                return None;
            }
            (5, false)
        }
        Tok::Star | Tok::Slash | Tok::SlashSlash | Tok::Percent => (6, false),
        _ => return None,
    };
    Some(rank)
}

/// The shallowest breakable operator, lowest precedence first, first
/// occurrence among equals.
fn find_break_op(tokens: &[Token]) -> Option<(usize, bool)> {
    let mut depth = 0i32;
    let mut best: Option<(i32, u8, usize, bool)> = None;
    for (i, t) in tokens.iter().enumerate() {
        match t.kind {
            Tok::LParen | Tok::LBracket => depth += 1,
            Tok::RParen | Tok::RBracket => depth -= 1,
            _ => {
                if let Some((rank, after)) = break_precedence(tokens, i) {
                    let cand = (depth, rank, i, after);
                    let better = match best {
                        None => true,
                        Some((bd, br, _, _)) => depth < bd || (depth == bd && rank < br),
                    };
                    if better {
                        best = Some(cand);
                    }
                }
            }
        }
    }
    best.map(|(_, _, i, after)| (i, after))
}

/// The outermost bracket group (descending into single-item groups) whose
/// own level has at least one comma.
fn find_wrap_group(tokens: &[Token]) -> Option<(usize, usize)> {
    let mut i = 0usize;
    while i < tokens.len() {
        if matches!(tokens[i].kind, Tok::LParen | Tok::LBracket) {
            let mut depth = 0i32;
            let mut close = None;
            let mut has_comma = false;
            for (k, t) in tokens.iter().enumerate().skip(i) {
                match t.kind {
                    Tok::LParen | Tok::LBracket => depth += 1,
                    Tok::RParen | Tok::RBracket => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(k);
                            break;
                        }
                    }
                    Tok::Comma if depth == 1 => has_comma = true,
                    _ => {}
                }
            }
            let close = close?;
            if has_comma {
                return Some((i, close));
            }
            if let Some(inner) = find_wrap_group(&tokens[i + 1..close]) {
                return Some((i + 1 + inner.0, i + 1 + inner.1));
            }
            i = close + 1;
        } else {
            i += 1;
        }
    }
    None
}

fn split_items(tokens: &[Token]) -> Vec<&[Token]> {
    let mut items = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (k, t) in tokens.iter().enumerate() {
        match t.kind {
            Tok::LParen | Tok::LBracket => depth += 1,
            Tok::RParen | Tok::RBracket => depth -= 1,
            Tok::Comma if depth == 0 => {
                items.push(&tokens[start..k]);
                start = k + 1;
            }
            _ => {}
        }
    }
    if start < tokens.len() {
        items.push(&tokens[start..]);
    }
    items
}
