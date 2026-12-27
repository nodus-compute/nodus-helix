//! The Braid lexer: a Python-style, indentation-aware tokenizer.
//!
//! Produces `NEWLINE`, `INDENT`, and `DEDENT` tokens. Lines inside open
//! `(...)` or `[...]` are implicitly continued (no NEWLINE, no indent
//! measurement). Tabs in indentation are rejected so block structure is
//! unambiguous.

use crate::error::{err, ErrorKind};
use crate::span::{SourceMap, Span};
use crate::token::{Keyword, Tok, Token};

pub fn lex(src: &str) -> Result<Vec<Token>, crate::error::BraidError> {
    Lexer::new(src).run()
}

struct Lexer<'s> {
    src: &'s str,
    bytes: &'s [u8],
    pos: usize,
    tokens: Vec<Token>,
    indents: Vec<usize>,
    bracket_depth: usize,
    at_line_start: bool,
    line_start_pos: usize, // byte offset where the current logical line begins
}

impl<'s> Lexer<'s> {
    fn new(src: &'s str) -> Lexer<'s> {
        Lexer {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            tokens: Vec::new(),
            indents: vec![0],
            bracket_depth: 0,
            at_line_start: true,
            line_start_pos: 0,
        }
    }

    fn run(mut self) -> Result<Vec<Token>, crate::error::BraidError> {
        while self.pos < self.bytes.len() {
            if self.at_line_start && self.bracket_depth == 0 {
                self.handle_line_start()?;
                if self.at_line_start {
                    // A blank or comment-only line was consumed; loop to
                    // measure the next line's indentation.
                    continue;
                }
            }
            self.step()?;
        }
        // End of input: close the final logical line and all open blocks.
        if self.last_line_had_content() {
            self.emit_newline()?;
        }
        while self.indents.len() > 1 {
            self.indents.pop();
            self.push(Tok::Dedent, Span::new(self.pos, self.pos));
        }
        self.push(Tok::Eof, Span::new(self.pos, self.pos));
        Ok(self.tokens)
    }

    fn last_line_had_content(&self) -> bool {
        // If the final token is not a line terminator, the last line had
        // content and still needs a terminating NEWLINE.
        matches!(self.tokens.last().map(|t| &t.kind), Some(k) if !matches!(k, Tok::Newline | Tok::Dedent))
    }

    fn handle_line_start(&mut self) -> Result<(), crate::error::BraidError> {
        // Measure indentation.
        let mut col = 0usize;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' => {
                    col += 1;
                    self.pos += 1;
                }
                b'\t' => {
                    return err(
                        ErrorKind::Lex,
                        Span::new(self.pos, self.pos + 1),
                        "tabs are not allowed in indentation; use spaces",
                    )
                }
                b'\r' => {
                    self.pos += 1;
                }
                _ => break,
            }
        }
        // Blank line or comment-only line: skip entirely and stay at line
        // start so the next line's indentation is measured fresh.
        if self.pos >= self.bytes.len() || self.bytes[self.pos] == b'\n' || self.bytes[self.pos] == b'#'
        {
            self.skip_to_line_end();
            return Ok(());
        }
        self.line_start_pos = self.pos;
        let cur = *self.indents.last().unwrap();
        if col > cur {
            self.indents.push(col);
            self.push(Tok::Indent, Span::new(self.line_start_pos, self.pos));
        } else if col < cur {
            while *self.indents.last().unwrap() > col {
                self.indents.pop();
                self.push(Tok::Dedent, Span::new(self.line_start_pos, self.line_start_pos));
            }
            if *self.indents.last().unwrap() != col {
                return err(
                    ErrorKind::Lex,
                    Span::new(self.line_start_pos, self.line_start_pos + 1),
                    "unindent does not match any outer indentation level",
                );
            }
        }
        self.at_line_start = false;
        Ok(())
    }

    fn skip_to_line_end(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
            self.pos += 1;
        }
        if self.pos < self.bytes.len() {
            self.pos += 1; // consume '\n'
        }
    }

    fn emit_newline(&mut self) -> Result<(), crate::error::BraidError> {
        if self.bracket_depth == 0 {
            self.push(Tok::Newline, Span::new(self.pos, self.pos));
            self.at_line_start = true;
        }
        Ok(())
    }

    fn step(&mut self) -> Result<(), crate::error::BraidError> {
        let b = self.bytes[self.pos];
        let start = self.pos;
        match b {
            b' ' | b'\r' => {
                self.pos += 1;
                Ok(())
            }
            b'\n' => {
                let nl = self.pos;
                self.pos += 1;
                if self.bracket_depth == 0 {
                    self.push(Tok::Newline, Span::new(nl, nl + 1));
                    self.at_line_start = true;
                }
                Ok(())
            }
            b'#' => {
                // Consume the comment up to (not including) the newline; the
                // newline itself is emitted as a NEWLINE token on the next
                // step so statement boundaries survive trailing comments.
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
                Ok(())
            }
            b'0'..=b'9' => self.lex_number(start),
            b'"' | b'\'' => self.lex_string(start),
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => self.lex_ident(start),
            b'+' => {
                self.pos += 1;
                self.push(Tok::Plus, Span::new(start, self.pos));
                Ok(())
            }
            b'-' => {
                self.pos += 1;
                self.push(Tok::Minus, Span::new(start, self.pos));
                Ok(())
            }
            b'*' => {
                self.pos += 1;
                self.push(Tok::Star, Span::new(start, self.pos));
                Ok(())
            }
            b'/' => {
                self.pos += 1;
                if self.peek() == Some(b'/') {
                    self.pos += 1;
                    self.push(Tok::SlashSlash, Span::new(start, self.pos));
                } else {
                    self.push(Tok::Slash, Span::new(start, self.pos));
                }
                Ok(())
            }
            b'%' => {
                self.pos += 1;
                self.push(Tok::Percent, Span::new(start, self.pos));
                Ok(())
            }
            b'=' => {
                self.pos += 1;
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    self.push(Tok::Eq, Span::new(start, self.pos));
                } else {
                    self.push(Tok::Assign, Span::new(start, self.pos));
                }
                Ok(())
            }
            b'!' => {
                self.pos += 1;
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    self.push(Tok::Ne, Span::new(start, self.pos));
                    Ok(())
                } else {
                    err(ErrorKind::Lex, Span::new(start, start + 1), "unexpected character '!'")
                }
            }
            b'<' => {
                self.pos += 1;
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    self.push(Tok::Le, Span::new(start, self.pos));
                } else {
                    self.push(Tok::Lt, Span::new(start, self.pos));
                }
                Ok(())
            }
            b'>' => {
                self.pos += 1;
                if self.peek() == Some(b'=') {
                    self.pos += 1;
                    self.push(Tok::Ge, Span::new(start, self.pos));
                } else {
                    self.push(Tok::Gt, Span::new(start, self.pos));
                }
                Ok(())
            }
            b'(' => {
                self.pos += 1;
                self.bracket_depth += 1;
                self.push(Tok::LParen, Span::new(start, self.pos));
                Ok(())
            }
            b')' => {
                self.pos += 1;
                self.bracket_depth = self.bracket_depth.saturating_sub(1);
                self.push(Tok::RParen, Span::new(start, self.pos));
                Ok(())
            }
            b'[' => {
                self.pos += 1;
                self.bracket_depth += 1;
                self.push(Tok::LBracket, Span::new(start, self.pos));
                Ok(())
            }
            b']' => {
                self.pos += 1;
                self.bracket_depth = self.bracket_depth.saturating_sub(1);
                self.push(Tok::RBracket, Span::new(start, self.pos));
                Ok(())
            }
            b',' => {
                self.pos += 1;
                self.push(Tok::Comma, Span::new(start, self.pos));
                Ok(())
            }
            b':' => {
                self.pos += 1;
                self.push(Tok::Colon, Span::new(start, self.pos));
                Ok(())
            }
            b'@' => {
                self.pos += 1;
                self.push(Tok::At, Span::new(start, self.pos));
                Ok(())
            }
            _ => {
                // Report the whole (possibly multi-byte) character.
                let ch = self.src[self.pos..].chars().next().unwrap();
                err(
                    ErrorKind::Lex,
                    Span::new(self.pos, self.pos + ch.len_utf8()),
                    format!("unexpected character '{ch}'"),
                )
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn push(&mut self, kind: Tok, span: Span) {
        self.tokens.push(Token { kind, span });
    }

    fn lex_number(&mut self, start: usize) -> Result<(), crate::error::BraidError> {
        let mut is_float = false;
        while self.peek().map_or(false, |b| b.is_ascii_digit()) {
            self.pos += 1;
        }
        // Fraction: requires digits after the dot (e.g. `1.5`, not `1.`).
        if self.peek() == Some(b'.') && self.bytes.get(self.pos + 1).map_or(false, |b| b.is_ascii_digit())
        {
            is_float = true;
            self.pos += 1;
            while self.peek().map_or(false, |b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        // Exponent.
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            let mut lookahead = self.pos + 1;
            if matches!(self.bytes.get(lookahead), Some(b'+') | Some(b'-')) {
                lookahead += 1;
            }
            if self.bytes.get(lookahead).map_or(false, |b| b.is_ascii_digit()) {
                is_float = true;
                self.pos = lookahead;
                while self.peek().map_or(false, |b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
        }
        let text = &self.src[start..self.pos];
        if is_float {
            let v: f64 = text.parse().map_err(|_| {
                crate::error::BraidError::raw(ErrorKind::Lex, Span::new(start, self.pos), "invalid float literal")
            })?;
            self.push(Tok::Float(v), Span::new(start, self.pos));
        } else {
            let v: i64 = text.parse().map_err(|_| {
                crate::error::BraidError::raw(
                    ErrorKind::Lex,
                    Span::new(start, self.pos),
                    "integer literal does not fit in 64 bits",
                )
            })?;
            self.push(Tok::Int(v), Span::new(start, self.pos));
        }
        Ok(())
    }

    fn lex_string(&mut self, start: usize) -> Result<(), crate::error::BraidError> {
        let quote = self.bytes[self.pos];
        self.pos += 1;
        let content_start = self.pos;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'\n' => {
                    return err(
                        ErrorKind::Lex,
                        Span::new(start, self.pos),
                        "unterminated string literal (newline before closing quote)",
                    )
                }
                b if b == quote => {
                    let text = self.src[content_start..self.pos].to_string();
                    self.pos += 1;
                    self.push(Tok::Str(text), Span::new(start, self.pos));
                    return Ok(());
                }
                _ => self.pos += 1,
            }
        }
        err(
            ErrorKind::Lex,
            Span::new(start, self.pos),
            "unterminated string literal",
        )
    }

    fn lex_ident(&mut self, start: usize) -> Result<(), crate::error::BraidError> {
        while self
            .peek()
            .map_or(false, |b| b.is_ascii_alphanumeric() || b == b'_')
        {
            self.pos += 1;
        }
        let text = &self.src[start..self.pos];
        if let Some(kw) = Keyword::from_ident(text) {
            self.push(Tok::Kw(kw), Span::new(start, self.pos));
        } else {
            self.push(Tok::Ident(text.to_string()), Span::new(start, self.pos));
        }
        Ok(())
    }
}

/// Convenience for tests and tools: lex with a source map already built.
pub fn lex_with_map(src: &str) -> Result<(Vec<Token>, SourceMap), crate::error::BraidError> {
    Ok((lex(src)?, SourceMap::new(src)))
}
