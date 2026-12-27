//! The Helix parser: tokens → AST.
//!
//! Recursive descent with precedence climbing for expressions. Contract
//! clauses (`@requires(cond)` / `@ensures(cond)`) attach to the `def` that
//! follows them and become part of the function definition.

use crate::ast::*;
use crate::error::{err, HelixError, ClauseKind, ErrorKind};
use crate::span::Span;
use crate::token::{Keyword, Tok, Token};

/// Names that are builtins or contract binders and cannot be redefined.
pub const RESERVED: &[&str] = &[
    "len", "print", "min", "max", "abs", "exp", "log", "sqrt", "forall", "sum", "maxof", "old",
];

pub fn parse(tokens: Vec<Token>) -> Result<Program, HelixError> {
    Parser { tokens, pos: 0 }.parse_program()
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

type PResult<T> = Result<T, HelixError>;

impl Parser {
    fn parse_program(mut self) -> PResult<Program> {
        let mut items = Vec::new();
        loop {
            match self.peek_kind() {
                Tok::Eof => break,
                Tok::Newline => {
                    self.pos += 1;
                }
                Tok::Indent => {
                    return err(
                        ErrorKind::Parse,
                        self.peek().span,
                        "unexpected indent at top level",
                    )
                }
                _ => items.push(self.parse_statement(true)?),
            }
        }
        Ok(Program { items })
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_kind(&self) -> &Tok {
        &self.peek().kind
    }

    fn bump(&mut self) -> Token {
        let t = self.peek().clone();
        self.pos = (self.pos + 1).min(self.tokens.len());
        t
    }

    fn at_kw(&self, kw: Keyword) -> bool {
        matches!(self.peek_kind(), Tok::Kw(k) if *k == kw)
    }

    fn eat(&mut self, kind: &Tok) -> bool {
        if self.peek_kind() == kind {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: Tok, what: &str) -> PResult<Token> {
        if self.peek_kind() == &kind {
            Ok(self.bump())
        } else {
            err(
                ErrorKind::Parse,
                self.peek().span,
                format!("expected {what}, found {}", self.peek().describe()),
            )
        }
    }

    fn expect_ident(&mut self, what: &str) -> PResult<Token> {
        match self.peek_kind().clone() {
            Tok::Ident(_) => Ok(self.bump()),
            _ => err(
                ErrorKind::Parse,
                self.peek().span,
                format!("expected {what}, found {}", self.peek().describe()),
            ),
        }
    }

    fn expect_newline(&mut self) -> PResult<()> {
        match self.peek_kind() {
            Tok::Newline => {
                self.pos += 1;
                Ok(())
            }
            Tok::Eof => Ok(()), // defensive: lexer always emits a final NEWLINE
            _ => err(
                ErrorKind::Parse,
                self.peek().span,
                format!("expected end of line, found {}", self.peek().describe()),
            ),
        }
    }

    // ---- statements ------------------------------------------------------

    fn parse_statement(&mut self, top_level: bool) -> PResult<Stmt> {
        match self.peek_kind().clone() {
            Tok::Kw(kw) => match kw {
                Keyword::If => self.parse_if(),
                Keyword::While => self.parse_while(),
                Keyword::Def => {
                    if !top_level {
                        return err(
                            ErrorKind::Parse,
                            self.peek().span,
                            "nested function definitions are not supported; define functions at the top level",
                        );
                    }
                    self.parse_def(vec![])
                }
                Keyword::Return => {
                    let kw_tok = self.bump();
                    if !top_level {
                        // Return inside a function body.
                        let value = if matches!(self.peek_kind(), Tok::Newline | Tok::Eof) {
                            None
                        } else {
                            Some(self.parse_expr()?)
                        };
                        let span = kw_tok.span.to(value.as_ref().map(|e| e.span()).unwrap_or(kw_tok.span));
                        self.expect_newline()?;
                        Ok(Stmt::Return { value, span })
                    } else {
                        err(ErrorKind::Parse, kw_tok.span, "'return' outside of a function")
                    }
                }
                Keyword::Pass => {
                    let t = self.bump();
                    self.expect_newline()?;
                    Ok(Stmt::Pass { span: t.span })
                }
                _ => err(
                    ErrorKind::Parse,
                    self.peek().span,
                    format!("unexpected keyword '{}' at start of statement", kw.as_str()),
                ),
            },
            Tok::At => {
                if !top_level {
                    return err(
                        ErrorKind::Parse,
                        self.peek().span,
                        "contract decorators are only allowed before top-level function definitions",
                    );
                }
                self.parse_decorated_def()
            }
            _ => {
                let expr = self.parse_expr()?;
                let span = expr.span();
                if self.eat(&Tok::Assign) {
                    let value = self.parse_expr()?;
                    let full = span.to(value.span());
                    self.expect_newline()?;
                    match expr {
                        Expr::Name { name, .. } => Ok(Stmt::Assign {
                            target: name,
                            value,
                            span: full,
                        }),
                        Expr::Index { obj, index, .. } => Ok(Stmt::IndexAssign {
                            obj: *obj,
                            index: *index,
                            value,
                            span: full,
                        }),
                        _ => err(
                            ErrorKind::Parse,
                            span,
                            "cannot assign to this expression; target must be a name or an index",
                        ),
                    }
                } else {
                    self.expect_newline()?;
                    Ok(Stmt::Expr { expr })
                }
            }
        }
    }

    fn parse_decorated_def(&mut self) -> PResult<Stmt> {
        let mut contracts = Vec::new();
        while matches!(self.peek_kind(), Tok::At) {
            let at = self.bump();
            let name_tok = self.expect_ident("a decorator name after '@'")?;
            let name = match &name_tok.kind {
                Tok::Ident(n) => n.clone(),
                _ => unreachable!(),
            };
            let kind = match name.as_str() {
                "requires" => ClauseKind::Requires,
                "ensures" => ClauseKind::Ensures,
                other => {
                    return err(
                        ErrorKind::Parse,
                        at.span.to(name_tok.span),
                        format!(
                            "unknown decorator '@{other}'; only @requires and @ensures are supported"
                        ),
                    )
                }
            };
            self.expect(Tok::LParen, "'(' after decorator name")?;
            let expr = self.parse_expr()?;
            let expr_span = expr.span();
            let close = self.expect(Tok::RParen, "')' after contract condition")?;
            self.expect_newline()?;
            contracts.push(ContractClause {
                kind,
                expr,
                span: at.span.to(close.span),
                expr_span,
            });
        }
        self.parse_def(contracts)
    }

    fn parse_if(&mut self) -> PResult<Stmt> {
        let start = self.bump().span; // 'if'
        let mut arms = Vec::new();
        let (cond, body, cond_span) = self.parse_cond_arm()?;
        arms.push(IfArm { cond, body, span: cond_span });
        let mut else_body = None;
        loop {
            match self.peek_kind() {
                Tok::Kw(Keyword::Elif) => {
                    self.bump();
                    let (cond, body, cond_span) = self.parse_cond_arm()?;
                    arms.push(IfArm { cond, body, span: cond_span });
                }
                Tok::Kw(Keyword::Else) => {
                    self.bump();
                    let body = self.parse_block()?;
                    else_body = Some(body);
                    break;
                }
                _ => break,
            }
        }
        let span = start.to(else_body.as_ref().and_then(else_last_span).unwrap_or(arms.last().unwrap().span));
        Ok(Stmt::If { arms, else_body, span })
    }

    fn parse_cond_arm(&mut self) -> PResult<(Expr, Vec<Stmt>, Span)> {
        let cond = self.parse_expr()?;
        let span = cond.span();
        let body = self.parse_block()?;
        Ok((cond, body, span))
    }

    fn parse_while(&mut self) -> PResult<Stmt> {
        let start = self.bump().span;
        let cond = self.parse_expr()?;
        let cond_span = cond.span();
        let body = self.parse_block()?;
        let span = start.to(cond_span);
        Ok(Stmt::While { cond, body, span })
    }

    fn parse_def(&mut self, contracts: Vec<ContractClause>) -> PResult<Stmt> {
        let start = self.bump().span; // 'def'
        let name_tok = self.expect_ident("a function name after 'def'")?;
        let name = match &name_tok.kind {
            Tok::Ident(n) => n.clone(),
            _ => unreachable!(),
        };
        if RESERVED.contains(&name.as_str()) {
            return err(
                ErrorKind::Parse,
                name_tok.span,
                format!("'{name}' is a reserved builtin or contract binder and cannot be redefined"),
            );
        }
        self.expect(Tok::LParen, "'(' after function name")?;
        let mut params = Vec::new();
        if !matches!(self.peek_kind(), Tok::RParen) {
            loop {
                let p = self.expect_ident("a parameter name")?;
                match &p.kind {
                    Tok::Ident(n) => {
                        if params.contains(n) {
                            return err(
                                ErrorKind::Parse,
                                p.span,
                                format!("duplicate parameter name '{n}'"),
                            );
                        }
                        params.push(n.clone());
                    }
                    _ => unreachable!(),
                }
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
        }
        self.expect(Tok::RParen, "')' after parameters")?;
        let body = self.parse_block()?;
        let span = start.to(body.last().map(|s| stmt_span(s)).unwrap_or(name_tok.span));
        Ok(Stmt::Def {
            func: FunctionDef {
                name,
                params,
                contracts,
                body,
                span,
            },
            span,
        })
    }

    // ---- blocks ----------------------------------------------------------

    fn parse_block(&mut self) -> PResult<Vec<Stmt>> {
        self.expect(Tok::Colon, "':'")?;
        match self.peek_kind() {
            Tok::Newline => {
                self.pos += 1;
            }
            Tok::Indent => {}
            _ => {
                return err(
                    ErrorKind::Parse,
                    self.peek().span,
                    "expected an indented block after ':'",
                )
            }
        }
        self.expect(Tok::Indent, "an indented block")?;
        let mut stmts = Vec::new();
        loop {
            match self.peek_kind() {
                Tok::Dedent => {
                    self.pos += 1;
                    break;
                }
                Tok::Eof => {
                    return err(
                        ErrorKind::Parse,
                        self.peek().span,
                        "unexpected end of file inside an indented block",
                    )
                }
                Tok::Newline => {
                    self.pos += 1; // defensive
                }
                _ => stmts.push(self.parse_statement(false)?),
            }
        }
        Ok(stmts)
    }

    // ---- expressions -----------------------------------------------------
    // Precedence (low to high):
    //   implies < or < and < not < comparison < + - < * / // % < unary - < postfix

    fn parse_expr(&mut self) -> PResult<Expr> {
        self.parse_implies()
    }

    fn parse_implies(&mut self) -> PResult<Expr> {
        let left = self.parse_or()?;
        if self.at_kw(Keyword::Implies) {
            self.bump();
            let right = self.parse_implies()?; // right-associative
            let span = left.span().to(right.span());
            Ok(Expr::Binary {
                op: BinOp::Implies,
                left: Box::new(left),
                right: Box::new(right),
                span,
            })
        } else {
            Ok(left)
        }
    }

    fn parse_or(&mut self) -> PResult<Expr> {
        let mut left = self.parse_and()?;
        while self.at_kw(Keyword::Or) {
            self.bump();
            let right = self.parse_and()?;
            let span = left.span().to(right.span());
            left = Expr::Binary {
                op: BinOp::Or,
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> PResult<Expr> {
        let mut left = self.parse_not()?;
        while self.at_kw(Keyword::And) {
            self.bump();
            let right = self.parse_not()?;
            let span = left.span().to(right.span());
            left = Expr::Binary {
                op: BinOp::And,
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> PResult<Expr> {
        if self.at_kw(Keyword::Not) {
            let start = self.bump().span;
            let expr = self.parse_not()?;
            let span = start.to(expr.span());
            Ok(Expr::Unary {
                op: UnOp::Not,
                expr: Box::new(expr),
                span,
            })
        } else {
            self.parse_comparison()
        }
    }

    fn parse_comparison(&mut self) -> PResult<Expr> {
        let left = self.parse_arith()?;
        let op = match self.peek_kind() {
            Tok::Eq => Some(BinOp::Eq),
            Tok::Ne => Some(BinOp::Ne),
            Tok::Lt => Some(BinOp::Lt),
            Tok::Le => Some(BinOp::Le),
            Tok::Gt => Some(BinOp::Gt),
            Tok::Ge => Some(BinOp::Ge),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let right = self.parse_arith()?;
            let span = left.span().to(right.span());
            let node = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
            // Reject chained comparisons (a < b < c) explicitly.
            if matches!(
                self.peek_kind(),
                Tok::Eq | Tok::Ne | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge
            ) {
                return err(
                    ErrorKind::Parse,
                    self.peek().span,
                    "chained comparisons are not supported; combine with 'and' explicitly",
                );
            }
            Ok(node)
        } else {
            Ok(left)
        }
    }

    fn parse_arith(&mut self) -> PResult<Expr> {
        let mut left = self.parse_term()?;
        loop {
            let op = match self.peek_kind() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let right = self.parse_term()?;
            let span = left.span().to(right.span());
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
        }
        Ok(left)
    }

    fn parse_term(&mut self) -> PResult<Expr> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek_kind() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::SlashSlash => BinOp::FloorDiv,
                Tok::Percent => BinOp::Mod,
                _ => break,
            };
            self.bump();
            let right = self.parse_unary()?;
            let span = left.span().to(right.span());
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
                span,
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> PResult<Expr> {
        match self.peek_kind() {
            Tok::Minus => {
                let start = self.bump().span;
                let expr = self.parse_unary()?;
                let span = start.to(expr.span());
                Ok(Expr::Unary {
                    op: UnOp::Neg,
                    expr: Box::new(expr),
                    span,
                })
            }
            Tok::Plus => {
                self.bump();
                self.parse_unary()
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> PResult<Expr> {
        let mut expr = self.parse_primary()?;
        while matches!(self.peek_kind(), Tok::LBracket) {
            self.bump();
            let index = self.parse_expr()?;
            let close = self.expect(Tok::RBracket, "']' after index")?;
            let span = expr.span().to(close.span);
            expr = Expr::Index {
                obj: Box::new(expr),
                index: Box::new(index),
                span,
            };
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> PResult<Expr> {
        let tok = self.bump();
        match tok.kind {
            Tok::Int(v) => Ok(Expr::Int { value: v, span: tok.span }),
            Tok::Float(v) => Ok(Expr::Float { value: v, span: tok.span }),
            Tok::Str(v) => Ok(Expr::Str { value: v, span: tok.span }),
            Tok::Kw(Keyword::True) => Ok(Expr::Bool { value: true, span: tok.span }),
            Tok::Kw(Keyword::False) => Ok(Expr::Bool { value: false, span: tok.span }),
            Tok::Kw(Keyword::None_) => Ok(Expr::None_ { span: tok.span }),
            Tok::Ident(name) => {
                if matches!(self.peek_kind(), Tok::LParen) {
                    self.bump();
                    self.parse_call_or_binder(name, tok.span)
                } else {
                    Ok(Expr::Name { name, span: tok.span })
                }
            }
            Tok::LParen => {
                let expr = self.parse_expr()?;
                self.expect(Tok::RParen, "')'")?;
                Ok(expr)
            }
            Tok::LBracket => self.parse_list_literal(tok.span),
            _ => err(
                ErrorKind::Parse,
                tok.span,
                format!("expected an expression, found {}", tok.describe()),
            ),
        }
    }

    fn parse_call_or_binder(&mut self, name: String, name_span: Span) -> PResult<Expr> {
        let mut args = Vec::new();
        if !matches!(self.peek_kind(), Tok::RParen) {
            loop {
                args.push(self.parse_expr()?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
        }
        let close = self.expect(Tok::RParen, "')' after arguments")?;
        let span = name_span.to(close.span);
        match name.as_str() {
            "forall" | "sum" | "maxof" => {
                if args.len() != 4 {
                    return err(
                        ErrorKind::Parse,
                        span,
                        format!(
                            "{name}(var, lo, hi, body) takes exactly 4 arguments, found {}",
                            args.len()
                        ),
                    );
                }
                let var = match &args[0] {
                    Expr::Name { name, .. } => name.clone(),
                    _ => {
                        return err(
                            ErrorKind::Parse,
                            args[0].span(),
                            format!("first argument of {name}(...) must be a name"),
                        )
                    }
                };
                let [lo, hi, body] = [&args[1], &args[2], &args[3]];
                let node = match name.as_str() {
                    "forall" => Expr::Forall {
                        var,
                        lo: Box::new(lo.clone()),
                        hi: Box::new(hi.clone()),
                        body: Box::new(body.clone()),
                        span,
                    },
                    "sum" => Expr::Sum {
                        var,
                        lo: Box::new(lo.clone()),
                        hi: Box::new(hi.clone()),
                        body: Box::new(body.clone()),
                        span,
                    },
                    _ => Expr::MaxOf {
                        var,
                        lo: Box::new(lo.clone()),
                        hi: Box::new(hi.clone()),
                        body: Box::new(body.clone()),
                        span,
                    },
                };
                Ok(node)
            }
            "old" => {
                if args.len() != 1 {
                    return err(
                        ErrorKind::Parse,
                        span,
                        format!("old(x) takes exactly 1 argument, found {}", args.len()),
                    );
                }
                match args.into_iter().next().unwrap() {
                    Expr::Name { name, span } => Ok(Expr::Old { name, span: span.to(close.span) }),
                    other => err(
                        ErrorKind::Parse,
                        other.span(),
                        "old(x) takes the name of a parameter",
                    ),
                }
            }
            _ => Ok(Expr::Call { name, args, span }),
        }
    }

    fn parse_list_literal(&mut self, start: Span) -> PResult<Expr> {
        let mut items = Vec::new();
        if !matches!(self.peek_kind(), Tok::RBracket) {
            let first = self.parse_expr()?;
            if matches!(self.peek_kind(), Tok::Kw(Keyword::For)) {
                return self.parse_list_comp(start, first);
            }
            if matches!(self.peek_kind(), Tok::Kw(Keyword::If)) {
                return err(
                    ErrorKind::Parse,
                    self.peek().span,
                    "a list comprehension needs 'for' before 'if'",
                );
            }
            items.push(first);
            loop {
                if matches!(self.peek_kind(), Tok::Comma) {
                    if matches!(self.tokens[self.pos + 1].kind, Tok::RBracket) {
                        return err(
                            ErrorKind::Parse,
                            self.tokens[self.pos + 1].span,
                            "a trailing comma before ']' is not supported",
                        );
                    }
                    self.bump();
                    items.push(self.parse_expr()?);
                } else {
                    break;
                }
            }
        }
        let close = self.expect(Tok::RBracket, "']'")?;
        let span = start.to(close.span);
        Ok(Expr::List { items, span })
    }

    fn parse_list_comp(&mut self, start: Span, expr: Expr) -> PResult<Expr> {
        self.bump(); // 'for'
        let var = match self.peek_kind() {
            Tok::Ident(name) => {
                let name = name.clone();
                self.bump();
                name
            }
            _ => {
                return err(
                    ErrorKind::Parse,
                    self.peek().span,
                    "expected a loop variable name after 'for'",
                )
            }
        };
        match self.peek_kind() {
            Tok::Kw(Keyword::In) => {
                self.bump();
            }
            _ => {
                return err(
                    ErrorKind::Parse,
                    self.peek().span,
                    "expected 'in' after the comprehension loop variable",
                )
            }
        }
        let iter = self.parse_expr()?;
        let mut cond = None;
        if matches!(self.peek_kind(), Tok::Kw(Keyword::If)) {
            self.bump();
            cond = Some(Box::new(self.parse_expr()?));
        }
        if matches!(self.peek_kind(), Tok::Kw(Keyword::For)) {
            return err(
                ErrorKind::Parse,
                self.peek().span,
                "multiple 'for' clauses in a list comprehension are not supported",
            );
        }
        let close = self.expect(Tok::RBracket, "']'")?;
        let span = start.to(close.span);
        Ok(Expr::ListComp {
            expr: Box::new(expr),
            var,
            iter: Box::new(iter),
            cond,
            span,
        })
    }
}

fn stmt_span(stmt: &Stmt) -> Span {
    match stmt {
        Stmt::Expr { expr } => expr.span(),
        Stmt::Assign { span, .. }
        | Stmt::IndexAssign { span, .. }
        | Stmt::If { span, .. }
        | Stmt::While { span, .. }
        | Stmt::Def { span, .. }
        | Stmt::Return { span, .. }
        | Stmt::Pass { span, .. } => *span,
    }
}

fn else_last_span(body: &Vec<Stmt>) -> Option<Span> {
    body.last().map(stmt_span)
}
