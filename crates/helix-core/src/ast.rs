//! The Helix abstract syntax tree.
//!
//! One AST serves both execution backends: the tree-walking evaluator walks
//! it directly, and the bytecode compiler lowers it. Contract clauses are
//! attached to function definitions at parse time.

use crate::span::Span;
use crate::token::Keyword;
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub items: Vec<Stmt>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    /// An expression evaluated for effect (e.g. a `print(...)` call).
    Expr { expr: Expr },
    /// `name = expr`
    Assign { target: String, value: Expr, span: Span },
    /// `obj[index] = expr`
    IndexAssign { obj: Expr, index: Expr, value: Expr, span: Span },
    If {
        arms: Vec<IfArm>,
        else_body: Option<Vec<Stmt>>,
        span: Span,
    },
    While { cond: Expr, body: Vec<Stmt>, span: Span },
    Def { func: FunctionDef, span: Span },
    Return { value: Option<Expr>, span: Span },
    Pass { span: Span },
}

#[derive(Clone, Debug, PartialEq)]
pub struct IfArm {
    pub cond: Expr,
    pub body: Vec<Stmt>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FunctionDef {
    pub name: String,
    pub params: Vec<String>,
    pub contracts: Vec<ContractClause>,
    pub body: Vec<Stmt>,
    pub span: Span,
}

impl FunctionDef {
    /// The `requires`/`ensures` clauses attached to this function.
    pub fn requires(&self) -> impl Iterator<Item = &ContractClause> {
        self.contracts.iter().filter(|c| c.kind == crate::error::ClauseKind::Requires)
    }

    pub fn ensures(&self) -> impl Iterator<Item = &ContractClause> {
        self.contracts.iter().filter(|c| c.kind == crate::error::ClauseKind::Ensures)
    }

    pub fn has_ensures(&self) -> bool {
        self.contracts.iter().any(|c| c.kind == crate::error::ClauseKind::Ensures)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ContractClause {
    pub kind: crate::error::ClauseKind,
    pub expr: Expr,
    /// Span of the whole `@requires(...)` / `@ensures(...)` line.
    pub span: Span,
    /// Span of the parenthesized condition expression.
    pub expr_span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    /// Desugared at parse time to `not a or b`; kept as a node so the
    /// contract source text stays intact in error messages.
    Implies,
}

impl BinOp {
    pub fn as_str(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::FloorDiv => "//",
            BinOp::Mod => "%",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "and",
            BinOp::Or => "or",
            BinOp::Implies => "implies",
        }
    }

    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        )
    }

    pub fn from_keyword(kw: Keyword) -> Option<BinOp> {
        Some(match kw {
            Keyword::And => BinOp::And,
            Keyword::Or => BinOp::Or,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Int { value: i64, span: Span },
    Float { value: f64, span: Span },
    Bool { value: bool, span: Span },
    None_ { span: Span },
    Str { value: String, span: Span },
    Name { name: String, span: Span },
    List { items: Vec<Expr>, span: Span },
    Unary { op: UnOp, expr: Box<Expr>, span: Span },
    Binary { op: BinOp, left: Box<Expr>, right: Box<Expr>, span: Span },
    /// `name(args...)` — calls name builtins or user functions.
    Call { name: String, args: Vec<Expr>, span: Span },
    /// `obj[index]`
    Index { obj: Box<Expr>, index: Box<Expr>, span: Span },
    /// `old(x)` — the pre-call value of parameter `x`; ensures clauses only.
    Old { name: String, span: Span },
    /// `forall(i, lo, hi, body)` — true iff `body` holds for every `i`.
    Forall { var: String, lo: Box<Expr>, hi: Box<Expr>, body: Box<Expr>, span: Span },
    /// `sum(i, lo, hi, body)` — numeric sum of `body` over the range.
    Sum { var: String, lo: Box<Expr>, hi: Box<Expr>, body: Box<Expr>, span: Span },
    /// `maxof(i, lo, hi, body)` — maximum of `body` over the range.
    MaxOf { var: String, lo: Box<Expr>, hi: Box<Expr>, body: Box<Expr>, span: Span },
    /// `[expr for var in iter if cond]` — list comprehension (stage N4).
    ListComp {
        expr: Box<Expr>,
        var: String,
        iter: Box<Expr>,
        cond: Option<Box<Expr>>,
        span: Span,
    },
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::Int { span, .. }
            | Expr::Float { span, .. }
            | Expr::Bool { span, .. }
            | Expr::None_ { span }
            | Expr::Str { span, .. }
            | Expr::Name { span, .. }
            | Expr::List { span, .. }
            | Expr::Unary { span, .. }
            | Expr::Binary { span, .. }
            | Expr::Call { span, .. }
            | Expr::Index { span, .. }
            | Expr::Old { span, .. }
            | Expr::Forall { span, .. }
            | Expr::Sum { span, .. }
            | Expr::MaxOf { span, .. }
            | Expr::ListComp { span, .. } => *span,
        }
    }

    /// Depth-first mutable traversal of subexpressions, in evaluation order.
    pub fn children_mut(&mut self) -> Vec<&mut Expr> {
        match self {
            Expr::Int { .. }
            | Expr::Float { .. }
            | Expr::Bool { .. }
            | Expr::None_ { .. }
            | Expr::Str { .. }
            | Expr::Name { .. }
            | Expr::Old { .. } => Vec::new(),
            Expr::List { items, .. } => items.iter_mut().collect(),
            Expr::ListComp { expr, iter, cond, .. } => {
                let mut v = vec![expr.as_mut(), iter.as_mut()];
                if let Some(c) = cond {
                    v.push(c.as_mut());
                }
                v
            }
            Expr::Unary { expr, .. } => vec![expr.as_mut()],
            Expr::Binary { left, right, .. } => vec![left.as_mut(), right.as_mut()],
            Expr::Call { args, .. } => args.iter_mut().collect(),
            Expr::Index { obj, index, .. } => vec![obj.as_mut(), index.as_mut()],
            Expr::Forall { lo, hi, body, .. }
            | Expr::Sum { lo, hi, body, .. }
            | Expr::MaxOf { lo, hi, body, .. } => vec![lo.as_mut(), hi.as_mut(), body.as_mut()],
        }
    }

    /// Recursively visit every subexpression (self first).
    pub fn walk_mut(&mut self, f: &mut impl FnMut(&mut Expr)) {
        f(self);
        for child in self.children_mut() {
            child.walk_mut(f);
        }
    }
}

/// Names bound by assignment inside a function body. These are the function's
/// local variables; every other name resolves to module globals, then
/// builtins. Shared by the evaluator and the compiler so both agree on scope.
pub fn collect_assigned_names(stmts: &[Stmt]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for stmt in stmts {
        collect_stmt(stmt, &mut names);
    }
    names
}

fn collect_stmt(stmt: &Stmt, names: &mut BTreeSet<String>) {
    match stmt {
        Stmt::Assign { target, .. } => {
            names.insert(target.clone());
        }
        // `a[i] = v` binds nothing: it mutates the object `a` refers to.
        Stmt::IndexAssign { obj, index, value, .. } => {
            collect_expr(obj, names);
            collect_expr(index, names);
            collect_expr(value, names);
        }
        Stmt::Expr { expr } => collect_expr(expr, names),
        Stmt::If { arms, else_body, .. } => {
            for arm in arms {
                collect_expr(&arm.cond, names);
                collect_block(&arm.body, names);
            }
            if let Some(body) = else_body {
                collect_block(body, names);
            }
        }
        Stmt::While { cond, body, .. } => {
            collect_expr(cond, names);
            collect_block(body, names);
        }
        Stmt::Def { func, .. } => {
            names.insert(func.name.clone());
            for clause in &func.contracts {
                collect_expr(&clause.expr, names);
            }
            collect_block(&func.body, names);
        }
        Stmt::Return { value, .. } => {
            if let Some(e) = value {
                collect_expr(e, names);
            }
        }
        Stmt::Pass { .. } => {}
    }
}

fn collect_block(stmts: &[Stmt], names: &mut BTreeSet<String>) {
    for stmt in stmts {
        collect_stmt(stmt, names);
    }
}

fn collect_expr(expr: &Expr, names: &mut BTreeSet<String>) {
    match expr {
        Expr::Int { .. }
        | Expr::Float { .. }
        | Expr::Bool { .. }
        | Expr::None_ { .. }
        | Expr::Str { .. }
        | Expr::Name { .. }
        | Expr::Old { .. } => {}
        Expr::List { items, .. } => {
            for item in items {
                collect_expr(item, names);
            }
        }
        Expr::ListComp { expr, iter, cond, .. } => {
            collect_expr(expr, names);
            collect_expr(iter, names);
            if let Some(c) = cond {
                collect_expr(c, names);
            }
        }
        Expr::Unary { expr, .. } => collect_expr(expr, names),
        Expr::Binary { left, right, .. } => {
            collect_expr(left, names);
            collect_expr(right, names);
        }
        Expr::Call { args, .. } => {
            for arg in args {
                collect_expr(arg, names);
            }
        }
        Expr::Index { obj, index, .. } => {
            collect_expr(obj, names);
            collect_expr(index, names);
        }
        Expr::Forall { lo, hi, body, .. }
        | Expr::Sum { lo, hi, body, .. }
        | Expr::MaxOf { lo, hi, body, .. } => {
            collect_expr(lo, names);
            collect_expr(hi, names);
            collect_expr(body, names);
        }
    }
}
