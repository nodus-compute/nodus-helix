//! AST mutation operators for the bug-injection harness.
//!
//! The harness parses each example kernel once, then applies targeted,
//! typed mutations to the AST — never source-string patching — and asserts
//! that the contracts (or, where a mutation necessarily crashes first, the
//! always-on runtime checks) catch every injected bug on both backends.

use crate::ast::{ BinOp, Expr, FunctionDef, Stmt, UnOp };
use crate::error::ClauseKind;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MutationClass {
    FlippedComparison,
    OffByOne,
    WrongInit,
    SwappedOperands,
    BoundsViolation,
}

impl MutationClass {
    pub fn label(self) -> &'static str {
        match self {
            MutationClass::FlippedComparison => "flipped-comparison",
            MutationClass::OffByOne => "off-by-one",
            MutationClass::WrongInit => "wrong-accumulator-init",
            MutationClass::SwappedOperands => "swapped-operand",
            MutationClass::BoundsViolation => "bounds-violation",
        }
    }
}

/// What the harness expects to happen when the mutant runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Catch {
    /// A contract clause names the failure (the headline milestone).
    Contract(ClauseKind),
    /// The always-on runtime floor catches it (bounds/zero checks).
    RuntimeCheck,
    /// The mutation is expected to slip through (under-contracted kernels).
    Slip,
}

pub struct Mutation {
    pub name: &'static str,
    pub class: MutationClass,
    pub expect: Catch,
    pub apply: fn(&mut FunctionDef) -> Result<(), String>,
}

// ---------------------------------------------------------------------------
// Generic AST walking utilities
// ---------------------------------------------------------------------------

fn find_while_mut(stmts: &mut [Stmt]) -> Option<&mut Stmt> {
    for i in 0..stmts.len() {
        if matches!(stmts[i], Stmt::While { .. }) {
            return Some(&mut stmts[i]);
        }
    }
    for i in 0..stmts.len() {
        let nested = match &mut stmts[i] {
            Stmt::If { arms, else_body, .. } => {
                let mut found = None;
                for arm in arms.iter_mut() {
                    if found.is_none() {
                        found = find_while_mut(&mut arm.body);
                    }
                }
                if found.is_none() {
                    if let Some(body) = else_body {
                        found = find_while_mut(body);
                    }
                }
                found
            }
            _ => None,
        };
        if nested.is_some() {
            return nested;
        }
    }
    None
}

/// Visit every expression inside a statement list, in evaluation order,
/// with the ability to stop early (`true` = stop).
fn walk_stmts_exprs_mut(stmts: &mut [Stmt], f: &mut impl FnMut(&mut Expr) -> bool) -> bool {
    for stmt in stmts {
        let stop = walk_stmt_exprs_mut(stmt, f);
        if stop {
            return true;
        }
    }
    false
}

fn walk_stmt_exprs_mut(stmt: &mut Stmt, f: &mut impl FnMut(&mut Expr) -> bool) -> bool {
    match stmt {
        Stmt::Expr { expr } => walk_expr_mut(expr, f),
        Stmt::Assign { value, .. } => walk_expr_mut(value, f),
        Stmt::IndexAssign { obj, index, value, .. } => {
            walk_expr_mut(obj, f) || walk_expr_mut(index, f) || walk_expr_mut(value, f)
        }
        Stmt::If { arms, else_body, .. } => {
            for arm in arms {
                if walk_expr_mut(&mut arm.cond, f) {
                    return true;
                }
                if walk_stmts_exprs_mut(&mut arm.body, f) {
                    return true;
                }
            }
            if let Some(body) = else_body {
                if walk_stmts_exprs_mut(body, f) {
                    return true;
                }
            }
            false
        }
        Stmt::While { cond, body, .. } => {
            walk_expr_mut(cond, f) || walk_stmts_exprs_mut(body, f)
        }
        Stmt::Def { func, .. } => {
            for clause in &mut func.contracts {
                if walk_expr_mut(&mut clause.expr, f) {
                    return true;
                }
            }
            walk_stmts_exprs_mut(&mut func.body, f)
        }
        Stmt::Return { value, .. } => match value {
            Some(e) => walk_expr_mut(e, f),
            None => false,
        },
        Stmt::Pass { .. } => false,
    }
}

fn walk_expr_mut(expr: &mut Expr, f: &mut impl FnMut(&mut Expr) -> bool) -> bool {
    if f(expr) {
        return true;
    }
    match expr {
        Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::Str { .. }
        | Expr::Name { .. } | Expr::Old { .. } => false,
        Expr::List { items, .. } => {
            for item in items {
                if walk_expr_mut(item, f) {
                    return true;
                }
            }
            false
        }
        Expr::Unary { expr: inner, .. } => walk_expr_mut(inner, f),
        Expr::Binary { left, right, .. } => {
            walk_expr_mut(left, f) || walk_expr_mut(right, f)
        }
        Expr::Call { args, .. } => {
            for arg in args {
                if walk_expr_mut(arg, f) {
                    return true;
                }
            }
            false
        }
        Expr::Index { obj, index, .. } => {
            walk_expr_mut(obj, f) || walk_expr_mut(index, f)
        }
        Expr::Forall { lo, hi, body, .. }
        | Expr::Sum { lo, hi, body, .. }
        | Expr::MaxOf { lo, hi, body, .. } => {
            walk_expr_mut(lo, f) || walk_expr_mut(hi, f) || walk_expr_mut(body, f)
        }
    }
}

// ---------------------------------------------------------------------------
// Mutation operators
// ---------------------------------------------------------------------------

/// Flip the first comparison operator matching `from` inside the first
/// `while` condition (e.g. `<` → `<=`, or `<` → `>`).
pub fn flip_cmp_in_first_while(
    kernel: &mut FunctionDef,
    from: BinOp,
    to: BinOp,
) -> Result<(), String> {
    let cond = match find_while_mut(&mut kernel.body) {
        Some(Stmt::While { cond, .. }) => cond,
        Some(_) => unreachable!(),
        None => return Err("no while loop found".into()),
    };
    let mut done = false;
    walk_expr_mut(cond, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Binary { op, .. } = e {
            if *op == from {
                *op = to;
                done = true;
                return true;
            }
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!(
            "no '{:?}' comparison found in the first while condition",
            from
        ))
    }
}

/// Shrink the first `while` bound by one: `i < n` → `i < (n - 1)`.
/// Skips the last element: an off-by-one that stays in bounds.
pub fn shrink_first_while_bound(kernel: &mut FunctionDef) -> Result<(), String> {
    let cond = match find_while_mut(&mut kernel.body) {
        Some(Stmt::While { cond, .. }) => cond,
        Some(_) => unreachable!(),
        None => return Err("no while loop found".into()),
    };
    let mut done = false;
    walk_expr_mut(cond, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Binary { op: BinOp::Lt, right, .. } = e {
            let inner = (**right).clone();
            let span = inner.span();
            **right = Expr::Binary {
                op: BinOp::Sub,
                left: Box::new(inner),
                right: Box::new(Expr::Int { value: 1, span }),
                span: span.to(span),
            };
            done = true;
            return true;
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err("no '<' comparison found in the first while condition".into())
    }
}

/// Change the first `name = 0` / `name = 0.0` initialization to 1.
/// The classic wrong-accumulator-init bug.
pub fn bump_first_zero_init(kernel: &mut FunctionDef, name: &str) -> Result<(), String> {
    let mut found = false;
    find_assign_mut(&mut kernel.body, name, &mut |value: &mut Expr| {
        if found {
            return false;
        }
        let new_value = match value {
            Expr::Int { span, .. } => Some(Expr::Int { value: 1, span: *span }),
            Expr::Float { span, .. } => Some(Expr::Float { value: 1.0, span: *span }),
            _ => None,
        };
        if let Some(nv) = new_value {
            *value = nv;
            found = true;
            return true;
        }
        false
    });
    if found {
        Ok(())
    } else {
        Err(format!("no zero initialization of '{name}' found"))
    }
}

/// Wrap the first `name = <expr>` initializer in `(<expr> + delta)` — used
/// for wrong inits derived from calls (e.g. `hi = len(a)` → `len(a) + 1`).
pub fn wrap_first_init(kernel: &mut FunctionDef, name: &str, delta: i64) -> Result<(), String> {
    let mut done = false;
    find_assign_mut(&mut kernel.body, name, &mut |value: &mut Expr| {
        if done {
            return false;
        }
        let span = value.span();
        let inner = value.clone();
        *value = Expr::Binary {
            op: BinOp::Add,
            left: Box::new(inner),
            right: Box::new(Expr::Int { value: delta, span }),
            span,
        };
        done = true;
        true
    });
    if done {
        Ok(())
    } else {
        Err(format!("no initialization of '{name}' found"))
    }
}

/// Swap the operands of the first binary operator matching `op`
/// (meaningful only for non-commutative operators).
pub fn swap_first_operand_order(kernel: &mut FunctionDef, op: BinOp) -> Result<(), String> {
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Binary {
            op: node_op,
            left,
            right,
            ..
        } = e
        {
            if *node_op == op {
                std::mem::swap(left, right);
                done = true;
                return true;
            }
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!("no '{:?}' operator found", op))
    }
}

/// Change the first unary negation `not` ↔ ... — unused; kept for symmetry
/// with future operators. (Currently the corpus flips comparisons instead.)
#[allow(dead_code)]
pub fn flip_unary_not(kernel: &mut FunctionDef) -> Result<(), String> {
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Unary { op: UnOp::Not, .. } = e {
            done = true;
            return true;
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err("no 'not' found".into())
    }
}

/// Index the first list read inside the first `while` body one position
/// further: `xs[i]` → `xs[(i + 1)]` — runs off the end on the last pass.
pub fn first_index_in_first_while_plus_one(kernel: &mut FunctionDef) -> Result<(), String> {
    // Locate the first while, then mutate only inside its body.
    let body: &mut Vec<Stmt> = match find_while_mut(&mut kernel.body) {
        Some(Stmt::While { body, .. }) => body,
        Some(_) => unreachable!(),
        None => return Err("no while loop found".into()),
    };
    let mut done = false;
    walk_stmts_exprs_mut(body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Index { index, .. } = e {
            let inner = (**index).clone();
            let span = inner.span();
            **index = Expr::Binary {
                op: BinOp::Add,
                left: Box::new(inner),
                right: Box::new(Expr::Int { value: 1, span }),
                span,
            };
            done = true;
            return true;
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err("no indexed read inside the first while body".into())
    }
}

/// Change every element of the first `name = [0.0] * n`-style list literal
/// initialization from `from` to `to` (wrong output-buffer init).
pub fn bump_list_literal_init(
    kernel: &mut FunctionDef,
    name: &str,
    from: f64,
    to: f64,
) -> Result<(), String> {
    let mut done = false;
    find_assign_mut(&mut kernel.body, name, &mut |value: &mut Expr| {
        if done {
            return false;
        }
        if let Expr::List { items, .. } = value {
            let mut changed = false;
            for item in items {
                if let Expr::Float { value: v, .. } = item {
                    if *v == from {
                        *v = to;
                        changed = true;
                    }
                }
            }
            if changed {
                done = true;
                return true;
            }
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!("no list literal initialization of '{name}' with {from} found"))
    }
}

/// Find the first `name = ...` assignment (recursively) and visit its value.
fn find_assign_mut(
    stmts: &mut [Stmt],
    name: &str,
    visit: &mut impl FnMut(&mut Expr) -> bool,
) -> bool {
    for i in 0..stmts.len() {
        match &mut stmts[i] {
            Stmt::Assign { target, value, .. } if target == name => {
                if visit(value) {
                    return true;
                }
            }
            Stmt::If { arms, else_body, .. } => {
                for arm in arms.iter_mut() {
                    if find_assign_mut(&mut arm.body, name, visit) {
                        return true;
                    }
                }
                if let Some(body) = else_body {
                    if find_assign_mut(body, name, visit) {
                        return true;
                    }
                }
            }
            Stmt::While { body, .. } => {
                if find_assign_mut(body, name, visit) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Flip the first comparison operator matching `from` inside the first
/// `if` condition (relu's `xs[i] < 0.0` → `xs[i] > 0.0`).
pub fn flip_cmp_in_first_if(kernel: &mut FunctionDef, from: BinOp, to: BinOp) -> Result<(), String> {
    fn find_if_mut(stmts: &mut [Stmt]) -> Option<&mut Stmt> {
        for i in 0..stmts.len() {
            if matches!(stmts[i], Stmt::If { .. }) {
                return Some(&mut stmts[i]);
            }
        }
        for i in 0..stmts.len() {
            let nested = match &mut stmts[i] {
                Stmt::While { body, .. } => find_if_mut(body),
                _ => None,
            };
            if nested.is_some() {
                return nested;
            }
        }
        None
    }
    let cond = match find_if_mut(&mut kernel.body) {
        Some(Stmt::If { arms, .. }) => &mut arms[0].cond,
        Some(_) => unreachable!(),
        None => return Err("no if statement found".into()),
    };
    let mut done = false;
    walk_expr_mut(cond, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Binary { op, .. } = e {
            if *op == from {
                *op = to;
                done = true;
                return true;
            }
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!(
            "no '{:?}' comparison found in the first if condition",
            from
        ))
    }
}

/// Change the first `x + 1` (an Add whose right operand is the literal 1)
/// into `x + 2` — an off-by-one stride in the only place it bites.
pub fn bump_first_plus_one(kernel: &mut FunctionDef) -> Result<(), String> {
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Binary { op: BinOp::Add, right, .. } = e {
            if let Expr::Int { value: 1, span } = **right {
                **right = Expr::Int { value: 2, span };
                done = true;
                return true;
            }
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err("no '+ 1' found".into())
    }
}

/// Find a top-level `def` by name for mutation.
pub fn find_kernel_mut<'a>(
    program: &'a mut crate::ast::Program,
    name: &str,
) -> Option<&'a mut FunctionDef> {
    for stmt in &mut program.items {
        if let Stmt::Def { func, .. } = stmt {
            if func.name == name {
                return Some(func);
            }
        }
    }
    None
}

/// Names assigned in a kernel body (used by harness sanity checks).
pub fn assigned_names(kernel: &FunctionDef) -> BTreeSet<String> {
    crate::ast::collect_assigned_names(&kernel.body)
}
