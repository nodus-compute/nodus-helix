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
        Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::None_ { .. }
        | Expr::Str { .. } | Expr::Name { .. } | Expr::Old { .. } => false,
        Expr::List { items, .. } => {
            for item in items {
                if walk_expr_mut(item, f) {
                    return true;
                }
            }
            false
        }
        Expr::ListComp { expr, iter, cond, .. } => {
            walk_expr_mut(expr, f)
                || walk_expr_mut(iter, f)
                || cond.as_mut().is_some_and(|c| walk_expr_mut(c, f))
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

/// Visit the `index`-th `while` loop in statement order (pre-order), where
/// index 0 is the first. Returns its condition and body for mutation.
fn nth_while_mut<'a>(stmts: &'a mut [Stmt], n: &mut usize) -> Option<&'a mut Stmt> {
    for i in 0..stmts.len() {
        if matches!(stmts[i], Stmt::While { .. }) {
            if *n == 0 {
                return Some(&mut stmts[i]);
            }
            *n -= 1;
        }
        let nested = match &mut stmts[i] {
            Stmt::If { arms, else_body, .. } => {
                let mut found = None;
                for arm in arms.iter_mut() {
                    if found.is_none() {
                        found = nth_while_mut(&mut arm.body, n);
                    }
                }
                if found.is_none() {
                    if let Some(body) = else_body {
                        found = nth_while_mut(body, n);
                    }
                }
                found
            }
            Stmt::While { body, .. } => nth_while_mut(body, n),
            _ => None,
        };
        if nested.is_some() {
            return nested;
        }
    }
    None
}

fn while_at<'a>(kernel: &'a mut FunctionDef, index: usize) -> Result<(&'a mut Expr, &'a mut Vec<Stmt>), String> {
    let mut n = index;
    match nth_while_mut(&mut kernel.body, &mut n) {
        Some(Stmt::While { cond, body, .. }) => Some((cond, body)),
        Some(_) => unreachable!(),
        None => None,
    }
    .ok_or_else(|| format!("while loop #{index} not found"))
}

/// Flip a comparison inside the `index`-th `while` condition.
pub fn flip_cmp_in_while_at(
    kernel: &mut FunctionDef,
    index: usize,
    from: BinOp,
    to: BinOp,
) -> Result<(), String> {
    let (cond, _body) = while_at(kernel, index)?;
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
        Err(format!("no '{:?}' comparison in while #{index}", from))
    }
}

/// Shrink the `index`-th `while` bound by one: `i < n` → `i < (n - 1)`.
pub fn shrink_while_bound_at(kernel: &mut FunctionDef, index: usize) -> Result<(), String> {
    let (cond, _body) = while_at(kernel, index)?;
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
        Err(format!("no '<' comparison in while #{index}"))
    }
}

/// Flip the first comparison operator matching `from` inside the first
/// `while` condition (e.g. `<` → `<=`, or `<` → `>`).
pub fn flip_cmp_in_first_while(
    kernel: &mut FunctionDef,
    from: BinOp,
    to: BinOp,
) -> Result<(), String> {
    flip_cmp_in_while_at(kernel, 0, from, to)
}

/// Shrink the first `while` bound by one: `i < n` → `i < (n - 1)`.
/// Skips the last element: an off-by-one that stays in bounds.
pub fn shrink_first_while_bound(kernel: &mut FunctionDef) -> Result<(), String> {
    shrink_while_bound_at(kernel, 0)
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

/// Change the first `name = 0.0` assignment that sits inside an `if` body
/// (relu's negative branch: `out[i] = 0.0` → `out[i] = 1.0`).
pub fn bump_first_zero_init_inside_if(kernel: &mut FunctionDef, name: &str) -> Result<(), String> {
    fn find_if_assign_mut(
        stmts: &mut [Stmt],
        name: &str,
        visit: &mut impl FnMut(&mut Expr) -> bool,
    ) -> bool {
        for i in 0..stmts.len() {
            match &mut stmts[i] {
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms.iter_mut() {
                        for j in 0..arm.body.len() {
                            let hit = match &mut arm.body[j] {
                                Stmt::Assign { target, .. } => target == name,
                                // `out[i] = 0.0` is an index assignment whose
                                // target object is the name.
                                Stmt::IndexAssign { obj, .. } => {
                                    matches!(obj, Expr::Name { name: n, .. } if n == name)
                                }
                                _ => false,
                            };
                            if hit && visit(match &mut arm.body[j] {
                                Stmt::Assign { value, .. } | Stmt::IndexAssign { value, .. } => value,
                                _ => unreachable!(),
                            }) {
                                return true;
                            }
                        }
                        if find_if_assign_mut(&mut arm.body, name, visit) {
                            return true;
                        }
                    }
                    if let Some(body) = else_body {
                        if find_if_assign_mut(body, name, visit) {
                            return true;
                        }
                    }
                }
                Stmt::While { body, .. } => {
                    if find_if_assign_mut(body, name, visit) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }
    let mut done = false;
    if find_if_assign_mut(&mut kernel.body, name, &mut |value: &mut Expr| {
        if done {
            return false;
        }
        if let Expr::Float { span, .. } = value {
            *value = Expr::Float { value: 1.0, span: *span };
            done = true;
            return true;
        }
        false
    }) {
        Ok(())
    } else {
        Err(format!("no zero assignment to '{name}' inside an if branch"))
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

// ---------------------------------------------------------------------------
// Expanded corpus operators (stage N4: 4x the mutation corpus)
// ---------------------------------------------------------------------------

fn nth_if_mut<'a>(stmts: &'a mut [Stmt], n: &mut usize) -> Option<&'a mut Stmt> {
    for i in 0..stmts.len() {
        if matches!(stmts[i], Stmt::If { .. }) {
            if *n == 0 {
                return Some(&mut stmts[i]);
            }
            *n -= 1;
        }
        let nested = match &mut stmts[i] {
            Stmt::If { arms, else_body, .. } => {
                let mut found = None;
                for arm in arms.iter_mut() {
                    if found.is_none() {
                        found = nth_if_mut(&mut arm.body, n);
                    }
                }
                if found.is_none() {
                    if let Some(body) = else_body {
                        found = nth_if_mut(body, n);
                    }
                }
                found
            }
            Stmt::While { body, .. } => nth_if_mut(body, n),
            _ => None,
        };
        if nested.is_some() {
            return nested;
        }
    }
    None
}

fn if_at<'a>(kernel: &'a mut FunctionDef, index: usize) -> Result<&'a mut Stmt, String> {
    let mut n = index;
    nth_if_mut(&mut kernel.body, &mut n).ok_or_else(|| format!("if #{index} not found"))
}

/// Flip a comparison inside the `index`-th `if` condition.
pub fn flip_cmp_in_if_at(
    kernel: &mut FunctionDef,
    index: usize,
    from: BinOp,
    to: BinOp,
) -> Result<(), String> {
    let arms = match if_at(kernel, index)? {
        Stmt::If { arms, .. } => arms,
        _ => unreachable!(),
    };
    let mut done = false;
    for arm in arms.iter_mut() {
        if done {
            break;
        }
        walk_expr_mut(&mut arm.cond, &mut |e: &mut Expr| {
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
    }
    if done {
        Ok(())
    } else {
        Err(format!("no '{from:?}' comparison in if #{index}"))
    }
}

/// Change the `index`-th `while` bound by `delta`: `i < n` → `i < (n + delta)`.
pub fn bump_while_bound_at(kernel: &mut FunctionDef, index: usize, delta: i64) -> Result<(), String> {
    let (cond, _body) = while_at(kernel, index)?;
    let mut done = false;
    walk_expr_mut(cond, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Binary { op: BinOp::Lt, right, .. } = e {
            let inner = (**right).clone();
            let span = inner.span();
            **right = Expr::Binary {
                op: BinOp::Add,
                left: Box::new(inner),
                right: Box::new(Expr::Int { value: delta, span }),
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
        Err(format!("no '<' comparison in while #{index}"))
    }
}

/// Change the first literal initialization of `name` by `delta`
/// (`0.0` → `delta`, `0` → `delta`).
pub fn bump_init_at(kernel: &mut FunctionDef, name: &str, delta: i64) -> Result<(), String> {
    let mut found = false;
    find_assign_mut(&mut kernel.body, name, &mut |value: &mut Expr| {
        if found {
            return false;
        }
        let new_value = match value {
            Expr::Int { span, .. } => Some(Expr::Int { value: delta, span: *span }),
            Expr::Float { span, .. } => Some(Expr::Float { value: delta as f64, span: *span }),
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
        Err(format!("no literal initialization of '{name}' found"))
    }
}

/// Change the arithmetic operator in the first `name = name <from> ...`
/// update to `to` (`acc = acc + ...` → `acc = acc - ...`).
pub fn flip_arith_in_assign(kernel: &mut FunctionDef, name: &str, from: BinOp, to: BinOp) -> Result<(), String> {
    let mut done = false;
    find_assign_mut(&mut kernel.body, name, &mut |value: &mut Expr| {
        if done {
            return false;
        }
        if let Expr::Binary { op, left, .. } = value {
            if *op == from && matches!(left.as_ref(), Expr::Name { name: n, .. } if n == name) {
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
        Err(format!("no '{name} = {name} {from:?} ...' update found"))
    }
}

/// Swap the operands of the `index`-th binary operator matching `op`.
pub fn swap_operands_at(kernel: &mut FunctionDef, op: BinOp, index: usize) -> Result<(), String> {
    let mut seen = 0usize;
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Binary { op: node_op, left, right, .. } = e {
            if *node_op == op {
                if seen == index {
                    std::mem::swap(left, right);
                    done = true;
                    return true;
                }
                seen += 1;
            }
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!("no '{op:?}' operator at index {index}"))
    }
}

/// Index the `index`-th `list[...]` read by `delta`: `xs[i]` → `xs[(i + delta)]`.
pub fn bump_index_at(kernel: &mut FunctionDef, list: &str, index: usize, delta: i64) -> Result<(), String> {
    let mut seen = 0usize;
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Index { obj, index: idx, .. } = e {
            if matches!(obj.as_ref(), Expr::Name { name, .. } if name == list) {
                if seen == index {
                    let inner = (**idx).clone();
                    let span = inner.span();
                    **idx = Expr::Binary {
                        op: BinOp::Add,
                        left: Box::new(inner),
                        right: Box::new(Expr::Int { value: delta, span }),
                        span,
                    };
                    done = true;
                    return true;
                }
                seen += 1;
            }
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!("no '{list}[...]' read at index {index}"))
    }
}

/// Index the `index`-th `list[...][...]` read's outer index by `delta`:
/// `A[r][k]` → `A[r][(k + delta)]`.
pub fn bump_second_index_at(kernel: &mut FunctionDef, list: &str, index: usize, delta: i64) -> Result<(), String> {
    let mut seen = 0usize;
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Index { obj, index: idx, .. } = e {
            if let Expr::Index { obj: inner_obj, .. } = obj.as_ref() {
                if matches!(inner_obj.as_ref(), Expr::Name { name, .. } if name == list) {
                    if seen == index {
                        let inner = (**idx).clone();
                        let span = inner.span();
                        **idx = Expr::Binary {
                            op: BinOp::Add,
                            left: Box::new(inner),
                            right: Box::new(Expr::Int { value: delta, span }),
                            span,
                        };
                        done = true;
                        return true;
                    }
                    seen += 1;
                }
            }
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!("no '{list}[...][...]' read at index {index}"))
    }
}

/// Swap the then/else bodies of the `index`-th `if` (requires an else).
pub fn swap_if_branches_at(kernel: &mut FunctionDef, index: usize) -> Result<(), String> {
    match if_at(kernel, index)? {
        Stmt::If { arms, else_body: Some(else_body), .. } if arms.len() == 1 => {
            std::mem::swap(&mut arms[0].body, else_body);
            Ok(())
        }
        _ => Err(format!("if #{index} has no single-arm else to swap")),
    }
}

/// Wrap the `index`-th `while` condition in `not (...)`.
pub fn negate_while_cond_at(kernel: &mut FunctionDef, index: usize) -> Result<(), String> {
    let (cond, _body) = while_at(kernel, index)?;
    let span = cond.span();
    let inner = cond.clone();
    *cond = Expr::Unary { op: UnOp::Not, expr: Box::new(inner), span };
    Ok(())
}

/// Scale the `index`-th `obj[...] = value` assignment: `value` → `(value * factor)`.
pub fn scale_index_assign_at(kernel: &mut FunctionDef, obj: &str, index: usize, factor: f64) -> Result<(), String> {
    let mut seen = 0usize;
    let mut done = false;
    fn visit(stmts: &mut [Stmt], obj: &str, index: usize, factor: f64, seen: &mut usize, done: &mut bool) {
        for stmt in stmts.iter_mut() {
            if *done {
                return;
            }
            match stmt {
                Stmt::IndexAssign { obj: o, value, .. }
                    if matches!(&*o, Expr::Name { name, .. } if name == obj) =>
                {
                    if *seen == index {
                        let span = value.span();
                        let inner = value.clone();
                        *value = Expr::Binary {
                            op: BinOp::Mul,
                            left: Box::new(inner),
                            right: Box::new(Expr::Float { value: factor, span }),
                            span,
                        };
                        *done = true;
                        return;
                    }
                    *seen += 1;
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms.iter_mut() {
                        visit(&mut arm.body, obj, index, factor, seen, done);
                    }
                    if let Some(body) = else_body {
                        visit(body, obj, index, factor, seen, done);
                    }
                }
                Stmt::While { body, .. } => visit(body, obj, index, factor, seen, done),
                _ => {}
            }
        }
    }
    visit(&mut kernel.body, obj, index, factor, &mut seen, &mut done);
    if done {
        Ok(())
    } else {
        Err(format!("no '{obj}[...] = ...' assignment at index {index}"))
    }
}

/// Change the first `return <int literal>` by `delta`.
pub fn bump_return_int(kernel: &mut FunctionDef, delta: i64) -> Result<(), String> {
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Int { value, .. } = e {
            *value += delta;
            done = true;
            return true;
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err("no integer literal found".into())
    }
}

/// Wrap the `index`-th `name = <expr>` assignment in `(<expr> + delta)`.
pub fn wrap_assign_at(kernel: &mut FunctionDef, name: &str, index: usize, delta: i64) -> Result<(), String> {
    let mut seen = 0usize;
    let mut done = false;
    fn visit(stmts: &mut [Stmt], name: &str, index: usize, delta: i64, seen: &mut usize, done: &mut bool) {
        for stmt in stmts.iter_mut() {
            if *done {
                return;
            }
            match stmt {
                Stmt::Assign { target, value, .. } if target == name => {
                    if *seen == index {
                        let span = value.span();
                        let inner = value.clone();
                        *value = Expr::Binary {
                            op: BinOp::Add,
                            left: Box::new(inner),
                            right: Box::new(Expr::Int { value: delta, span }),
                            span,
                        };
                        *done = true;
                        return;
                    }
                    *seen += 1;
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms.iter_mut() {
                        visit(&mut arm.body, name, index, delta, seen, done);
                    }
                    if let Some(body) = else_body {
                        visit(body, name, index, delta, seen, done);
                    }
                }
                Stmt::While { body, .. } => visit(body, name, index, delta, seen, done),
                _ => {}
            }
        }
    }
    visit(&mut kernel.body, name, index, delta, &mut seen, &mut done);
    if done {
        Ok(())
    } else {
        Err(format!("no assignment to '{name}' at index {index}"))
    }
}

/// Change the first `return <int literal>` by `delta`.
pub fn bump_return_literal(kernel: &mut FunctionDef, delta: i64) -> Result<(), String> {
    let mut done = false;
    fn visit(stmts: &mut [Stmt], delta: i64, done: &mut bool) {
        for stmt in stmts.iter_mut() {
            if *done {
                return;
            }
            match stmt {
                Stmt::Return { value: Some(Expr::Int { value, .. }), .. } => {
                    *value += delta;
                    *done = true;
                    return;
                }
                Stmt::Return { value: Some(Expr::Unary { op: UnOp::Neg, expr, .. }), .. } => {
                    if let Expr::Int { value, .. } = expr.as_mut() {
                        *value -= delta;
                        *done = true;
                        return;
                    }
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms.iter_mut() {
                        visit(&mut arm.body, delta, done);
                    }
                    if let Some(body) = else_body {
                        visit(body, delta, done);
                    }
                }
                Stmt::While { body, .. } => visit(body, delta, done),
                _ => {}
            }
        }
    }
    visit(&mut kernel.body, delta, &mut done);
    if done {
        Ok(())
    } else {
        Err("no 'return <int>' found".into())
    }
}

/// Change the `index`-th integer literal by `delta`.
pub fn bump_int_literal_at(kernel: &mut FunctionDef, index: usize, delta: i64) -> Result<(), String> {
    let mut seen = 0usize;
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Int { value, .. } = e {
            if seen == index {
                *value += delta;
                done = true;
                return true;
            }
            seen += 1;
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!("no int literal at index {index}"))
    }
}

/// Change the `index`-th float literal by `delta`.
pub fn bump_float_literal_at(kernel: &mut FunctionDef, index: usize, delta: f64) -> Result<(), String> {
    let mut seen = 0usize;
    let mut done = false;
    walk_stmts_exprs_mut(&mut kernel.body, &mut |e: &mut Expr| {
        if done {
            return true;
        }
        if let Expr::Float { value, .. } = e {
            if seen == index {
                *value += delta;
                done = true;
                return true;
            }
            seen += 1;
        }
        false
    });
    if done {
        Ok(())
    } else {
        Err(format!("no float literal at index {index}"))
    }
}

/// Change the `index`-th `name = name + 1` stride to `name = name + 2`.
pub fn bump_stride_at(kernel: &mut FunctionDef, index: usize) -> Result<(), String> {
    let mut seen = 0usize;
    let mut done = false;
    fn visit(stmts: &mut [Stmt], index: usize, seen: &mut usize, done: &mut bool) {
        for stmt in stmts.iter_mut() {
            if *done {
                return;
            }
            match stmt {
                Stmt::Assign { target, value, .. } => {
                    if let Expr::Binary { op: BinOp::Add, left, right, .. } = value {
                        if matches!(left.as_ref(), Expr::Name { name, .. } if name == target) {
                            if let Expr::Int { value: 1, .. } = right.as_ref() {
                                if *seen == index {
                                    if let Expr::Int { value, .. } = right.as_mut() {
                                        *value = 2;
                                    }
                                    *done = true;
                                    return;
                                }
                                *seen += 1;
                            }
                        }
                    }
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms.iter_mut() {
                        visit(&mut arm.body, index, seen, done);
                    }
                    if let Some(body) = else_body {
                        visit(body, index, seen, done);
                    }
                }
                Stmt::While { body, .. } => visit(body, index, seen, done),
                _ => {}
            }
        }
    }
    visit(&mut kernel.body, index, &mut seen, &mut done);
    if done {
        Ok(())
    } else {
        Err(format!("no stride '+ 1' at index {index}"))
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
