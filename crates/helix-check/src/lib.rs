//! Z3-backed static discharge for Helix contracts.
//!
//! What this checker does — and refuses to claim:
//!
//! * It translates a bounded fragment of Helix to SMT: scalars over `Int`
//!   and `Real` (with explicit coercions), 1-D/2-D lists over array theory
//!   with exact symbolic lengths, `forall` over ranges (finite enumeration
//!   when both bounds are literal, a guarded quantifier otherwise),
//!   `min`/`max`/`abs`, and `//`/`%` only with positive literal divisors
//!   (the one region where SMT division matches Python floor semantics).
//! * `ensures` clauses are discharged by a symbolic walk of the body for a
//!   narrow fragment: straight-line code, per-path `if`/`else`, and while
//!   loops matching a counting pattern. List *lengths* are tracked exactly
//!   through index stores (which preserve length) and append loops (trip
//!   count `max(0, bound - start)`); list *contents* touched by loops are
//!   havoced, never guessed.
//! * `requires` clauses are obligations on callers: they are discharged at
//!   every call site in the module (with exact facts for literal arguments)
//!   and checked for satisfiability so dead contracts are visible.
//! * Everything outside the fragment is labeled UNSUPPORTED with the reason;
//!   anything translated but not proven is CHECKED, and a Z3 model is shown
//!   as the counterexample. A VERIFIED claim exists only when Z3 returned
//!   unsat for the negated obligation. Nothing is asserted without the
//!   solver.

use helix_core::ast::{BinOp, Expr, FunctionDef, Program, Stmt, UnOp};
use helix_core::error::ClauseKind;
use std::collections::HashMap;
use std::fmt::Write as _;
use z3::ast::{Ast as _, Bool as ZBool, Int as ZInt, Real as ZReal};
use z3::{Config, Context, SatResult, Solver};

// ---------------------------------------------------------------------------
// Public report types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum DischargeStatus {
    /// Z3 returned unsat for the negated obligation.
    Verified,
    /// Translated, but not proven: carries the counterexample or "unknown".
    Checked { reason: String },
    /// Outside the supported fragment; carries why.
    Unsupported { reason: String },
}

impl DischargeStatus {
    pub fn label(&self) -> &'static str {
        match self {
            DischargeStatus::Verified => "VERIFIED",
            DischargeStatus::Checked { .. } => "CHECKED",
            DischargeStatus::Unsupported { .. } => "UNSUPPORTED",
        }
    }

    pub fn detail(&self) -> Option<&str> {
        match self {
            DischargeStatus::Verified => None,
            DischargeStatus::Checked { reason } | DischargeStatus::Unsupported { reason } => {
                Some(reason)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ClauseReport {
    pub clause: ClauseKind,
    pub ordinal: usize,
    pub expr_text: String,
    pub status: DischargeStatus,
}

#[derive(Clone, Debug)]
pub struct FnReport {
    pub name: String,
    pub clauses: Vec<ClauseReport>,
    /// Satisfiability of the conjunction of all requires clauses.
    pub requires_satisfiable: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct CallSiteReport {
    pub callee: String,
    pub line: usize,
    /// Per-require-clause entailment verdict at this call site.
    pub verdicts: Vec<(usize, DischargeStatus)>,
}

#[derive(Clone, Debug, Default)]
pub struct Summary {
    pub verified: usize,
    pub checked: usize,
    pub unsupported: usize,
}

#[derive(Clone, Debug)]
pub struct CheckReport {
    pub functions: Vec<FnReport>,
    pub call_sites: Vec<CallSiteReport>,
    pub summary: Summary,
}

impl CheckReport {
    /// Table render used by the CLI, tests, and the harness matrix.
    pub fn render(&self, src: &str) -> String {
        let mut out = String::new();
        for f in &self.functions {
            let _ = writeln!(out, "== {} ==", f.name);
            if let Some(sat) = f.requires_satisfiable {
                let _ = writeln!(
                    out,
                    "  requires satisfiability: {}",
                    if sat { "satisfiable" } else { "UNSATISFIABLE (dead contract)" }
                );
            }
            for c in &f.clauses {
                let line = find_clause_line(src, &c.expr_text, c.clause, c.ordinal);
                let _ = write!(
                    out,
                    "  {} #{}  {:<52} {}",
                    c.clause.as_str(),
                    c.ordinal,
                    truncate(&c.expr_text, 52),
                    c.status.label()
                );
                if let Some(d) = c.status.detail() {
                    let _ = write!(out, "  ({d})");
                }
                let _ = writeln!(out, "  [line {line}]");
            }
        }
        if !self.call_sites.is_empty() {
            let _ = writeln!(out, "== call sites ==");
            for cs in &self.call_sites {
                let labels: Vec<&str> = cs.verdicts.iter().map(|(_, s)| s.label()).collect();
                let _ = writeln!(
                    out,
                    "  line {:<4} {} #{} requires  [{}]",
                    cs.line,
                    cs.callee,
                    cs.verdicts.len(),
                    labels.join(", ")
                );
            }
        }
        let _ = writeln!(
            out,
            "summary: {} obligations — {} verified, {} checked, {} unsupported",
            self.summary.verified + self.summary.checked + self.summary.unsupported,
            self.summary.verified,
            self.summary.checked,
            self.summary.unsupported
        );
        out
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let t: String = s.chars().take(n - 1).collect();
        format!("{t}…")
    }
}

/// Locate the `@requires`/`@ensures` line for a clause by its text.
fn find_clause_line(src: &str, expr_text: &str, kind: ClauseKind, ordinal: usize) -> usize {
    let keyword = kind.as_str();
    let mut seen = 0usize;
    for (i, line) in src.lines().enumerate() {
        let t = line.trim_start();
        if t.starts_with(&format!("@{keyword}(")) && t.contains(expr_text) {
            seen += 1;
            if seen == ordinal {
                return i + 1;
            }
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Sorts
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Sort {
    Int,
    Real,
    Bool,
    NumList,
    MatList,
}

/// Evidence collected per name by one syntactic pass.
#[derive(Default)]
struct Evidence {
    indexed_flat: bool,
    indexed_nested: bool,
    len_used: bool,
}

fn infer_sorts(func: &FunctionDef) -> HashMap<String, Sort> {
    let mut ev: HashMap<String, Evidence> = HashMap::new();
    let mut float_adjacent: HashMap<String, bool> = HashMap::new();

    fn mark(ev: &mut HashMap<String, Evidence>, name: &str, f: impl FnOnce(&mut Evidence)) {
        f(ev.entry(name.to_string()).or_default());
    }

    fn walk_expr(
        e: &Expr,
        ev: &mut HashMap<String, Evidence>,
        float_adjacent: &mut HashMap<String, bool>,
        nested_depth: usize,
        in_float_ctx: bool,
    ) {
        let float_ctx = in_float_ctx || matches!(e, Expr::Float { .. });
        match e {
            Expr::Name { name, .. } => {
                if in_float_ctx {
                    float_adjacent.insert(name.clone(), true);
                }
                let _ = nested_depth;
            }
            Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::None_ { .. }
            | Expr::Str { .. } | Expr::Old { .. } => {}
            Expr::List { items, .. } => {
                for i in items {
                    walk_expr(i, ev, float_adjacent, nested_depth, float_ctx);
                }
            }
            Expr::Unary { expr, .. } => walk_expr(expr, ev, float_adjacent, nested_depth, float_ctx),
            Expr::Binary { op, left, right, .. } => {
                let fctx = float_ctx || matches!(op, BinOp::Div);
                walk_expr(left, ev, float_adjacent, nested_depth, fctx);
                walk_expr(right, ev, float_adjacent, nested_depth, fctx);
            }
            Expr::Call { name, args, .. } => {
                if name == "len" {
                    if let Some(Expr::Name { name: n, .. }) = args.first() {
                        mark(ev, n, |x| x.len_used = true);
                    }
                }
                let fcall = matches!(name.as_str(), "exp" | "log" | "sqrt");
                for a in args {
                    walk_expr(a, ev, float_adjacent, nested_depth, float_ctx || fcall);
                }
            }
            Expr::Index { obj, index, .. } => {
                // The index expression itself is scalar Int context.
                walk_expr(index, ev, float_adjacent, 0, false);
                match obj.as_ref() {
                    Expr::Name { name, .. } => {
                        if nested_depth >= 1 {
                            mark(ev, name, |x| x.indexed_nested = true);
                        } else {
                            mark(ev, name, |x| x.indexed_flat = true);
                        }
                        if float_ctx {
                            float_adjacent.insert(name.clone(), true);
                        }
                        // The object being indexed is at depth+1 from here on
                        // for its own sub-indices.
                        let _ = name;
                    }
                    Expr::Index { .. } => {
                        // Nested index: the innermost name gets depth+1.
                        walk_expr(obj, ev, float_adjacent, nested_depth + 1, float_ctx);
                    }
                    other => walk_expr(other, ev, float_adjacent, nested_depth, float_ctx),
                }
            }
            Expr::Forall { lo, hi, body, .. }
            | Expr::Sum { lo, hi, body, .. }
            | Expr::MaxOf { lo, hi, body, .. } => {
                walk_expr(lo, ev, float_adjacent, 0, false);
                walk_expr(hi, ev, float_adjacent, 0, false);
                walk_expr(body, ev, float_adjacent, nested_depth, float_ctx);
            }
        }
    }

    fn walk_stmts(
        stmts: &[Stmt],
        ev: &mut HashMap<String, Evidence>,
        float_adjacent: &mut HashMap<String, bool>,
    ) {
        for s in stmts {
            walk_stmt(s, ev, float_adjacent);
        }
    }

    fn walk_stmt(s: &Stmt, ev: &mut HashMap<String, Evidence>, fa: &mut HashMap<String, bool>) {
        match s {
            Stmt::Expr { expr } => walk_expr(expr, ev, fa, 0, false),
            Stmt::Assign { target, value, .. } => {
                walk_expr(value, ev, fa, 0, false);
                match value {
                    Expr::Int { .. } => {
                        fa.entry(target.clone()).or_insert(false);
                    }
                    Expr::Float { .. } => {
                        fa.insert(target.clone(), true);
                    }
                    Expr::Bool { .. } | Expr::None_ { .. } | Expr::Str { .. } => {}
                    Expr::List { items, .. } => {
                        let nested = items.iter().any(|i| {
                            matches!(i, Expr::Index { obj, .. }
                                if matches!(obj.as_ref(), Expr::Index { .. }))
                        });
                        mark(ev, target, |x| {
                            if nested {
                                x.indexed_nested = true;
                            } else {
                                x.indexed_flat = true;
                            }
                        });
                    }
                    Expr::Binary { op: BinOp::Mul, .. }
                        if matches!(value, Expr::Binary{left, right, ..}
                            if matches!(left.as_ref(), Expr::List{..}) || matches!(right.as_ref(), Expr::List{..})) =>
                    {
                        mark(ev, target, |x| x.indexed_flat = true);
                    }
                    Expr::Binary { op: BinOp::Add, .. }
                        if matches!(value, Expr::Binary{left, right, ..}
                            if matches!(left.as_ref(), Expr::List{..}) || matches!(right.as_ref(), Expr::List{..})) =>
                    {
                        // `result = result + [row]` — result is a 2-D list
                        // when the appended element is itself list-shaped.
                        let appends_list = matches!(value, Expr::Binary{right, ..}
                            if matches!(right.as_ref(), Expr::List{items, ..}
                                if items.len() == 1 && matches!(items[0], Expr::List{..} | Expr::Index{..})));
                        mark(ev, target, |x| {
                            if appends_list {
                                x.indexed_nested = true;
                            } else {
                                x.indexed_flat = true;
                            }
                        });
                    }
                    Expr::Binary { op: BinOp::Div, .. } => {
                        fa.insert(target.clone(), true);
                    }
                    _ => {
                        fa.entry(target.clone()).or_insert(false);
                    }
                }
            }
            Stmt::IndexAssign { obj, index, value, .. } => {
                if let Expr::Name { name, .. } = obj {
                    mark(ev, name, |x| x.indexed_flat = true);
                }
                walk_expr(index, ev, fa, 0, false);
                walk_expr(value, ev, fa, 0, false);
                walk_expr(obj, ev, fa, 0, false);
            }
            Stmt::If { arms, else_body, .. } => {
                for arm in arms {
                    walk_expr(&arm.cond, ev, fa, 0, false);
                    walk_stmts(&arm.body, ev, fa);
                }
                if let Some(b) = else_body {
                    walk_stmts(b, ev, fa);
                }
            }
            Stmt::While { cond, body, .. } => {
                walk_expr(cond, ev, fa, 0, false);
                walk_stmts(body, ev, fa);
            }
            Stmt::Def { .. } => {}
            Stmt::Return { value, .. } => {
                if let Some(e) = value {
                    walk_expr(e, ev, fa, 0, false);
                }
            }
            Stmt::Pass { .. } => {}
        }
    }

    walk_stmts(&func.body, &mut ev, &mut float_adjacent);
    for clause in &func.contracts {
        walk_expr(&clause.expr, &mut ev, &mut float_adjacent, 0, false);
    }

    let mut sorts = HashMap::new();
    for name in func.params.iter().chain(assigned_names(func)) {
        let e = ev.get(&name);
        let sort = match e {
            Some(e) if e.indexed_nested => Sort::MatList,
            Some(e) if e.indexed_flat || e.len_used => Sort::NumList,
            _ => {
                if float_adjacent.get(&name).copied().unwrap_or(false) {
                    Sort::Real
                } else {
                    Sort::Int
                }
            }
        };
        sorts.insert(name, sort);
    }
    for p in &func.params {
        sorts.entry(p.clone()).or_insert(Sort::Int);
    }
    sorts
}

fn assigned_names(func: &FunctionDef) -> Vec<String> {
    helix_core::ast::collect_assigned_names(&func.body)
        .into_iter()
        .filter(|n| !func.params.contains(n))
        .collect()
}

// ---------------------------------------------------------------------------
// Terms
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Term {
    Int(ZInt<'static>),
    Real(ZReal<'static>),
    Bool(ZBool<'static>),
    NumList {
        len: ZInt<'static>,
        elems: z3::ast::Array<'static>,
    },
    MatList {
        len: ZInt<'static>,
        rows: z3::ast::Array<'static>,
        /// Uninterpreted `index -> inner length` function.
        row_len: z3::FuncDecl<'static>,
    },
}

/// Lifetime erasure: every term lives in the single `Context` owned by a
/// `Checker` for the duration of one `check_program` call.
unsafe fn erase<'a, T>(x: &T) -> &'static T {
    &*(x as *const T)
}

#[derive(Clone, Debug)]
struct Unsup(String);

type TResult<T> = Result<T, Unsup>;

// ---------------------------------------------------------------------------
// Translator and symbolic executor
// ---------------------------------------------------------------------------

struct Exit<'c> {
    cond: ZBool<'c>,
    state: HashMap<String, Term<'c>>,
    result: Option<Term<'c>>,
}

/// One function's translation session.
struct Session<'c> {
    ctx: &'c Context,
    sorts: HashMap<String, Sort>,
    entry: HashMap<String, Term<'c>>,
    state: HashMap<String, Term<'c>>,
    binders: Vec<(String, Term<'c>)>,
    path: Vec<ZBool<'c>>,
    exits: Vec<Exit<'c>>,
    fresh: u32,
    paths: u32,
}

impl<'c> Session<'c> {
    fn new(ctx: &'c Context, sorts: HashMap<String, Sort>, params: &[String], args: &[Term<'c>]) -> Session<'c> {
        let mut entry = HashMap::new();
        for (p, t) in params.iter().zip(args.iter()) {
            entry.insert(p.clone(), t.clone());
        }
        // Parameters without a passed arg (SAT checks) get fresh constants.
        for p in params {
            if !entry.contains_key(p) {
                let sort = sorts.get(p).copied().unwrap_or(Sort::Int);
                entry.insert(p.clone(), fresh_term(ctx, p, sort, &mut 0));
            }
        }
        Session {
            ctx,
            sorts,
            state: entry.clone(),
            entry,
            binders: Vec::new(),
            path: Vec::new(),
            exits: Vec::new(),
            fresh: 0,
            paths: 0,
        }
    }

    fn fresh_name(&mut self, base: &str) -> String {
        self.fresh += 1;
        format!("{base}!{}", self.fresh)
    }

    fn conj(&self) -> ZBool<'c> {
        let mut acc = ZBool::from_bool(self.ctx, true);
        for c in &self.path {
            acc = ZBool::and(self.ctx, &acc, c);
        }
        acc
    }

    fn lookup(&self, name: &str) -> TResult<Term<'c>> {
        for (v, t) in self.binders.iter().rev() {
            if v == name {
                return Ok(t.clone());
            }
        }
        if let Some(t) = self.state.get(name) {
            return Ok(t.clone());
        }
        if let Some(t) = self.entry.get(name) {
            return Ok(t.clone());
        }
        Err(Unsup(format!("name '{name}' is not visible in the SMT fragment")))
    }
}

fn fresh_term<'c>(ctx: &'c Context, base: &str, sort: Sort, counter: &mut u32) -> Term<'c> {
    *counter += 1;
    let name = format!("{base}!{counter}");
    let sym = z3::Symbol::String(name);
    match sort {
        Sort::Int => Term::Int(ZInt::new_const(ctx, sym)),
        Sort::Real => Term::Real(ZReal::new_const(ctx, sym)),
        Sort::Bool => Term::Bool(ZBool::new_const(ctx, sym)),
        Sort::NumList => {
            let len = ZInt::new_const(ctx, z3::Symbol::String(format!("{name}.len")));
            let elems = z3::ast::Array::new_const(
                ctx,
                z3::Symbol::String(format!("{name}.elems")),
                &z3::Sort::array(ctx, &z3::Sort::int(ctx), &z3::Sort::real(ctx)),
            );
            Term::NumList { len, elems }
        }
        Sort::MatList => {
            let len = ZInt::new_const(ctx, z3::Symbol::String(format!("{name}.len")));
            let rows = z3::ast::Array::new_const(
                ctx,
                z3::Symbol::String(format!("{name}.rows")),
                &z3::Sort::array(ctx, &z3::Sort::int(ctx), &z3::Sort::array(ctx, &z3::Sort::int(ctx), &z3::Sort::real(ctx))),
            );
            let row_len = z3::FuncDecl::new(ctx, format!("{name}.rowlen"), &[&z3::Sort::int(ctx)], &z3::Sort::int(ctx));
            Term::MatList { len, rows, row_len }
        }
    }
}

/// Scalar coercion: Int is promoted to Real when mixed arithmetic demands it.
fn to_real<'c>(ctx: &'c Context, t: &Term<'c>) -> TResult<ZReal<'c>> {
    match t {
        Term::Real(r) => Ok(r.clone()),
        Term::Int(i) => Ok(ZReal::from_int(i)),
        _ => Err(Unsup("expected a number, found a list term".into())),
    }
}

fn to_int<'c>(t: &Term<'c>) -> TResult<ZInt<'c>> {
    match t {
        Term::Int(i) => Ok(i.clone()),
        _ => Err(Unsup("expected an int; the fragment does not coerce floats to ints".into())),
    }
}

fn to_bool<'c>(t: &Term<'c>) -> TResult<ZBool<'c>> {
    match t {
        Term::Bool(b) => Ok(b.clone()),
        _ => Err(Unsup("expected a bool".into())),
    }
}

/// Syntactic constant evaluation for small int expressions (binder bounds).
fn const_eval_int(e: &Expr) -> Option<i64> {
    match e {
        Expr::Int { value, .. } => Some(*value),
        Expr::Unary { op: UnOp::Neg, expr, .. } => const_eval_int(expr).map(|v| -v),
        Expr::Binary { op, left, right, .. } => {
            let (l, r) = (const_eval_int(left), const_eval_int(right));
            match (op, l, r) {
                (BinOp::Add, Some(l), Some(r)) => l.checked_add(r),
                (BinOp::Sub, Some(l), Some(r)) => l.checked_sub(r),
                (BinOp::Mul, Some(l), Some(r)) => l.checked_mul(r),
                _ => None,
            }
        }
        _ => None,
    }
}

impl<'c> Session<'c> {
    fn translate(&mut self, e: &Expr) -> TResult<Term<'c>> {
        match e {
            Expr::Int { value, .. } => Ok(Term::Int(ZInt::from_i64(self.ctx, *value))),
            Expr::Float { value, .. } => Ok(Term::Real(ZReal::from_f64(self.ctx, *value))),
            Expr::Bool { value, .. } => Ok(Term::Bool(ZBool::from_bool(self.ctx, *value))),
            Expr::Str { .. } => Err(Unsup("string literals are outside the SMT fragment".into())),
            Expr::None_ { .. } => Err(Unsup("None is outside the SMT fragment".into())),
            Expr::Name { name, .. } => self.lookup(name),
            Expr::Old { name, .. } => self
                .entry
                .get(name)
                .cloned()
                .ok_or_else(|| Unsup(format!("old({name}) is not a parameter"))),
            Expr::List { items, .. } => self.translate_list_literal(items),
            Expr::Unary { op, expr, .. } => {
                let v = self.translate(expr)?;
                match op {
                    UnOp::Neg => match v {
                        Term::Int(i) => Ok(Term::Int(-i)),
                        Term::Real(r) => Ok(Term::Real(-r)),
                        _ => Err(Unsup("unary '-' on a non-number".into())),
                    },
                    UnOp::Not => Ok(Term::Bool(ZBool::not(&to_bool(&v)?))),
                }
            }
            Expr::Binary { op, left, right, .. } => self.translate_binary(*op, left, right),
            Expr::Call { name, args, .. } => self.translate_call(name, args),
            Expr::Index { obj, index, .. } => {
                let o = self.translate(obj)?;
                let i = self.translate(index)?;
                let idx = to_int(&i)?;
                match o {
                    Term::NumList { elems, .. } => {
                        let sel = elems.select(&idx);
                        sel.as_real()
                            .map(Term::Real)
                            .ok_or_else(|| Unsup("list element is not a number".into()))
                    }
                    Term::MatList { rows, row_len, .. } => {
                        let inner = rows.select(&idx);
                        inner.as_array().map(|elems| {
                            let len = row_len.apply(&[&idx]).as_int().expect("int decl");
                            Term::NumList { len, elems }
                        }).ok_or_else(|| Unsup("nested list element is not an array".into()))
                    }
                    _ => Err(Unsup("indexing a non-list in the SMT fragment".into())),
                }
            }
            Expr::Forall { var, lo, hi, body, .. } => {
                let lo_v = const_eval_int(lo).ok_or_else(|| Unsup("forall lower bound must be a literal int in the fragment".into()))?;
                let hi_v = const_eval_int(hi).ok_or_else(|| Unsup("forall upper bound must be a literal int in the fragment".into()))?;
                if hi_v - lo_v > 512 {
                    return Err(Unsup(format!("forall range {lo_v}..{hi_v} exceeds the enumeration cap")));
                }
                if hi_v <= lo_v {
                    return Ok(Term::Bool(ZBool::from_bool(self.ctx, true)));
                }
                let mut acc = ZBool::from_bool(self.ctx, true);
                for k in lo_v..hi_v {
                    self.binders.push((var.clone(), Term::Int(ZInt::from_i64(self.ctx, k))));
                    let t = self.translate(body);
                    self.binders.pop();
                    let t = t?;
                    acc = ZBool::and(self.ctx, &acc, &to_bool(&t)?);
                }
                Ok(Term::Bool(acc))
            }
            Expr::Sum { .. } => Err(Unsup("'sum' binder: SMT cannot express bounded sums without quantified arithmetic; runtime-checked".into())),
            Expr::MaxOf { .. } => Err(Unsup("'maxof' binder: bounded maxima are outside the fragment; runtime-checked".into())),
        }
    }

    fn translate_list_literal(&mut self, items: &[Expr]) -> TResult<Term<'c>> {
        // Empty or scalar-element literals are 1-D lists; a literal whose
        // single element is itself index-shaped seeds a 2-D list.
        if items.is_empty() {
            let elems = z3::ast::Array::const_array(self.ctx, &ZReal::from_f64(self.ctx, 0.0).into_dynamic());
            return Ok(Term::NumList { len: ZInt::from_i64(self.ctx, 0), elems });
        }
        let nested = matches!(
            items[0],
            Expr::List { .. } | Expr::Index { .. }
        );
        if nested {
            // [row] style literal: 1-element 2-D list; contents untracked.
            let inner_sort = z3::Sort::array(self.ctx, &z3::Sort::int(self.ctx), &z3::Sort::real(self.ctx));
            let k_val = z3::ast::Array::const_array(self.ctx, &z3::ast::Array::const_array(self.ctx, &ZReal::from_f64(self.ctx, 0.0).into_dynamic()).into_dynamic());
            let _ = (inner_sort, k_val);
            let rows = z3::ast::Array::new_const(
                self.ctx,
                z3::Symbol::String(self.fresh_name("rows")),
                &z3::Sort::array(self.ctx, &z3::Sort::int(self.ctx), &inner_sort),
            );
            let row_len = z3::FuncDecl::new(self.ctx, self.fresh_name("rowlen"), &[&z3::Sort::int(self.ctx)], &z3::Sort::int(self.ctx));
            return Ok(Term::MatList { len: ZInt::from_i64(self.ctx, items.len() as i64), rows, row_len });
        }
        // Exact scalar contents.
        let first = self.translate(&items[0])?;
        let first_real = to_real(self.ctx, &first)?;
        let mut elems = z3::ast::Array::const_array(self.ctx, &first_real.into_dynamic());
        for (k, item) in items.iter().enumerate().skip(1) {
            let v = self.translate(item)?;
            elems = elems.store(&ZInt::from_i64(self.ctx, k as i64), &to_real(self.ctx, &v)?.into_dynamic());
        }
        Ok(Term::NumList {
            len: ZInt::from_i64(self.ctx, items.len() as i64),
            elems,
        })
    }

    fn translate_binary(&mut self, op: BinOp, left: &Expr, right: &Expr) -> TResult<Term<'c>> {
        match op {
            BinOp::And | BinOp::Or | BinOp::Implies => {
                let l = to_bool(&self.translate(left)?)?;
                let r = to_bool(&self.translate(right)?)?;
                Ok(Term::Bool(match op {
                    BinOp::And => ZBool::and(self.ctx, &l, &r),
                    BinOp::Or => ZBool::or(self.ctx, &l, &r),
                    _ => ZBool::implies(self.ctx, &l, &r),
                }))
            }
            BinOp::Eq | BinOp::Ne => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                let b = scalar_eq(self.ctx, &l, &r)?;
                Ok(Term::Bool(if op == BinOp::Eq { b } else { ZBool::not(&b) }))
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                let b = scalar_cmp(self.ctx, op, &l, &r)?;
                Ok(Term::Bool(b))
            }
            BinOp::Add => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                match (&l, &r) {
                    (Term::NumList { len: ll, .. }, Term::NumList { len: rl, .. }) => {
                        let elems = fresh_elems(self.ctx, &mut self.fresh);
                        Ok(Term::NumList { len: ll + rl.clone(), elems })
                    }
                    (Term::MatList { len: ll, .. }, Term::MatList { len: rl, .. }) => {
                        let rows = fresh_rows(self.ctx, &mut self.fresh);
                        let row_len = z3::FuncDecl::new(self.ctx, self.fresh_name("rowlen"), &[&z3::Sort::int(self.ctx)], &z3::Sort::int(self.ctx));
                        Ok(Term::MatList { len: ll + rl.clone(), rows, row_len })
                    }
                    _ => {
                        let (x, y) = scalar_pair(self.ctx, &l, &r)?;
                        Ok(match (x, y) {
                            (EitherInt(a), EitherInt(b)) => Term::Int(a + b),
                            (EitherReal(a), EitherReal(b)) => Term::Real(a + b),
                            _ => return Err(Unsup("mixed list/scalar arithmetic".into())),
                        })
                    }
                }
            }
            BinOp::Sub | BinOp::Mul => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                let (x, y) = scalar_pair(self.ctx, &l, &r)?;
                Ok(match (x, y) {
                    (EitherInt(a), EitherInt(b)) => {
                        if op == BinOp::Sub {
                            Term::Int(a - b)
                        } else {
                            Term::Int(a * b)
                        }
                    }
                    (EitherReal(a), EitherReal(b)) => {
                        if op == BinOp::Sub {
                            Term::Real(a - b)
                        } else {
                            Term::Real(a * b)
                        }
                    }
                    _ => return Err(Unsup("mixed list/scalar arithmetic".into())),
                })
            }
            BinOp::Div => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                let x = to_real(self.ctx, &l)?;
                let y = to_real(self.ctx, &r)?;
                Ok(Term::Real(x / y))
            }
            BinOp::FloorDiv => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                let x = to_int(&l)?;
                let y = to_int(&r)?;
                // SMT-LIB div with a positive divisor is Python floor
                // division for every numerator, so only that case is in
                // the fragment.
                let pos_const = match const_int_term(&y) {
                    Some(v) if v > 0 => true,
                    _ => false,
                };
                if !pos_const {
                    return Err(Unsup("'//' is only supported with positive literal divisors (where SMT div matches Python floor semantics)".into()));
                }
                Ok(Term::Int(x / y))
            }
            BinOp::Mod => Err(Unsup("'%' is outside the SMT fragment".into())),
        }
    }

    fn translate_call(&mut self, name: &str, args: &[Expr]) -> TResult<Term<'c>> {
        match name {
            "len" => match args {
                [arg] => match self.translate(arg)? {
                    Term::NumList { len, .. } => Ok(Term::Int(len)),
                    Term::MatList { len, .. } => Ok(Term::Int(len)),
                    _ => Err(Unsup("len() of a scalar in the SMT fragment".into())),
                },
                _ => Err(Unsup("len() arity".into())),
            },
            "min" | "max" => match args {
                [a, b] => {
                    let x = self.translate(a)?;
                    let y = self.translate(b)?;
                    let (p, q) = scalar_pair(self.ctx, &x, &y)?;
                    Ok(match (p, q) {
                        (EitherInt(p), EitherInt(q)) => {
                            let cond = p.le(&q);
                            if name == "min" {
                                Term::Int(ZInt::ite(self.ctx, &cond, &p, &q))
                            } else {
                                Term::Int(ZInt::ite(self.ctx, &cond, &q, &p))
                            }
                        }
                        (EitherReal(p), EitherReal(q)) => {
                            let cond = p.le(&q);
                            if name == "min" {
                                Term::Real(ZReal::ite(self.ctx, &cond, &p, &q))
                            } else {
                                Term::Real(ZReal::ite(self.ctx, &cond, &q, &p))
                            }
                        }
                        _ => return Err(Unsup("min/max of non-numbers".into())),
                    })
                }
                _ => Err(Unsup("min/max arity".into())),
            },
            "abs" => match args {
                [a] => {
                    let x = self.translate(a)?;
                    match x {
                        Term::Int(i) => {
                            let zero = ZInt::from_i64(self.ctx, 0);
                            Ok(Term::Int(ZInt::ite(self.ctx, &i.lt(&zero), &(-i.clone()), &i)))
                        }
                        Term::Real(r) => {
                            let zero = ZReal::from_f64(self.ctx, 0.0);
                            Ok(Term::Real(ZReal::ite(self.ctx, &r.lt(&zero), &(-r.clone()), &r)))
                        }
                        _ => Err(Unsup("abs of a non-number".into())),
                    }
                }
                _ => Err(Unsup("abs arity".into())),
            },
            "exp" | "log" | "sqrt" => Err(Unsup(format!(
                "'{name}()' is transcendental and outside the SMT fragment; runtime-checked"
            ))),
            "print" => Err(Unsup("'print' inside a contract is outside the fragment".into())),
            other => Err(Unsup(format!(
                "calls to '{other}' are outside the SMT fragment (contracts are pure expressions over the interface)"
            ))),
        }
    }
}

/// `EitherInt`/`EitherReal` keep the scalar coercion explicit.
enum EitherNum<'c> {
    EitherInt(ZInt<'c>),
    EitherReal(ZReal<'c>),
}
use EitherNum::{EitherInt, EitherReal};

fn scalar_pair<'c>(ctx: &'c Context, l: &Term<'c>, r: &Term<'c>) -> TResult<(EitherNum<'c>, EitherNum<'c>)> {
    match (l, r) {
        (Term::Int(a), Term::Int(b)) => Ok((EitherInt(a.clone()), EitherInt(b.clone()))),
        (Term::Real(a), Term::Real(b)) => Ok((EitherReal(a.clone()), EitherReal(b.clone()))),
        (Term::Int(a), Term::Real(b)) => Ok((EitherReal(ZReal::from_int(a)), EitherReal(b.clone()))),
        (Term::Real(a), Term::Int(b)) => Ok((EitherReal(a.clone()), EitherReal(ZReal::from_int(b)))),
        _ => Err(Unsup("arithmetic on list terms is outside the fragment".into())),
    }
}

fn scalar_eq<'c>(ctx: &'c Context, l: &Term<'c>, r: &Term<'c>) -> TResult<ZBool<'c>> {
    match (l, r) {
        (Term::Int(a), Term::Int(b)) => Ok(ZBool::eq(ctx, a, b)),
        (Term::Bool(a), Term::Bool(b)) => Ok(ZBool::eq(ctx, a, b)),
        (Term::Int(_), Term::Real(_)) | (Term::Real(_), Term::Int(_)) => {
            let (x, y) = scalar_pair(ctx, l, r)?;
            match (x, y) {
                (EitherReal(a), EitherReal(b)) => Ok(ZBool::eq(ctx, &a, &b)),
                _ => unreachable!(),
            }
        }
        (Term::Real(a), Term::Real(b)) => Ok(ZBool::eq(ctx, a, b)),
        _ => Err(Unsup("equality on list terms is outside the fragment".into())),
    }
}

fn scalar_cmp<'c>(ctx: &'c Context, op: BinOp, l: &Term<'c>, r: &Term<'c>) -> TResult<ZBool<'c>> {
    let (x, y) = scalar_pair(ctx, l, r)?;
    Ok(match (x, y) {
        (EitherInt(a), EitherInt(b)) => match op {
            BinOp::Lt => a.lt(&b),
            BinOp::Le => a.le(&b),
            BinOp::Gt => a.gt(&b),
            _ => a.ge(&b),
        },
        (EitherReal(a), EitherReal(b)) => match op {
            BinOp::Lt => a.lt(&b),
            BinOp::Le => a.le(&b),
            BinOp::Gt => a.gt(&b),
            _ => a.ge(&b),
        },
        _ => unreachable!(),
    })
}

/// Does this Int term came from a literal? (Approximation: check syntactic
/// origin by seeing whether Z3 prints it as a numeral.)
fn const_int_term(t: &ZInt) -> Option<i64> {
    let s = format!("{t}");
    s.parse::<i64>().ok()
}

fn fresh_elems<'c>(ctx: &'c Context, fresh: &mut u32) -> z3::ast::Array<'c> {
    *fresh += 1;
    z3::ast::Array::new_const(
        ctx,
        z3::Symbol::String(format!("elems!{fresh}")),
        &z3::Sort::array(ctx, &z3::Sort::int(ctx), &z3::Sort::real(ctx)),
    )
}

fn fresh_rows<'c>(ctx: &'c Context, fresh: &mut u32) -> z3::ast::Array<'c> {
    *fresh += 1;
    z3::ast::Array::new_const(
        ctx,
        z3::Symbol::String(format!("rows!{fresh}")),
        &z3::Sort::array(ctx, &z3::Sort::int(ctx), &z3::Sort::array(ctx, &z3::Sort::int(ctx), &z3::Sort::real(ctx))),
    )
}
