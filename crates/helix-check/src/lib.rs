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
use helix_core::span::SourceMap;
use helix_core::verify::VerifiedClauses;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::fmt::Write as _;
use z3::ast::{Ast as _, Bool as ZBool, Int as ZInt, Real as ZReal};
use z3::{Config, Context, SatResult, Solver};

pub mod manifest;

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

/// Whether a clause's runtime evaluation is total: it cannot raise
/// (i64 overflow, index-out-of-bounds, empty maxof, division by zero,
/// partial builtins, invalid old()/result use). Proved by the totality
/// check (T1), not assumed from syntax.
#[derive(Clone, Debug, PartialEq)]
pub enum Totality {
    Total,
    NotTotal { reason: String },
}

impl Totality {
    pub fn is_total(&self) -> bool {
        matches!(self, Totality::Total)
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            Totality::Total => None,
            Totality::NotTotal { reason } => Some(reason),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ClauseReport {
    pub clause: ClauseKind,
    pub ordinal: usize,
    pub expr_text: String,
    pub status: DischargeStatus,
    /// Whether the clause's runtime evaluation is total (cannot raise).
    pub totality: Totality,
    /// Whether the clause's runtime check is elided: VERIFIED and total.
    pub elidable: bool,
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
    pub requires: Vec<(usize, DischargeStatus)>,
    /// Per-ensures-clause bounded verdict at this call site (concrete
    /// arguments; loops unrolled up to the fragment cap).
    pub ensures: Vec<(usize, DischargeStatus)>,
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
                } else if matches!(c.status, DischargeStatus::Verified) && !c.elidable {
                    if let Some(r) = c.totality.reason() {
                        let _ = write!(out, "  (kept at runtime: {r})");
                    }
                }
                let _ = writeln!(out, "  [line {line}]");
            }
        }
        if !self.call_sites.is_empty() {
            let _ = writeln!(out, "== call sites ==");
            for cs in &self.call_sites {
                let label = |s: &DischargeStatus, bounded: bool| match s {
                    DischargeStatus::Verified if bounded => "VERIFIED(bounded)".to_string(),
                    other => match other.detail() {
                        Some(d) => format!("{} ({})", other.label(), truncate(d, 44)),
                        None => other.label().to_string(),
                    },
                };
                let req: Vec<String> = cs
                    .requires
                    .iter()
                    .map(|(k, s)| format!("#{k} {}", label(s, false)))
                    .collect();
                let ens: Vec<String> = cs
                    .ensures
                    .iter()
                    .map(|(k, s)| format!("#{k} {}", label(s, true)))
                    .collect();
                let _ = writeln!(
                    out,
                    "  line {:<4} {}  requires [{}]  ensures(bounded) [{}]",
                    cs.line,
                    cs.callee,
                    req.join(", "),
                    ens.join(", ")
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

/// Locate the `@requires`/`@ensures` line for a clause: the `ordinal`-th
/// clause line of that kind, matched by its text.
fn find_clause_line(src: &str, expr_text: &str, kind: ClauseKind, ordinal: usize) -> usize {
    let keyword = kind.as_str();
    let mut clause_idx = 0usize;
    let mut fallback = 0usize;
    for (i, line) in src.lines().enumerate() {
        let t = line.trim_start();
        if t.starts_with(&format!("@{keyword}(")) {
            clause_idx += 1;
            if clause_idx == ordinal {
                fallback = i + 1;
                if t.contains(expr_text) {
                    return i + 1;
                }
            }
        }
    }
    fallback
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
            Expr::ListComp { expr, iter, cond, .. } => {
                walk_expr(expr, ev, float_adjacent, nested_depth, float_ctx);
                walk_expr(iter, ev, float_adjacent, nested_depth, float_ctx);
                if let Some(c) = cond {
                    walk_expr(c, ev, float_adjacent, nested_depth, float_ctx);
                }
            }
            Expr::Unary { expr, .. } => walk_expr(expr, ev, float_adjacent, nested_depth, float_ctx),
            Expr::Binary { op, left, right, .. } => {
                let fctx = float_ctx || matches!(op, BinOp::Div);
                walk_expr(left, ev, float_adjacent, nested_depth, fctx);
                // The right operand of `/` may stay an integer: `acc / n`
                // divides by a count, not a float.
                let rctx = if matches!(op, BinOp::Div) { float_ctx } else { fctx };
                walk_expr(right, ev, float_adjacent, nested_depth, rctx);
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
                    Expr::ListComp { .. } => {
                        mark(ev, target, |x| x.indexed_flat = true);
                    }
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
                                if items.len() == 1 && match &items[0] {
                                    Expr::List{..} | Expr::Index{..} => true,
                                    Expr::Name{name, ..} => ev.get(name).map(|x| {
                                        x.indexed_flat || x.indexed_nested || x.len_used
                                    }).unwrap_or(false),
                                    _ => false,
                                }));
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
    for name in func
        .params
        .iter()
        .map(|s| s.as_str())
        .chain(assigned_names(func).iter().map(|s| s.as_str()))
    {
        let e = ev.get(name);
        let sort = match e {
            Some(e) if e.indexed_nested => Sort::MatList,
            Some(e) if e.indexed_flat || e.len_used => Sort::NumList,
            _ => {
                if float_adjacent.get(name).copied().unwrap_or(false) {
                    Sort::Real
                } else {
                    Sort::Int
                }
            }
        };
        sorts.insert(name.to_string(), sort);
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
enum Term<'c> {
    Int(ZInt<'c>),
    Real(ZReal<'c>),
    Bool(ZBool<'c>),
    NumList {
        len: ZInt<'c>,
        elems: z3::ast::Array<'c>,
    },
    MatList {
        len: ZInt<'c>,
        rows: z3::ast::Array<'c>,
        /// Uninterpreted `index -> inner length` function.
        row_len: Rc<z3::FuncDecl<'c>>,
    },
}

#[derive(Clone, Debug)]
struct Unsup(String);

type TResult<T> = Result<T, Unsup>;

/// Exact decimal translation of an f64 literal into a Z3 Real. The fragment
/// is arithmetic over reals, not IEEE floats: a literal becomes the exact
/// decimal of its shortest repr, and tolerance-based clauses absorb the
/// difference. Documented in the README as a fragment boundary.
fn real_from_f64<'c>(ctx: &'c Context, x: f64) -> ZReal<'c> {
    let s = format!("{x}");
    let (num, den) = match s.split_once('.') {
        Some((int_part, frac)) => {
            let digits = format!("{int_part}{frac}");
            let den = format!("1{}", "0".repeat(frac.len()));
            (digits, den)
        }
        None => (s, "1".to_string()),
    };
    ZReal::from_real_str(ctx, &num, &den).unwrap_or_else(|| ZReal::from_real(ctx, 0, 1))
}

fn int_const<'c>(ctx: &'c Context, v: i64) -> ZInt<'c> {
    ZInt::from_i64(ctx, v)
}

fn fresh_elems<'c>(ctx: &'c Context, fresh: &mut u32) -> z3::ast::Array<'c> {
    *fresh += 1;
    z3::ast::Array::new_const(
        ctx,
        z3::Symbol::String(format!("elems!{fresh}")),
        &z3::Sort::int(ctx),
        &z3::Sort::real(ctx),
    )
}

fn fresh_rows<'c>(ctx: &'c Context, fresh: &mut u32) -> z3::ast::Array<'c> {
    *fresh += 1;
    z3::ast::Array::new_const(
        ctx,
        z3::Symbol::String(format!("rows!{fresh}")),
        &z3::Sort::int(ctx),
        &z3::Sort::array(ctx, &z3::Sort::int(ctx), &z3::Sort::real(ctx)),
    )
}

fn fresh_term<'c>(ctx: &'c Context, base: &str, sort: Sort, counter: &mut u32) -> Term<'c> {
    *counter += 1;
    let name = format!("{base}!{counter}");
    let sym = z3::Symbol::String(name.clone());
    match sort {
        Sort::Int => Term::Int(ZInt::new_const(ctx, sym)),
        Sort::Real => Term::Real(ZReal::new_const(ctx, sym)),
        Sort::Bool => Term::Bool(ZBool::new_const(ctx, sym)),
        Sort::NumList => {
            let len = ZInt::new_const(ctx, z3::Symbol::String(format!("{name}.len")));
            Term::NumList {
                len,
                elems: fresh_elems(ctx, counter),
            }
        }
        Sort::MatList => {
            let len = ZInt::new_const(ctx, z3::Symbol::String(format!("{name}.len")));
            let row_len = z3::FuncDecl::new(
                ctx,
                format!("{name}.rowlen"),
                &[&z3::Sort::int(ctx)],
                &z3::Sort::int(ctx),
            );
            Term::MatList {
                len,
                rows: fresh_rows(ctx, counter),
                row_len: Rc::new(row_len),
            }
        }
    }
}

fn to_real<'c>(t: &Term<'c>) -> TResult<ZReal<'c>> {
    match t {
        Term::Real(r) => Ok(r.clone()),
        Term::Int(i) => Ok(ZReal::from_int(i)),
        _ => Err(Unsup("expected a number, found a list term".into())),
    }
}

fn to_int<'c>(t: &Term<'c>) -> TResult<ZInt<'c>> {
    match t {
        Term::Int(i) => Ok(i.clone()),
        _ => Err(Unsup(
            "expected an int; the fragment does not coerce floats to ints".into(),
        )),
    }
}

fn to_bool<'c>(t: &Term<'c>) -> TResult<ZBool<'c>> {
    match t {
        Term::Bool(b) => Ok(b.clone()),
        _ => Err(Unsup("expected a bool".into())),
    }
}

// ---------------------------------------------------------------------------
// Session: translation + symbolic execution of one function body
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Exit<'c> {
    cond: ZBool<'c>,
    state: HashMap<String, Term<'c>>,
    /// The returned value's term, bound as `result` when discharging the
    /// ensures clause in this exit's context.
    result: Option<Term<'c>>,
}

/// One counted accumulator loop recorded by the body walk: the canonical
/// summand key, the uninterpreted sum function, its sort, and the loop's
/// index range [start, bound).
#[derive(Clone)]
struct SumEntry<'c> {
    key: String,
    decl: Rc<z3::FuncDecl<'c>>,
    sort: Sort,
    start: ZInt<'c>,
    bound: ZInt<'c>,
    /// Runtime type of the body loop's accumulator initial value (Int or
    /// Float): the clause's `sum` accumulator is int until a float summand
    /// appears, so a body-backed sum is total only when the accumulator
    /// types agree or the summand is float.
    acc_ty: RTy,
}

#[derive(Clone)]
struct Session<'c> {
    ctx: &'c Context,
    entry: HashMap<String, Term<'c>>,
    state: HashMap<String, Term<'c>>,
    binders: Vec<(String, Term<'c>)>,
    path: Vec<ZBool<'c>>,
    exits: Vec<Exit<'c>>,
    facts: Vec<ZBool<'c>>,
    fresh: u32,
    forks: u32,
    steps: u32,
    terminated: bool,
    /// Partial-sum encodings registered by counted accumulator loops.
    sums: Vec<SumEntry<'c>>,
    /// Inferred sorts, used to havoc loop-introduced names that are not
    /// visible before the loop.
    sorts: HashMap<String, Sort>,
}

impl<'c> Session<'c> {
    fn new(
        ctx: &'c Context,
        params: &[String],
        args: &[Term<'c>],
        sorts: &HashMap<String, Sort>,
    ) -> Session<'c> {
        let mut entry: HashMap<String, Term<'c>> = HashMap::new();
        for (p, t) in params.iter().zip(args.iter()) {
            entry.insert(p.clone(), t.clone());
        }
        for p in params {
            if !entry.contains_key(p) {
                let sort = sorts.get(p).copied().unwrap_or(Sort::Int);
                // Parameters get their plain names so every session in one
                // discharge shares the same entry constants.
                entry.insert(p.clone(), named_term(ctx, p, sort));
            }
        }
        Session {
            ctx,
            entry: entry.clone(),
            state: entry,
            binders: Vec::new(),
            path: Vec::new(),
            exits: Vec::new(),
            facts: Vec::new(),
            fresh: 0,
            forks: 0,
            steps: 0,
            terminated: false,
            sums: Vec::new(),
            sorts: sorts.clone(),
        }
    }

    /// A session over an explicit entry state (call sites, module scope).
    fn from_entry(
        ctx: &'c Context,
        entry: HashMap<String, Term<'c>>,
        sorts: HashMap<String, Sort>,
    ) -> Session<'c> {
        Session {
            ctx,
            state: entry.clone(),
            entry,
            binders: Vec::new(),
            path: Vec::new(),
            exits: Vec::new(),
            facts: Vec::new(),
            fresh: 0,
            forks: 0,
            steps: 0,
            terminated: false,
            sums: Vec::new(),
            sorts,
        }
    }

    fn fresh_name(&mut self, base: &str) -> String {
        self.fresh += 1;
        format!("{base}!{}", self.fresh)
    }

    fn conj(&self) -> ZBool<'c> {
        let mut acc = ZBool::from_bool(self.ctx, true);
        for c in &self.path {
            acc = ZBool::and(self.ctx, &[&acc, c]);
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
        Err(Unsup(format!(
            "name '{name}' is not visible in the SMT fragment"
        )))
    }

    // ---- expression translation -------------------------------------------

    fn translate(&mut self, e: &Expr) -> TResult<Term<'c>> {
        match e {
            Expr::Int { value, .. } => Ok(Term::Int(int_const(self.ctx, *value))),
            Expr::Float { value, .. } => Ok(Term::Real(real_from_f64(self.ctx, *value))),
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
            Expr::ListComp { .. } => {
                Err(Unsup("list comprehension is outside the SMT fragment".into()))
            }
            Expr::Unary { op, expr, .. } => {
                let v = self.translate(expr)?;
                match op {
                    UnOp::Neg => match v {
                        Term::Int(i) => Ok(Term::Int(i.unary_minus())),
                        Term::Real(r) => Ok(Term::Real(r.unary_minus())),
                        _ => Err(Unsup("unary '-' on a non-number".into())),
                    },
                    UnOp::Not => Ok(Term::Bool(to_bool(&v)?.not())),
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
                        let elems = inner
                            .as_array()
                            .ok_or_else(|| Unsup("nested list element is not an array".into()))?;
                        let applied = row_len.apply(&[&idx]);
                        let len = applied
                            .as_int()
                            .ok_or_else(|| Unsup("row length is not an int".into()))?;
                        Ok(Term::NumList { len, elems })
                    }
                    _ => Err(Unsup("indexing a non-list in the SMT fragment".into())),
                }
            }
            Expr::Forall { var, lo, hi, body, .. } => {
                self.translate_forall(var, lo, hi, body)
            }
            Expr::Sum { var, lo, hi, body, .. } => self.translate_sum(var, lo, hi, body),
            Expr::MaxOf { .. } => Err(Unsup(
                "'maxof' binder: bounded maxima are outside the SMT fragment; runtime-checked".into(),
            )),
        }
    }

    fn translate_forall(
        &mut self,
        var: &str,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
    ) -> TResult<Term<'c>> {
        let lo_t = to_int(&self.translate(lo)?)
            .map_err(|e| Unsup(format!("forall lower bound: {}", e.0)))?;
        let hi_t = to_int(&self.translate(hi)?)
            .map_err(|e| Unsup(format!("forall upper bound: {}", e.0)))?;
        match (const_int_term(&lo_t), const_int_term(&hi_t)) {
            (Some(lo_v), Some(hi_v)) => {
                // Finite range: enumerate — decidable, no quantifier.
                if hi_v - lo_v > 4096 {
                    return Err(Unsup(format!(
                        "forall range {lo_v}..{hi_v} exceeds the enumeration cap"
                    )));
                }
                if hi_v <= lo_v {
                    return Ok(Term::Bool(ZBool::from_bool(self.ctx, true)));
                }
                let mut acc = ZBool::from_bool(self.ctx, true);
                for k in lo_v..hi_v {
                    self.binders
                        .push((var.to_string(), Term::Int(int_const(self.ctx, k))));
                    let t = self.translate(body);
                    self.binders.pop();
                    acc = ZBool::and(self.ctx, &[&acc, &to_bool(&t?)?]);
                }
                Ok(Term::Bool(acc))
            }
            _ => {
                // Symbolic range: guarded quantifier. Z3 does what it can;
                // failure lands as CHECKED, never as a claim.
                let bound = ZInt::new_const(self.ctx, z3::Symbol::String(self.fresh_name("bnd")));
                self.binders
                    .push((var.to_string(), Term::Int(bound.clone())));
                let body_t = self.translate(body);
                self.binders.pop();
                let body_b = to_bool(&body_t?)?;
                let guard = ZBool::and(
                    self.ctx,
                    &[&lo_t.le(&bound.clone()), &bound.lt(&hi_t)],
                );
                let goal = ZBool::implies(&guard, &body_b);
                let q = z3::ast::forall_const(
                    self.ctx,
                    &[&bound],
                    &[],
                    &goal,
                );
                Ok(Term::Bool(q))
            }
        }
    }

    /// G1: `len([e for x in it if c])` in a contract. Without a filter the
    /// length is the iterable's length; with a filter it is the count
    /// `sum(i, 0, len(it), ite(c[x := it[i]], 1, 0))`, which discharges when
    /// the body has the matching conditional-count loop (the same
    /// uninterpreted-sum encoding as `sum(...)`).
    fn translate_len_comp(
        &mut self,
        var: &str,
        iter: &Expr,
        cond: Option<&Expr>,
    ) -> TResult<Term<'c>> {
        let it = self.translate(iter)?;
        let (len, elems) = match it {
            Term::NumList { len, elems } => (len, Some(elems)),
            Term::MatList { len, .. } => (len, None),
            _ => {
                return Err(Unsup(
                    "list comprehension over a non-list in the SMT fragment".into(),
                ))
            }
        };
        let Some(c) = cond else {
            return Ok(Term::Int(len));
        };
        let one = int_const(self.ctx, 1);
        let zero = int_const(self.ctx, 0);
        if let Some(n) = const_int_term(&len) {
            if n > 512 {
                return Err(Unsup(format!(
                    "comprehension length {n} exceeds the enumeration cap"
                )));
            }
            let Some(elems) = elems else {
                return Err(Unsup(
                    "comprehension over a nested list with a filter is outside the SMT fragment"
                        .into(),
                ));
            };
            let mut acc: Option<ZInt<'c>> = None;
            for k in 0..n {
                let sel = elems.select(&int_const(self.ctx, k));
                let elem = sel
                    .as_real()
                    .ok_or_else(|| Unsup("comprehension element is not a number".into()))?;
                self.binders.push((var.to_string(), Term::Real(elem)));
                let c_t = self.translate(c);
                self.binders.pop();
                let c_b = to_bool(&c_t?)?;
                let term = c_b.ite(&one, &zero);
                acc = Some(match acc {
                    None => term,
                    Some(a) => ZInt::add(self.ctx, &[&a, &term]),
                });
            }
            return Ok(Term::Int(acc.unwrap_or(zero)));
        }
        let Some(elems) = elems else {
            return Err(Unsup(
                "comprehension over a nested list with a filter is outside the SMT fragment"
                    .into(),
            ));
        };
        let canon = ZInt::new_const(self.ctx, z3::Symbol::String(SUM_BINDER.to_string()));
        let sel = elems.select(&canon);
        let elem = sel
            .as_real()
            .ok_or_else(|| Unsup("comprehension element is not a number".into()))?;
        self.binders.push((var.to_string(), Term::Real(elem)));
        let c_t = self.translate(c);
        self.binders.pop();
        let c_b = to_bool(&c_t?)?;
        let ite = c_b.ite(&one, &zero);
        let key = format!("{ite}");
        if let Some(entry) = self.sums.iter().find(|s| s.key == key) {
            let applied = entry.decl.apply(&[&len as &dyn z3::ast::Ast]);
            return Ok(Term::Int(applied.as_int().unwrap()));
        }
        Err(Unsup(
            "'len([x for x in xs if ...])' over a symbolic range discharges only when its exact conditional-count loop is walked on some path of this body; here it is absent or nested, so it stays runtime-checked"
                .into(),
        ))
    }

    /// A list comprehension in a body position (return / assignment): the
    /// result is a symbolic list whose length is the count of elements that
    /// pass the filter. The filter's count is the comprehension's own
    /// counting loop, so a symbolic range introduces the sum function for
    /// this predicate and applies it to the iterable's length; a later
    /// `len([x for x in xs if ...])` in a contract finds the same entry and
    /// maps to the same term. Elements of a filtered comprehension stay
    /// uninterpreted.
    fn translate_list_comp_value(
        &mut self,
        expr: &Expr,
        var: &str,
        iter: &Expr,
        cond: Option<&Expr>,
    ) -> TResult<Term<'c>> {
        let it = self.translate(iter)?;
        let (len, elems) = match it {
            Term::NumList { len, elems } => (len, Some(elems)),
            Term::MatList { len, .. } => (len, None),
            _ => {
                return Err(Unsup(
                    "list comprehension over a non-list in the SMT fragment".into(),
                ))
            }
        };
        let fresh_elems = || {
            z3::ast::Array::const_array(
                self.ctx,
                &z3::Sort::int(self.ctx),
                &real_from_f64(self.ctx, 0.0),
            )
        };
        let Some(c) = cond else {
            let same = matches!(expr, Expr::Name { name, .. } if name == var);
            let elems = match elems {
                Some(e) if same => e,
                _ => fresh_elems(),
            };
            return Ok(Term::NumList { len, elems });
        };
        let one = int_const(self.ctx, 1);
        let zero = int_const(self.ctx, 0);
        let count = if let Some(n) = const_int_term(&len) {
            if n > 512 {
                return Err(Unsup(format!(
                    "comprehension length {n} exceeds the enumeration cap"
                )));
            }
            let Some(elems) = elems else {
                return Err(Unsup(
                    "comprehension over a nested list with a filter is outside the SMT fragment"
                        .into(),
                ));
            };
            let mut acc: Option<ZInt<'c>> = None;
            for k in 0..n {
                let sel = elems.select(&int_const(self.ctx, k));
                let elem = sel
                    .as_real()
                    .ok_or_else(|| Unsup("comprehension element is not a number".into()))?;
                self.binders.push((var.to_string(), Term::Real(elem)));
                let c_t = self.translate(c);
                self.binders.pop();
                let c_b = to_bool(&c_t?)?;
                let term = c_b.ite(&one, &zero);
                acc = Some(match acc {
                    None => term,
                    Some(a) => ZInt::add(self.ctx, &[&a, &term]),
                });
            }
            acc.unwrap_or(zero)
        } else {
            let Some(elems) = elems else {
                return Err(Unsup(
                    "comprehension over a nested list with a filter is outside the SMT fragment"
                        .into(),
                ));
            };
            let canon = ZInt::new_const(self.ctx, z3::Symbol::String(SUM_BINDER.to_string()));
            let sel = elems.select(&canon);
            let elem = sel
                .as_real()
                .ok_or_else(|| Unsup("comprehension element is not a number".into()))?;
            self.binders.push((var.to_string(), Term::Real(elem)));
            let c_t = self.translate(c);
            self.binders.pop();
            let c_b = to_bool(&c_t?)?;
            let ite = c_b.ite(&one, &zero);
            let key = format!("{ite}");
            if let Some(entry) = self.sums.iter().find(|s| s.key == key) {
                let applied = entry.decl.apply(&[&len as &dyn z3::ast::Ast]);
                applied.as_int().unwrap()
            } else {
                let decl = Rc::new(z3::FuncDecl::new(
                    self.ctx,
                    self.fresh_name("comp_count"),
                    &[&z3::Sort::int(self.ctx)],
                    &z3::Sort::int(self.ctx),
                ));
                let base = decl.apply(&[&zero as &dyn z3::ast::Ast]);
                self.facts.push(base.as_int().unwrap()._eq(&zero));
                let applied = decl.apply(&[&len as &dyn z3::ast::Ast]);
                let applied = applied.as_int().unwrap();
                self.sums.push(SumEntry {
                    key,
                    decl,
                    sort: Sort::Int,
                    start: zero.clone(),
                    bound: len.clone(),
                    acc_ty: RTy::Int,
                });
                applied
            }
        };
        Ok(Term::NumList {
            len: count,
            elems: fresh_elems(),
        })
    }

    fn translate_value(&mut self, e: &Expr) -> TResult<Term<'c>> {
        match e {
            Expr::ListComp {
                expr, var, iter, cond, ..
            } => self.translate_list_comp_value(expr, var, iter, cond.as_deref()),
            _ => self.translate(e),
        }
    }

    fn translate_list_literal(&mut self, items: &[Expr]) -> TResult<Term<'c>> {
        if items.is_empty() {
            let elems = z3::ast::Array::const_array(
                self.ctx,
                &z3::Sort::int(self.ctx),
                &real_from_f64(self.ctx, 0.0),
            );
            return Ok(Term::NumList {
                len: int_const(self.ctx, 0),
                elems,
            });
        }
        // If the first item translates to a list term, this is a 2-D literal
        // (`[row]`, `[A[0]]`, ...): exact outer and inner lengths, exact row
        // contents where the rows themselves are exact.
        let first = self.translate(&items[0]);
        let first = first?;
        if matches!(first, Term::NumList { .. } | Term::MatList { .. }) {
            let row_len = z3::FuncDecl::new(
                self.ctx,
                self.fresh_name("rowlen"),
                &[&z3::Sort::int(self.ctx)],
                &z3::Sort::int(self.ctx),
            );
            let empty_inner = z3::ast::Array::const_array(
                self.ctx,
                &z3::Sort::int(self.ctx),
                &real_from_f64(self.ctx, 0.0),
            );
            let mut rows = z3::ast::Array::const_array(
                self.ctx,
                &z3::Sort::int(self.ctx),
                &empty_inner,
            );
            let mut row_terms = vec![first];
            for item in &items[1..] {
                row_terms.push(self.translate(item)?);
            }
            for (k, row) in row_terms.iter().enumerate() {
                let (row_elems, row_len_term) = match row {
                    Term::NumList { len, elems } => (elems.clone(), len.clone()),
                    Term::MatList { .. } => {
                        return Err(Unsup(
                            "3-D list literals are outside the SMT fragment".into(),
                        ))
                    }
                    _ => {
                        return Err(Unsup(
                            "list literals must be uniformly scalar or uniformly list".into(),
                        ))
                    }
                };
                let ki = int_const(self.ctx, k as i64);
                rows = rows.store(&ki, &row_elems);
                self.facts
                    .push(row_len.apply(&[&ki]).as_int().expect("int")._eq(&row_len_term));
            }
            return Ok(Term::MatList {
                len: int_const(self.ctx, items.len() as i64),
                rows,
                row_len: Rc::new(row_len),
            });
        }
        // Scalar contents: exact store chain over an unconstrained default,
        // so an out-of-range select is unconstrained (never a guessed value
        // that could make a false clause look VERIFIED).
        let default = ZReal::new_const(
            self.ctx,
            z3::Symbol::String(self.fresh_name("elem")),
        );
        let mut elems = z3::ast::Array::const_array(
            self.ctx,
            &z3::Sort::int(self.ctx),
            &default,
        );
        for (k, item) in items.iter().enumerate() {
            let v = self.translate(item)?;
            elems = elems.store(&int_const(self.ctx, k as i64), &to_real(&v)?);
        }
        Ok(Term::NumList {
            len: int_const(self.ctx, items.len() as i64),
            elems,
        })
    }

    /// `sum(var, lo, hi, body)`.
    fn translate_sum(
        &mut self,
        var: &str,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
    ) -> TResult<Term<'c>> {
        let lo_t = to_int(&self.translate(lo)?)?;
        let hi_t = to_int(&self.translate(hi)?)?;
        if let (Some(lo_v), Some(hi_v)) = (const_int_term(&lo_t), const_int_term(&hi_t)) {
            if hi_v - lo_v > 512 {
                return Err(Unsup(format!(
                    "sum range {lo_v}..{hi_v} exceeds the enumeration cap"
                )));
            }
            if hi_v <= lo_v {
                // Empty range: sort taken from one probe of the body.
                self.binders
                    .push((var.to_string(), Term::Int(int_const(self.ctx, 0))));
                let probe = self.translate(body);
                self.binders.pop();
                return match probe? {
                    Term::Real(_) => Ok(Term::Real(real_from_f64(self.ctx, 0.0))),
                    Term::Int(_) => Ok(Term::Int(int_const(self.ctx, 0))),
                    _ => Err(Unsup("'sum' body must be numeric".into())),
                };
            }
            let mut acc: Option<Term<'c>> = None;
            for k in lo_v..hi_v {
                self.binders
                    .push((var.to_string(), Term::Int(int_const(self.ctx, k))));
                let t = self.translate(body);
                self.binders.pop();
                let t = t?;
                acc = Some(match (acc, &t) {
                    (None, Term::Real(_)) | (None, Term::Int(_)) => t,
                    (Some(Term::Real(a)), Term::Real(b)) => {
                        Term::Real(ZReal::add(self.ctx, &[&a, b]))
                    }
                    (Some(Term::Int(a)), Term::Int(b)) => Term::Int(ZInt::add(self.ctx, &[&a, b])),
                    _ => return Err(Unsup("'sum' body must be uniformly numeric".into())),
                });
            }
            return acc.ok_or_else(|| Unsup("empty sum".into()));
        }
        // Symbolic range: only `sum(i, 0, n, g(i))` anchored at zero, when it
        // matches a counted accumulator loop in this body.
        if const_int_term(&lo_t) == Some(0) {
            let canon = ZInt::new_const(self.ctx, z3::Symbol::String(SUM_BINDER.to_string()));
            self.binders.push((var.to_string(), Term::Int(canon)));
            let g = self.translate(body);
            self.binders.pop();
            let key = match g? {
                Term::Real(r) => format!("{r}"),
                Term::Int(i) => format!("{i}"),
                _ => return Err(Unsup("'sum' body must be numeric".into())),
            };
            if let Some(entry) = self.sums.iter().find(|s| s.key == key) {
                let applied = entry.decl.apply(&[&hi_t as &dyn z3::ast::Ast]);
                return Ok(match entry.sort {
                    Sort::Real => Term::Real(applied.as_real().unwrap()),
                    _ => Term::Int(applied.as_int().unwrap()),
                });
            }
            return Err(Unsup(
                "'sum(i, 0, n, ...)' over a symbolic range discharges only when its exact accumulator loop is walked on some path of this body; here it is nested inside a summarized loop or absent, so it stays runtime-checked"
                    .into(),
            ));
        }
        Err(Unsup(
            "'sum' from a nonzero symbolic origin is outside the SMT fragment"
                .into(),
        ))
    }

    fn translate_binary(&mut self, op: BinOp, left: &Expr, right: &Expr) -> TResult<Term<'c>> {
        match op {
            BinOp::And | BinOp::Or | BinOp::Implies => {
                let l = to_bool(&self.translate(left)?)?;
                let r = to_bool(&self.translate(right)?)?;
                Ok(Term::Bool(match op {
                    BinOp::And => ZBool::and(self.ctx, &[&l, &r]),
                    BinOp::Or => ZBool::or(self.ctx, &[&l, &r]),
                    _ => l.implies(&r),
                }))
            }
            BinOp::Eq | BinOp::Ne => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                let b = scalar_eq(&l, &r)?;
                Ok(Term::Bool(if op == BinOp::Eq { b } else { b.not() }))
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                Ok(Term::Bool(scalar_cmp(op, &l, &r)?))
            }
            BinOp::Add => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                match (&l, &r) {
                    (Term::NumList { len: ll, elems: le }, Term::NumList { len: rl, elems: re }) => {
                        Ok(Term::NumList {
                            len: ZInt::add(self.ctx, &[ll, rl]),
                            elems: self.concat_elems(ll, le, rl, re)?,
                        })
                    }
                    (Term::NumList { len: ll, .. }, Term::MatList { len: rl, rows: rr, row_len: rrl }) => {
                        // Rows appended onto a list: only an empty scalar
                        // list is meaningful here (mixing scalars and rows
                        // is a type error at runtime).
                        if const_int_term(ll) == Some(0) {
                            Ok(Term::MatList {
                                len: rl.clone(),
                                rows: rr.clone(),
                                row_len: rrl.clone(),
                            })
                        } else {
                            Err(Unsup(
                                "concatenating scalar and row lists is outside the fragment".into(),
                            ))
                        }
                    }
                    (Term::MatList { len: ll, rows: lr, .. }, Term::MatList { len: rl, rows: rr, .. }) => {
                        let row_len = z3::FuncDecl::new(
                            self.ctx,
                            self.fresh_name("rowlen"),
                            &[&z3::Sort::int(self.ctx)],
                            &z3::Sort::int(self.ctx),
                        );
                        // Row contents concatenate exactly when the right
                        // length is a known literal; the fresh row-length
                        // function is unconstrained, so row-length clauses
                        // over concatenated results stay CHECKED.
                        let rows = match const_int_term(rl) {
                            Some(cap) if (0..=512).contains(&cap) => {
                                let mut acc = lr.clone();
                                for k in 0..cap {
                                    let ki = int_const(self.ctx, k);
                                    let pos = ZInt::add(self.ctx, &[ll, &ki]);
                                    let val = rr.select(&ki);
                                    acc = acc.store(&pos, &val);
                                }
                                acc
                            }
                            _ => fresh_rows(self.ctx, &mut self.fresh),
                        };
                        Ok(Term::MatList {
                            len: ZInt::add(self.ctx, &[ll, rl]),
                            rows,
                            row_len: Rc::new(row_len),
                        })
                    }
                    _ => {
                        let (x, y) = scalar_pair(&l, &r)?;
                        Ok(match (x, y) {
                            (EitherInt(a), EitherInt(b)) => Term::Int(ZInt::add(self.ctx, &[&a, &b])),
                            (EitherReal(a), EitherReal(b)) => Term::Real(ZReal::add(self.ctx, &[&a, &b])),
                            _ => unreachable!("scalar_pair normalizes mixed sorts"),
                        })
                    }
                }
            }
            BinOp::Sub | BinOp::Mul => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                if op == BinOp::Mul {
                    if let Some(t) = self.list_repeat(&l, &r)? {
                        return Ok(t);
                    }
                }
                let (x, y) = scalar_pair(&l, &r)?;
                Ok(match (x, y) {
                    (EitherInt(a), EitherInt(b)) => {
                        if op == BinOp::Sub {
                            Term::Int(ZInt::sub(self.ctx, &[&a, &b]))
                        } else {
                            Term::Int(ZInt::mul(self.ctx, &[&a, &b]))
                        }
                    }
                    (EitherReal(a), EitherReal(b)) => {
                        if op == BinOp::Sub {
                            Term::Real(ZReal::sub(self.ctx, &[&a, &b]))
                        } else {
                            Term::Real(ZReal::mul(self.ctx, &[&a, &b]))
                        }
                    }
                    _ => unreachable!("scalar_pair normalizes mixed sorts"),
                })
            }
            BinOp::Div => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                let x = to_real(&l)?;
                let y = to_real(&r)?;
                Ok(Term::Real(x.div(&y)))
            }
            BinOp::FloorDiv => {
                let l = self.translate(left)?;
                let r = self.translate(right)?;
                let x = to_int(&l)?;
                let y = to_int(&r)?;
                // SMT-LIB div with a positive divisor is Python floor
                // division for every numerator, so only that case is in the
                // fragment.
                match const_int_term(&y) {
                    Some(v) if v > 0 => Ok(Term::Int(x.div(&y))),
                    _ => Err(Unsup(
                        "'//' is only supported with positive literal divisors (the one region where SMT div matches Python floor semantics)".into(),
                    )),
                }
            }
            BinOp::Mod => Err(Unsup("'%' is outside the SMT fragment".into())),
        }
    }

    fn translate_call(&mut self, name: &str, args: &[Expr]) -> TResult<Term<'c>> {
        match name {
            "len" => match args {
                [Expr::ListComp { var, iter, cond, .. }] => {
                    self.translate_len_comp(var, iter, cond.as_deref())
                }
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
                    let (p, q) = scalar_pair(&x, &y)?;
                    Ok(match (p, q) {
                        (EitherInt(p), EitherInt(q)) => {
                            let pick_p = if name == "min" { p.le(&q) } else { q.le(&p) };
                            Term::Int(pick_p.ite(&p, &q))
                        }
                        (EitherReal(p), EitherReal(q)) => {
                            let pick_p = if name == "min" { p.le(&q) } else { q.le(&p) };
                            Term::Real(pick_p.ite(&p, &q))
                        }
                        _ => unreachable!("scalar_pair normalizes mixed sorts"),
                    })
                }
                _ => Err(Unsup("min/max arity".into())),
            },
            "abs" => match args {
                [a] => {
                    let x = self.translate(a)?;
                    match x {
                        Term::Int(i) => {
                            let zero = int_const(self.ctx, 0);
                            let neg = i.lt(&zero);
                            Ok(Term::Int(neg.ite(&i.unary_minus(), &i)))
                        }
                        Term::Real(r) => {
                            let zero = real_from_f64(self.ctx, 0.0);
                            let neg = r.lt(&zero);
                            Ok(Term::Real(neg.ite(&r.unary_minus(), &r)))
                        }
                        _ => Err(Unsup("abs of a non-number".into())),
                    }
                }
                _ => Err(Unsup("abs arity".into())),
            },
            "zeros" => match args {
                [arg] => match self.translate(arg)? {
                    Term::Int(i) => Ok(Term::NumList {
                        len: i,
                        elems: z3::ast::Array::const_array(
                            self.ctx,
                            &z3::Sort::int(self.ctx),
                            &real_from_f64(self.ctx, 0.0),
                        ),
                    }),
                    _ => Err(Unsup("zeros() length must be an int".into())),
                },
                _ => Err(Unsup("zeros arity".into())),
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

    // ---- statement execution ----------------------------------------------

    fn exec_block(&mut self, stmts: &[Stmt]) -> TResult<()> {
        for stmt in stmts {
            if self.terminated {
                return Ok(());
            }
            self.steps += 1;
            if self.steps > STEP_CAP {
                return Err(Unsup(format!(
                    "bounded execution exceeded {STEP_CAP} steps; the fragment caps unrolling"
                )));
            }
            self.exec_stmt(stmt)?;
        }
        Ok(())
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> TResult<()> {
        let ctx_of = |s: &Stmt| match s {
            Stmt::Expr { .. } => "expression statement".to_string(),
            Stmt::Assign { target, .. } => format!("assignment to '{target}'"),
            Stmt::IndexAssign { .. } => "index assignment".to_string(),
            Stmt::If { .. } => "if statement".to_string(),
            Stmt::While { .. } => "while loop".to_string(),
            Stmt::Def { .. } => "nested def".to_string(),
            Stmt::Return { .. } => "return statement".to_string(),
            Stmt::Pass { .. } => "pass".to_string(),
        };
        match stmt {
            Stmt::Expr { expr } => {
                if let Expr::Call { name, .. } = expr {
                    if name != "print" && helix_core::builtins::lookup(name).is_none() {
                        return Err(Unsup(format!(
                            "call to '{name}' inside a body is outside the discharge fragment (cross-function effects are not modeled)"
                        )));
                    }
                }
                Ok(())
            }
            Stmt::Assign { target, value, .. } => {
                let t = self
                    .translate_value(value)
                    .map_err(|e| Unsup(format!("{}: {}", ctx_of(stmt), e.0)))?;
                self.state.insert(target.clone(), t);
                Ok(())
            }
            Stmt::IndexAssign { obj, index, value, .. } => {
                let name = match obj {
                    Expr::Name { name, .. } => name.clone(),
                    _ => {
                        return Err(Unsup(
                            "index assignment through nested expressions is outside the fragment".into(),
                        ))
                    }
                };
                let wrap = |e: Unsup| Unsup(format!("{}: {}", ctx_of(stmt), e.0));
                let o = self.lookup(&name).map_err(wrap)?;
                let idx = to_int(&self.translate(index).map_err(wrap)?).map_err(wrap)?;
                let v = self.translate(value).map_err(wrap)?;
                match o {
                    Term::NumList { len, elems } => {
                        let v = to_real(&v)?;
                        let new_elems = elems.store(&idx, &v);
                        self.state
                            .insert(name, Term::NumList { len, elems: new_elems });
                        Ok(())
                    }
                    Term::MatList { .. } => Err(Unsup(
                        "index assignment into nested lists is outside the fragment".into(),
                    )),
                    _ => Err(Unsup("index assignment into a scalar".into())),
                }
            }
            Stmt::If { arms, else_body, .. } => self.exec_if(arms, else_body.as_ref()),
            Stmt::While { cond, body, .. } => self.exec_while(cond, body),
            Stmt::Def { .. } => Ok(()),
            Stmt::Return { value, .. } => {
                let result = match value {
                    Some(e) => Some(self.translate_value(e)?),
                    None => None,
                };
                self.exits.push(Exit {
                    cond: self.conj(),
                    state: self.state.clone(),
                    result,
                });
                self.terminated = true;
                Ok(())
            }
            Stmt::Pass { .. } => Ok(()),
        }
    }

    fn exec_if(
        &mut self,
        arms: &[helix_core::ast::IfArm],
        else_body: Option<&Vec<Stmt>>,
    ) -> TResult<()> {
        self.forks += 1;
        if self.forks > FORK_CAP {
            return Err(Unsup(format!(
                "path explosion beyond {FORK_CAP} branches is outside the fragment"
            )));
        }
        // Arm conditions are evaluated in the pre-branch state.
        let mut conds: Vec<ZBool<'c>> = Vec::new();
        for arm in arms {
            conds.push(to_bool(&self.translate(&arm.cond)?)?);
        }

        let prefix_len = self.path.len();
        let mut exits: Vec<Exit<'c>> = Vec::new();
        // Continuations: (path condition beyond the pre-if path, state).
        let mut continuations: Vec<(ZBool<'c>, HashMap<String, Term<'c>>)> = Vec::new();
        let mut contributed_bodies: Vec<&[Stmt]> = Vec::new();
        let mut negs: Vec<ZBool<'c>> = Vec::new();
        let mut const_true_seen = false;

        for (k, arm) in arms.iter().enumerate() {
            if const_true_seen {
                break; // later arms are unreachable once an arm always taken
            }
            let mut eff = conds[k].clone();
            for neg in &negs {
                eff = ZBool::and(self.ctx, &[&eff, neg]);
            }
            let eff = eff.simplify();
            if eff.as_bool() == Some(false) {
                negs.push(conds[k].not());
                continue;
            }
            let const_true = eff.as_bool() == Some(true);
            let mut branch = self.clone();
            branch.path.push(eff);
            branch.exec_block(&arm.body)?;
            exits.extend(branch.exits.clone());
            if !branch.terminated {
                let suffix = conj_from(&branch.path[prefix_len..], self.ctx);
                continuations.push((suffix, branch.state.clone()));
                contributed_bodies.push(&arm.body);
            }
            if const_true {
                const_true_seen = true;
            } else {
                negs.push(conds[k].not());
            }
        }

        if !const_true_seen {
            let mut eff = ZBool::from_bool(self.ctx, true);
            for neg in &negs {
                eff = ZBool::and(self.ctx, &[&eff, neg]);
            }
            match else_body {
                Some(body) => {
                    let mut branch = self.clone();
                    branch.path.push(eff);
                    branch.exec_block(body)?;
                    exits.extend(branch.exits.clone());
                    if !branch.terminated {
                        let suffix = conj_from(&branch.path[prefix_len..], self.ctx);
                        continuations.push((suffix, branch.state.clone()));
                        contributed_bodies.push(body);
                    }
                }
                None => {
                    // With no else, the no-branch path always continues.
                    continuations.push((eff, self.state.clone()));
                }
            }
        }

        self.exits.extend(exits);
        if continuations.is_empty() {
            // Every path returned; nothing continues past the if.
            self.terminated = true;
            return Ok(());
        }
        if continuations.len() == 1 {
            let (cond, state) = continuations.remove(0);
            self.path.push(cond);
            self.state = state;
            return Ok(());
        }
        // Havoc-join: several paths continue. Every variable assigned on any
        // continuing path becomes fresh, and the path condition is the
        // disjunction — sound, never a guess.
        let mut assigned: Vec<String> = Vec::new();
        for body in &contributed_bodies {
            for n in collect_mutated(body) {
                if !assigned.contains(&n) {
                    assigned.push(n);
                }
            }
        }
        let mut d = ZBool::from_bool(self.ctx, false);
        for (p, _) in &continuations {
            d = ZBool::or(self.ctx, &[&d, p]);
        }
        self.path.push(d);
        for n in &assigned {
            self.havoc(n)?;
        }
        Ok(())
    }

    fn exec_while(&mut self, cond: &Expr, body: &[Stmt]) -> TResult<()> {
        let mutated = collect_mutated(body);

        // Fast path: `while v < bound` with a concrete trip count at this
        // point unrolls exactly, no havocs needed.
        if let Expr::Binary { op: BinOp::Lt, left, right, .. } = cond {
            if let Expr::Name { name: v, .. } = left.as_ref() {
                let free = free_names_in(right);
                let bound_stable = !free.iter().any(|n| mutated.contains(n));
                if bound_stable {
                    let start_t = to_int(&self.lookup(v)?)
                        .map_err(|e| Unsup(format!("while loop counter '{v}': {}", e.0)))?;
                    let bound_t = to_int(&self.translate(right)?)
                        .map_err(|e| Unsup(format!("while loop bound: {}", e.0)))?;
                    if let (Some(start), Some(bound)) =
                        (const_int_term(&start_t), const_int_term(&bound_t))
                    {
                        let trip = bound - start;
                        if (0..=UNROLL_CAP).contains(&trip) {
                            for k in 0..trip {
                                self.state.insert(
                                    v.clone(),
                                    Term::Int(int_const(self.ctx, start + k)),
                                );
                                self.exec_block(body)?;
                                if self.terminated {
                                    return Ok(());
                                }
                            }
                            self.state
                                .insert(v.clone(), Term::Int(int_const(self.ctx, start + trip)));
                            let c = to_bool(&self.translate(cond)?)?;
                            self.path.push(c.not());
                            return Ok(());
                        }
                    }
                }
            }
        }

        // Counting pattern: `while v < bound: ...; v = v + 1`.
        if let Some((v, bound_expr)) = detect_counting(cond, body) {
            let bound_t = to_int(&self.translate(&bound_expr)?)
            .map_err(|e| Unsup(format!("counted loop bound: {}", e.0)))?;
            let start_t = to_int(&self.lookup(&v)?)?;
            let zero_i = int_const(self.ctx, 0);
            let pos = bound_t.gt(&start_t.clone());
            let trip = pos.ite(&ZInt::sub(self.ctx, &[&bound_t, &start_t.clone()]), &zero_i);
            self.state
                .insert(v.clone(), Term::Int(ZInt::add(self.ctx, &[&start_t, &trip])));

            if let Some((acc, g)) = detect_accumulator(body, &v) {
                self.encode_accumulator(&acc, g, &v, &trip, &start_t, &bound_t)?;
            } else if let Some((acc, cond)) = detect_conditional_accumulator(body, &v) {
                self.encode_conditional_accumulator(&acc, cond, &v, &trip, &start_t, &bound_t)?;
            } else {
                for name in &mutated {
                    if *name == v {
                        continue;
                    }
                    let appended = appends_in_body(body, name);
                    self.havoc_for_loop(name, &trip, appended)?;
                }
            }
        } else {
            // General loop: everything it mutates becomes fresh.
            for name in &mutated {
                self.havoc(name)?;
            }
        }

        if !self.terminated {
            let c = to_bool(&self.translate(cond)?)?;
            self.path.push(c.not());
        }
        Ok(())
    }

    /// Counted accumulator loop `while v < b: acc = acc + g(v); v = v + 1`.
    ///
    /// The accumulated value after the loop is `acc0 + Σ(trip)` where Σ is a
    /// fresh uninterpreted function with the defining facts `Σ(0) = 0` and
    /// `∀k ≥ 0. Σ(k+1) = Σ(k) + g(k)`. An ensures clause whose `sum(i, 0, n,
    /// g(i))` matches the same summand maps to the same Σ, so definitional
    /// postconditions over such loops discharge exactly. The encoding is
    /// faithful because the pattern pins the body syntactically.
    fn encode_accumulator(
        &mut self,
        acc: &str,
        g: &Expr,
        v: &str,
        trip: &ZInt<'c>,
        start: &ZInt<'c>,
        bound: &ZInt<'c>,
    ) -> TResult<()> {
        let acc0 = match self.lookup(acc)? {
            Term::Real(r) => EitherReal(r.clone()),
            Term::Int(i) => EitherInt(i.clone()),
            _ => return Err(Unsup("accumulator must be numeric".into())),
        };
        let sort = match &acc0 {
            EitherReal(_) => Sort::Real,
            EitherInt(_) => Sort::Int,
        };
        let zero_i = int_const(self.ctx, 0);

        // Canonical summand over a fixed binder name: the key both the loop
        // and any matching `sum(...)` clause compute.
        let canon = ZInt::new_const(self.ctx, z3::Symbol::String(SUM_BINDER.to_string()));
        self.binders.push((v.to_string(), Term::Int(canon)));
        let g_canon = self.translate(g);
        self.binders.pop();
        let key = match g_canon? {
            Term::Real(r) => format!("{r}"),
            Term::Int(i) => format!("{i}"),
            _ => return Err(Unsup("accumulator summand must be numeric".into())),
        };

        let range_sort = match sort {
            Sort::Real => z3::Sort::real(self.ctx),
            _ => z3::Sort::int(self.ctx),
        };
        let decl = Rc::new(z3::FuncDecl::new(
            self.ctx,
            self.fresh_name("sum"),
            &[&z3::Sort::int(self.ctx)],
            &range_sort,
        ));

        // Σ(0) = 0
        let base = decl.apply(&[&zero_i as &dyn z3::ast::Ast]);
        match sort {
            Sort::Real => {
                let zero = real_from_f64(self.ctx, 0.0);
                self.facts.push(base.as_real().unwrap()._eq(&zero));
            }
            _ => self.facts.push(base.as_int().unwrap()._eq(&zero_i)),
        }

        // No quantified recursive axiom is asserted: a quantifier would make
        // the solver incomplete (unknown) on the very goals the encoding
        // exists to settle. Soundness here rests on the syntactic pattern:
        // the loop body pins the accumulated value to acc0 + Σ(trip) by
        // construction, and a matching `sum(i, 0, n, g(i))` clause maps to
        // the same Σ, so the obligation is an identity in Σ and holds for
        // every interpretation of it — in particular the true one.
        let acc_ty = match sort {
            Sort::Real => RTy::Float,
            _ => RTy::Int,
        };
        let is_one = key == "1";
        self.sums.push(SumEntry {
            key,
            decl: decl.clone(),
            sort,
            start: start.clone(),
            bound: bound.clone(),
            acc_ty,
        });

        // Post-loop state: acc = acc0 + Σ(trip); v = start + trip.
        let total = decl.apply(&[trip as &dyn z3::ast::Ast]);
        // G1: the constant-1 summand has the closed form Σ(trip) = trip, so
        // `len([x for x in xs])` (which is len(xs)) discharges against a
        // counted loop `c = c + 1`.
        if is_one {
            match sort {
                Sort::Real => {
                    let trip_r = trip.to_real();
                    self.facts.push(total.as_real().unwrap()._eq(&trip_r));
                }
                _ => self.facts.push(total.as_int().unwrap()._eq(trip)),
            }
        }
        match (acc0, sort) {
            (EitherReal(acc0), Sort::Real) => {
                self.state.insert(
                    acc.to_string(),
                    Term::Real(ZReal::add(self.ctx, &[&acc0, &total.as_real().unwrap()])),
                );
            }
            (EitherInt(acc0), _) => {
                self.state.insert(
                    acc.to_string(),
                    Term::Int(ZInt::add(self.ctx, &[&acc0, &total.as_int().unwrap()])),
                );
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    /// G1: encode the conditional count loop `while v < b: if c: acc = acc + 1`
    /// as `acc = acc0 + Σ(trip)` with the summand `ite(c, 1, 0)`; the same
    /// uninterpreted-sum encoding as `encode_accumulator`, so a matching
    /// `len([x for x in xs if c])` clause maps to the same Σ.
    fn encode_conditional_accumulator(
        &mut self,
        acc: &str,
        cond: &Expr,
        v: &str,
        trip: &ZInt<'c>,
        start: &ZInt<'c>,
        bound: &ZInt<'c>,
    ) -> TResult<()> {
        let acc0 = match self.lookup(acc)? {
            Term::Int(i) => i,
            Term::Real(_) => {
                return Err(Unsup(
                    "conditional count accumulator must be an int".into(),
                ))
            }
            _ => return Err(Unsup("accumulator must be numeric".into())),
        };
        let canon = ZInt::new_const(self.ctx, z3::Symbol::String(SUM_BINDER.to_string()));
        self.binders.push((v.to_string(), Term::Int(canon)));
        let c_t = self.translate(cond);
        self.binders.pop();
        let c_b = to_bool(&c_t?)?;
        let one = int_const(self.ctx, 1);
        let zero = int_const(self.ctx, 0);
        let ite = c_b.ite(&one, &zero);
        let key = format!("{ite}");
        let decl = Rc::new(z3::FuncDecl::new(
            self.ctx,
            self.fresh_name("sum"),
            &[&z3::Sort::int(self.ctx)],
            &z3::Sort::int(self.ctx),
        ));
        let base = decl.apply(&[&zero as &dyn z3::ast::Ast]);
        self.facts.push(base.as_int().unwrap()._eq(&zero));
        self.sums.push(SumEntry {
            key,
            decl: decl.clone(),
            sort: Sort::Int,
            start: start.clone(),
            bound: bound.clone(),
            acc_ty: RTy::Int,
        });
        let total = decl.apply(&[trip as &dyn z3::ast::Ast]);
        self.state.insert(
            acc.to_string(),
            Term::Int(ZInt::add(self.ctx, &[&acc0, &total.as_int().unwrap()])),
        );
        Ok(())
    }

    fn havoc_for_loop(&mut self, name: &str, trip: &ZInt<'c>, appended: bool) -> TResult<()> {
        let old = match self.lookup(name) {
            Ok(t) => t,
            Err(_) => return self.havoc(name),
        };
        let eff = self.sorts.get(name).copied().unwrap_or_else(|| match &old {
            Term::NumList { .. } => Sort::NumList,
            Term::MatList { .. } => Sort::MatList,
            _ => Sort::Int,
        });
        match (&old, eff) {
            (Term::NumList { len, .. }, Sort::NumList) => {
                if appended {
                    // Length grows by one per iteration; contents fresh.
                    let elems = fresh_elems(self.ctx, &mut self.fresh);
                    self.state.insert(
                        name.to_string(),
                        Term::NumList {
                            len: ZInt::add(self.ctx, &[&len, trip]),
                            elems,
                        },
                    );
                } else {
                    // Index stores preserve length; contents fresh.
                    let elems = fresh_elems(self.ctx, &mut self.fresh);
                    self.state
                        .insert(name.to_string(), Term::NumList { len: len.clone(), elems });
                }
            }
            (_, Sort::MatList) => {
                let len = match &old {
                    Term::NumList { len, .. } | Term::MatList { len, .. } => len.clone(),
                    _ => ZInt::new_const(
                        self.ctx,
                        z3::Symbol::String(self.fresh_name("len")),
                    ),
                };
                let row_len = z3::FuncDecl::new(
                    self.ctx,
                    self.fresh_name("rowlen"),
                    &[&z3::Sort::int(self.ctx)],
                    &z3::Sort::int(self.ctx),
                );
                let new_len = if appended {
                    ZInt::add(self.ctx, &[&len, trip])
                } else {
                    len
                };
                self.state.insert(
                    name.to_string(),
                    Term::MatList {
                        len: new_len,
                        rows: fresh_rows(self.ctx, &mut self.fresh),
                        row_len: Rc::new(row_len),
                    },
                );
            }
            _ => {
                self.havoc(name)?;
            }
        }
        Ok(())
    }

    fn havoc(&mut self, name: &str) -> TResult<()> {
        let sort = match self.lookup(name) {
            Ok(old) => self.sort_of_term(&old),
            Err(_) => match self.sorts.get(name).copied() {
                // A name introduced inside the loop body: its post-loop
                // value is fresh, with the sort the inference pass found.
                Some(sort) => sort,
                None => {
                    return Err(Unsup(format!(
                        "name '{name}' is not visible in the SMT fragment"
                    )))
                }
            },
        };
        let t = fresh_term(self.ctx, name, sort, &mut self.fresh);
        self.state.insert(name.to_string(), t);
        Ok(())
    }

    fn sort_of_term(&self, t: &Term<'c>) -> Sort {
        match t {
            Term::Int(_) => Sort::Int,
            Term::Real(_) => Sort::Real,
            Term::Bool(_) => Sort::Bool,
            Term::NumList { .. } => Sort::NumList,
            Term::MatList { .. } => Sort::MatList,
        }
    }
}

enum EitherNum<'c> {
    EitherInt(ZInt<'c>),
    EitherReal(ZReal<'c>),
}
use EitherNum::{EitherInt, EitherReal};

fn scalar_pair<'c>(l: &Term<'c>, r: &Term<'c>) -> TResult<(EitherNum<'c>, EitherNum<'c>)> {
    match (l, r) {
        (Term::Int(a), Term::Int(b)) => Ok((EitherInt(a.clone()), EitherInt(b.clone()))),
        (Term::Real(a), Term::Real(b)) => Ok((EitherReal(a.clone()), EitherReal(b.clone()))),
        (Term::Int(a), Term::Real(b)) => Ok((EitherReal(ZReal::from_int(a)), EitherReal(b.clone()))),
        (Term::Real(a), Term::Int(b)) => Ok((EitherReal(a.clone()), EitherReal(ZReal::from_int(b)))),
        _ => Err(Unsup("arithmetic on list terms is outside the fragment".into())),
    }
}

fn scalar_eq<'c>(l: &Term<'c>, r: &Term<'c>) -> TResult<ZBool<'c>> {
    match (l, r) {
        (Term::Int(a), Term::Int(b)) => Ok(a._eq(b)),
        (Term::Bool(a), Term::Bool(b)) => Ok(a._eq(b)),
        (Term::Int(_), Term::Real(_)) | (Term::Real(_), Term::Int(_)) => match scalar_pair(l, r)? {
            (EitherReal(a), EitherReal(b)) => Ok(a._eq(&b)),
            _ => unreachable!(),
        },
        (Term::Real(a), Term::Real(b)) => Ok(a._eq(b)),
        _ => Err(Unsup("equality on list terms is outside the fragment".into())),
    }
}

fn scalar_cmp<'c>(op: BinOp, l: &Term<'c>, r: &Term<'c>) -> TResult<ZBool<'c>> {
    let (x, y) = scalar_pair(l, r)?;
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
        _ => unreachable!("scalar_pair normalizes mixed sorts"),
    })
}

/// Does this Int term print as a numeral? (Used to admit `//` with literal
/// divisors only.)
fn const_int_term(t: &ZInt) -> Option<i64> {
    format!("{t}").parse::<i64>().ok()
}

// ---------------------------------------------------------------------------
// Loop analysis helpers
// ---------------------------------------------------------------------------

fn collect_mutated(stmts: &[Stmt]) -> Vec<String> {
    let mut out = Vec::new();
    fn go(stmts: &[Stmt], out: &mut Vec<String>) {
        for s in stmts {
            match s {
                Stmt::Assign { target, .. } => {
                    if !out.contains(target) {
                        out.push(target.clone());
                    }
                }
                Stmt::IndexAssign { obj, .. } => {
                    if let Expr::Name { name, .. } = obj {
                        if !out.contains(name) {
                            out.push(name.clone());
                        }
                    }
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms {
                        go(&arm.body, out);
                    }
                    if let Some(b) = else_body {
                        go(b, out);
                    }
                }
                Stmt::While { body, .. } => go(body, out),
                _ => {}
            }
        }
    }
    go(stmts, &mut out);
    out
}

/// `(var, bound_expr)` when the loop is `while v < bound: ...; v = v + 1`
/// with `v` assigned exactly once in the body (the increment, last).
fn detect_counting(cond: &Expr, body: &[Stmt]) -> Option<(String, Expr)> {
    let Expr::Binary { op: BinOp::Lt, left, right, .. } = cond else {
        return None;
    };
    let Expr::Name { name: v, .. } = left.as_ref() else {
        return None;
    };
    let last = body.last()?;
    let Stmt::Assign { target, value, .. } = last else {
        return None;
    };
    if target != v {
        return None;
    }
    let Expr::Binary { op: BinOp::Add, left: l2, right: r2, .. } = value else {
        return None;
    };
    let Expr::Name { name: v2, .. } = l2.as_ref() else {
        return None;
    };
    if v2 != v {
        return None;
    }
    let Expr::Int { value: 1, .. } = r2.as_ref() else {
        return None;
    };
    // No other assignment to v anywhere in the body.
    let mut assigns: Vec<String> = Vec::new();
    collect_assign_targets(body, &mut assigns);
    if assigns.iter().filter(|n| *n == v).count() != 1 {
        return None;
    }
    Some((v.clone(), (**right).clone()))
}

fn collect_assign_targets(stmts: &[Stmt], out: &mut Vec<String>) {
    for s in stmts {
        match s {
            Stmt::Assign { target, .. } => out.push(target.clone()),
            Stmt::IndexAssign { obj, .. } => {
                if let Expr::Name { name, .. } = obj {
                    out.push(name.clone());
                }
            }
            Stmt::If { arms, else_body, .. } => {
                for arm in arms {
                    collect_assign_targets(&arm.body, out);
                }
                if let Some(b) = else_body {
                    collect_assign_targets(b, out);
                }
            }
            Stmt::While { body, .. } => collect_assign_targets(body, out),
            _ => {}
        }
    }
}

/// Does the body append to `name` via `name = <list> + [ ... ]`?
fn appends_in_body(stmts: &[Stmt], name: &str) -> bool {
    for s in stmts {
        let found = match s {
            Stmt::Assign { target, value, .. } if target == name => matches!(
                value,
                Expr::Binary { op: BinOp::Add, .. }
                    if matches!(value, Expr::Binary{ right, .. }
                        if matches!(right.as_ref(), Expr::List { .. }))
            ),
            Stmt::If { arms, else_body, .. } => {
                if arms
                    .iter()
                    .any(|arm| appends_in_body(&arm.body, name))
                    || else_body
                        .as_ref()
                        .map(|b| appends_in_body(b, name))
                        .unwrap_or(false)
                {
                    return true;
                }
                false
            }
            Stmt::While { body, .. } => appends_in_body(body, name),
            _ => false,
        };
        if found {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Fragment-wide helpers
// ---------------------------------------------------------------------------

const UNROLL_CAP: i64 = 64;
const STEP_CAP: u32 = 4096;
const FORK_CAP: u32 = 64;
/// Fixed binder symbol used to build canonical summand keys.
const SUM_BINDER: &str = "sum-binder";

/// A term named exactly `name` (no counter): parameters use these so all
/// sessions of one discharge share entry constants.
fn named_term<'c>(ctx: &'c Context, name: &str, sort: Sort) -> Term<'c> {
    let sym = z3::Symbol::String(name.to_string());
    match sort {
        Sort::Int => Term::Int(ZInt::new_const(ctx, sym)),
        Sort::Real => Term::Real(ZReal::new_const(ctx, sym)),
        Sort::Bool => Term::Bool(ZBool::new_const(ctx, sym)),
        Sort::NumList => Term::NumList {
            len: ZInt::new_const(ctx, z3::Symbol::String(format!("{name}.len"))),
            elems: z3::ast::Array::new_const(
                ctx,
                z3::Symbol::String(format!("{name}.elems")),
                &z3::Sort::int(ctx),
                &z3::Sort::real(ctx),
            ),
        },
        Sort::MatList => Term::MatList {
            len: ZInt::new_const(ctx, z3::Symbol::String(format!("{name}.len"))),
            rows: z3::ast::Array::new_const(
                ctx,
                z3::Symbol::String(format!("{name}.rows")),
                &z3::Sort::int(ctx),
                &z3::Sort::array(ctx, &z3::Sort::int(ctx), &z3::Sort::real(ctx)),
            ),
            row_len: Rc::new(z3::FuncDecl::new(
                ctx,
                format!("{name}.rowlen"),
                &[&z3::Sort::int(ctx)],
                &z3::Sort::int(ctx),
            )),
        },
    }
}

impl<'c> Session<'c> {
    /// `[elem] * n` (and `n * [elem]`): length `n`, every element `elem`.
    fn list_repeat(&mut self, l: &Term<'c>, r: &Term<'c>) -> TResult<Option<Term<'c>>> {
        let (list, count) = match (l, r) {
            (t @ Term::NumList { .. }, n) => (t, n),
            (n, t @ Term::NumList { .. }) => (t, n),
            _ => return Ok(None),
        };
        let n = match count {
            Term::Int(i) => i.clone(),
            _ => return Ok(None),
        };
        match list {
            Term::NumList { len, elems } => {
                if const_int_term(len) == Some(1) {
                    let fill = elems.select(&int_const(self.ctx, 0));
                    Ok(Some(Term::NumList {
                        len: n,
                        elems: z3::ast::Array::const_array(
                            self.ctx,
                            &z3::Sort::int(self.ctx),
                            &fill,
                        ),
                    }))
                } else {
                    // Length is exact; contents of a multi-element repeat
                    // come out fresh.
                    let len_i = len.clone();
                    Ok(Some(Term::NumList {
                        len: ZInt::mul(self.ctx, &[&len_i, &n]),
                        elems: fresh_elems(self.ctx, &mut self.fresh),
                    }))
                }
            }
            _ => Ok(None),
        }
    }

    /// Exact concatenation when the right length is a known literal: the
    /// result is `l` with `r[0..L]` stored at positions `l.len + k`, which
    /// touches no index below `l.len`.
    fn concat_elems(
        &mut self,
        ll: &ZInt<'c>,
        le: &z3::ast::Array<'c>,
        rl: &ZInt<'c>,
        re: &z3::ast::Array<'c>,
    ) -> TResult<z3::ast::Array<'c>> {
        match const_int_term(rl) {
            Some(cap) if (0..=512).contains(&cap) => {
                let mut elems = le.clone();
                for k in 0..cap {
                    let ki = int_const(self.ctx, k);
                    let pos = ZInt::add(self.ctx, &[ll, &ki]);
                    let val = re.select(&ki);
                    elems = elems.store(&pos, &val);
                }
                Ok(elems)
            }
            _ => Ok(fresh_elems(self.ctx, &mut self.fresh)),
        }
    }
}

/// Free names in an expression (binders of forall/sum/maxof excluded).
fn free_names_in(e: &Expr) -> Vec<String> {
    fn go(e: &Expr, bound: &[String], out: &mut Vec<String>) {
        match e {
            Expr::Name { name, .. } => {
                if !bound.contains(name) && !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Expr::Old { name, .. } => {
                if !out.contains(name) {
                    out.push(name.clone());
                }
            }
            Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::None_ { .. }
            | Expr::Str { .. } => {}
            Expr::List { items, .. } => items.iter().for_each(|i| go(i, bound, out)),
            Expr::ListComp { expr, iter, cond, .. } => {
                go(expr, bound, out);
                go(iter, bound, out);
                if let Some(c) = cond {
                    go(c, bound, out);
                }
            }
            Expr::Unary { expr, .. } => go(expr, bound, out),
            Expr::Binary { left, right, .. } => {
                go(left, bound, out);
                go(right, bound, out);
            }
            Expr::Call { args, .. } => args.iter().for_each(|a| go(a, bound, out)),
            Expr::Index { obj, index, .. } => {
                go(obj, bound, out);
                go(index, bound, out);
            }
            Expr::Forall { var, lo, hi, body, .. }
            | Expr::Sum { var, lo, hi, body, .. }
            | Expr::MaxOf { var, lo, hi, body, .. } => {
                go(lo, bound, out);
                go(hi, bound, out);
                let mut bound2 = bound.to_vec();
                bound2.push(var.clone());
                go(body, &bound2, out);
            }
        }
    }
    let mut out = Vec::new();
    go(e, &[], &mut out);
    out
}

/// Conjunction of a path slice (empty slice is `true`).
fn conj_from<'a>(path: &[ZBool<'a>], ctx: &'a Context) -> ZBool<'a> {
    let mut acc = ZBool::from_bool(ctx, true);
    for c in path {
        acc = ZBool::and(ctx, &[&acc, c]);
    }
    acc
}

/// `(acc, g)` when the body is exactly `acc = acc + g(v); v = v + 1` with
/// `g` not touching `acc`.
fn detect_accumulator<'a>(body: &'a [Stmt], v: &str) -> Option<(String, &'a Expr)> {
    if body.len() != 2 {
        return None;
    }
    let (first, second) = (&body[0], &body[1]);
    let Stmt::Assign { target: acc, value, .. } = first else {
        return None;
    };
    let Stmt::Assign { target, .. } = second else {
        return None;
    };
    if target != v || acc == v {
        return None;
    }
    let Expr::Binary { op: BinOp::Add, left, right, .. } = value else {
        return None;
    };
    let Expr::Name { name: acc2, .. } = left.as_ref() else {
        return None;
    };
    if acc2 != acc {
        return None;
    }
    if free_names_in(right).iter().any(|n| n == acc) {
        return None;
    }
    Some((acc.clone(), right))
}

/// G1: conditional count loop `while v < b: if c: acc = acc + 1; v = v + 1`
/// (the desugaring of `len([x for x in xs if c])`). Returns the accumulator
/// name and the filter condition.
fn detect_conditional_accumulator<'a>(body: &'a [Stmt], v: &str) -> Option<(String, &'a Expr)> {
    if body.len() != 2 {
        return None;
    }
    let Stmt::If { arms, else_body: None, .. } = &body[0] else {
        return None;
    };
    if arms.len() != 1 || arms[0].body.len() != 1 {
        return None;
    }
    let Stmt::Assign { target: acc, value, .. } = &arms[0].body[0] else {
        return None;
    };
    let Expr::Binary { op: BinOp::Add, left, right, .. } = value else {
        return None;
    };
    let Expr::Name { name: acc2, .. } = left.as_ref() else {
        return None;
    };
    if acc2 != acc || !matches!(right.as_ref(), Expr::Int { value: 1, .. }) {
        return None;
    }
    let Stmt::Assign { target: v2, .. } = &body[1] else {
        return None;
    };
    if v2 != v || acc == v {
        return None;
    }
    Some((acc.clone(), &arms[0].cond))
}

// ---------------------------------------------------------------------------
// Discharge
// ---------------------------------------------------------------------------

fn make_solver<'c>(ctx: &'c Context) -> Solver<'c> {
    let mut params = z3::Params::new(ctx);
    params.set_u32("timeout", 2000);
    let solver = Solver::new(ctx);
    solver.set_params(&params);
    solver
}

/// Model point over the entry variables, phrased as a hint. List contents
/// are summarized by length only: a counterexample over havocked arrays is
/// not an executable witness and is never presented as one.
fn cex_string(model: &z3::Model, entry: &HashMap<String, Term>) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (name, t) in entry {
        match t {
            Term::Int(i) => {
                if let Some(v) = model.eval(i, true) {
                    parts.push(format!("{name} = {v}"));
                }
            }
            Term::Real(r) => {
                if let Some(v) = model.eval(r, true) {
                    parts.push(format!("{name} = {v}"));
                }
            }
            Term::Bool(b) => {
                if let Some(v) = model.eval(b, true) {
                    parts.push(format!("{name} = {v}"));
                }
            }
            Term::NumList { len, .. } | Term::MatList { len, .. } => {
                if let Some(v) = model.eval(len, true) {
                    parts.push(format!("{name}.len = {v}"));
                }
            }
        }
    }
    if parts.is_empty() {
        "(no model points)".to_string()
    } else {
        parts.join(", ")
    }
}

/// Discharge one ensures clause for one argument assignment. The session
/// walks the body once per clause; each exit state becomes a proof path.
/// Translated requires clauses are assumed (modular semantics: the callee
/// may assume its own preconditions).
fn discharge_ensures_clause<'c>(
    ctx: &'c Context,
    func: &FunctionDef,
    session: &mut Session<'c>,
    entry: &HashMap<String, Term<'c>>,
    assumes: &[ZBool<'c>],
    clause: &Expr,
) -> DischargeStatus {
    session.state = entry.clone();
    session.binders.clear();
    session.exits.clear();
    session.terminated = false;
    session.sums.clear();
    session.forks = 0;
    session.steps = 0;
    let facts_base = session.facts.len();
    if let Err(e) = session.exec_block(&func.body) {
        session.facts.truncate(facts_base);
        return DischargeStatus::Unsupported { reason: e.0 };
    }
    let exits = std::mem::take(&mut session.exits);
    if exits.is_empty() {
        session.facts.truncate(facts_base);
        return DischargeStatus::Checked {
            reason: "no return statement reachable in the fragment; runtime-checked".into(),
        };
    }
    let mut bad: Option<DischargeStatus> = None;
    let mut verified = true;
    for exit in &exits {
        let saved = session.state.clone();
        session.state = exit.state.clone();
        if let Some(t) = &exit.result {
            session.state.insert("result".to_string(), t.clone());
        }
        let goal = session.translate(clause).and_then(|t| to_bool(&t));
        session.state = saved;
        let goal = match goal {
            Ok(b) => b,
            Err(e) => {
                verified = false;
                bad.get_or_insert(DischargeStatus::Unsupported { reason: e.0 });
                continue;
            }
        };
        let solver = make_solver(ctx);
        for b in assumes {
            solver.assert(b);
        }
        for f in &session.facts {
            solver.assert(f);
        }
        solver.assert(&exit.cond);
        solver.assert(&goal.not());
        match solver.check() {
            SatResult::Unsat => {}
            SatResult::Sat => {
                verified = false;
                let reason = solver
                    .get_model()
                    .map(|m| cex_string(&m, entry))
                    .unwrap_or_else(|| "counterexample".to_string());
                bad.get_or_insert(DischargeStatus::Checked {
                    reason: format!("counterexample (a solver hint, not a run): {reason}"),
                });
            }
            SatResult::Unknown => {
                verified = false;
                bad.get_or_insert(DischargeStatus::Checked {
                    reason: "solver returned unknown within the time budget".into(),
                });
            }
        }
    }
    session.facts.truncate(facts_base);
    if verified {
        DischargeStatus::Verified
    } else {
        bad.unwrap()
    }
}

/// Translate every requires clause in an entry session; the Ok bools are
/// both the caller-obligation checks and the callee-side assumptions.
/// Constructs the runtime rejects in a `requires` clause: `old(...)` and
/// `result` are ensures-only. The checker must not translate them as if
/// they were valid, or a clause that errors at runtime could be labeled
/// VERIFIED and elided.
fn requires_forbidden_use(e: &Expr) -> Option<String> {
    match e {
        Expr::Old { name, .. } => Some(format!(
            "old({name}) is only available in ensures clauses"
        )),
        Expr::Name { name, .. } if name == "result" => Some(
            "'result' names the return value and is only available in ensures clauses".into(),
        ),
        Expr::Unary { expr, .. } => requires_forbidden_use(expr),
        Expr::Binary { left, right, .. } => {
            requires_forbidden_use(left).or_else(|| requires_forbidden_use(right))
        }
        Expr::Call { args, .. } => args.iter().find_map(requires_forbidden_use),
        Expr::Index { obj, index, .. } => {
            requires_forbidden_use(obj).or_else(|| requires_forbidden_use(index))
        }
        Expr::List { items, .. } => items.iter().find_map(requires_forbidden_use),
        Expr::Forall { lo, hi, body, .. }
        | Expr::Sum { lo, hi, body, .. }
        | Expr::MaxOf { lo, hi, body, .. } => requires_forbidden_use(lo)
            .or_else(|| requires_forbidden_use(hi))
            .or_else(|| requires_forbidden_use(body)),
        Expr::ListComp {
            expr, iter, cond, ..
        } => requires_forbidden_use(expr)
            .or_else(|| requires_forbidden_use(iter))
            .or_else(|| cond.as_deref().and_then(requires_forbidden_use)),
        _ => None,
    }
}

fn translate_requires<'c>(
    session: &mut Session<'c>,
    func: &FunctionDef,
) -> Vec<(usize, Result<ZBool<'c>, String>)> {
    let mut out = Vec::new();
    for (k, c) in func
        .contracts
        .iter()
        .filter(|c| c.kind == ClauseKind::Requires)
        .enumerate()
    {
        let r = match requires_forbidden_use(&c.expr) {
            Some(reason) => Err(reason),
            None => session
                .translate(&c.expr)
                .and_then(|t| to_bool(&t))
                .map_err(|e| e.0),
        };
        out.push((k + 1, r));
    }
    out
}

/// One call site: requires entailment and bounded ensures discharge under
/// the caller's argument terms.
fn check_call_site<'c>(
    ctx: &'c Context,
    callee: &FunctionDef,
    args: &[Term<'c>],
    arg_facts: &[ZBool<'c>],
) -> (Vec<(usize, DischargeStatus)>, Vec<(usize, DischargeStatus)>) {
    if args.len() != callee.params.len() {
        let st = DischargeStatus::Unsupported {
            reason: "arity mismatch".into(),
        };
        let n_req = callee
            .contracts
            .iter()
            .filter(|c| c.kind == ClauseKind::Requires)
            .count();
        let n_ens = callee
            .contracts
            .iter()
            .filter(|c| c.kind == ClauseKind::Ensures)
            .count();
        return (
            (1..=n_req).map(|k| (k, st.clone())).collect(),
            (1..=n_ens).map(|k| (k, st.clone())).collect(),
        );
    }
    let mut entry: HashMap<String, Term<'c>> = HashMap::new();
    for (p, t) in callee.params.iter().zip(args.iter()) {
        entry.insert(p.clone(), t.clone());
    }
    let sorts = infer_sorts(callee);
    let mut session = Session::from_entry(ctx, entry.clone(), sorts);

    let mut requires: Vec<(usize, DischargeStatus)> = Vec::new();
    let mut ok_requires: Vec<ZBool<'c>> = Vec::new();
    for (k, r) in translate_requires(&mut session, callee) {
        match r {
            Err(reason) => requires.push((k, DischargeStatus::Unsupported { reason })),
            Ok(b) => {
                let solver = make_solver(ctx);
                for f in arg_facts {
                    solver.assert(f);
                }
                solver.assert(&b.not());
                let st = match solver.check() {
                    SatResult::Unsat => DischargeStatus::Verified,
                    SatResult::Sat => {
                        let reason = solver
                            .get_model()
                            .map(|m| cex_string(&m, &entry))
                            .unwrap_or_else(|| "counterexample".to_string());
                        DischargeStatus::Checked {
                            reason: format!("counterexample (a solver hint, not a run): {reason}"),
                        }
                    }
                    SatResult::Unknown => DischargeStatus::Checked {
                        reason: "solver returned unknown within the time budget".into(),
                    },
                };
                if st == DischargeStatus::Verified {
                    ok_requires.push(b);
                }
                requires.push((k, st));
            }
        }
    }

    let mut assumes = ok_requires;
    assumes.extend(arg_facts.iter().cloned());
    let mut ensures: Vec<(usize, DischargeStatus)> = Vec::new();
    for (k, c) in callee
        .contracts
        .iter()
        .filter(|c| c.kind == ClauseKind::Ensures)
        .enumerate()
    {
        let st = discharge_ensures_clause(ctx, callee, &mut session, &entry, &assumes, &c.expr);
        ensures.push((k + 1, st));
    }
    (requires, ensures)
}

// ---------------------------------------------------------------------------
// Call-site collection and module state
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum CallContext {
    Module,
    Fn(String),
}

struct CallSite {
    callee: String,
    args: Vec<Expr>,
    context: CallContext,
    span: helix_core::span::Span,
}

fn collect_call_sites(program: &Program, defined: &HashSet<String>) -> Vec<CallSite> {
    fn walk_expr(e: &Expr, context: &CallContext, out: &mut Vec<CallSite>, defined: &HashSet<String>) {
        match e {
            Expr::Call { name, args, span, .. } => {
                if defined.contains(name) {
                    out.push(CallSite {
                        callee: name.clone(),
                        args: args.clone(),
                        context: context.clone(),
                        span: *span,
                    });
                }
                for a in args {
                    walk_expr(a, context, out, defined);
                }
            }
            Expr::List { items, .. } => items.iter().for_each(|i| walk_expr(i, context, out, defined)),
            Expr::ListComp { expr, iter, cond, .. } => {
                walk_expr(expr, context, out, defined);
                walk_expr(iter, context, out, defined);
                if let Some(c) = cond {
                    walk_expr(c, context, out, defined);
                }
            }
            Expr::Unary { expr, .. } => walk_expr(expr, context, out, defined),
            Expr::Binary { left, right, .. } => {
                walk_expr(left, context, out, defined);
                walk_expr(right, context, out, defined);
            }
            Expr::Index { obj, index, .. } => {
                walk_expr(obj, context, out, defined);
                walk_expr(index, context, out, defined);
            }
            Expr::Forall { lo, hi, body, .. }
            | Expr::Sum { lo, hi, body, .. }
            | Expr::MaxOf { lo, hi, body, .. } => {
                walk_expr(lo, context, out, defined);
                walk_expr(hi, context, out, defined);
                walk_expr(body, context, out, defined);
            }
            _ => {}
        }
    }

    fn walk_stmts(stmts: &[Stmt], context: &CallContext, out: &mut Vec<CallSite>, defined: &HashSet<String>) {
        for s in stmts {
            match s {
                Stmt::Expr { expr } => walk_expr(expr, context, out, defined),
                Stmt::Assign { value, .. } => walk_expr(value, context, out, defined),
                Stmt::IndexAssign { obj, index, value, .. } => {
                    walk_expr(obj, context, out, defined);
                    walk_expr(index, context, out, defined);
                    walk_expr(value, context, out, defined);
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms {
                        walk_expr(&arm.cond, context, out, defined);
                        walk_stmts(&arm.body, context, out, defined);
                    }
                    if let Some(b) = else_body {
                        walk_stmts(b, context, out, defined);
                    }
                }
                Stmt::While { cond, body, .. } => {
                    walk_expr(cond, context, out, defined);
                    walk_stmts(body, context, out, defined);
                }
                Stmt::Def { func, .. } => {
                    walk_stmts(&func.body, &CallContext::Fn(func.name.clone()), out, defined)
                }
                Stmt::Return { value: Some(e), .. } => walk_expr(e, context, out, defined),
                _ => {}
            }
        }
    }

    let mut out = Vec::new();
    walk_stmts(&program.items, &CallContext::Module, &mut out, defined);
    out
}

/// Top-level literal state: names assigned values the fragment translates
/// exactly (literals, list literals, list literals of rows). Anything else
/// drops the name so call sites over it are honest about what is known.
fn build_module_state<'c>(
    ctx: &'c Context,
    program: &Program,
) -> (HashMap<String, Term<'c>>, Vec<ZBool<'c>>) {
    let mut s = Session::from_entry(ctx, HashMap::new(), HashMap::new());
    for item in &program.items {
        if let Stmt::Assign { target, value, .. } = item {
            match s.translate(value) {
                Ok(t) => {
                    s.entry.insert(target.clone(), t.clone());
                    s.state.insert(target.clone(), t);
                }
                Err(_) => {
                    s.entry.remove(target);
                    s.state.remove(target);
                }
            }
        }
    }
    (s.state, s.facts)
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Check every function and every call site in a module.
pub fn check_program(program: &Program, src: &str) -> CheckReport {
    let cfg = Config::new();
    let ctx = Context::new(&cfg);
    let smap = SourceMap::new(src);

    let funcs: Vec<&FunctionDef> = program
        .items
        .iter()
        .filter_map(|s| match s {
            Stmt::Def { func, .. } => Some(func),
            _ => None,
        })
        .collect();

    struct FnAnalysis<'c> {
        func: &'c FunctionDef,
        ensures: Vec<(usize, DischargeStatus)>,
        requires_sat: Option<bool>,
        sorts: HashMap<String, Sort>,
        req_totality: Vec<Totality>,
        ens_totality: Vec<Totality>,
    }

    let defined: HashSet<String> = funcs.iter().map(|f| f.name.clone()).collect();
    let sites = collect_call_sites(program, &defined);
    let float_lists = module_float_lists(program);

    let mut analyses: Vec<FnAnalysis> = Vec::new();
    for func in &funcs {
        let sorts = infer_sorts(func);
        let float_params = float_list_params(func, &sites, &float_lists);
        let mut session = Session::new(&ctx, &func.params, &[], &sorts);
        let requires = translate_requires(&mut session, func);
        let entry_map = session.entry.clone();

        // Totality of each requires clause: evaluated at entry, assuming the
        // earlier requires clauses (checked in source order).
        let req_clauses: Vec<&helix_core::ast::ContractClause> = func
            .contracts
            .iter()
            .filter(|c| c.kind == ClauseKind::Requires)
            .collect();
        let mut req_totality = Vec::new();
        {
            let mut assumes: Vec<ZBool> = Vec::new();
            for (k, c) in req_clauses.iter().enumerate() {
                let tot = check_requires_totality(
                    &ctx,
                    c,
                    &assumes,
                    &entry_map,
                    &sorts,
                    &float_params,
                );
                req_totality.push(tot);
                if let Some(Ok(b)) = requires.get(k).map(|(_, r)| r.as_ref()) {
                    assumes.push(b.clone());
                }
            }
        }

        let requires_sat: Option<bool> = {
            let all: Option<Vec<ZBool>> = requires
                .iter()
                .map(|(_, r)| r.as_ref().ok().cloned())
                .collect();
            match all {
                Some(bs) if !bs.is_empty() => {
                    let solver = make_solver(&ctx);
                    for b in &bs {
                        solver.assert(b);
                    }
                    match solver.check() {
                        SatResult::Unsat => Some(false),
                        SatResult::Sat => Some(true),
                        SatResult::Unknown => None,
                    }
                }
                _ => None,
            }
        };

        let assumes: Vec<ZBool> = requires
            .iter()
            .filter_map(|(_, r)| r.as_ref().ok().cloned())
            .collect();
        let mut ensures = Vec::new();
        let mut ens_totality = Vec::new();
        for (k, c) in func
            .contracts
            .iter()
            .filter(|c| c.kind == ClauseKind::Ensures)
            .enumerate()
        {
            let st = discharge_ensures_clause(&ctx, func, &mut session, &entry_map, &assumes, &c.expr);
            ensures.push((k + 1, st));
            let tot = check_ensures_totality(
                &ctx,
                func,
                c,
                &assumes,
                &entry_map,
                &sorts,
                &float_params,
            );
            ens_totality.push(tot);
        }

        analyses.push(FnAnalysis {
            func,
            ensures,
            requires_sat,
            sorts,
            req_totality,
            ens_totality,
        });
    }

    // Call sites.
    let (module_state, module_facts) = build_module_state(&ctx, program);
    let fn_by_name: HashMap<&str, &FunctionDef> = funcs
        .iter()
        .map(|f| (f.name.as_str(), *f))
        .collect();

    let mut call_reports: Vec<CallSiteReport> = Vec::new();
    for site in &sites {
        let callee = match fn_by_name.get(site.callee.as_str()) {
            Some(f) => *f,
            None => continue,
        };
        let unsupported_site = |reason: String| CallSiteReport {
            callee: site.callee.clone(),
            line: smap.line_col(site.span.start).0,
            requires: (1..=callee
                .contracts
                .iter()
                .filter(|c| c.kind == ClauseKind::Requires)
                .count())
            .map(|k| (k, DischargeStatus::Unsupported { reason: reason.clone() }))
            .collect(),
            ensures: (1..=callee
                .contracts
                .iter()
                .filter(|c| c.kind == ClauseKind::Ensures)
                .count())
            .map(|k| (k, DischargeStatus::Unsupported { reason: reason.clone() }))
            .collect(),
        };
        let (args, facts): (Vec<Term>, Vec<ZBool>) = match &site.context {
            CallContext::Module => {
                let mut s = Session::from_entry(&ctx, module_state.clone(), HashMap::new());
                let mut args = Vec::new();
                let mut failed: Option<Unsup> = None;
                for a in &site.args {
                    match s.translate(a) {
                        Ok(t) => args.push(t),
                        Err(e) => {
                            failed = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = failed {
                    call_reports.push(unsupported_site(e.0));
                    continue;
                }
                let mut facts = s.facts.clone();
                facts.extend(module_facts.iter().cloned());
                (args, facts)
            }
            CallContext::Fn(name) => {
                let caller = match fn_by_name.get(name.as_str()) {
                    Some(f) => *f,
                    None => {
                        call_reports.push(unsupported_site(format!(
                            "call site is inside '{name}', which is not defined in this module"
                        )));
                        continue;
                    }
                };
                let caller_sorts = infer_sorts(caller);
                let mut s = Session::new(&ctx, &caller.params, &[], &caller_sorts);
                let mut args = Vec::new();
                let mut failed: Option<Unsup> = None;
                for a in &site.args {
                    match s.translate(a) {
                        Ok(t) => args.push(t),
                        Err(e) => {
                            failed = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = failed {
                    call_reports.push(unsupported_site(e.0));
                    continue;
                }
                (args, s.facts.clone())
            }
        };
        if args.len() != site.args.len() {
            call_reports.push(unsupported_site(
                "argument count does not match the call".into(),
            ));
            continue;
        }
        let (req, ens) = check_call_site(&ctx, callee, &args, &facts);
        call_reports.push(CallSiteReport {
            callee: site.callee.clone(),
            line: smap.line_col(site.span.start).0,
            requires: req,
            ensures: ens,
        });
    }

    // Aggregate requires clauses from their call-site verdicts.
    let mut functions: Vec<FnReport> = Vec::new();
    let mut summary = Summary::default();
    for a in &analyses {
        let req_clauses: Vec<&helix_core::ast::ContractClause> = a
            .func
            .contracts
            .iter()
            .filter(|c| c.kind == ClauseKind::Requires)
            .collect();
        let mut clauses: Vec<ClauseReport> = Vec::new();
        for (idx, c) in req_clauses.iter().enumerate() {
            let ordinal = idx + 1;
            let verdicts: Vec<&DischargeStatus> = call_reports
                .iter()
                .filter(|cs| cs.callee == a.func.name)
                .flat_map(|cs| cs.requires.iter())
                .filter(|(kk, _)| *kk == ordinal)
                .map(|(_, s)| s)
                .collect();
            let status = if verdicts.is_empty() {
                DischargeStatus::Checked {
                    reason: "no call sites in module; runtime-checked".into(),
                }
            } else if let Some(s) = verdicts
                .iter()
                .find(|s| matches!(s, DischargeStatus::Unsupported { .. }))
            {
                (*s).clone()
            } else if let Some(s) = verdicts
                .iter()
                .find(|s| matches!(s, DischargeStatus::Checked { .. }))
            {
                (*s).clone()
            } else {
                DischargeStatus::Verified
            };
            summary.count(&status);
            let span = c.expr_span;
            let totality = a
                .req_totality
                .get(idx)
                .cloned()
                .unwrap_or(Totality::NotTotal {
                    reason: "totality not checked".into(),
                });
            let elidable = matches!(status, DischargeStatus::Verified) && totality.is_total();
            clauses.push(ClauseReport {
                clause: ClauseKind::Requires,
                ordinal,
                expr_text: src[span.start..span.end].to_string(),
                status,
                totality,
                elidable,
            });
        }
        for (k, c) in a
            .func
            .contracts
            .iter()
            .filter(|c| c.kind == ClauseKind::Ensures)
            .enumerate()
        {
            let status = a.ensures[k].1.clone();
            summary.count(&status);
            let span = c.expr_span;
            let totality = a
                .ens_totality
                .get(k)
                .cloned()
                .unwrap_or(Totality::NotTotal {
                    reason: "totality not checked".into(),
                });
            let elidable = matches!(status, DischargeStatus::Verified) && totality.is_total();
            clauses.push(ClauseReport {
                clause: ClauseKind::Ensures,
                ordinal: k + 1,
                expr_text: src[span.start..span.end].to_string(),
                status,
                totality,
                elidable,
            });
        }
        functions.push(FnReport {
            name: a.func.name.clone(),
            clauses,
            requires_satisfiable: a.requires_sat,
        });
    }

    CheckReport {
        functions,
        call_sites: call_reports,
        summary,
    }
}

/// Whole-module verification summary (T2): functions, clauses, rungs,
/// elided checks, and coverage percentages for one file.
#[derive(Clone, Debug, Default)]
pub struct ModuleSummary {
    pub functions: usize,
    pub functions_with_contracts: usize,
    pub clauses: usize,
    pub verified: usize,
    pub elided: usize,
    pub checked: usize,
    pub unsupported: usize,
    pub bounds_total: usize,
    pub bounds_discharged: usize,
}

impl ModuleSummary {
    /// Fraction of clauses with a proof (VERIFIED / total), in percent.
    pub fn coverage_pct(&self) -> Option<f64> {
        if self.clauses == 0 {
            None
        } else {
            Some(100.0 * self.verified as f64 / self.clauses as f64)
        }
    }

    /// Fraction of clauses whose runtime check was compiled out, in percent.
    pub fn elision_pct(&self) -> Option<f64> {
        if self.clauses == 0 {
            None
        } else {
            Some(100.0 * self.elided as f64 / self.clauses as f64)
        }
    }

    pub fn render(&self, file: &str, report: &CheckReport, plan: &VerifiedClauses) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "Helix verification report — {file}");
        let _ = writeln!(
            out,
            "  functions: {} ({} with contracts, {} unchecked)",
            self.functions,
            self.functions_with_contracts,
            self.functions - self.functions_with_contracts
        );
        let _ = writeln!(
            out,
            "  clauses: {} — {} VERIFIED ({} elided at runtime), {} CHECKED, {} UNSUPPORTED",
            self.clauses, self.verified, self.elided, self.checked, self.unsupported
        );
        let _ = writeln!(
            out,
            "  bounds: {} of {} index sites discharged (native guard elided)",
            self.bounds_discharged, self.bounds_total
        );
        match (self.coverage_pct(), self.elision_pct()) {
            (Some(cov), Some(eli)) => {
                let _ = writeln!(
                    out,
                    "  coverage: {:.0}% of clauses proven ({}/{}); {:.0}% elided at runtime ({}/{})",
                    cov, self.verified, self.clauses, eli, self.elided, self.clauses
                );
            }
            _ => {
                let _ = writeln!(out, "  coverage: no contracts (unchecked)");
            }
        }
        let statuses = function_statuses(report, plan);
        let mut names: Vec<&String> = statuses.keys().collect();
        names.sort();
        if !names.is_empty() {
            let _ = writeln!(out, "  per function:");
            for n in names {
                let _ = writeln!(out, "    {}  {}", n, statuses[n]);
            }
        }
        out
    }
}

/// Build the whole-module summary from the discharge report, the elision
/// plan, and the bounds report.
pub fn module_summary(
    report: &CheckReport,
    plan: &VerifiedClauses,
    bounds: &BoundsReport,
) -> ModuleSummary {
    let mut s = ModuleSummary {
        functions: report.functions.len(),
        bounds_total: bounds.total(),
        bounds_discharged: bounds.discharged(),
        ..ModuleSummary::default()
    };
    for f in &report.functions {
        if !f.clauses.is_empty() {
            s.functions_with_contracts += 1;
        }
        for c in &f.clauses {
            s.clauses += 1;
            match c.status {
                DischargeStatus::Verified => s.verified += 1,
                DischargeStatus::Checked { .. } => s.checked += 1,
                DischargeStatus::Unsupported { .. } => s.unsupported += 1,
            }
            if plan.is_verified(&f.name, c.clause, c.ordinal) {
                s.elided += 1;
            }
        }
    }
    s
}

/// Per-function verification identity for tool output (V3): the clause
/// counts and the plain-language label shown in `helix dis`, error notes,
/// and bench headers.
#[derive(Clone, Debug)]
pub struct FnStatus {
    pub name: String,
    pub verified: usize,
    pub elided: usize,
    pub checked: usize,
    pub unsupported: usize,
    pub total: usize,
}

impl FnStatus {
    /// Plain label: `unchecked (no contracts)`, `VERIFIED 2/2 (elided)`,
    /// `1/2 VERIFIED (1 elided), 1 kept at runtime`, ...
    pub fn label(&self) -> String {
        if self.total == 0 {
            return "unchecked (no contracts)".to_string();
        }
        if self.verified == self.total && self.elided == self.total {
            return format!("VERIFIED {}/{} (elided)", self.verified, self.total);
        }
        if self.verified == 0 {
            let mut parts = Vec::new();
            if self.checked > 0 {
                parts.push(format!("{} CHECKED", self.checked));
            }
            if self.unsupported > 0 {
                parts.push(format!("{} UNSUPPORTED", self.unsupported));
            }
            return format!("0/{} VERIFIED, kept at runtime ({})", self.total, parts.join(", "));
        }
        let kept = self.total - self.elided;
        format!(
            "{}/{} VERIFIED ({} elided), {} kept at runtime",
            self.verified, self.total, self.elided, kept
        )
    }
}

/// Per-function status map (function name -> label) for tool output.
pub fn function_statuses(
    report: &CheckReport,
    plan: &VerifiedClauses,
) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for f in &report.functions {
        let mut st = FnStatus {
            name: f.name.clone(),
            verified: 0,
            elided: 0,
            checked: 0,
            unsupported: 0,
            total: f.clauses.len(),
        };
        for c in &f.clauses {
            match c.status {
                DischargeStatus::Verified => st.verified += 1,
                DischargeStatus::Checked { .. } => st.checked += 1,
                DischargeStatus::Unsupported { .. } => st.unsupported += 1,
            }
            if plan.is_verified(&f.name, c.clause, c.ordinal) {
                st.elided += 1;
            }
        }
        out.insert(f.name.clone(), st.label());
    }
    out
}

/// One-line note for a runtime contract violation: the function's verified
/// identity and this clause's rung, so the error says what the compiler
/// knew about the clause that fired.
pub fn clause_note(
    report: &CheckReport,
    plan: &VerifiedClauses,
    function: &str,
    kind: ClauseKind,
    ordinal: usize,
) -> Option<String> {
    let f = report.functions.iter().find(|f| f.name == function)?;
    let statuses = function_statuses(report, plan);
    let flabel = statuses.get(function)?;
    let c = f
        .clauses
        .iter()
        .find(|c| c.clause == kind && c.ordinal == ordinal)?;
    let rung = match &c.status {
        DischargeStatus::Verified if plan.is_verified(function, kind, ordinal) => {
            "VERIFIED and elided".to_string()
        }
        DischargeStatus::Verified => "VERIFIED but not total, kept at runtime".to_string(),
        DischargeStatus::Checked { .. } => "CHECKED, kept at runtime".to_string(),
        DischargeStatus::Unsupported { .. } => "UNSUPPORTED, kept at runtime".to_string(),
    };
    Some(format!(
        "note: '{}' is {}; this clause is {}",
        function, flabel, rung
    ))
}

/// Build the elision plan from a discharge report: only clauses whose
/// verdict is VERIFIED (Z3 returned unsat for the negated obligation in
/// this same compile) may have their runtime check compiled out.
pub fn verified_clauses(report: &CheckReport) -> VerifiedClauses {
    let mut plan = VerifiedClauses::new();
    for f in &report.functions {
        for c in &f.clauses {
            if matches!(c.status, DischargeStatus::Verified) && c.elidable {
                plan.insert(&f.name, c.clause, c.ordinal);
            }
        }
    }
    plan
}

/// Honesty gate: every elision in `plan` must be backed by a VERIFIED
/// verdict in `report`, and every VERIFIED verdict must be in the plan.
/// Returns the first mismatch as an error; the CLI refuses to run a
/// program whose plan fails this gate.
pub fn assert_elision_backed(report: &CheckReport, plan: &VerifiedClauses) -> Result<(), String> {
    let mut elidable: HashSet<(String, ClauseKind, usize)> = HashSet::new();
    for f in &report.functions {
        for c in &f.clauses {
            if matches!(c.status, DischargeStatus::Verified) && c.elidable {
                elidable.insert((f.name.clone(), c.clause, c.ordinal));
            }
        }
    }
    for (name, kind, ordinal) in plan.iter() {
        if !elidable.contains(&(name.clone(), *kind, *ordinal)) {
            return Err(format!(
                "elision of {} #{} of '{}' is not backed by a VERIFIED, total verdict in this compile",
                kind.as_str(),
                ordinal,
                name
            ));
        }
    }
    for (name, kind, ordinal) in &elidable {
        if !plan.is_verified(name, *kind, *ordinal) {
            return Err(format!(
                "VERIFIED {} #{} of '{}' is missing from the elision plan",
                kind.as_str(),
                ordinal,
                name
            ));
        }
    }
    Ok(())
}

/// Compile-log rendering: the per-clause rung report plus the elision
/// summary (what the compiler did with each clause).
pub fn render_compile_log(report: &CheckReport, src: &str, plan: &VerifiedClauses) -> String {
    let mut out = report.render(src);
    let total = report.summary.verified + report.summary.checked + report.summary.unsupported;
    let kept = total - plan.len();
    let verified_kept = report.summary.verified - plan.len();
    let _ = writeln!(
        out,
        "compile: {} of {} clauses VERIFIED and elided from runtime checks (each elision backed by an unsat result in this compile); {} kept at runtime ({} checked, {} unsupported, {} verified but not total)",
        plan.len(),
        total,
        kept,
        report.summary.checked,
        report.summary.unsupported,
        verified_kept
    );
    out
}

// ---------------------------------------------------------------------------
// Totality proofs (T1): the clause's runtime evaluation cannot raise
// ---------------------------------------------------------------------------

/// Runtime type of an expression, as far as the totality check can tell.
/// `Unknown` covers values whose runtime type the SMT model does not pin
/// (list elements: a NumList is modeled as Real, but the elements may be
/// ints at runtime, so arithmetic on them carries an overflow obligation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RTy {
    Int,
    Float,
    Bool,
    List,
    Unknown,
}

/// Module-level list kinds inferred from the module's own assignments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListKind {
    FloatList,
    FloatMatrix,
}

fn is_float_expr(e: &Expr, kinds: &HashMap<String, ListKind>) -> bool {
    match e {
        Expr::Float { .. } => true,
        Expr::Binary { op, left, right, .. } => match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::FloorDiv | BinOp::Mod => {
                is_float_expr(left, kinds) || is_float_expr(right, kinds)
            }
            _ => false,
        },
        Expr::Unary { op: UnOp::Neg, expr, .. } => is_float_expr(expr, kinds),
        Expr::Call { name, .. } => matches!(name.as_str(), "exp" | "log" | "sqrt"),
        _ => false,
    }
}

fn infer_list_kind(e: &Expr, kinds: &HashMap<String, ListKind>) -> Option<ListKind> {
    match e {
        Expr::Binary { op: BinOp::Mul, left, right, .. } => {
            for side in [left.as_ref(), right.as_ref()] {
                if let Expr::List { items, .. } = side {
                    if items.len() == 1 && is_float_expr(&items[0], kinds) {
                        return Some(ListKind::FloatList);
                    }
                }
            }
            None
        }
        Expr::List { items, .. } => {
            if items.is_empty() {
                return None;
            }
            if items.iter().all(|i| is_float_expr(i, kinds)) {
                return Some(ListKind::FloatList);
            }
            if items.iter().all(|i| {
                matches!(i, Expr::Name { name, .. } if kinds.get(name) == Some(&ListKind::FloatList))
            }) {
                return Some(ListKind::FloatMatrix);
            }
            None
        }
        Expr::Binary { op: BinOp::Add, left, right, .. } => {
            let lk = match left.as_ref() {
                Expr::Name { name, .. } => kinds.get(name).copied(),
                _ => None,
            };
            let rk = match right.as_ref() {
                Expr::List { items, .. } if items.len() == 1 => match &items[0] {
                    Expr::Name { name, .. } => kinds.get(name).copied(),
                    _ => None,
                },
                _ => None,
            };
            match (lk, rk) {
                (Some(ListKind::FloatMatrix), Some(ListKind::FloatList)) => {
                    Some(ListKind::FloatMatrix)
                }
                (None, Some(ListKind::FloatList)) => Some(ListKind::FloatMatrix),
                (Some(ListKind::FloatList), Some(ListKind::FloatList)) => {
                    Some(ListKind::FloatList)
                }
                _ => None,
            }
        }
        Expr::Name { name, .. } => kinds.get(name).copied(),
        _ => None,
    }
}

/// Module-level names that hold float lists / float matrices, inferred from
/// the module's own assignments (a fixpoint over the top-level statements).
fn module_float_lists(program: &Program) -> HashMap<String, ListKind> {
    let mut kinds: HashMap<String, ListKind> = HashMap::new();
    for _ in 0..8 {
        let mut changed = false;
        for item in &program.items {
            match item {
                Stmt::Assign { target, value, .. } => {
                    let k = infer_list_kind(value, &kinds);
                    match k {
                        Some(k) => {
                            if kinds.get(target) != Some(&k) {
                                kinds.insert(target.clone(), k);
                                changed = true;
                            }
                        }
                        None => {
                            if kinds.remove(target).is_some() {
                                changed = true;
                            }
                        }
                    }
                }
                Stmt::IndexAssign { obj, value, .. } => {
                    if let Expr::Name { name, .. } = obj {
                        if kinds.get(name) == Some(&ListKind::FloatList)
                            && !is_float_expr(value, &kinds)
                        {
                            kinds.remove(name);
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    kinds
}

/// Parameters that are float lists / float matrices at every call site in
/// the module (the module is the whole program: no imports). A parameter
/// with no call sites, or with any call site whose argument is not a
/// float list, stays unknown.
fn float_list_params(
    func: &FunctionDef,
    sites: &[CallSite],
    kinds: &HashMap<String, ListKind>,
) -> HashMap<String, ListKind> {
    let mut out = HashMap::new();
    for (pi, p) in func.params.iter().enumerate() {
        let mut any = false;
        let mut kind: Option<ListKind> = None;
        let mut all = true;
        for site in sites.iter().filter(|s| s.callee == func.name) {
            any = true;
            let arg = match site.args.get(pi) {
                Some(a) => a,
                None => {
                    all = false;
                    break;
                }
            };
            let k = match site.context {
                CallContext::Module => infer_list_kind(arg, kinds),
                CallContext::Fn(_) => None,
            };
            match (kind, k) {
                (None, Some(k)) => kind = Some(k),
                (Some(a), Some(b)) if a == b => {}
                _ => {
                    all = false;
                    break;
                }
            }
        }
        if any && all {
            if let Some(k) = kind {
                out.insert(p.clone(), k);
            }
        }
    }
    out
}

fn runtime_ty(
    e: &Expr,
    sorts: &HashMap<String, Sort>,
    float_params: &HashMap<String, ListKind>,
) -> RTy {
    match e {
        Expr::Int { .. } | Expr::Bool { .. } => RTy::Int,
        Expr::Float { .. } => RTy::Float,
        Expr::Str { .. } => RTy::List,
        Expr::None_ { .. } => RTy::Unknown,
        Expr::Name { name, .. } => match sorts.get(name) {
            Some(Sort::Int) => RTy::Int,
            Some(Sort::Real) => RTy::Float,
            Some(Sort::Bool) => RTy::Bool,
            Some(Sort::NumList) | Some(Sort::MatList) => RTy::List,
            None => RTy::Unknown,
        },
        Expr::Old { name, .. } => match sorts.get(name) {
            Some(Sort::Int) => RTy::Int,
            Some(Sort::Real) => RTy::Float,
            Some(Sort::Bool) => RTy::Bool,
            Some(Sort::NumList) | Some(Sort::MatList) => RTy::List,
            None => RTy::Unknown,
        },
        Expr::List { .. } | Expr::ListComp { .. } => RTy::List,
        Expr::Unary { op, expr, .. } => match op {
            UnOp::Not => RTy::Bool,
            UnOp::Neg => runtime_ty(expr, sorts, float_params),
        },
        Expr::Binary { op, left, right, .. } => match op {
            BinOp::And
            | BinOp::Or
            | BinOp::Implies
            | BinOp::Eq
            | BinOp::Ne
            | BinOp::Lt
            | BinOp::Le
            | BinOp::Gt
            | BinOp::Ge => RTy::Bool,
            BinOp::Div => RTy::Float,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::FloorDiv | BinOp::Mod => {
                let l = runtime_ty(left, sorts, float_params);
                let r = runtime_ty(right, sorts, float_params);
                if l == RTy::Float || r == RTy::Float {
                    RTy::Float
                } else if matches!(l, RTy::Int | RTy::Bool) && matches!(r, RTy::Int | RTy::Bool) {
                    RTy::Int
                } else {
                    RTy::Unknown
                }
            }
        },
        Expr::Call { name, args, .. } => match name.as_str() {
            "len" => RTy::Int,
            "min" | "max" | "abs" => args
                .first()
                .map(|a| runtime_ty(a, sorts, float_params))
                .unwrap_or(RTy::Unknown),
            "exp" | "log" | "sqrt" => RTy::Float,
            "zeros" => RTy::List,
            _ => RTy::Unknown,
        },
        Expr::Index { obj, .. } => match obj.as_ref() {
            Expr::Name { name, .. } | Expr::Old { name, .. } => match float_params.get(name) {
                Some(ListKind::FloatList) => RTy::Float,
                Some(ListKind::FloatMatrix) => RTy::List,
                None => RTy::Unknown,
            },
            Expr::Index { obj: inner, .. } => match inner.as_ref() {
                Expr::Name { name, .. } => match float_params.get(name) {
                    Some(ListKind::FloatMatrix) => RTy::Float,
                    _ => RTy::Unknown,
                },
                _ => RTy::Unknown,
            },
            _ => RTy::Unknown,
        },
        Expr::Forall { .. } => RTy::Bool,
        Expr::Sum { body, .. } | Expr::MaxOf { body, .. } => {
            runtime_ty(body, sorts, float_params)
        }
    }
}

fn prove<'c>(session: &Session<'c>, extra: &[ZBool<'c>], goal: &ZBool<'c>) -> bool {
    let solver = make_solver(session.ctx);
    for f in &session.facts {
        solver.assert(f);
    }
    for p in &session.path {
        solver.assert(p);
    }
    for e in extra {
        solver.assert(e);
    }
    solver.assert(&goal.not());
    matches!(solver.check(), SatResult::Unsat)
}

fn add_i64_bounds<'c>(session: &mut Session<'c>, terms: Vec<Term<'c>>) {
    let ctx = session.ctx;
    let lo = int_const(ctx, i64::MIN);
    let hi = int_const(ctx, i64::MAX);
    let zero = int_const(ctx, 0);
    for t in terms {
        match t {
            Term::Int(i) => {
                session.facts.push(lo.le(&i));
                session.facts.push(i.le(&hi));
            }
            Term::NumList { len, .. } | Term::MatList { len, .. } => {
                session.facts.push(zero.le(&len));
                session.facts.push(len.le(&hi));
            }
            _ => {}
        }
    }
}

/// Overflow obligation for one integer (or possibly-integer) arithmetic
/// operation: the mathematical result must fit in i64. Float operands are
/// handled by the caller (float arithmetic never raises).
fn arith_overflow_ok<'c>(
    session: &Session<'c>,
    extra: &[ZBool<'c>],
    op: BinOp,
    l: &Term<'c>,
    r: &Term<'c>,
) -> bool {
    let ctx = session.ctx;
    let lo_i = int_const(ctx, i64::MIN);
    let hi_i = int_const(ctx, i64::MAX);
    match (l, r) {
        (Term::Int(a), Term::Int(b)) => {
            let res = match op {
                BinOp::Add => ZInt::add(ctx, &[a, b]),
                BinOp::Sub => ZInt::sub(ctx, &[a, b]),
                _ => ZInt::mul(ctx, &[a, b]),
            };
            let ok = ZBool::and(ctx, &[&lo_i.le(&res), &res.le(&hi_i)]);
            prove(session, extra, &ok)
        }
        _ => {
            let to_r = |t: &Term<'c>| -> Option<ZReal<'c>> {
                match t {
                    Term::Int(i) => Some(ZReal::from_int(i)),
                    Term::Real(r) => Some(r.clone()),
                    _ => None,
                }
            };
            let (Some(a), Some(b)) = (to_r(l), to_r(r)) else {
                return false;
            };
            let res = match op {
                BinOp::Add => ZReal::add(ctx, &[&a, &b]),
                BinOp::Sub => ZReal::sub(ctx, &[&a, &b]),
                _ => ZReal::mul(ctx, &[&a, &b]),
            };
            let lo = ZReal::from_int(&lo_i);
            let hi = ZReal::from_int(&hi_i);
            let ok = ZBool::and(ctx, &[&lo.le(&res), &res.le(&hi)]);
            prove(session, extra, &ok)
        }
    }
}

fn op_sym(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::FloorDiv => "//",
        BinOp::Mod => "%",
        _ => "?",
    }
}

/// Prove that evaluating `e` cannot raise, under the session's facts, path
/// conditions and `extra` assumptions (short-circuit conditions, binder
/// ranges). Returns the first unproven obligation as the reason.
fn total_expr<'c>(
    session: &mut Session<'c>,
    e: &Expr,
    extra: &mut Vec<ZBool<'c>>,
    sums: &[SumEntry<'c>],
    ensures: bool,
    sorts: &HashMap<String, Sort>,
    float_params: &HashMap<String, ListKind>,
) -> Result<(), String> {
    let ctx = session.ctx;
    match e {
        Expr::Int { .. }
        | Expr::Float { .. }
        | Expr::Bool { .. }
        | Expr::Str { .. }
        | Expr::None_ { .. } => Ok(()),
        Expr::Name { name, .. } => {
            if name == "result" && !ensures {
                return Err("'result' is only available in ensures clauses".into());
            }
            session.lookup(name).map(|_| ()).map_err(|e| e.0)
        }
        Expr::Old { .. } => {
            if ensures {
                Ok(())
            } else {
                Err("old() is only available in ensures clauses".into())
            }
        }
        Expr::List { items, .. } => {
            for i in items {
                total_expr(session, i, extra, sums, ensures, sorts, float_params)?;
            }
            Ok(())
        }
        Expr::Unary { op, expr, .. } => {
            total_expr(session, expr, extra, sums, ensures, sorts, float_params)?;
            match op {
                UnOp::Not => Ok(()),
                UnOp::Neg => {
                    if runtime_ty(expr, sorts, float_params) == RTy::Float {
                        return Ok(());
                    }
                    let t = session.translate(expr).map_err(|e| e.0)?;
                    match t {
                        Term::Real(_) => Ok(()),
                        Term::Int(i) => {
                            let min = int_const(ctx, i64::MIN);
                            let goal = i._eq(&min).not();
                            if prove(session, extra, &goal) {
                                Ok(())
                            } else {
                                Err("integer negation can overflow (operand may be i64::MIN)"
                                    .into())
                            }
                        }
                        _ => Err("unary '-' on a non-number".into()),
                    }
                }
            }
        }
        Expr::Binary { op, left, right, .. } => match op {
            BinOp::And | BinOp::Or | BinOp::Implies => {
                total_expr(session, left, extra, sums, ensures, sorts, float_params)?;
                let l = session
                    .translate(left)
                    .map_err(|e| e.0)
                    .and_then(|t| to_bool(&t).map_err(|e| e.0))?;
                let assumption = match op {
                    BinOp::Or => l.not(),
                    _ => l,
                };
                extra.push(assumption);
                let r = total_expr(session, right, extra, sums, ensures, sorts, float_params);
                extra.pop();
                r
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                total_expr(session, left, extra, sums, ensures, sorts, float_params)?;
                total_expr(session, right, extra, sums, ensures, sorts, float_params)?;
                let l = session.translate(left).map_err(|e| e.0)?;
                let r = session.translate(right).map_err(|e| e.0)?;
                let scalar =
                    |t: &Term| matches!(t, Term::Int(_) | Term::Real(_) | Term::Bool(_));
                if scalar(&l) && scalar(&r) {
                    Ok(())
                } else {
                    Err("comparison of non-scalar values".into())
                }
            }
            BinOp::Add | BinOp::Sub | BinOp::Mul => {
                total_expr(session, left, extra, sums, ensures, sorts, float_params)?;
                total_expr(session, right, extra, sums, ensures, sorts, float_params)?;
                let lt = runtime_ty(left, sorts, float_params);
                let rt = runtime_ty(right, sorts, float_params);
                if lt == RTy::Float || rt == RTy::Float {
                    return Ok(());
                }
                let l = session.translate(left).map_err(|e| e.0)?;
                let r = session.translate(right).map_err(|e| e.0)?;
                if arith_overflow_ok(session, extra, *op, &l, &r) {
                    Ok(())
                } else {
                    Err(format!(
                        "integer overflow possible in clause arithmetic ('{}')",
                        op_sym(*op)
                    ))
                }
            }
            BinOp::Div | BinOp::FloorDiv | BinOp::Mod => {
                total_expr(session, left, extra, sums, ensures, sorts, float_params)?;
                total_expr(session, right, extra, sums, ensures, sorts, float_params)?;
                let l = session.translate(left).map_err(|e| e.0)?;
                let r = session.translate(right).map_err(|e| e.0)?;
                let nz = match &r {
                    Term::Int(b) => b._eq(&int_const(ctx, 0)).not(),
                    Term::Real(b) => b._eq(&real_from_f64(ctx, 0.0)).not(),
                    _ => return Err("division by a non-number".into()),
                };
                if !prove(session, extra, &nz) {
                    return Err("division by zero possible in clause".into());
                }
                let lt = runtime_ty(left, sorts, float_params);
                let rt = runtime_ty(right, sorts, float_params);
                if matches!(op, BinOp::FloorDiv | BinOp::Mod)
                    && lt != RTy::Float
                    && rt != RTy::Float
                {
                    let (Term::Int(a), Term::Int(b)) = (&l, &r) else {
                        return Err("integer division on non-int terms".into());
                    };
                    let min = int_const(ctx, i64::MIN);
                    let neg1 = int_const(ctx, -1);
                    let bad = ZBool::and(ctx, &[&a._eq(&min), &b._eq(&neg1)]);
                    if !prove(session, extra, &bad.not()) {
                        return Err("integer division overflow possible (i64::MIN // -1)".into());
                    }
                }
                Ok(())
            }
        },
        Expr::Call { name, args, .. } => {
            for a in args {
                total_expr(session, a, extra, sums, ensures, sorts, float_params)?;
            }
            match name.as_str() {
                "len" => match args.first() {
                    Some(Expr::ListComp { .. }) => Ok(()),
                    Some(a) => match session.translate(a) {
                        Ok(Term::NumList { .. }) | Ok(Term::MatList { .. }) => Ok(()),
                        Ok(_) => Err("len() of a non-list".into()),
                        Err(e) => Err(e.0),
                    },
                    None => Err("len() arity".into()),
                },
                "min" | "max" => {
                    if args.len() != 2 {
                        return Err("min/max arity".into());
                    }
                    let l = session.translate(&args[0]).map_err(|e| e.0)?;
                    let r = session.translate(&args[1]).map_err(|e| e.0)?;
                    let scalar =
                        |t: &Term| matches!(t, Term::Int(_) | Term::Real(_) | Term::Bool(_));
                    if scalar(&l) && scalar(&r) {
                        Ok(())
                    } else {
                        Err("min/max of non-numbers".into())
                    }
                }
                "abs" => {
                    if runtime_ty(&args[0], sorts, float_params) == RTy::Float {
                        return Ok(());
                    }
                    let t = session.translate(&args[0]).map_err(|e| e.0)?;
                    match t {
                        Term::Real(_) => Ok(()),
                        Term::Int(i) => {
                            let min = int_const(ctx, i64::MIN);
                            if prove(session, extra, &i._eq(&min).not()) {
                                Ok(())
                            } else {
                                Err("abs() can overflow (operand may be i64::MIN)".into())
                            }
                        }
                        _ => Err("abs() of a non-number".into()),
                    }
                }
                "zeros" => Err("zeros() can raise on a negative length; not total".into()),
                "exp" | "log" | "sqrt" => Err(format!(
                    "'{name}()' can raise (domain/range error); not total"
                )),
                other => Err(format!(
                    "calls to '{other}' are outside the contract fragment"
                )),
            }
        }
        Expr::Index { obj, index, .. } => {
            total_expr(session, obj, extra, sums, ensures, sorts, float_params)?;
            total_expr(session, index, extra, sums, ensures, sorts, float_params)?;
            let o = session.translate(obj).map_err(|e| e.0)?;
            let len = match o {
                Term::NumList { len, .. } | Term::MatList { len, .. } => len,
                _ => return Err("indexing a non-list".into()),
            };
            let idx = session.translate(index).map_err(|e| e.0)?;
            let i = to_int(&idx).map_err(|e| e.0)?;
            let zero = int_const(ctx, 0);
            let ok = ZBool::and(ctx, &[&zero.le(&i), &i.lt(&len)]);
            if prove(session, extra, &ok) {
                Ok(())
            } else {
                Err("index may be out of bounds".into())
            }
        }
        Expr::Forall { var, lo, hi, body, .. } => {
            total_expr(session, lo, extra, sums, ensures, sorts, float_params)?;
            total_expr(session, hi, extra, sums, ensures, sorts, float_params)?;
            let lo_t = to_int(&session.translate(lo).map_err(|e| e.0)?).map_err(|e| e.0)?;
            let hi_t = to_int(&session.translate(hi).map_err(|e| e.0)?).map_err(|e| e.0)?;
            let b = ZInt::new_const(ctx, z3::Symbol::String(session.fresh_name(var)));
            let range = ZBool::and(ctx, &[&lo_t.le(&b), &b.lt(&hi_t)]);
            session.binders.push((var.clone(), Term::Int(b)));
            extra.push(range);
            let r = total_expr(session, body, extra, sums, ensures, sorts, float_params);
            extra.pop();
            session.binders.pop();
            r
        }
        Expr::Sum { var, lo, hi, body, .. } => {
            total_expr(session, lo, extra, sums, ensures, sorts, float_params)?;
            total_expr(session, hi, extra, sums, ensures, sorts, float_params)?;
            let lo_t = to_int(&session.translate(lo).map_err(|e| e.0)?).map_err(|e| e.0)?;
            let hi_t = to_int(&session.translate(hi).map_err(|e| e.0)?).map_err(|e| e.0)?;
            if let (Some(lo_v), Some(hi_v)) = (const_int_term(&lo_t), const_int_term(&hi_t)) {
                if hi_v - lo_v > 512 {
                    return Err("sum range exceeds the enumeration cap".into());
                }
                let mut acc = Term::Int(int_const(ctx, 0));
                for k in lo_v..hi_v {
                    session
                        .binders
                        .push((var.clone(), Term::Int(int_const(ctx, k))));
                    let r = total_expr(session, body, extra, sums, ensures, sorts, float_params);
                    let bt = session.translate(body).ok();
                    session.binders.pop();
                    r?;
                    let Some(bt) = bt else {
                        return Err("sum body is not translatable".into());
                    };
                    if !arith_overflow_ok(session, extra, BinOp::Add, &acc, &bt) {
                        return Err("sum accumulator can overflow".into());
                    }
                    acc = match (&acc, &bt) {
                        (Term::Int(a), Term::Int(b)) => {
                            Term::Int(ZInt::add(ctx, &[a, b]))
                        }
                        _ => {
                            let to_r = |t: &Term<'c>| -> Option<ZReal<'c>> {
                                match t {
                                    Term::Int(i) => Some(ZReal::from_int(i)),
                                    Term::Real(r) => Some(r.clone()),
                                    _ => None,
                                }
                            };
                            match (to_r(&acc), to_r(&bt)) {
                                (Some(a), Some(b)) => Term::Real(ZReal::add(ctx, &[&a, &b])),
                                _ => return Err("sum body must be numeric".into()),
                            }
                        }
                    };
                }
                return Ok(());
            }
            // Symbolic range: total only when it is body-backed (the body's
            // counted accumulator loop executed the same operations over the
            // same range) and the accumulator types agree.
            let canon = ZInt::new_const(ctx, z3::Symbol::String(SUM_BINDER.to_string()));
            session.binders.push((var.clone(), Term::Int(canon)));
            let g = session.translate(body);
            session.binders.pop();
            let key = match g.map_err(|e| e.0)? {
                Term::Real(r) => format!("{r}"),
                Term::Int(i) => format!("{i}"),
                _ => return Err("sum body must be numeric".into()),
            };
            let body_ty = runtime_ty(body, sorts, float_params);
            if let Some(entry) = sums
                .iter()
                .find(|s| s.key == key && s.start == lo_t && s.bound == hi_t)
            {
                if body_ty == RTy::Float || entry.acc_ty == RTy::Int {
                    return Ok(());
                }
                return Err(
                    "sum accumulator may overflow on integer elements (the body's accumulator is float)"
                        .into(),
                );
            }
            Err("sum over a symbolic range is not provably overflow-free (no matching body accumulator loop over the same range)".into())
        }
        Expr::MaxOf { var, lo, hi, body, .. } => {
            total_expr(session, lo, extra, sums, ensures, sorts, float_params)?;
            total_expr(session, hi, extra, sums, ensures, sorts, float_params)?;
            let lo_t = to_int(&session.translate(lo).map_err(|e| e.0)?).map_err(|e| e.0)?;
            let hi_t = to_int(&session.translate(hi).map_err(|e| e.0)?).map_err(|e| e.0)?;
            let nonempty = lo_t.lt(&hi_t);
            if !prove(session, extra, &nonempty) {
                return Err("maxof() range may be empty".into());
            }
            let b = ZInt::new_const(ctx, z3::Symbol::String(session.fresh_name(var)));
            let range = ZBool::and(ctx, &[&lo_t.le(&b), &b.lt(&hi_t)]);
            session.binders.push((var.clone(), Term::Int(b)));
            extra.push(range);
            let r = total_expr(session, body, extra, sums, ensures, sorts, float_params);
            extra.pop();
            session.binders.pop();
            r
        }
        Expr::ListComp { expr, var, iter, cond, .. } => {
            total_expr(session, iter, extra, sums, ensures, sorts, float_params)?;
            let it = session.translate(iter).map_err(|e| e.0)?;
            let elems = match it {
                Term::NumList { elems, .. } => elems,
                Term::MatList { .. } => {
                    return Err("comprehension over a nested list is outside the totality fragment"
                        .into())
                }
                _ => return Err("list comprehension over a non-list".into()),
            };
            let sel = elems.select(&int_const(ctx, 0));
            let elem = sel
                .as_real()
                .ok_or_else(|| "comprehension element is not a number".to_string())?;
            session.binders.push((var.clone(), Term::Real(elem)));
            let r1 = match cond {
                Some(c) => total_expr(session, c, extra, sums, ensures, sorts, float_params),
                None => Ok(()),
            };
            let r2 = total_expr(session, expr, extra, sums, ensures, sorts, float_params);
            session.binders.pop();
            r1?;
            r2?;
            Ok(())
        }
    }
}

fn check_requires_totality<'c>(
    ctx: &'c Context,
    clause: &helix_core::ast::ContractClause,
    assumes: &[ZBool<'c>],
    entry: &HashMap<String, Term<'c>>,
    sorts: &HashMap<String, Sort>,
    float_params: &HashMap<String, ListKind>,
) -> Totality {
    let mut session = Session::from_entry(ctx, entry.clone(), sorts.clone());
    session.state = entry.clone();
    session.facts = assumes.to_vec();
    add_i64_bounds(&mut session, entry.values().cloned().collect());
    let mut extra = Vec::new();
    match total_expr(&mut session, &clause.expr, &mut extra, &[], false, sorts, float_params) {
        Ok(()) => Totality::Total,
        Err(reason) => Totality::NotTotal { reason },
    }
}

fn check_ensures_totality<'c>(
    ctx: &'c Context,
    func: &FunctionDef,
    clause: &helix_core::ast::ContractClause,
    assumes: &[ZBool<'c>],
    entry: &HashMap<String, Term<'c>>,
    sorts: &HashMap<String, Sort>,
    float_params: &HashMap<String, ListKind>,
) -> Totality {
    let mut walk = Session::from_entry(ctx, entry.clone(), sorts.clone());
    walk.state = entry.clone();
    walk.binders.clear();
    walk.exits.clear();
    walk.terminated = false;
    walk.sums.clear();
    walk.forks = 0;
    walk.steps = 0;
    if let Err(e) = walk.exec_block(&func.body) {
        return Totality::NotTotal {
            reason: format!(
                "the body's exit state is outside the SMT fragment ({}), so the clause's totality cannot be proved",
                e.0
            ),
        };
    }
    let exits = std::mem::take(&mut walk.exits);
    if exits.is_empty() {
        return Totality::NotTotal {
            reason: "no return statement reachable in the fragment".into(),
        };
    }
    let sums = walk.sums.clone();
    for exit in &exits {
        let mut s = Session::from_entry(ctx, entry.clone(), sorts.clone());
        s.state = exit.state.clone();
        if let Some(t) = &exit.result {
            s.state.insert("result".to_string(), t.clone());
        }
        s.facts = assumes.to_vec();
        s.sums = sums.clone();
        let state_terms: Vec<Term> = s.state.values().cloned().collect();
        add_i64_bounds(&mut s, state_terms);
        s.path.push(exit.cond.clone());
        let mut extra = Vec::new();
        if let Err(reason) = total_expr(
            &mut s,
            &clause.expr,
            &mut extra,
            &sums,
            true,
            sorts,
            float_params,
        ) {
            return Totality::NotTotal { reason };
        }
    }
    Totality::Total
}

impl Summary {
    fn count(&mut self, s: &DischargeStatus) {
        match s {
            DischargeStatus::Verified => self.verified += 1,
            DischargeStatus::Checked { .. } => self.checked += 1,
            DischargeStatus::Unsupported { .. } => self.unsupported += 1,
        }
    }
}


// ---------------------------------------------------------------------------
// Bounds-check discharge (V2): @requires facts feed the compiler
// ---------------------------------------------------------------------------

/// One index site in a function body and whether its bounds check
/// (`0 <= idx < len(obj)`) was discharged under the function's `@requires`
/// facts and the path condition at that site.
#[derive(Clone, Debug)]
pub struct BoundsSite {
    pub function: String,
    pub span_start: usize,
    pub span_end: usize,
    pub obj_text: String,
    pub index_text: String,
    pub discharged: bool,
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct BoundsReport {
    pub sites: Vec<BoundsSite>,
}

impl BoundsReport {
    pub fn total(&self) -> usize {
        self.sites.len()
    }

    pub fn discharged(&self) -> usize {
        self.sites.iter().filter(|s| s.discharged).count()
    }

    /// Spans of the index expressions whose bounds check was discharged;
    /// the native compiler skips the bounds guard at exactly these sites.
    pub fn discharged_spans(&self) -> HashSet<(usize, usize)> {
        self.sites
            .iter()
            .filter(|s| s.discharged)
            .map(|s| (s.span_start, s.span_end))
            .collect()
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        for s in &self.sites {
            let _ = writeln!(
                out,
                "  {} {}[{}]  {}",
                s.function,
                s.obj_text,
                s.index_text,
                if s.discharged {
                    "BOUNDS DISCHARGED (check elided in native codegen)".to_string()
                } else {
                    format!(
                        "bounds kept at runtime ({})",
                        s.reason.as_deref().unwrap_or("not discharged")
                    )
                }
            );
        }
        let _ = writeln!(
            out,
            "bounds: {} of {} index sites discharged under @requires facts",
            self.discharged(),
            self.total()
        );
        out
    }
}

/// Discharge bounds checks (`0 <= idx < len(obj)`) for every index site in
/// every function body, assuming the function's translated `@requires`
/// clauses and the path condition at the site. A site is discharged only
/// when Z3 returns unsat for the negated in-bounds obligation.
pub fn discharge_bounds(program: &Program, src: &str) -> BoundsReport {
    let cfg = Config::new();
    let ctx = Context::new(&cfg);
    let mut report = BoundsReport::default();
    for item in &program.items {
        let Stmt::Def { func, .. } = item else {
            continue;
        };
        let sorts = infer_sorts(func);
        let mut session = Session::new(&ctx, &func.params, &[], &sorts);
        for (_, r) in translate_requires(&mut session, func) {
            if let Ok(b) = r {
                session.facts.push(b);
            }
        }
        walk_bounds_block(&mut session, &func.body, src, &func.name, &mut report);
    }
    report
}

/// Build the bounds elision plan from a bounds report: only sites whose
/// in-bounds obligation Z3 discharged (unsat) in this same compile.
pub fn bounds_elision(report: &BoundsReport) -> helix_core::BoundsElision {
    let mut elision = helix_core::BoundsElision::new();
    for (start, end) in report.discharged_spans() {
        elision.insert(start, end);
    }
    elision
}

/// Honesty gate for bounds elision: every elided span must be a discharged
/// site in the same-compile bounds report.
pub fn assert_bounds_backed(
    report: &BoundsReport,
    elision: &helix_core::BoundsElision,
) -> Result<(), String> {
    let discharged = report.discharged_spans();
    for (start, end) in elision.iter() {
        if !discharged.contains(&(*start, *end)) {
            return Err(format!(
                "bounds elision at bytes {start}..{end} is not backed by a discharged obligation in this compile"
            ));
        }
    }
    Ok(())
}

fn walk_bounds_block(
    session: &mut Session,
    stmts: &[Stmt],
    src: &str,
    fname: &str,
    report: &mut BoundsReport,
) {
    for stmt in stmts {
        walk_bounds_stmt(session, stmt, src, fname, report);
    }
}

fn walk_bounds_stmt(
    session: &mut Session,
    stmt: &Stmt,
    src: &str,
    fname: &str,
    report: &mut BoundsReport,
) {
    match stmt {
        Stmt::Expr { expr } => walk_bounds_expr(session, expr, src, fname, report),
        Stmt::Assign { target, value, .. } => {
            walk_bounds_expr(session, value, src, fname, report);
            match session.translate(value) {
                Ok(t) => {
                    session.state.insert(target.clone(), t);
                }
                Err(_) => {
                    let _ = session.havoc(target);
                }
            }
        }
        Stmt::IndexAssign { obj, index, value, .. } => {
            walk_bounds_expr(session, obj, src, fname, report);
            walk_bounds_expr(session, index, src, fname, report);
            walk_bounds_expr(session, value, src, fname, report);
            if let Expr::Name { name, .. } = obj {
                let _ = session.havoc(name);
            }
        }
        Stmt::If { arms, else_body, .. } => {
            let mut assigned: Vec<String> = Vec::new();
            for arm in arms {
                walk_bounds_expr(session, &arm.cond, src, fname, report);
                let cond = session.translate(&arm.cond).ok().and_then(|t| to_bool(&t).ok());
                let pushed = cond.is_some();
                if let Some(c) = cond {
                    session.path.push(c);
                }
                walk_bounds_block(session, &arm.body, src, fname, report);
                if pushed {
                    session.path.pop();
                }
                collect_mutated(&arm.body)
                    .into_iter()
                    .for_each(|n| if !assigned.contains(&n) { assigned.push(n) });
            }
            if let Some(body) = else_body {
                let mut negs = Vec::new();
                let mut ok = true;
                for arm in arms {
                    match session.translate(&arm.cond).ok().and_then(|t| to_bool(&t).ok()) {
                        Some(c) => negs.push(c.not()),
                        None => ok = false,
                    }
                }
                if ok {
                    for n in &negs {
                        session.path.push(n.clone());
                    }
                }
                walk_bounds_block(session, body, src, fname, report);
                if ok {
                    for _ in &negs {
                        session.path.pop();
                    }
                }
                collect_mutated(body)
                    .into_iter()
                    .for_each(|n| if !assigned.contains(&n) { assigned.push(n) });
            }
            for n in &assigned {
                let _ = session.havoc(n);
            }
        }
        Stmt::While { cond, body, .. } => {
            walk_bounds_expr(session, cond, src, fname, report);
            let mutated = collect_mutated(body);
            let counting = detect_counting(cond, body);
            if let Some((v, bound_expr)) = counting {
                let bound_ok = free_names_in(&bound_expr)
                    .iter()
                    .all(|n| !mutated.contains(n));
                let start = session.lookup(&v).ok().and_then(|t| to_int(&t).ok());
                let bound = session.translate(&bound_expr).ok().and_then(|t| to_int(&t).ok());
                if bound_ok {
                    if let (Some(start), Some(bound)) = (start, bound) {
                        // Loop head: v is a fresh symbolic value with
                        // start <= v < bound (the counter only increments).
                        let v_head = ZInt::new_const(
                            &session.ctx,
                            z3::Symbol::String(session.fresh_name(&v)),
                        );
                        let start_fact = start.le(&v_head);
                        let cond_fact = v_head.lt(&bound);
                        session.state.insert(v.clone(), Term::Int(v_head));
                        session.facts.push(start_fact);
                        session.path.push(cond_fact);
                        walk_bounds_block(session, body, src, fname, report);
                        session.path.pop();
                        session.facts.pop();
                    } else {
                        for n in &mutated {
                            let _ = session.havoc(n);
                        }
                        if let Some(c) = session.translate(cond).ok().and_then(|t| to_bool(&t).ok()) {
                            session.path.push(c);
                            walk_bounds_block(session, body, src, fname, report);
                            session.path.pop();
                        }
                    }
                } else {
                    for n in &mutated {
                        let _ = session.havoc(n);
                    }
                    if let Some(c) = session.translate(cond).ok().and_then(|t| to_bool(&t).ok()) {
                        session.path.push(c);
                        walk_bounds_block(session, body, src, fname, report);
                        session.path.pop();
                    }
                }
            } else {
                for n in &mutated {
                    let _ = session.havoc(n);
                }
                if let Some(c) = session.translate(cond).ok().and_then(|t| to_bool(&t).ok()) {
                    session.path.push(c);
                    walk_bounds_block(session, body, src, fname, report);
                    session.path.pop();
                }
            }
            for n in &mutated {
                let _ = session.havoc(n);
            }
            if let Some(c) = session.translate(cond).ok().and_then(|t| to_bool(&t).ok()) {
                session.path.push(c.not());
                session.path.pop();
            }
        }
        Stmt::Return { value, .. } => {
            if let Some(v) = value {
                walk_bounds_expr(session, v, src, fname, report);
            }
        }
        Stmt::Def { .. } | Stmt::Pass { .. } => {}
    }
}

fn walk_bounds_expr(
    session: &mut Session,
    e: &Expr,
    src: &str,
    fname: &str,
    report: &mut BoundsReport,
) {
    match e {
        Expr::Index { obj, index, span } => {
            let (discharged, reason) = check_bounds_site(session, obj, index);
            let text = |e: &Expr| {
                let sp = e.span();
                src.get(sp.start..sp.end).unwrap_or("<expr>").trim().to_string()
            };
            report.sites.push(BoundsSite {
                function: fname.to_string(),
                span_start: span.start,
                span_end: span.end,
                obj_text: text(obj),
                index_text: text(index),
                discharged,
                reason,
            });
            walk_bounds_expr(session, obj, src, fname, report);
            walk_bounds_expr(session, index, src, fname, report);
        }
        Expr::Unary { expr, .. } => walk_bounds_expr(session, expr, src, fname, report),
        Expr::Binary { left, right, .. } => {
            walk_bounds_expr(session, left, src, fname, report);
            walk_bounds_expr(session, right, src, fname, report);
        }
        Expr::Call { args, .. } => {
            for a in args {
                walk_bounds_expr(session, a, src, fname, report);
            }
        }
        Expr::List { items, .. } => {
            for i in items {
                walk_bounds_expr(session, i, src, fname, report);
            }
        }
        Expr::Forall { lo, hi, body, .. }
        | Expr::Sum { lo, hi, body, .. }
        | Expr::MaxOf { lo, hi, body, .. } => {
            walk_bounds_expr(session, lo, src, fname, report);
            walk_bounds_expr(session, hi, src, fname, report);
            walk_bounds_expr(session, body, src, fname, report);
        }
        Expr::ListComp {
            expr, iter, cond, ..
        } => {
            walk_bounds_expr(session, expr, src, fname, report);
            walk_bounds_expr(session, iter, src, fname, report);
            if let Some(c) = cond {
                walk_bounds_expr(session, c, src, fname, report);
            }
        }
        _ => {}
    }
}

fn check_bounds_site(session: &mut Session, obj: &Expr, index: &Expr) -> (bool, Option<String>) {
    let len = match session.translate(obj) {
        Ok(Term::NumList { len, .. }) | Ok(Term::MatList { len, .. }) => len,
        Ok(_) => return (false, Some("indexed value is not a list in the SMT fragment".into())),
        Err(e) => return (false, Some(e.0)),
    };
    let idx = match session.translate(index) {
        Ok(t) => match to_int(&t) {
            Ok(i) => i,
            Err(e) => return (false, Some(e.0)),
        },
        Err(e) => return (false, Some(e.0)),
    };
    let zero = int_const(&session.ctx, 0);
    let in_bounds = ZBool::and(&session.ctx, &[&zero.le(&idx), &idx.lt(&len)]);
    let solver = make_solver(&session.ctx);
    for f in &session.facts {
        solver.assert(f);
    }
    for p in &session.path {
        solver.assert(p);
    }
    solver.assert(&in_bounds.not());
    match solver.check() {
        SatResult::Unsat => (true, None),
        SatResult::Sat => (false, Some("counterexample to 0 <= idx < len(obj)".into())),
        SatResult::Unknown => (false, Some("solver returned unknown".into())),
    }
}

// ---------------------------------------------------------------------------
// Integer-overflow discharge (I1b): proof-gated reassociation of integer
// reductions
// ---------------------------------------------------------------------------

/// One counted integer accumulator loop in a function body and whether the
/// reassociated (multi-accumulator) sum was proved overflow-free under the
/// function's `@requires` facts and path condition. The obligation is
/// `|acc0| + trip * max|g| <= i64::MAX`: if the sum of absolute values fits
/// in i64, every partial sum in any summation order fits, so integer
/// reassociation is exact and the result is bit-identical to the scalar
/// loop. Unprovable loops stay scalar.
#[derive(Clone, Debug)]
pub struct OverflowSite {
    pub function: String,
    pub span_start: usize,
    pub span_end: usize,
    pub acc_text: String,
    pub discharged: bool,
    pub reason: Option<String>,
    pub max_abs: Option<i64>,
}

#[derive(Clone, Debug, Default)]
pub struct OverflowReport {
    pub sites: Vec<OverflowSite>,
}

impl OverflowReport {
    pub fn total(&self) -> usize {
        self.sites.len()
    }

    pub fn discharged(&self) -> usize {
        self.sites.iter().filter(|s| s.discharged).count()
    }

    /// Spans of the accumulator assignments whose reassociated sum was
    /// proved overflow-free; the native compiler may vectorize exactly
    /// these loops.
    pub fn discharged_spans(&self) -> HashSet<(usize, usize)> {
        self.sites
            .iter()
            .filter(|s| s.discharged)
            .map(|s| (s.span_start, s.span_end))
            .collect()
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        for s in &self.sites {
            let _ = writeln!(
                out,
                "  {} {}  {}",
                s.function,
                s.acc_text,
                if s.discharged {
                    format!(
                        "OVERFLOW DISCHARGED (reassociated integer reduction, max|g| = {})",
                        s.max_abs.unwrap_or(0)
                    )
                } else {
                    format!(
                        "integer reduction stays scalar ({})",
                        s.reason.as_deref().unwrap_or("not discharged")
                    )
                }
            );
        }
        let _ = writeln!(
            out,
            "overflow: {} of {} integer reductions discharged under @requires facts",
            self.discharged(),
            self.total()
        );
        out
    }
}

/// Discharge overflow-freedom for every counted integer accumulator loop in
/// every function body, assuming the function's translated `@requires`
/// clauses and the path condition at the loop. A loop is discharged only
/// when Z3 proves `|acc0| + trip * max|g| <= i64::MAX` (unsat of the
/// negation) and returns a finite bound for `|g|` over the loop range.
pub fn discharge_overflow(program: &Program, src: &str) -> OverflowReport {
    let cfg = Config::new();
    let ctx = Context::new(&cfg);
    let mut report = OverflowReport::default();
    for item in &program.items {
        let Stmt::Def { func, .. } = item else {
            continue;
        };
        let sorts = infer_sorts(func);
        let mut session = Session::new(&ctx, &func.params, &[], &sorts);
        for (_, r) in translate_requires(&mut session, func) {
            if let Ok(b) = r {
                session.facts.push(b);
            }
        }
        let elem_bounds = forall_element_bounds(func);
        walk_overflow_block(&mut session, &func.body, src, &func.name, &mut report, &elem_bounds);
    }
    report
}

/// Build the overflow elision plan from a report: only loops whose
/// overflow-freedom obligation Z3 discharged (unsat) in this same compile.
pub fn overflow_elision(report: &OverflowReport) -> helix_core::OverflowElision {
    let mut elision = helix_core::OverflowElision::new();
    for (start, end) in report.discharged_spans() {
        elision.insert(start, end);
    }
    elision
}

/// Honesty gate for integer-reduction vectorization: every elided span must
/// be a discharged loop in the same-compile overflow report.
pub fn assert_overflow_backed(
    report: &OverflowReport,
    elision: &helix_core::OverflowElision,
) -> Result<(), String> {
    let discharged = report.discharged_spans();
    for (start, end) in elision.iter() {
        if !discharged.contains(&(*start, *end)) {
            return Err(format!(
                "integer-reduction vectorization at bytes {start}..{end} is not backed by a discharged overflow obligation in this compile"
            ));
        }
    }
    Ok(())
}

fn walk_overflow_block(
    session: &mut Session,
    stmts: &[Stmt],
    src: &str,
    fname: &str,
    report: &mut OverflowReport,
    elem_bounds: &HashMap<String, (f64, f64)>,
) {
    for stmt in stmts {
        walk_overflow_stmt(session, stmt, src, fname, report, elem_bounds);
    }
}

fn walk_overflow_stmt(
    session: &mut Session,
    stmt: &Stmt,
    src: &str,
    fname: &str,
    report: &mut OverflowReport,
    elem_bounds: &HashMap<String, (f64, f64)>,
) {
    match stmt {
        Stmt::Assign { target, value, .. } => match session.translate(value) {
            Ok(t) => {
                session.state.insert(target.clone(), t);
            }
            Err(_) => {
                let _ = session.havoc(target);
            }
        },
        Stmt::IndexAssign { obj, .. } => {
            if let Expr::Name { name, .. } = obj {
                let _ = session.havoc(name);
            }
        }
        Stmt::If { arms, else_body, .. } => {
            let mut assigned: Vec<String> = Vec::new();
            for arm in arms {
                let cond = session.translate(&arm.cond).ok().and_then(|t| to_bool(&t).ok());
                let pushed = cond.is_some();
                if let Some(c) = cond {
                    session.path.push(c);
                }
                walk_overflow_block(session, &arm.body, src, fname, report, elem_bounds);
                if pushed {
                    session.path.pop();
                }
                collect_mutated(&arm.body)
                    .into_iter()
                    .for_each(|n| if !assigned.contains(&n) { assigned.push(n) });
            }
            if let Some(body) = else_body {
                let mut negs = Vec::new();
                let mut ok = true;
                for arm in arms {
                    match session.translate(&arm.cond).ok().and_then(|t| to_bool(&t).ok()) {
                        Some(c) => negs.push(c.not()),
                        None => ok = false,
                    }
                }
                if ok {
                    for n in &negs {
                        session.path.push(n.clone());
                    }
                }
                walk_overflow_block(session, body, src, fname, report, elem_bounds);
                if ok {
                    for _ in &negs {
                        session.path.pop();
                    }
                }
                collect_mutated(body)
                    .into_iter()
                    .for_each(|n| if !assigned.contains(&n) { assigned.push(n) });
            }
            for n in &assigned {
                let _ = session.havoc(n);
            }
        }
        Stmt::While { cond, body, .. } => {
            let mutated = collect_mutated(body);
            if let Some((v, bound_expr)) = detect_counting(cond, body) {
                if let Some((acc, g)) = detect_accumulator(body, &v) {
                    let span = match &body[0] {
                        Stmt::Assign { value, .. } => value.span(),
                        _ => helix_core::span::Span::ZERO,
                    };
                    check_overflow_site(
                        session,
                        &acc,
                        g,
                        &v,
                        &bound_expr,
                        span,
                        src,
                        fname,
                        report,
                        elem_bounds,
                    );
                }
            }
            for n in &mutated {
                let _ = session.havoc(n);
            }
            if let Some(c) = session.translate(cond).ok().and_then(|t| to_bool(&t).ok()) {
                session.path.push(c);
                walk_overflow_block(session, body, src, fname, report, elem_bounds);
                session.path.pop();
            }
            for n in &mutated {
                let _ = session.havoc(n);
            }
        }
        Stmt::Return { value, .. } => {
            if let Some(v) = value {
                let _ = session.translate(v);
            }
        }
        Stmt::Expr { expr } => {
            let _ = session.translate(expr);
        }
        Stmt::Def { .. } | Stmt::Pass { .. } => {}
    }
}

/// Element bounds `[lo, hi]` for array names from `forall(i, lo, hi, ...)`
/// facts in the function's `@requires` clauses (constants only; a missing
/// bound means the element is unbounded).
fn forall_element_bounds(func: &FunctionDef) -> HashMap<String, (f64, f64)> {
    let mut bounds: HashMap<String, (f64, f64)> = HashMap::new();
    fn const_num(e: &Expr) -> Option<f64> {
        match e {
            Expr::Int { value, .. } => Some(*value as f64),
            Expr::Float { value, .. } => Some(*value),
            _ => None,
        }
    }
    fn tighten(bounds: &mut HashMap<String, (f64, f64)>, name: &str, lo: Option<f64>, hi: Option<f64>) {
        let e = bounds.entry(name.to_string()).or_insert((f64::NEG_INFINITY, f64::INFINITY));
        if let Some(l) = lo {
            if l > e.0 {
                e.0 = l;
            }
        }
        if let Some(h) = hi {
            if h < e.1 {
                e.1 = h;
            }
        }
    }
    fn walk_body(
        body: &Expr,
        var: &str,
        bounds: &mut HashMap<String, (f64, f64)>,
    ) {
        match body {
            Expr::Binary { op: BinOp::And, left, right, .. } => {
                walk_body(left, var, bounds);
                walk_body(right, var, bounds);
            }
            Expr::Binary { op, left, right, .. } => {
                fn arr_of<'a>(e: &'a Expr, var: &str) -> Option<&'a str> {
                    let Expr::Index { obj, index, .. } = e else {
                        return None;
                    };
                    let (Expr::Name { name, .. }, Expr::Name { name: idx, .. }) =
                        (obj.as_ref(), index.as_ref())
                    else {
                        return None;
                    };
                    if idx == var {
                        Some(name.as_str())
                    } else {
                        None
                    }
                }
                let l = left.as_ref();
                let r = right.as_ref();
                let found: Option<(&str, f64, bool, bool)> = match op {
                    BinOp::Ge | BinOp::Gt => match (arr_of(l, var), const_num(r)) {
                        (Some(a), Some(c)) => Some((a, c, true, false)),
                        _ => match (const_num(l), arr_of(r, var)) {
                            (Some(c), Some(a)) => Some((a, c, false, true)),
                            _ => None,
                        },
                    },
                    BinOp::Le | BinOp::Lt => match (arr_of(l, var), const_num(r)) {
                        (Some(a), Some(c)) => Some((a, c, false, true)),
                        _ => match (const_num(l), arr_of(r, var)) {
                            (Some(c), Some(a)) => Some((a, c, true, false)),
                            _ => None,
                        },
                    },
                    BinOp::Eq => match (arr_of(l, var), const_num(r)) {
                        (Some(a), Some(c)) => Some((a, c, true, true)),
                        _ => match (const_num(l), arr_of(r, var)) {
                            (Some(c), Some(a)) => Some((a, c, true, true)),
                            _ => None,
                        },
                    },
                    _ => None,
                };
                let Some((arr, c, lower, upper)) = found else {
                    return;
                };
                tighten(
                    bounds,
                    arr,
                    if lower { Some(c) } else { None },
                    if upper { Some(c) } else { None },
                );
            }
            _ => {}
        }
    }
    for clause in &func.contracts {
        if clause.kind != ClauseKind::Requires {
            continue;
        }
        fn walk_requires(e: &Expr, bounds: &mut HashMap<String, (f64, f64)>) {
            match e {
                Expr::Binary { op: BinOp::And, left, right, .. } => {
                    walk_requires(left, bounds);
                    walk_requires(right, bounds);
                }
                Expr::Forall { var, lo, body, .. } => {
                    if const_num(lo).is_some() {
                        walk_body(body, var, bounds);
                    }
                }
                _ => {}
            }
        }
        walk_requires(&clause.expr, &mut bounds);
    }
    bounds
}

/// Interval of an integer summand over the loop index `var`, using the
/// element bounds from the forall facts (constants, +, -, *, unary -).
fn summand_interval(
    e: &Expr,
    var: &str,
    bounds: &HashMap<String, (f64, f64)>,
) -> Option<(f64, f64)> {
    match e {
        Expr::Int { value, .. } => Some((*value as f64, *value as f64)),
        Expr::Float { value, .. } => Some((*value, *value)),
        Expr::Index { obj, index, .. } => {
            let (Expr::Name { name, .. }, Expr::Name { name: idx, .. }) =
                (obj.as_ref(), index.as_ref())
            else {
                return None;
            };
            if idx != var {
                return None;
            }
            let (lo, hi) = bounds.get(name).copied()?;
            if !lo.is_finite() || !hi.is_finite() {
                return None;
            }
            Some((lo, hi))
        }
        Expr::Unary { op: UnOp::Neg, expr, .. } => {
            let (lo, hi) = summand_interval(expr, var, bounds)?;
            Some((-hi, -lo))
        }
        Expr::Binary { op, left, right, .. } => {
            let (l1, u1) = summand_interval(left, var, bounds)?;
            let (l2, u2) = summand_interval(right, var, bounds)?;
            match op {
                BinOp::Add => Some((l1 + l2, u1 + u2)),
                BinOp::Sub => Some((l1 - u2, u1 - l2)),
                BinOp::Mul => {
                    let ps = [l1 * l2, l1 * u2, u1 * l2, u1 * u2];
                    let lo = ps.iter().cloned().fold(f64::INFINITY, f64::min);
                    let hi = ps.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    Some((lo, hi))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn check_overflow_site(
    session: &mut Session,
    acc: &str,
    g: &Expr,
    v: &str,
    bound_expr: &Expr,
    span: helix_core::span::Span,
    src: &str,
    fname: &str,
    report: &mut OverflowReport,
    elem_bounds: &HashMap<String, (f64, f64)>,
) {
    let acc_text = src
        .get(span.start..span.end)
        .unwrap_or("<expr>")
        .trim()
        .to_string();
    let mut site = OverflowSite {
        function: fname.to_string(),
        span_start: span.start,
        span_end: span.end,
        acc_text,
        discharged: false,
        reason: None,
        max_abs: None,
    };
    let mut fail = |site: &mut OverflowSite, reason: &str| {
        site.reason = Some(reason.to_string());
        report.sites.push(site.clone());
    };
    let acc0 = match session.lookup(acc) {
        Ok(Term::Int(i)) => i,
        _ => {
            fail(&mut site, "accumulator is not an integer in the SMT fragment");
            return;
        }
    };
    let start = match session.lookup(v) {
        Ok(Term::Int(i)) => i,
        _ => {
            fail(&mut site, "loop counter is not an integer in the SMT fragment");
            return;
        }
    };
    let bound = match session.translate(bound_expr) {
        Ok(Term::Int(i)) => i,
        _ => {
            fail(&mut site, "loop bound is not an integer in the SMT fragment");
            return;
        }
    };
    let ctx = session.ctx;
    let k = ZInt::new_const(ctx, z3::Symbol::String(session.fresh_name("ovf_k")));
    session.binders.push((v.to_string(), Term::Int(k.clone())));
    let g_t = session.translate(g);
    session.binders.pop();
    let g_t = match g_t {
        Ok(t @ (Term::Int(_) | Term::Real(_))) => t,
        _ => {
            fail(&mut site, "summand is not numeric in the SMT fragment");
            return;
        }
    };
    // Candidate bound M from the forall element bounds (interval arithmetic
    // on the summand); the verdict is Z3's, not the interval's.
    let Some((lo, hi)) = summand_interval(g, v, elem_bounds) else {
        fail(
            &mut site,
            "no constant element bounds for the summand in the @requires forall facts",
        );
        return;
    };
    let m_f = lo.abs().max(hi.abs());
    if !m_f.is_finite() || m_f > i64::MAX as f64 {
        fail(&mut site, "summand bound is not finite");
        return;
    }
    let m = m_f.ceil() as i64;
    site.max_abs = Some(m);
    let zero = int_const(ctx, 0);
    let range = ZBool::and(ctx, &[&start.le(&k), &k.lt(&bound)]);
    // Verify |g(k)| <= M over the loop range (unsat of the negation).
    let m_t = int_const(ctx, m);
    let over = match &g_t {
        Term::Int(i) => {
            let abs_g = {
                let neg = i.unary_minus();
                i.ge(&zero).ite(i, &neg)
            };
            abs_g.gt(&m_t)
        }
        Term::Real(r) => {
            let zero_r = real_from_f64(ctx, 0.0);
            let abs_g = {
                let neg = r.unary_minus();
                r.ge(&zero_r).ite(r, &neg)
            };
            abs_g.gt(&real_from_f64(ctx, m as f64))
        }
        _ => unreachable!(),
    };
    let solver = make_solver(ctx);
    for f in &session.facts {
        solver.assert(f);
    }
    for p in &session.path {
        solver.assert(p);
    }
    solver.assert(&range);
    solver.assert(&over);
    match solver.check() {
        SatResult::Unsat => {}
        SatResult::Sat => {
            fail(&mut site, "counterexample: |summand| exceeds the element bound");
            return;
        }
        SatResult::Unknown => {
            fail(&mut site, "solver returned unknown bounding the summand");
            return;
        }
    }
    // |acc0| + trip * M <= i64::MAX, where trip = max(0, bound - start).
    let trip = bound
        .gt(&start)
        .ite(&ZInt::sub(ctx, &[&bound, &start]), &zero);
    let abs_acc0 = {
        let neg = acc0.unary_minus();
        acc0.ge(&zero).ite(&acc0, &neg)
    };
    let total = ZInt::add(ctx, &[&abs_acc0, &ZInt::mul(ctx, &[&trip, &m_t])]);
    let max_i64 = int_const(ctx, i64::MAX);
    let ok = total.le(&max_i64);
    let solver = make_solver(ctx);
    for f in &session.facts {
        solver.assert(f);
    }
    for p in &session.path {
        solver.assert(p);
    }
    solver.assert(&ok.not());
    match solver.check() {
        SatResult::Unsat => {
            site.discharged = true;
            report.sites.push(site);
        }
        SatResult::Sat => {
            fail(
                &mut site,
                "counterexample: |acc0| + trip * max|g| can exceed i64::MAX",
            );
        }
        SatResult::Unknown => {
            fail(&mut site, "solver returned unknown");
        }
    }
}

// ---------------------------------------------------------------------------
// List elementwise freshness analysis (K2): raw-buffer elementwise loops over
// provably fresh, unshared local lists
// ---------------------------------------------------------------------------

/// K2: freshness/uniqueness class of a local variable at a program point.
/// `FreshList` means the slot holds a list created in this function body
/// (list literal, list repeat, list concat, comprehension) and no other
/// live reference to that list exists; `FreshArray` is the same for
/// `zeros(n)` (handled by the array helper, not a list site). Every other
/// class is shared and carries why, for the compile-log label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListClass {
    FreshList,
    FreshArray,
    /// Function parameter: an aliased argument.
    Param,
    /// Aliased by another name (`alias = out`).
    Aliased,
    /// Stored into another list or passed to a call.
    Captured,
    /// Not proven fresh (call result, element read, global, unassigned).
    Unknown,
}

impl ListClass {
    fn is_fresh(self) -> bool {
        matches!(self, ListClass::FreshList | ListClass::FreshArray)
    }

    fn meet(self, other: ListClass) -> ListClass {
        if self == other {
            return self;
        }
        match (self, other) {
            // A fresh list on one path and an array on the other is neither.
            (ListClass::FreshList, ListClass::FreshArray)
            | (ListClass::FreshArray, ListClass::FreshList) => ListClass::Unknown,
            // Fresh on one path and shared on the other: keep the shared
            // reason for the compile-log label (it is not unshared).
            (ListClass::FreshList, x) | (ListClass::FreshArray, x) => x,
            (x, ListClass::FreshList) | (x, ListClass::FreshArray) => x,
            _ => ListClass::Unknown,
        }
    }
}

fn meet_state(
    a: &HashMap<String, ListClass>,
    b: &HashMap<String, ListClass>,
) -> HashMap<String, ListClass> {
    let mut out = HashMap::new();
    for (k, &va) in a {
        let vb = b.get(k).copied().unwrap_or(ListClass::Unknown);
        out.insert(k.clone(), va.meet(vb));
    }
    for (k, &vb) in b {
        if !a.contains_key(k) {
            out.insert(k.clone(), vb.meet(ListClass::Unknown));
        }
    }
    out
}

/// Mark `name` captured when it currently holds a fresh list (stored into
/// another list, passed to a call, or used as a plain value).
fn capture_name(name: &str, state: &mut HashMap<String, ListClass>) {
    if let Some(c) = state.get_mut(name) {
        if c.is_fresh() {
            *c = ListClass::Captured;
        }
    }
}

/// A read of `expr` as a list value without capturing it (the object of an
/// index read, the argument of `len`, or a list-concat operand: elements
/// are copied or read, the list handle is not stored). Anything else is a
/// value use.
fn read_only_use(expr: &Expr, state: &mut HashMap<String, ListClass>) {
    match expr {
        Expr::Name { .. } => {}
        other => capture_value_uses(other, state),
    }
}

fn capture_value_uses(expr: &Expr, state: &mut HashMap<String, ListClass>) {
    match expr {
        Expr::Int { .. }
        | Expr::Float { .. }
        | Expr::Bool { .. }
        | Expr::None_ { .. }
        | Expr::Str { .. }
        | Expr::Old { .. } => {}
        Expr::Name { name, .. } => capture_name(name, state),
        Expr::List { items, .. } => {
            for it in items {
                capture_value_uses(it, state);
            }
        }
        Expr::ListComp {
            expr, iter, cond, ..
        } => {
            read_only_use(iter, state);
            capture_value_uses(expr, state);
            if let Some(c) = cond {
                capture_value_uses(c, state);
            }
        }
        Expr::Unary { expr, .. } => capture_value_uses(expr, state),
        Expr::Binary { op, left, right, .. } => match op {
            // `[x] * n` / `xs * n`: list repeat copies elements; the list
            // operand is not captured.
            BinOp::Mul => {
                let list_like = |e: &Expr| {
                    matches!(e, Expr::List { .. } | Expr::ListComp { .. })
                        || matches!(e, Expr::Name { name, .. } if state.get(name).is_some_and(|c| *c == ListClass::FreshList))
                };
                if list_like(left) && !matches!(right.as_ref(), Expr::List { .. } | Expr::ListComp { .. }) {
                    read_only_use(left, state);
                    capture_value_uses(right, state);
                } else if list_like(right) && !matches!(left.as_ref(), Expr::List { .. } | Expr::ListComp { .. }) {
                    capture_value_uses(left, state);
                    read_only_use(right, state);
                } else {
                    capture_value_uses(left, state);
                    capture_value_uses(right, state);
                }
            }
            // List concat copies element values; the list handles are not
            // stored (a list literal operand still captures its own items).
            BinOp::Add => {
                read_only_use(left, state);
                read_only_use(right, state);
            }
            _ => {
                capture_value_uses(left, state);
                capture_value_uses(right, state);
            }
        },
        Expr::Call { name, args, .. } => {
            if name == "len" {
                for a in args {
                    read_only_use(a, state);
                }
            } else {
                for a in args {
                    capture_value_uses(a, state);
                }
            }
        }
        Expr::Index { obj, index, .. } => {
            read_only_use(obj, state);
            capture_value_uses(index, state);
        }
        Expr::Forall { lo, hi, body, .. }
        | Expr::Sum { lo, hi, body, .. }
        | Expr::MaxOf { lo, hi, body, .. } => {
            capture_value_uses(lo, state);
            capture_value_uses(hi, state);
            capture_value_uses(body, state);
        }
    }
}

/// K2: the class of a right-hand-side expression assigned to a variable,
/// after its value uses have been marked captured.
fn assign_expr_class(
    target: &str,
    value: &Expr,
    state: &mut HashMap<String, ListClass>,
) -> ListClass {
    match value {
        Expr::Name { name, .. } => {
            let c = state.get(name).copied().unwrap_or(ListClass::Unknown);
            if name == target {
                return c;
            }
            match c {
                ListClass::FreshList | ListClass::FreshArray => {
                    // `alias = out`: the list now has two names.
                    state.insert(name.clone(), ListClass::Aliased);
                    ListClass::Aliased
                }
                ListClass::Param => ListClass::Aliased,
                ListClass::Aliased | ListClass::Captured | ListClass::Unknown => c,
            }
        }
        other => {
            capture_value_uses(other, state);
            match other {
                Expr::List { .. } | Expr::ListComp { .. } => ListClass::FreshList,
                Expr::Binary { op: BinOp::Add, left, right, .. } => {
                    let is_list = |e: &Expr| {
                        matches!(e, Expr::List { .. } | Expr::ListComp { .. })
                    };
                    if is_list(left) || is_list(right) {
                        ListClass::FreshList
                    } else {
                        ListClass::Unknown
                    }
                }
                Expr::Binary { op: BinOp::Mul, left, right, .. } => {
                    let is_list = |e: &Expr| {
                        matches!(e, Expr::List { .. } | Expr::ListComp { .. })
                    };
                    if is_list(left) || is_list(right) {
                        ListClass::FreshList
                    } else {
                        ListClass::Unknown
                    }
                }
                Expr::Call { name, .. } if name == "zeros" => ListClass::FreshArray,
                _ => ListClass::Unknown,
            }
        }
    }
}

/// K2: expression tree parsed from a counted elementwise loop body (the
/// AST mirror of the native matcher's `EwExpr`).
#[derive(Clone)]
enum EwAst {
    Read(String),
    Scalar(String),
    Const(f64),
    Neg(Box<EwAst>),
    Bin(u8, Box<EwAst>, Box<EwAst>),
}

fn parse_ew_ast(expr: &Expr, idx: &str, bound: &str) -> Option<EwAst> {
    match expr {
        Expr::Index { obj, index, .. } => match (obj.as_ref(), index.as_ref()) {
            (Expr::Name { name: x, .. }, Expr::Name { name: ix, .. }) if ix == idx => {
                Some(EwAst::Read(x.clone()))
            }
            _ => None,
        },
        Expr::Name { name, .. } => {
            if name == idx || name == bound {
                None
            } else {
                Some(EwAst::Scalar(name.clone()))
            }
        }
        Expr::Float { value, .. } => Some(EwAst::Const(*value)),
        Expr::Int { value, .. } if value.unsigned_abs() <= (1u64 << 53) => {
            Some(EwAst::Const(*value as f64))
        }
        Expr::Unary { op: UnOp::Neg, expr, .. } => {
            Some(EwAst::Neg(Box::new(parse_ew_ast(expr, idx, bound)?)))
        }
        Expr::Binary { op, left, right, .. } => {
            let bop = match op {
                BinOp::Add => 0u8,
                BinOp::Sub => 1,
                BinOp::Mul => 2,
                BinOp::Div => 3,
                _ => return None,
            };
            Some(EwAst::Bin(
                bop,
                Box::new(parse_ew_ast(left, idx, bound)?),
                Box::new(parse_ew_ast(right, idx, bound)?),
            ))
        }
        _ => None,
    }
}

/// K2: classify an elementwise expression into the raw-buffer helper's op
/// numbers (0..=15), the same mapping the native matcher uses. Returns None
/// when the shape is outside the helper's op set.
fn classify_ew_ast(expr: &EwAst) -> Option<u64> {
    match expr {
        EwAst::Read(_) => Some(0),
        EwAst::Neg(inner) => match inner.as_ref() {
            EwAst::Read(_) => Some(1),
            _ => None,
        },
        EwAst::Bin(bop, l, r) => match (l.as_ref(), r.as_ref()) {
            (EwAst::Read(_), EwAst::Read(_)) => Some(2 + *bop as u64),
            (EwAst::Read(_), EwAst::Scalar(_) | EwAst::Const(_)) => Some(6 + *bop as u64),
            (EwAst::Scalar(_) | EwAst::Const(_), EwAst::Read(_)) => Some(10 + *bop as u64),
            (EwAst::Bin(2, ml, mr), EwAst::Read(_)) if *bop == 0 => match (ml.as_ref(), mr.as_ref()) {
                (EwAst::Read(_), EwAst::Scalar(_) | EwAst::Const(_)) => Some(14),
                (EwAst::Scalar(_) | EwAst::Const(_), EwAst::Read(_)) => Some(14),
                _ => None,
            },
            (EwAst::Read(_), EwAst::Bin(2, ml, mr)) if *bop == 0 => match (ml.as_ref(), mr.as_ref()) {
                (EwAst::Read(_), EwAst::Scalar(_) | EwAst::Const(_)) => Some(15),
                (EwAst::Scalar(_) | EwAst::Const(_), EwAst::Read(_)) => Some(15),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// K2: a counted elementwise loop candidate: `while i < n: out[i] = expr;
/// i = i + 1` where `expr` maps to one of the raw-buffer helper's ops.
struct EwLoopAst {
    out: String,
    span: helix_core::span::Span,
    text: String,
    #[allow(dead_code)]
    op: u64,
}

fn match_ew_loop(cond: &Expr, body: &[Stmt], src: &str) -> Option<EwLoopAst> {
    let Expr::Binary { op: BinOp::Lt, left, right, .. } = cond else {
        return None;
    };
    let (Expr::Name { name: idx, .. }, Expr::Name { name: bound, .. }) =
        (left.as_ref(), right.as_ref())
    else {
        return None;
    };
    if idx == bound || body.len() != 2 {
        return None;
    }
    let Stmt::IndexAssign { obj, index, value, span } = &body[0] else {
        return None;
    };
    let Expr::Name { name: out, .. } = obj else {
        return None;
    };
    let Expr::Name { name: ix, .. } = index else {
        return None;
    };
    if ix != idx || out == idx || out == bound {
        return None;
    }
    let Stmt::Assign { target, value: inc, .. } = &body[1] else {
        return None;
    };
    if target != idx {
        return None;
    }
    let Expr::Binary { op: BinOp::Add, left: il, right: ir, .. } = inc else {
        return None;
    };
    let (Expr::Name { name: iln, .. }, Expr::Int { value: 1, .. }) = (il.as_ref(), ir.as_ref())
    else {
        return None;
    };
    if iln != idx {
        return None;
    }
    let ast = parse_ew_ast(value, idx, bound)?;
    let op = classify_ew_ast(&ast)?;
    let text = src
        .get(span.start..span.end)
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    Some(EwLoopAst { out: out.clone(), span: *span, text, op })
}

/// One counted elementwise loop whose output is a list variable, with the
/// freshness verdict and the compile-log label for the rejected cases.
#[derive(Clone, Debug)]
pub struct ListElementwiseSite {
    pub function: String,
    pub line: usize,
    pub span_start: usize,
    pub span_end: usize,
    pub text: String,
    pub out_name: String,
    pub discharged: bool,
    pub reason: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ListElementwiseReport {
    pub sites: Vec<ListElementwiseSite>,
}

impl ListElementwiseReport {
    pub fn total(&self) -> usize {
        self.sites.len()
    }

    pub fn discharged(&self) -> usize {
        self.sites.iter().filter(|s| s.discharged).count()
    }

    /// Spans of the `out[i] = expr` assignments whose output list the
    /// freshness analysis proved fresh and unshared; the native compiler
    /// may run exactly these loops in the raw-buffer list helper.
    pub fn discharged_spans(&self) -> HashSet<(usize, usize)> {
        self.sites
            .iter()
            .filter(|s| s.discharged)
            .map(|s| (s.span_start, s.span_end))
            .collect()
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        for s in &self.sites {
            let _ = writeln!(
                out,
                "  {}  line {}  {}  {}",
                s.function,
                s.line,
                s.text,
                if s.discharged {
                    format!(
                        "raw-buffer list loop (fresh unshared list '{}')",
                        s.out_name
                    )
                } else {
                    format!(
                        "list loop stays scalar ({})",
                        s.reason.as_deref().unwrap_or("not proven fresh")
                    )
                }
            );
        }
        let _ = writeln!(
            out,
            "list elementwise: {} of {} loops on the raw-buffer path (fresh, unshared output list)",
            self.discharged(),
            self.total()
        );
        out
    }
}

struct ListLocalityCx<'a> {
    src: &'a str,
    fname: &'a str,
    report: &'a mut ListElementwiseReport,
}

fn list_reason(class: ListClass, out: &str) -> String {
    match class {
        ListClass::Param => format!("output '{out}' is a parameter (aliased argument)"),
        ListClass::Aliased => format!("output '{out}' is shared (aliased by another name)"),
        ListClass::Captured => {
            format!("output '{out}' is captured (stored in another list or passed to a call)")
        }
        ListClass::Unknown => format!("output '{out}' is not a proven fresh local list"),
        ListClass::FreshList | ListClass::FreshArray => String::new(),
    }
}

fn walk_local_lists_block(
    stmts: &[Stmt],
    state: &mut HashMap<String, ListClass>,
    cx: &mut ListLocalityCx,
    record: bool,
) {
    for stmt in stmts {
        walk_local_lists_stmt(stmt, state, cx, record);
    }
}

fn walk_local_lists_stmt(
    stmt: &Stmt,
    state: &mut HashMap<String, ListClass>,
    cx: &mut ListLocalityCx,
    record: bool,
) {
    match stmt {
        Stmt::Assign { target, value, .. } => {
            let class = assign_expr_class(target, value, state);
            state.insert(target.clone(), class);
        }
        Stmt::IndexAssign { obj, index, value, .. } => {
            if !matches!(obj, Expr::Name { .. }) {
                capture_value_uses(obj, state);
            }
            capture_value_uses(index, state);
            capture_value_uses(value, state);
        }
        Stmt::Expr { expr } => capture_value_uses(expr, state),
        Stmt::Return { .. } | Stmt::Pass { .. } | Stmt::Def { .. } => {}
        Stmt::If { arms, else_body, .. } => {
            let mut cur = state.clone();
            let mut ends: Vec<HashMap<String, ListClass>> = Vec::new();
            for arm in arms {
                capture_value_uses(&arm.cond, &mut cur);
                let mut s = cur.clone();
                walk_local_lists_block(&arm.body, &mut s, cx, record);
                ends.push(s);
            }
            let mut end = match else_body {
                Some(body) => {
                    let mut s = cur.clone();
                    walk_local_lists_block(body, &mut s, cx, record);
                    s
                }
                None => cur.clone(),
            };
            for s in ends {
                end = meet_state(&end, &s);
            }
            *state = end;
        }
        Stmt::While { cond, body, .. } => {
            // Fixpoint for the loop-header state (aliasing only becomes
            // more conservative on later iterations), without recording
            // sites yet; then record the loop itself and its nested sites
            // once.
            let mut header = state.clone();
            capture_value_uses(cond, &mut header);
            let mut cur = header.clone();
            for _ in 0..8 {
                let mut body_state = cur.clone();
                walk_local_lists_block(body, &mut body_state, cx, false);
                let next = meet_state(&cur, &body_state);
                if next == cur {
                    break;
                }
                cur = next;
            }
            if record {
                if let Some(site) = match_ew_loop(cond, body, cx.src) {
                    let class = cur.get(&site.out).copied().unwrap_or(ListClass::Unknown);
                    match class {
                        // Array outputs are the I1a array-helper path, not a
                        // list site.
                        ListClass::FreshArray => {}
                        ListClass::FreshList => {
                            let line = cx.src[..site.span.start.min(cx.src.len())]
                                .matches('\n')
                                .count()
                                + 1;
                            cx.report.sites.push(ListElementwiseSite {
                                function: cx.fname.to_string(),
                                line,
                                span_start: site.span.start,
                                span_end: site.span.end,
                                text: site.text.clone(),
                                out_name: site.out.clone(),
                                discharged: true,
                                reason: None,
                            });
                        }
                        other => {
                            let line = cx.src[..site.span.start.min(cx.src.len())]
                                .matches('\n')
                                .count()
                                + 1;
                            cx.report.sites.push(ListElementwiseSite {
                                function: cx.fname.to_string(),
                                line,
                                span_start: site.span.start,
                                span_end: site.span.end,
                                text: site.text.clone(),
                                out_name: site.out.clone(),
                                discharged: false,
                                reason: Some(list_reason(other, &site.out)),
                            });
                        }
                    }
                }
            }
            let mut body_state = cur.clone();
            walk_local_lists_block(body, &mut body_state, cx, record);
            *state = meet_state(&cur, &body_state);
        }
    }
}

/// K2: analyze every function body for counted elementwise loops over list
/// outputs and decide whether the output list is provably a fresh, unshared
/// local list (created in the function, never a parameter, alias, or
/// captured reference). Accepted loops may run the exact raw-buffer
/// elementwise helper over list storage; rejected loops stay scalar and
/// carry a compile-log label with the reason.
pub fn discharge_list_elementwise(program: &Program, src: &str) -> ListElementwiseReport {
    let mut report = ListElementwiseReport::default();
    for item in &program.items {
        let Stmt::Def { func, .. } = item else {
            continue;
        };
        let mut state: HashMap<String, ListClass> = HashMap::new();
        for p in &func.params {
            state.insert(p.clone(), ListClass::Param);
        }
        let mut cx = ListLocalityCx {
            src,
            fname: &func.name,
            report: &mut report,
        };
        walk_local_lists_block(&func.body, &mut state, &mut cx, true);
    }
    report
}

/// Build the K2 list-elementwise plan from a report: only loops whose output
/// list the freshness analysis proved fresh and unshared.
pub fn list_elementwise_elision(
    report: &ListElementwiseReport,
) -> helix_core::ListElementwiseElision {
    let mut elision = helix_core::ListElementwiseElision::new();
    for (start, end) in report.discharged_spans() {
        elision.insert(start, end);
    }
    elision
}

/// Honesty gate for K2 list vectorization: every elided span must be a
/// discharged site in the same-compile freshness report.
pub fn assert_list_elementwise_backed(
    report: &ListElementwiseReport,
    elision: &helix_core::ListElementwiseElision,
) -> Result<(), String> {
    let discharged = report.discharged_spans();
    for (start, end) in elision.iter() {
        if !discharged.contains(&(*start, *end)) {
            return Err(format!(
                "list elementwise raw-buffer loop at bytes {start}..{end} is not backed by a fresh, unshared output list in this compile"
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Discharge cache (T3): incremental recompiles
// ---------------------------------------------------------------------------

/// Version tag mixed into the cache key: any change to the checker's
/// analysis (or the Z3 crate it links) must invalidate cached verdicts.
pub(crate) const CACHE_VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "+z3-0.12+i1b");

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Cache key: the exact source text plus the checker and Z3 versions. The
/// source determines the contract IR, the body walk, and the module's call
/// sites/facts, so any byte change invalidates the whole file's entry.
pub(crate) fn cache_key(src: &str) -> u64 {
    let mut buf = Vec::with_capacity(src.len() + 64);
    buf.extend_from_slice(b"helix-discharge\0");
    buf.extend_from_slice(CACHE_VERSION.as_bytes());
    buf.extend_from_slice(b"\0");
    buf.extend_from_slice(src.as_bytes());
    fnv1a64(&buf)
}

fn cache_dir() -> std::path::PathBuf {
    if let Some(d) = std::env::var_os("HELIX_CACHE_DIR") {
        return std::path::PathBuf::from(d);
    }
    if let Some(d) = std::env::var_os("XDG_CACHE_HOME") {
        return std::path::PathBuf::from(d).join("helix");
    }
    if let Some(h) = std::env::var_os("HOME") {
        return std::path::PathBuf::from(h).join(".cache").join("helix");
    }
    std::path::PathBuf::from(".helix-cache")
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn unesc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(ch) = it.next() {
        if ch == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(c) => {
                    out.push('\\');
                    out.push(c);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn status_code(s: &DischargeStatus) -> (&'static str, String) {
    match s {
        DischargeStatus::Verified => ("V", String::new()),
        DischargeStatus::Checked { reason } => ("C", reason.clone()),
        DischargeStatus::Unsupported { reason } => ("U", reason.clone()),
    }
}

fn status_from(code: &str, reason: &str) -> DischargeStatus {
    match code {
        "V" => DischargeStatus::Verified,
        "C" => DischargeStatus::Checked {
            reason: reason.to_string(),
        },
        _ => DischargeStatus::Unsupported {
            reason: reason.to_string(),
        },
    }
}

fn serialize_discharge(report: &CheckReport, bounds: &BoundsReport) -> String {
    let mut out = String::new();
    out.push_str("HELIX-DISCHARGE-1\n");
    let _ = writeln!(
        out,
        "summary\t{}\t{}\t{}",
        report.summary.verified, report.summary.checked, report.summary.unsupported
    );
    for f in &report.functions {
        let sat = match f.requires_satisfiable {
            Some(true) => "1",
            Some(false) => "0",
            None => "-",
        };
        let _ = writeln!(out, "fn\t{}\t{}\t{}", esc(&f.name), sat, f.clauses.len());
        for c in &f.clauses {
            let (code, reason) = status_code(&c.status);
            let kind = if c.clause == ClauseKind::Requires { "r" } else { "e" };
            let (tot, treason) = match &c.totality {
                Totality::Total => ("1", String::new()),
                Totality::NotTotal { reason } => ("0", reason.clone()),
            };
            let _ = writeln!(
                out,
                "cl\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                kind,
                c.ordinal,
                code,
                if c.elidable { 1 } else { 0 },
                tot,
                esc(&reason),
                esc(&treason),
                esc(&c.expr_text)
            );
        }
    }
    for cs in &report.call_sites {
        let _ = writeln!(
            out,
            "cs\t{}\t{}\t{}\t{}",
            esc(&cs.callee),
            cs.line,
            cs.requires.len(),
            cs.ensures.len()
        );
        for (k, st) in &cs.requires {
            let (code, reason) = status_code(st);
            let _ = writeln!(out, "rq\t{}\t{}\t{}", k, code, esc(&reason));
        }
        for (k, st) in &cs.ensures {
            let (code, reason) = status_code(st);
            let _ = writeln!(out, "en\t{}\t{}\t{}", k, code, esc(&reason));
        }
    }
    for b in &bounds.sites {
        let _ = writeln!(
            out,
            "b\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            esc(&b.function),
            b.span_start,
            b.span_end,
            if b.discharged { 1 } else { 0 },
            esc(b.reason.as_deref().unwrap_or("")),
            esc(&b.obj_text),
            esc(&b.index_text)
        );
    }
    out
}

fn deserialize_discharge(text: &str) -> Option<(CheckReport, BoundsReport)> {
    let mut lines = text.lines();
    if lines.next()? != "HELIX-DISCHARGE-1" {
        return None;
    }
    let mut report = CheckReport {
        functions: Vec::new(),
        call_sites: Vec::new(),
        summary: Summary::default(),
    };
    let mut bounds = BoundsReport::default();
    let mut cur_fn: Option<FnReport> = None;
    let mut cur_cs: Option<CallSiteReport> = None;
    for line in lines {
        let f: Vec<&str> = line.split('\t').collect();
        match f.first().copied()? {
            "summary" => {
                report.summary.verified = f.get(1)?.parse().ok()?;
                report.summary.checked = f.get(2)?.parse().ok()?;
                report.summary.unsupported = f.get(3)?.parse().ok()?;
            }
            "fn" => {
                if let Some(fr) = cur_fn.take() {
                    report.functions.push(fr);
                }
                cur_fn = Some(FnReport {
                    name: unesc(f.get(1)?),
                    clauses: Vec::new(),
                    requires_satisfiable: match *f.get(2)? {
                        "1" => Some(true),
                        "0" => Some(false),
                        _ => None,
                    },
                });
            }
            "cl" => {
                let kind = match *f.get(1)? {
                    "r" => ClauseKind::Requires,
                    _ => ClauseKind::Ensures,
                };
                let ordinal: usize = f.get(2)?.parse().ok()?;
                let status = status_from(f.get(3)?, &unesc(f.get(6)?));
                let elidable = *f.get(4)? == "1";
                let totality = if *f.get(5)? == "1" {
                    Totality::Total
                } else {
                    Totality::NotTotal {
                        reason: unesc(f.get(7)?),
                    }
                };
                cur_fn.as_mut()?.clauses.push(ClauseReport {
                    clause: kind,
                    ordinal,
                    expr_text: unesc(f.get(8)?),
                    status,
                    totality,
                    elidable,
                });
            }
            "cs" => {
                if let Some(cs) = cur_cs.take() {
                    report.call_sites.push(cs);
                }
                cur_cs = Some(CallSiteReport {
                    callee: unesc(f.get(1)?),
                    line: f.get(2)?.parse().ok()?,
                    requires: Vec::new(),
                    ensures: Vec::new(),
                });
            }
            "rq" => {
                let k: usize = f.get(1)?.parse().ok()?;
                let st = status_from(f.get(2)?, &unesc(f.get(3)?));
                cur_cs.as_mut()?.requires.push((k, st));
            }
            "en" => {
                let k: usize = f.get(1)?.parse().ok()?;
                let st = status_from(f.get(2)?, &unesc(f.get(3)?));
                cur_cs.as_mut()?.ensures.push((k, st));
            }
            "b" => {
                bounds.sites.push(BoundsSite {
                    function: unesc(f.get(1)?),
                    span_start: f.get(2)?.parse().ok()?,
                    span_end: f.get(3)?.parse().ok()?,
                    discharged: *f.get(4)? == "1",
                    reason: {
                        let r = unesc(f.get(5)?);
                        if r.is_empty() {
                            None
                        } else {
                            Some(r)
                        }
                    },
                    obj_text: unesc(f.get(6)?),
                    index_text: unesc(f.get(7)?),
                });
            }
            _ => return None,
        }
    }
    if let Some(fr) = cur_fn.take() {
        report.functions.push(fr);
    }
    if let Some(cs) = cur_cs.take() {
        report.call_sites.push(cs);
    }
    Some((report, bounds))
}

/// Discharge a program with the persistent cache: the key is the exact
/// source text plus the checker and Z3 versions, so any byte change to the
/// file (or a checker/Z3 upgrade) invalidates the entry; a hit returns the
/// same verdicts a fresh compile would produce. `HELIX_NO_CACHE=1` bypasses
/// the cache; `HELIX_CACHE_DIR` overrides the directory.
pub fn cached_check(program: &Program, src: &str) -> (CheckReport, BoundsReport) {
    if std::env::var_os("HELIX_NO_CACHE").is_some() {
        return (check_program(program, src), discharge_bounds(program, src));
    }
    cached_check_in(&cache_dir(), program, src)
}

/// Cached discharge in an explicit cache directory (used by tests and by
/// `cached_check` with the default directory).
pub fn cached_check_in(
    dir: &std::path::Path,
    program: &Program,
    src: &str,
) -> (CheckReport, BoundsReport) {
    let key = cache_key(src);
    let path = dir.join(format!("discharge-{key:016x}.txt"));
    if let Ok(text) = std::fs::read_to_string(&path) {
        if let Some(hit) = deserialize_discharge(&text) {
            return hit;
        }
    }
    let report = check_program(program, src);
    let bounds = discharge_bounds(program, src);
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(&path, serialize_discharge(&report, &bounds));
    (report, bounds)
}

// ---------------------------------------------------------------------------
// JSON output (BR1: machine-readable obligation report)
// ---------------------------------------------------------------------------

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

impl CheckReport {
    /// Machine-readable obligation report (BR1). Status labels match the
    /// rendered table exactly.
    pub fn to_json(&self) -> String {
        fn status_json(s: &DischargeStatus) -> String {
            match s {
                DischargeStatus::Verified => "{\"status\":\"VERIFIED\"}".to_string(),
                DischargeStatus::Checked { reason } => format!(
                    "{{\"status\":\"CHECKED\",\"reason\":\"{}\"}}",
                    json_escape(reason)
                ),
                DischargeStatus::Unsupported { reason } => format!(
                    "{{\"status\":\"UNSUPPORTED\",\"reason\":\"{}\"}}",
                    json_escape(reason)
                ),
            }
        }
        let mut out = String::from("{\"functions\":[");
        for (i, f) in self.functions.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"name\":\"{}\",\"requires_satisfiable\":", json_escape(&f.name));
            match f.requires_satisfiable {
                Some(true) => out.push_str("true"),
                Some(false) => out.push_str("false"),
                None => out.push_str("null"),
            }
            out.push_str(",\"clauses\":[");
            for (j, c) in f.clauses.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"kind\":\"{}\",\"ordinal\":{},\"expr\":\"{}\",{} }}",
                    c.clause.as_str(),
                    c.ordinal,
                    json_escape(&c.expr_text),
                    status_json(&c.status)
                );
            }
            out.push(']');
            out.push('}');
        }
        out.push_str("],\"call_sites\":[");
        for (i, cs) in self.call_sites.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"callee\":\"{}\",\"line\":{},\"requires\":[", json_escape(&cs.callee), cs.line);
            for (j, (k, s)) in cs.requires.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let body = status_json(s);
                let body = &body[1..body.len() - 1];
                let _ = write!(out, "{{\"ordinal\":{k},{body}}}");
            }
            out.push_str("],\"ensures\":[");
            for (j, (k, s)) in cs.ensures.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let body = status_json(s);
                let body = &body[1..body.len() - 1];
                let _ = write!(out, "{{\"ordinal\":{k},{body}}}");
            }
            out.push_str("]}");
        }
        let _ = write!(
            out,
            "],\"summary\":{{\"verified\":{},\"checked\":{},\"unsupported\":{}}}}}",
            self.summary.verified, self.summary.checked, self.summary.unsupported
        );
        out
    }
}
