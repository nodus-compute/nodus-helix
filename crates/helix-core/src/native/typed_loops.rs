//! N1: typed counted-loop lowering.
//!
//! A counted loop (`while i < n:` / `while i <= n:` with the trailing
//! `i = i + 1`) whose slots have static types f64 / i64 / bool is compiled
//! straight to machine code instead of walking the boxed-value bytecode
//! instructions: the induction variable lives in a register, the bound is
//! read once, every container slot is resolved to a raw pointer + length at
//! loop entry, element access is raw pointer arithmetic, and values stay
//! unboxed in f64 / i64 registers for the whole loop. Bodies are arbitrary
//! supported statements (multiple assignments, `if`/`elif`/`else`, nested
//! counted loops, two-level row indexing); anything outside the typed
//! fragment (builtin calls, list allocation inside the loop, mixed types,
//! float division on ints, ...) leaves the loop on today's paths.
//!
//! Everything is speculative like the rest of the native path: entry
//! guards check the slot types and container tags once, and any guard
//! failure bails to the VM, which re-runs the function and produces the
//! exact result. An eligible function never mutates a container that
//! existed before the call, so a bail anywhere is unobservable.
//!
//! Bounds checks: a site the same-compile Z3 discharge proved
//! (`proto.bounds_elided`, keyed by the index expression's span) is not
//! checked at all; a site indexed by the induction variable (or by a
//! loop-invariant expression, when the base is invariant too) is checked
//! once at loop entry against the container length; any other site keeps a
//! per-access check. The debug label reports the three counts, so the
//! lowering plan is tied to the same-compile verdicts.

use super::*;
use crate::ast::{BinOp, Expr, Stmt, UnOp};
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    F64,
    I64,
    Bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SlotKind {
    F64,
    I64,
    Bool,
    /// Flat container: list or array of floats (element access yields f64).
    ObjFlat,
    /// Rows container: list of list/array rows (element access yields a row).
    ObjRows,
}

impl SlotKind {
    fn scalar(self) -> Option<Ty> {
        match self {
            SlotKind::F64 => Some(Ty::F64),
            SlotKind::I64 => Some(Ty::I64),
            SlotKind::Bool => Some(Ty::Bool),
            _ => None,
        }
    }
}

impl Ty {
    fn kind(self) -> SlotKind {
        match self {
            Ty::F64 => SlotKind::F64,
            Ty::I64 => SlotKind::I64,
            Ty::Bool => SlotKind::Bool,
        }
    }
}

#[derive(Clone, Copy)]
struct ObjDesc {
    ptr: CValue,
    len: CValue,
    is_list: CValue,
    rows: bool,
}

#[derive(Clone, Copy)]
struct RowDesc {
    ptr: CValue,
    len: CValue,
    is_list: CValue,
}

#[derive(Clone, Copy)]
enum TV {
    F64(CValue),
    I64(CValue),
    Bool(CValue),
    Row(RowDesc),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VK {
    F64,
    I64,
    Bool,
    Row,
}

struct TCtx {
    slot_of: HashMap<String, u16>,
    kinds: HashMap<u16, SlotKind>,
    scalars: HashMap<u16, (Ty, Variable)>,
    objs: HashMap<u16, ObjDesc>,
    /// Row descriptors hoisted to a loop preheader, by expression span.
    rows: HashMap<(usize, usize), RowDesc>,
    /// Access sites whose bounds check was discharged or hoisted (by span).
    checked: HashSet<(usize, usize)>,
    bounds_discharged: usize,
    bounds_hoisted: usize,
    bounds_checked: usize,
}

// ---------------------------------------------------------------------------
// Type inference
// ---------------------------------------------------------------------------

struct Infer<'a> {
    slot_of: &'a HashMap<String, u16>,
    kinds: HashMap<u16, SlotKind>,
    changed: bool,
    fail: bool,
}

impl Infer<'_> {
    fn slot(&self, name: &str) -> Option<u16> {
        self.slot_of.get(name).copied()
    }

    fn unify(&mut self, slot: u16, kind: SlotKind) {
        match self.kinds.get(&slot) {
            None => {
                self.kinds.insert(slot, kind);
                self.changed = true;
            }
            Some(prev) if *prev == kind => {}
            Some(_) => self.fail = true,
        }
    }

    /// Infer the scalar type of `e`. `expected` is the type required by the
    /// context (assignment target, index, condition); `operand` allows an
    /// exact integer literal to promote to f64 as an arithmetic operand.
    fn scalar_ty(&mut self, e: &Expr, expected: Option<Ty>, operand: bool) -> Option<Ty> {
        if self.fail {
            return None;
        }
        match e {
            Expr::Int { value, .. } => match expected {
                Some(Ty::F64) if operand && value.unsigned_abs() <= (1u64 << 53) => Some(Ty::F64),
                Some(Ty::F64) => {
                    self.fail = true;
                    None
                }
                Some(Ty::Bool) => {
                    self.fail = true;
                    None
                }
                Some(Ty::I64) | None => Some(Ty::I64),
            },
            Expr::Float { .. } => match expected {
                Some(Ty::I64) | Some(Ty::Bool) => {
                    self.fail = true;
                    None
                }
                _ => Some(Ty::F64),
            },
            Expr::Bool { .. } => match expected {
                Some(Ty::I64) | Some(Ty::F64) => {
                    self.fail = true;
                    None
                }
                _ => Some(Ty::Bool),
            },
            Expr::Name { name, .. } => {
                let Some(slot) = self.slot(name) else {
                    self.fail = true;
                    return None;
                };
                if let Some(k) = self.kinds.get(&slot).copied() {
                    match k.scalar() {
                        Some(t) => {
                            if let Some(want) = expected {
                                if want != t {
                                    self.fail = true;
                                    return None;
                                }
                            }
                            Some(t)
                        }
                        None => {
                            self.fail = true;
                            None
                        }
                    }
                } else if let Some(want) = expected {
                    self.unify(slot, want.kind());
                    Some(want)
                } else {
                    None
                }
            }
            Expr::Unary { op, expr, .. } => match op {
                UnOp::Neg => {
                    let t = match expected {
                        Some(Ty::Bool) => {
                            self.fail = true;
                            return None;
                        }
                        Some(t) => t,
                        None => match self.scalar_ty(expr, None, false) {
                            Some(t) if matches!(t, Ty::F64 | Ty::I64) => t,
                            Some(_) => {
                                self.fail = true;
                                return None;
                            }
                            None => return None,
                        },
                    };
                    if !matches!(t, Ty::F64 | Ty::I64) {
                        self.fail = true;
                        return None;
                    }
                    self.scalar_ty(expr, Some(t), false)?;
                    Some(t)
                }
                UnOp::Not => {
                    if let Some(want) = expected {
                        if want != Ty::Bool {
                            self.fail = true;
                            return None;
                        }
                    }
                    self.scalar_ty(expr, Some(Ty::Bool), false)?;
                    Some(Ty::Bool)
                }
            },
            Expr::Binary { op, left, right, .. } => match op {
                BinOp::And | BinOp::Or => {
                    if let Some(want) = expected {
                        if want != Ty::Bool {
                            self.fail = true;
                            return None;
                        }
                    }
                    self.scalar_ty(left, Some(Ty::Bool), false)?;
                    self.scalar_ty(right, Some(Ty::Bool), false)?;
                    Some(Ty::Bool)
                }
                BinOp::Div => {
                    if let Some(want) = expected {
                        if want != Ty::F64 {
                            self.fail = true;
                            return None;
                        }
                    }
                    let lt = self.scalar_ty(left, None, false);
                    let rt = self.scalar_ty(right, None, false);
                    match (lt, rt) {
                        (Some(Ty::F64), Some(Ty::F64)) => Some(Ty::F64),
                        (Some(Ty::F64), _) => {
                            self.scalar_ty(right, Some(Ty::F64), true)?;
                            Some(Ty::F64)
                        }
                        (_, Some(Ty::F64)) => {
                            self.scalar_ty(left, Some(Ty::F64), true)?;
                            Some(Ty::F64)
                        }
                        (Some(_), _) | (_, Some(_)) => {
                            // int / int is a float in Python; the typed path
                            // does not convert ints on division.
                            self.fail = true;
                            None
                        }
                        (None, None) => None,
                    }
                }
                BinOp::Add | BinOp::Sub | BinOp::Mul => {
                    let lt = self.scalar_ty(left, None, false);
                    let rt = self.scalar_ty(right, None, false);
                    let t = match (lt, rt) {
                        (Some(t), Some(u)) if t == u && matches!(t, Ty::F64 | Ty::I64) => t,
                        (Some(t @ (Ty::F64 | Ty::I64)), None) => {
                            let operand = matches!(right.as_ref(), Expr::Int { .. });
                            let want = if t == Ty::F64 && operand { Ty::F64 } else { t };
                            self.scalar_ty(right, Some(want), operand)?;
                            t
                        }
                        (None, Some(u @ (Ty::F64 | Ty::I64))) => {
                            let operand = matches!(left.as_ref(), Expr::Int { .. });
                            let want = if u == Ty::F64 && operand { Ty::F64 } else { u };
                            self.scalar_ty(left, Some(want), operand)?;
                            u
                        }
                        (Some(_), _) | (_, Some(_)) => {
                            self.fail = true;
                            return None;
                        }
                        (None, None) => return None,
                    };
                    if let Some(want) = expected {
                        if want != t {
                            self.fail = true;
                            return None;
                        }
                    }
                    Some(t)
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    if let Some(want) = expected {
                        if want != Ty::Bool {
                            self.fail = true;
                            return None;
                        }
                    }
                    let lt = self.scalar_ty(left, None, false);
                    let rt = self.scalar_ty(right, None, false);
                    match (lt, rt) {
                        (Some(t), Some(u)) if t == u => {
                            if t == Ty::Bool && !matches!(op, BinOp::Eq | BinOp::Ne) {
                                self.fail = true;
                                return None;
                            }
                        }
                        (Some(t @ (Ty::F64 | Ty::I64)), None) => {
                            let operand = matches!(right.as_ref(), Expr::Int { .. });
                            let want = if t == Ty::F64 && operand { Ty::F64 } else { t };
                            self.scalar_ty(right, Some(want), operand)?;
                        }
                        (None, Some(u @ (Ty::F64 | Ty::I64))) => {
                            let operand = matches!(left.as_ref(), Expr::Int { .. });
                            let want = if u == Ty::F64 && operand { Ty::F64 } else { u };
                            self.scalar_ty(left, Some(want), operand)?;
                        }
                        (Some(_), _) | (_, Some(_)) => {
                            self.fail = true;
                            return None;
                        }
                        (None, None) => {}
                    }
                    Some(Ty::Bool)
                }
                _ => {
                    self.fail = true;
                    None
                }
            },
            Expr::Call { name, args, .. } => {
                // N1: the f64 math builtins the kernel corpus needs.
                if args.len() != 1 || !matches!(name.as_str(), "exp" | "sqrt") {
                    self.fail = true;
                    return None;
                }
                if let Some(want) = expected {
                    if want != Ty::F64 {
                        self.fail = true;
                        return None;
                    }
                }
                self.scalar_ty(&args[0], Some(Ty::F64), true)?;
                Some(Ty::F64)
            }
            Expr::Index { obj, index, .. } => {
                self.scalar_ty(index, Some(Ty::I64), false);
                match obj.as_ref() {
                    Expr::Name { name, .. } => {
                        let Some(slot) = self.slot(name) else {
                            self.fail = true;
                            return None;
                        };
                        match self.kinds.get(&slot).copied() {
                            Some(SlotKind::ObjFlat) => Some(Ty::F64),
                            // A rows access yields a row, which is only valid
                            // as the object of another index.
                            Some(SlotKind::ObjRows) => None,
                            _ => {
                                self.fail = true;
                                None
                            }
                        }
                    }
                    Expr::Index { .. } => {
                        // `A[r][k]`: validate the inner access and type k.
                        self.visit_index_base(obj);
                        Some(Ty::F64)
                    }
                    _ => {
                        self.fail = true;
                        None
                    }
                }
            }
            _ => {
                self.fail = true;
                None
            }
        }
    }

    fn visit_index_base(&mut self, e: &Expr) {
        match e {
            Expr::Index { obj, index, .. } => {
                if let Expr::Name { name, .. } = obj.as_ref() {
                    let Some(slot) = self.slot(name) else {
                        self.fail = true;
                        return;
                    };
                    if self.kinds.get(&slot) != Some(&SlotKind::ObjRows) {
                        self.fail = true;
                        return;
                    }
                } else {
                    self.fail = true;
                    return;
                }
                self.scalar_ty(index, Some(Ty::I64), false);
            }
            _ => self.fail = true,
        }
    }

    fn stmts(&mut self, body: &[Stmt]) {
        for s in body {
            self.stmt(s);
        }
    }

    fn stmt(&mut self, s: &Stmt) {
        if self.fail {
            return;
        }
        match s {
            Stmt::Assign { target, value, .. } => {
                let Some(slot) = self.slot(target) else {
                    self.fail = true;
                    return;
                };
                let known = match self.kinds.get(&slot).copied() {
                    Some(k) => match k.scalar() {
                        Some(t) => Some(t),
                        None => {
                            self.fail = true;
                            return;
                        }
                    },
                    None => None,
                };
                if let Some(vt) = self.scalar_ty(value, known, false) {
                    self.unify(slot, vt.kind());
                }
            }
            Stmt::IndexAssign { obj, index, value, .. } => {
                let Expr::Name { name, .. } = obj else {
                    self.fail = true;
                    return;
                };
                let Some(slot) = self.slot(name) else {
                    self.fail = true;
                    return;
                };
                if self.kinds.get(&slot) != Some(&SlotKind::ObjFlat) {
                    self.fail = true;
                    return;
                }
                self.scalar_ty(index, Some(Ty::I64), false);
                self.scalar_ty(value, Some(Ty::F64), false);
            }
            Stmt::If { arms, else_body, .. } => {
                for arm in arms {
                    self.scalar_ty(&arm.cond, Some(Ty::Bool), false);
                    self.stmts(&arm.body);
                }
                if let Some(b) = else_body {
                    self.stmts(b);
                }
            }
            Stmt::While { cond, body, .. } => {
                self.scalar_ty(cond, Some(Ty::Bool), false);
                self.stmts(body);
            }
            Stmt::Expr { expr } => {
                if matches!(expr, Expr::Call { .. }) {
                    self.fail = true;
                    return;
                }
                let _ = self.scalar_ty(expr, None, false);
            }
            Stmt::Pass { .. } => {}
            Stmt::Return { .. } | Stmt::Def { .. } => self.fail = true,
        }
    }
}

/// Classify container slots (flat vs rows) from the index shapes. Returns
/// None when an index base is not a slot or a name is used inconsistently.
fn classify_containers(
    e: &Expr,
    slot_of: &HashMap<String, u16>,
    kinds: &mut HashMap<u16, SlotKind>,
) -> bool {
    match e {
        Expr::Index { obj, index, .. } => {
            match obj.as_ref() {
                Expr::Name { name, .. } => {
                    let Some(slot) = slot_of.get(name).copied() else {
                        return false;
                    };
                    match kinds.get(&slot) {
                        Some(SlotKind::ObjFlat) | Some(SlotKind::ObjRows) => {}
                        Some(_) => return false,
                        None => {
                            kinds.insert(slot, SlotKind::ObjFlat);
                        }
                    }
                }
                Expr::Index { obj: inner, .. } => {
                    let Expr::Name { name, .. } = inner.as_ref() else {
                        return false;
                    };
                    let Some(slot) = slot_of.get(name).copied() else {
                        return false;
                    };
                    match kinds.get(&slot) {
                        Some(SlotKind::ObjRows) => {}
                        Some(_) => return false,
                        None => {
                            kinds.insert(slot, SlotKind::ObjRows);
                        }
                    }
                }
                _ => return false,
            }
            classify_containers(obj, slot_of, kinds) && classify_containers(index, slot_of, kinds)
        }
        Expr::Unary { expr, .. } => classify_containers(expr, slot_of, kinds),
        Expr::Binary { left, right, .. } => {
            classify_containers(left, slot_of, kinds) && classify_containers(right, slot_of, kinds)
        }
        Expr::Call { args, .. } => args.iter().all(|a| classify_containers(a, slot_of, kinds)),
        Expr::Int { .. }
        | Expr::Float { .. }
        | Expr::Bool { .. }
        | Expr::Name { .. } => true,
        _ => false,
    }
}

fn classify_stmt(
    s: &Stmt,
    slot_of: &HashMap<String, u16>,
    kinds: &mut HashMap<u16, SlotKind>,
) -> bool {
    match s {
        Stmt::Assign { value, .. } => classify_containers(value, slot_of, kinds),
        Stmt::IndexAssign { obj, index, value, .. } => {
            let Expr::Name { name, .. } = obj else {
                return false;
            };
            let Some(slot) = slot_of.get(name).copied() else {
                return false;
            };
            match kinds.get(&slot) {
                Some(SlotKind::ObjFlat) => {}
                Some(_) => return false,
                None => {
                    kinds.insert(slot, SlotKind::ObjFlat);
                }
            }
            classify_containers(index, slot_of, kinds) && classify_containers(value, slot_of, kinds)
        }
        Stmt::If { arms, else_body, .. } => {
            for arm in arms {
                if !classify_containers(&arm.cond, slot_of, kinds)
                    || !arm.body.iter().all(|s| classify_stmt(s, slot_of, kinds))
                {
                    return false;
                }
            }
            match else_body {
                Some(b) => b.iter().all(|s| classify_stmt(s, slot_of, kinds)),
                None => true,
            }
        }
        Stmt::While { cond, body, .. } => {
            classify_containers(cond, slot_of, kinds)
                && body.iter().all(|s| classify_stmt(s, slot_of, kinds))
        }
        Stmt::Expr { expr } => classify_containers(expr, slot_of, kinds),
        Stmt::Pass { .. } => true,
        Stmt::Return { .. } | Stmt::Def { .. } => false,
    }
}

fn collect_names(e: &Expr, slot_of: &HashMap<String, u16>, out: &mut HashSet<u16>) -> bool {
    match e {
        Expr::Name { name, .. } => match slot_of.get(name) {
            Some(s) => {
                out.insert(*s);
                true
            }
            None => false,
        },
        Expr::Unary { expr, .. } => collect_names(expr, slot_of, out),
        Expr::Binary { left, right, .. } => {
            collect_names(left, slot_of, out) && collect_names(right, slot_of, out)
        }
        Expr::Index { obj, index, .. } => {
            collect_names(obj, slot_of, out) && collect_names(index, slot_of, out)
        }
        Expr::Call { args, .. } => args.iter().all(|a| collect_names(a, slot_of, out)),
        Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } => true,
        _ => false,
    }
}

fn collect_names_stmt(s: &Stmt, slot_of: &HashMap<String, u16>, out: &mut HashSet<u16>) -> bool {
    match s {
        Stmt::Assign { target, value, .. } => {
            let Some(slot) = slot_of.get(target) else {
                return false;
            };
            out.insert(*slot);
            collect_names(value, slot_of, out)
        }
        Stmt::IndexAssign { obj, index, value, .. } => {
            collect_names(obj, slot_of, out)
                && collect_names(index, slot_of, out)
                && collect_names(value, slot_of, out)
        }
        Stmt::If { arms, else_body, .. } => {
            for arm in arms {
                if !collect_names(&arm.cond, slot_of, out)
                    || !arm.body.iter().all(|s| collect_names_stmt(s, slot_of, out))
                {
                    return false;
                }
            }
            match else_body {
                Some(b) => b.iter().all(|s| collect_names_stmt(s, slot_of, out)),
                None => true,
            }
        }
        Stmt::While { cond, body, .. } => {
            collect_names(cond, slot_of, out)
                && body.iter().all(|s| collect_names_stmt(s, slot_of, out))
        }
        Stmt::Expr { expr } => collect_names(expr, slot_of, out),
        Stmt::Pass { .. } => true,
        Stmt::Return { .. } | Stmt::Def { .. } => false,
    }
}

/// Infer the slot kinds for a counted loop body + condition. Returns None
/// when any slot is used inconsistently, left unresolved, or unsupported.
fn infer_loop(
    cond: &Expr,
    body: &[Stmt],
    slot_of: &HashMap<String, u16>,
) -> Option<HashMap<u16, SlotKind>> {
    let mut kinds: HashMap<u16, SlotKind> = HashMap::new();
    if !classify_containers(cond, slot_of, &mut kinds)
        || !body.iter().all(|s| classify_stmt(s, slot_of, &mut kinds))
    {
        return None;
    }
    let containers = kinds.clone();
    for _ in 0..12 {
        let mut inf = Infer { slot_of, kinds: kinds.clone(), changed: false, fail: false };
        inf.scalar_ty(cond, Some(Ty::Bool), false);
        inf.stmts(body);
        if inf.fail {
            return None;
        }
        for (slot, kind) in &containers {
            if inf.kinds.get(slot) != Some(kind) {
                return None;
            }
        }
        kinds = inf.kinds;
        if !inf.changed {
            break;
        }
    }
    // Every name the loop mentions must have resolved to a kind.
    let mut names = HashSet::new();
    if !collect_names(cond, slot_of, &mut names)
        || !body.iter().all(|s| collect_names_stmt(s, slot_of, &mut names))
    {
        return None;
    }
    for slot in &names {
        if !kinds.contains_key(slot) {
            return None;
        }
    }
    Some(kinds)
}

// ---------------------------------------------------------------------------
// Structural validation (mirrors the emitter exactly)
// ---------------------------------------------------------------------------

fn modified_slots(stmts: &[Stmt], slot_of: &HashMap<String, u16>, out: &mut HashSet<u16>) -> bool {
    for s in stmts {
        match s {
            Stmt::Assign { target, value, .. } => {
                let Some(slot) = slot_of.get(target).copied() else {
                    return false;
                };
                out.insert(slot);
                if !modified_expr(value, out) {
                    return false;
                }
            }
            Stmt::IndexAssign { index, value, .. } => {
                if !modified_expr(index, out) || !modified_expr(value, out) {
                    return false;
                }
            }
            Stmt::If { arms, else_body, .. } => {
                for arm in arms {
                    if !modified_expr(&arm.cond, out) || !modified_slots(&arm.body, slot_of, out) {
                        return false;
                    }
                }
                if let Some(b) = else_body {
                    if !modified_slots(b, slot_of, out) {
                        return false;
                    }
                }
            }
            Stmt::While { cond, body, .. } => {
                if !modified_expr(cond, out) || !modified_slots(body, slot_of, out) {
                    return false;
                }
            }
            Stmt::Expr { expr } => {
                if !modified_expr(expr, out) {
                    return false;
                }
            }
            Stmt::Pass { .. } => {}
            Stmt::Return { .. } | Stmt::Def { .. } => return false,
        }
    }
    true
}

fn modified_expr(e: &Expr, out: &mut HashSet<u16>) -> bool {
    match e {
        Expr::Unary { expr, .. } => modified_expr(expr, out),
        Expr::Binary { left, right, .. } => modified_expr(left, out) && modified_expr(right, out),
        Expr::Index { obj, index, .. } => modified_expr(obj, out) && modified_expr(index, out),
        Expr::Call { args, .. } => args.iter().all(|a| modified_expr(a, out)),
        Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } | Expr::Name { .. } => true,
        _ => false,
    }
}

/// Container slots whose contents are written (IndexAssign) in the loop.
fn written_objs(stmts: &[Stmt], slot_of: &HashMap<String, u16>, out: &mut HashSet<u16>) {
    for s in stmts {
        match s {
            Stmt::IndexAssign { obj, .. } => {
                if let Expr::Name { name, .. } = obj {
                    if let Some(slot) = slot_of.get(name) {
                        out.insert(*slot);
                    }
                }
            }
            Stmt::If { arms, else_body, .. } => {
                for arm in arms {
                    written_objs(&arm.body, slot_of, out);
                }
                if let Some(b) = else_body {
                    written_objs(b, slot_of, out);
                }
            }
            Stmt::While { body, .. } => written_objs(body, slot_of, out),
            _ => {}
        }
    }
}

/// True when `e` reads no slot written by the loop and no container whose
/// contents the loop writes.
fn is_invariant(
    e: &Expr,
    modified: &HashSet<u16>,
    written: &HashSet<u16>,
    slot_of: &HashMap<String, u16>,
) -> bool {
    match e {
        Expr::Int { .. } | Expr::Float { .. } | Expr::Bool { .. } => true,
        Expr::Name { name, .. } => slot_of.get(name).is_some_and(|s| !modified.contains(s)),
        Expr::Unary { expr, .. } => is_invariant(expr, modified, written, slot_of),
        Expr::Binary { left, right, .. } => {
            is_invariant(left, modified, written, slot_of)
                && is_invariant(right, modified, written, slot_of)
        }
        Expr::Index { obj, index, .. } => {
            let obj_ok = match obj.as_ref() {
                Expr::Name { name, .. } => slot_of
                    .get(name)
                    .is_some_and(|s| !modified.contains(s) && !written.contains(s)),
                other => is_invariant(other, modified, written, slot_of),
            };
            obj_ok && is_invariant(index, modified, written, slot_of)
        }
        Expr::Call { args, .. } => args
            .iter()
            .all(|a| is_invariant(a, modified, written, slot_of)),
        _ => false,
    }
}

fn is_induction(e: &Expr, i_name: &str) -> bool {
    matches!(e, Expr::Name { name, .. } if name == i_name)
}

fn body_has_if(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::If { .. } => true,
        Stmt::While { .. } => true,
        _ => false,
    })
}

fn body_has_while(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::While { .. } => true,
        Stmt::If { arms, else_body, .. } => {
            arms.iter().any(|a| body_has_while(&a.body))
                || else_body.as_deref().is_some_and(body_has_while)
        }
        _ => false,
    })
}

fn is_inc_stmt(s: &Stmt, i_name: &str) -> bool {
    match s {
        Stmt::Assign { target, value, .. } => {
            if target != i_name {
                return false;
            }
            let Expr::Binary { op: BinOp::Add, left, right, .. } = value else {
                return false;
            };
            is_induction(left, i_name) && matches!(right.as_ref(), Expr::Int { value: 1, .. })
        }
        _ => false,
    }
}

/// Slots that are definitely assigned before any read inside the loop body:
/// their value at loop entry is dead, so no entry guard is needed (the
/// variable is initialised to a dummy and overwritten before any use).
fn entry_fresh(body: &[Stmt], slot_of: &HashMap<String, u16>) -> HashSet<u16> {
    fn reads(
        e: &Expr,
        slot_of: &HashMap<String, u16>,
        definite: &HashSet<u16>,
        needed: &mut HashSet<u16>,
    ) {
        match e {
            Expr::Name { name, .. } => {
                if let Some(s) = slot_of.get(name) {
                    if !definite.contains(s) {
                        needed.insert(*s);
                    }
                }
            }
            Expr::Unary { expr, .. } => reads(expr, slot_of, definite, needed),
            Expr::Binary { left, right, .. } => {
                reads(left, slot_of, definite, needed);
                reads(right, slot_of, definite, needed);
            }
            Expr::Index { obj, index, .. } => {
                reads(obj, slot_of, definite, needed);
                reads(index, slot_of, definite, needed);
            }
            Expr::Call { args, .. } => {
                for a in args {
                    reads(a, slot_of, definite, needed);
                }
            }
            _ => {}
        }
    }
    fn walk(
        stmts: &[Stmt],
        slot_of: &HashMap<String, u16>,
        definite: &mut HashSet<u16>,
        needed: &mut HashSet<u16>,
    ) {
        for s in stmts {
            match s {
                Stmt::Assign { target, value, .. } => {
                    reads(value, slot_of, definite, needed);
                    if let Some(slot) = slot_of.get(target) {
                        definite.insert(*slot);
                    }
                }
                Stmt::IndexAssign { obj, index, value, .. } => {
                    reads(obj, slot_of, definite, needed);
                    reads(index, slot_of, definite, needed);
                    reads(value, slot_of, definite, needed);
                }
                Stmt::If { arms, else_body, .. } => {
                    let mut outs: Vec<HashSet<u16>> = Vec::new();
                    for arm in arms {
                        reads(&arm.cond, slot_of, definite, needed);
                        let mut d = definite.clone();
                        walk(&arm.body, slot_of, &mut d, needed);
                        outs.push(d);
                    }
                    if let Some(b) = else_body {
                        let mut d = definite.clone();
                        walk(b, slot_of, &mut d, needed);
                        outs.push(d);
                    } else {
                        outs.push(definite.clone());
                    }
                    let mut iter = outs.into_iter();
                    let mut acc = iter.next().unwrap_or_default();
                    for o in iter {
                        acc = acc.intersection(&o).copied().collect();
                    }
                    *definite = acc;
                }
                Stmt::While { cond, body, .. } => {
                    reads(cond, slot_of, definite, needed);
                    let mut d = definite.clone();
                    walk(body, slot_of, &mut d, needed);
                    // A slot assigned only inside a nested loop is not
                    // definite after it.
                }
                Stmt::Expr { expr } => reads(expr, slot_of, definite, needed),
                Stmt::Pass { .. } => {}
                Stmt::Return { .. } | Stmt::Def { .. } => {}
            }
        }
    }
    let mut definite = HashSet::new();
    let mut needed = HashSet::new();
    walk(body, slot_of, &mut definite, &mut needed);
    definite.difference(&needed).copied().collect()
}

fn validate_body(
    body: &[Stmt],
    kinds: &HashMap<u16, SlotKind>,
    slot_of: &HashMap<String, u16>,
) -> Option<()> {
    for s in body {
        validate_stmt(s, kinds, slot_of)?;
    }
    Some(())
}

fn validate_stmt(
    s: &Stmt,
    kinds: &HashMap<u16, SlotKind>,
    slot_of: &HashMap<String, u16>,
) -> Option<()> {
    match s {
        Stmt::Assign { target, value, .. } => {
            let slot = *slot_of.get(target)?;
            let want = kinds.get(&slot)?.scalar()?;
            if validate_expr(value, kinds, slot_of)? != vk_of(want) {
                return None;
            }
        }
        Stmt::IndexAssign { obj, index, value, .. } => {
            let Expr::Name { name, .. } = obj else {
                return None;
            };
            let slot = *slot_of.get(name)?;
            if kinds.get(&slot) != Some(&SlotKind::ObjFlat) {
                return None;
            }
            if validate_expr(index, kinds, slot_of)? != VK::I64 {
                return None;
            }
            if validate_expr(value, kinds, slot_of)? != VK::F64 {
                return None;
            }
        }
        Stmt::If { arms, else_body, .. } => {
            for arm in arms {
                if validate_expr(&arm.cond, kinds, slot_of)? != VK::Bool {
                    return None;
                }
                validate_body(&arm.body, kinds, slot_of)?;
            }
            if let Some(b) = else_body {
                validate_body(b, kinds, slot_of)?;
            }
        }
        Stmt::While { cond, body, .. } => {
            if validate_expr(cond, kinds, slot_of)? != VK::Bool {
                return None;
            }
            let shape = loop_shape(cond, body, kinds, slot_of)?;
            let body_noinc = &body[..body.len() - 1];
            validate_body(body_noinc, kinds, slot_of)?;
            let mut modified = HashSet::new();
            if !modified_slots(body_noinc, slot_of, &mut modified) {
                return None;
            }
            if modified.contains(&shape.i_slot) || modified.contains(&shape.n_slot) {
                return None;
            }
        }
        Stmt::Expr { expr } => {
            validate_expr(expr, kinds, slot_of)?;
        }
        Stmt::Pass { .. } => {}
        Stmt::Return { .. } | Stmt::Def { .. } => return None,
    }
    Some(())
}

fn vk_of(t: Ty) -> VK {
    match t {
        Ty::F64 => VK::F64,
        Ty::I64 => VK::I64,
        Ty::Bool => VK::Bool,
    }
}

fn validate_expr(
    e: &Expr,
    kinds: &HashMap<u16, SlotKind>,
    slot_of: &HashMap<String, u16>,
) -> Option<VK> {
    match e {
        Expr::Int { .. } => Some(VK::I64),
        Expr::Float { .. } => Some(VK::F64),
        Expr::Bool { .. } => Some(VK::Bool),
        Expr::Name { name, .. } => {
            let slot = *slot_of.get(name)?;
            Some(vk_of(kinds.get(&slot)?.scalar()?))
        }
        Expr::Unary { op, expr, .. } => {
            let t = validate_expr(expr, kinds, slot_of)?;
            match op {
                UnOp::Neg if matches!(t, VK::F64 | VK::I64) => Some(t),
                UnOp::Not if t == VK::Bool => Some(VK::Bool),
                _ => None,
            }
        }
        Expr::Binary { op, left, right, .. } => {
            let l = validate_expr(left, kinds, slot_of);
            let r = validate_expr(right, kinds, slot_of);
            match op {
                BinOp::And | BinOp::Or => {
                    if l? == VK::Bool && r? == VK::Bool {
                        Some(VK::Bool)
                    } else {
                        None
                    }
                }
                BinOp::Div => {
                    let (lt, rt) = numeric_pair(left, right, l, r)?;
                    if lt == VK::F64 && rt == VK::F64 {
                        Some(VK::F64)
                    } else {
                        None
                    }
                }
                BinOp::Add | BinOp::Sub | BinOp::Mul => {
                    let (lt, rt) = numeric_pair(left, right, l, r)?;
                    if lt == rt && matches!(lt, VK::F64 | VK::I64) {
                        Some(lt)
                    } else {
                        None
                    }
                }
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                    let l = l?;
                    let r = r?;
                    if l == r && matches!(l, VK::F64 | VK::I64) {
                        Some(VK::Bool)
                    } else if matches!(op, BinOp::Eq | BinOp::Ne) && l == VK::Bool && r == VK::Bool
                    {
                        Some(VK::Bool)
                    } else {
                        let (lt, rt) = numeric_pair(left, right, Some(l), Some(r))?;
                        if lt == rt && matches!(lt, VK::F64 | VK::I64) {
                            Some(VK::Bool)
                        } else {
                            None
                        }
                    }
                }
                _ => None,
            }
        }
        Expr::Call { name, args, .. } => {
            if args.len() != 1 || !matches!(name.as_str(), "exp" | "sqrt") {
                return None;
            }
            if validate_expr(&args[0], kinds, slot_of)? != VK::F64 {
                return None;
            }
            Some(VK::F64)
        }
        Expr::Index { obj, index, .. } => {
            if validate_expr(index, kinds, slot_of)? != VK::I64 {
                return None;
            }
            match obj.as_ref() {
                Expr::Name { name, .. } => {
                    let slot = *slot_of.get(name)?;
                    match kinds.get(&slot)? {
                        SlotKind::ObjFlat => Some(VK::F64),
                        SlotKind::ObjRows => Some(VK::Row),
                        _ => None,
                    }
                }
                Expr::Index { obj: inner, index: inner_idx, .. } => {
                    let Expr::Name { name, .. } = inner.as_ref() else {
                        return None;
                    };
                    let slot = *slot_of.get(name)?;
                    if kinds.get(&slot) != Some(&SlotKind::ObjRows) {
                        return None;
                    }
                    if validate_expr(inner_idx, kinds, slot_of)? != VK::I64 {
                        return None;
                    }
                    Some(VK::F64)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn numeric_pair(left: &Expr, right: &Expr, l: Option<VK>, r: Option<VK>) -> Option<(VK, VK)> {
    match (l, r) {
        (Some(VK::F64), Some(VK::F64)) => Some((VK::F64, VK::F64)),
        (Some(VK::I64), Some(VK::I64)) => Some((VK::I64, VK::I64)),
        (Some(VK::F64), Some(VK::I64)) if is_exact_int_lit(right) => Some((VK::F64, VK::F64)),
        (Some(VK::I64), Some(VK::F64)) if is_exact_int_lit(left) => Some((VK::F64, VK::F64)),
        _ => None,
    }
}

fn is_exact_int_lit(e: &Expr) -> bool {
    matches!(e, Expr::Int { value, .. } if value.unsigned_abs() <= (1u64 << 53))
}

struct LoopShape {
    i_slot: u16,
    n_slot: u16,
}

fn loop_shape(
    cond: &Expr,
    body: &[Stmt],
    kinds: &HashMap<u16, SlotKind>,
    slot_of: &HashMap<String, u16>,
) -> Option<LoopShape> {
    let Expr::Binary { op, left, right, .. } = cond else {
        return None;
    };
    if !matches!(op, BinOp::Lt | BinOp::Le) {
        return None;
    }
    let (Expr::Name { name: i_name, .. }, Expr::Name { name: n_name, .. }) =
        (left.as_ref(), right.as_ref())
    else {
        return None;
    };
    if i_name == n_name {
        return None;
    }
    let i_slot = *slot_of.get(i_name)?;
    let n_slot = *slot_of.get(n_name)?;
    if kinds.get(&i_slot) != Some(&SlotKind::I64) || kinds.get(&n_slot) != Some(&SlotKind::I64) {
        return None;
    }
    if !body.last().is_some_and(|s| is_inc_stmt(s, i_name)) {
        return None;
    }
    Some(LoopShape { i_slot, n_slot })
}

// ---------------------------------------------------------------------------
// Hoisting plan
// ---------------------------------------------------------------------------

enum Base<'e> {
    Slot(u16),
    Row(&'e Expr),
}

enum Site<'e> {
    Elided {
        key: (usize, usize),
    },
    Hoist {
        key: (usize, usize),
        base: Base<'e>,
        index: &'e Expr,
        induction: bool,
        row_load: bool,
    },
    PerAccess,
}

#[allow(clippy::too_many_arguments)]
fn collect_sites<'e>(
    e: &'e Expr,
    kinds: &HashMap<u16, SlotKind>,
    slot_of: &HashMap<String, u16>,
    modified: &HashSet<u16>,
    written: &HashSet<u16>,
    i_name: &str,
    bounds_elided: &[Span],
    out: &mut Vec<Site<'e>>,
) {
    match e {
        Expr::Index { obj, index, span } => {
            collect_sites(obj, kinds, slot_of, modified, written, i_name, bounds_elided, out);
            collect_sites(index, kinds, slot_of, modified, written, i_name, bounds_elided, out);
            let base = match obj.as_ref() {
                Expr::Name { name, .. } => slot_of.get(name).and_then(|s| match kinds.get(s) {
                    Some(SlotKind::ObjFlat) | Some(SlotKind::ObjRows) => Some(Base::Slot(*s)),
                    _ => None,
                }),
                Expr::Index { .. } => Some(Base::Row(obj.as_ref())),
                _ => None,
            };
            let Some(base) = base else { return };
            let row_load =
                matches!(&base, Base::Slot(s) if kinds.get(s) == Some(&SlotKind::ObjRows));
            let key = (span.start, span.end);
            if bounds_elided.iter().any(|s| s.start == span.start && s.end == span.end) {
                out.push(Site::Elided { key });
                return;
            }
            let induction = is_induction(index, i_name);
            let base_invariant = match &base {
                Base::Slot(_) => true,
                Base::Row(re) => is_invariant(re, modified, written, slot_of),
            };
            if !base_invariant {
                out.push(Site::PerAccess);
            } else if is_invariant(index, modified, written, slot_of) {
                out.push(Site::Hoist { key, base, index, induction, row_load });
            } else if induction {
                out.push(Site::Hoist { key, base, index, induction: true, row_load });
            } else {
                out.push(Site::PerAccess);
            }
        }
        Expr::Unary { expr, .. } => {
            collect_sites(expr, kinds, slot_of, modified, written, i_name, bounds_elided, out)
        }
        Expr::Binary { left, right, .. } => {
            collect_sites(left, kinds, slot_of, modified, written, i_name, bounds_elided, out);
            collect_sites(right, kinds, slot_of, modified, written, i_name, bounds_elided, out);
        }
        Expr::Call { args, .. } => {
            for a in args {
                collect_sites(a, kinds, slot_of, modified, written, i_name, bounds_elided, out);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_stmt_sites<'e>(
    s: &'e Stmt,
    kinds: &HashMap<u16, SlotKind>,
    slot_of: &HashMap<String, u16>,
    modified: &HashSet<u16>,
    written: &HashSet<u16>,
    i_name: &str,
    bounds_elided: &[Span],
    out: &mut Vec<Site<'e>>,
) {
    match s {
        Stmt::Assign { value, .. } => {
            collect_sites(value, kinds, slot_of, modified, written, i_name, bounds_elided, out)
        }
        Stmt::IndexAssign { obj, index, value, span } => {
            collect_sites(obj, kinds, slot_of, modified, written, i_name, bounds_elided, out);
            collect_sites(index, kinds, slot_of, modified, written, i_name, bounds_elided, out);
            collect_sites(value, kinds, slot_of, modified, written, i_name, bounds_elided, out);
            let base = match obj {
                Expr::Name { name, .. } => slot_of.get(name).copied().map(Base::Slot),
                _ => None,
            };
            let Some(base) = base else { return };
            let key = (span.start, span.end);
            let induction = is_induction(index, i_name);
            if is_invariant(index, modified, written, slot_of) {
                out.push(Site::Hoist { key, base, index, induction, row_load: false });
            } else if induction {
                out.push(Site::Hoist { key, base, index, induction: true, row_load: false });
            } else {
                out.push(Site::PerAccess);
            }
        }
        Stmt::If { arms, else_body, .. } => {
            for arm in arms {
                collect_sites(
                    &arm.cond, kinds, slot_of, modified, written, i_name, bounds_elided, out,
                );
                for s in &arm.body {
                    collect_stmt_sites(
                        s, kinds, slot_of, modified, written, i_name, bounds_elided, out,
                    );
                }
            }
            if let Some(b) = else_body {
                for s in b {
                    collect_stmt_sites(
                        s, kinds, slot_of, modified, written, i_name, bounds_elided, out,
                    );
                }
            }
        }
        Stmt::Expr { expr } => {
            collect_sites(expr, kinds, slot_of, modified, written, i_name, bounds_elided, out)
        }
        // Nested loops are lowered separately with their own invariants.
        Stmt::While { .. } | Stmt::Pass { .. } | Stmt::Return { .. } | Stmt::Def { .. } => {}
    }
}

// ---------------------------------------------------------------------------
// Emit methods
// ---------------------------------------------------------------------------

impl<'a, 'b, 'c> Emit<'a, 'b, 'c> {
    /// Try to lower the counted loop whose header is instruction `header`
    /// (a `CmpLocalJump` whose false target is `exit`). Returns true when
    /// the typed loop was emitted and control now flows to `blocks[exit]`.
    pub(super) fn try_lower_counted_loop(&mut self, header: usize, exit: usize) -> bool {
        if !typed_loops_enabled() {
            return false;
        }
        let Some((cond, body)) = find_while(self.body_ast, self.chunk.spans[header]) else {
            return false;
        };
        let Instr::CmpLocalJump { op, a: i_slot, b: n_slot, target, .. } = self.chunk.code[header]
        else {
            return false;
        };
        if target as usize != exit || exit < header + 2 || exit > self.chunk.code.len() {
            return false;
        }
        let latch_ok = match self.chunk.code[exit - 1] {
            Instr::IncLocalJump { slot, target: t, .. } => slot == i_slot && t as usize == header,
            Instr::Jump(t) if t as usize == header => {
                matches!(self.chunk.code[exit - 2], Instr::IncLocal { slot, .. } if slot == i_slot)
            }
            _ => false,
        };
        if !latch_ok {
            return false;
        }
        if let Instr::AxpyStep { ia, ib, .. } = self.chunk.code[header + 1] {
            if self.axpy_vec_pattern(header + 1, ia, ib).is_some()
                && ((array_helpers_enabled() && self.overflow_elided_at(header + 1)) || self.simd)
            {
                return false;
            }
        }
        let header_le = match op {
            0 => false,
            2 => true,
            _ => return false,
        };
        let Expr::Binary { op: bop, left, right, .. } = &cond else {
            return false;
        };
        let (Expr::Name { name: i_name, .. }, Expr::Name { name: n_name, .. }) =
            (left.as_ref(), right.as_ref())
        else {
            return false;
        };
        let ast_le = match bop {
            BinOp::Lt => false,
            BinOp::Le => true,
            _ => return false,
        };
        if ast_le != header_le {
            return false;
        }
        let Some(slot_of) = self.typed_slot_of() else {
            return false;
        };
        if slot_of.get(i_name).copied() != Some(i_slot)
            || slot_of.get(n_name).copied() != Some(n_slot)
        {
            return false;
        }
        if !body.last().is_some_and(|s| is_inc_stmt(s, i_name)) {
            return false;
        }
        let body_noinc = &body[..body.len() - 1];
        let Some(kinds) = infer_loop(&cond, &body, &slot_of) else {
            return false;
        };
        if kinds.get(&i_slot) != Some(&SlotKind::I64)
            || kinds.get(&n_slot) != Some(&SlotKind::I64)
        {
            return false;
        }
        if validate_body(body_noinc, &kinds, &slot_of).is_none() {
            return false;
        }
        let mut modified = HashSet::new();
        if !modified_slots(body_noinc, &slot_of, &mut modified) {
            return false;
        }
        if modified.contains(&i_slot) || modified.contains(&n_slot) {
            return false;
        }
        for (slot, kind) in &kinds {
            if matches!(kind, SlotKind::ObjFlat | SlotKind::ObjRows) && modified.contains(slot) {
                return false;
            }
        }
        let mut written = HashSet::new();
        written_objs(body_noinc, &slot_of, &mut written);

        // ---- Emit: entry guards for every slot the loop uses ----
        let mut ctx = TCtx {
            slot_of,
            kinds,
            scalars: HashMap::new(),
            objs: HashMap::new(),
            rows: HashMap::new(),
            checked: HashSet::new(),
            bounds_discharged: 0,
            bounds_hoisted: 0,
            bounds_checked: 0,
        };
        let fresh = entry_fresh(body_noinc, &ctx.slot_of);
        let mut slots: Vec<u16> = ctx.kinds.keys().copied().collect();
        slots.sort_unstable();
        for slot in &slots {
            let kind = ctx.kinds[slot];
            let word = self.slot(*slot as usize);
            let is_fresh = fresh.contains(slot);
            match kind.scalar() {
                Some(Ty::F64) => {
                    let var = self.b.declare_var(types::F64);
                    if is_fresh {
                        let d = self.b.ins().f64const(0.0);
                        self.b.def_var(var, d);
                    } else {
                        let ok = self.is_double(word);
                        self.bail_unless(ok);
                        let f = self.b.ins().bitcast(types::F64, bitcast_flags(), word);
                        self.b.def_var(var, f);
                    }
                    ctx.scalars.insert(*slot, (Ty::F64, var));
                }
                Some(Ty::I64) => {
                    let var = self.b.declare_var(types::I64);
                    if is_fresh {
                        let d = self.b.ins().iconst(types::I64, 0);
                        self.b.def_var(var, d);
                    } else {
                        let ok = self.is_imm_int(word);
                        self.bail_unless_site(ok, 11);
                        let v = self.sext47(word);
                        self.b.def_var(var, v);
                    }
                    ctx.scalars.insert(*slot, (Ty::I64, var));
                }
                Some(Ty::Bool) => {
                    let var = self.b.declare_var(types::I8);
                    if is_fresh {
                        let d = self.b.ins().iconst(types::I8, 0);
                        self.b.def_var(var, d);
                    } else {
                        let is_t = self.b.ins().icmp_imm(IntCC::Equal, word, BOOL_TRUE as i64);
                        let is_f = self.b.ins().icmp_imm(IntCC::Equal, word, BOOL_FALSE as i64);
                        let ok = self.b.ins().bor(is_t, is_f);
                        self.bail_unless_site(ok, 12);
                        self.b.def_var(var, is_t);
                    }
                    ctx.scalars.insert(*slot, (Ty::Bool, var));
                }
                None => {
                    let rows = kind == SlotKind::ObjRows;
                    let desc = self.typed_obj_desc(word);
                    let desc = ObjDesc { rows, ..desc };
                    ctx.objs.insert(*slot, desc);
                }
            }
        }
        let mut modified_all = modified.clone();
        modified_all.insert(i_slot);
        self.emit_typed_loop(
            &cond,
            body_noinc,
            &mut ctx,
            &modified_all,
            &written,
            Some(exit),
            i_name,
            n_name,
        );
        self.typed_loops += 1;
        self.dead_until = exit;
        self.typed_bounds_discharged += ctx.bounds_discharged;
        self.typed_bounds_hoisted += ctx.bounds_hoisted;
        self.typed_bounds_checked += ctx.bounds_checked;
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!(
                "native: counted loop at {} lowered ({} typed slots; bounds: {} discharged by proof, {} hoisted at entry, {} per-access)",
                header,
                ctx.kinds.len(),
                ctx.bounds_discharged,
                ctx.bounds_hoisted,
                ctx.bounds_checked
            );
        }
        true
    }

    fn typed_slot_of(&self) -> Option<HashMap<String, u16>> {
        if self.slot_names.is_empty() {
            return None;
        }
        let mut map = HashMap::new();
        for (i, n) in self.slot_names.iter().enumerate() {
            if !n.starts_with('$') {
                map.insert(n.clone(), i as u16);
            }
        }
        Some(map)
    }

    /// Resolve a container slot's raw word into ptr/len/is_list after
    /// checking it is a list (tag 1) or dense array (tag 3), unborrowed.
    fn typed_obj_desc(&mut self, word: CValue) -> ObjDesc {
        let is_h = self.is_handle(word);
        self.bail_unless_site(is_h, 13);
        let cell = self.b.ins().band_imm(word, INT_PAYLOAD as i64);
        let tag = self.b.ins().load(types::I32, MemFlagsData::trusted(), cell, 0);
        let is_list = self.b.ins().icmp_imm(IntCC::Equal, tag, 1);
        let is_arr = self.b.ins().icmp_imm(IntCC::Equal, tag, 3);
        let known = self.b.ins().bor(is_list, is_arr);
        self.bail_unless_site(known, 14);
        let borrow = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell, 8);
        let neg = self.b.ins().icmp_imm(IntCC::SignedLessThan, borrow, 0);
        self.tguard(neg, 15);
        let ptr = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell, 16);
        let len = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell, 24);
        ObjDesc { ptr, len, is_list, rows: false }
    }

    /// Emit one counted loop at the current block. `outer_exit` is the
    /// bytecode exit block for the outermost loop; nested loops pass None
    /// and emission continues in a fresh continuation block.
    #[allow(clippy::too_many_arguments)]
    fn emit_typed_loop(
        &mut self,
        cond: &Expr,
        body_noinc: &[Stmt],
        ctx: &mut TCtx,
        modified: &HashSet<u16>,
        written: &HashSet<u16>,
        outer_exit: Option<usize>,
        i_name: &str,
        n_name: &str,
    ) {
        let le = matches!(
            cond,
            Expr::Binary { op: BinOp::Le, .. }
        );
        let outermost = outer_exit.is_some();
        let (i_slot, n_slot) = (
            ctx.slot_of[i_name],
            ctx.slot_of[n_name],
        );
        let (_, i_var) = ctx.scalars[&i_slot];
        let (_, n_var) = ctx.scalars[&n_slot];

        // ---- Preheader: hoisted bounds checks, then the entry test ----
        let i0 = self.b.use_var(i_var);
        let n0 = self.b.use_var(n_var);
        let mut sites: Vec<Site> = Vec::new();
        for s in body_noinc {
            collect_stmt_sites(
                s,
                &ctx.kinds,
                &ctx.slot_of,
                modified,
                written,
                i_name,
                self.bounds_elided,
                &mut sites,
            );
        }
        for site in &sites {
            match site {
                Site::Elided { key } => {
                    ctx.checked.insert(*key);
                    ctx.bounds_discharged += 1;
                }
                Site::Hoist { key, base, index, induction, row_load } => {
                    let len = match base {
                        Base::Slot(slot) => ctx.objs[slot].len,
                        Base::Row(re) => match self.emit_expr(re, ctx) {
                            TV::Row(r) => r.len,
                            _ => return self.tbail_here(),
                        },
                    };
                    let idx = if *induction {
                        let hi = if le { self.b.ins().iadd_imm(n0, 1) } else { n0 };
                        let neg = self.b.ins().icmp_imm(IntCC::SignedLessThan, i0, 0);
                        let ge = self.b.ins().icmp(IntCC::SignedGreaterThan, hi, len);
                        let oob = self.b.ins().bor(neg, ge);
                        self.tguard(oob, 20);
                        i0
                    } else {
                        match self.emit_expr(index, ctx) {
                            TV::I64(v) => {
                                self.typed_check_bounds(v, len);
                                v
                            }
                            _ => return self.tbail_here(),
                        }
                    };
                    ctx.checked.insert(*key);
                    ctx.bounds_hoisted += 1;
                    if *row_load && !*induction {
                        let desc = match base {
                            Base::Slot(slot) => ctx.objs[slot],
                            _ => return self.tbail_here(),
                        };
                        let row = self.typed_load_row(desc, idx);
                        ctx.rows.insert(*key, row);
                    }
                }
                Site::PerAccess => {}
            }
        }

        // Unroll the loop body 4x when it has no nested loop: the main loop
        // steps i by 4 and runs the body in order (i, i+1, i+2, i+3), then
        // a scalar epilogue handles the remaining iterations. The sequence
        // of operations is unchanged, so results stay bit-identical.
        let unroll = if le || body_has_while(body_noinc) {
            0
        } else if body_has_if(body_noinc) {
            4
        } else {
            8
        };
        let limit = if unroll > 0 { self.b.ins().iadd_imm(n0, -(unroll - 1)) } else { n0 };
        let header_blk = self.b.create_block();
        let body_blk = self.b.create_block();
        let exit_box = self.b.create_block();
        let skip_blk = self.b.create_block();
        let cond0 = self.typed_cmp(i0, n0, le);
        self.b.ins().brif(cond0, header_blk, &[], skip_blk, &[]);
        self.b.switch_to_block(skip_blk);
        self.b.seal_block(skip_blk);
        let after: Block;
        if let Some(exit) = outer_exit {
            after = self.blocks[exit];
            self.b.ins().jump(after, &[]);
        } else {
            after = self.b.create_block();
            self.b.ins().jump(after, &[]);
        }

        if unroll > 0 {
            let epi_hdr = self.b.create_block();
            let epi_body = self.b.create_block();
            // header_blk is the unrolled main-loop header.
            self.b.switch_to_block(header_blk);
            let iv = self.b.use_var(i_var);
            let c = self.b.ins().icmp(IntCC::SignedLessThan, iv, limit);
            self.b.ins().brif(c, body_blk, &[], epi_hdr, &[]);
            // Main body: four copies with i = ib + k.
            self.b.switch_to_block(body_blk);
            let ib = self.b.use_var(i_var);
            for k in 0..unroll {
                let ik = self.b.ins().iadd_imm(ib, k);
                self.b.def_var(i_var, ik);
                self.emit_stmts(body_noinc, ctx);
            }
            let ib4 = self.b.ins().iadd_imm(ib, unroll);
            self.b.def_var(i_var, ib4);
            self.b.ins().jump(header_blk, &[]);
            self.b.seal_block(header_blk);
            self.b.seal_block(body_blk);
            // Epilogue: the scalar tail.
            self.b.switch_to_block(epi_hdr);
            let iv = self.b.use_var(i_var);
            let c = self.typed_cmp(iv, n0, le);
            self.b.ins().brif(c, epi_body, &[], exit_box, &[]);
            self.b.switch_to_block(epi_body);
            self.emit_stmts(body_noinc, ctx);
            let iv = self.b.use_var(i_var);
            let iv1 = self.b.ins().iadd_imm(iv, 1);
            self.b.def_var(i_var, iv1);
            self.b.ins().jump(epi_hdr, &[]);
            self.b.seal_block(epi_hdr);
            self.b.seal_block(epi_body);
        } else {
            // Header: loop condition.
            self.b.switch_to_block(header_blk);
            let iv = self.b.use_var(i_var);
            let c = self.typed_cmp(iv, n0, le);
            self.b.ins().brif(c, body_blk, &[], exit_box, &[]);

            // Body.
            self.b.switch_to_block(body_blk);
            self.emit_stmts(body_noinc, ctx);
            let iv = self.b.use_var(i_var);
            let iv1 = self.b.ins().iadd_imm(iv, 1);
            self.b.def_var(i_var, iv1);
            self.b.ins().jump(header_blk, &[]);
            self.b.seal_block(header_blk);
            self.b.seal_block(body_blk);
        }

        // Exit: box modified locals back into their slots (outermost only).
        self.b.switch_to_block(exit_box);
        self.b.seal_block(exit_box);
        if outermost {
            let mut mods: Vec<u16> = modified.iter().copied().collect();
            mods.sort_unstable();
            for slot in mods {
                let Some(&(ty, var)) = ctx.scalars.get(&slot) else {
                    return self.tbail_here();
                };
                let v = self.b.use_var(var);
                let word = match ty {
                    Ty::F64 => {
                        let bits = self.b.ins().bitcast(types::I64, bitcast_flags(), v);
                        self.canon_double(bits)
                    }
                    Ty::I64 => {
                        let in_range = self.int_in_range(v);
                        self.bail_unless_site(in_range, 34);
                        self.box_int(v)
                    }
                    Ty::Bool => self.bool_bits(v),
                };
                self.set_slot(slot as usize, word);
            }
        }
        self.b.ins().jump(after, &[]);

        if !outermost {
            self.b.switch_to_block(after);
            self.b.seal_block(after);
        }
    }

    /// Bail out of the typed loop to the VM (unreachable after validation;
    /// keeps the IR well-formed if an unexpected shape ever slips through).
    fn tbail_here(&mut self) {
        let dead = self.b.create_block();
        self.b.ins().jump(self.fallback, &[]);
        self.b.switch_to_block(dead);
        self.b.seal_block(dead);
    }

    /// Continue only when `ok` is true; otherwise bail to the VM.
    fn bail_unless(&mut self, ok: CValue) {
        self.bail_unless_site(ok, 0);
    }

    /// Like `bail_unless`, tagging the bail site for the debug log.
    fn bail_unless_site(&mut self, ok: CValue, site: i64) {
        let bad = self.b.ins().icmp_imm(IntCC::Equal, ok, 0);
        self.tguard(bad, site);
    }

    /// Like `guard`, tagging the bail site for the debug log.
    fn tguard(&mut self, cond: CValue, site: i64) {
        let cont = self.b.create_block();
        let fb = self.b.create_block();
        self.b.ins().brif(cond, fb, &[], cont, &[]);
        self.b.switch_to_block(fb);
        self.b.seal_block(fb);
        let id = self.b.ins().iconst(types::I64, site);
        self.call_void(self.helpers.bail, &[id]);
        self.b.ins().jump(self.fallback, &[]);
        self.b.switch_to_block(cont);
        self.b.seal_block(cont);
    }

    fn typed_cmp(&mut self, i: CValue, n: CValue, le: bool) -> CValue {
        if le {
            self.b.ins().icmp(IntCC::SignedLessThanOrEqual, i, n)
        } else {
            self.b.ins().icmp(IntCC::SignedLessThan, i, n)
        }
    }

    fn typed_check_bounds(&mut self, idx: CValue, len: CValue) {
        let neg = self.b.ins().icmp_imm(IntCC::SignedLessThan, idx, 0);
        let ge = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, idx, len);
        let oob = self.b.ins().bor(neg, ge);
        self.tguard(oob, 30);
    }

    fn typed_load_row(&mut self, desc: ObjDesc, idx: CValue) -> RowDesc {
        let off = self.b.ins().ishl_imm(idx, 3);
        let addr = self.b.ins().iadd(desc.ptr, off);
        let w = self.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
        let is_h = self.is_handle(w);
        self.bail_unless_site(is_h, 22);
        let cell = self.b.ins().band_imm(w, INT_PAYLOAD as i64);
        let tag = self.b.ins().load(types::I32, MemFlagsData::trusted(), cell, 0);
        let is_list = self.b.ins().icmp_imm(IntCC::Equal, tag, 1);
        let is_arr = self.b.ins().icmp_imm(IntCC::Equal, tag, 3);
        let known = self.b.ins().bor(is_list, is_arr);
        self.bail_unless_site(known, 23);
        let borrow = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell, 8);
        let neg = self.b.ins().icmp_imm(IntCC::SignedLessThan, borrow, 0);
        self.tguard(neg, 24);
        let ptr = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell, 16);
        let len = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell, 24);
        RowDesc { ptr, len, is_list }
    }

    /// Load a flat element as f64. List elements are float-checked; arrays
    /// are raw f64.
    fn typed_load_flat(&mut self, ptr: CValue, is_list: CValue, idx: CValue) -> CValue {
        let off = self.b.ins().ishl_imm(idx, 3);
        let addr = self.b.ins().iadd(ptr, off);
        let arr_blk = self.b.create_block();
        let list_blk = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(is_list, list_blk, &[], arr_blk, &[]);
        self.b.switch_to_block(arr_blk);
        self.b.seal_block(arr_blk);
        let f = self.b.ins().load(types::F64, MemFlagsData::trusted(), addr, 0);
        self.b.ins().jump(merge, &[f.into()]);
        self.b.switch_to_block(list_blk);
        self.b.seal_block(list_blk);
        let w = self.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
        let hi = self.b.ins().ushr_imm(w, 48);
        let is_f = self.b.ins().icmp_imm(IntCC::UnsignedLessThan, hi, 0xFFF1);
        self.bail_unless_site(is_f, 31);
        let f2 = self.b.ins().bitcast(types::F64, bitcast_flags(), w);
        self.b.ins().jump(merge, &[f2.into()]);
        self.b.switch_to_block(merge);
        let res = self.b.append_block_param(merge, types::F64);
        self.b.seal_block(merge);
        res
    }

    fn emit_stmts(&mut self, stmts: &[Stmt], ctx: &mut TCtx) {
        for s in stmts {
            self.emit_stmt(s, ctx);
        }
    }

    fn emit_stmt(&mut self, s: &Stmt, ctx: &mut TCtx) {
        match s {
            Stmt::Assign { target, value, .. } => {
                let Some(&slot) = ctx.slot_of.get(target) else {
                    return self.tbail_here();
                };
                let tv = self.emit_expr(value, ctx);
                let Some(&(ty, var)) = ctx.scalars.get(&slot) else {
                    return self.tbail_here();
                };
                let v = match (ty, tv) {
                    (Ty::F64, TV::F64(v)) => v,
                    (Ty::I64, TV::I64(v)) => v,
                    (Ty::Bool, TV::Bool(v)) => v,
                    _ => return self.tbail_here(),
                };
                self.b.def_var(var, v);
            }
            Stmt::IndexAssign { obj, index, value, span } => {
                let Expr::Name { name, .. } = obj else {
                    return self.tbail_here();
                };
                let Some(&slot) = ctx.slot_of.get(name) else {
                    return self.tbail_here();
                };
                let Some(&desc) = ctx.objs.get(&slot) else {
                    return self.tbail_here();
                };
                if desc.rows {
                    return self.tbail_here();
                }
                let idx = match self.emit_expr(index, ctx) {
                    TV::I64(v) => v,
                    _ => return self.tbail_here(),
                };
                let val = match self.emit_expr(value, ctx) {
                    TV::F64(v) => v,
                    _ => return self.tbail_here(),
                };
                if !ctx.checked.contains(&(span.start, span.end)) {
                    self.typed_check_bounds(idx, desc.len);
                    ctx.bounds_checked += 1;
                }
                let bits = self.b.ins().bitcast(types::I64, bitcast_flags(), val);
                let cb = self.canon_double(bits);
                let off = self.b.ins().ishl_imm(idx, 3);
                let addr = self.b.ins().iadd(desc.ptr, off);
                self.b.ins().store(MemFlagsData::trusted(), cb, addr, 0);
            }
            Stmt::If { arms, else_body, .. } => {
                let end_blk = self.b.create_block();
                for arm in arms {
                    let c = match self.emit_expr(&arm.cond, ctx) {
                        TV::Bool(v) => v,
                        _ => return self.tbail_here(),
                    };
                    let then_blk = self.b.create_block();
                    let next_blk = self.b.create_block();
                    self.b.ins().brif(c, then_blk, &[], next_blk, &[]);
                    self.b.switch_to_block(then_blk);
                    self.b.seal_block(then_blk);
                    self.emit_stmts(&arm.body, ctx);
                    self.b.ins().jump(end_blk, &[]);
                    self.b.switch_to_block(next_blk);
                    self.b.seal_block(next_blk);
                }
                if let Some(eb) = else_body {
                    self.emit_stmts(eb, ctx);
                }
                self.b.ins().jump(end_blk, &[]);
                self.b.seal_block(end_blk);
                self.b.switch_to_block(end_blk);
            }
            Stmt::While { cond, body, .. } => {
                let Expr::Binary { left, right, .. } = cond else {
                    return self.tbail_here();
                };
                let (Expr::Name { name: i_name, .. }, Expr::Name { name: n_name, .. }) =
                    (left.as_ref(), right.as_ref())
                else {
                    return self.tbail_here();
                };
                let (Some(&inner_i), Some(&inner_n)) =
                    (ctx.slot_of.get(i_name), ctx.slot_of.get(n_name))
                else {
                    return self.tbail_here();
                };
                if !body.last().is_some_and(|s| is_inc_stmt(s, i_name)) {
                    return self.tbail_here();
                }
                let body_noinc = &body[..body.len() - 1];
                let mut inner_mod = HashSet::new();
                if !modified_slots(body_noinc, &ctx.slot_of, &mut inner_mod) {
                    return self.tbail_here();
                }
                if inner_mod.contains(&inner_i) || inner_mod.contains(&inner_n) {
                    return self.tbail_here();
                }
                inner_mod.insert(inner_i);
                let mut inner_written = HashSet::new();
                written_objs(body_noinc, &ctx.slot_of, &mut inner_written);
                self.emit_typed_loop(
                    cond,
                    body_noinc,
                    ctx,
                    &inner_mod,
                    &inner_written,
                    None,
                    i_name,
                    n_name,
                );
            }
            Stmt::Expr { expr } => {
                let _ = self.emit_expr(expr, ctx);
            }
            Stmt::Pass { .. } => {}
            Stmt::Return { .. } | Stmt::Def { .. } => self.tbail_here(),
        }
    }

    fn emit_expr(&mut self, e: &Expr, ctx: &mut TCtx) -> TV {
        match e {
            Expr::Int { value, .. } => {
                let c = self.b.ins().iconst(types::I64, *value);
                TV::I64(c)
            }
            Expr::Float { value, .. } => TV::F64(self.b.ins().f64const(*value)),
            Expr::Bool { value, .. } => {
                TV::Bool(self.b.ins().iconst(types::I8, if *value { 1 } else { 0 }))
            }
            Expr::Name { name, .. } => {
                let Some(&slot) = ctx.slot_of.get(name) else {
                    self.tbail_here();
                    return TV::I64(self.b.ins().iconst(types::I64, 0));
                };
                let Some(&(ty, var)) = ctx.scalars.get(&slot) else {
                    self.tbail_here();
                    return TV::I64(self.b.ins().iconst(types::I64, 0));
                };
                let v = self.b.use_var(var);
                match ty {
                    Ty::F64 => TV::F64(v),
                    Ty::I64 => TV::I64(v),
                    Ty::Bool => TV::Bool(v),
                }
            }
            Expr::Unary { op, expr, .. } => match op {
                UnOp::Neg => match self.emit_expr(expr, ctx) {
                    TV::F64(v) => TV::F64(self.b.ins().fneg(v)),
                    TV::I64(v) => {
                        let zero = self.b.ins().iconst(types::I64, 0);
                        let (r, ov) = self.b.ins().ssub_overflow(zero, v);
                        self.tguard(ov, 33);
                        TV::I64(r)
                    }
                    other => other,
                },
                UnOp::Not => match self.emit_expr(expr, ctx) {
                    TV::Bool(v) => TV::Bool(self.b.ins().icmp_imm(IntCC::Equal, v, 0)),
                    other => other,
                },
            },
            Expr::Binary { op, left, right, .. } => self.emit_binary(*op, left, right, ctx),
            Expr::Index { obj, index, span } => {
                if let Some(r) = ctx.rows.get(&(span.start, span.end)) {
                    return TV::Row(*r);
                }
                let idx = match self.emit_expr(index, ctx) {
                    TV::I64(v) => v,
                    _ => {
                        self.tbail_here();
                        return TV::F64(self.b.ins().f64const(0.0));
                    }
                };
                match obj.as_ref() {
                    Expr::Name { name, .. } => {
                        let Some(&slot) = ctx.slot_of.get(name) else {
                            self.tbail_here();
                            return TV::F64(self.b.ins().f64const(0.0));
                        };
                        let Some(&desc) = ctx.objs.get(&slot) else {
                            self.tbail_here();
                            return TV::F64(self.b.ins().f64const(0.0));
                        };
                        if desc.rows {
                            if !ctx.checked.contains(&(span.start, span.end)) {
                                self.typed_check_bounds(idx, desc.len);
                                ctx.bounds_checked += 1;
                            }
                            // Only preheader-hoisted rows are cached; a row
                            // loaded in the body is re-emitted per copy.
                            TV::Row(self.typed_load_row(desc, idx))
                        } else {
                            if !ctx.checked.contains(&(span.start, span.end)) {
                                self.typed_check_bounds(idx, desc.len);
                                ctx.bounds_checked += 1;
                            }
                            TV::F64(self.typed_load_flat(desc.ptr, desc.is_list, idx))
                        }
                    }
                    Expr::Index { .. } => {
                        let row = match self.emit_expr(obj, ctx) {
                            TV::Row(r) => r,
                            _ => {
                                self.tbail_here();
                                return TV::F64(self.b.ins().f64const(0.0));
                            }
                        };
                        if !ctx.checked.contains(&(span.start, span.end)) {
                            self.typed_check_bounds(idx, row.len);
                            ctx.bounds_checked += 1;
                        }
                        TV::F64(self.typed_load_flat(row.ptr, row.is_list, idx))
                    }
                    _ => {
                        self.tbail_here();
                        TV::F64(self.b.ins().f64const(0.0))
                    }
                }
            }
            Expr::Call { name, args, .. } => {
                if args.len() != 1 {
                    self.tbail_here();
                    return TV::F64(self.b.ins().f64const(0.0));
                }
                let x = match self.emit_expr(&args[0], ctx) {
                    TV::F64(v) => v,
                    _ => {
                        self.tbail_here();
                        return TV::F64(self.b.ins().f64const(0.0));
                    }
                };
                let bits = self.b.ins().bitcast(types::I64, bitcast_flags(), x);
                let which = if name == "exp" { self.helpers.exp } else { self.helpers.sqrt };
                let r = self.call(which, &[bits]);
                self.guard_err(r);
                TV::F64(self.b.ins().bitcast(types::F64, bitcast_flags(), r))
            }
            _ => {
                self.tbail_here();
                TV::I64(self.b.ins().iconst(types::I64, 0))
            }
        }
    }

    fn emit_binary(&mut self, op: BinOp, left: &Expr, right: &Expr, ctx: &mut TCtx) -> TV {
        match op {
            BinOp::And | BinOp::Or => {
                let (TV::Bool(a), TV::Bool(b)) =
                    (self.emit_expr(left, ctx), self.emit_expr(right, ctx))
                else {
                    self.tbail_here();
                    return TV::Bool(self.b.ins().iconst(types::I8, 0));
                };
                let r = if op == BinOp::And {
                    self.b.ins().band(a, b)
                } else {
                    self.b.ins().bor(a, b)
                };
                return TV::Bool(r);
            }
            BinOp::Eq | BinOp::Ne => {
                // Bool equality first; numeric handled below.
                let l = self.emit_expr(left, ctx);
                let r = self.emit_expr(right, ctx);
                if let (TV::Bool(a), TV::Bool(b)) = (l, r) {
                    let cc = if op == BinOp::Eq { IntCC::Equal } else { IntCC::NotEqual };
                    return TV::Bool(self.b.ins().icmp(cc, a, b));
                }
                return self.emit_numeric_binop(op, l, r, left, right);
            }
            _ => {}
        }
        let l = self.emit_expr(left, ctx);
        let r = self.emit_expr(right, ctx);
        self.emit_numeric_binop(op, l, r, left, right)
    }

    fn emit_numeric_binop(
        &mut self,
        op: BinOp,
        l: TV,
        r: TV,
        left: &Expr,
        right: &Expr,
    ) -> TV {
        // Promote an exact integer literal operand to f64.
        let (l, r) = match (l, r) {
            (TV::F64(a), TV::I64(_)) if is_exact_int_lit(right) => {
                let f = self.b.ins().f64const(int_lit_f64(right));
                (TV::F64(a), TV::F64(f))
            }
            (TV::I64(_), TV::F64(b)) if is_exact_int_lit(left) => {
                let f = self.b.ins().f64const(int_lit_f64(left));
                (TV::F64(f), TV::F64(b))
            }
            (a, b) => (a, b),
        };
        let is_cmp = matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        );
        if is_cmp {
            match (l, r) {
                (TV::F64(a), TV::F64(b)) => {
                    let fcc = match op {
                        BinOp::Eq => FloatCC::Equal,
                        BinOp::Ne => FloatCC::NotEqual,
                        BinOp::Lt => FloatCC::LessThan,
                        BinOp::Le => FloatCC::LessThanOrEqual,
                        BinOp::Gt => FloatCC::GreaterThan,
                        _ => FloatCC::GreaterThanOrEqual,
                    };
                    TV::Bool(self.b.ins().fcmp(fcc, a, b))
                }
                (TV::I64(a), TV::I64(b)) => {
                    let icc = match op {
                        BinOp::Eq => IntCC::Equal,
                        BinOp::Ne => IntCC::NotEqual,
                        BinOp::Lt => IntCC::SignedLessThan,
                        BinOp::Le => IntCC::SignedLessThanOrEqual,
                        BinOp::Gt => IntCC::SignedGreaterThan,
                        _ => IntCC::SignedGreaterThanOrEqual,
                    };
                    TV::Bool(self.b.ins().icmp(icc, a, b))
                }
                _ => {
                    self.tbail_here();
                    TV::Bool(self.b.ins().iconst(types::I8, 0))
                }
            }
        } else {
            match (op, l, r) {
                (BinOp::Add, TV::F64(a), TV::F64(b)) => TV::F64(self.b.ins().fadd(a, b)),
                (BinOp::Sub, TV::F64(a), TV::F64(b)) => TV::F64(self.b.ins().fsub(a, b)),
                (BinOp::Mul, TV::F64(a), TV::F64(b)) => TV::F64(self.b.ins().fmul(a, b)),
                (BinOp::Div, TV::F64(a), TV::F64(b)) => {
                    let zero = self.b.ins().f64const(0.0);
                    let isz = self.b.ins().fcmp(FloatCC::Equal, b, zero);
                    self.tguard(isz, 32);
                    TV::F64(self.b.ins().fdiv(a, b))
                }
                (BinOp::Add, TV::I64(a), TV::I64(b)) => {
                    let (r, ov) = self.b.ins().sadd_overflow(a, b);
                    self.tguard(ov, 33);
                    TV::I64(r)
                }
                (BinOp::Sub, TV::I64(a), TV::I64(b)) => {
                    let (r, ov) = self.b.ins().ssub_overflow(a, b);
                    self.tguard(ov, 33);
                    TV::I64(r)
                }
                (BinOp::Mul, TV::I64(a), TV::I64(b)) => {
                    let (r, ov) = self.b.ins().smul_overflow(a, b);
                    self.tguard(ov, 33);
                    TV::I64(r)
                }
                _ => {
                    self.tbail_here();
                    TV::I64(self.b.ins().iconst(types::I64, 0))
                }
            }
        }
    }
}

fn int_lit_f64(e: &Expr) -> f64 {
    match e {
        Expr::Int { value, .. } => *value as f64,
        _ => 0.0,
    }
}

/// Find the AST `while` statement whose condition span matches `span`.
fn find_while(body: &[Stmt], span: Span) -> Option<(Expr, Vec<Stmt>)> {
    for s in body {
        match s {
            Stmt::While { cond, body, .. } => {
                if cond.span() == span {
                    return Some((cond.clone(), body.clone()));
                }
                if let Some(found) = find_while(body, span) {
                    return Some(found);
                }
            }
            Stmt::If { arms, else_body, .. } => {
                for arm in arms {
                    if let Some(found) = find_while(&arm.body, span) {
                        return Some(found);
                    }
                }
                if let Some(b) = else_body {
                    if let Some(found) = find_while(b, span) {
                        return Some(found);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// N1 gate: `HELIX_NO_TYPED_LOOPS=1` disables the typed counted-loop
/// lowering so the boxed native loop runs instead (A/B and differential
/// checks; results are identical).
pub(super) fn typed_loops_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_NO_TYPED_LOOPS").is_none())
}
