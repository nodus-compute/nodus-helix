//! The tree-walking evaluator: the executable specification for Helix.
//!
//! Every construct is evaluated directly against the AST. Contract clauses
//! are checked here (and, identically, in the VM): `requires` when a function
//! is entered, `ensures` at every return point, with `old(x)` snapshots of
//! parameter values taken before the body runs.

use crate::ast::*;
use crate::builtins;
use crate::error::{err, ClauseKind, ContractInfo, ErrorKind};
use crate::span::Span;
use crate::value::Value;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

/// Execution limits shared by both backends (safety nets, not semantics).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_call_depth: usize,
    pub max_steps: u64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_call_depth: 64,
            max_steps: 50_000_000,
        }
    }
}

/// Shared print sink re-exported from `builtins` for convenience.
pub use crate::builtins::SharedSink;

pub fn collecting_sink() -> (SharedSink, Rc<RefCell<Vec<String>>>) {
    let buf: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
    let sink_buf = buf.clone();
    let sink: SharedSink = Rc::new(RefCell::new(move |s: &str| {
        sink_buf.borrow_mut().push(s.to_string());
    }));
    (sink, buf)
}

pub enum Flow {
    Normal,
    Return(Value),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Module,
    Function,
    Contract,
}

/// One activation: locals, binder shadow stack, contract payload.
pub struct Frame {
    mode: Mode,
    locals: HashMap<String, Value>,
    /// Function mode: names assigned anywhere in the body (locals by rule).
    /// The interpreter resolves locals by direct map hit; the compiler uses
    /// the same set to allocate slots. Kept for parity and debugging.
    #[allow(dead_code)]
    assigned: Option<BTreeSet<String>>,
    /// Binder variables (`sum`/`forall`/`maxof`), innermost last.
    shadows: Vec<(String, Value)>,
    /// Contract mode: `old(x)` snapshots and the owning function's name.
    old: Option<HashMap<String, Value>>,
    fname: Option<String>,
}

impl Frame {
    fn module() -> Frame {
        Frame {
            mode: Mode::Module,
            locals: HashMap::new(),
            assigned: None,
            shadows: Vec::new(),
            old: None,
            fname: None,
        }
    }
}

pub struct Interp<'src> {
    pub src: &'src str,
    pub filename: String,
    pub limits: Limits,
    pub sink: SharedSink,

    globals: HashMap<String, Value>,
    functions: HashMap<String, Rc<FunctionDef>>,
    steps: u64,
    depth: usize,
    /// >0 while a contract clause is being evaluated (user calls forbidden).
    contract_depth: usize,
    /// Clauses a same-compile Z3 discharge proved: their runtime checks are
    /// compiled out (the proof replaces the check).
    verified: crate::verify::VerifiedClauses,
}

type IResult<T> = Result<T, crate::error::HelixError>;

impl<'src> Interp<'src> {
    pub fn new(src: &'src str, filename: String, limits: Limits, sink: SharedSink) -> Interp<'src> {
        Interp {
            src,
            filename,
            limits,
            sink,
            globals: HashMap::new(),
            functions: HashMap::new(),
            steps: 0,
            depth: 0,
            contract_depth: 0,
            verified: crate::verify::VerifiedClauses::new(),
        }
    }

    pub fn with_verified(
        src: &'src str,
        filename: String,
        limits: Limits,
        sink: SharedSink,
        verified: crate::verify::VerifiedClauses,
    ) -> Interp<'src> {
        let mut interp = Interp::new(src, filename, limits, sink);
        interp.verified = verified;
        interp
    }

    pub fn run(&mut self, program: &Program) -> IResult<()> {
        let mut frame = Frame::module();
        for stmt in &program.items {
            self.exec_stmt(stmt, &mut frame)?;
        }
        Ok(())
    }

    fn tick(&mut self, span: Span) -> IResult<()> {
        self.steps += 1;
        if self.steps > self.limits.max_steps {
            return err(
                ErrorKind::StepBudget,
                span,
                "step budget exceeded (possible infinite loop)",
            );
        }
        Ok(())
    }

    // ---- statements ------------------------------------------------------

    fn exec_block(&mut self, stmts: &[Stmt], frame: &mut Frame) -> IResult<Flow> {
        for stmt in stmts {
            match self.exec_stmt(stmt, frame)? {
                Flow::Normal => {}
                ret => return Ok(ret),
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_stmt(&mut self, stmt: &Stmt, frame: &mut Frame) -> IResult<Flow> {
        self.tick(stmt_span_of(stmt))?;
        match stmt {
            Stmt::Expr { expr } => {
                self.eval(expr, frame)?;
                Ok(Flow::Normal)
            }
            Stmt::Assign { target, value, .. } => {
                let v = self.eval(value, frame)?;
                self.store_name(target, v, frame);
                Ok(Flow::Normal)
            }
            Stmt::IndexAssign { obj, index, value, span } => {
                let v = self.eval(value, frame)?;
                let obj_v = self.eval(obj, frame)?;
                let idx_v = self.eval(index, frame)?;
                crate::value::index_assign(&obj_v, &idx_v, v, *span)?;
                Ok(Flow::Normal)
            }
            Stmt::If { arms, else_body, .. } => {
                for arm in arms {
                    let cond = self.eval(&arm.cond, frame)?;
                    if cond.expect_bool(arm.cond.span(), "if condition")? {
                        return self.exec_block(&arm.body, frame);
                    }
                }
                if let Some(body) = else_body {
                    return self.exec_block(body, frame);
                }
                Ok(Flow::Normal)
            }
            Stmt::While { cond, body, .. } => {
                loop {
                    self.tick(cond.span())?;
                    let c = self.eval(cond, frame)?;
                    if !c.expect_bool(cond.span(), "while condition")? {
                        break;
                    }
                    match self.exec_block(body, frame)? {
                        Flow::Normal => {}
                        ret => return Ok(ret),
                    }
                }
                Ok(Flow::Normal)
            }
            Stmt::Def { func, .. } => {
                let rc = Rc::new(func.clone());
                self.functions.insert(func.name.clone(), rc);
                Ok(Flow::Normal)
            }
            Stmt::Return { value, .. } => {
                let v = match value {
                    Some(e) => self.eval(e, frame)?,
                    None => Value::None,
                };
                Ok(Flow::Return(v))
            }
            Stmt::Pass { .. } => Ok(Flow::Normal),
        }
    }

    // ---- name resolution ---------------------------------------------------

    fn load_name(&mut self, name: &str, frame: &Frame, span: Span) -> IResult<Value> {
        for (vname, v) in frame.shadows.iter().rev() {
            if vname == name {
                return Ok(v.clone());
            }
        }
        // Contract mode: the return value lives under `$result` and shadows
        // any parameter of the same name (matching the VM's slot layout).
        if frame.mode == Mode::Contract && name == "result" {
            if let Some(v) = frame.locals.get("$result") {
                return Ok(v.clone());
            }
            if let Some(v) = frame.locals.get(name) {
                return Ok(v.clone());
            }
            return err(
                ErrorKind::Name,
                span,
                "'result' names the return value and is only available in ensures clauses",
            );
        }
        if let Some(v) = frame.locals.get(name) {
            return Ok(v.clone());
        }
        if frame.mode == Mode::Contract {
            if let Some(old) = &frame.old {
                if let Some(v) = old.get(name) {
                    return Ok(v.clone());
                }
            }
        }
        if self.functions.contains_key(name) {
            return err(
                ErrorKind::Type,
                span,
                format!("function '{name}' cannot be used as a value; functions are not first-class"),
            );
        }
        if let Some(v) = self.globals.get(name) {
            return Ok(v.clone());
        }
        if builtins::lookup(name).is_some() {
            return err(
                ErrorKind::Type,
                span,
                format!("builtin '{name}' cannot be used as a value; call it"),
            );
        }
        let is_local = frame.mode == Mode::Function
            && (frame.locals.contains_key(name)
                || frame
                    .assigned
                    .as_ref()
                    .map_or(false, |a| a.contains(name)));
        let mut cands: Vec<&str> = Vec::new();
        if is_local {
            cands.extend(
                frame
                    .locals
                    .keys()
                    .map(|s| s.as_str())
                    .filter(|s| !s.starts_with('$')),
            );
            if let Some(a) = &frame.assigned {
                cands.extend(a.iter().map(|s| s.as_str()));
            }
        } else {
            cands.extend(self.functions.keys().map(|s| s.as_str()));
            cands.extend(self.globals.keys().map(|s| s.as_str()));
            cands.extend(builtins::BUILTIN_NAMES.iter().map(|(n, _)| *n));
        }
        let mut e = crate::error::HelixError::new(
            ErrorKind::Name,
            span,
            format!("name '{name}' is not defined"),
        );
        if let Some(s) = crate::error::suggest_name(name, cands) {
            e = e.with_help(format!("did you mean '{s}'?"));
        }
        Err(e)
    }

    fn store_name(&mut self, name: &str, value: Value, frame: &mut Frame) {
        match frame.mode {
            Mode::Module => {
                // Rebinding a module name releases any function bound to it.
                self.functions.remove(name);
                self.globals.insert(name.to_string(), value);
            }
            _ => {
                frame.locals.insert(name.to_string(), value);
            }
        }
    }

    // ---- expressions -----------------------------------------------------

    fn eval(&mut self, expr: &Expr, frame: &mut Frame) -> IResult<Value> {
        self.tick(expr.span())?;
        match expr {
            Expr::Int { value, .. } => Ok(Value::Int(*value)),
            Expr::Float { value, .. } => Ok(Value::Float(*value)),
            Expr::Bool { value, .. } => Ok(Value::Bool(*value)),
            Expr::None_ { .. } => Ok(Value::None),
            Expr::Str { value, .. } => Ok(Value::Str(value.as_str().into())),
            Expr::Name { name, span } => self.load_name(name, frame, *span),
            Expr::List { items, .. } => {
                let mut vals = Vec::with_capacity(items.len());
                for item in items {
                    vals.push(self.eval(item, frame)?);
                }
                Ok(Value::list(vals))
            }
            Expr::Unary { op, expr, span } => {
                let v = self.eval(expr, frame)?;
                crate::value::unary(*op, &v, *span)
            }
            Expr::Binary { op, left, right, span } => match op {
                BinOp::And => {
                    let l = self.eval(left, frame)?;
                    if !l.expect_bool(left.span(), "left operand of 'and'")? {
                        return Ok(Value::Bool(false));
                    }
                    let r = self.eval(right, frame)?;
                    Ok(Value::Bool(r.expect_bool(right.span(), "right operand of 'and'")?))
                }
                BinOp::Or => {
                    let l = self.eval(left, frame)?;
                    if l.expect_bool(left.span(), "left operand of 'or'")? {
                        return Ok(Value::Bool(true));
                    }
                    let r = self.eval(right, frame)?;
                    Ok(Value::Bool(r.expect_bool(right.span(), "right operand of 'or'")?))
                }
                BinOp::Implies => {
                    let l = self.eval(left, frame)?;
                    if !l.expect_bool(left.span(), "left operand of 'implies'")? {
                        return Ok(Value::Bool(true));
                    }
                    let r = self.eval(right, frame)?;
                    Ok(Value::Bool(r.expect_bool(right.span(), "right operand of 'implies'")?))
                }
                _ => {
                    let l = self.eval(left, frame)?;
                    let r = self.eval(right, frame)?;
                    crate::value::binop(*op, &l, &r, *span)
                }
            },
            Expr::Call { name, args, span } => {
                let mut vals = Vec::with_capacity(args.len());
                for arg in args {
                    vals.push(self.eval(arg, frame)?);
                }
                self.call_name(name, vals, *span, frame)
            }
            Expr::Index { obj, index, span } => {
                let o = self.eval(obj, frame)?;
                let i = self.eval(index, frame)?;
                crate::value::index_value(&o, &i, *span)
            }
            Expr::Old { name, span } => {
                if let Some(old) = &frame.old {
                    if let Some(v) = old.get(name) {
                        return Ok(v.clone());
                    }
                    let fname = frame.fname.clone().unwrap_or_default();
                    return err(
                        ErrorKind::Name,
                        *span,
                        format!(
                            "old({name}) refers to '{name}', which is not a parameter of '{fname}'"
                        ),
                    );
                }
                err(
                    ErrorKind::Name,
                    *span,
                    format!("old({name}) is only available in ensures clauses"),
                )
            }
            Expr::Forall { var, lo, hi, body, span } => {
                self.eval_forall(var, lo, hi, body, *span, frame)
            }
            Expr::Sum { var, lo, hi, body, span } => self.eval_sum(var, lo, hi, body, *span, frame),
            Expr::MaxOf { var, lo, hi, body, span } => {
                self.eval_maxof(var, lo, hi, body, *span, frame)
            }
            Expr::ListComp { expr, var, iter, cond, span } => {
                self.eval_listcomp(expr, var, iter, cond.as_deref(), *span, frame)
            }
        }
    }

    fn eval_listcomp(
        &mut self,
        elem: &Expr,
        var: &str,
        iter: &Expr,
        cond: Option<&Expr>,
        span: Span,
        frame: &mut Frame,
    ) -> IResult<Value> {
        let it = self.eval(iter, frame)?;
        let items: Vec<Value> = match it.with_list(|items| items.to_vec()) {
            Some(items) => items,
            None => {
                return err(
                    ErrorKind::Type,
                    span,
                    format!("list comprehension expects a list, got {}", it.type_name()),
                )
            }
        };
        let mut acc = Vec::new();
        for item in items {
            self.tick(span)?;
            frame.shadows.push((var.to_string(), item));
            let keep = match cond {
                Some(c) => match self.eval(c, frame) {
                    Ok(cv) => match cv.expect_bool(c.span(), "if condition") {
                        Ok(b) => b,
                        Err(e) => {
                            frame.shadows.pop();
                            return Err(e);
                        }
                    },
                    Err(e) => {
                        frame.shadows.pop();
                        return Err(e);
                    }
                },
                None => true,
            };
            if keep {
                match self.eval(elem, frame) {
                    Ok(v) => acc.push(v),
                    Err(e) => {
                        frame.shadows.pop();
                        return Err(e);
                    }
                }
            }
            frame.shadows.pop();
        }
        Ok(Value::list(acc))
    }

    fn eval_range(
        &mut self,
        lo: &Expr,
        hi: &Expr,
        frame: &mut Frame,
    ) -> IResult<(i64, i64)> {
        let lo_v = self.eval(lo, frame)?;
        let hi_v = self.eval(hi, frame)?;
        let lo_i = lo_v
            .as_i64()
            .ok_or_else(|| {
                crate::error::HelixError::new(
                    ErrorKind::Type,
                    lo.span(),
                    format!("range bound must be an int, got {}", lo_v.type_name()),
                )
            })?;
        let hi_i = hi_v
            .as_i64()
            .ok_or_else(|| {
                crate::error::HelixError::new(
                    ErrorKind::Type,
                    hi.span(),
                    format!("range bound must be an int, got {}", hi_v.type_name()),
                )
            })?;
        Ok((lo_i, hi_i))
    }

    fn eval_forall(
        &mut self,
        var: &str,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
        span: Span,
        frame: &mut Frame,
    ) -> IResult<Value> {
        let (lo_i, hi_i) = self.eval_range(lo, hi, frame)?;
        let mut i = lo_i;
        while i < hi_i {
            self.tick(span)?;
            frame.shadows.push((var.to_string(), Value::Int(i)));
            let v = self.eval(body, frame);
            frame.shadows.pop();
            let v = v?;
            if !v.expect_bool(body.span(), "forall body")? {
                return Ok(Value::Bool(false)); // early exit, exactly as the VM compiles it
            }
            i = bump_binder_index(i, span)?;
        }
        Ok(Value::Bool(true))
    }

    fn eval_sum(
        &mut self,
        var: &str,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
        _span: Span,
        frame: &mut Frame,
    ) -> IResult<Value> {
        let (lo_i, hi_i) = self.eval_range(lo, hi, frame)?;
        let mut acc = Value::Int(0);
        let mut i = lo_i;
        while i < hi_i {
            self.tick(_span)?;
            frame.shadows.push((var.to_string(), Value::Int(i)));
            let v = self.eval(body, frame);
            frame.shadows.pop();
            let v = v?;
            acc = crate::value::binop(BinOp::Add, &acc, &v, body.span())?;
            i = bump_binder_index(i, _span)?;
        }
        Ok(acc)
    }

    fn eval_maxof(
        &mut self,
        var: &str,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
        span: Span,
        frame: &mut Frame,
    ) -> IResult<Value> {
        let (lo_i, hi_i) = self.eval_range(lo, hi, frame)?;
        if lo_i >= hi_i {
            return err(
                ErrorKind::Type,
                span,
                "maxof() over an empty range has no maximum; the surrounding requires clause must guarantee lo < hi",
            );
        }
        let mut best: Option<Value> = None;
        let mut i = lo_i;
        while i < hi_i {
            self.tick(span)?;
            frame.shadows.push((var.to_string(), Value::Int(i)));
            let v = self.eval(body, frame);
            frame.shadows.pop();
            let v = v?;
            best = Some(match best {
                None => v,
                Some(b) => {
                    let bigger = crate::value::binop(BinOp::Gt, &v, &b, body.span())?;
                    if bigger.expect_bool(body.span(), "maxof body comparison")? {
                        v
                    } else {
                        b
                    }
                }
            });
            i = bump_binder_index(i, span)?;
        }
        Ok(best.unwrap())
    }

    // ---- calls and contracts ---------------------------------------------

    fn call_name(&mut self, name: &str, args: Vec<Value>, span: Span, _frame: &mut Frame) -> IResult<Value> {
        if let Some(id) = builtins::lookup(name) {
            return builtins::call(id, &args, span, &self.sink);
        }
        if let Some(func) = self.functions.get(name).cloned() {
            if self.contract_depth > 0 {
                return err(
                    ErrorKind::Type,
                    span,
                    format!(
                        "user-defined functions may not be called inside contract expressions: '{name}'"
                    ),
                );
            }
            return self.call_function(&func, &args, span);
        }
        if self.globals.contains_key(name) {
            return err(
                ErrorKind::Type,
                span,
                format!("'{name}' is not a function and cannot be called"),
            );
        }
        let mut cands: Vec<&str> = self.functions.keys().map(|s| s.as_str()).collect();
        cands.extend(builtins::BUILTIN_NAMES.iter().map(|(n, _)| *n));
        let mut e = crate::error::HelixError::new(
            ErrorKind::Name,
            span,
            format!("unknown function '{name}'"),
        );
        if let Some(s) = crate::error::suggest_name(name, cands) {
            e = e.with_help(format!("did you mean '{s}'?"));
        }
        Err(e)
    }

    fn call_function(&mut self, func: &Rc<FunctionDef>, args: &[Value], span: Span) -> IResult<Value> {
        if args.len() != func.params.len() {
            return err(
                ErrorKind::Type,
                span,
                format!(
                    "{}() takes {} argument(s), found {}",
                    func.name,
                    func.params.len(),
                    args.len()
                ),
            );
        }
        self.depth += 1;
        if self.depth > self.limits.max_call_depth {
            self.depth -= 1;
            return err(
                ErrorKind::Recursion,
                span,
                format!(
                    "recursion limit exceeded ({} nested calls) calling '{}'",
                    self.limits.max_call_depth, func.name
                ),
            );
        }

        let mut locals: HashMap<String, Value> = HashMap::new();
        for (p, v) in func.params.iter().zip(args.iter()) {
            locals.insert(p.clone(), v.clone());
        }

        // Snapshot parameter values for old() when a runtime-checked ensures
        // clause exists (a fully VERIFIED ensures set is compiled out).
        let has_ensures = func.ensures().enumerate().any(|(ordinal, _)| {
            !self.verified.is_verified(&func.name, ClauseKind::Ensures, ordinal + 1)
        });
        let old_snapshots: Option<HashMap<String, Value>> = if has_ensures {
            Some(
                args.iter()
                    .zip(func.params.iter())
                    .map(|(v, p)| (p.clone(), v.deep_clone()))
                    .collect(),
            )
        } else {
            None
        };

        // Check requires clauses, in source order. `old()` is unavailable
        // here: it snapshots for ensures clauses only.
        for (ordinal, clause) in func.requires().enumerate() {
            if self.verified.is_verified(&func.name, ClauseKind::Requires, ordinal + 1) {
                continue;
            }
            let outcome = self.eval_contract(clause, &locals, None, None, &func.name);
            match outcome {
                Ok(true) => {}
                Ok(false) => {
                    self.depth -= 1;
                    return Err(self.contract_error(func, ClauseKind::Requires, ordinal, clause));
                }
                Err(e) => {
                    self.depth -= 1;
                    return Err(e);
                }
            }
        }

        // Run the body in a fresh frame. Assigned names are locals; other
        // names resolve to module globals, then builtins.
        let assigned = collect_assigned_names(&func.body);
        let mut frame = Frame {
            mode: Mode::Function,
            locals,
            assigned: Some(assigned),
            shadows: Vec::new(),
            old: None,
            fname: Some(func.name.clone()),
        };
        let flow = self.exec_block(&func.body, &mut frame);
        let result = match flow {
            Ok(Flow::Return(v)) => v,
            Ok(Flow::Normal) => Value::None,
            Err(e) => {
                self.depth -= 1;
                return Err(e);
            }
        };

        // Check ensures clauses at every return point, in source order.
        // Contracts see the function's interface only: parameters with their
        // current (possibly rebound) values, `result`, and `old()` snapshots
        // — never other locals. The VM compiles the same visibility.
        if let Some(snaps) = old_snapshots.as_ref() {
            let param_values: HashMap<String, Value> = func
                .params
                .iter()
                .map(|p| (p.clone(), frame.locals.get(p).cloned().unwrap_or(Value::None)))
                .collect();
            for (ordinal, clause) in func.ensures().enumerate() {
                if self.verified.is_verified(&func.name, ClauseKind::Ensures, ordinal + 1) {
                    continue;
                }
                match self.eval_contract(clause, &param_values, Some(&result), Some(snaps), &func.name) {
                    Ok(true) => {}
                    Ok(false) => {
                        self.depth -= 1;
                        return Err(self.contract_error(func, ClauseKind::Ensures, ordinal, clause));
                    }
                    Err(e) => {
                        self.depth -= 1;
                        return Err(e);
                    }
                }
            }
        }

        self.depth -= 1;
        Ok(result)
    }

    fn contract_error(
        &self,
        func: &FunctionDef,
        kind: ClauseKind,
        ordinal: usize,
        clause: &ContractClause,
    ) -> crate::error::HelixError {
        let expr_text = self
            .src
            .get(clause.expr_span.start..clause.expr_span.end)
            .unwrap_or("<expr>")
            .trim()
            .to_string();
        crate::error::HelixError::new(
            ErrorKind::Contract,
            clause.expr_span,
            format!(
                "{} #{} of '{}' failed: {} is false",
                kind.as_str(),
                ordinal + 1,
                func.name,
                expr_text
            ),
        )
        .with_contract(ContractInfo {
            function: func.name.clone(),
            clause: kind,
            ordinal: ordinal + 1,
            expr_text,
        })
    }

    /// Evaluate one contract clause. Visible names: parameters, `result`
    /// (ensures only), `old(param)` snapshots (ensures only), module globals,
    /// builtins. User-defined functions may not be called from contracts.
    fn eval_contract(
        &mut self,
        clause: &ContractClause,
        params: &HashMap<String, Value>,
        result: Option<&Value>,
        old_snapshots: Option<&HashMap<String, Value>>,
        fname: &str,
    ) -> IResult<bool> {
        let mut frame = Frame {
            mode: Mode::Contract,
            locals: params.clone(),
            assigned: None,
            shadows: Vec::new(),
            old: None,
            fname: Some(fname.to_string()),
        };
        if let Some(r) = result {
            frame.locals.insert("$result".to_string(), r.clone());
        }
        frame.old = old_snapshots.cloned();
        self.contract_depth += 1;
        let outcome = self.eval(&clause.expr, &mut frame);
        self.contract_depth -= 1;
        let v = outcome?;
        v.expect_bool(clause.expr_span, "contract condition")
    }
}

/// Increment a binder's loop variable, matching the VM's `Const 1; Add`
/// sequence exactly (same overflow error, same span).
fn bump_binder_index(i: i64, span: Span) -> IResult<i64> {
    match i.checked_add(1) {
        Some(next) => Ok(next),
        None => err(ErrorKind::Overflow, span, "integer overflow in '+'"),
    }
}

fn stmt_span_of(stmt: &Stmt) -> Span {    match stmt {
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
