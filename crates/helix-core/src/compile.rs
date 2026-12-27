//! Bytecode compiler: AST → chunks for the stack VM.
//!
//! The instruction set is deliberately small (36 opcodes). Contract clauses
//! compile into their own chunks, executed in a prologue (`requires`) and at
//! every `Ret` (`ensures`), so the VM enforces exactly what the evaluator
//! enforces, at exactly the same program points, with the same error spans.
//!
//! Naming rules shared with the evaluator:
//! * module scope: all names are dynamic (`LoadName`/`StoreName` against the
//!   globals map),
//! * function scope: assigned names are slots (`LoadLocal`/`StoreLocal`);
//!   other names fall back to `LoadName` (globals, then builtins),
//! * binder variables (`sum`/`forall`/`maxof`) get fresh temp slots and
//!   shadow by scope depth, innermost first,
//! * functions register themselves at their `def` statement (`MakeFunc`),
//!   so a call that textually precedes its definition fails exactly where
//!   the evaluator fails.
//!
//! Operand-order notes:
//! * `a[i] = v` compiles RHS first (`v`, then `a`, then `i`), matching the
//!   evaluator's evaluation order, so error spans agree.
//! * `and`/`or`/`implies` type-check each operand with `BoolCheck` before
//!   branching, matching the evaluator's strict-bool rule.

use crate::ast::*;
use crate::error::ClauseKind;
use crate::span::Span;
use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

// ---------------------------------------------------------------------------
// Bytecode data structures
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum Const {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Rc<str>),
    None,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Instr {
    Const(u16),
    Null,
    LoadLocal(u16),
    StoreLocal(u16),
    /// Dynamic name load: module globals, then builtins (as value → error).
    LoadName(u16),
    /// Dynamic name store (module scope only); releases a function binding.
    StoreName(u16),
    /// Pop `n` values (pushed left-to-right), push a list.
    MakeList(u16),
    /// pop index, pop obj → push obj[index]
    GetIndex,
    /// pop value, pop index, pop obj → obj[index] = value
    SetIndex,
    /// Pop one value (expression statements).
    Pop,
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Neg,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Not,
    Jump(u32),
    /// pop; jump when the popped bool is false
    JumpIfFalsePop(u32),
    /// peek; jump when false, else pop (used by `and`)
    JumpIfFalseOrPop(u32),
    /// peek; jump when true, else pop (used by `or`)
    JumpIfTrueOrPop(u32),
    /// pop; jump when the popped bool is true (used by `forall` early exit)
    JumpIfTruePop(u32),
    /// pop; require a bool; error `"{ctx} must be a bool, got {type}"`.
    /// `ctx` is a string constant.
    BoolCheck(u16),
    /// pop; require an int; error `"range bound must be an int, got {type}"`.
    AssertInt,
    /// Raise a runtime error (kind name) with the message constant.
    FailName(u16),
    /// Raise a runtime error (kind type) with the message constant.
    FailType(u16),
    /// Register the function prototype (module scope, at the `def` line).
    MakeFunc(u16),
    /// Call: pop `argc` args (they were pushed left-to-right); name is a
    /// string constant.
    Call(u16, u16),
    /// Return the value on top of the stack (None if the stack is empty).
    Ret,
}

#[derive(Debug)]
pub struct Chunk {
    pub name: String,
    pub code: Vec<Instr>,
    /// Source span of the AST node that produced each instruction.
    pub spans: Vec<Span>,
    pub consts: Vec<Const>,
    /// Number of local slots (function and contract chunks; 0 for module).
    pub nlocals: u16,
    /// Name of each slot, for precise read-before-assign errors.
    pub slot_names: Vec<String>,
}

impl Chunk {
    fn new(name: impl Into<String>) -> Chunk {
        Chunk {
            name: name.into(),
            code: Vec::new(),
            spans: Vec::new(),
            consts: Vec::new(),
            nlocals: 0,
            slot_names: Vec::new(),
        }
    }
}

/// A compiled contract clause ready for runtime checking.
#[derive(Debug)]
pub struct ContractChunk {
    pub clause: ClauseKind,
    pub ordinal: usize,
    pub chunk: Rc<Chunk>,
    pub expr_span: Span,
    pub expr_text: Rc<str>,
}

#[derive(Debug)]
pub struct FnProto {
    pub name: String,
    pub params: Vec<String>,
    pub nparams: u16,
    pub body: Rc<Chunk>,
    pub contracts: Vec<ContractChunk>,
    pub has_ensures: bool,
}

#[derive(Debug, Default, Clone)]
pub struct CompiledModule {
    pub funcs: Vec<Rc<FnProto>>,
    pub func_index: HashMap<String, usize>,
    pub main: Option<Rc<Chunk>>,
}

// ---------------------------------------------------------------------------
// Compiler
// ---------------------------------------------------------------------------

pub fn compile(program: &Program, src: &str) -> CompiledModule {
    let mut module = CompiledModule::default();

    // Main chunk: top-level statements in order; each `def` emits MakeFunc.
    let mut main = Chunk::new("<module>");
    {
        let mut c = FnCompiler::module();
        for stmt in &program.items {
            c.compile_stmt(&mut main, stmt);
        }
        c.emit(&mut main, Instr::Ret, Span::ZERO);
    }

    // Compile every top-level function and its contract chunks.
    for stmt in &program.items {
        if let Stmt::Def { func, .. } = stmt {
            let proto = compile_function(func, src);
            let idx = module.funcs.len();
            module.func_index.insert(func.name.clone(), idx);
            module.funcs.push(Rc::new(proto));
        }
    }

    module.main = Some(Rc::new(main));
    module
}

fn compile_function(func: &FunctionDef, src: &str) -> FnProto {
    let nparams = func.params.len() as u16;
    let has_ensures = func.has_ensures();

    // Body chunk: params first, then other assigned names in sorted order.
    let mut c = FnCompiler::function();
    for p in &func.params {
        c.alloc_slot_name(p);
    }
    let assigned: BTreeSet<String> = collect_assigned_names(&func.body)
        .into_iter()
        .filter(|n| !func.params.contains(n))
        .collect();
    for name in &assigned {
        c.alloc_slot_name(name);
    }
    let mut body = Chunk::new(format!("fn {}", func.name));
    for stmt in &func.body {
        c.compile_stmt(&mut body, stmt);
    }
    c.emit(&mut body, Instr::Null, Span::ZERO); // implicit `return None`
    c.emit(&mut body, Instr::Ret, func.span);
    c.finish(&mut body);
    let body = Rc::new(body);

    // Contract chunks. Slot layout: params, [$result], [old:<param>...].
    // Ordinals count per kind, matching the evaluator's clause numbering.
    let mut contracts = Vec::new();
    let mut req_seen = 0usize;
    let mut ens_seen = 0usize;
    for clause in func.contracts.iter() {
        let is_ensures = clause.kind == ClauseKind::Ensures;
        let ordinal = if is_ensures {
            ens_seen += 1;
            ens_seen
        } else {
            req_seen += 1;
            req_seen
        };
        let ordinal = ordinal - 1;
        let mut cc = FnCompiler::function();
        cc.owner = Some(func.name.clone());
        cc.in_ensures = is_ensures;
        for p in &func.params {
            cc.alloc_slot_name(p);
        }
        if is_ensures {
            // `$result` cannot collide with a user name (like a parameter
            // literally named `result`); name loads resolve it first.
            cc.alloc_slot_name("$result");
            for p in &func.params {
                cc.alloc_slot_name(&format!("old:{p}"));
            }
        }
        let mut chunk = Chunk::new(format!(
            "contract {} {} #{}",
            func.name,
            clause.kind.as_str(),
            ordinal + 1
        ));
        cc.compile_expr(&mut chunk, &clause.expr);
        cc.emit(&mut chunk, Instr::Ret, clause.expr_span);
        cc.finish(&mut chunk);
        let chunk = Rc::new(chunk);
        let expr_text = src
            .get(clause.expr_span.start..clause.expr_span.end)
            .unwrap_or("<expr>")
            .trim()
            .to_string();
        contracts.push(ContractChunk {
            clause: clause.kind,
            ordinal: ordinal + 1,
            chunk,
            expr_span: clause.expr_span,
            expr_text: expr_text.into(),
        });
    }

    FnProto {
        name: func.name.clone(),
        params: func.params.clone(),
        nparams,
        body,
        contracts,
        has_ensures,
    }
}

struct FnCompiler {
    slots: HashMap<String, u16>,
    nlocals: u16,
    binder_scopes: Vec<HashMap<String, u16>>,
    temp_counter: u32,
    is_module: bool,
    /// Set when compiling an ensures contract chunk (which owns old: slots).
    in_ensures: bool,
    /// Name of the function being compiled (for precise error messages).
    owner: Option<String>,
}

impl FnCompiler {
    fn module() -> FnCompiler {
        FnCompiler {
            slots: HashMap::new(),
            nlocals: 0,
            binder_scopes: Vec::new(),
            temp_counter: 0,
            is_module: true,
            in_ensures: false,
            owner: None,
        }
    }

    fn function() -> FnCompiler {
        FnCompiler {
            is_module: false,
            ..FnCompiler::module()
        }
    }

    fn finish(&mut self, chunk: &mut Chunk) {
        chunk.nlocals = self.nlocals;
        let mut names = vec![String::new(); self.nlocals as usize];
        for (name, slot) in &self.slots {
            names[*slot as usize] = name.clone();
        }
        chunk.slot_names = names;
    }

    fn alloc_slot_name(&mut self, name: &str) -> u16 {
        if let Some(slot) = self.slots.get(name) {
            return *slot;
        }
        let slot = self.nlocals;
        self.nlocals += 1;
        self.slots.insert(name.to_string(), slot);
        slot
    }

    fn new_temp(&mut self, tag: &str) -> u16 {
        let name = format!("${tag}{}", self.temp_counter);
        self.temp_counter += 1;
        self.alloc_slot_name(&name)
    }

    fn emit(&mut self, chunk: &mut Chunk, instr: Instr, span: Span) {
        chunk.code.push(instr);
        chunk.spans.push(span);
    }

    fn konst(&mut self, chunk: &mut Chunk, c: Const, span: Span) {
        let idx = self.const_index(chunk, c);
        self.emit(chunk, Instr::Const(idx), span);
    }

    fn const_index(&self, chunk: &mut Chunk, c: Const) -> u16 {
        match chunk.consts.iter().position(|x| *x == c) {
            Some(i) => i as u16,
            None => {
                chunk.consts.push(c);
                (chunk.consts.len() - 1) as u16
            }
        }
    }

    fn str_const(&self, chunk: &mut Chunk, s: &str) -> u16 {
        self.const_index(chunk, Const::Str(s.into()))
    }

    fn patch(&self, chunk: &mut Chunk, at: u32, target: u32) {
        match &mut chunk.code[at as usize] {
            Instr::Jump(t)
            | Instr::JumpIfFalsePop(t)
            | Instr::JumpIfFalseOrPop(t)
            | Instr::JumpIfTrueOrPop(t)
            | Instr::JumpIfTruePop(t) => *t = target,
            other => unreachable!("patch on non-jump: {other:?}"),
        }
    }

    fn here(&self, chunk: &Chunk) -> u32 {
        chunk.code.len() as u32
    }

    // ---- statements ------------------------------------------------------

    fn compile_stmt(&mut self, chunk: &mut Chunk, stmt: &Stmt) {
        match stmt {
            Stmt::Expr { expr } => {
                self.compile_expr(chunk, expr);
                self.emit(chunk, Instr::Pop, expr.span());
            }
            Stmt::Assign { target, value, span } => {
                self.compile_expr(chunk, value);
                if self.is_module {
                    let idx = self.str_const(chunk, target);
                    self.emit(chunk, Instr::StoreName(idx), *span);
                } else {
                    let slot = self.alloc_slot_name(target);
                    self.emit(chunk, Instr::StoreLocal(slot), *span);
                }
            }
            Stmt::IndexAssign { obj, index, value, span } => {
                // RHS first, then target object, then index — same order the
                // evaluator evaluates, so error spans agree.
                self.compile_expr(chunk, value);
                self.compile_expr(chunk, obj);
                self.compile_expr(chunk, index);
                self.emit(chunk, Instr::SetIndex, *span);
            }
            Stmt::If { arms, else_body, .. } => {
                let mut end_jumps: Vec<u32> = Vec::new();
                let mut next_patch: Option<u32> = None;
                for arm in arms {
                    if let Some(at) = next_patch.take() {
                        let target = self.here(chunk);
                        self.patch(chunk, at, target);
                    }
                    self.compile_expr(chunk, &arm.cond);
                    let if_cond_idx = self.str_const(chunk, "if condition");
                    self.emit(chunk, Instr::BoolCheck(if_cond_idx), arm.cond.span());
                    let false_jump = {
                        let at = self.here(chunk);
                        self.emit(chunk, Instr::JumpIfFalsePop(0), arm.cond.span());
                        at
                    };
                    next_patch = Some(false_jump);
                    for s in &arm.body {
                        self.compile_stmt(chunk, s);
                    }
                    end_jumps.push(self.here(chunk));
                    self.emit(chunk, Instr::Jump(0), arm.span);
                }
                if let Some(at) = next_patch.take() {
                    let target = self.here(chunk);
                    self.patch(chunk, at, target);
                }
                if let Some(body) = else_body {
                    for s in body {
                        self.compile_stmt(chunk, s);
                    }
                }
                let end = self.here(chunk);
                for at in end_jumps {
                    self.patch(chunk, at, end);
                }
            }
            Stmt::While { cond, body, span } => {
                let loop_start = self.here(chunk);
                self.compile_expr(chunk, cond);
                let while_cond_idx = self.str_const(chunk, "while condition");
                self.emit(chunk, Instr::BoolCheck(while_cond_idx), cond.span());
                let false_jump = self.here(chunk);
                self.emit(chunk, Instr::JumpIfFalsePop(0), cond.span());
                for s in body {
                    self.compile_stmt(chunk, s);
                }
                let back = self.here(chunk);
                self.emit(chunk, Instr::Jump(loop_start), *span);
                let end = self.here(chunk);
                self.patch(chunk, false_jump, end);
                let _ = back;
            }
            Stmt::Def { func, span } => {
                // All defs are top-level; the index was assigned in compile().
                // Look it up from the program order: we pass it via the span
                // table instead — simpler: the VM resolves MakeFunc by const
                // name, so we emit the function's name and let the VM find
                // the prototype. See `def_index` alternative below.
                let idx = self.str_const(chunk, &func.name);
                self.emit(chunk, Instr::MakeFunc(idx), *span);
            }
            Stmt::Return { value, span } => match value {
                Some(e) => {
                    self.compile_expr(chunk, e);
                    self.emit(chunk, Instr::Ret, *span);
                }
                None => {
                    self.emit(chunk, Instr::Null, *span);
                    self.emit(chunk, Instr::Ret, *span);
                }
            },
            Stmt::Pass { .. } => {}
        }
    }

    // ---- expressions -----------------------------------------------------

    fn compile_expr(&mut self, chunk: &mut Chunk, expr: &Expr) {
        match expr {
            Expr::Int { value, span } => self.konst(chunk, Const::Int(*value), *span),
            Expr::Float { value, span } => self.konst(chunk, Const::Float(*value), *span),
            Expr::Bool { value, span } => self.konst(chunk, Const::Bool(*value), *span),
            Expr::None_ { span } => self.konst(chunk, Const::None, *span),
            Expr::Str { value, span } => self.konst(chunk, Const::Str(value.as_str().into()), *span),
            Expr::Name { name, span } => self.compile_name_load(chunk, name, *span),
            Expr::List { items, span } => {
                for item in items {
                    self.compile_expr(chunk, item);
                }
                self.emit(chunk, Instr::MakeList(items.len() as u16), *span);
            }
            Expr::Unary { op, expr: inner, span } => {
                self.compile_expr(chunk, inner);
                match op {
                    UnOp::Neg => self.emit(chunk, Instr::Neg, *span),
                    UnOp::Not => self.emit(chunk, Instr::Not, *span),
                }
            }
            Expr::Binary { op, left, right, span } => match op {
                BinOp::And => {
                    self.compile_expr(chunk, left);
                    let and_left = self.str_const(chunk, "left operand of 'and'");
                    self.emit(chunk, Instr::BoolCheck(and_left), left.span());
                    let jump = self.here(chunk);
                    self.emit(chunk, Instr::JumpIfFalseOrPop(0), *span);
                    self.compile_expr(chunk, right);
                    let and_right = self.str_const(chunk, "right operand of 'and'");
                    self.emit(chunk, Instr::BoolCheck(and_right), right.span());
                    let end = self.here(chunk);
                    self.patch(chunk, jump, end);
                }
                BinOp::Or => {
                    self.compile_expr(chunk, left);
                    let or_left = self.str_const(chunk, "left operand of 'or'");
                    self.emit(chunk, Instr::BoolCheck(or_left), left.span());
                    let jump = self.here(chunk);
                    self.emit(chunk, Instr::JumpIfTrueOrPop(0), *span);
                    self.compile_expr(chunk, right);
                    let or_right = self.str_const(chunk, "right operand of 'or'");
                    self.emit(chunk, Instr::BoolCheck(or_right), right.span());
                    let end = self.here(chunk);
                    self.patch(chunk, jump, end);
                }
                BinOp::Implies => {
                    // A implies B  ≡  (not A) or B, with the same short-circuit.
                    self.compile_expr(chunk, left);
                    let imp_left = self.str_const(chunk, "left operand of 'implies'");
                    self.emit(chunk, Instr::BoolCheck(imp_left), left.span());
                    self.emit(chunk, Instr::Not, left.span());
                    let jump = self.here(chunk);
                    self.emit(chunk, Instr::JumpIfTrueOrPop(0), *span);
                    self.compile_expr(chunk, right);
                    let imp_right = self.str_const(chunk, "right operand of 'implies'");
                    self.emit(chunk, Instr::BoolCheck(imp_right), right.span());
                    let end = self.here(chunk);
                    self.patch(chunk, jump, end);
                }
                _ => {
                    self.compile_expr(chunk, left);
                    self.compile_expr(chunk, right);
                    let instr = match op {
                        BinOp::Add => Instr::Add,
                        BinOp::Sub => Instr::Sub,
                        BinOp::Mul => Instr::Mul,
                        BinOp::Div => Instr::Div,
                        BinOp::FloorDiv => Instr::FloorDiv,
                        BinOp::Mod => Instr::Mod,
                        BinOp::Eq => Instr::Eq,
                        BinOp::Ne => Instr::Ne,
                        BinOp::Lt => Instr::Lt,
                        BinOp::Le => Instr::Le,
                        BinOp::Gt => Instr::Gt,
                        BinOp::Ge => Instr::Ge,
                        BinOp::And | BinOp::Or | BinOp::Implies => unreachable!(),
                    };
                    self.emit(chunk, instr, *span);
                }
            },
            Expr::Call { name, args, span } => {
                for arg in args {
                    self.compile_expr(chunk, arg);
                }
                let name_idx = self.str_const(chunk, name);
                self.emit(chunk, Instr::Call(name_idx, args.len() as u16), *span);
            }
            Expr::Index { obj, index, span } => {
                self.compile_expr(chunk, obj);
                self.compile_expr(chunk, index);
                self.emit(chunk, Instr::GetIndex, *span);
            }
            Expr::Old { name, span } => {
                // Legal only in ensures chunks where an `old:<name>` slot
                // exists; everywhere else it raises at runtime, exactly as
                // the evaluator does.
                let slot_key = format!("old:{name}");
                if !self.is_module && self.slots.contains_key(&slot_key) {
                    let slot = self.slots[&slot_key];
                    self.emit(chunk, Instr::LoadLocal(slot), *span);
                } else if self.in_ensures {
                    let owner = self.owner.clone().unwrap_or_default();
                    let msg = format!(
                        "old({name}) refers to '{name}', which is not a parameter of '{owner}'"
                    );
                    let idx = self.str_const(chunk, &msg);
                    self.emit(chunk, Instr::FailName(idx), *span);
                } else {
                    let msg = format!("old({name}) is only available in ensures clauses");
                    let idx = self.str_const(chunk, &msg);
                    self.emit(chunk, Instr::FailName(idx), *span);
                }
            }
            Expr::Forall { var, lo, hi, body, span } => {
                self.compile_forall(chunk, var, lo, hi, body, *span)
            }
            Expr::Sum { var, lo, hi, body, span } => self.compile_sum(chunk, var, lo, hi, body, *span),
            Expr::MaxOf { var, lo, hi, body, span } => {
                self.compile_maxof(chunk, var, lo, hi, body, *span)
            }
        }
    }

    fn compile_name_load(&mut self, chunk: &mut Chunk, name: &str, span: Span) {
        // Binder scopes, innermost first.
        for layer in self.binder_scopes.iter().rev() {
            if let Some(slot) = layer.get(name) {
                self.emit(chunk, Instr::LoadLocal(*slot), span);
                return;
            }
        }
        // In contract chunks the return value lives in `$result`, which
        // shadows any parameter of the same name (matching the evaluator).
        if !self.is_module && name == "result" {
            if let Some(slot) = self.slots.get("$result") {
                self.emit(chunk, Instr::LoadLocal(*slot), span);
                return;
            }
        }
        if let Some(slot) = self.slots.get(name) {
            self.emit(chunk, Instr::LoadLocal(*slot), span);
            return;
        }
        if !self.is_module && name == "result" {
            // requires chunk (or a body with no such local): the evaluator
            // reports a precise name error; mirror it exactly.
            let msg = "'result' names the return value and is only available in ensures clauses";
            let idx = self.str_const(chunk, msg);
            self.emit(chunk, Instr::FailName(idx), span);
            return;
        }
        let idx = self.str_const(chunk, name);
        self.emit(chunk, Instr::LoadName(idx), span);
    }

    /// Binders compile to plain slot loops with jumps — no special opcodes.
    /// `forall` early-exits on the first false body, matching the evaluator.

    fn binder_prologue(&mut self, chunk: &mut Chunk, var: &str, lo: &Expr, hi: &Expr) -> (u16, u16) {
        self.compile_expr(chunk, lo);
        let v = self.new_temp("bvar");
        self.emit(chunk, Instr::AssertInt, lo.span());
        self.emit(chunk, Instr::StoreLocal(v), lo.span());
        self.compile_expr(chunk, hi);
        let h = self.new_temp("bhi");
        self.emit(chunk, Instr::AssertInt, hi.span());
        self.emit(chunk, Instr::StoreLocal(h), hi.span());
        self.binder_scopes
            .push([(var.to_string(), v)].into_iter().collect());
        (v, h)
    }

    fn binder_epilogue(&mut self, _chunk: &mut Chunk) {
        self.binder_scopes.pop();
    }

    fn compile_forall(
        &mut self,
        chunk: &mut Chunk,
        var: &str,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
        span: Span,
    ) {
        let (v, h) = self.binder_prologue(chunk, var, lo, hi);
        let loop_start = self.here(chunk);
        self.emit(chunk, Instr::LoadLocal(v), span);
        self.emit(chunk, Instr::LoadLocal(h), span);
        self.emit(chunk, Instr::Lt, span);
        let exhausted = self.here(chunk);
        self.emit(chunk, Instr::JumpIfFalsePop(0), span); // i >= hi → result true
        self.compile_expr(chunk, body);
        let forall_body = self.str_const(chunk, "forall body");
        self.emit(chunk, Instr::BoolCheck(forall_body), body.span());
        let continue_at = self.here(chunk);
        self.emit(chunk, Instr::JumpIfTruePop(0), body.span()); // true → next i
        // Body was false: result false, stop evaluating.
        self.konst(chunk, Const::Bool(false), body.span());
        let false_end = self.here(chunk);
        self.emit(chunk, Instr::Jump(0), span);
        // continue: i += 1; loop
        let continue_target = self.here(chunk);
        self.patch(chunk, continue_at, continue_target);
        self.emit(chunk, Instr::LoadLocal(v), span);
        self.konst(chunk, Const::Int(1), span);
        self.emit(chunk, Instr::Add, span);
        self.emit(chunk, Instr::StoreLocal(v), span);
        self.emit(chunk, Instr::Jump(loop_start), span);
        // exhausted → result true
        let exhausted_target = self.here(chunk);
        self.patch(chunk, exhausted, exhausted_target);
        self.konst(chunk, Const::Bool(true), span);
        let end = self.here(chunk);
        self.patch(chunk, false_end, end);
        self.binder_epilogue(chunk);
    }

    fn compile_sum(
        &mut self,
        chunk: &mut Chunk,
        var: &str,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
        span: Span,
    ) {
        let (v, h) = self.binder_prologue(chunk, var, lo, hi);
        let a = self.new_temp("bacc");
        self.konst(chunk, Const::Int(0), span);
        self.emit(chunk, Instr::StoreLocal(a), span);
        let b = self.new_temp("bbody");
        let loop_start = self.here(chunk);
        self.emit(chunk, Instr::LoadLocal(v), span);
        self.emit(chunk, Instr::LoadLocal(h), span);
        self.emit(chunk, Instr::Lt, span);
        let done = self.here(chunk);
        self.emit(chunk, Instr::JumpIfFalsePop(0), span);
        self.compile_expr(chunk, body);
        self.emit(chunk, Instr::StoreLocal(b), body.span());
        self.emit(chunk, Instr::LoadLocal(a), span);
        self.emit(chunk, Instr::LoadLocal(b), span);
        self.emit(chunk, Instr::Add, span);
        self.emit(chunk, Instr::StoreLocal(a), span);
        self.emit(chunk, Instr::LoadLocal(v), span);
        self.konst(chunk, Const::Int(1), span);
        self.emit(chunk, Instr::Add, span);
        self.emit(chunk, Instr::StoreLocal(v), span);
        self.emit(chunk, Instr::Jump(loop_start), span);
        let done_target = self.here(chunk);
        self.patch(chunk, done, done_target);
        self.emit(chunk, Instr::LoadLocal(a), span);
        self.binder_epilogue(chunk);
    }

    fn compile_maxof(
        &mut self,
        chunk: &mut Chunk,
        var: &str,
        lo: &Expr,
        hi: &Expr,
        body: &Expr,
        span: Span,
    ) {
        let (v, h) = self.binder_prologue(chunk, var, lo, hi);
        let best = self.new_temp("bbest");
        let b = self.new_temp("bbody");
        // Empty range → the same error, at the same span, as the evaluator.
        self.emit(chunk, Instr::LoadLocal(v), span);
        self.emit(chunk, Instr::LoadLocal(h), span);
        self.emit(chunk, Instr::Lt, span);
        let nonempty = self.here(chunk);
        self.emit(chunk, Instr::JumpIfTruePop(0), span); // nonempty → seed below
        let maxof_empty = self.str_const(
            chunk,
            "maxof() over an empty range has no maximum; the surrounding requires clause must guarantee lo < hi",
        );
        self.emit(chunk, Instr::FailType(maxof_empty), span);
        let seed_at = self.here(chunk);
        self.patch(chunk, nonempty, seed_at);
        // Seed best with the first body value.
        self.compile_expr(chunk, body);
        self.emit(chunk, Instr::StoreLocal(best), body.span());
        let loop_start = self.here(chunk);
        self.emit(chunk, Instr::LoadLocal(v), span);
        self.konst(chunk, Const::Int(1), span);
        self.emit(chunk, Instr::Add, span);
        self.emit(chunk, Instr::StoreLocal(v), span);
        self.emit(chunk, Instr::LoadLocal(v), span);
        self.emit(chunk, Instr::LoadLocal(h), span);
        self.emit(chunk, Instr::Lt, span);
        let done = self.here(chunk);
        self.emit(chunk, Instr::JumpIfFalsePop(0), span);
        self.compile_expr(chunk, body);
        self.emit(chunk, Instr::StoreLocal(b), body.span());
        // if body > best: best = body
        self.emit(chunk, Instr::LoadLocal(b), body.span());
        self.emit(chunk, Instr::LoadLocal(best), span);
        self.emit(chunk, Instr::Gt, body.span());
        let maxof_cmp = self.str_const(chunk, "maxof body comparison");
        self.emit(chunk, Instr::BoolCheck(maxof_cmp), body.span());
        let skip = self.here(chunk);
        self.emit(chunk, Instr::JumpIfFalsePop(0), body.span());
        self.emit(chunk, Instr::LoadLocal(b), span);
        self.emit(chunk, Instr::StoreLocal(best), span);
        let skip_target = self.here(chunk);
        self.patch(chunk, skip, skip_target);
        self.emit(chunk, Instr::Jump(loop_start), span);
        let done_target = self.here(chunk);
        self.patch(chunk, done, done_target);
        self.emit(chunk, Instr::LoadLocal(best), span);
        self.binder_epilogue(chunk);
    }
}

