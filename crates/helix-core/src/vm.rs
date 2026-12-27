//! The stack VM: executes compiled chunks. Contract clauses run as their own
//! chunks in a prologue (`requires`) and at every `Ret` (`ensures`), using
//! the same shared value helpers as the evaluator, so behavior — including
//! error text and spans — matches exactly.

use crate::builtins;
use crate::compile::{Chunk, CompiledModule, Const, ContractChunk, FnProto, Instr};
use crate::error::{err, ClauseKind, ContractInfo, ErrorKind};
use crate::interp::{Limits, SharedSink};
use crate::span::Span;
use crate::value::{self, Value};
use std::collections::HashMap;
use std::rc::Rc;

type VResult<T> = Result<T, crate::error::HelixError>;

enum FrameKind {
    Module,
    Function {
        proto: Rc<FnProto>,
        /// Deep snapshots of parameters taken at entry, for `old(x)`.
        old_snapshots: Option<Vec<Value>>,
    },
}

struct CallFrame {
    chunk: Rc<Chunk>,
    ip: usize,
    slots: Vec<Value>,
    /// Which slots hold initialized values; reading an uninitialized local
    /// raises the same name error as the evaluator.
    init: Vec<bool>,
    stack: Vec<Value>,
    kind: FrameKind,
}

pub struct Vm {
    pub src: String,
    pub filename: String,
    pub limits: Limits,
    pub sink: SharedSink,

    module: Rc<CompiledModule>,
    globals: HashMap<String, Value>,
    functions: HashMap<String, Rc<FnProto>>,
    frames: Vec<CallFrame>,
    steps: u64,
}

impl Vm {
    pub fn new(
        src: &str,
        filename: String,
        limits: Limits,
        sink: SharedSink,
        module: CompiledModule,
    ) -> Vm {
        Vm {
            src: src.to_string(),
            filename,
            limits,
            sink,
            module: Rc::new(module),
            globals: HashMap::new(),
            functions: HashMap::new(),
            frames: Vec::new(),
            steps: 0,
        }
    }

    pub fn run(mut self) -> VResult<Value> {
        let main = self.module.main.clone().expect("module main chunk");
        self.frames.push(CallFrame {
            chunk: main,
            ip: 0,
            slots: Vec::new(),
            init: Vec::new(),
            stack: Vec::new(),
            kind: FrameKind::Module,
        });
        loop {
            let Some(frame) = self.frames.last() else {
                return Ok(Value::None);
            };
            if frame.ip >= frame.chunk.code.len() {
                let result = frame.stack.last().cloned().unwrap_or(Value::None);
                self.frames.pop();
                if self.frames.is_empty() {
                    return Ok(result);
                }
                self.frames.last_mut().unwrap().stack.push(result);
                continue;
            }
            let (instr, span) = {
                let f = self.frames.last().unwrap();
                (f.chunk.code[f.ip], f.chunk.spans[f.ip])
            };
            self.tick(span)?;
            self.frames.last_mut().unwrap().ip += 1;
            match instr {
                Instr::Const(idx) => {
                    let v = self.const_value(idx);
                    self.push(v);
                }
                Instr::Null => self.push(Value::None),
                Instr::LoadLocal(slot) => {
                    let s = slot as usize;
                    // Hot path: one bounds check + clone. The slot-name
                    // lookup (a String clone) is paid only on the error path.
                    let f = self.frames.last().unwrap();
                    if !f.init.get(s).copied().unwrap_or(true) {
                        let name = f.chunk.slot_names.get(s).cloned().unwrap_or_default();
                        return err(
                            ErrorKind::Name,
                            span,
                            format!("name '{name}' is not defined"),
                        );
                    }
                    let v = f.slots[s].clone();
                    self.push(v);
                }
                Instr::StoreLocal(slot) => {
                    let v = self.pop();
                    let f = self.frames.last_mut().unwrap();
                    let s = slot as usize;
                    while f.slots.len() <= s {
                        f.slots.push(Value::None);
                        f.init.push(false);
                    }
                    f.slots[s] = v;
                    f.init[s] = true;
                }
                Instr::LoadName(idx) => {
                    let name = self.str_of(idx).to_string();
                    let v = self.load_dynamic(&name, span)?;
                    self.push(v);
                }
                Instr::StoreName(idx) => {
                    let name = self.str_of(idx).to_string();
                    let v = self.pop();
                    self.functions.remove(&name);
                    self.globals.insert(name, v);
                }
                Instr::MakeList(n) => {
                    let f = self.frames.last_mut().unwrap();
                    let len = f.stack.len();
                    let items = f.stack.split_off(len - n as usize);
                    f.stack.push(Value::list(items));
                }
                Instr::GetIndex => {
                    let idx = self.pop();
                    let obj = self.pop();
                    let v = value::index_value(&obj, &idx, span)?;
                    self.push(v);
                }
                Instr::SetIndex => {
                    // Stack holds [value, obj, index] (RHS compiled first).
                    let idx = self.pop();
                    let obj = self.pop();
                    let val = self.pop();
                    value::index_assign(&obj, &idx, val, span)?;
                }
                Instr::Pop => {
                    self.pop();
                }
                Instr::Add => self.arith(span, crate::ast::BinOp::Add)?,
                Instr::Sub => self.arith(span, crate::ast::BinOp::Sub)?,
                Instr::Mul => self.arith(span, crate::ast::BinOp::Mul)?,
                Instr::Div => self.arith(span, crate::ast::BinOp::Div)?,
                Instr::FloorDiv => self.arith(span, crate::ast::BinOp::FloorDiv)?,
                Instr::Mod => self.arith(span, crate::ast::BinOp::Mod)?,
                Instr::Eq => self.arith(span, crate::ast::BinOp::Eq)?,
                Instr::Ne => self.arith(span, crate::ast::BinOp::Ne)?,
                Instr::Lt => self.arith(span, crate::ast::BinOp::Lt)?,
                Instr::Le => self.arith(span, crate::ast::BinOp::Le)?,
                Instr::Gt => self.arith(span, crate::ast::BinOp::Gt)?,
                Instr::Ge => self.arith(span, crate::ast::BinOp::Ge)?,
                Instr::Neg => {
                    let v = self.pop();
                    let r = value::unary(crate::ast::UnOp::Neg, &v, span)?;
                    self.push(r);
                }
                Instr::Not => {
                    let v = self.pop();
                    let r = value::unary(crate::ast::UnOp::Not, &v, span)?;
                    self.push(r);
                }
                Instr::Jump(t) => {
                    self.frames.last_mut().unwrap().ip = t as usize;
                }
                Instr::JumpIfFalsePop(t) => {
                    let v = self.pop();
                    if !v.expect_bool(span, "condition")? {
                        self.frames.last_mut().unwrap().ip = t as usize;
                    }
                }
                Instr::JumpIfFalseOrPop(t) => {
                    let v = self.peek();
                    let b = v.expect_bool(span, "condition")?;
                    if !b {
                        self.frames.last_mut().unwrap().ip = t as usize;
                    } else {
                        self.pop();
                    }
                }
                Instr::JumpIfTrueOrPop(t) => {
                    let v = self.peek();
                    let b = v.expect_bool(span, "condition")?;
                    if b {
                        self.frames.last_mut().unwrap().ip = t as usize;
                    } else {
                        self.pop();
                    }
                }
                Instr::JumpIfTruePop(t) => {
                    let v = self.pop();
                    if v.expect_bool(span, "condition")? {
                        self.frames.last_mut().unwrap().ip = t as usize;
                    }
                }
                Instr::BoolCheck(ctx_idx) => {
                    let ctx = self.str_of(ctx_idx).to_string();
                    let v = self.pop();
                    let b = v.expect_bool(span, &ctx)?;
                    self.push(Value::Bool(b));
                }
                Instr::AssertInt => {
                    let v = self.pop();
                    match v.as_i64() {
                        Some(i) => self.push(Value::Int(i)),
                        None => {
                            return err(
                                ErrorKind::Type,
                                span,
                                format!("range bound must be an int, got {}", v.type_name()),
                            )
                        }
                    }
                }
                Instr::FailName(idx) => {
                    let msg = self.str_of(idx).to_string();
                    return err(ErrorKind::Name, span, msg);
                }
                Instr::FailType(idx) => {
                    let msg = self.str_of(idx).to_string();
                    return err(ErrorKind::Type, span, msg);
                }
                Instr::MakeFunc(idx) => {
                    let name = self.str_of(idx).to_string();
                    let idx = *self
                        .module
                        .func_index
                        .get(&name)
                        .unwrap_or_else(|| panic!("MakeFunc: no prototype for '{name}'"));
                    let proto = self.module.funcs[idx].clone();
                    self.functions.insert(name, proto);
                }
                Instr::Call(name_idx, argc) => {
                    let name = self.str_of(name_idx).to_string();
                    let args = self.pop_args(argc as usize);
                    self.call(&name, args, span)?;
                }
                Instr::Ret => {
                    let result = self
                        .frames
                        .last_mut()
                        .unwrap()
                        .stack
                        .pop()
                        .unwrap_or(Value::None);
                    let frame = self.frames.pop().unwrap();
                    match frame.kind {
                        FrameKind::Module => return Ok(result),
                        FrameKind::Function {
                            proto,
                            old_snapshots,
                        } => {
                            let result =
                                self.check_ensures(&proto, &frame.slots, result, old_snapshots)?;
                            if self.frames.is_empty() {
                                return Ok(result);
                            }
                            self.frames.last_mut().unwrap().stack.push(result);
                        }
                    }
                }
            }
        }
    }

    fn tick(&mut self, span: Span) -> VResult<()> {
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

    fn const_value(&self, idx: u16) -> Value {
        let consts = &self.frames.last().unwrap().chunk.consts;
        match &consts[idx as usize] {
            Const::Int(v) => Value::Int(*v),
            Const::Float(v) => Value::Float(*v),
            Const::Bool(v) => Value::Bool(*v),
            Const::Str(s) => Value::Str(s.clone()),
            Const::None => Value::None,
        }
    }

    fn str_of(&self, idx: u16) -> &str {
        let consts = &self.frames.last().unwrap().chunk.consts;
        match &consts[idx as usize] {
            Const::Str(s) => s.as_ref(),
            _ => panic!("constant is not a string"),
        }
    }

    fn push(&mut self, v: Value) {
        self.frames.last_mut().unwrap().stack.push(v);
    }

    fn peek(&mut self) -> Value {
        self.frames
            .last()
            .unwrap()
            .stack
            .last()
            .cloned()
            .unwrap_or(Value::None)
    }

    fn pop(&mut self) -> Value {
        self.frames
            .last_mut()
            .unwrap()
            .stack
            .pop()
            .unwrap_or(Value::None)
    }

    fn pop_args(&mut self, argc: usize) -> Vec<Value> {
        let f = self.frames.last_mut().unwrap();
        let len = f.stack.len();
        f.stack.split_off(len - argc)
    }

    fn arith(&mut self, span: Span, op: crate::ast::BinOp) -> VResult<()> {
        let f = self.frames.last_mut().unwrap();
        let r = f.stack.pop().unwrap_or(Value::None);
        let l = f.stack.pop().unwrap_or(Value::None);
        let v = value::binop(op, &l, &r, span)?;
        f.stack.push(v);
        Ok(())
    }

    /// Dynamic name load in a function/module frame: functions (as values)
    /// error, then globals, then builtin-as-value error, then NameError.
    fn load_dynamic(&self, name: &str, span: Span) -> VResult<Value> {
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
        err(
            ErrorKind::Name,
            span,
            format!("name '{name}' is not defined"),
        )
    }

    fn call(&mut self, name: &str, args: Vec<Value>, span: Span) -> VResult<()> {
        if let Some(id) = builtins::lookup(name) {
            let v = builtins::call(id, &args, span, &self.sink)?;
            self.push(v);
            return Ok(());
        }
        if let Some(proto) = self.functions.get(name).cloned() {
            return self.call_function(proto, args, span);
        }
        if self.globals.contains_key(name) {
            return err(
                ErrorKind::Type,
                span,
                format!("'{name}' is not a function and cannot be called"),
            );
        }
        err(
            ErrorKind::Name,
            span,
            format!("unknown function '{name}'"),
        )
    }

    fn call_function(&mut self, proto: Rc<FnProto>, args: Vec<Value>, span: Span) -> VResult<()> {
        if args.len() != proto.params.len() {
            return err(
                ErrorKind::Type,
                span,
                format!(
                    "{}() takes {} argument(s), found {}",
                    proto.name,
                    proto.params.len(),
                    args.len()
                ),
            );
        }
        if self.frames.len() >= self.limits.max_call_depth {
            return err(
                ErrorKind::Recursion,
                span,
                format!(
                    "recursion limit exceeded ({} nested calls) calling '{}'",
                    self.limits.max_call_depth, proto.name
                ),
            );
        }

        // Check requires clauses, in source order.
        for contract in &proto.contracts {
            if contract.clause != ClauseKind::Requires {
                continue;
            }
            let mut slots: Vec<Value> = args.clone();
            let mut init = vec![true; args.len()];
            init.resize(contract.chunk.nlocals as usize, false);
            slots.resize(contract.chunk.nlocals as usize, Value::None);
            let v = self.run_contract(&contract.chunk, slots, init)?;
            let b = v.expect_bool(contract.expr_span, "contract condition")?;
            if !b {
                return Err(contract_violation(contract, &proto.name));
            }
        }

        // Snapshot old values for ensures clauses.
        let old_snapshots = if proto.has_ensures {
            Some(args.iter().map(|v| v.deep_clone()).collect::<Vec<Value>>())
        } else {
            None
        };

        let mut slots = args;
        let mut init = vec![true; proto.nparams as usize];
        init.resize(proto.body.nlocals as usize, false);
        slots.resize(proto.body.nlocals as usize, Value::None);
        self.frames.push(CallFrame {
            chunk: proto.body.clone(),
            ip: 0,
            slots,
            init,
            stack: Vec::new(),
            kind: FrameKind::Function {
                proto: proto.clone(),
                old_snapshots,
            },
        });
        Ok(())
    }

    /// Run one compiled contract chunk to its `Ret` and return the value.
    ///
    /// Contract chunks cannot call user functions (both backends reject
    /// that), so this single-frame loop is complete; builtins are called
    /// directly.
    fn run_contract(
        &mut self,
        chunk: &Rc<Chunk>,
        mut slots: Vec<Value>,
        mut init: Vec<bool>,
    ) -> VResult<Value> {
        let mut ip = 0usize;
        let mut stack: Vec<Value> = Vec::new();
        loop {
            if ip >= chunk.code.len() {
                return Ok(stack.last().cloned().unwrap_or(Value::None));
            }
            let instr = chunk.code[ip];
            let span = chunk.spans[ip];
            self.tick(span)?;
            ip += 1;
            match instr {
                Instr::Const(idx) => stack.push(match &chunk.consts[idx as usize] {
                    Const::Int(v) => Value::Int(*v),
                    Const::Float(v) => Value::Float(*v),
                    Const::Bool(v) => Value::Bool(*v),
                    Const::Str(s) => Value::Str(s.clone()),
                    Const::None => Value::None,
                }),
                Instr::Null => stack.push(Value::None),
                Instr::LoadLocal(slot) => {
                    let s = slot as usize;
                    if s >= init.len() || !init[s] {
                        let name = chunk.slot_names.get(s).cloned().unwrap_or_default();
                        return err(
                            ErrorKind::Name,
                            span,
                            format!("name '{name}' is not defined"),
                        );
                    }
                    stack.push(slots[s].clone());
                }
                Instr::StoreLocal(slot) => {
                    let v = stack.pop().unwrap_or(Value::None);
                    let s = slot as usize;
                    while slots.len() <= s {
                        slots.push(Value::None);
                        init.push(false);
                    }
                    slots[s] = v;
                    init[s] = true;
                }
                Instr::LoadName(idx) => {
                    let name = const_str(&chunk.consts, idx);
                    if self.functions.contains_key(name) {
                        return err(
                            ErrorKind::Type,
                            span,
                            format!("function '{name}' cannot be used as a value; functions are not first-class"),
                        );
                    }
                    if let Some(v) = self.globals.get(name) {
                        stack.push(v.clone());
                    } else if builtins::lookup(&name).is_some() {
                        return err(
                            ErrorKind::Type,
                            span,
                            format!("builtin '{name}' cannot be used as a value; call it"),
                        );
                    } else {
                        return err(
                            ErrorKind::Name,
                            span,
                            format!("name '{name}' is not defined"),
                        );
                    }
                }
                Instr::MakeList(n) => {
                    let len = stack.len();
                    let items = stack.split_off(len - n as usize);
                    stack.push(Value::list(items));
                }
                Instr::GetIndex => {
                    let idx = stack.pop().unwrap_or(Value::None);
                    let obj = stack.pop().unwrap_or(Value::None);
                    stack.push(value::index_value(&obj, &idx, span)?);
                }
                Instr::SetIndex => {
                    // Stack holds [value, obj, index] (RHS compiled first).
                    let idx = stack.pop().unwrap_or(Value::None);
                    let obj = stack.pop().unwrap_or(Value::None);
                    let val = stack.pop().unwrap_or(Value::None);
                    value::index_assign(&obj, &idx, val, span)?;
                }
                Instr::Pop => {
                    stack.pop();
                }
                Instr::Add => cbinop(&mut stack, span, crate::ast::BinOp::Add)?,
                Instr::Sub => cbinop(&mut stack, span, crate::ast::BinOp::Sub)?,
                Instr::Mul => cbinop(&mut stack, span, crate::ast::BinOp::Mul)?,
                Instr::Div => cbinop(&mut stack, span, crate::ast::BinOp::Div)?,
                Instr::FloorDiv => cbinop(&mut stack, span, crate::ast::BinOp::FloorDiv)?,
                Instr::Mod => cbinop(&mut stack, span, crate::ast::BinOp::Mod)?,
                Instr::Eq => cbinop(&mut stack, span, crate::ast::BinOp::Eq)?,
                Instr::Ne => cbinop(&mut stack, span, crate::ast::BinOp::Ne)?,
                Instr::Lt => cbinop(&mut stack, span, crate::ast::BinOp::Lt)?,
                Instr::Le => cbinop(&mut stack, span, crate::ast::BinOp::Le)?,
                Instr::Gt => cbinop(&mut stack, span, crate::ast::BinOp::Gt)?,
                Instr::Ge => cbinop(&mut stack, span, crate::ast::BinOp::Ge)?,
                Instr::Neg => {
                    let v = stack.pop().unwrap_or(Value::None);
                    stack.push(value::unary(crate::ast::UnOp::Neg, &v, span)?);
                }
                Instr::Not => {
                    let v = stack.pop().unwrap_or(Value::None);
                    stack.push(value::unary(crate::ast::UnOp::Not, &v, span)?);
                }
                Instr::Jump(t) => ip = t as usize,
                Instr::JumpIfFalsePop(t) => {
                    let v = stack.pop().unwrap_or(Value::None);
                    if !v.expect_bool(span, "condition")? {
                        ip = t as usize;
                    }
                }
                Instr::JumpIfFalseOrPop(t) => {
                    let v = stack.last().cloned().unwrap_or(Value::None);
                    if !v.expect_bool(span, "condition")? {
                        ip = t as usize;
                    } else {
                        stack.pop();
                    }
                }
                Instr::JumpIfTrueOrPop(t) => {
                    let v = stack.last().cloned().unwrap_or(Value::None);
                    if v.expect_bool(span, "condition")? {
                        ip = t as usize;
                    } else {
                        stack.pop();
                    }
                }
                Instr::JumpIfTruePop(t) => {
                    let v = stack.pop().unwrap_or(Value::None);
                    if v.expect_bool(span, "condition")? {
                        ip = t as usize;
                    }
                }
                Instr::BoolCheck(ctx_idx) => {
                    let ctx = const_str(&chunk.consts, ctx_idx);
                    let v = stack.pop().unwrap_or(Value::None);
                    let b = v.expect_bool(span, &ctx)?;
                    stack.push(Value::Bool(b));
                }
                Instr::AssertInt => {
                    let v = stack.pop().unwrap_or(Value::None);
                    match v.as_i64() {
                        Some(i) => stack.push(Value::Int(i)),
                        None => {
                            return err(
                                ErrorKind::Type,
                                span,
                                format!("range bound must be an int, got {}", v.type_name()),
                            )
                        }
                    }
                }
                Instr::FailName(idx) => {
                    return err(ErrorKind::Name, span, const_str(&chunk.consts, idx).to_string());
                }
                Instr::FailType(idx) => {
                    return err(ErrorKind::Type, span, const_str(&chunk.consts, idx).to_string());
                }
                Instr::Call(name_idx, argc) => {
                    let name = const_str(&chunk.consts, name_idx).to_string();
                    let len = stack.len();
                    let args: Vec<Value> = stack.split_off(len - argc as usize);
                    if let Some(id) = builtins::lookup(&name) {
                        let v = builtins::call(id, &args, span, &self.sink)?;
                        stack.push(v);
                    } else if self.functions.contains_key(name.as_str())
                        || self.globals.contains_key(name.as_str())
                    {
                        return err(
                            ErrorKind::Type,
                            span,
                            format!(
                                "user-defined functions may not be called inside contract expressions: '{name}'"
                            ),
                        );
                    } else {
                        return err(
                            ErrorKind::Name,
                            span,
                            format!("unknown function '{name}'"),
                        );
                    }
                }
                Instr::Ret => return Ok(stack.pop().unwrap_or(Value::None)),
                Instr::StoreName(_) | Instr::MakeFunc(_) => {
                    panic!("module-only instruction inside a contract chunk")
                }
            }
        }
    }

    fn check_ensures(
        &mut self,
        proto: &Rc<FnProto>,
        frame_slots: &[Value],
        result: Value,
        old_snapshots: Option<Vec<Value>>,
    ) -> VResult<Value> {
        if !proto.has_ensures {
            return Ok(result);
        }
        let old = old_snapshots.unwrap_or_default();
        let params: Vec<Value> = frame_slots[..proto.nparams as usize].to_vec();
        for contract in &proto.contracts {
            if contract.clause != ClauseKind::Ensures {
                continue;
            }
            let mut slots = params.clone();
            slots.push(result.clone());
            slots.extend(old.iter().cloned());
            let mut init = vec![true; slots.len()];
            init.resize(contract.chunk.nlocals as usize, false);
            slots.resize(contract.chunk.nlocals as usize, Value::None);
            let v = self.run_contract(&contract.chunk, slots, init)?;
            let b = v.expect_bool(contract.expr_span, "contract condition")?;
            if !b {
                return Err(contract_violation(contract, &proto.name));
            }
        }
        Ok(result)
    }
}

fn cbinop(
    stack: &mut Vec<Value>,
    span: Span,
    op: crate::ast::BinOp,
) -> VResult<()> {
    let r = stack.pop().unwrap_or(Value::None);
    let l = stack.pop().unwrap_or(Value::None);
    let v = value::binop(op, &l, &r, span)?;
    stack.push(v);
    Ok(())
}

fn const_str(consts: &[Const], idx: u16) -> &str {
    match &consts[idx as usize] {
        Const::Str(s) => s.as_ref(),
        _ => panic!("constant is not a string"),
    }
}

fn contract_violation(contract: &ContractChunk, fname: &str) -> crate::error::HelixError {
    crate::error::HelixError::new(
        ErrorKind::Contract,
        contract.expr_span,
        format!(
            "{} #{} of '{}' failed: {} is false",
            contract.clause.as_str(),
            contract.ordinal,
            fname,
            contract.expr_text
        ),
    )
    .with_contract(ContractInfo {
        function: fname.to_string(),
        clause: contract.clause,
        ordinal: contract.ordinal,
        expr_text: contract.expr_text.to_string(),
    })
}
