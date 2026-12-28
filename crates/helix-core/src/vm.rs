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


/// The running frame, held in locals by the dispatch loop.
struct FrameState {
    chunk: Rc<Chunk>,
    ip: usize,
    slots: Vec<Value>,
    init: Vec<bool>,
    stack: Vec<Value>,
    is_module: bool,
    proto: Option<Rc<FnProto>>,
    old: Option<Vec<Value>>,
}

/// Move the top frame out of the frame vector into the fast loop's locals.
fn take_top(frames: &mut Vec<CallFrame>) -> FrameState {
    let f = frames.pop().expect("frame under fast loop");
    let (is_module, proto, old) = match f.kind {
        FrameKind::Module => (true, None, None),
        FrameKind::Function { proto, old_snapshots } => (false, Some(proto), old_snapshots),
    };
    FrameState {
        chunk: f.chunk,
        ip: f.ip,
        slots: f.slots,
        init: f.init,
        stack: f.stack,
        is_module,
        proto,
        old,
    }
}

fn rebuild_kind(fr: &mut FrameState) -> FrameKind {
    if fr.is_module {
        FrameKind::Module
    } else {
        FrameKind::Function {
            proto: fr.proto.clone().expect("function frame proto"),
            old_snapshots: fr.old.take(),
        }
    }
}

/// Pop two values, apply one binary op with the fast scalar path and the
/// dynamic fallback, push the result.
#[inline]
fn binop_stack(stack: &mut Vec<Value>, span: Span, op: crate::ast::BinOp) -> VResult<()> {
    let r = stack.pop().unwrap_or(Value::None);
    let l = stack.pop().unwrap_or(Value::None);
    let v = match scalar_binop(op, &l, &r, span) {
        Some(res) => res?,
        None => value::binop(op, &l, &r, span)?,
    };
    stack.push(v);
    Ok(())
}

/// Raise the exact uninit-name error a generic LoadLocal would, without
/// producing a value.
#[inline]
fn check_slot_init(
    init: &[bool],
    slot: u16,
    read_span: Span,
    strict: bool,
    slot_names: &[String],
) -> VResult<()> {
    let s = slot as usize;
    let uninit = if strict {
        s >= init.len() || !init[s]
    } else {
        !init.get(s).copied().unwrap_or(true)
    };
    if uninit {
        let name = slot_names.get(s).cloned().unwrap_or_default();
        return Err(name_error(&name, read_span, slot_names));
    }
    Ok(())
}

/// The "name is not defined" error with a "did you mean" suggestion from
/// the local slot names (the evaluator uses the same candidate set).
fn name_error(name: &str, span: Span, slot_names: &[String]) -> crate::error::HelixError {
    let mut e = crate::error::HelixError::new(
        ErrorKind::Name,
        span,
        format!("name '{name}' is not defined"),
    );
    let cands = slot_names
        .iter()
        .map(|s| s.as_str())
        .filter(|s| !s.starts_with('$'));
    if let Some(s) = crate::error::suggest_name(name, cands) {
        e = e.with_help(format!("did you mean '{s}'?"));
    }
    e
}

/// The module-level "name is not defined" error: candidates are the defined
/// functions, the globals, and the builtins (same set as the evaluator).
fn global_name_error<'a, F, G>(name: &str, span: Span, functions: F, globals: G) -> crate::error::HelixError
where
    F: Iterator<Item = &'a str>,
    G: Iterator<Item = &'a str>,
{
    let mut e = crate::error::HelixError::new(
        ErrorKind::Name,
        span,
        format!("name '{name}' is not defined"),
    );
    let cands = functions
        .chain(globals)
        .chain(builtins::BUILTIN_NAMES.iter().map(|(n, _)| *n));
    if let Some(s) = crate::error::suggest_name(name, cands) {
        e = e.with_help(format!("did you mean '{s}'?"));
    }
    e
}

/// Fused-op shared machinery: read a slot with the exact uninit error the
/// generic LoadLocal would raise (`strict_init` is the contract loop's
/// stricter shape check).
#[inline]
fn fused_slot_value(
    slots: &[Value],
    init: &[bool],
    strict_init: bool,
    slot_names: &[String],
    slot: u16,
    read_span: Span,
) -> VResult<Value> {
    let s = slot as usize;
    let uninit = if strict_init {
        s >= init.len() || !init[s]
    } else {
        !init.get(s).copied().unwrap_or(true)
    };
    if uninit {
        let name = slot_names.get(s).cloned().unwrap_or_default();
        return Err(name_error(&name, read_span, slot_names));
    }
    Ok(slots[s].clone())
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
        // H1: run the module chunk natively when it compiles; on a bail-out
        // the native chunk returns FALLBACK with the resume ip set to the
        // start of the statement that bailed, and the VM continues from
        // there with the globals synced and an empty stack.
        if let Some((nf, global_names)) = crate::native::lookup_main(&self.module) {
            let mut gbits: Vec<u64> = global_names
                .iter()
                .map(|name| {
                    self.globals
                        .get(name)
                        .map(|v| v.to_bits())
                        .unwrap_or(crate::value::BITS_UNINIT)
                })
                .collect();
            let mut nctx = crate::native::NativeCtx {
                depth: 0,
                max_depth: self.limits.max_call_depth as u64,
                max_steps: self.limits.max_steps,
                sink: &self.sink as *const SharedSink,
            };
            let mut state = crate::native::MainState { ip: 0 };
            let res = nf(
                gbits.as_mut_ptr(),
                gbits.len() as u64,
                &mut nctx,
                &mut state,
            );
            if res != crate::native::FALLBACK {
                for b in &gbits {
                    unsafe { crate::value::bits_drop(*b) };
                }
                return Ok(unsafe { Value::from_bits(res) });
            }
            if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
                eprintln!("native: <module> fallback at ip {}", state.ip);
            }
            // Fallback: take ownership of the globals, replay the MakeFuncs
            // that executed before the resume point, and resume the VM at
            // the statement start.
            for (name, b) in global_names.iter().zip(gbits.iter()) {
                if *b != crate::value::BITS_UNINIT {
                    self.globals
                        .insert(name.clone(), unsafe { Value::from_bits(*b) });
                }
            }
            let resume = (state.ip as usize).min(main.code.len());
            for i in 0..resume {
                match main.code[i] {
                    Instr::MakeFunc(idx) => {
                        let name = const_str(&main.consts, idx).to_string();
                        if let Some(&fi) = self.module.func_index.get(&name) {
                            self.functions.insert(name, self.module.funcs[fi].clone());
                        }
                    }
                    // A module-level assignment releases any function bound
                    // to the name (the VM's StoreName does the same).
                    Instr::StoreName(idx) => {
                        let name = const_str(&main.consts, idx);
                        self.functions.remove(name);
                    }
                    _ => {}
                }
            }
            self.frames.push(CallFrame {
                chunk: main,
                ip: resume,
                slots: Vec::new(),
                init: Vec::new(),
                stack: Vec::new(),
                kind: FrameKind::Module,
            });
        } else {
            self.frames.push(CallFrame {
                chunk: main,
                ip: 0,
                slots: Vec::new(),
                init: Vec::new(),
                stack: Vec::new(),
                kind: FrameKind::Module,
            });
        }
        // The running frame lives in `fr`; `self.frames` holds only the
        // enclosing frames. Cold operations (calls, returns, frame end)
        // sync `fr` back before touching `self.frames`, so call depth and
        // contract behavior are exactly those of the frame-per-instruction
        // loop this replaced.
        let mut fr = take_top(&mut self.frames);
        loop {
            if fr.ip >= fr.chunk.code.len() {
                let result = fr.stack.last().cloned().unwrap_or(Value::None);
                match self.frames.last_mut() {
                    None => return Ok(result),
                    Some(caller) => caller.stack.push(result),
                }
                fr = take_top(&mut self.frames);
                continue;
            }
            let (instr, span) = {
                let chunk = &fr.chunk;
                (chunk.code[fr.ip], chunk.spans[fr.ip])
            };
            self.steps += 1;
            if self.steps > self.limits.max_steps {
                return err(
                    ErrorKind::StepBudget,
                    span,
                    "step budget exceeded (possible infinite loop)",
                );
            }
            fr.ip += 1;
            match instr {
                Instr::Const(idx) => {
                    fr.stack.push(match &fr.chunk.consts[idx as usize] {
                        Const::Int(v) => Value::Int(*v),
                        Const::Float(v) => Value::Float(*v),
                        Const::Bool(v) => Value::Bool(*v),
                        Const::Str(s) => Value::Str(s.clone()),
                        Const::None => Value::None,
                    });
                }
                Instr::Null => fr.stack.push(Value::None),
                Instr::LoadLocal(slot) => {
                    let s = slot as usize;
                    // Hot path: one bounds check + clone. The slot-name
                    // lookup (a String clone) is paid only on the error path.
                    if !fr.init.get(s).copied().unwrap_or(true) {
                        let name = fr
                            .chunk
                            .slot_names
                            .get(s)
                            .cloned()
                            .unwrap_or_default();
                        return Err(name_error(&name, span, &fr.chunk.slot_names));
                    }
                    let v = fr.slots[s].clone();
                    fr.stack.push(v);
                }
                Instr::StoreLocal(slot) => {
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    let s = slot as usize;
                    while fr.slots.len() <= s {
                        fr.slots.push(Value::None);
                        fr.init.push(false);
                    }
                    fr.slots[s] = v;
                    fr.init[s] = true;
                }
                Instr::LoadName(idx) => {
                    let name = const_str(&fr.chunk.consts, idx);
                    if self.functions.contains_key(name) {
                        return err(
                            ErrorKind::Type,
                            span,
                            format!(
                                "function '{name}' cannot be used as a value; functions are not first-class"
                            ),
                        );
                    }
                    if let Some(v) = self.globals.get(name) {
                        let v = v.clone();
                        fr.stack.push(v);
                    } else if builtins::lookup(name).is_some() {
                        return err(
                            ErrorKind::Type,
                            span,
                            format!("builtin '{name}' cannot be used as a value; call it"),
                        );
                    } else {
                        return Err(global_name_error(
                            &name,
                            span,
                            self.functions.keys().map(|s| s.as_str()),
                            self.globals.keys().map(|s| s.as_str()),
                        ));
                    }
                }
                Instr::StoreName(idx) => {
                    let name = const_str(&fr.chunk.consts, idx).to_string();
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    self.functions.remove(&name);
                    self.globals.insert(name, v);
                }
                Instr::MakeList(n) => {
                    let len = fr.stack.len();
                    let items = fr.stack.split_off(len - n as usize);
                    fr.stack.push(Value::list(items));
                }
                Instr::GetIndex => {
                    let idx = fr.stack.pop().unwrap_or(Value::None);
                    let obj = fr.stack.pop().unwrap_or(Value::None);
                    let v = fast_index(&obj, &idx, span)?;
                    fr.stack.push(v);
                }
                Instr::SetIndex => {
                    // Stack holds [value, obj, index] (RHS compiled first).
                    let idx = fr.stack.pop().unwrap_or(Value::None);
                    let obj = fr.stack.pop().unwrap_or(Value::None);
                    let val = fr.stack.pop().unwrap_or(Value::None);
                    value::index_assign(&obj, &idx, val, span)?;
                }
                Instr::Pop => {
                    fr.stack.pop();
                }
                Instr::Add => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Add)?,
                Instr::Sub => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Sub)?,
                Instr::Mul => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Mul)?,
                Instr::Div => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Div)?,
                Instr::FloorDiv => {
                    binop_stack(&mut fr.stack, span, crate::ast::BinOp::FloorDiv)?
                }
                Instr::Mod => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Mod)?,
                Instr::Eq => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Eq)?,
                Instr::Ne => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Ne)?,
                Instr::Lt => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Lt)?,
                Instr::Le => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Le)?,
                Instr::Gt => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Gt)?,
                Instr::Ge => binop_stack(&mut fr.stack, span, crate::ast::BinOp::Ge)?,
                Instr::Neg => {
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    let r = value::unary(crate::ast::UnOp::Neg, &v, span)?;
                    fr.stack.push(r);
                }
                Instr::Not => {
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    let r = value::unary(crate::ast::UnOp::Not, &v, span)?;
                    fr.stack.push(r);
                }
                Instr::Jump(t) => fr.ip = t as usize,
                Instr::JumpIfFalsePop(t) => {
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    if !v.expect_bool(span, "condition")? {
                        fr.ip = t as usize;
                    }
                }
                Instr::JumpIfFalseOrPop(t) => {
                    let v = fr.stack.last().cloned().unwrap_or(Value::None);
                    let b = v.expect_bool(span, "condition")?;
                    if !b {
                        fr.ip = t as usize;
                    } else {
                        fr.stack.pop();
                    }
                }
                Instr::JumpIfTrueOrPop(t) => {
                    let v = fr.stack.last().cloned().unwrap_or(Value::None);
                    let b = v.expect_bool(span, "condition")?;
                    if b {
                        fr.ip = t as usize;
                    } else {
                        fr.stack.pop();
                    }
                }
                Instr::JumpIfTruePop(t) => {
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    if v.expect_bool(span, "condition")? {
                        fr.ip = t as usize;
                    }
                }
                Instr::BoolCheck(ctx_idx) => {
                    let ctx = const_str(&fr.chunk.consts, ctx_idx).to_string();
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    let b = v.expect_bool(span, &ctx)?;
                    fr.stack.push(Value::Bool(b));
                }
                Instr::AssertInt => {
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    match v.as_i64() {
                        Some(i) => fr.stack.push(Value::Int(i)),
                        None => {
                            return err(
                                ErrorKind::Type,
                                span,
                                format!("range bound must be an int, got {}", v.type_name()),
                            )
                        }
                    }
                }
                Instr::AssertList => {
                    let v = fr.stack.pop().unwrap_or(Value::None);
                    if v.is_list_cell() {
                        fr.stack.push(v);
                    } else {
                        return err(
                            ErrorKind::Type,
                            span,
                            format!("list comprehension expects a list, got {}", v.type_name()),
                        );
                    }
                }
                Instr::FailName(idx) => {
                    let msg = const_str(&fr.chunk.consts, idx).to_string();
                    return err(ErrorKind::Name, span, msg);
                }
                Instr::FailType(idx) => {
                    let msg = const_str(&fr.chunk.consts, idx).to_string();
                    return err(ErrorKind::Type, span, msg);
                }
                Instr::MakeFunc(idx) => {
                    let name = const_str(&fr.chunk.consts, idx).to_string();
                    let idx = *self
                        .module
                        .func_index
                        .get(&name)
                        .unwrap_or_else(|| panic!("MakeFunc: no prototype for '{name}'"));
                    let proto = self.module.funcs[idx].clone();
                    self.functions.insert(name, proto);
                }
                Instr::Call(name_idx, argc) => {
                    // F3: no per-call String/Vec allocation on the hot path
                    // — the name is an Rc<str> clone and up to 8 args are
                    // moved into a stack array.
                    let name: Rc<str> = match &fr.chunk.consts[name_idx as usize] {
                        Const::Str(s) => s.clone(),
                        _ => panic!("constant is not a string"),
                    };
                    let len = fr.stack.len();
                    let start = len - argc as usize;
                    let mut small: [Value; 8] = std::array::from_fn(|_| Value::None);
                    let mut big: Vec<Value> = Vec::new();
                    let args: &[Value] = if (argc as usize) <= 8 {
                        for i in 0..argc as usize {
                            small[i] = std::mem::replace(&mut fr.stack[start + i], Value::None);
                        }
                        fr.stack.truncate(start);
                        &small[..argc as usize]
                    } else {
                        big = fr.stack.split_off(start);
                        &big
                    };
                    // Sync the caller back, call, then lift the callee into
                    // the fast loop.
                    self.frames.push(CallFrame {
                        chunk: fr.chunk.clone(),
                        ip: fr.ip,
                        slots: std::mem::take(&mut fr.slots),
                        init: std::mem::take(&mut fr.init),
                        stack: std::mem::take(&mut fr.stack),
                        kind: rebuild_kind(&mut fr),
                    });
                    self.call(&name, args, span)?;
                    fr = take_top(&mut self.frames);
                }
                Instr::CallBuiltin(id, argc) => {
                    let len = fr.stack.len();
                    let args = fr.stack.split_off(len - argc as usize);
                    let v = builtins::call(builtins::from_u8(id), &args, span, &self.sink)?;
                    fr.stack.push(v);
                }
                Instr::Ret => {
                    let result = fr.stack.pop().unwrap_or(Value::None);
                    if fr.is_module {
                        return Ok(result);
                    }
                    let proto = fr.proto.clone().expect("function frame proto");
                    let old = fr.old.take();
                    let result = self.check_ensures(&proto, &fr.slots, result, old)?;
                    match self.frames.last_mut() {
                        None => return Ok(result),
                        Some(caller) => caller.stack.push(result),
                    }
                    fr = take_top(&mut self.frames);
                }
                Instr::IncLocal { slot, sp } => {
                    let read_span = fr.chunk.fused_spans[sp as usize];
                    let lhs = fused_slot_value(
                        &fr.slots,
                        &fr.init,
                        false,
                        &fr.chunk.slot_names,
                        slot,
                        read_span,
                    )?;
                    let one = Value::Int(1);
                    let v = match scalar_binop(crate::ast::BinOp::Add, &lhs, &one, span) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Add, &lhs, &one, span)?,
                    };
                    let s = slot as usize;
                    while fr.slots.len() <= s {
                        fr.slots.push(Value::None);
                        fr.init.push(false);
                    }
                    fr.slots[s] = v;
                    fr.init[s] = true;
                }
                Instr::IncLocalJump { slot, sp, target } => {
                    let read_span = fr.chunk.fused_spans[sp as usize];
                    let lhs = fused_slot_value(
                        &fr.slots,
                        &fr.init,
                        false,
                        &fr.chunk.slot_names,
                        slot,
                        read_span,
                    )?;
                    let one = Value::Int(1);
                    let v = match scalar_binop(crate::ast::BinOp::Add, &lhs, &one, span) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Add, &lhs, &one, span)?,
                    };
                    let s = slot as usize;
                    while fr.slots.len() <= s {
                        fr.slots.push(Value::None);
                        fr.init.push(false);
                    }
                    fr.slots[s] = v;
                    fr.init[s] = true;
                    fr.ip = target as usize;
                }
                Instr::OpLocal { op, slot, sp } => {
                    let read_span = fr.chunk.fused_spans[sp as usize];
                    let lhs = fused_slot_value(
                        &fr.slots,
                        &fr.init,
                        false,
                        &fr.chunk.slot_names,
                        slot,
                        read_span,
                    )?;
                    let v = match op {
                        3..=5 => {
                            // Fused multiply: stack holds [a, b] (Mul not
                            // yet applied); the extra fused span carries the
                            // multiplication's own span for its errors.
                            let mul_span = fr.chunk.fused_spans[sp as usize + 1];
                            let b = fr.stack.pop().unwrap_or(Value::None);
                            let a = fr.stack.pop().unwrap_or(Value::None);
                            let product = match scalar_binop(
                                crate::ast::BinOp::Mul,
                                &a,
                                &b,
                                mul_span,
                            ) {
                                Some(res) => res?,
                                None => value::binop(crate::ast::BinOp::Mul, &a, &b, mul_span)?,
                            };
                            let binop = local_op(op % 3);
                            match scalar_binop(binop, &lhs, &product, span) {
                                Some(res) => res?,
                                None => value::binop(binop, &lhs, &product, span)?,
                            }
                        }
                        _ => {
                            let rhs = fr.stack.pop().unwrap_or(Value::None);
                            let binop = local_op(op);
                            match scalar_binop(binop, &lhs, &rhs, span) {
                                Some(res) => res?,
                                None => value::binop(binop, &lhs, &rhs, span)?,
                            }
                        }
                    };
                    let s = slot as usize;
                    while fr.slots.len() <= s {
                        fr.slots.push(Value::None);
                        fr.init.push(false);
                    }
                    fr.slots[s] = v;
                    fr.init[s] = true;
                }
                Instr::GetIndexLL { obj, idx, sp } => {
                    let obj_span = fr.chunk.fused_spans[sp as usize];
                    let idx_span = fr.chunk.fused_spans[sp as usize + 1];
                    check_slot_init(&fr.init, obj, obj_span, false, &fr.chunk.slot_names)?;
                    check_slot_init(&fr.init, idx, idx_span, false, &fr.chunk.slot_names)?;
                    let v = slot_index(&fr.slots, obj, idx, span)?;
                    fr.stack.push(v);
                }
                Instr::GetIndexSL { idx, sp } => {
                    let idx_span = fr.chunk.fused_spans[sp as usize];
                    let obj = fr.stack.pop().unwrap_or(Value::None);
                    let index = fused_slot_value(
                        &fr.slots,
                        &fr.init,
                        false,
                        &fr.chunk.slot_names,
                        idx,
                        idx_span,
                    )?;
                    let v = fast_index(&obj, &index, span)?;
                    fr.stack.push(v);
                }
                Instr::SetIndexLL { obj, idx, sp } => {
                    let obj_span = fr.chunk.fused_spans[sp as usize];
                    let idx_span = fr.chunk.fused_spans[sp as usize + 1];
                    let val = fr.stack.pop().unwrap_or(Value::None);
                    let list = fused_slot_value(
                        &fr.slots,
                        &fr.init,
                        false,
                        &fr.chunk.slot_names,
                        obj,
                        obj_span,
                    )?;
                    let index = fused_slot_value(
                        &fr.slots,
                        &fr.init,
                        false,
                        &fr.chunk.slot_names,
                        idx,
                        idx_span,
                    )?;
                    value::index_assign(&list, &index, val, span)?;
                }
                Instr::MatmulStep { acc, a, ia, ib, b, ib2, ic, sp } => {
                    let t = &fr.chunk.fused_spans[sp as usize..sp as usize + 12];
                    check_slot_init(&fr.init, acc, t[0], false, &fr.chunk.slot_names)?;
                    let accv = fr.slots[acc as usize].clone();
                    check_slot_init(&fr.init, a, t[1], false, &fr.chunk.slot_names)?;
                    check_slot_init(&fr.init, ia, t[2], false, &fr.chunk.slot_names)?;
                    let va = slot_index(&fr.slots, a, ia, t[3])?;
                    check_slot_init(&fr.init, ib, t[4], false, &fr.chunk.slot_names)?;
                    let va2 = fast_index(&va, &fr.slots[ib as usize], t[5])?;
                    check_slot_init(&fr.init, b, t[6], false, &fr.chunk.slot_names)?;
                    check_slot_init(&fr.init, ib2, t[7], false, &fr.chunk.slot_names)?;
                    let vb = slot_index(&fr.slots, b, ib2, t[8])?;
                    check_slot_init(&fr.init, ic, t[9], false, &fr.chunk.slot_names)?;
                    let vb2 = fast_index(&vb, &fr.slots[ic as usize], t[10])?;
                    let product = match scalar_binop(crate::ast::BinOp::Mul, &va2, &vb2, t[11]) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Mul, &va2, &vb2, t[11])?,
                    };
                    let v = match scalar_binop(crate::ast::BinOp::Add, &accv, &product, span) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Add, &accv, &product, span)?,
                    };
                    let s = acc as usize;
                    fr.slots[s] = v;
                    fr.init[s] = true;
                }
                Instr::AxpyStep { acc, a, ia, b, ib, sp } => {
                    let t = &fr.chunk.fused_spans[sp as usize..sp as usize + 8];
                    // Uninit checks in the generic error order, then in-place
                    // reads: no Rc clones for the two lists.
                    check_slot_init(&fr.init, a, t[0], false, &fr.chunk.slot_names)?;
                    check_slot_init(&fr.init, ia, t[1], false, &fr.chunk.slot_names)?;
                    let va = slot_index(&fr.slots, a, ia, t[2])?;
                    check_slot_init(&fr.init, b, t[3], false, &fr.chunk.slot_names)?;
                    check_slot_init(&fr.init, ib, t[4], false, &fr.chunk.slot_names)?;
                    let vb = slot_index(&fr.slots, b, ib, t[5])?;
                    let accv = fused_slot_value(
                        &fr.slots, &fr.init, false, &fr.chunk.slot_names, acc, t[6],
                    )?;
                    let product = match scalar_binop(crate::ast::BinOp::Mul, &va, &vb, t[7]) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Mul, &va, &vb, t[7])?,
                    };
                    let v = match scalar_binop(crate::ast::BinOp::Add, &accv, &product, span) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Add, &accv, &product, span)?,
                    };
                    let s = acc as usize;
                    fr.slots[s] = v;
                    fr.init[s] = true;
                }
                Instr::CmpLocalJump { op, a, b, sp, target } => {
                    let a_span = fr.chunk.fused_spans[sp as usize];
                    let b_span = fr.chunk.fused_spans[sp as usize + 1];
                    let lhs = fused_slot_value(
                        &fr.slots,
                        &fr.init,
                        false,
                        &fr.chunk.slot_names,
                        a,
                        a_span,
                    )?;
                    let rhs = fused_slot_value(
                        &fr.slots,
                        &fr.init,
                        false,
                        &fr.chunk.slot_names,
                        b,
                        b_span,
                    )?;
                    let binop = cmp_op(op);
                    let cond = match scalar_binop(binop, &lhs, &rhs, span) {
                        Some(res) => res?,
                        None => value::binop(binop, &lhs, &rhs, span)?,
                    };
                    if !cond.expect_bool(span, "condition")? {
                        fr.ip = target as usize;
                    }
                }
            }
        }
    }



    fn push(&mut self, v: Value) {
        self.frames.last_mut().unwrap().stack.push(v);
    }





    /// Apply a fused slot op: shared shape-checking for the superinstructions
    /// so the main loop and the contract loop stay byte-identical to the
    /// generic instruction sequences they replace.
    fn call(&mut self, name: &str, args: &[Value], span: Span) -> VResult<()> {
        if let Some(id) = builtins::lookup(name) {
            let v = builtins::call(id, args, span, &self.sink)?;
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

    fn call_function(&mut self, proto: Rc<FnProto>, args: &[Value], span: Span) -> VResult<()> {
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
            let mut slots: Vec<Value> = args.to_vec();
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

        // Native codegen (P3): at the contract-checked call boundary, run the
        // compiled function if one exists. On any slow path the native code
        // returns 1 and the VM body below runs instead, so semantics are
        // exactly the VM's.
        if let Some(nf) = crate::native::lookup(&proto, &self.module) {
            // H2 fast ABI: arguments in registers (up to 8), result raw.
            let mut a = [0u64; 8];
            for (i, v) in args.iter().enumerate().take(8) {
                a[i] = v.to_bits();
            }
            let mut nctx = crate::native::NativeCtx {
                depth: self.frames.len() as u64,
                max_depth: self.limits.max_call_depth as u64,
                max_steps: self.limits.max_steps,
                sink: &self.sink as *const SharedSink,
            };
            let res = nf(&mut nctx, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
            if res != crate::native::FALLBACK {
                let result = unsafe { Value::from_bits(res) };
                let result = self.check_ensures(&proto, &args, result, old_snapshots)?;
                self.push(result);
                return Ok(());
            }
        }

        let mut slots: Vec<Value> = args.to_vec();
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
            self.steps += 1;
            if self.steps > self.limits.max_steps {
                return err(
                    ErrorKind::StepBudget,
                    span,
                    "step budget exceeded (possible infinite loop)",
                );
            }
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
                        return Err(name_error(&name, span, &chunk.slot_names));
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
                        return Err(global_name_error(
                            &name,
                            span,
                            self.functions.keys().map(|s| s.as_str()),
                            self.globals.keys().map(|s| s.as_str()),
                        ));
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
                    stack.push(fast_index(&obj, &idx, span)?);
                }
                Instr::SetIndex => {
                    // Stack holds [value, obj, index] (RHS compiled first).
                    let idx = stack.pop().unwrap_or(Value::None);
                    let obj = stack.pop().unwrap_or(Value::None);
                    let val = stack.pop().unwrap_or(Value::None);
                    value::index_assign(&obj, &idx, val, span)?;
                }
                Instr::IncLocal { slot, sp } => {
                    let read_span = chunk.fused_spans[sp as usize];
                    let lhs = fused_slot_value(
                        &slots, &init, true, &chunk.slot_names, slot, read_span,
                    )?;
                    let one = Value::Int(1);
                    let v = match scalar_binop(crate::ast::BinOp::Add, &lhs, &one, span) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Add, &lhs, &one, span)?,
                    };
                    let s = slot as usize;
                    while slots.len() <= s {
                        slots.push(Value::None);
                        init.push(false);
                    }
                    slots[s] = v;
                    init[s] = true;
                }
                Instr::IncLocalJump { slot, sp, target } => {
                    let read_span = chunk.fused_spans[sp as usize];
                    let lhs = fused_slot_value(
                        &slots, &init, true, &chunk.slot_names, slot, read_span,
                    )?;
                    let one = Value::Int(1);
                    let v = match scalar_binop(crate::ast::BinOp::Add, &lhs, &one, span) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Add, &lhs, &one, span)?,
                    };
                    let s = slot as usize;
                    while slots.len() <= s {
                        slots.push(Value::None);
                        init.push(false);
                    }
                    slots[s] = v;
                    init[s] = true;
                    ip = target as usize;
                }
                Instr::OpLocal { op, slot, sp } => {
                    let read_span = chunk.fused_spans[sp as usize];
                    let lhs = fused_slot_value(
                        &slots, &init, true, &chunk.slot_names, slot, read_span,
                    )?;
                    let v = match op {
                        3..=5 => {
                            let mul_span = chunk.fused_spans[sp as usize + 1];
                            let b = stack.pop().unwrap_or(Value::None);
                            let a = stack.pop().unwrap_or(Value::None);
                            let product =
                                match scalar_binop(crate::ast::BinOp::Mul, &a, &b, mul_span) {
                                    Some(res) => res?,
                                    None => value::binop(crate::ast::BinOp::Mul, &a, &b, mul_span)?,
                                };
                            let binop = local_op(op % 3);
                            match scalar_binop(binop, &lhs, &product, span) {
                                Some(res) => res?,
                                None => value::binop(binop, &lhs, &product, span)?,
                            }
                        }
                        _ => {
                            let rhs = stack.pop().unwrap_or(Value::None);
                            let binop = local_op(op);
                            match scalar_binop(binop, &lhs, &rhs, span) {
                                Some(res) => res?,
                                None => value::binop(binop, &lhs, &rhs, span)?,
                            }
                        }
                    };
                    let s = slot as usize;
                    while slots.len() <= s {
                        slots.push(Value::None);
                        init.push(false);
                    }
                    slots[s] = v;
                    init[s] = true;
                }
                Instr::GetIndexLL { obj, idx, sp } => {
                    let obj_span = chunk.fused_spans[sp as usize];
                    let idx_span = chunk.fused_spans[sp as usize + 1];
                    let list = fused_slot_value(
                        &slots, &init, true, &chunk.slot_names, obj, obj_span,
                    )?;
                    let index = fused_slot_value(
                        &slots, &init, true, &chunk.slot_names, idx, idx_span,
                    )?;
                    stack.push(fast_index(&list, &index, span)?);
                }
                Instr::SetIndexLL { obj, idx, sp } => {
                    let obj_span = chunk.fused_spans[sp as usize];
                    let idx_span = chunk.fused_spans[sp as usize + 1];
                    let val = stack.pop().unwrap_or(Value::None);
                    let list = fused_slot_value(
                        &slots, &init, true, &chunk.slot_names, obj, obj_span,
                    )?;
                    let index = fused_slot_value(
                        &slots, &init, true, &chunk.slot_names, idx, idx_span,
                    )?;
                    value::index_assign(&list, &index, val, span)?;
                }
                Instr::MatmulStep { acc, a, ia, ib, b, ib2, ic, sp } => {
                    let t = &chunk.fused_spans[sp as usize..sp as usize + 12];
                    check_slot_init(&init, acc, t[0], true, &chunk.slot_names)?;
                    let accv = slots[acc as usize].clone();
                    check_slot_init(&init, a, t[1], true, &chunk.slot_names)?;
                    check_slot_init(&init, ia, t[2], true, &chunk.slot_names)?;
                    let va = slot_index(&slots, a, ia, t[3])?;
                    check_slot_init(&init, ib, t[4], true, &chunk.slot_names)?;
                    let va2 = fast_index(&va, &slots[ib as usize], t[5])?;
                    check_slot_init(&init, b, t[6], true, &chunk.slot_names)?;
                    check_slot_init(&init, ib2, t[7], true, &chunk.slot_names)?;
                    let vb = slot_index(&slots, b, ib2, t[8])?;
                    check_slot_init(&init, ic, t[9], true, &chunk.slot_names)?;
                    let vb2 = fast_index(&vb, &slots[ic as usize], t[10])?;
                    let product = match scalar_binop(crate::ast::BinOp::Mul, &va2, &vb2, t[11]) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Mul, &va2, &vb2, t[11])?,
                    };
                    let v = match scalar_binop(crate::ast::BinOp::Add, &accv, &product, span) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Add, &accv, &product, span)?,
                    };
                    let s = acc as usize;
                    slots[s] = v;
                    init[s] = true;
                }
                Instr::AxpyStep { acc, a, ia, b, ib, sp } => {
                    let t = &chunk.fused_spans[sp as usize..sp as usize + 8];
                    let list_a =
                        fused_slot_value(&slots, &init, true, &chunk.slot_names, a, t[0])?;
                    let index_a =
                        fused_slot_value(&slots, &init, true, &chunk.slot_names, ia, t[1])?;
                    let va = fast_index(&list_a, &index_a, t[2])?;
                    let list_b =
                        fused_slot_value(&slots, &init, true, &chunk.slot_names, b, t[3])?;
                    let index_b =
                        fused_slot_value(&slots, &init, true, &chunk.slot_names, ib, t[4])?;
                    let vb = fast_index(&list_b, &index_b, t[5])?;
                    let accv =
                        fused_slot_value(&slots, &init, true, &chunk.slot_names, acc, t[6])?;
                    let product = match scalar_binop(crate::ast::BinOp::Mul, &va, &vb, t[7]) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Mul, &va, &vb, t[7])?,
                    };
                    let v = match scalar_binop(crate::ast::BinOp::Add, &accv, &product, span) {
                        Some(res) => res?,
                        None => value::binop(crate::ast::BinOp::Add, &accv, &product, span)?,
                    };
                    let s = acc as usize;
                    while slots.len() <= s {
                        slots.push(Value::None);
                        init.push(false);
                    }
                    slots[s] = v;
                    init[s] = true;
                }
                Instr::CmpLocalJump { op, a, b, sp, target } => {
                    let a_span = chunk.fused_spans[sp as usize];
                    let b_span = chunk.fused_spans[sp as usize + 1];
                    let lhs =
                        fused_slot_value(&slots, &init, true, &chunk.slot_names, a, a_span)?;
                    let rhs =
                        fused_slot_value(&slots, &init, true, &chunk.slot_names, b, b_span)?;
                    let binop = cmp_op(op);
                    let cond = match scalar_binop(binop, &lhs, &rhs, span) {
                        Some(res) => res?,
                        None => value::binop(binop, &lhs, &rhs, span)?,
                    };
                    if !cond.expect_bool(span, "condition")? {
                        ip = target as usize;
                    }
                }
                Instr::GetIndexSL { idx, sp } => {
                    let idx_span = chunk.fused_spans[sp as usize];
                    let obj = stack.pop().unwrap_or(Value::None);
                    let index = fused_slot_value(
                        &slots, &init, true, &chunk.slot_names, idx, idx_span,
                    )?;
                    stack.push(fast_index(&obj, &index, span)?);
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
                Instr::AssertList => {
                    let v = stack.pop().unwrap_or(Value::None);
                    if v.is_list_cell() {
                        stack.push(v);
                    } else {
                        return err(
                            ErrorKind::Type,
                            span,
                            format!("list comprehension expects a list, got {}", v.type_name()),
                        );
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
                        let mut cands: Vec<&str> =
                            self.functions.keys().map(|s| s.as_str()).collect();
                        cands.extend(builtins::BUILTIN_NAMES.iter().map(|(n, _)| *n));
                        let mut e = crate::error::HelixError::new(
                            ErrorKind::Name,
                            span,
                            format!("unknown function '{name}'"),
                        );
                        if let Some(s) = crate::error::suggest_name(&name, cands) {
                            e = e.with_help(format!("did you mean '{s}'?"));
                        }
                        return Err(e);
                    }
                }
                Instr::CallBuiltin(id, argc) => {
                    let len = stack.len();
                    let args: Vec<Value> = stack.split_off(len - argc as usize);
                    let v = builtins::call(builtins::from_u8(id), &args, span, &self.sink)?;
                    stack.push(v);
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

/// List index with one RefCell borrow when the shape is (list, int-like);
/// falls back to the full dynamic path otherwise. Semantics are exactly
/// `value::index_value`.
/// Index a list held in a slot without cloning its `Rc`: the borrow lives
/// only long enough to copy the element out. Falls back to `fast_index`
/// (same semantics) for any non-(list, int-like) shape.
#[inline]
fn slot_index(slots: &[Value], obj: u16, idx: u16, span: Span) -> VResult<Value> {
    // The caller has already run the uninit checks in generic order; this
    // helper only avoids cloning the operands.
    let objv = &slots[obj as usize];
    let idxv = &slots[idx as usize];
    if objv.is_list_cell() && idxv.as_i64().is_some() {
        return objv
            .with_list(|items| {
                let i = idxv.check_index(items.len(), span)?;
                Ok(items[i].clone())
            })
            .expect("is_list_cell checked");
    }
    fast_index(objv, idxv, span)
}


#[inline]
fn fast_index(obj: &Value, idx: &Value, span: Span) -> VResult<Value> {
    if obj.is_list_cell() && idx.as_i64().is_some() {
        return obj
            .with_list(|items| {
                let i = idx.check_index(items.len(), span)?;
                Ok(items[i].clone())
            })
            .expect("is_list_cell checked");
    }
    value::index_value(obj, idx, span)
}

/// Scalar fast path shared by the VM and the fused slot ops: `None` means
/// the dynamic binop must take over (lists, strings, bools, mixed coercions);
/// `Some` carries exactly `value::binop`'s result or error.
#[inline]
fn scalar_binop(
    op: crate::ast::BinOp,
    l: &Value,
    r: &Value,
    span: Span,
) -> Option<VResult<Value>> {
    use crate::ast::BinOp as B;
    if l.is_double() && r.is_double() {
        let (x, y) = (l.double_bits(), r.double_bits());
        return Some(match op {
            B::Add => Ok(Value::Float(x + y)),
            B::Sub => Ok(Value::Float(x - y)),
            B::Mul => Ok(Value::Float(x * y)),
            B::Div => {
                if y == 0.0 {
                    return Some(err(
                        ErrorKind::ZeroDivision,
                        span,
                        "float division by zero",
                    ));
                }
                Ok(Value::Float(x / y))
            }
            B::Lt => Ok(Value::Bool(lt_f64(x, y))),
            B::Le => Ok(Value::Bool(le_f64(x, y))),
            B::Gt => Ok(Value::Bool(lt_f64(y, x))),
            B::Ge => Ok(Value::Bool(le_f64(y, x))),
            _ => return None,
        });
    }
    if l.is_imm_int() && r.is_imm_int() {
        let (x, y) = (l.imm_int_bits(), r.imm_int_bits());
        return Some(match op {
            B::Add => match x.checked_add(y) {
                Some(v) => Ok(Value::Int(v)),
                None => err(ErrorKind::Overflow, span, "integer overflow in '+'"),
            },
            B::Sub => match x.checked_sub(y) {
                Some(v) => Ok(Value::Int(v)),
                None => err(ErrorKind::Overflow, span, "integer overflow in '-'"),
            },
            B::Mul => match x.checked_mul(y) {
                Some(v) => Ok(Value::Int(v)),
                None => err(ErrorKind::Overflow, span, "integer overflow in '*'"),
            },
            B::Lt => Ok(Value::Bool(x < y)),
            B::Le => Ok(Value::Bool(x <= y)),
            B::Gt => Ok(Value::Bool(x > y)),
            B::Ge => Ok(Value::Bool(x >= y)),
            B::Eq => Ok(Value::Bool(x == y)),
            B::Ne => Ok(Value::Bool(x != y)),
            _ => return None,
        });
    }
    None
}

/// Fused CmpLocalJump opcode -> BinOp (0 Lt, 1 Gt, 2 Le, 3 Ge).
fn cmp_op(op: u8) -> crate::ast::BinOp {
    match op {
        0 => crate::ast::BinOp::Lt,
        1 => crate::ast::BinOp::Gt,
        2 => crate::ast::BinOp::Le,
        _ => crate::ast::BinOp::Ge,
    }
}

/// OpLocal opcode -> arithmetic BinOp (0 Add, 1 Sub, 2 Mul; 3..5 are the
/// fused-multiply forms of the same three).
fn local_op(op: u8) -> crate::ast::BinOp {
    match op {
        0 | 3 => crate::ast::BinOp::Add,
        1 | 4 => crate::ast::BinOp::Sub,
        _ => crate::ast::BinOp::Mul,
    }
}

/// Float comparison with the same NaN fallback as `value::compare`:
/// unordered compares equal, so `NaN < x` is false and `NaN <= x` is false.
fn lt_f64(a: f64, b: f64) -> bool {
    a.partial_cmp(&b).map(|o| o == std::cmp::Ordering::Less).unwrap_or(false)
}

fn le_f64(a: f64, b: f64) -> bool {
    a.partial_cmp(&b)
        .map(|o| o != std::cmp::Ordering::Greater)
        .unwrap_or(true)
}

