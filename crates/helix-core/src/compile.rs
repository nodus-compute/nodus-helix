//! Bytecode compiler: AST → chunks for the stack VM.
//!
//! The instruction set is deliberately small (47 opcodes). Contract clauses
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
    /// pop; require a list; error `"list comprehension expects a list, got {type}"`.
    AssertList,
    /// `x = x + 1` in function scope: read slot (error at the extra span if
    /// never assigned), add 1 with the exact generic `+` semantics, store.
    IncLocal { slot: u16, sp: u16 },
    /// `IncLocal` fused with the loop back-edge `Jump(target)`: identical
    /// semantics and error spans (the jump cannot fail).
    IncLocalJump { slot: u16, sp: u16, target: u32 },
    /// `x = x OP e` in function scope (OP in {+,-,*}): compile e, then read
    /// slot, apply OP with the exact generic semantics, store.
    OpLocal { op: u8, slot: u16, sp: u16 },
    /// `a[i]` where both names are function-scope slots: read both (errors
    /// at the two extra spans if never assigned), index with the exact
    /// generic GetIndex semantics.
    GetIndexLL { obj: u16, idx: u16, sp: u16 },
    /// `E[i]` where the index name is a slot and the object was just
    /// computed onto the stack: pop the object, read the index slot
    /// (error at the extra span if never assigned), index with the exact
    /// generic GetIndex semantics.
    GetIndexSL { idx: u16, sp: u16 },
    /// The axpy-shaped accumulator `acc = acc + a[i] * b[j]` when all five
    /// names are slots: reads acc, a, i, b, j in the generic order (errors
    /// at the fused spans), computes `a[i] * b[j]` with the exact generic
    /// Mul semantics (span carried in the fused table), then stores
    /// `acc + product` with the exact generic Add semantics. Rounding is
    /// identical to the generic sequence: the product is rounded before
    /// the add, exactly as separate Mul and Add instructions round.
    AxpyStep {
        acc: u16,
        a: u16,
        ia: u16,
        b: u16,
        ib: u16,
        sp: u16,
    },
    /// `acc = acc + A[r][k] * B[k][c]` when all six names are slots: the
    /// two-level-indexed axpy. Reads and errors in the generic order (acc,
    /// A, r, A[r], k, A[r][k], B, k, B[k], c, B[k][c], Mul, Add), with the
    /// same rounding as separate Mul and Add instructions.
    MatmulStep {
        acc: u16,
        a: u16,
        ia: u16,
        ib: u16,
        b: u16,
        ib2: u16,
        ic: u16,
        sp: u16,
    },
    /// `a[i] = e` where both names are slots: value is below on the stack;
    /// read both slots (errors at the two extra spans), index-assign.
    SetIndexLL { obj: u16, idx: u16, sp: u16 },
    /// `a OP b` over two slots fused with the conditional jump (OP in
    /// {<,>,<=,>=}): reads both (errors at the two extra spans), compares
    /// with the exact generic semantics (the result is always a bool, so
    /// the dropped BoolCheck could never fire), jumps to `target` when
    /// false.
    CmpLocalJump { op: u8, a: u16, b: u16, sp: u16, target: u32 },
    /// Raise a runtime error (kind name) with the message constant.
    FailName(u16),
    /// Raise a runtime error (kind type) with the message constant.
    FailType(u16),
    /// Register the function prototype (module scope, at the `def` line).
    MakeFunc(u16),
    /// Call: pop `argc` args (they were pushed left-to-right); name is a
    /// string constant.
    Call(u16, u16),
    /// Call a builtin resolved at compile time: pop `argc` args, call the
    /// builtin with id `u8` (builtins always shadow user functions, so the
    /// resolution is exact). Saves the name lookup and String allocation.
    CallBuiltin(u8, u16),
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
    /// Extra spans for fused (super)instructions: uninit-read spans that the
    /// generic instruction sequence would have carried. Fused instructions
    /// index into this table; their own span (in `spans`) is the span of the
    /// operation itself, exactly as the generic sequence used.
    pub fused_spans: Vec<Span>,
    /// H1: for each instruction, the ip of the first instruction of the
    /// statement that contains it (`u32::MAX` while a statement is being
    /// compiled). The native module chunk resumes in the VM at this ip when
    /// it bails out, so the VM re-executes the whole statement from a clean
    /// stack.
    pub stmt_resume: Vec<u32>,
    /// Native module-chunk cache (H1): the compiled native entry and the
    /// global names in slot order, filled on first use.
    pub native_main: std::cell::OnceCell<Option<(crate::native::NativeMainFn, Vec<String>)>>,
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
            fused_spans: Vec::new(),
            stmt_resume: Vec::new(),
            native_main: std::cell::OnceCell::new(),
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
    /// Native-codegen cache (P3): filled on first call, `None` when the
    /// function is outside the natively compilable subset.
    pub native: std::cell::OnceCell<Option<crate::native::NativeFn>>,
    /// Index-expression spans whose bounds check was statically discharged
    /// (V2): the native compiler skips the bounds guard at these sites.
    pub bounds_elided: Vec<Span>,
    /// Accumulator-assignment spans of counted integer reduction loops whose
    /// reassociated sum was statically discharged as overflow-free (I1b):
    /// the native compiler may run those loops with several accumulators.
    pub overflow_elided: Vec<Span>,
    /// K2: assignment spans of counted elementwise loops whose output list
    /// the freshness analysis proved to be a fresh, unshared local list:
    /// the native compiler may run the raw-buffer helper over list storage.
    pub list_ew_elided: Vec<Span>,
    /// N1: the function body AST, used by the native compiler's typed
    /// counted-loop lowering (slot types and loop structure are read from
    /// the AST; spans tie bound checks to the same-compile discharge plan).
    pub body_ast: Rc<Vec<crate::ast::Stmt>>,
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
    compile_with_verified(program, src, &crate::verify::VerifiedClauses::new())
}

/// Compile with a static-discharge elision plan: clauses the same-compile
/// Z3 discharge proved (VERIFIED) get no runtime check chunk.
pub fn compile_with_verified(
    program: &Program,
    src: &str,
    verified: &crate::verify::VerifiedClauses,
) -> CompiledModule {
    compile_with_plans(program, src, verified, &crate::verify::BoundsElision::new())
}

/// Compile with both elision plans: VERIFIED contract clauses (no runtime
/// check chunks) and discharged bounds checks (no native bounds guard).
pub fn compile_with_plans(
    program: &Program,
    src: &str,
    verified: &crate::verify::VerifiedClauses,
    bounds: &crate::verify::BoundsElision,
) -> CompiledModule {
    compile_with_all_plans(
        program,
        src,
        verified,
        bounds,
        &crate::verify::OverflowElision::new(),
        &crate::verify::ListElementwiseElision::new(),
    )
}

/// Compile with all four elision plans: VERIFIED contract clauses, discharged
/// bounds checks, discharged overflow-free integer reductions (I1b), and
/// proven fresh/unshared list elementwise loops (K2).
pub fn compile_with_all_plans(
    program: &Program,
    src: &str,
    verified: &crate::verify::VerifiedClauses,
    bounds: &crate::verify::BoundsElision,
    overflow: &crate::verify::OverflowElision,
    list_ew: &crate::verify::ListElementwiseElision,
) -> CompiledModule {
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
            let proto = compile_function(func, src, verified, bounds, overflow, list_ew);
            let idx = module.funcs.len();
            module.func_index.insert(func.name.clone(), idx);
            module.funcs.push(Rc::new(proto));
        }
    }

    module.main = Some(Rc::new(main));
    module
}

fn compile_function(
    func: &FunctionDef,
    src: &str,
    verified: &crate::verify::VerifiedClauses,
    bounds: &crate::verify::BoundsElision,
    overflow: &crate::verify::OverflowElision,
    list_ew: &crate::verify::ListElementwiseElision,
) -> FnProto {
    let nparams = func.params.len() as u16;
    let mut has_ensures = false;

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
        if verified.is_verified(&func.name, clause.kind, ordinal + 1) {
            continue;
        }
        if is_ensures {
            has_ensures = true;
        }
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

    let mut bounds_elided: Vec<Span> = Vec::new();
    if !bounds.is_empty() {
        for (start, end) in bounds.iter() {
            bounds_elided.push(Span::new(*start, *end));
        }
    }
    let mut overflow_elided: Vec<Span> = Vec::new();
    if !overflow.is_empty() {
        for (start, end) in overflow.iter() {
            overflow_elided.push(Span::new(*start, *end));
        }
    }
    let mut list_ew_elided: Vec<Span> = Vec::new();
    if !list_ew.is_empty() {
        for (start, end) in list_ew.iter() {
            list_ew_elided.push(Span::new(*start, *end));
        }
    }
    FnProto {
        name: func.name.clone(),
        params: func.params.clone(),
        nparams,
        body,
        contracts,
        has_ensures,
        native: std::cell::OnceCell::new(),
        bounds_elided,
        overflow_elided,
        list_ew_elided,
        body_ast: Rc::new(func.body.clone()),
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
        chunk.stmt_resume.push(u32::MAX);
    }

    /// If the last three instructions are `LoadLocal a, LoadLocal b, OP`
    /// (OP = GetIndex or SetIndex), replace them with the fused slot-pair
    /// form built by `make`. The two LoadLocals' spans move into the fused
    /// span table so uninit-read errors keep their exact positions.
    fn fuse_pair_loads(
        &mut self,
        chunk: &mut Chunk,
        make: impl Fn(u16, u16, u16) -> Instr,
    ) {
        let n = chunk.code.len();
        if n < 3 {
            return;
        }
        let opcode = &chunk.code[n - 1];
        if !matches!(opcode, Instr::GetIndex | Instr::SetIndex) {
            return;
        }
        let obj = match &chunk.code[n - 3] {
            Instr::LoadLocal(o) => *o,
            _ => {
                // Object is a computed stack value; fuse the index load
                // only (GetIndexSL). Not available for SetIndex, whose
                // stack layout has the value on top.
                if !matches!(opcode, Instr::GetIndex) {
                    return;
                }
                let idx = match &chunk.code[n - 2] {
                    Instr::LoadLocal(i) => *i,
                    _ => return,
                };
                let idx_span = chunk.spans[n - 2];
                let span = chunk.spans[n - 1];
                let sp = chunk.fused_spans.len() as u16;
                chunk.fused_spans.push(idx_span);
                chunk.code.truncate(n - 2);
                chunk.spans.truncate(n - 2);
                chunk.stmt_resume.truncate(n - 2);
                self.emit(chunk, Instr::GetIndexSL { idx, sp }, span);
                return;
            }
        };
        let idx = match &chunk.code[n - 2] {
            Instr::LoadLocal(i) => *i,
            _ => return,
        };
        let obj_span = chunk.spans[n - 3];
        let idx_span = chunk.spans[n - 2];
        let span = chunk.spans[n - 1];
        let sp = chunk.fused_spans.len() as u16;
        chunk.fused_spans.push(obj_span);
        chunk.fused_spans.push(idx_span);
        chunk.code.truncate(n - 3);
        chunk.spans.truncate(n - 3);
        chunk.stmt_resume.truncate(n - 3);
        self.emit(chunk, make(obj, idx, sp), span);
    }

    /// If the last emitted instruction is `Mul` and the pending local op is
    /// arithmetic, fold the product into the store: `x = x OP (a * b)`
    /// compiles to [a, b, OpLocalMul { op, slot }] with slot updated as
    /// `slot OP (a*b)` — identical to the generic [.., a, b, Mul, OpLocal]
    /// sequence because both round `a*b` before applying OP.
    fn take_mul_shape(&mut self, chunk: &mut Chunk) -> Option<Span> {
        if matches!(chunk.code.last(), Some(Instr::Mul)) {
            let span = chunk.spans.pop().unwrap();
            chunk.code.pop();
            chunk.stmt_resume.pop();
            Some(span)
        } else {
            None
        }
    }

    /// `acc = acc + A[r][k] * B[k][c]` with acc, A, r, k, B, c all
    /// function-scope slots: returns the operand slots plus the read spans
    /// in the generic error order (acc, A, r, A[r], k, A[r][k], B, k, B[k],
    /// c, B[k][c], Mul). The add's errors use the instruction's own span.
    fn matmul_shape(
        &self,
        acc: &str,
        e: &Expr,
        acc_span: Span,
    ) -> Option<(u16, u16, u16, u16, u16, u16, [Span; 12])> {
        let Expr::Binary { op: BinOp::Mul, left, right, .. } = e else {
            return None;
        };
        let Expr::Index { obj: lo, index: lib, .. } = left.as_ref() else {
            return None;
        };
        let Expr::Index { obj: aobj, index: iax, .. } = lo.as_ref() else {
            return None;
        };
        let Expr::Name { name: an, span: asp } = aobj.as_ref() else {
            return None;
        };
        let Expr::Name { name: ian, span: iasp } = iax.as_ref() else {
            return None;
        };
        let Expr::Name { name: ibn, span: ibsp } = lib.as_ref() else {
            return None;
        };
        let Expr::Index { obj: ro, index: ric, .. } = right.as_ref() else {
            return None;
        };
        let Expr::Index { obj: bobj, index: ibx, .. } = ro.as_ref() else {
            return None;
        };
        let Expr::Name { name: bn, span: bsp } = bobj.as_ref() else {
            return None;
        };
        let Expr::Name { name: ib2n, span: ib2sp } = ibx.as_ref() else {
            return None;
        };
        let Expr::Name { name: icn, span: icsp } = ric.as_ref() else {
            return None;
        };
        let acc_slot = self.slots.get(acc).copied()?;
        let a = self.slots.get(an).copied()?;
        let ia = self.slots.get(ian).copied()?;
        let ib = self.slots.get(ibn).copied()?;
        let b = self.slots.get(bn).copied()?;
        let ib2 = self.slots.get(ib2n).copied()?;
        let ic = self.slots.get(icn).copied()?;
        let _ = acc_slot;
        Some((
            a,
            ia,
            ib,
            b,
            ib2,
            ic,
            [
                acc_span,
                *asp,
                *iasp,
                lo.span(),
                *ibsp,
                left.span(),
                *bsp,
                *ib2sp,
                ro.span(),
                *icsp,
                right.span(),
                e.span(),
            ],
        ))
    }

    /// `acc = acc + a[i] * b[j]` with acc, a, i, b, j all function-scope
    /// slots: returns the four operand slots plus the read spans in the
    /// generic error order (acc, a, ia, b, ib).
    fn axpy_shape(
        &self,
        acc: &str,
        e: &Expr,
        acc_span: Span,
    ) -> Option<(u16, u16, u16, u16, [Span; 8])> {
        let Expr::Binary { op: BinOp::Mul, left, right, .. } = e else {
            return None;
        };
        let Expr::Index { obj: ao, index: ai, .. } = left.as_ref() else {
            return None;
        };
        let Expr::Index { obj: bo, index: bi, .. } = right.as_ref() else {
            return None;
        };
        let (Expr::Name { name: an, span: asp }, Expr::Name { name: ain, span: aisp }) =
            (ao.as_ref(), ai.as_ref())
        else {
            return None;
        };
        let (Expr::Name { name: bn, span: bsp }, Expr::Name { name: bin_, span: bidi }) =
            (bo.as_ref(), bi.as_ref())
        else {
            return None;
        };
        let acc_slot = self.slots.get(acc).copied()?;
        let a = self.slots.get(an).copied()?;
        let ia = self.slots.get(ain).copied()?;
        let b = self.slots.get(bn).copied()?;
        let ib = self.slots.get(bin_).copied()?;
        // Side-table spans in the generic error order: a, ia, a[i] (index
        // errors), b, ib, b[j], acc, then the multiply itself. The add's
        // errors use the instruction's own span, exactly as the generic
        // OpLocal did.
        let _ = acc_slot;
        Some((
            a,
            ia,
            b,
            ib,
            [*asp, *aisp, left.span(), *bsp, *bidi, right.span(), acc_span, e.span()],
        ))
    }

    /// If the trailing instructions are `LoadLocal a, LoadLocal b, CMP`
    /// with CMP in {Lt, Gt, Le, Ge}, drop them and return the fused
    /// compare-over-slots shape. The caller emits `CmpLocalJump` (fusing
    /// the conditional jump) or re-emits the generic sequence when the
    /// jump site is not a plain false-jump.
    fn take_lt_shape(&mut self, chunk: &mut Chunk) -> Option<(u8, u16, u16, u16, Span)> {
        let n = chunk.code.len();
        if n < 3 {
            return None;
        }
        let op = match &chunk.code[n - 1] {
            Instr::Lt => 0u8,
            Instr::Gt => 1,
            Instr::Le => 2,
            Instr::Ge => 3,
            _ => return None,
        };
        let (a, b) = match (&chunk.code[n - 3], &chunk.code[n - 2]) {
            (Instr::LoadLocal(a), Instr::LoadLocal(b)) => (*a, *b),
            _ => return None,
        };
        let a_span = chunk.spans[n - 3];
        let b_span = chunk.spans[n - 2];
        let span = chunk.spans[n - 1];
        let sp = chunk.fused_spans.len() as u16;
        chunk.fused_spans.push(a_span);
        chunk.fused_spans.push(b_span);
        chunk.code.truncate(n - 3);
        chunk.spans.truncate(n - 3);
        chunk.stmt_resume.truncate(n - 3);
        Some((op, a, b, sp, span))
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
            Instr::CmpLocalJump { target: t, .. } => *t = target,
            other => unreachable!("patch on non-jump: {other:?}"),
        }
    }

    fn here(&self, chunk: &Chunk) -> u32 {
        chunk.code.len() as u32
    }

    // ---- statements ------------------------------------------------------

    fn compile_stmt(&mut self, chunk: &mut Chunk, stmt: &Stmt) {
        let start = chunk.code.len() as u32;
        self.compile_stmt_inner(chunk, stmt);
        for i in start as usize..chunk.code.len() {
            if chunk.stmt_resume[i] == u32::MAX {
                chunk.stmt_resume[i] = start;
            }
        }
    }

    fn compile_stmt_inner(&mut self, chunk: &mut Chunk, stmt: &Stmt) {
        match stmt {
            Stmt::Expr { expr } => {
                self.compile_expr(chunk, expr);
                self.emit(chunk, Instr::Pop, expr.span());
            }
            Stmt::Assign { target, value, span } => {
                // Superinstructions for the accumulator shapes every
                // counting loop uses. Fusion is only sound when the target
                // is an existing slot (an unknown name must keep the generic
                // path's compile-time name error).
                if !self.is_module {
                    if let Expr::Binary { op, left, right, .. } = value {
                        if let Expr::Name { name: lname, span: lspan } = left.as_ref() {
                            if lname == target {
                                if let Some(&slot) = self.slots.get(target) {
                                    let sp = {
                                        let s = chunk.fused_spans.len() as u16;
                                        chunk.fused_spans.push(*lspan);
                                        s
                                    };
                                    match (op, right.as_ref()) {
                                        (BinOp::Add, Expr::Int { value: 1, .. }) => {
                                            self.emit(
                                                chunk,
                                                Instr::IncLocal { slot, sp },
                                                value.span(),
                                            );
                                            return;
                                        }
                                        (BinOp::Add, e) => {
                                            if let Some(mm) = self.matmul_shape(target, e, *lspan) {
                                                let (a, ia, ib, b, ib2, ic, spans12) = mm;
                                                let sp = chunk.fused_spans.len() as u16;
                                                for s in spans12 {
                                                    chunk.fused_spans.push(s);
                                                }
                                                self.emit(
                                                    chunk,
                                                    Instr::MatmulStep {
                                                        acc: slot,
                                                        a,
                                                        ia,
                                                        ib,
                                                        b,
                                                        ib2,
                                                        ic,
                                                        sp,
                                                    },
                                                    value.span(),
                                                );
                                                return;
                                            }
                                            if let Some(axpy) =
                                                self.axpy_shape(target, e, *lspan)
                                            {
                                                let (a, ia, b, ib, spans8) = axpy;
                                                let sp = chunk.fused_spans.len() as u16;
                                                for s in spans8 {
                                                    chunk.fused_spans.push(s);
                                                }
                                                self.emit(
                                                    chunk,
                                                    Instr::AxpyStep {
                                                        acc: slot,
                                                        a,
                                                        ia,
                                                        b,
                                                        ib,
                                                        sp,
                                                    },
                                                    value.span(),
                                                );
                                                return;
                                            }
                                            self.compile_expr(chunk, e);
                                            let mul_span = self.take_mul_shape(chunk);
                                            let op = if mul_span.is_some() { 3 } else { 0 };
                                            if let Some(ms) = mul_span {
                                                chunk.fused_spans.push(ms);
                                            }
                                            self.emit(
                                                chunk,
                                                Instr::OpLocal { op, slot, sp },
                                                value.span(),
                                            );
                                            return;
                                        }
                                        (BinOp::Sub, e) => {
                                            self.compile_expr(chunk, e);
                                            let mul_span = self.take_mul_shape(chunk);
                                            let op = if mul_span.is_some() { 4 } else { 1 };
                                            if let Some(ms) = mul_span {
                                                chunk.fused_spans.push(ms);
                                            }
                                            self.emit(
                                                chunk,
                                                Instr::OpLocal { op, slot, sp },
                                                value.span(),
                                            );
                                            return;
                                        }
                                        (BinOp::Mul, e) => {
                                            self.compile_expr(chunk, e);
                                            let mul_span = self.take_mul_shape(chunk);
                                            let op = if mul_span.is_some() { 5 } else { 2 };
                                            if let Some(ms) = mul_span {
                                                chunk.fused_spans.push(ms);
                                            }
                                            self.emit(
                                                chunk,
                                                Instr::OpLocal { op, slot, sp },
                                                value.span(),
                                            );
                                            return;
                                        }
                                        _ => {
                                            // Not a fused shape; drop the
                                            // extra span again.
                                            chunk.fused_spans.truncate(sp as usize);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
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
                self.fuse_pair_loads(chunk, |obj, idx, sp| {
                    Instr::SetIndexLL { obj, idx, sp }
                });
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
                    let false_jump = match self.take_lt_shape(chunk) {
                        Some((op, a, b, sp, lt_span)) => {
                            let at = self.here(chunk);
                            self.emit(
                                chunk,
                                Instr::CmpLocalJump { op, a, b, sp, target: 0 },
                                lt_span,
                            );
                            at
                        }
                        None => {
                            let if_cond_idx = self.str_const(chunk, "if condition");
                            self.emit(chunk, Instr::BoolCheck(if_cond_idx), arm.cond.span());
                            let at = self.here(chunk);
                            self.emit(chunk, Instr::JumpIfFalsePop(0), arm.cond.span());
                            at
                        }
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
                let false_jump = match self.take_lt_shape(chunk) {
                    Some((op, a, b, sp, lt_span)) => {
                        let at = self.here(chunk);
                        self.emit(
                            chunk,
                            Instr::CmpLocalJump { op, a, b, sp, target: 0 },
                            lt_span,
                        );
                        at
                    }
                    None => {
                        let while_cond_idx = self.str_const(chunk, "while condition");
                        self.emit(chunk, Instr::BoolCheck(while_cond_idx), cond.span());
                        let at = self.here(chunk);
                        self.emit(chunk, Instr::JumpIfFalsePop(0), cond.span());
                        at
                    }
                };
                for s in body {
                    self.compile_stmt(chunk, s);
                }
                let back = self.here(chunk);
                // Fuse a trailing `IncLocal` with the back-edge jump when no
                // jump targets either position (so control flow is identical).
                let inc_pos = back.wrapping_sub(1);
                let fuse = matches!(chunk.code.last(), Some(Instr::IncLocal { .. }))
                    && !chunk.code.iter().any(|ins| match ins {
                        Instr::Jump(t)
                        | Instr::JumpIfFalsePop(t)
                        | Instr::JumpIfFalseOrPop(t)
                        | Instr::JumpIfTrueOrPop(t)
                        | Instr::JumpIfTruePop(t) => *t == inc_pos || *t == back,
                        Instr::CmpLocalJump { target, .. } => *target == inc_pos || *target == back,
                        _ => false,
                    });
                if fuse {
                    if let Some(Instr::IncLocal { slot, sp }) = chunk.code.last().copied() {
                        *chunk.code.last_mut().unwrap() = Instr::IncLocalJump {
                            slot,
                            sp,
                            target: loop_start,
                        };
                    }
                } else {
                    self.emit(chunk, Instr::Jump(loop_start), *span);
                }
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
            Expr::ListComp { expr, var, iter, cond, span } => {
                self.compile_listcomp(chunk, expr, var, iter, cond.as_deref(), *span)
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
                if let Some(id) = crate::builtins::lookup(name) {
                    self.emit(chunk, Instr::CallBuiltin(id as u8, args.len() as u16), *span);
                } else {
                    self.emit(chunk, Instr::Call(name_idx, args.len() as u16), *span);
                }
            }
            Expr::Index { obj, index, span } => {
                self.compile_expr(chunk, obj);
                self.compile_expr(chunk, index);
                self.emit(chunk, Instr::GetIndex, *span);
                self.fuse_pair_loads(chunk, |obj, idx, sp| {
                    Instr::GetIndexLL { obj, idx, sp }
                });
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

    /// `[e for x in it if c]` desugars to the loop specified in
    /// docs/list-comprehensions.md, using hidden temporaries and a binder
    /// scope for the loop variable (so it shadows an outer `x` inside only).
    fn compile_listcomp(
        &mut self,
        chunk: &mut Chunk,
        elem: &Expr,
        var: &str,
        iter: &Expr,
        cond: Option<&Expr>,
        span: Span,
    ) {
        self.compile_expr(chunk, iter);
        self.emit(chunk, Instr::AssertList, span);
        let it = self.new_temp("lc_it");
        self.emit(chunk, Instr::StoreLocal(it), span);
        self.emit(chunk, Instr::MakeList(0), span);
        let acc = self.new_temp("lc_acc");
        self.emit(chunk, Instr::StoreLocal(acc), span);
        self.konst(chunk, Const::Int(0), span);
        let i = self.new_temp("lc_i");
        self.emit(chunk, Instr::StoreLocal(i), span);
        let loop_start = self.here(chunk);
        self.emit(chunk, Instr::LoadLocal(i), span);
        self.emit(chunk, Instr::LoadLocal(it), span);
        self.emit(chunk, Instr::CallBuiltin(crate::builtins::BuiltinId::Len as u8, 1), span);
        self.emit(chunk, Instr::Lt, span);
        let cond_name = self.str_const(chunk, "while condition");
        self.emit(chunk, Instr::BoolCheck(cond_name), span);
        let exit_at = self.here(chunk);
        self.emit(chunk, Instr::JumpIfFalsePop(0), span);
        // x = __it[__i]
        self.emit(chunk, Instr::LoadLocal(it), span);
        self.emit(chunk, Instr::LoadLocal(i), span);
        self.emit(chunk, Instr::GetIndex, span);
        let x_slot = self.new_temp("lc_var");
        self.emit(chunk, Instr::StoreLocal(x_slot), span);
        self.binder_scopes
            .push([(var.to_string(), x_slot)].into_iter().collect());
        let mut skip_at = None;
        if let Some(c) = cond {
            self.compile_expr(chunk, c);
            let cname = self.str_const(chunk, "if condition");
            self.emit(chunk, Instr::BoolCheck(cname), c.span());
            let at = self.here(chunk);
            self.emit(chunk, Instr::JumpIfFalsePop(0), c.span());
            skip_at = Some(at);
        }
        // __acc = __acc + [e]
        self.emit(chunk, Instr::LoadLocal(acc), span);
        self.compile_expr(chunk, elem);
        self.emit(chunk, Instr::MakeList(1), span);
        self.emit(chunk, Instr::Add, span);
        self.emit(chunk, Instr::StoreLocal(acc), span);
        if let Some(at) = skip_at {
            let after = self.here(chunk);
            self.patch(chunk, at, after);
        }
        self.binder_scopes.pop();
        // __i = __i + 1; loop
        self.emit(chunk, Instr::LoadLocal(i), span);
        self.konst(chunk, Const::Int(1), span);
        self.emit(chunk, Instr::Add, span);
        self.emit(chunk, Instr::StoreLocal(i), span);
        self.emit(chunk, Instr::Jump(loop_start), span);
        let after_loop = self.here(chunk);
        self.patch(chunk, exit_at, after_loop);
        self.emit(chunk, Instr::LoadLocal(acc), span);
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

