//! Cranelift native-codegen pilot (performance campaign P3, extended by N1).
//!
//! Eligible Helix functions (the arithmetic kernel subset: no globals, no
//! strings, no mutation of argument lists, and user calls only to eligible
//! callees defined at or before the caller with no contracts) are compiled to
//! native code with cranelift and invoked at the contract-checked call
//! boundary: the VM checks `requires`, calls the native function, and checks
//! `ensures` on the returned value. Native code calls other native functions
//! directly (including itself, for self-recursion) under a shared call-depth
//! guard seeded from the VM's frame count.
//!
//! Execution is speculative. The native code implements only the fast paths
//! (doubles, in-range immediate ints, in-bounds list indices, no errors) and
//! bails out to the VM on anything else — an uninitialized slot, a boxed int,
//! a mixed-type operation, a division by zero, a bounds error, an exhausted
//! step budget. On bail-out the VM runs the function body itself, so results,
//! error text, and spans are exactly the VM's. Because eligible functions
//! never mutate a list that existed before the call (every `SetIndexLL`
//! targets a list created inside the call), re-running the body after a
//! bail-out has no observable side effect.
//!
//! Values are the same 64-bit NaN-boxed words the VM uses; the native code
//! manipulates them directly and calls small `extern "C"` runtime helpers for
//! anything that touches the heap (list indexing, list creation, builtins).

use crate::builtins::{self, BuiltinId, SharedSink};
use crate::compile::{Chunk, Const, FnProto, Instr};
use crate::span::Span;
use crate::value::{self, Value};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{
    AbiParam, Block, Endianness, InstBuilder, MemFlagsData, StackSlotData, StackSlotKind,
    Value as CValue,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{default_libcall_names, FuncId, Linkage, Module};
use std::cell::RefCell;
use std::collections::HashMap;
use std::mem::ManuallyDrop;

mod typed_loops;

/// Per-call context shared by native functions: the native call depth and
/// its limit (the VM's `max_call_depth`). A call that would exceed the limit
/// bails out to the VM, which raises the exact recursion error.
#[repr(C)]
pub struct NativeCtx {
    pub depth: u64,
    pub max_depth: u64,
    pub max_steps: u64,
    pub sink: *const SharedSink,
}

/// Native function ABI (H2 fast ABI): `(ctx, a0..a7) -> result bits | FALLBACK`.
/// Arguments are passed raw in registers (up to 7 in registers plus ctx; the
/// 8th spills to the stack); the callee borrows them and never clones or
/// drops a parameter slot (eligible functions never write parameter slots).
/// The result is returned raw; `FALLBACK` (an invalid Value word) means the
/// caller must run the function in the VM.
pub type NativeFn =
    extern "C" fn(*mut NativeCtx, u64, u64, u64, u64, u64, u64, u64, u64) -> u64;

/// Sentinel returned by a native function or the native module chunk when
/// the fast path cannot continue: an invalid Value word (reserved band, not
/// 8-aligned, not a bool/None sentinel), so it can never collide with a
/// real result.
pub const FALLBACK: u64 = 0xFFFF_8000_0000_0003;

/// State shared with the native module chunk: the VM resumes at `ip` when
/// the native chunk returns `FALLBACK`.
#[repr(C)]
pub struct MainState {
    pub ip: u64,
}

/// Native module-chunk ABI: `(globals, nglobals, ctx, state) -> result | FALLBACK`.
pub type NativeMainFn =
    extern "C" fn(*mut u64, u64, *mut NativeCtx, *mut MainState) -> u64;

const BAND: u64 = value::BITS_BAND;
const NONINT: u64 = value::BITS_NONINT;
const INT_PAYLOAD: u64 = value::BITS_INT_PAYLOAD;
const BOOL_FALSE: u64 = value::BITS_BOOL_FALSE;
const BOOL_TRUE: u64 = value::BITS_BOOL_TRUE;
const NONE: u64 = value::BITS_NONE;
const NEG_NAN_MIN: u64 = value::BITS_NEG_NAN_MIN;
const POS_NAN: u64 = value::BITS_POS_NAN;
const RT_ERR: u64 = value::BITS_RT_ERR;
const UNINIT: u64 = value::BITS_UNINIT;

/// `bitcast` requires an explicit byte order; the host is little-endian.
#[inline]
fn bitcast_flags() -> MemFlagsData {
    MemFlagsData::new().with_endianness(Endianness::Little)
}

// ---------------------------------------------------------------------------
// Runtime helpers (called from native code)
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn helix_rt_clone(b: u64) -> u64 {
    unsafe { value::bits_clone(b) }
}

#[no_mangle]
pub extern "C" fn helix_rt_drop(b: u64) {
    unsafe { value::bits_drop(b) }
}

/// Debug hook: called at the start of every native fallback block; prints
/// the bailing function's site id when HELIX_NATIVE_DEBUG is set.
#[no_mangle]
pub extern "C" fn helix_rt_bail(site: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var("HELIX_NATIVE_DEBUG").is_ok()) {
        eprintln!("native: bail to VM at site {site}");
    }
}

/// N1: typed-loop math builtins over raw f64 bits. The results are the
/// same `f64::exp` / `f64::sqrt` the VM's builtin calls, and an overflow /
/// domain error returns `RT_ERR` so the typed loop bails to the VM, which
/// raises the exact error text.
#[no_mangle]
pub extern "C" fn helix_rt_exp(bits: u64) -> u64 {
    let r = f64::from_bits(bits).exp();
    if r.is_infinite() {
        return RT_ERR;
    }
    r.to_bits()
}

#[no_mangle]
pub extern "C" fn helix_rt_sqrt(bits: u64) -> u64 {
    let x = f64::from_bits(bits);
    if x < 0.0 {
        return RT_ERR;
    }
    x.sqrt().to_bits()
}

fn binop_from_u64(op: u64) -> Option<crate::ast::BinOp> {
    use crate::ast::BinOp as B;
    Some(match op {
        0 => B::Add,
        1 => B::Sub,
        2 => B::Mul,
        3 => B::Div,
        4 => B::FloorDiv,
        5 => B::Mod,
        6 => B::Eq,
        7 => B::Ne,
        8 => B::Lt,
        9 => B::Le,
        10 => B::Gt,
        11 => B::Ge,
        _ => return None,
    })
}

#[no_mangle]
pub extern "C" fn helix_rt_binop(op: u64, a: u64, b: u64) -> u64 {
    let Some(binop) = binop_from_u64(op) else {
        return RT_ERR;
    };
    let av = ManuallyDrop::new(unsafe { Value::from_bits(a) });
    let bv = ManuallyDrop::new(unsafe { Value::from_bits(b) });
    match value::binop(binop, &av, &bv, Span::ZERO) {
        Ok(v) => v.into_bits(),
        Err(_) => RT_ERR,
    }
}

#[no_mangle]
pub extern "C" fn helix_rt_unary(op: u64, a: u64) -> u64 {
    let av = ManuallyDrop::new(unsafe { Value::from_bits(a) });
    let uop = match op {
        0 => crate::ast::UnOp::Neg,
        _ => crate::ast::UnOp::Not,
    };
    match value::unary(uop, &av, Span::ZERO) {
        Ok(v) => v.into_bits(),
        Err(_) => RT_ERR,
    }
}

#[no_mangle]
pub extern "C" fn helix_rt_index(obj: u64, idx: u64) -> u64 {
    // Fast path: list + int-like index, one deref of the heap cell.
    if value::bits_is_handle(obj) {
        if let Some(i) = value::bits_as_i64(idx) {
            let cell = unsafe { &*((obj & INT_PAYLOAD) as *const value::HeapCell) };
            if let value::HeapCell::List(items) = cell {
                let items = items.borrow();
                let len = items.len();
                if i >= 0 && (i as usize) < len {
                    return items[i as usize].clone().into_bits();
                }
                return RT_ERR;
            }
        }
    }
    let ov = ManuallyDrop::new(unsafe { Value::from_bits(obj) });
    let iv = ManuallyDrop::new(unsafe { Value::from_bits(idx) });
    match value::index_value(&ov, &iv, Span::ZERO) {
        Ok(v) => v.into_bits(),
        Err(_) => RT_ERR,
    }
}

/// Takes ownership of `val` (moved into the list on success, dropped on error).
#[no_mangle]
pub extern "C" fn helix_rt_index_assign(obj: u64, idx: u64, val: u64) -> u64 {
    let ov = ManuallyDrop::new(unsafe { Value::from_bits(obj) });
    let iv = ManuallyDrop::new(unsafe { Value::from_bits(idx) });
    let vv = unsafe { Value::from_bits(val) };
    match value::index_assign(&ov, &iv, vv, Span::ZERO) {
        Ok(()) => 0,
        Err(_) => RT_ERR,
    }
}

/// Moves `n` owned values from `ptr` into a new list.
#[no_mangle]
pub extern "C" fn helix_rt_make_list(ptr: *const u64, n: usize) -> u64 {
    let mut items = Vec::with_capacity(n);
    for i in 0..n {
        let b = unsafe { *ptr.add(i) };
        items.push(unsafe { Value::from_bits(b) });
    }
    Value::list(items).into_bits()
}

/// Calls a builtin with `n` owned values at `ptr`; the args are dropped after
/// the call (they were popped from the native operand stack).
#[no_mangle]
pub extern "C" fn helix_rt_builtin(id: u64, ptr: *const u64, n: usize, sink: *const SharedSink) -> u64 {
    let bid = builtins::from_u8(id as u8);
    if bid == BuiltinId::Print {
        for i in 0..n {
            unsafe { value::bits_drop(*ptr.add(i)) };
        }
        return RT_ERR;
    }
    let args: &[Value] = unsafe { std::slice::from_raw_parts(ptr as *const Value, n) };
    let sink_ref: &SharedSink = unsafe { &*sink };
    let r = builtins::call(bid, args, Span::ZERO, sink_ref);
    for i in 0..n {
        unsafe { value::bits_drop(*ptr.add(i)) };
    }
    match r {
        Ok(v) => v.into_bits(),
        Err(_) => RT_ERR,
    }
}

/// C2: vectorized counted axpy loop. Runs
/// `while i < n: acc = acc + a[i] * b[i]; i = i + 1` over two double lists
/// with four independent accumulators (a reassociated sum), writing the new
/// `acc` bits and the new `i` bits to `out` (2 u64s). Returns 0 on success;
/// 1 when the inputs are outside the fast path (not double lists, out of
/// bounds, non-double elements, i != ib, or a borrowed list), in which case
/// the caller bails to the VM. Only called when HELIX_SIMD_REASSOC is set:
/// the reassociated sum is not bit-identical to the scalar loop.
#[no_mangle]
pub extern "C" fn helix_rt_axpy_loop(
    acc: u64,
    a: u64,
    ia: u64,
    b: u64,
    ib: u64,
    n: u64,
    out: *mut u64,
) -> u64 {
    let Some(i0) = value::bits_as_i64(ia) else { return 1 };
    let Some(i1) = value::bits_as_i64(ib) else { return 1 };
    let Some(nn) = value::bits_as_i64(n) else { return 1 };
    if i0 != i1 || i0 < 0 || nn < i0 {
        return 1;
    }
    if !value::bits_is_handle(a) || !value::bits_is_handle(b) {
        return 1;
    }
    if (acc >> 48) >= 0xFFF1 {
        return 1;
    }
    let cell_a = unsafe { &*((a & INT_PAYLOAD) as *const value::HeapCell) };
    let cell_b = unsafe { &*((b & INT_PAYLOAD) as *const value::HeapCell) };
    // D2: dense arrays — the raw f64 buffers are read directly (no
    // NaN-boxing, no clone), four independent accumulators, LLVM emits
    // NEON fmul.2d/fadd.2d.
    if let (value::HeapCell::Array(la), value::HeapCell::Array(lb)) = (cell_a, cell_b) {
        if la.borrow.get() < 0 || lb.borrow.get() < 0 {
            return 1;
        }
        let (start, end) = (i0 as usize, nn as usize);
        if end > la.len || end > lb.len {
            return 1;
        }
        let la = unsafe { std::slice::from_raw_parts(la.ptr, la.len) };
        let lb = unsafe { std::slice::from_raw_parts(lb.ptr, lb.len) };
        let mut s0 = f64::from_bits(acc);
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let mut k = start;
        while k + 4 <= end {
            s0 += la[k] * lb[k];
            s1 += la[k + 1] * lb[k + 1];
            s2 += la[k + 2] * lb[k + 2];
            s3 += la[k + 3] * lb[k + 3];
            k += 4;
        }
        while k < end {
            s0 += la[k] * lb[k];
            k += 1;
        }
        let res = (s0 + s1) + (s2 + s3);
        let mut bits = res.to_bits();
        if bits >= NEG_NAN_MIN {
            bits = POS_NAN;
        }
        let ibits = ((nn as u64) & INT_PAYLOAD) | BAND;
        unsafe {
            *out = bits;
            *out.add(1) = ibits;
        }
        return 0;
    }
    let (value::HeapCell::List(la), value::HeapCell::List(lb)) = (cell_a, cell_b) else {
        return 1;
    };
    if la.borrow.get() < 0 || lb.borrow.get() < 0 {
        return 1;
    }
    let (start, end) = (i0 as usize, nn as usize);
    if end > la.len || end > lb.len {
        return 1;
    }
    let la = unsafe { std::slice::from_raw_parts(la.ptr, la.len) };
    let lb = unsafe { std::slice::from_raw_parts(lb.ptr, lb.len) };
    for k in start..end {
        if (la[k].to_bits() >> 48) >= 0xFFF1 || (lb[k].to_bits() >> 48) >= 0xFFF1 {
            return 1;
        }
    }
    let mut s0 = f64::from_bits(acc);
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut k = start;
    while k + 4 <= end {
        s0 += f64::from_bits(la[k].to_bits()) * f64::from_bits(lb[k].to_bits());
        s1 += f64::from_bits(la[k + 1].to_bits()) * f64::from_bits(lb[k + 1].to_bits());
        s2 += f64::from_bits(la[k + 2].to_bits()) * f64::from_bits(lb[k + 2].to_bits());
        s3 += f64::from_bits(la[k + 3].to_bits()) * f64::from_bits(lb[k + 3].to_bits());
        k += 4;
    }
    while k < end {
        s0 += f64::from_bits(la[k].to_bits()) * f64::from_bits(lb[k].to_bits());
        k += 1;
    }
    let res = (s0 + s1) + (s2 + s3);
    let mut bits = res.to_bits();
    if bits >= NEG_NAN_MIN {
        bits = POS_NAN;
    }
    let ibits = ((nn as u64) & INT_PAYLOAD) | BAND;
    unsafe {
        *out = bits;
        *out.add(1) = ibits;
    }
    0
}

/// I1b: vectorized counted integer axpy loop. Runs
/// `while i < n: acc = acc + a[i] * b[i]; i = i + 1` over two lists of
/// imm ints with four independent accumulators. Integer addition is exact
/// when no partial sum overflows, and the overflow discharge proves
/// `|acc0| + trip * max|g| <= i64::MAX` for this site, so every partial sum
/// in the reassociated order fits in i64 and the result is bit-identical to
/// the scalar loop. Wrapping arithmetic is used because the proof makes
/// overflow impossible; the helper still checks that every element is an
/// imm int and that the result fits the imm-int range (bails otherwise, so
/// the VM boxes large ints or raises the exact error). Writes the new acc
/// bits and i bits to `out[0..2]`. Returns 0 on success; 1 on bail.
#[no_mangle]
pub extern "C" fn helix_rt_axpy_loop_int(
    acc: u64,
    a: u64,
    ia: u64,
    b: u64,
    ib: u64,
    n: u64,
    out: *mut u64,
) -> u64 {
    let Some(i0) = value::bits_as_i64(ia) else { return 1 };
    let Some(i1) = value::bits_as_i64(ib) else { return 1 };
    let Some(nn) = value::bits_as_i64(n) else { return 1 };
    if i0 != i1 || i0 < 0 || nn < i0 {
        return 1;
    }
    if !value::bits_is_handle(a) || !value::bits_is_handle(b) {
        return 1;
    }
    let is_imm = |x: u64| (x & (value::BITS_BAND | value::BITS_NONINT)) == value::BITS_BAND;
    if !is_imm(acc) {
        return 1;
    }
    let acc0 = (((acc & INT_PAYLOAD) << 17) as i64) >> 17;
    let cell_a = unsafe { &*((a & INT_PAYLOAD) as *const value::HeapCell) };
    let cell_b = unsafe { &*((b & INT_PAYLOAD) as *const value::HeapCell) };
    let (value::HeapCell::List(la), value::HeapCell::List(lb)) = (cell_a, cell_b) else {
        return 1;
    };
    if la.borrow.get() < 0 || lb.borrow.get() < 0 {
        return 1;
    }
    let (start, end) = (i0 as usize, nn as usize);
    if end > la.len || end > lb.len {
        return 1;
    }
    let pa = la.ptr;
    let pb = lb.ptr;
    for k in start..end {
        let xa = unsafe { (*pa.add(k)).to_bits() };
        let xb = unsafe { (*pb.add(k)).to_bits() };
        if !is_imm(xa) || !is_imm(xb) {
            return 1;
        }
    }
    let elem = |p: *mut value::Value, k: usize| -> i64 {
        let bits = unsafe { (*p.add(k)).to_bits() };
        (((bits & INT_PAYLOAD) << 17) as i64) >> 17
    };
    let mut s0 = acc0;
    let mut s1 = 0i64;
    let mut s2 = 0i64;
    let mut s3 = 0i64;
    let mut k = start;
    while k + 4 <= end {
        s0 = s0.wrapping_add(elem(pa, k).wrapping_mul(elem(pb, k)));
        s1 = s1.wrapping_add(elem(pa, k + 1).wrapping_mul(elem(pb, k + 1)));
        s2 = s2.wrapping_add(elem(pa, k + 2).wrapping_mul(elem(pb, k + 2)));
        s3 = s3.wrapping_add(elem(pa, k + 3).wrapping_mul(elem(pb, k + 3)));
        k += 4;
    }
    while k < end {
        s0 = s0.wrapping_add(elem(pa, k).wrapping_mul(elem(pb, k)));
        k += 1;
    }
    let res = s0.wrapping_add(s1).wrapping_add(s2.wrapping_add(s3));
    if res < -(1i64 << 46) || res >= (1i64 << 46) {
        return 1;
    }
    unsafe {
        *out = int_bits(res);
        *out.add(1) = int_bits(nn);
    }
    0
}

/// D5: canonicalize a double the way `Value::Float` does (a negative NaN
/// collides with the tag band and becomes +NaN).
#[inline(always)]
fn canon_f64(x: f64) -> f64 {
    let b = x.to_bits();
    let y = if b >= NEG_NAN_MIN { POS_NAN } else { b };
    f64::from_bits(y)
}

#[inline]
fn int_bits(i: i64) -> u64 {
    ((i as u64) & INT_PAYLOAD) | BAND
}

/// D5: raw-buffer relu loop. Runs
/// `while i < n: out[i] = if xs[i] > 0.0 { xs[i] } else { 0.0 }; i += 1`
/// over two dense f64 arrays from `i0`. Exact: each element is the same
/// comparison and store as the scalar loop (no reassociation, no tolerance
/// gate). Writes the final loop index bits to `res[0]`. Returns 0 on
/// success; 1 when the inputs are outside the fast path (not arrays,
/// borrowed, out of bounds, i0 < 0, n < i0), in which case the caller bails
/// to the VM.
#[no_mangle]
pub extern "C" fn helix_rt_relu_array(
    xs: u64,
    out: u64,
    i0: u64,
    n: u64,
    res: *mut u64,
) -> u64 {
    let Some(i0) = value::bits_as_i64(i0) else { return 1 };
    let Some(nn) = value::bits_as_i64(n) else { return 1 };
    if i0 < 0 || nn < i0 {
        return 1;
    }
    if !value::bits_is_handle(xs) || !value::bits_is_handle(out) {
        return 1;
    }
    let cell_xs = unsafe { &*((xs & INT_PAYLOAD) as *const value::HeapCell) };
    let cell_out = unsafe { &*((out & INT_PAYLOAD) as *const value::HeapCell) };
    let (value::HeapCell::Array(ax), value::HeapCell::Array(ao)) = (cell_xs, cell_out) else {
        return 1;
    };
    if ax.borrow.get() < 0 || ao.borrow.get() < 0 {
        return 1;
    }
    let (start, end) = (i0 as usize, nn as usize);
    if end > ax.len || end > ao.len {
        return 1;
    }
    let xs = unsafe { std::slice::from_raw_parts(ax.ptr, ax.len) };
    let out = unsafe { std::slice::from_raw_parts_mut(ao.ptr, ao.len) };
    for i in start..end {
        let x = canon_f64(xs[i]);
        out[i] = if x > 0.0 { x } else { 0.0 };
    }
    unsafe { *res = int_bits(nn) };
    0
}

/// I1a: exact elementwise loop over dense f64 arrays. Runs
/// `while i < n: out[i] = <expr>(a[i], b[i], s); i += 1` over raw f64
/// buffers from `i0`. Every element is computed with the same operations
/// and rounding as the scalar loop (no reassociation, no tolerance gate),
/// so the result is bit-identical; the loops are simple enough for LLVM to
/// auto-vectorize. `op` selects the expression:
///   0: out = a              1: out = -a
///   2..=5: out = a +,-,*,/ b
///   6..=9: out = a +,-,*,/ s
///  10..=13: out = s +,-,*,/ a
///  14: out = a * s + b      15: out = a + b * s
/// Writes the final loop index bits to `res[0]`. Returns 0 on success; 1
/// when the inputs are outside the fast path (not arrays, borrowed, out of
/// bounds, i0 < 0, n < i0, non-double scalar, a zero divisor), in which
/// case the caller bails to the VM.
#[no_mangle]
pub extern "C" fn helix_rt_ew_array(
    op: u64,
    a: u64,
    b: u64,
    s: u64,
    out: u64,
    i0: u64,
    n: u64,
    res: *mut u64,
) -> u64 {
    ew_impl(op, a, b, s, out, i0, n, res, false)
}

/// K2: elementwise loop whose output list the same-compile freshness
/// analysis proved to be a fresh, unshared local list (never a parameter,
/// alias, or captured reference). Identical to `helix_rt_ew_array`, except
/// the output may be a list and inputs may be lists or arrays. A list of
/// floats stores the raw double bits in its `Value` buffer, so the same
/// exact loop runs over it directly; a list input is pre-scanned for
/// non-float elements (ints, strings, handles) before any write and bails
/// to the VM when one is found, so results and errors stay the VM's. The
/// output list is only written by a fresh, unshared local slot, and the
/// helper is all-or-nothing (no partial writes on bail), so the raw stores
/// are unobservable until the loop completes.
#[no_mangle]
pub extern "C" fn helix_rt_ew_list(
    op: u64,
    a: u64,
    b: u64,
    s: u64,
    out: u64,
    i0: u64,
    n: u64,
    res: *mut u64,
) -> u64 {
    ew_impl(op, a, b, s, out, i0, n, res, true)
}

/// K2: raw f64 pointer to a list's `Value` buffer, or None when the value
/// is not a list or any word in `start..end` is not a Float. Bails on a
/// borrowed list or a short buffer. Reads only; no writes happen before
/// every input passes this check.
fn ew_list_input_ptr(v: u64, start: usize, end: usize) -> Option<*const f64> {
    if !value::bits_is_handle(v) {
        return None;
    }
    let cell = unsafe { &*((v & INT_PAYLOAD) as *const value::HeapCell) };
    let value::HeapCell::List(la) = cell else {
        return None;
    };
    if la.borrow.get() < 0 || end > la.len {
        return None;
    }
    let words = la.ptr as *const u64;
    for i in start..end {
        if !value::bits_is_float(unsafe { *words.add(i) }) {
            return None;
        }
    }
    Some(la.ptr as *const f64)
}

fn ew_impl(
    op: u64,
    a: u64,
    b: u64,
    s: u64,
    out: u64,
    i0: u64,
    n: u64,
    res: *mut u64,
    allow_list_out: bool,
) -> u64 {
    let Some(i0) = value::bits_as_i64(i0) else { return 1 };
    let Some(nn) = value::bits_as_i64(n) else { return 1 };
    if i0 < 0 || nn < i0 {
        return 1;
    }
    if !value::bits_is_handle(a) || !value::bits_is_handle(out) {
        return 1;
    }
    let (start, end) = (i0 as usize, nn as usize);
    let uses_b = (2..=5).contains(&op) || op == 14 || op == 15;
    // Inputs first: a list input is float-pre-scanned before any write, so
    // a bail leaves the output untouched for the VM's scalar loop.
    let pa: *const f64 = match value::bits_is_handle(a) {
        true => {
            let cell_a = unsafe { &*((a & INT_PAYLOAD) as *const value::HeapCell) };
            match cell_a {
                value::HeapCell::Array(aa) => {
                    if aa.borrow.get() < 0 || end > aa.len {
                        return 1;
                    }
                    aa.ptr
                }
                value::HeapCell::List(_) => match ew_list_input_ptr(a, start, end) {
                    Some(p) => p,
                    None => return 1,
                },
                _ => return 1,
            }
        }
        false => return 1,
    };
    let pb: *const f64 = if uses_b {
        if !value::bits_is_handle(b) {
            return 1;
        }
        let cell_b = unsafe { &*((b & INT_PAYLOAD) as *const value::HeapCell) };
        match cell_b {
            value::HeapCell::Array(ab) => {
                if ab.borrow.get() < 0 || end > ab.len {
                    return 1;
                }
                ab.ptr
            }
            value::HeapCell::List(_) => match ew_list_input_ptr(b, start, end) {
                Some(p) => p,
                None => return 1,
            },
            _ => return 1,
        }
    } else {
        std::ptr::null()
    };
    let cell_out = unsafe { &*((out & INT_PAYLOAD) as *const value::HeapCell) };
    let po: *mut f64 = match cell_out {
        value::HeapCell::Array(ao) => {
            if ao.borrow.get() < 0 || end > ao.len {
                return 1;
            }
            ao.ptr
        }
        value::HeapCell::List(lo) if allow_list_out => {
            if lo.borrow.get() < 0 || end > lo.len {
                return 1;
            }
            lo.ptr as *mut f64
        }
        _ => return 1,
    };
    let sv = if op >= 6 {
        if (s >> 48) < 0xFFF1 {
            canon_f64(f64::from_bits(s))
        } else if (s & (value::BITS_BAND | value::BITS_NONINT)) == value::BITS_BAND {
            (((s & INT_PAYLOAD) << 17) as i64 >> 17) as f64
        } else {
            return 1;
        }
    } else {
        0.0
    };
    let ok = match op {
        0 => ew_run::<0>(pa, pb, po, start, end, sv),
        1 => ew_run::<1>(pa, pb, po, start, end, sv),
        2 => ew_run::<2>(pa, pb, po, start, end, sv),
        3 => ew_run::<3>(pa, pb, po, start, end, sv),
        4 => ew_run::<4>(pa, pb, po, start, end, sv),
        5 => ew_run::<5>(pa, pb, po, start, end, sv),
        6 => ew_run::<6>(pa, pb, po, start, end, sv),
        7 => ew_run::<7>(pa, pb, po, start, end, sv),
        8 => ew_run::<8>(pa, pb, po, start, end, sv),
        9 => ew_run::<9>(pa, pb, po, start, end, sv),
        10 => ew_run::<10>(pa, pb, po, start, end, sv),
        11 => ew_run::<11>(pa, pb, po, start, end, sv),
        12 => ew_run::<12>(pa, pb, po, start, end, sv),
        13 => ew_run::<13>(pa, pb, po, start, end, sv),
        14 => ew_run::<14>(pa, pb, po, start, end, sv),
        15 => ew_run::<15>(pa, pb, po, start, end, sv),
        _ => return 1,
    };
    if !ok {
        return 1;
    }
    unsafe { *res = int_bits(nn) };
    0
}

/// I1a: one elementwise loop, monomorphized on the op so the match folds
/// away and LLVM can vectorize. Raw pointers: `out` may alias `a` or `b`
/// (each element is read before it is written, so aliasing is exact).
#[inline(always)]
fn ew_run<const OP: u64>(
    pa: *const f64,
    pb: *const f64,
    po: *mut f64,
    start: usize,
    end: usize,
    s: f64,
) -> bool {
    let uses_b = (2..=5).contains(&OP) || OP == 14 || OP == 15;
    let is_div = OP == 5 || OP == 9 || OP == 13;
    if is_div {
        // Pre-scan the divisors so a bail leaves no partial writes (the VM
        // re-runs the loop and raises the exact division-by-zero error).
        let mut i = start;
        while i < end {
            let d = if OP == 5 {
                canon_f64(unsafe { *pb.add(i) })
            } else if OP == 9 {
                s
            } else {
                canon_f64(unsafe { *pa.add(i) })
            };
            if d == 0.0 {
                return false;
            }
            i += 1;
        }
    }
    let mut i = start;
    while i < end {
        let x = canon_f64(unsafe { *pa.add(i) });
        let y = if uses_b {
            canon_f64(unsafe { *pb.add(i) })
        } else {
            0.0
        };
        let r = match OP {
            0 => x,
            1 => -x,
            2 => x + y,
            3 => x - y,
            4 => x * y,
            5 => x / y,
            6 => x + s,
            7 => x - s,
            8 => x * s,
            9 => x / s,
            10 => s + x,
            11 => s - x,
            12 => s * x,
            13 => s / x,
            14 => x * s + y,
            _ => x + y * s,
        };
        unsafe { *po.add(i) = canon_f64(r) };
        i += 1;
    }
    true
}

/// F2: raw pointer wrapper for the threaded matmul (the arrays are
/// read-only for the duration of the call; the borrow flags were checked
/// before the threads are spawned).
#[derive(Clone, Copy)]
struct SendPtr(*const f64);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[derive(Clone, Copy)]
struct SendPtrMut(*mut f64);
unsafe impl Send for SendPtrMut {}
impl SendPtrMut {
    fn get(self) -> *mut f64 {
        self.0
    }
}

/// F2: row-range matmul over the raw buffers. `c_out` holds rows
/// `r_start..r_end` row-major; every cell accumulates over k in increasing
/// order (the scalar loop's order), so the result is bit-identical to the
/// serial path regardless of how rows are split across threads.
fn matmul_rows(
    pa: &[SendPtr],
    pb: &[SendPtr],
    pc: &[SendPtr],
    n: usize,
    r_start: usize,
    r_end: usize,
    c_start: usize,
    c_end: usize,
) {
    let rb = if matmul_8x4_enabled() { 8 } else { 4 };
    let fma = matmul_fma_enabled();
    // K1: FMA column blocking. 8x6 (24 accumulators) fits the 32-register
    // NEON file without spills and beats 8x4 by ~11% at n=256 and 8x8 on
    // the serial path by 13-16%; 8x8 is within noise of 8x6 on the
    // parallel path and is kept for A/B via HELIX_MATMUL_8X8=1.
    let cb = if fma && rb == 8 {
        if matmul_8x8_enabled() { 8 } else { 6 }
    } else {
        4
    };
    let mut r0 = r_start;
    while r0 < r_end {
        let r1 = (r0 + rb).min(r_end);
        let mut c0 = c_start;
        while c0 < c_end {
            let c1 = (c0 + cb).min(n);
            if fma && r1 - r0 == 8 && c1 - c0 == 8 {
                let mut acc = [[0.0f64; 8]; 8];
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    mm8x8_neon_fma(pa, pb, n, r0, c0, &mut acc);
                }
                #[cfg(not(target_arch = "aarch64"))]
                for k in 0..n {
                    let bk = pb[k].0;
                    for r in 0..8 {
                        let a_rk = unsafe { *pa[r0 + r].0.add(k) };
                        for j in 0..8 {
                            let bkc = unsafe { *bk.add(c0 + j) };
                            acc[r][j] = a_rk.mul_add(bkc, acc[r][j]);
                        }
                    }
                }
                for r in 0..8 {
                    let row = unsafe { (pc[r0 + r].0 as *mut f64).add(c0) };
                    for j in 0..8 {
                        unsafe { *row.add(j) = acc[r][j] };
                    }
                }
            } else if fma && r1 - r0 == 8 && c1 - c0 == 6 {
                let mut acc = [[0.0f64; 6]; 8];
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    mm8x6_neon_fma(pa, pb, n, r0, c0, &mut acc);
                }
                #[cfg(not(target_arch = "aarch64"))]
                for k in 0..n {
                    let bk = pb[k].0;
                    for r in 0..8 {
                        let a_rk = unsafe { *pa[r0 + r].0.add(k) };
                        for j in 0..6 {
                            let bkc = unsafe { *bk.add(c0 + j) };
                            acc[r][j] = a_rk.mul_add(bkc, acc[r][j]);
                        }
                    }
                }
                for r in 0..8 {
                    let row = unsafe { (pc[r0 + r].0 as *mut f64).add(c0) };
                    for j in 0..6 {
                        unsafe { *row.add(j) = acc[r][j] };
                    }
                }
            } else if fma && r1 - r0 == 8 && c1 - c0 == 2 {
                let mut acc = [[0.0f64; 2]; 8];
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    mm8x2_neon_fma(pa, pb, n, r0, c0, &mut acc);
                }
                #[cfg(not(target_arch = "aarch64"))]
                for k in 0..n {
                    let bk = pb[k].0;
                    for r in 0..8 {
                        let a_rk = unsafe { *pa[r0 + r].0.add(k) };
                        for j in 0..2 {
                            let bkc = unsafe { *bk.add(c0 + j) };
                            acc[r][j] = a_rk.mul_add(bkc, acc[r][j]);
                        }
                    }
                }
                for r in 0..8 {
                    let row = unsafe { (pc[r0 + r].0 as *mut f64).add(c0) };
                    for j in 0..2 {
                        unsafe { *row.add(j) = acc[r][j] };
                    }
                }
            } else if r1 - r0 == 8 && c1 - c0 == 4 {
                let mut acc = [[0.0f64; 4]; 8];
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    if fma {
                        mm8x4_neon_fma(pa, pb, n, r0, c0, &mut acc);
                    } else {
                        mm8x4_neon(pa, pb, n, r0, c0, &mut acc);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for k in 0..n {
                    let bk = pb[k].0;
                    let b0 = unsafe { *bk.add(c0) };
                    let b1 = unsafe { *bk.add(c0 + 1) };
                    let b2 = unsafe { *bk.add(c0 + 2) };
                    let b3 = unsafe { *bk.add(c0 + 3) };
                    for r in 0..8 {
                        let a_rk = unsafe { *pa[r0 + r].0.add(k) };
                        if fma {
                            acc[r][0] = a_rk.mul_add(b0, acc[r][0]);
                            acc[r][1] = a_rk.mul_add(b1, acc[r][1]);
                            acc[r][2] = a_rk.mul_add(b2, acc[r][2]);
                            acc[r][3] = a_rk.mul_add(b3, acc[r][3]);
                        } else {
                            acc[r][0] += a_rk * b0;
                            acc[r][1] += a_rk * b1;
                            acc[r][2] += a_rk * b2;
                            acc[r][3] += a_rk * b3;
                        }
                    }
                }
                for r in 0..8 {
                    let row = unsafe { (pc[r0 + r].0 as *mut f64).add(c0) };
                    for j in 0..4 {
                        unsafe { *row.add(j) = acc[r][j] };
                    }
                }
            } else if r1 - r0 == 4 && c1 - c0 == 4 {
                let mut acc = [[0.0f64; 4]; 4];
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    if fma {
                        mm4x4_neon_fma(pa, pb, n, r0, c0, &mut acc);
                    } else {
                        mm4x4_neon(pa, pb, n, r0, c0, &mut acc);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for k in 0..n {
                    let bk = pb[k].0;
                    let b0 = unsafe { *bk.add(c0) };
                    let b1 = unsafe { *bk.add(c0 + 1) };
                    let b2 = unsafe { *bk.add(c0 + 2) };
                    let b3 = unsafe { *bk.add(c0 + 3) };
                    for r in 0..4 {
                        let a_rk = unsafe { *pa[r0 + r].0.add(k) };
                        if fma {
                            acc[r][0] = a_rk.mul_add(b0, acc[r][0]);
                            acc[r][1] = a_rk.mul_add(b1, acc[r][1]);
                            acc[r][2] = a_rk.mul_add(b2, acc[r][2]);
                            acc[r][3] = a_rk.mul_add(b3, acc[r][3]);
                        } else {
                            acc[r][0] += a_rk * b0;
                            acc[r][1] += a_rk * b1;
                            acc[r][2] += a_rk * b2;
                            acc[r][3] += a_rk * b3;
                        }
                    }
                }
                for r in 0..4 {
                    let row = unsafe { (pc[r0 + r].0 as *mut f64).add(c0) };
                    for j in 0..4 {
                        unsafe { *row.add(j) = acc[r][j] };
                    }
                }
            } else {
                for r in r0..r1 {
                    let row = unsafe { (pc[r].0 as *mut f64).add(c0) };
                    for j in 0..c1 - c0 {
                        unsafe { *row.add(j) = 0.0 };
                    }
                }
                for k in 0..n {
                    let bk = pb[k].0;
                    for r in r0..r1 {
                        let a_rk = unsafe { *pa[r].0.add(k) };
                        let row = unsafe { (pc[r].0 as *mut f64).add(c0) };
                        for j in 0..c1 - c0 {
                            let bkc = unsafe { *bk.add(c0 + j) };
                            unsafe { *row.add(j) += a_rk * bkc };
                        }
                    }
                }
            }
            c0 += cb;
        }
        r0 += rb;
    }
}

/// F2: 2-wide NEON 8x4 micro-kernel (aarch64). Each cell accumulates over
/// k in increasing order with separate vmulq + vaddq (no FMA), so the
/// rounding is identical to the scalar loop.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mm8x4_neon(
    pa: &[SendPtr],
    pb: &[SendPtr],
    n: usize,
    r0: usize,
    c0: usize,
    acc: &mut [[f64; 4]; 8],
) {
    use std::arch::aarch64::*;
    let mut v = [[vdupq_n_f64(0.0); 2]; 8];
    for r in 0..8 {
        v[r][0] = vld1q_f64(acc[r].as_ptr());
        v[r][1] = vld1q_f64(acc[r].as_ptr().add(2));
    }
    for k in 0..n {
        let bk = pb[k].0;
        let b01 = vld1q_f64(bk.add(c0));
        let b23 = vld1q_f64(bk.add(c0 + 2));
        for r in 0..8 {
            let a = vdupq_n_f64(*pa[r0 + r].0.add(k));
            v[r][0] = vaddq_f64(v[r][0], vmulq_f64(a, b01));
            v[r][1] = vaddq_f64(v[r][1], vmulq_f64(a, b23));
        }
    }
    for r in 0..8 {
        vst1q_f64(acc[r].as_mut_ptr(), v[r][0]);
        vst1q_f64(acc[r].as_mut_ptr().add(2), v[r][1]);
    }
}

/// I2: 2-wide NEON 4x4 micro-kernel (aarch64) for 4-row blocks (finer
/// parallel granularity at small n). Same per-cell k order and separate
/// vmulq + vaddq, so the rounding is identical to the scalar loop.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mm4x4_neon(
    pa: &[SendPtr],
    pb: &[SendPtr],
    n: usize,
    r0: usize,
    c0: usize,
    acc: &mut [[f64; 4]; 4],
) {
    use std::arch::aarch64::*;
    let mut v = [[vdupq_n_f64(0.0); 2]; 4];
    for r in 0..4 {
        v[r][0] = vld1q_f64(acc[r].as_ptr());
        v[r][1] = vld1q_f64(acc[r].as_ptr().add(2));
    }
    for k in 0..n {
        let bk = pb[k].0;
        let b01 = vld1q_f64(bk.add(c0));
        let b23 = vld1q_f64(bk.add(c0 + 2));
        for r in 0..4 {
            let a = vdupq_n_f64(*pa[r0 + r].0.add(k));
            v[r][0] = vaddq_f64(v[r][0], vmulq_f64(a, b01));
            v[r][1] = vaddq_f64(v[r][1], vmulq_f64(a, b23));
        }
    }
    for r in 0..4 {
        vst1q_f64(acc[r].as_mut_ptr(), v[r][0]);
        vst1q_f64(acc[r].as_mut_ptr().add(2), v[r][1]);
    }
}

/// J1: 2-wide NEON 8x4 micro-kernel with fused multiply-add (aarch64).
/// `vfmaq_f64` computes acc + a*b with one rounding instead of two, which
/// halves the multiply+add instruction traffic but is NOT bit-identical to
/// the scalar loop; it is opt-in via `HELIX_MATMUL_FMA=1` and
/// tolerance-gated (max relative error <= 1e-12, like the vectorized dot).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mm8x4_neon_fma(
    pa: &[SendPtr],
    pb: &[SendPtr],
    n: usize,
    r0: usize,
    c0: usize,
    acc: &mut [[f64; 4]; 8],
) {
    use std::arch::aarch64::*;
    let mut v = [[vdupq_n_f64(0.0); 2]; 8];
    for r in 0..8 {
        v[r][0] = vld1q_f64(acc[r].as_ptr());
        v[r][1] = vld1q_f64(acc[r].as_ptr().add(2));
    }
    for k in 0..n {
        let bk = pb[k].0;
        let b01 = vld1q_f64(bk.add(c0));
        let b23 = vld1q_f64(bk.add(c0 + 2));
        for r in 0..8 {
            let a = vdupq_n_f64(*pa[r0 + r].0.add(k));
            v[r][0] = vfmaq_f64(v[r][0], a, b01);
            v[r][1] = vfmaq_f64(v[r][1], a, b23);
        }
    }
    for r in 0..8 {
        vst1q_f64(acc[r].as_mut_ptr(), v[r][0]);
        vst1q_f64(acc[r].as_mut_ptr().add(2), v[r][1]);
    }
}

/// K1: 2-wide NEON 8x6 micro-kernel with fused multiply-add (aarch64):
/// 8 rows x 3 vectors = 24 accumulators + 3 B + 1 A = 28 registers, so it
/// fits the 32-register NEON file without spills (unlike 8x8).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mm8x6_neon_fma(
    pa: &[SendPtr],
    pb: &[SendPtr],
    n: usize,
    r0: usize,
    c0: usize,
    acc: &mut [[f64; 6]; 8],
) {
    use std::arch::aarch64::*;
    let mut v = [[vdupq_n_f64(0.0); 3]; 8];
    for r in 0..8 {
        v[r][0] = vld1q_f64(acc[r].as_ptr());
        v[r][1] = vld1q_f64(acc[r].as_ptr().add(2));
        v[r][2] = vld1q_f64(acc[r].as_ptr().add(4));
    }
    for k in 0..n {
        let bk = pb[k].0;
        let b0 = vld1q_f64(bk.add(c0));
        let b1 = vld1q_f64(bk.add(c0 + 2));
        let b2 = vld1q_f64(bk.add(c0 + 4));
        for r in 0..8 {
            let a = vdupq_n_f64(*pa[r0 + r].0.add(k));
            v[r][0] = vfmaq_f64(v[r][0], a, b0);
            v[r][1] = vfmaq_f64(v[r][1], a, b1);
            v[r][2] = vfmaq_f64(v[r][2], a, b2);
        }
    }
    for r in 0..8 {
        vst1q_f64(acc[r].as_mut_ptr(), v[r][0]);
        vst1q_f64(acc[r].as_mut_ptr().add(2), v[r][1]);
        vst1q_f64(acc[r].as_mut_ptr().add(4), v[r][2]);
    }
}

/// K1: 2-wide NEON 8x2 micro-kernel with fused multiply-add (aarch64) for
/// the 2-column tail of the 8x6 blocking.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mm8x2_neon_fma(
    pa: &[SendPtr],
    pb: &[SendPtr],
    n: usize,
    r0: usize,
    c0: usize,
    acc: &mut [[f64; 2]; 8],
) {
    use std::arch::aarch64::*;
    let mut v = [vdupq_n_f64(0.0); 8];
    for r in 0..8 {
        v[r] = vld1q_f64(acc[r].as_ptr());
    }
    for k in 0..n {
        let bk = pb[k].0;
        let b0 = vld1q_f64(bk.add(c0));
        for r in 0..8 {
            let a = vdupq_n_f64(*pa[r0 + r].0.add(k));
            v[r] = vfmaq_f64(v[r], a, b0);
        }
    }
    for r in 0..8 {
        vst1q_f64(acc[r].as_mut_ptr(), v[r]);
    }
}

/// K1: 2-wide NEON 8x8 micro-kernel with fused multiply-add (aarch64).
/// 8 rows x 8 columns per block: 8 rows x 4 vectors = 32 accumulators, the
/// 4 B vectors loaded once per k and reused across the 8 rows. With 32
/// NEON registers the accumulators fill the register file, so the compiler
/// may spill a few; measured against 8x4 below. FMA is opt-in and
/// tolerance-gated (HELIX_MATMUL_FMA=1), like the 8x4 FMA kernel.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mm8x8_neon_fma(
    pa: &[SendPtr],
    pb: &[SendPtr],
    n: usize,
    r0: usize,
    c0: usize,
    acc: &mut [[f64; 8]; 8],
) {
    use std::arch::aarch64::*;
    let mut v = [[vdupq_n_f64(0.0); 4]; 8];
    for r in 0..8 {
        v[r][0] = vld1q_f64(acc[r].as_ptr());
        v[r][1] = vld1q_f64(acc[r].as_ptr().add(2));
        v[r][2] = vld1q_f64(acc[r].as_ptr().add(4));
        v[r][3] = vld1q_f64(acc[r].as_ptr().add(6));
    }
    for k in 0..n {
        let bk = pb[k].0;
        let b0 = vld1q_f64(bk.add(c0));
        let b1 = vld1q_f64(bk.add(c0 + 2));
        let b2 = vld1q_f64(bk.add(c0 + 4));
        let b3 = vld1q_f64(bk.add(c0 + 6));
        for r in 0..8 {
            let a = vdupq_n_f64(*pa[r0 + r].0.add(k));
            v[r][0] = vfmaq_f64(v[r][0], a, b0);
            v[r][1] = vfmaq_f64(v[r][1], a, b1);
            v[r][2] = vfmaq_f64(v[r][2], a, b2);
            v[r][3] = vfmaq_f64(v[r][3], a, b3);
        }
    }
    for r in 0..8 {
        vst1q_f64(acc[r].as_mut_ptr(), v[r][0]);
        vst1q_f64(acc[r].as_mut_ptr().add(2), v[r][1]);
        vst1q_f64(acc[r].as_mut_ptr().add(4), v[r][2]);
        vst1q_f64(acc[r].as_mut_ptr().add(6), v[r][3]);
    }
}

/// J1: 2-wide NEON 4x4 micro-kernel with fused multiply-add (aarch64).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn mm4x4_neon_fma(
    pa: &[SendPtr],
    pb: &[SendPtr],
    n: usize,
    r0: usize,
    c0: usize,
    acc: &mut [[f64; 4]; 4],
) {
    use std::arch::aarch64::*;
    let mut v = [[vdupq_n_f64(0.0); 2]; 4];
    for r in 0..4 {
        v[r][0] = vld1q_f64(acc[r].as_ptr());
        v[r][1] = vld1q_f64(acc[r].as_ptr().add(2));
    }
    for k in 0..n {
        let bk = pb[k].0;
        let b01 = vld1q_f64(bk.add(c0));
        let b23 = vld1q_f64(bk.add(c0 + 2));
        for r in 0..4 {
            let a = vdupq_n_f64(*pa[r0 + r].0.add(k));
            v[r][0] = vfmaq_f64(v[r][0], a, b01);
            v[r][1] = vfmaq_f64(v[r][1], a, b23);
        }
    }
    for r in 0..4 {
        vst1q_f64(acc[r].as_mut_ptr(), v[r][0]);
        vst1q_f64(acc[r].as_mut_ptr().add(2), v[r][1]);
    }
}

/// K1: `HELIX_MATMUL_8X8=1` selects the 8x8 FMA kernel for paired A/B;
/// the default FMA blocking is 8x6 (24 accumulators, no register spills).
fn matmul_8x8_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_MATMUL_8X8").is_some())
}

/// J1 gate: the FMA matmul kernel is opt-in via `HELIX_MATMUL_FMA=1` and
/// tolerance-only (max relative error <= 1e-12 vs the scalar loop); the
/// default path keeps the exact no-FMA kernel and stays bit-identical.
fn matmul_fma_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_MATMUL_FMA").is_some())
}

/// Cached `HELIX_NATIVE_DEBUG` check for the runtime matmul path.
fn native_debug() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_NATIVE_DEBUG").is_some())
}

/// I2/J2: thread count for the matmul helper. `HELIX_MATMUL_THREADS=N` is
/// an explicit override (clamped to 1..=16); otherwise the count is picked
/// from the problem size: serial below n=32 (dispatch would cost more than
/// the work), up to 4 threads at n=32..127 (with FMA+pin, n=64 measures
/// 6.1 us at 4 threads vs 6.9 us at 8, and n=128 measures 20.4 us at 8 vs
/// 31.3 us at 4), up to 8 threads at n >= 128. Parallelism is over rows
/// only, so the result is bit-identical to the serial path at every thread
/// count.
fn matmul_env_threads() -> Option<usize> {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("HELIX_MATMUL_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.clamp(1, 16))
    })
}

fn matmul_cores() -> usize {
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1)
    })
}

/// The pool is sized once for the largest thread count any call can ask
/// for (the override, or up to 8 cores), so a later larger-n call is not
/// capped by an earlier small-n call.
fn matmul_max_threads() -> usize {
    match matmul_env_threads() {
        Some(t) => t,
        None => matmul_cores().clamp(1, 8),
    }
}

fn matmul_threads(n: usize) -> usize {
    if let Some(t) = matmul_env_threads() {
        return t;
    }
    if n < 32 {
        return 1;
    }
    if n < 128 {
        matmul_cores().clamp(1, 4)
    } else {
        matmul_cores().clamp(1, 8)
    }
}

/// I2: one row-block job for the lock-free matmul pool. The pointers are
/// valid for the duration of the call: the calling thread waits for
/// `pending == 0` before returning, so no worker touches a job after the
/// call's stack data goes away.
#[derive(Clone, Copy)]
struct MatmulJob {
    pa: *const SendPtr,
    pb: *const SendPtr,
    n: usize,
    r_start: usize,
    r_end: usize,
    c_start: usize,
    c_end: usize,
    pc: *const SendPtr,
}

struct JobSlots {
    slots: Vec<std::cell::UnsafeCell<MatmulJob>>,
}
unsafe impl Sync for JobSlots {}
unsafe impl Send for JobSlots {}

const MAX_MATMUL_JOBS: usize = 2048;

fn matmul_jobs() -> &'static JobSlots {
    static SLOTS: std::sync::OnceLock<JobSlots> = std::sync::OnceLock::new();
    SLOTS.get_or_init(|| JobSlots {
        slots: (0..MAX_MATMUL_JOBS)
            .map(|_| {
                std::cell::UnsafeCell::new(MatmulJob {
                    pa: std::ptr::null(),
                    pb: std::ptr::null(),
                    n: 0,
                    r_start: 0,
                    r_end: 0,
                    c_start: 0,
                    c_end: 0,
                    pc: std::ptr::null(),
                })
            })
            .collect(),
    })
}

/// One cache line per worker wake counter (no false sharing between
/// spinning workers).
#[repr(align(64))]
struct WakeWord(std::sync::atomic::AtomicU64);

const MAX_POOL_WORKERS: usize = 15;

struct PoolShared {
    /// Per-worker wake counters: the calling thread bumps wake[w] only for
    /// the workers participating in the batch (w < threads), so idle
    /// workers stay parked and do not add wakeup overhead at small n.
    wake: [WakeWord; MAX_POOL_WORKERS + 1],
    /// Number of jobs in the current batch.
    nblocks: std::sync::atomic::AtomicUsize,
    /// Threads participating in the current batch (main + workers).
    threads: std::sync::atomic::AtomicUsize,
    /// Jobs not yet finished.
    pending: std::sync::atomic::AtomicUsize,
    /// Workers parked on the condvar (notify only when > 0).
    parked: std::sync::atomic::AtomicUsize,
    park_mutex: std::sync::Mutex<()>,
    park_cv: std::sync::Condvar,
    done_mutex: std::sync::Mutex<()>,
    done_cv: std::sync::Condvar,
}

/// I2: spin iterations before a worker parks (or the calling thread sleeps
/// on the completion condvar). Back-to-back calls keep the workers hot; an
/// idle pool parks after ~100 us.
const POOL_SPIN: u32 = 1_000_000;

impl PoolShared {
    fn finish_one(&self) {
        if self.pending.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
            let _g = self.done_mutex.lock().unwrap();
            self.done_cv.notify_all();
        }
    }

    fn worker(&self, w: usize) {
        let wake = &self.wake[w].0;
        let mut seen = 0u64;
        loop {
            // Spin briefly for a new batch (back-to-back calls).
            let mut spins = 0u32;
            while spins < POOL_SPIN {
                if wake.load(std::sync::atomic::Ordering::Acquire) != seen {
                    break;
                }
                std::hint::black_box(0);
                spins += 1;
            }
            if wake.load(std::sync::atomic::Ordering::Acquire) == seen {
                self.parked.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                let mut g = self.park_mutex.lock().unwrap();
                while wake.load(std::sync::atomic::Ordering::Acquire) == seen {
                    g = self.park_cv.wait(g).unwrap();
                }
                drop(g);
                self.parked.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            }
            seen = wake.load(std::sync::atomic::Ordering::Acquire);
            let nb = self.nblocks.load(std::sync::atomic::Ordering::Acquire);
            let threads = self.threads.load(std::sync::atomic::Ordering::Acquire);
            let slots = matmul_jobs();
            let mut i = w;
            while i < nb {
                let job = unsafe { *slots.slots[i].get() };
                let pa = unsafe { std::slice::from_raw_parts(job.pa, job.n) };
                let pb = unsafe { std::slice::from_raw_parts(job.pb, job.n) };
                let pc = unsafe { std::slice::from_raw_parts(job.pc, job.n) };
                matmul_rows(
                    pa, pb, pc, job.n, job.r_start, job.r_end, job.c_start, job.c_end,
                );
                i += threads;
            }
            // Only the workers participating in this batch (w < threads)
            // decrement pending; the rest just update `seen`.
            if w < threads {
                self.finish_one();
            }
        }
    }
}

struct MatmulPool {
    shared: std::sync::Arc<PoolShared>,
    /// Number of workers spawned so far (grows lazily to the largest
    /// thread count any call has asked for, so a small-n call does not
    /// carry idle spinning workers).
    workers: std::sync::Mutex<usize>,
}

/// J2: performance-core preference for the pool workers. Scheduling only —
/// outputs are unchanged at every thread count.
///
/// macOS has no public hard P-core pin (THREAD_AFFINITY_POLICY returns
/// KERN_NOT_SUPPORTED on Apple Silicon), so this tries, in order:
/// 1. `thread_policy_set(THREAD_AFFINITY_POLICY)` — an affinity tag where
///    the kernel supports it (Intel Macs);
/// 2. `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)` — the
///    supported hint that prefers P-cores;
/// 3. `thread_policy_set(THREAD_TIME_CONSTRAINT_POLICY)` — a preemptible
///    real-time band (the RT band runs on P-cores) when the affinity tag
///    is unsupported.
/// `HELIX_NO_PIN=1` disables all of it for paired A/B measurement; other
/// platforms are a no-op. The status is reported in the debug label.
#[cfg(target_os = "macos")]
fn pin_worker_to_perf_core() -> &'static str {
    static STATUS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    STATUS.get_or_init(|| {
        if std::env::var_os("HELIX_NO_PIN").is_some() {
            return "off (HELIX_NO_PIN)".to_string();
        }
        #[repr(C)]
        struct AffinityPolicy {
            tag: i32,
        }
        #[repr(C)]
        struct TimeConstraintPolicy {
            period: u32,
            computation: u32,
            constraint: u32,
            preemptible: u8,
        }
        extern "C" {
            fn mach_thread_self() -> u32;
            fn thread_policy_set(
                thread: u32,
                flavor: i32,
                policy_info: *const u8,
                count: u32,
            ) -> i32;
            fn pthread_set_qos_class_self_np(qos_class: u32, priority: i32) -> i32;
        }
        unsafe {
            let aff = AffinityPolicy { tag: 1 };
            let aff_rc = thread_policy_set(mach_thread_self(), 4, &aff as *const _ as *const u8, 1);
            let qos_rc = pthread_set_qos_class_self_np(0x21, 0);
            let mut rt_rc = -1;
            if aff_rc != 0 {
                // 24 MHz timebase: 1_000_000 ticks ~= 41.7 ms period,
                // 500_000 ticks ~= 20.8 ms computation, preemptible.
                let tc = TimeConstraintPolicy {
                    period: 1_000_000,
                    computation: 500_000,
                    constraint: 1_000_000,
                    preemptible: 1,
                };
                rt_rc = thread_policy_set(mach_thread_self(), 2, &tc as *const _ as *const u8, 4);
            }
            format!("affinity_rc={aff_rc} qos_rc={qos_rc} rt_rc={rt_rc}")
        }
    })
}

#[cfg(not(target_os = "macos"))]
fn pin_worker_to_perf_core() -> &'static str {
    static STATUS: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    *STATUS.get_or_init(|| {
        if std::env::var_os("HELIX_NO_PIN").is_some() {
            "off (HELIX_NO_PIN)"
        } else {
            "unsupported (not macOS)"
        }
    })
}

/// J2: raise the calling thread to the same QoS as the workers so the main
/// thread is not deprioritized relative to them.
fn pin_caller_to_perf_core() {
    #[cfg(target_os = "macos")]
    unsafe {
        if std::env::var_os("HELIX_NO_PIN").is_some() {
            return;
        }
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, priority: i32) -> i32;
        }
        let _rc = pthread_set_qos_class_self_np(0x21, 0);
    }
}

/// F2/I2: lazy persistent worker pool (spawned on demand up to the largest
/// thread count requested; the calling thread runs its share of the batch).
fn matmul_pool() -> &'static MatmulPool {
    static POOL: std::sync::OnceLock<MatmulPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        pin_caller_to_perf_core();
        MatmulPool {
        shared: std::sync::Arc::new(PoolShared {
            wake: std::array::from_fn(|_| WakeWord(std::sync::atomic::AtomicU64::new(0))),
            nblocks: std::sync::atomic::AtomicUsize::new(0),
            threads: std::sync::atomic::AtomicUsize::new(0),
            pending: std::sync::atomic::AtomicUsize::new(0),
            parked: std::sync::atomic::AtomicUsize::new(0),
            park_mutex: std::sync::Mutex::new(()),
            park_cv: std::sync::Condvar::new(),
            done_mutex: std::sync::Mutex::new(()),
            done_cv: std::sync::Condvar::new(),
        }),
        workers: std::sync::Mutex::new(0),
        }
    })
}

/// Spawn workers up to `want` (clamped to MAX_POOL_WORKERS).
fn ensure_matmul_workers(pool: &MatmulPool, want: usize) {
    let want = want.min(MAX_POOL_WORKERS);
    let mut have = pool.workers.lock().unwrap();
    while *have < want {
        *have += 1;
        let w = *have;
        let s = pool.shared.clone();
        std::thread::spawn(move || {
            let _status = pin_worker_to_perf_core();
            s.worker(w);
        });
    }
}

/// F2/I2: row-blocked parallel matmul. Rows are split into blocks of 8
/// rows (the micro-kernel's row block) and published as a batch; the
/// calling thread runs blocks 0, threads, 2*threads, ... and worker w runs
/// blocks w, w+threads, ... (static assignment: no per-block atomics, one
/// completion decrement per worker). Each block runs the same
/// `matmul_rows` (per-cell k order unchanged), so the result is
/// bit-identical to the serial path at every thread count.
fn matmul_parallel(
    pa: &[SendPtr],
    pb: &[SendPtr],
    pc: &[SendPtr],
    n: usize,
    threads: usize,
) {
    // The job slots and the worker pool are process-wide, so concurrent
    // calls from different host threads (e.g. parallel tests) must not
    // overwrite each other's batch: serialize the dispatch. Helix programs
    // are single-threaded, so there is no contention in normal use.
    static DISPATCH: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _dispatch = DISPATCH.lock().unwrap_or_else(|e| e.into_inner());
    let pool = matmul_pool();
    ensure_matmul_workers(pool, threads.saturating_sub(1));
    let threads = (*pool.workers.lock().unwrap() + 1).min(threads);
    let rblock = 8usize;
    let cblock = n.max(1);
    let nr = (n + rblock - 1) / rblock;
    let nc = 1usize;
    let nblocks = nr * nc;
    if threads <= 1 || n < 8 || nblocks <= 1 || nblocks > MAX_MATMUL_JOBS {
        matmul_rows(pa, pb, pc, n, 0, n, 0, n);
        return;
    }
    if native_debug() {
        eprintln!(
            "native: matmul n={} threads={} blocks={} (auto-picked or HELIX_MATMUL_THREADS)",
            n, threads, nblocks
        );
        static PIN_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !PIN_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("native: matmul worker pinning: {}", pin_worker_to_perf_core());
        }
    }
    let slots = matmul_jobs();
    let mut bi = 0;
    for ri in 0..nr {
        let r_start = ri * rblock;
        let r_end = (r_start + rblock).min(n);
        for ci in 0..nc {
            let c_start = ci * cblock;
            let c_end = (c_start + cblock).min(n);
            let job = MatmulJob {
                pa: pa.as_ptr(),
                pb: pb.as_ptr(),
                n,
                r_start,
                r_end,
                c_start,
                c_end,
                pc: pc.as_ptr(),
            };
            unsafe { *slots.slots[bi].get() = job };
            bi += 1;
        }
    }
    pool.shared
        .nblocks
        .store(nblocks, std::sync::atomic::Ordering::Release);
    pool.shared
        .threads
        .store(threads, std::sync::atomic::Ordering::Release);
    pool.shared
        .pending
        .store(threads - 1, std::sync::atomic::Ordering::Release);
    if pool.shared.parked.load(std::sync::atomic::Ordering::Acquire) > 0 {
        // Hold park_mutex across the wake bumps and notify so a worker that
        // has decided to park cannot sleep after the notify (lost wakeup).
        let _g = pool.shared.park_mutex.lock().unwrap();
        for w in 1..threads {
            pool.shared.wake[w]
                .0
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        pool.shared.park_cv.notify_all();
    } else {
        for w in 1..threads {
            pool.shared.wake[w]
                .0
                .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
    }
    // The calling thread runs blocks 0, threads, 2*threads, ...; worker w
    // runs blocks w, w+threads, ... (static assignment: no per-block
    // atomics, one completion decrement per worker).
    let mut i = 0usize;
    while i < nblocks {
        let job = unsafe { *slots.slots[i].get() };
        matmul_rows(
            pa, pb, pc, n, job.r_start, job.r_end, job.c_start, job.c_end,
        );
        i += threads;
    }
    // Wait for the workers: spin briefly (the common case for back-to-back
    // calls), then sleep on the completion condvar.
    let mut spins = 0u32;
    while pool.shared.pending.load(std::sync::atomic::Ordering::Acquire) != 0 {
        if spins < POOL_SPIN {
            std::hint::black_box(0);
            spins += 1;
            continue;
        }
        let mut g = pool.shared.done_mutex.lock().unwrap();
        while pool.shared.pending.load(std::sync::atomic::Ordering::Acquire) != 0 {
            g = pool.shared.done_cv.wait(g).unwrap();
        }
        break;
    }
}

/// D5: blocked matmul over dense arrays. `a` and `b` are lists of row
/// arrays (each row an array of length >= n); the result is a fresh list of
/// n row arrays. Register-blocked 4x4 i-k-j: each cell accumulates over k
/// in increasing order, the same order as the scalar triple loop, so the
/// result is bit-identical to the loop (no reassociation, no tolerance
/// gate). Sequential, no BLAS, no threads. Writes the result list bits to
/// `res[0]` and the final loop index bits to `res[1]`. Returns 0 on
/// success; 1 when the inputs are outside the fast path (not lists of
/// arrays, borrowed, rows shorter than n, n < 0), in which case the caller
/// bails to the VM.
#[no_mangle]
pub extern "C" fn helix_rt_matmul_array(a: u64, b: u64, n: u64, res: *mut u64) -> u64 {
    let Some(nn) = value::bits_as_i64(n) else { return 1 };
    if nn < 0 {
        return 1;
    }
    if !value::bits_is_handle(a) || !value::bits_is_handle(b) {
        return 1;
    }
    let cell_a = unsafe { &*((a & INT_PAYLOAD) as *const value::HeapCell) };
    let cell_b = unsafe { &*((b & INT_PAYLOAD) as *const value::HeapCell) };
    let (value::HeapCell::List(la), value::HeapCell::List(lb)) = (cell_a, cell_b) else {
        return 1;
    };
    if la.borrow.get() < 0 || lb.borrow.get() < 0 {
        return 1;
    }
    let n = nn as usize;
    if la.len < n || lb.len < n {
        return 1;
    }
    let rows_a = unsafe { std::slice::from_raw_parts(la.ptr, la.len) };
    let rows_b = unsafe { std::slice::from_raw_parts(lb.ptr, lb.len) };
    let mut spa: Vec<SendPtr> = Vec::with_capacity(n);
    let mut spb: Vec<SendPtr> = Vec::with_capacity(n);
    for r in 0..n {
        let va = rows_a[r].to_bits();
        let vb = rows_b[r].to_bits();
        if !value::bits_is_handle(va) || !value::bits_is_handle(vb) {
            return 1;
        }
        let ca = unsafe { &*((va & INT_PAYLOAD) as *const value::HeapCell) };
        let cb = unsafe { &*((vb & INT_PAYLOAD) as *const value::HeapCell) };
        let (value::HeapCell::Array(aa), value::HeapCell::Array(ab)) = (ca, cb) else {
            return 1;
        };
        if aa.borrow.get() < 0 || ab.borrow.get() < 0 || aa.len < n || ab.len < n {
            return 1;
        }
        spa.push(SendPtr(aa.ptr));
        spb.push(SendPtr(ab.ptr));
    }
    // The kernel writes every cell of every row, so the row buffers need no
    // zeroing and no intermediate n*n copy; J3 reuses pooled row buffers.
    let row_bufs: Vec<Vec<f64>> = (0..n).map(|_| value::take_array_buffer(n)).collect();
    let spc: Vec<SendPtr> = row_bufs.iter().map(|r| SendPtr(r.as_ptr())).collect();
    let threads = matmul_threads(n);
    if threads > 1 {
        matmul_parallel(&spa, &spb, &spc, n, threads);
    } else {
        if native_debug() {
            eprintln!("native: matmul n={} serial (below the thread threshold or HELIX_MATMUL_THREADS=1)", n);
        }
        matmul_rows(&spa, &spb, &spc, n, 0, n, 0, n);
    }
    // Canonicalize the output cells like Value::Float: the kernel skips the
    // per-operation canonicalization (a no-op for non-NaN values), and any
    // NaN in a cell's computation makes the cell NaN, which maps to +NaN
    // here exactly as the scalar loop's per-operation canonicalization does.
    // Rows with no NaN (the common case) skip the per-cell pass.
    let mut rows: Vec<Value> = Vec::with_capacity(n);
    for mut row in row_bufs {
        if row.iter().any(|x| x.is_nan()) {
            for x in row.iter_mut() {
                *x = canon_f64(*x);
            }
        }
        rows.push(Value::array(row));
    }
    let result = Value::list(rows);
    unsafe {
        *res = result.into_bits();
        *res.add(1) = int_bits(nn);
    }
    0
}

/// E3/F1: vectorizable exp approximation for the softmax raw-buffer path
/// (opt-in via `HELIX_VEC_EXP=1`, tolerance-only). Range reduction
/// `x = k*ln2 + r` with `|r| <= ln2/2` (Cody-Waite split of ln2), a
/// degree-10 Taylor polynomial on r, and a bit-built `2^k` scale. Max
/// relative error is 3.0e-13 over [-700, 0] (verified by a test; within
/// the 1e-12 tolerance gate); returns 0.0 below -745 (the scalar exp
/// underflows there too) and is only called on the softmax range
/// `x - m <= 0`.
#[inline(always)]
pub fn exp_approx(x: f64) -> f64 {
    const INV_LN2: f64 = 1.4426950408889634;
    const LN2_HI: f64 = 6.93147180369123816490e-01;
    const LN2_LO: f64 = 1.90821492927058770002e-10;
    let k = (x * INV_LN2).round();
    let kc = if k < -1022.0 { -1022.0 } else { k };
    let r = (x - kc * LN2_HI) - kc * LN2_LO;
    let mut p = 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    let ki = kc as i64;
    let scale = f64::from_bits(((ki + 1023) as u64) << 52);
    let y = p * scale;
    if x < -708.0 {
        0.0
    } else {
        y
    }
}

/// E3 gate: the vector exp approximation is opt-in via `HELIX_VEC_EXP=1`
/// and tolerance-only (max 1 ulp per element, so the softmax output
/// differs from the scalar libm path in the last bits); by default the
/// raw-buffer softmax uses the scalar libm exp and stays bit-identical.
fn vec_exp_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_VEC_EXP").is_some())
}

/// E3: the 8x4 register-blocked micro-kernel is the measured winner over
/// 4x4 (1.45-3.16x faster at n=16-64); `HELIX_MATMUL_4X4=1` selects the
/// 4x4 variant for paired A/B measurement.
fn matmul_8x4_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_MATMUL_4X4").is_none())
}

/// D5: softmax over a dense array. `xs` is an array of length >= n; the
/// result is a fresh array of length n. The max scan, the sum of `exp(x -
/// m)` and the normalize pass run over the raw f64 buffer in the same
/// order as the scalar loops; `exp` stays the scalar libm call per element
/// (no vector exp). Bit-identical to the loops (no reassociation, no
/// tolerance gate). Writes the result array bits to `res[0]` and the final
/// loop index bits to `res[1]`. Returns 0 on success; 1 when the inputs are
/// outside the fast path (not an array, borrowed, len < n, n < 1) or when
/// the scalar loop would raise (exp overflow, division by zero), in which
/// case the caller bails to the VM.
#[no_mangle]
pub extern "C" fn helix_rt_softmax_array(xs: u64, n: u64, res: *mut u64) -> u64 {
    let Some(nn) = value::bits_as_i64(n) else { return 1 };
    if nn < 1 {
        return 1;
    }
    if !value::bits_is_handle(xs) {
        return 1;
    }
    let cell_xs = unsafe { &*((xs & INT_PAYLOAD) as *const value::HeapCell) };
    let value::HeapCell::Array(ax) = cell_xs else {
        return 1;
    };
    if ax.borrow.get() < 0 {
        return 1;
    }
    let n = nn as usize;
    if ax.len < n {
        return 1;
    }
    let xs = unsafe { std::slice::from_raw_parts(ax.ptr, ax.len) };
    let mut s = 0.0f64;
    if vec_exp_enabled() {
        // F1: vectorizable path — four-lane max scan (same `>` comparison
        // semantics as the scalar scan, so the max is bit-identical), a
        // branchless degree-10 exp approximation, four sum accumulators
        // (reassociated sum) and a vectorizable normalize pass. The whole
        // path is opt-in and tolerance-only.
        let m0 = xs[0];
        let mut ma = m0;
        let mut mb = m0;
        let mut mc = m0;
        let mut md = m0;
        let mut i = 1;
        while i + 4 <= n {
            let x0 = xs[i];
            let x1 = xs[i + 1];
            let x2 = xs[i + 2];
            let x3 = xs[i + 3];
            if x0 > ma {
                ma = x0;
            }
            if x1 > mb {
                mb = x1;
            }
            if x2 > mc {
                mc = x2;
            }
            if x3 > md {
                md = x3;
            }
            i += 4;
        }
        while i < n {
            let x = xs[i];
            if x > ma {
                ma = x;
            }
            i += 1;
        }
        let mut m = ma;
        if mb > m {
            m = mb;
        }
        if mc > m {
            m = mc;
        }
        if md > m {
            m = md;
        }
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let mut i = 0;
        while i + 4 <= n {
            s0 += exp_approx(xs[i] - m);
            s1 += exp_approx(xs[i + 1] - m);
            s2 += exp_approx(xs[i + 2] - m);
            s3 += exp_approx(xs[i + 3] - m);
            i += 4;
        }
        while i < n {
            s0 += exp_approx(xs[i] - m);
            i += 1;
        }
        s = canon_f64((s0 + s1) + (s2 + s3));
        if s.is_infinite() || s == 0.0 {
            return 1;
        }
        let mut out = vec![0.0f64; n];
        for i in 0..n {
            let e = exp_approx(xs[i] - m);
            out[i] = canon_f64(e / s);
        }
        let result = Value::array(out);
        unsafe {
            *res = result.into_bits();
            *res.add(1) = int_bits(nn);
        }
        return 0;
    }
    let mut m = canon_f64(xs[0]);
    for i in 1..n {
        let x = canon_f64(xs[i]);
        if x > m {
            m = x;
        }
    }
    for i in 0..n {
        let x = canon_f64(xs[i]);
        let d = canon_f64(x - m);
        let e = d.exp();
        if e.is_infinite() {
            return 1;
        }
        s = canon_f64(s + canon_f64(e));
    }
    if s == 0.0 {
        return 1;
    }
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let x = canon_f64(xs[i]);
        let d = canon_f64(x - m);
        let e = canon_f64(d.exp());
        out[i] = canon_f64(e / s);
    }
    let result = Value::array(out);
    unsafe {
        *res = result.into_bits();
        *res.add(1) = int_bits(nn);
    }
    0
}

/// D5 A/B switch: `HELIX_NO_ARRAY_HELPERS=1` disables the raw-buffer
/// relu/matmul/softmax helpers so the scalar native loops run instead
/// (used for paired before/after measurement; results are identical).
fn array_helpers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_NO_ARRAY_HELPERS").is_none())
}

/// C2 gate: reassociated (vectorized) reductions are opt-in via
/// `HELIX_SIMD_REASSOC=1`; by default the native path stays scalar and
/// bit-identical to the VM.
fn simd_reassoc_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_SIMD_REASSOC").is_some())
}

// ---------------------------------------------------------------------------
// Engine and cache
// ---------------------------------------------------------------------------

struct Engine {
    modules: Vec<JITModule>,
}

thread_local! {
    static ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
}

/// Native entry point for `proto`, compiled on first use and cached on the
/// prototype. `None` when the function is outside the natively compilable
/// subset.
pub fn lookup(proto: &FnProto, module: &crate::compile::CompiledModule) -> Option<NativeFn> {
    if native_disabled() {
        return None;
    }
    let idx = module
        .func_index
        .get(&proto.name)
        .copied()
        .unwrap_or(usize::MAX);
    *proto.native.get_or_init(|| compile_function(proto, module, idx))
}

/// Per-function native plan for a compiled module: `(name, native)` in
/// definition order. A function is native when it is in the eligible subset
/// (arithmetic kernel fragment, no globals/strings/prints, callees resolve to
/// native targets). Used by `helix build` to label the native/VM split.
pub fn plan(module: &crate::compile::CompiledModule) -> Vec<(String, bool)> {
    module
        .funcs
        .iter()
        .enumerate()
        .map(|(idx, proto)| (proto.name.clone(), eligible(proto, module, idx)))
        .collect()
}

fn native_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("HELIX_NO_NATIVE").is_some())
}

fn layout_ok() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(value::heap_layout_ok)
}

fn compile_function(
    proto: &FnProto,
    module: &crate::compile::CompiledModule,
    idx: usize,
) -> Option<NativeFn> {
    if !layout_ok() {
        return None;
    }
    if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
        eprintln!(
            "native: {} eligible={} layout_ok={}",
            proto.name,
            eligible(proto, module, idx),
            layout_ok()
        );
    }
    if !eligible(proto, module, idx) {
        return None;
    }
    let (f, jit_module) = compile_into(proto, module, idx)?;
    ENGINE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(Engine { modules: Vec::new() });
        }
        guard.as_mut().unwrap().modules.push(jit_module);
    });
    Some(f)
}

/// H1: native entry for the module chunk, compiled on first use and cached
/// on the chunk. Returns the entry point and the global names in slot order.
pub fn lookup_main(
    module: &crate::compile::CompiledModule,
) -> Option<(NativeMainFn, Vec<String>)> {
    if native_disabled() || !layout_ok() {
        return None;
    }
    let chunk = module.main.as_ref()?;
    let cached = chunk.native_main.get_or_init(|| {
        let r = compile_main(chunk, module);
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!("native: <module> eligible={}", r.is_some());
        }
        r
    });
    cached.clone()
}

/// Compile the module chunk to native code. Globals live in a slot array
/// owned by the VM; a bail-out returns `FALLBACK` with `MainState.ip` set to
/// the start of the statement that bailed, so the VM resumes there with the
/// globals synced and an empty stack.
fn compile_main(
    chunk: &Chunk,
    module: &crate::compile::CompiledModule,
) -> Option<(NativeMainFn, Vec<String>)> {
    if chunk.code.is_empty() {
        return None;
    }
    // Local slots used by the module chunk (comprehension temporaries): the
    // chunk's `nlocals` is not filled for the module, so derive the count
    // from the instructions.
    let mut nlocals = 0usize;
    for ins in &chunk.code {
        let slot = match ins {
            Instr::LoadLocal(s) | Instr::StoreLocal(s) => Some(*s),
            Instr::IncLocal { slot, .. }
            | Instr::IncLocalJump { slot, .. }
            | Instr::OpLocal { slot, .. } => Some(*slot),
            Instr::GetIndexLL { obj, idx, .. } => Some((*obj).max(*idx)),
            Instr::GetIndexSL { idx, .. } => Some(*idx),
            Instr::SetIndexLL { obj, idx, .. } => Some((*obj).max(*idx)),
            Instr::CmpLocalJump { a, b, .. } => Some((*a).max(*b)),
            Instr::AxpyStep { acc, a, ia, b, ib, .. } => {
                Some((*acc).max(*a).max(*ia).max(*b).max(*ib))
            }
            Instr::MatmulStep { acc, a, ia, ib, b, ib2, ic, .. } => {
                Some((*acc).max(*a).max(*ia).max(*ib).max(*b).max(*ib2).max(*ic))
            }
            _ => None,
        };
        if let Some(s) = slot {
            nlocals = nlocals.max(s as usize + 1);
        }
    }
    // Globals: every LoadName/StoreName const index → slot, first-use order.
    let mut globals: HashMap<u16, usize> = HashMap::new();
    let mut global_names: Vec<String> = Vec::new();
    for ins in &chunk.code {
        if let Instr::LoadName(idx) | Instr::StoreName(idx) = ins {
            if !globals.contains_key(idx) {
                let name = match chunk.consts.get(*idx as usize) {
                    Some(Const::Str(s)) => s.to_string(),
                    _ => return None,
                };
                globals.insert(*idx, global_names.len());
                global_names.push(name);
            }
        }
    }
    // Callees: resolve each Call to a native target when the callee is
    // eligible, contract-free, and bound by a MakeFunc (not released by a
    // later StoreName) before the call; otherwise the call bails to the VM.
    let mut callee_specs: Vec<(u16, usize, Option<NativeFn>)> = Vec::new();
    for (i, ins) in chunk.code.iter().enumerate() {
        if let Instr::Call(name_idx, _) = ins {
            if callee_specs.iter().any(|(n, _, _)| n == name_idx) {
                continue;
            }
            let name = match chunk.consts.get(*name_idx as usize) {
                Some(Const::Str(s)) => s.as_ref(),
                _ => return None,
            };
            // The last binding event for the name before the call must be a
            // MakeFunc: a module-level assignment releases the function
            // binding (the VM's StoreName does the same).
            let mut bound = false;
            for (k, prev) in chunk.code.iter().enumerate().take(i) {
                let _ = k;
                match prev {
                    Instr::MakeFunc(idx) => {
                        if let Some(Const::Str(n)) = chunk.consts.get(*idx as usize) {
                            if n.as_ref() == name {
                                bound = true;
                            }
                        }
                    }
                    Instr::StoreName(idx) => {
                        if let Some(Const::Str(n)) = chunk.consts.get(*idx as usize) {
                            if n.as_ref() == name {
                                bound = false;
                            }
                        }
                    }
                    _ => {}
                }
            }
            let resolved = if bound {
                module.func_index.get(name).and_then(|&fi| {
                    let callee = module.funcs.get(fi)?;
                    if !callee.contracts.is_empty() {
                        return None;
                    }
                    if !eligible(callee, module, fi) {
                        return None;
                    }
                    let nf = lookup(callee, module)?;
                    Some((fi, nf))
                })
            } else {
                None
            };
            match resolved {
                Some((fi, nf)) => callee_specs.push((*name_idx, fi, Some(nf))),
                None => callee_specs.push((*name_idx, usize::MAX, None)),
            }
        }
    }

    let mut flag_builder = settings::builder();
    flag_builder.set("use_colocated_libcalls", "false").ok()?;
    flag_builder.set("is_pic", "false").ok()?;
    let isa_builder = cranelift_native::builder().ok()?;
    let isa = isa_builder.finish(settings::Flags::new(flag_builder)).ok()?;
    let mut jit_builder = JITBuilder::with_isa(isa, default_libcall_names());
    jit_builder.symbol("helix_rt_clone", helix_rt_clone as *const u8);
    jit_builder.symbol("helix_rt_drop", helix_rt_drop as *const u8);
    jit_builder.symbol("helix_rt_binop", helix_rt_binop as *const u8);
    jit_builder.symbol("helix_rt_unary", helix_rt_unary as *const u8);
    jit_builder.symbol("helix_rt_index", helix_rt_index as *const u8);
    jit_builder.symbol("helix_rt_index_assign", helix_rt_index_assign as *const u8);
    jit_builder.symbol("helix_rt_make_list", helix_rt_make_list as *const u8);
    jit_builder.symbol("helix_rt_builtin", helix_rt_builtin as *const u8);
    jit_builder.symbol("helix_rt_axpy_loop", helix_rt_axpy_loop as *const u8);
    jit_builder.symbol("helix_rt_axpy_loop_int", helix_rt_axpy_loop_int as *const u8);
    jit_builder.symbol("helix_rt_relu_array", helix_rt_relu_array as *const u8);
    jit_builder.symbol("helix_rt_ew_array", helix_rt_ew_array as *const u8);
    jit_builder.symbol("helix_rt_ew_list", helix_rt_ew_list as *const u8);
    jit_builder.symbol("helix_rt_matmul_array", helix_rt_matmul_array as *const u8);
    jit_builder.symbol("helix_rt_softmax_array", helix_rt_softmax_array as *const u8);
    jit_builder.symbol("helix_rt_exp", helix_rt_exp as *const u8);
    jit_builder.symbol("helix_rt_sqrt", helix_rt_sqrt as *const u8);
    jit_builder.symbol("helix_rt_bail", helix_rt_bail as *const u8);
    for (_, callee_idx, nf) in &callee_specs {
        if let Some(nf) = nf {
            jit_builder.symbol(&format!("helix_callee_{callee_idx}"), *nf as *const u8);
        }
    }
    let mut module = JITModule::new(jit_builder);

    let mut ctx = module.make_context();
    let mut sig = module.make_signature();
    for _ in 0..4 {
        sig.params.push(AbiParam::new(types::I64));
    }
    sig.returns.push(AbiParam::new(types::I64));
    ctx.func.signature = sig.clone();

    let mut declare = |name: &str, nparams: usize, ret: bool| -> Option<FuncId> {
        let mut s = module.make_signature();
        for _ in 0..nparams {
            s.params.push(AbiParam::new(types::I64));
        }
        if ret {
            s.returns.push(AbiParam::new(types::I64));
        }
        module.declare_function(name, Linkage::Import, &s).ok()
    };
    let helpers = Helpers {
        clone: declare("helix_rt_clone", 1, true)?,
        drop: declare("helix_rt_drop", 1, false)?,
        binop: declare("helix_rt_binop", 3, true)?,
        unary: declare("helix_rt_unary", 2, true)?,
        index_assign: declare("helix_rt_index_assign", 3, true)?,
        make_list: declare("helix_rt_make_list", 2, true)?,
        builtin: declare("helix_rt_builtin", 4, true)?,
        axpy_loop: declare("helix_rt_axpy_loop", 7, true)?,
        axpy_loop_int: declare("helix_rt_axpy_loop_int", 7, true)?,
        relu_array: declare("helix_rt_relu_array", 5, true)?,
        ew_array: declare("helix_rt_ew_array", 8, true)?,
        ew_list: declare("helix_rt_ew_list", 8, true)?,
        matmul_array: declare("helix_rt_matmul_array", 4, true)?,
        softmax_array: declare("helix_rt_softmax_array", 3, true)?,
        exp: declare("helix_rt_exp", 1, true)?,
        sqrt: declare("helix_rt_sqrt", 1, true)?,
        bail: declare("helix_rt_bail", 1, false)?,
    };

    let func_id = module.declare_function("helix_main", Linkage::Export, &sig).ok()?;

    let mut callees: HashMap<u16, CalleeTarget> = HashMap::new();
    for (name_idx, callee_idx, nf) in &callee_specs {
        if nf.is_some() {
            let mut s = module.make_signature();
            for _ in 0..9 {
                s.params.push(AbiParam::new(types::I64));
            }
            s.returns.push(AbiParam::new(types::I64));
            let fid = module
                .declare_function(&format!("helix_callee_{callee_idx}"), Linkage::Import, &s)
                .ok()?;
            callees.insert(*name_idx, CalleeTarget::Imported(fid));
        } else {
            callees.insert(*name_idx, CalleeTarget::Unresolved);
        }
    }

    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let params = b.block_params(entry).to_vec();
    let globals_ptr = params[0];
    let ctx_ptr = params[2];
    let state_ptr = params[3];
    let max_steps = b.ins().load(types::I64, MemFlagsData::trusted(), ctx_ptr, 16);
    let sink_ptr = b.ins().load(types::I64, MemFlagsData::trusted(), ctx_ptr, 24);

    let sp = b.declare_var(types::I64);
    let loop_var = b.declare_var(types::I64);
    let locals_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        (nlocals.max(1) * 8) as u32,
        3,
    ));
    let slots_base = b.ins().stack_addr(types::I64, locals_slot, 0);
    let uninit = b.ins().iconst(types::I64, UNINIT as i64);
    for i in 0..nlocals {
        b.ins().store(MemFlagsData::trusted(), uninit, slots_base, (i * 8) as i32);
    }
    let ntemps = chunk.code.len() + 2;
    let temp_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        (ntemps * 8) as u32,
        3,
    ));
    let temp_base = b.ins().stack_addr(types::I64, temp_slot, 0);
    let call_out_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        8,
        3,
    ));
    let call_out = b.ins().stack_addr(types::I64, call_out_slot, 0);
    let vec_out_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        16,
        3,
    ));
    let vec_out = b.ins().stack_addr(types::I64, vec_out_slot, 0);
    let zero = b.ins().iconst(types::I64, 0);
    b.def_var(sp, zero);
    b.def_var(loop_var, zero);

    let blocks: Vec<Block> = (0..chunk.code.len()).map(|_| b.create_block()).collect();
    let fallback = b.create_block();
    let ret_block = b.create_block();
    b.ins().jump(blocks[0], &[]);

    let mut e = Emit {
        b,
        module: &mut module,
        slots_base,
        nlocals,
        nparams: 0,
        sp,
        loop_var,
        temp_base,
        fallback,
        ret_block,
        blocks: blocks.clone(),
        chunk,
        bounds_elided: &[],
        overflow_elided: &[],
        list_ew_elided: &[],
        bounds_elided_count: 0,
        sink_ptr,
        max_steps,
        ctx_ptr,
        call_out,
        vec_out,
        simd: false,
        callees,
        self_func: func_id,
        helpers,
        is_main: true,
        globals,
        state_ptr,
        globals_ptr,
        stmt_resume: &chunk.stmt_resume,
        body_ast: &[],
        slot_names: &[],
        typed_loops: 0,
        typed_bounds_discharged: 0,
        typed_bounds_hoisted: 0,
        typed_bounds_checked: 0,
        dead_until: 0,
    };
    e.emit_all();

    // Fallback: drop the stack values and return FALLBACK; state.ip already
    // holds the statement-start ip of the bailing instruction.
    e.b.switch_to_block(fallback);
    e.drop_all();
    let fb = e.b.ins().iconst(types::I64, FALLBACK as i64);
    e.b.ins().return_(&[fb]);

    // Return block: pop the result (or None), drop the rest, return it raw.
    e.b.switch_to_block(ret_block);
    let spv = e.b.use_var(e.sp);
    let is_empty = e.b.ins().icmp_imm(IntCC::Equal, spv, 0);
    let sp1 = e.b.ins().iadd_imm(spv, -1);
    let zero = e.b.ins().iconst(types::I64, 0);
    let safe_sp = e.b.ins().select(is_empty, zero, sp1);
    let off = e.b.ins().ishl_imm(safe_sp, 3);
    let addr = e.b.ins().iadd(e.temp_base, off);
    let loaded = e.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
    let none = e.b.ins().iconst(types::I64, NONE as i64);
    let result = e.b.ins().select(is_empty, none, loaded);
    e.b.def_var(e.sp, safe_sp);
    e.drop_all();
    e.b.ins().return_(&[result]);

    for blk in blocks.iter().chain([&fallback, &ret_block]) {
        e.b.seal_block(*blk);
    }
    e.b.finalize(module.target_config());

    if let Err(e) = module.define_function(func_id, &mut ctx) {
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!("native: <module> define_function failed: {e:?}");
        }
        return None;
    }
    module.clear_context(&mut ctx);
    if let Err(e) = module.finalize_definitions() {
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!("native: <module> finalize failed: {e:?}");
        }
        return None;
    }
    let code = module.get_finalized_function(func_id);
    let f: NativeMainFn = unsafe { std::mem::transmute(code) };
    if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
        eprintln!("native: compiled <module> -> {:p}", code);
    }
    ENGINE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = Some(Engine { modules: Vec::new() });
        }
        guard.as_mut().unwrap().modules.push(module);
    });
    Some((f, global_names))
}

// ---------------------------------------------------------------------------
// Eligibility
// ---------------------------------------------------------------------------

/// Resolve a `Call(name_idx, argc)` to a natively callable callee: the
/// callee must be defined at or before the caller (so it is registered by
/// the time the caller can run; self-recursion is allowed), have no
/// contracts (the native caller cannot run contract chunks), and itself be
/// eligible.
fn resolve_callee(
    proto: &FnProto,
    module: &crate::compile::CompiledModule,
    idx: usize,
    name_idx: u16,
) -> Option<usize> {
    let chunk = &proto.body;
    let name = match chunk.consts.get(name_idx as usize) {
        Some(Const::Str(s)) => s.as_ref(),
        _ => return None,
    };
    let callee_idx = *module.func_index.get(name)?;
    if callee_idx > idx {
        return None;
    }
    let callee = module.funcs.get(callee_idx)?;
    if !callee.contracts.is_empty() {
        return None;
    }
    if callee_idx != idx && !eligible(callee, module, callee_idx) {
        return None;
    }
    Some(callee_idx)
}

fn eligible(proto: &FnProto, module: &crate::compile::CompiledModule, idx: usize) -> bool {
    let chunk = &proto.body;
    let nparams = proto.nparams as usize;
    if chunk.code.is_empty() || nparams > 8 {
        return false;
    }
    for ins in &chunk.code {
        match ins {
            // No writes to parameter slots: the ensures check sees the
            // parameters' final values, which the native call does not return.
            Instr::StoreLocal(s)
            | Instr::OpLocal { slot: s, .. }
            | Instr::IncLocal { slot: s, .. }
            | Instr::IncLocalJump { slot: s, .. }
            | Instr::AxpyStep { acc: s, .. }
            | Instr::MatmulStep { acc: s, .. } => {
                if (*s as usize) < nparams {
                    return false;
                }
            }
            _ => {}
        }
    }
    for ins in &chunk.code {
        match ins {
            Instr::Const(i) => {
                if matches!(chunk.consts[*i as usize], Const::Str(_)) {
                    return false;
                }
            }
            Instr::Null
            | Instr::LoadLocal(_)
            | Instr::StoreLocal(_)
            | Instr::MakeList(_)
            | Instr::Pop
            | Instr::Add
            | Instr::Sub
            | Instr::Mul
            | Instr::Div
            | Instr::Neg
            | Instr::Not
            | Instr::Eq
            | Instr::Ne
            | Instr::Lt
            | Instr::Le
            | Instr::Gt
            | Instr::Ge
            | Instr::Jump(_)
            | Instr::JumpIfFalsePop(_)
            | Instr::JumpIfTruePop(_)
            | Instr::IncLocal { .. }
            | Instr::IncLocalJump { .. }
            | Instr::OpLocal { .. }
            | Instr::GetIndex
            | Instr::GetIndexLL { .. }
            | Instr::GetIndexSL { .. }
            | Instr::BoolCheck(_)
            | Instr::AssertList
            | Instr::AssertInt
            | Instr::SetIndexLL { .. }
            | Instr::AxpyStep { .. }
            | Instr::MatmulStep { .. }
            | Instr::CmpLocalJump { .. }
            | Instr::CallBuiltin(_, _)
            | Instr::Ret => {}
            Instr::Call(name_idx, _) => {
                if resolve_callee(proto, module, idx, *name_idx).is_none() {
                    return false;
                }
            }
            _ => return false,
        }
    }
    for ins in &chunk.code {
        if let Instr::CallBuiltin(id, _) = ins {
            if builtins::from_u8(*id) == BuiltinId::Print {
                return false;
            }
        }
    }
    fresh_lists_ok(chunk)
}

/// Abstract interpretation: every `SetIndexLL` must target a slot that holds
/// a list created inside this call (never an argument), so a bail-out after
/// a mutation cannot leave an observable side effect.
fn fresh_lists_ok(chunk: &Chunk) -> bool {
    #[derive(Clone, PartialEq)]
    struct State {
        slots: Vec<bool>,
        stack: Vec<bool>,
    }
    fn meet(a: &State, b: &State) -> Option<State> {
        if a.stack.len() != b.stack.len() {
            return None;
        }
        Some(State {
            slots: a.slots.iter().zip(&b.slots).map(|(x, y)| *x && *y).collect(),
            stack: a.stack.iter().zip(&b.stack).map(|(x, y)| *x && *y).collect(),
        })
    }
    fn propagate(
        in_state: &mut [Option<State>],
        work: &mut Vec<usize>,
        succs: &[usize],
        out: &State,
    ) -> bool {
        for &s in succs {
            if s >= in_state.len() {
                continue;
            }
            match &in_state[s] {
                None => {
                    in_state[s] = Some(out.clone());
                    work.push(s);
                }
                Some(prev) => match meet(prev, out) {
                    None => return false,
                    Some(m) if &m != prev => {
                        in_state[s] = Some(m);
                        work.push(s);
                    }
                    _ => {}
                },
            }
        }
        true
    }
    let n = chunk.nlocals as usize;
    let code = &chunk.code;
    let mut in_state: Vec<Option<State>> = vec![None; code.len()];
    in_state[0] = Some(State { slots: vec![false; n], stack: Vec::new() });
    let mut work: Vec<usize> = vec![0];
    let mut steps = 0usize;
    while let Some(i) = work.pop() {
        steps += 1;
        if steps > 200_000 {
            return false;
        }
        let st = in_state[i].clone().unwrap();
        let mut out = st.clone();
        let mut succs: Vec<usize> = Vec::new();
        let pop = |st: &mut State| -> bool { st.stack.pop().unwrap_or(false) };
        match &code[i] {
            Instr::Const(_) | Instr::Null => out.stack.push(false),
            Instr::LoadLocal(s) => out.stack.push(out.slots[*s as usize]),
            Instr::StoreLocal(s) => {
                let v = pop(&mut out);
                out.slots[*s as usize] = v;
            }
            Instr::MakeList(k) => {
                for _ in 0..*k {
                    pop(&mut out);
                }
                out.stack.push(true);
            }
            Instr::Pop => {
                pop(&mut out);
            }
            Instr::Add | Instr::Mul => {
                let b = pop(&mut out);
                let a = pop(&mut out);
                out.stack.push(a || b);
            }
            Instr::Sub
            | Instr::Div
            | Instr::Eq
            | Instr::Ne
            | Instr::Lt
            | Instr::Le
            | Instr::Gt
            | Instr::Ge => {
                pop(&mut out);
                pop(&mut out);
                out.stack.push(false);
            }
            Instr::Neg | Instr::Not => {
                pop(&mut out);
                out.stack.push(false);
            }
            Instr::Jump(t) => {
                if !propagate(&mut in_state, &mut work, &[*t as usize], &out) {
                    return false;
                }
                continue;
            }
            Instr::JumpIfFalsePop(t) | Instr::JumpIfTruePop(t) => {
                pop(&mut out);
                succs.push(*t as usize);
                succs.push(i + 1);
            }
            Instr::CmpLocalJump { target, .. } => {
                succs.push(*target as usize);
                succs.push(i + 1);
            }
            Instr::IncLocal { slot, .. } => {
                out.slots[*slot as usize] = false;
            }
            Instr::IncLocalJump { slot, target, .. } => {
                out.slots[*slot as usize] = false;
                if !propagate(&mut in_state, &mut work, &[*target as usize], &out) {
                    return false;
                }
                continue;
            }
            Instr::OpLocal { op, slot, .. } => {
                let rhs = pop(&mut out);
                let rhs2 = if (3..=5).contains(op) { pop(&mut out) } else { false };
                let lhs = out.slots[*slot as usize];
                let fresh = matches!(op, 0 | 2 | 3 | 5) && (lhs || rhs || rhs2);
                out.slots[*slot as usize] = fresh;
            }
            Instr::GetIndex => {
                pop(&mut out);
                pop(&mut out);
                out.stack.push(false);
            }
            Instr::BoolCheck(_) => {
                pop(&mut out);
                out.stack.push(false);
            }
            Instr::AssertList | Instr::AssertInt => {
                let v = pop(&mut out);
                out.stack.push(v);
            }
            Instr::GetIndexLL { .. } => out.stack.push(false),
            Instr::GetIndexSL { .. } => {
                pop(&mut out);
                out.stack.push(false);
            }
            Instr::SetIndexLL { obj, .. } => {
                pop(&mut out);
                if !out.slots[*obj as usize] {
                    return false;
                }
            }
            Instr::AxpyStep { acc, .. } | Instr::MatmulStep { acc, .. } => {
                out.slots[*acc as usize] = false;
            }
            Instr::CallBuiltin(id, argc) => {
                for _ in 0..*argc {
                    pop(&mut out);
                }
                // D2: zeros(n) creates a fresh array inside the call, so a
                // SetIndexLL on it is not an observable side effect.
                out.stack.push(builtins::from_u8(*id) == BuiltinId::Zeros);
            }
            Instr::Call(_, argc) => {
                for _ in 0..*argc {
                    pop(&mut out);
                }
                out.stack.push(false);
            }
            Instr::Ret => {
                pop(&mut out);
                if !propagate(&mut in_state, &mut work, &[], &out) {
                    return false;
                }
                continue;
            }
            _ => return false,
        }
        succs.push(i + 1);
        if !propagate(&mut in_state, &mut work, &succs, &out) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Code generation
// ---------------------------------------------------------------------------

/// I1a: expression tree parsed from a straight-line elementwise loop body.
#[derive(Clone)]
enum EwExpr {
    Read(u16),
    Scalar(u16),
    Const(f64),
    Neg(Box<EwExpr>),
    Bin(u8, Box<EwExpr>, Box<EwExpr>),
}

/// I1a: a matched elementwise array loop (helper op, operand slots, scalar
/// operand, output slot, loop index/bound slots, exit ip).
struct EwPattern {
    op: u64,
    a: u16,
    b: u16,
    scalar: Option<EwScalar>,
    out: u16,
    idx: u16,
    n: u16,
    exit: usize,
}

#[derive(Clone, Copy)]
enum EwScalar {
    Scalar(u16),
    Const(f64),
}

#[derive(Clone, Copy)]
struct Helpers {
    clone: FuncId,
    drop: FuncId,
    binop: FuncId,
    unary: FuncId,
    index_assign: FuncId,
    make_list: FuncId,
    builtin: FuncId,
    axpy_loop: FuncId,
    axpy_loop_int: FuncId,
    relu_array: FuncId,
    ew_array: FuncId,
    ew_list: FuncId,
    matmul_array: FuncId,
    softmax_array: FuncId,
    exp: FuncId,
    sqrt: FuncId,
    bail: FuncId,
}

#[derive(Clone, Copy)]
enum CalleeTarget {
    SelfFn,
    Imported(FuncId),
    /// Module chunk: the callee cannot be called natively (not eligible, has
    /// contracts, or is defined after the call); the call bails to the VM.
    Unresolved,
}

struct Emit<'a, 'b, 'c> {
    b: FunctionBuilder<'a>,
    module: &'c mut JITModule,
    slots_base: CValue,
    nlocals: usize,
    nparams: usize,
    sp: Variable,
    loop_var: Variable,
    temp_base: CValue,
    fallback: Block,
    ret_block: Block,
    blocks: Vec<Block>,
    chunk: &'b Chunk,
    /// Index-expression spans whose bounds check was statically discharged
    /// (V2): the bounds guard is skipped at exactly these sites.
    bounds_elided: &'b [Span],
    overflow_elided: &'b [Span],
    /// K2: assignment spans of list elementwise loops proven to write a
    /// fresh, unshared local list.
    list_ew_elided: &'b [Span],
    bounds_elided_count: usize,
    sink_ptr: CValue,
    max_steps: CValue,
    ctx_ptr: CValue,
    call_out: CValue,
    vec_out: CValue,
    simd: bool,
    callees: HashMap<u16, CalleeTarget>,
    self_func: FuncId,
    helpers: Helpers,
    /// H1: compiling the module chunk (globals instead of locals, resumable
    /// fallback at statement boundaries).
    is_main: bool,
    /// Module chunk: const index of a LoadName/StoreName → global slot.
    globals: HashMap<u16, usize>,
    /// Module chunk: pointer to `MainState` (the resume ip is stored here
    /// at the start of every instruction).
    state_ptr: CValue,
    /// Module chunk: pointer to the globals slot array.
    globals_ptr: CValue,
    /// Module chunk: per-instruction statement-start ip.
    stmt_resume: &'b [u32],
    /// N1: the function body AST and slot names (typed counted-loop
    /// lowering reads loop structure and slot types from the AST).
    body_ast: &'b [crate::ast::Stmt],
    slot_names: &'b [String],
    typed_loops: usize,
    typed_bounds_discharged: usize,
    typed_bounds_hoisted: usize,
    typed_bounds_checked: usize,
    /// N1: instructions before this index belong to an already-lowered
    /// counted loop (emitted inline at its header) and are dead bytecode.
    dead_until: usize,
}

fn compile_into(
    proto: &FnProto,
    module: &crate::compile::CompiledModule,
    idx: usize,
) -> Option<(NativeFn, JITModule)> {
    let chunk = &proto.body;
    let nlocals = chunk.nlocals as usize;
    let nparams = proto.nparams as usize;
    let ntemps = chunk.code.len() + 2;

    // Resolve every Call in the body to a native target: self-recursion
    // calls the local function id; any other callee is compiled (and kept
    // alive in the engine) and imported as a symbol.
    let mut callee_specs: Vec<(u16, usize, Option<NativeFn>)> = Vec::new();
    for ins in &chunk.code {
        if let Instr::Call(name_idx, _) = ins {
            if callee_specs.iter().any(|(n, _, _)| n == name_idx) {
                continue;
            }
            let callee_idx = resolve_callee(proto, module, idx, *name_idx)?;
            let nf = if callee_idx == idx {
                None
            } else {
                let callee = module.funcs.get(callee_idx)?;
                Some(lookup(callee, module)?)
            };
            callee_specs.push((*name_idx, callee_idx, nf));
        }
    }

    let mut flag_builder = settings::builder();
    flag_builder.set("use_colocated_libcalls", "false").ok()?;
    flag_builder.set("is_pic", "false").ok()?;
    let isa_builder = cranelift_native::builder().ok()?;
    let isa = isa_builder.finish(settings::Flags::new(flag_builder)).ok()?;
    let mut jit_builder = JITBuilder::with_isa(isa, default_libcall_names());
    jit_builder.symbol("helix_rt_clone", helix_rt_clone as *const u8);
    jit_builder.symbol("helix_rt_drop", helix_rt_drop as *const u8);
    jit_builder.symbol("helix_rt_binop", helix_rt_binop as *const u8);
    jit_builder.symbol("helix_rt_unary", helix_rt_unary as *const u8);
    jit_builder.symbol("helix_rt_index", helix_rt_index as *const u8);
    jit_builder.symbol("helix_rt_index_assign", helix_rt_index_assign as *const u8);
    jit_builder.symbol("helix_rt_make_list", helix_rt_make_list as *const u8);
    jit_builder.symbol("helix_rt_builtin", helix_rt_builtin as *const u8);
    jit_builder.symbol("helix_rt_axpy_loop", helix_rt_axpy_loop as *const u8);
    jit_builder.symbol("helix_rt_axpy_loop_int", helix_rt_axpy_loop_int as *const u8);
    jit_builder.symbol("helix_rt_relu_array", helix_rt_relu_array as *const u8);
    jit_builder.symbol("helix_rt_ew_array", helix_rt_ew_array as *const u8);
    jit_builder.symbol("helix_rt_ew_list", helix_rt_ew_list as *const u8);
    jit_builder.symbol("helix_rt_matmul_array", helix_rt_matmul_array as *const u8);
    jit_builder.symbol("helix_rt_softmax_array", helix_rt_softmax_array as *const u8);
    jit_builder.symbol("helix_rt_exp", helix_rt_exp as *const u8);
    jit_builder.symbol("helix_rt_sqrt", helix_rt_sqrt as *const u8);
    jit_builder.symbol("helix_rt_bail", helix_rt_bail as *const u8);
    for (_, callee_idx, nf) in &callee_specs {
        if let Some(nf) = nf {
            jit_builder.symbol(&format!("helix_callee_{callee_idx}"), *nf as *const u8);
        }
    }
    let mut module = JITModule::new(jit_builder);

    let mut ctx = module.make_context();
    let mut sig = module.make_signature();
    for _ in 0..9 {
        sig.params.push(AbiParam::new(types::I64));
    }
    sig.returns.push(AbiParam::new(types::I64));
    ctx.func.signature = sig.clone();

    let mut declare = |name: &str, nparams: usize, ret: bool| -> Option<FuncId> {
        let mut s = module.make_signature();
        for _ in 0..nparams {
            s.params.push(AbiParam::new(types::I64));
        }
        if ret {
            s.returns.push(AbiParam::new(types::I64));
        }
        module.declare_function(name, Linkage::Import, &s).ok()
    };
    let helpers = Helpers {
        clone: declare("helix_rt_clone", 1, true)?,
        drop: declare("helix_rt_drop", 1, false)?,
        binop: declare("helix_rt_binop", 3, true)?,
        unary: declare("helix_rt_unary", 2, true)?,
        index_assign: declare("helix_rt_index_assign", 3, true)?,
        make_list: declare("helix_rt_make_list", 2, true)?,
        builtin: declare("helix_rt_builtin", 4, true)?,
        axpy_loop: declare("helix_rt_axpy_loop", 7, true)?,
        axpy_loop_int: declare("helix_rt_axpy_loop_int", 7, true)?,
        relu_array: declare("helix_rt_relu_array", 5, true)?,
        ew_array: declare("helix_rt_ew_array", 8, true)?,
        ew_list: declare("helix_rt_ew_list", 8, true)?,
        matmul_array: declare("helix_rt_matmul_array", 4, true)?,
        softmax_array: declare("helix_rt_softmax_array", 3, true)?,
        exp: declare("helix_rt_exp", 1, true)?,
        sqrt: declare("helix_rt_sqrt", 1, true)?,
        bail: declare("helix_rt_bail", 1, false)?,
    };

    let func_id = module.declare_function("helix_native", Linkage::Export, &sig).ok()?;

    let mut callees: HashMap<u16, CalleeTarget> = HashMap::new();
    for (name_idx, callee_idx, nf) in &callee_specs {
        if nf.is_some() {
            let mut s = module.make_signature();
            for _ in 0..9 {
                s.params.push(AbiParam::new(types::I64));
            }
            s.returns.push(AbiParam::new(types::I64));
            let fid = module
                .declare_function(&format!("helix_callee_{callee_idx}"), Linkage::Import, &s)
                .ok()?;
            callees.insert(*name_idx, CalleeTarget::Imported(fid));
        } else {
            callees.insert(*name_idx, CalleeTarget::SelfFn);
        }
    }

    let mut fb_ctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let params = b.block_params(entry).to_vec();
    let ctx_ptr = params[0];
    let arg_params = &params[1..9];
    let max_steps = b.ins().load(types::I64, MemFlagsData::trusted(), ctx_ptr, 16);
    let sink_ptr = b.ins().load(types::I64, MemFlagsData::trusted(), ctx_ptr, 24);

    let sp = b.declare_var(types::I64);
    let loop_var = b.declare_var(types::I64);
    let locals_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        (nlocals.max(1) * 8) as u32,
        3,
    ));
    let slots_base = b.ins().stack_addr(types::I64, locals_slot, 0);
    let temp_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        (ntemps * 8) as u32,
        3,
    ));
    let temp_base = b.ins().stack_addr(types::I64, temp_slot, 0);
    let call_out_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        8,
        3,
    ));
    let call_out = b.ins().stack_addr(types::I64, call_out_slot, 0);
    let vec_out_slot = b.create_sized_stack_slot(StackSlotData::new(
        StackSlotKind::ExplicitSlot,
        16,
        3,
    ));
    let vec_out = b.ins().stack_addr(types::I64, vec_out_slot, 0);

    let uninit = b.ins().iconst(types::I64, UNINIT as i64);
    for i in 0..nlocals {
        b.ins().store(MemFlagsData::trusted(), uninit, slots_base, (i * 8) as i32);
    }
    let zero = b.ins().iconst(types::I64, 0);
    b.def_var(sp, zero);
    b.def_var(loop_var, zero);

    // H2: parameter slots are borrowed — the caller owns the argument
    // values for the duration of the call, and eligible functions never
    // write a parameter slot (see `eligible`), so no clone or drop is
    // needed for them.
    for i in 0..nparams {
        b.ins().store(MemFlagsData::trusted(), arg_params[i], slots_base, (i * 8) as i32);
    }

    let blocks: Vec<Block> = (0..chunk.code.len()).map(|_| b.create_block()).collect();
    let fallback = b.create_block();
    let ret_block = b.create_block();
    b.ins().jump(blocks[0], &[]);

    let mut e = Emit {
        b,
        module: &mut module,
        slots_base,
        nlocals,
        nparams,
        sp,
        loop_var,
        temp_base,
        fallback,
        ret_block,
        blocks: blocks.clone(),
        chunk,
        bounds_elided: &proto.bounds_elided,
        overflow_elided: &proto.overflow_elided,
        list_ew_elided: &proto.list_ew_elided,
        bounds_elided_count: 0,
        sink_ptr,
        max_steps,
        ctx_ptr,
        call_out,
        vec_out,
        simd: simd_reassoc_enabled(),
        callees,
        self_func: func_id,
        helpers,
        is_main: false,
        globals: HashMap::new(),
        state_ptr: zero,
        globals_ptr: zero,
        stmt_resume: &[],
        body_ast: &proto.body_ast,
        slot_names: &chunk.slot_names,
        typed_loops: 0,
        typed_bounds_discharged: 0,
        typed_bounds_hoisted: 0,
        typed_bounds_checked: 0,
        dead_until: 0,
    };
    e.emit_all();
    if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
        eprintln!(
            "native: {} bounds guards elided = {}",
            proto.name, e.bounds_elided_count
        );
        if e.typed_loops > 0 {
            eprintln!(
                "native: {} counted loops lowered = {} (bounds: {} discharged by proof, {} hoisted at entry, {} per-access)",
                proto.name,
                e.typed_loops,
                e.typed_bounds_discharged,
                e.typed_bounds_hoisted,
                e.typed_bounds_checked
            );
        }
    }

    // Fallback block: drop every owned value and return FALLBACK.
    e.b.switch_to_block(fallback);
    {
        let site = e.b.ins().iconst(types::I64, 1);
        e.call_void(e.helpers.bail, &[site]);
    }
    e.drop_all();
    let fb = e.b.ins().iconst(types::I64, FALLBACK as i64);
    e.b.ins().return_(&[fb]);

    // Return block: pop the result (or None), drop the rest, return it raw.
    e.b.switch_to_block(ret_block);
    let spv = e.b.use_var(e.sp);
    let is_empty = e.b.ins().icmp_imm(IntCC::Equal, spv, 0);
    let sp1 = e.b.ins().iadd_imm(spv, -1);
    let zero = e.b.ins().iconst(types::I64, 0);
    let safe_sp = e.b.ins().select(is_empty, zero, sp1);
    let off = e.b.ins().ishl_imm(safe_sp, 3);
    let addr = e.b.ins().iadd(e.temp_base, off);
    let loaded = e.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
    let none = e.b.ins().iconst(types::I64, NONE as i64);
    let result = e.b.ins().select(is_empty, none, loaded);
    e.b.def_var(e.sp, safe_sp);
    e.drop_all();
    e.b.ins().return_(&[result]);

    for blk in blocks.iter().chain([&fallback, &ret_block]) {
        e.b.seal_block(*blk);
    }
    e.b.finalize(module.target_config());

    if let Err(e) = module.define_function(func_id, &mut ctx) {
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!("native: define_function failed: {e:?}");
            if std::env::var("HELIX_NATIVE_IR").is_ok() {
                eprintln!("{}", ctx.func.display());
            }
        }
        return None;
    }
    module.clear_context(&mut ctx);
    if let Err(e) = module.finalize_definitions() {
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!("native: finalize failed: {e:?}");
        }
        return None;
    }
    let code = module.get_finalized_function(func_id);
    let f: NativeFn = unsafe { std::mem::transmute(code) };
    if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
        eprintln!("native: compiled {} -> {:p}", proto.name, code);
    }
    Some((f, module))
}

impl<'a, 'b, 'c> Emit<'a, 'b, 'c> {
    fn slot(&mut self, i: usize) -> CValue {
        self.b
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.slots_base, (i * 8) as i32)
    }

    fn set_slot(&mut self, i: usize, v: CValue) {
        self.b
            .ins()
            .store(MemFlagsData::trusted(), v, self.slots_base, (i * 8) as i32);
    }

    fn push(&mut self, v: CValue) {
        let sp = self.b.use_var(self.sp);
        let off = self.b.ins().ishl_imm(sp, 3);
        let addr = self.b.ins().iadd(self.temp_base, off);
        self.b.ins().store(MemFlagsData::trusted(), v, addr, 0);
        let sp1 = self.b.ins().iadd_imm(sp, 1);
        self.b.def_var(self.sp, sp1);
    }

    fn pop(&mut self) -> CValue {
        let sp = self.b.use_var(self.sp);
        let sp1 = self.b.ins().iadd_imm(sp, -1);
        self.b.def_var(self.sp, sp1);
        let off = self.b.ins().ishl_imm(sp1, 3);
        let addr = self.b.ins().iadd(self.temp_base, off);
        self.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0)
    }

    fn guard(&mut self, cond: CValue) {
        let cont = self.b.create_block();
        self.b.ins().brif(cond, self.fallback, &[], cont, &[]);
        self.b.switch_to_block(cont);
        self.b.seal_block(cont);
    }

    fn guard_err(&mut self, v: CValue) {
        let is_err = self.b.ins().icmp_imm(IntCC::Equal, v, RT_ERR as i64);
        self.guard(is_err);
    }

    fn call(&mut self, which: FuncId, args: &[CValue]) -> CValue {
        let fref = self.module.declare_func_in_func(which, self.b.func);
        let call = self.b.ins().call(fref, args);
        self.b.inst_results(call)[0]
    }

    fn call_void(&mut self, which: FuncId, args: &[CValue]) {
        let fref = self.module.declare_func_in_func(which, self.b.func);
        self.b.ins().call(fref, args);
    }

    fn drop_if_handle(&mut self, v: CValue) {
        let is_h = self.is_handle(v);
        let call_blk = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(is_h, call_blk, &[], cont, &[]);
        self.b.switch_to_block(call_blk);
        self.call_void(self.helpers.drop, &[v]);
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(cont);
        self.b.seal_block(call_blk);
        self.b.seal_block(cont);
    }

    fn is_double(&mut self, v: CValue) -> CValue {
        let hi = self.b.ins().ushr_imm(v, 48);
        self.b.ins().icmp_imm(IntCC::UnsignedLessThan, hi, 0xFFF1)
    }

    fn is_imm_int(&mut self, v: CValue) -> CValue {
        let masked = self.b.ins().band_imm(v, (BAND | NONINT) as i64);
        self.b.ins().icmp_imm(IntCC::Equal, masked, BAND as i64)
    }

    fn is_handle(&mut self, v: CValue) -> CValue {
        let masked = self.b.ins().band_imm(v, (BAND | NONINT | 7) as i64);
        self.b.ins().icmp_imm(IntCC::Equal, masked, (BAND | NONINT) as i64)
    }

    fn bool_bits(&mut self, cond: CValue) -> CValue {
        let t = self.b.ins().iconst(types::I64, BOOL_TRUE as i64);
        let f = self.b.ins().iconst(types::I64, BOOL_FALSE as i64);
        self.b.ins().select(cond, t, f)
    }

    fn sext47(&mut self, v: CValue) -> CValue {
        let sh = self.b.ins().ishl_imm(v, 17);
        self.b.ins().sshr_imm(sh, 17)
    }

    fn canon_double(&mut self, bits: CValue) -> CValue {
        let is_neg_nan =
            self.b.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, bits, NEG_NAN_MIN as i64);
        let pos = self.b.ins().iconst(types::I64, POS_NAN as i64);
        self.b.ins().select(is_neg_nan, pos, bits)
    }

    fn box_int(&mut self, r: CValue) -> CValue {
        let masked = self.b.ins().band_imm(r, INT_PAYLOAD as i64);
        self.b.ins().bor_imm(masked, BAND as i64)
    }

    fn int_in_range(&mut self, r: CValue) -> CValue {
        let lo = self.b.ins().iconst(types::I64, -(1i64 << 46));
        let hi = self.b.ins().iconst(types::I64, 1i64 << 46);
        let ge = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, r, lo);
        let lt = self.b.ins().icmp(IntCC::SignedLessThan, r, hi);
        self.b.ins().band(ge, lt)
    }

    fn drop_all(&mut self) {
        // H2: parameter slots are borrowed from the caller (never cloned,
        // never written by an eligible function), so they are not dropped.
        for i in self.nparams..self.nlocals {
            let v = self.slot(i);
            self.drop_if_handle(v);
        }
        let sp = self.b.use_var(self.sp);
        let idx = self.b.declare_var(types::I64);
        let zero = self.b.ins().iconst(types::I64, 0);
        self.b.def_var(idx, zero);
        let head = self.b.create_block();
        let body = self.b.create_block();
        let done = self.b.create_block();
        self.b.ins().jump(head, &[]);
        self.b.switch_to_block(head);
        let i = self.b.use_var(idx);
        let more = self.b.ins().icmp(IntCC::SignedLessThan, i, sp);
        self.b.ins().brif(more, body, &[], done, &[]);
        self.b.switch_to_block(body);
        let off = self.b.ins().ishl_imm(i, 3);
        let addr = self.b.ins().iadd(self.temp_base, off);
        let v = self.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
        self.drop_if_handle(v);
        let i1 = self.b.ins().iadd_imm(i, 1);
        self.b.def_var(idx, i1);
        self.b.ins().jump(head, &[]);
        self.b.switch_to_block(done);
        self.b.seal_block(head);
        self.b.seal_block(body);
        self.b.seal_block(done);
    }

    fn loop_tick(&mut self) {
        let c = self.b.use_var(self.loop_var);
        let c1 = self.b.ins().iadd_imm(c, 1);
        self.b.def_var(self.loop_var, c1);
        let over = self.b.ins().icmp(IntCC::UnsignedGreaterThan, c1, self.max_steps);
        self.guard(over);
    }

    fn emit_all(&mut self) {
        let code_len = self.chunk.code.len();
        for i in 0..code_len {
            let ins = self.chunk.code[i];
            self.b.switch_to_block(self.blocks[i]);
            if i < self.dead_until {
                self.b.ins().jump(self.fallback, &[]);
                continue;
            }
            if self.is_main {
                // Record the statement-start ip so a bail-out resumes the
                // VM at the start of the current statement.
                let resume = self.stmt_resume.get(i).copied().unwrap_or(0);
                let r = self.b.ins().iconst(types::I64, resume as i64);
                self.b.ins().store(MemFlagsData::trusted(), r, self.state_ptr, 0);
            }
            let next = if i + 1 < code_len { Some(self.blocks[i + 1]) } else { None };
            self.emit_one(i, ins, next);
        }
    }

    fn jump_next(&mut self, next: Option<Block>) {
        match next {
            Some(b) => {
                self.b.ins().jump(b, &[]);
            }
            None => {
                self.b.ins().jump(self.ret_block, &[]);
            }
        }
    }

    fn emit_one(&mut self, i: usize, ins: Instr, next: Option<Block>) {
        match ins {
            Instr::Const(idx) => {
                let c = self.chunk.consts[idx as usize].clone();
                match c {
                    Const::Int(v) => {
                        if v >= -(1i64 << 46) && v < (1i64 << 46) {
                            let bits = BAND | ((v as u64) & INT_PAYLOAD);
                            let k = self.b.ins().iconst(types::I64, bits as i64);
                            self.push(k);
                        } else {
                            self.b.ins().jump(self.fallback, &[]);
                            return;
                        }
                    }
                    Const::Float(f) => {
                        let mut bits = f.to_bits();
                        if bits >= NEG_NAN_MIN {
                            bits = POS_NAN;
                        }
                        let k = self.b.ins().iconst(types::I64, bits as i64);
                        self.push(k);
                    }
                    Const::Bool(b) => {
                        let k = self.b.ins().iconst(
                            types::I64,
                            if b { BOOL_TRUE } else { BOOL_FALSE } as i64,
                        );
                        self.push(k);
                    }
                    Const::None => {
                        let k = self.b.ins().iconst(types::I64, NONE as i64);
                        self.push(k);
                    }
                    Const::Str(_) => {
                        self.b.ins().jump(self.fallback, &[]);
                        return;
                    }
                }
                self.jump_next(next);
            }
            Instr::Null => {
                let k = self.b.ins().iconst(types::I64, NONE as i64);
                self.push(k);
                self.jump_next(next);
            }
            Instr::LoadLocal(slot) => {
                let v = self.slot(slot as usize);
                let is_uninit = self.b.ins().icmp_imm(IntCC::Equal, v, UNINIT as i64);
                self.guard(is_uninit);
                let c = self.call(self.helpers.clone, &[v]);
                self.push(c);
                self.jump_next(next);
            }
            Instr::StoreLocal(slot) => {
                let v = self.pop();
                let old = self.slot(slot as usize);
                self.drop_if_handle(old);
                self.set_slot(slot as usize, v);
                self.jump_next(next);
            }
            Instr::Pop => {
                let v = self.pop();
                self.drop_if_handle(v);
                self.jump_next(next);
            }
            Instr::MakeList(n) => {
                let sp = self.b.use_var(self.sp);
                let new_sp = self.b.ins().iadd_imm(sp, -(n as i64));
                self.b.def_var(self.sp, new_sp);
                let off = self.b.ins().ishl_imm(new_sp, 3);
                let ptr = self.b.ins().iadd(self.temp_base, off);
                let nk = self.b.ins().iconst(types::I64, n as i64);
                let r = self.call(self.helpers.make_list, &[ptr, nk]);
                self.guard_err(r);
                self.push(r);
                self.jump_next(next);
            }
            Instr::Add => self.emit_binop_instr(0, next),
            Instr::Sub => self.emit_binop_instr(1, next),
            Instr::Mul => self.emit_binop_instr(2, next),
            Instr::Div => self.emit_binop_instr(3, next),
            Instr::FloorDiv => self.emit_binop_instr(4, next),
            Instr::Mod => self.emit_binop_instr(5, next),
            Instr::Eq => self.emit_binop_instr(6, next),
            Instr::Ne => self.emit_binop_instr(7, next),
            Instr::Lt => self.emit_binop_instr(8, next),
            Instr::Le => self.emit_binop_instr(9, next),
            Instr::Gt => self.emit_binop_instr(10, next),
            Instr::Ge => self.emit_binop_instr(11, next),
            Instr::Neg => {
                let a = self.pop();
                let is_d = self.is_double(a);
                let is_i = self.is_imm_int(a);
                let fast = self.b.ins().bor(is_d, is_i);
                let fast_blk = self.b.create_block();
                let slow_blk = self.b.create_block();
                let merge = self.b.create_block();
                self.b.ins().brif(fast, fast_blk, &[], slow_blk, &[]);
                self.b.switch_to_block(fast_blk);
                self.b.seal_block(fast_blk);
                let d_blk = self.b.create_block();
                let i_blk = self.b.create_block();
                self.b.ins().brif(is_d, d_blk, &[], i_blk, &[]);
                self.b.switch_to_block(d_blk);
                self.b.seal_block(d_blk);
                let f = self.b.ins().bitcast(types::F64, bitcast_flags(), a);
                let r = self.b.ins().fneg(f);
                let rb = self.b.ins().bitcast(types::I64, bitcast_flags(), r);
                let cb = self.canon_double(rb);
                self.b.ins().jump(merge, &[cb.into()]);
                self.b.switch_to_block(i_blk);
                self.b.seal_block(i_blk);
                let iv = self.sext47(a);
                let r = self.b.ins().ineg(iv);
                let in_range = self.int_in_range(r);
                let ok = self.b.create_block();
                self.b.ins().brif(in_range, ok, &[], slow_blk, &[]);
                self.b.switch_to_block(ok);
                self.b.seal_block(ok);
                let b = self.box_int(r);
                self.b.ins().jump(merge, &[b.into()]);
                self.b.switch_to_block(slow_blk);
                self.b.seal_block(slow_blk);
                let opk = self.b.ins().iconst(types::I64, 0);
                let s = self.call(self.helpers.unary, &[opk, a]);
                self.b.ins().jump(merge, &[s.into()]);
                self.b.switch_to_block(merge);
                let res = self.b.append_block_param(merge, types::I64);
                self.b.seal_block(merge);
                self.guard_err(res);
                self.drop_if_handle(a);
                self.push(res);
                self.jump_next(next);
            }
            Instr::Not => {
                let a = self.pop();
                let is_t = self.b.ins().icmp_imm(IntCC::Equal, a, BOOL_TRUE as i64);
                let is_f = self.b.ins().icmp_imm(IntCC::Equal, a, BOOL_FALSE as i64);
                let is_b = self.b.ins().bor(is_t, is_f);
                let not_b = self.b.ins().icmp_imm(IntCC::Equal, is_b, 0);
                self.guard(not_b);
                let flipped = self.b.ins().bxor_imm(a, 1);
                self.push(flipped);
                self.jump_next(next);
            }
            Instr::Jump(t) => {
                if (t as usize) <= i {
                    self.loop_tick();
                }
                self.b.ins().jump(self.blocks[t as usize], &[]);
            }
            Instr::JumpIfFalsePop(t) => {
                let v = self.pop();
                let is_t = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_TRUE as i64);
                let is_f = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_FALSE as i64);
                let is_b = self.b.ins().bor(is_t, is_f);
                let not_b = self.b.ins().icmp_imm(IntCC::Equal, is_b, 0);
                self.guard(not_b);
                let nxt = self.next_block(next);
                self.b.ins().brif(is_t, nxt, &[], self.blocks[t as usize], &[]);
            }
            Instr::JumpIfTruePop(t) => {
                let v = self.pop();
                let is_t = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_TRUE as i64);
                let is_f = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_FALSE as i64);
                let is_b = self.b.ins().bor(is_t, is_f);
                let not_b = self.b.ins().icmp_imm(IntCC::Equal, is_b, 0);
                self.guard(not_b);
                let nxt = self.next_block(next);
                self.b.ins().brif(is_t, self.blocks[t as usize], &[], nxt, &[]);
            }
            Instr::CmpLocalJump { op, a, b, target, .. } => {
                if op == 0 && array_helpers_enabled() {
                    if let Some((xs, out, idx, n, exit)) = self.relu_array_pattern(i) {
                        if self.emit_relu_array(i, xs, out, idx, n, exit) {
                            return;
                        }
                    }
                    if let Some(ew) = self.elementwise_array_pattern(i) {
                        if self.emit_elementwise_array(i, &ew) {
                            return;
                        }
                    }
                    if let Some((aslot, bslot, n, r, result, exit)) = self.matmul_array_pattern(i) {
                        if self.emit_matmul_array(i, aslot, bslot, n, r, result, exit) {
                            return;
                        }
                    }
                    if let Some((xs, n, out, idx, exit)) = self.softmax_array_pattern(i) {
                        if self.emit_softmax_array(i, xs, n, out, idx, exit) {
                            return;
                        }
                    }
                }
                // N1: typed counted-loop lowering (induction variable in a
                // register, raw pointer element access, bounds discharged
                // once at loop entry). Anything outside the typed fragment
                // falls through to the generic boxed loop below.
                if self.try_lower_counted_loop(i, target as usize) {
                    return;
                }
                let binop = match op {
                    0 => 8u8,
                    1 => 10,
                    2 => 9,
                    _ => 11,
                };
                let va = self.slot(a as usize);
                let vb = self.slot(b as usize);
                let nxt = self.next_block(next);
                self.emit_cmp_jump(binop, va, vb, self.blocks[target as usize], nxt);
            }
            Instr::IncLocal { slot, .. } => {
                self.emit_inc(slot as usize);
                self.jump_next(next);
            }
            Instr::IncLocalJump { slot, target, .. } => {
                self.emit_inc(slot as usize);
                if (target as usize) <= i {
                    self.loop_tick();
                }
                self.b.ins().jump(self.blocks[target as usize], &[]);
            }
            Instr::OpLocal { op, slot, .. } => {
                let slot = slot as usize;
                let lhs = self.slot(slot);
                let binop = match op {
                    0 | 3 => 0u8,
                    1 | 4 => 1,
                    _ => 2,
                };
                let res = if (3..=5).contains(&op) {
                    let b = self.pop();
                    let a = self.pop();
                    let prod = self.emit_double_binop(2, a, b);
                    self.drop_if_handle(a);
                    self.drop_if_handle(b);
                    self.guard_err(prod);
                    let r = self.emit_double_binop(binop, lhs, prod);
                    self.drop_if_handle(prod);
                    self.guard_err(r);
                    r
                } else {
                    let rhs = self.pop();
                    let r = self.emit_double_binop(binop, lhs, rhs);
                    self.drop_if_handle(rhs);
                    self.guard_err(r);
                    r
                };
                let old = self.slot(slot);
                self.drop_if_handle(old);
                self.set_slot(slot, res);
                self.jump_next(next);
            }
            Instr::GetIndex => {
                let ix = self.pop();
                let o = self.pop();
                let elide = self.bounds_elided_at(i);
                let r = self.emit_index_fast(o, ix, elide);
                self.drop_if_handle(o);
                self.drop_if_handle(ix);
                self.push(r);
                self.jump_next(next);
            }
            Instr::AssertList => {
                // G1: list comprehensions compile to AssertList; the native
                // path checks the list handle (tag 1) and bails to the VM
                // for anything else (the VM raises the exact error).
                let v = self.pop();
                let is_h = self.is_handle(v);
                let not_h = self.b.ins().icmp_imm(IntCC::Equal, is_h, 0);
                self.guard(not_h);
                let cell_ptr = self.b.ins().band_imm(v, INT_PAYLOAD as i64);
                let tag = self.b.ins().load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
                let is_list = self.b.ins().icmp_imm(IntCC::Equal, tag, 1);
                let not_list = self.b.ins().icmp_imm(IntCC::Equal, is_list, 0);
                self.guard(not_list);
                self.push(v);
                self.jump_next(next);
            }
            Instr::AssertInt => {
                let v = self.pop();
                let is_i = self.is_imm_int(v);
                let is_t = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_TRUE as i64);
                let is_f = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_FALSE as i64);
                let is_b = self.b.ins().bor(is_t, is_f);
                let ok = self.b.ins().bor(is_i, is_b);
                let not_ok = self.b.ins().icmp_imm(IntCC::Equal, ok, 0);
                self.guard(not_ok);
                self.push(v);
                self.jump_next(next);
            }
            Instr::BoolCheck(_) => {
                let v = self.pop();
                let is_t = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_TRUE as i64);
                let is_f = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_FALSE as i64);
                let is_b = self.b.ins().bor(is_t, is_f);
                let not_b = self.b.ins().icmp_imm(IntCC::Equal, is_b, 0);
                self.guard(not_b);
                self.push(v);
                self.jump_next(next);
            }
            Instr::GetIndexLL { obj, idx, .. } => {
                let o = self.slot(obj as usize);
                let ix = self.slot(idx as usize);
                let elide = self.bounds_elided_at(i);
                let r = self.emit_index_fast(o, ix, elide);
                self.push(r);
                self.jump_next(next);
            }
            Instr::GetIndexSL { idx, .. } => {
                let o = self.pop();
                let ix = self.slot(idx as usize);
                let elide = self.bounds_elided_at(i);
                let r = self.emit_index_fast(o, ix, elide);
                self.drop_if_handle(o);
                self.push(r);
                self.jump_next(next);
            }
            Instr::SetIndexLL { obj, idx, .. } => {
                let v = self.pop();
                let o = self.slot(obj as usize);
                let ix = self.slot(idx as usize);
                let r = self.call(self.helpers.index_assign, &[o, ix, v]);
                self.guard_err(r);
                self.jump_next(next);
            }
            Instr::AxpyStep { acc, a, ia, b, ib, sp } => {
                // I1b: when the same-compile overflow discharge proved
                // |acc0| + trip * max|g| <= i64::MAX for this loop, the
                // reassociated integer sum is exact, so run the whole loop
                // in the vectorized integer helper. The helper bails on
                // non-int elements (leaving no writes), and the scalar path
                // below still handles doubles.
                if array_helpers_enabled() && self.overflow_elided_at(i) {
                    if let Some(exit) = self.axpy_vec_pattern(i, ia, ib) {
                        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
                            eprintln!(
                                "native: int axpy vectorized loop at {} (overflow discharged)",
                                i
                            );
                        }
                        let accv = self.slot(acc as usize);
                        let ao = self.slot(a as usize);
                        let aiv = self.slot(ia as usize);
                        let bo = self.slot(b as usize);
                        let biv = self.slot(ib as usize);
                        let nv = self.slot(self.axpy_vec_bound(i).unwrap_or(0) as usize);
                        let r = self.call(
                            self.helpers.axpy_loop_int,
                            &[accv, ao, aiv, bo, biv, nv, self.vec_out],
                        );
                        let ok = self.b.ins().icmp_imm(IntCC::Equal, r, 0);
                        let ok_blk = self.b.create_block();
                        let cont_blk = self.b.create_block();
                        self.b.ins().brif(ok, ok_blk, &[], cont_blk, &[]);
                        self.b.switch_to_block(ok_blk);
                        self.b.seal_block(ok_blk);
                        let new_acc = self.b.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            self.vec_out,
                            0,
                        );
                        let new_i = self.b.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            self.vec_out,
                            8,
                        );
                        self.set_slot(acc as usize, new_acc);
                        self.set_slot(ia as usize, new_i);
                        self.jump_next(Some(self.blocks[exit]));
                        self.b.switch_to_block(cont_blk);
                        self.b.seal_block(cont_blk);
                    }
                }
                // C2: when HELIX_SIMD_REASSOC is set and the loop is the
                // counted axpy pattern (AxpyStep followed by IncLocalJump on
                // the same index, whose header is CmpLocalJump Lt i, n ->
                // exit), run the whole loop in the vectorized helper and
                // jump to the exit block. The helper's sum is reassociated
                // (four accumulators), so this path is opt-in and labeled
                // tolerance-only; the default path stays scalar and exact.
                if self.simd {
                    if let Some(exit) = self.axpy_vec_pattern(i, ia, ib) {
                        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
                            eprintln!("native: axpy vectorized loop at {}", i);
                        }
                        let accv = self.slot(acc as usize);
                        let ao = self.slot(a as usize);
                        let aiv = self.slot(ia as usize);
                        let bo = self.slot(b as usize);
                        let biv = self.slot(ib as usize);
                        let nv = self.slot(self.axpy_vec_bound(i).unwrap_or(0) as usize);
                        let r = self.call(
                            self.helpers.axpy_loop,
                            &[accv, ao, aiv, bo, biv, nv, self.vec_out],
                        );
                        let ok = self.b.ins().icmp_imm(IntCC::Equal, r, 0);
                        let ok_blk = self.b.create_block();
                        let fb_blk = self.b.create_block();
                        self.b.ins().brif(ok, ok_blk, &[], fb_blk, &[]);
                        self.b.switch_to_block(fb_blk);
                        self.b.seal_block(fb_blk);
                        self.b.ins().jump(self.fallback, &[]);
                        self.b.switch_to_block(ok_blk);
                        self.b.seal_block(ok_blk);
                        let new_acc = self.b.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            self.vec_out,
                            0,
                        );
                        let new_i = self.b.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            self.vec_out,
                            8,
                        );
                        self.set_slot(acc as usize, new_acc);
                        self.set_slot(ia as usize, new_i);
                        self.jump_next(Some(self.blocks[exit]));
                        return;
                    }
                }
                let ao = self.slot(a as usize);
                let ai = self.slot(ia as usize);
                let elide_a = self.fused_bounds_elided(sp as usize + 2);
                let va = self.emit_index_fast(ao, ai, elide_a);
                let bo = self.slot(b as usize);
                let bi = self.slot(ib as usize);
                let elide_b = self.fused_bounds_elided(sp as usize + 5);
                let vb = self.emit_index_fast(bo, bi, elide_b);
                let da = self.is_double(va);
                let db = self.is_double(vb);
                let both_d = self.b.ins().band(da, db);
                let accv = self.slot(acc as usize);
                let ia_ = self.is_imm_int(va);
                let ib_ = self.is_imm_int(vb);
                let iacc = self.is_imm_int(accv);
                let both_i0 = self.b.ins().band(ia_, ib_);
                let both_i = self.b.ins().band(both_i0, iacc);
                let fast = self.b.ins().bor(both_d, both_i);
                let not_fast = self.b.ins().icmp_imm(IntCC::Equal, fast, 0);
                let fb_blk = self.b.create_block();
                let fast_blk = self.b.create_block();
                self.b.ins().brif(not_fast, fb_blk, &[], fast_blk, &[]);
                self.b.switch_to_block(fb_blk);
                self.b.seal_block(fb_blk);
                self.drop_if_handle(va);
                self.drop_if_handle(vb);
                self.b.ins().jump(self.fallback, &[]);
                self.b.switch_to_block(fast_blk);
                self.b.seal_block(fast_blk);
                let d_blk = self.b.create_block();
                let i_blk = self.b.create_block();
                let merge = self.b.create_block();
                self.b.ins().brif(both_d, d_blk, &[], i_blk, &[]);
                // Double path.
                self.b.switch_to_block(d_blk);
                self.b.seal_block(d_blk);
                let fa = self.b.ins().bitcast(types::F64, bitcast_flags(), va);
                let fb = self.b.ins().bitcast(types::F64, bitcast_flags(), vb);
                let prod = self.b.ins().fmul(fa, fb);
                let is_d = self.is_double(accv);
                let not_d = self.b.ins().icmp_imm(IntCC::Equal, is_d, 0);
                self.guard(not_d);
                let facc = self.b.ins().bitcast(types::F64, bitcast_flags(), accv);
                let sum = self.b.ins().fadd(facc, prod);
                let rb = self.b.ins().bitcast(types::I64, bitcast_flags(), sum);
                let cb = self.canon_double(rb);
                self.b.ins().jump(merge, &[cb.into()]);
                // Integer path: checked multiply and add; overflow or a
                // result outside the imm-int range bails to the VM, which
                // boxes large ints or raises the exact overflow error.
                self.b.switch_to_block(i_blk);
                self.b.seal_block(i_blk);
                let xa = self.sext47(va);
                let xb = self.sext47(vb);
                let (iprod, ov1) = self.b.ins().smul_overflow(xa, xb);
                let xacc = self.sext47(accv);
                let (isum, ov2) = self.b.ins().sadd_overflow(xacc, iprod);
                let in_range = self.int_in_range(isum);
                let no_ov1 = self.b.ins().icmp_imm(IntCC::Equal, ov1, 0);
                let no_ov2 = self.b.ins().icmp_imm(IntCC::Equal, ov2, 0);
                let no_ov = self.b.ins().band(no_ov1, no_ov2);
                let okc = self.b.ins().band(in_range, no_ov);
                let ok_blk = self.b.create_block();
                self.b.ins().brif(okc, ok_blk, &[], self.fallback, &[]);
                self.b.switch_to_block(ok_blk);
                self.b.seal_block(ok_blk);
                let boxed = self.box_int(isum);
                self.b.ins().jump(merge, &[boxed.into()]);
                self.b.switch_to_block(merge);
                let new_acc = self.b.append_block_param(merge, types::I64);
                self.b.seal_block(merge);
                self.set_slot(acc as usize, new_acc);
                self.jump_next(next);
            }
            Instr::MatmulStep { acc, a, ia, ib, b, ib2, ic, sp } => {
                let ao = self.slot(a as usize);
                let ai = self.slot(ia as usize);
                let elide_a = self.fused_bounds_elided(sp as usize + 3);
                let va = self.emit_index_fast(ao, ai, elide_a);
                let ibv = self.slot(ib as usize);
                let elide_a2 = self.fused_bounds_elided(sp as usize + 5);
                let va2 = self.emit_index_fast(va, ibv, elide_a2);
                self.drop_if_handle(va);
                let bo = self.slot(b as usize);
                let bi = self.slot(ib2 as usize);
                let elide_b = self.fused_bounds_elided(sp as usize + 8);
                let vb = self.emit_index_fast(bo, bi, elide_b);
                let icv = self.slot(ic as usize);
                let elide_b2 = self.fused_bounds_elided(sp as usize + 10);
                let vb2 = self.emit_index_fast(vb, icv, elide_b2);
                self.drop_if_handle(vb);
                let da = self.is_double(va2);
                let db = self.is_double(vb2);
                let both_d = self.b.ins().band(da, db);
                let not_both = self.b.ins().icmp_imm(IntCC::Equal, both_d, 0);
                let fb_blk = self.b.create_block();
                let fast_blk = self.b.create_block();
                self.b.ins().brif(not_both, fb_blk, &[], fast_blk, &[]);
                self.b.switch_to_block(fb_blk);
                self.b.seal_block(fb_blk);
                self.drop_if_handle(va2);
                self.drop_if_handle(vb2);
                self.b.ins().jump(self.fallback, &[]);
                self.b.switch_to_block(fast_blk);
                self.b.seal_block(fast_blk);
                let fa = self.b.ins().bitcast(types::F64, bitcast_flags(), va2);
                let fb = self.b.ins().bitcast(types::F64, bitcast_flags(), vb2);
                let prod = self.b.ins().fmul(fa, fb);
                let accv = self.slot(acc as usize);
                let is_d = self.is_double(accv);
                let not_d = self.b.ins().icmp_imm(IntCC::Equal, is_d, 0);
                self.guard(not_d);
                let facc = self.b.ins().bitcast(types::F64, bitcast_flags(), accv);
                let sum = self.b.ins().fadd(facc, prod);
                let rb = self.b.ins().bitcast(types::I64, bitcast_flags(), sum);
                let cb = self.canon_double(rb);
                self.set_slot(acc as usize, cb);
                self.jump_next(next);
            }
            Instr::CallBuiltin(id, argc) => {
                let sp = self.b.use_var(self.sp);
                let new_sp = self.b.ins().iadd_imm(sp, -(argc as i64));
                self.b.def_var(self.sp, new_sp);
                let off = self.b.ins().ishl_imm(new_sp, 3);
                let ptr = self.b.ins().iadd(self.temp_base, off);
                let idk = self.b.ins().iconst(types::I64, id as i64);
                let nk = self.b.ins().iconst(types::I64, argc as i64);
                let r = self.call(self.helpers.builtin, &[idk, ptr, nk, self.sink_ptr]);
                self.guard_err(r);
                self.push(r);
                self.jump_next(next);
            }
            Instr::Call(name_idx, argc) => {
                let target = match self.callees.get(&name_idx) {
                    Some(CalleeTarget::SelfFn) => self.self_func,
                    Some(CalleeTarget::Imported(fid)) => *fid,
                    _ => {
                        self.b.ins().jump(self.fallback, &[]);
                        return;
                    }
                };
                // Depth guard: a call that would exceed the VM's call-depth
                // limit bails out before the arguments are popped, so the
                // fallback path still owns and drops them; the VM then raises
                // the exact recursion error.
                let d = self.b.ins().load(types::I64, MemFlagsData::trusted(), self.ctx_ptr, 0);
                let d1 = self.b.ins().iadd_imm(d, 1);
                let maxd = self.b.ins().load(types::I64, MemFlagsData::trusted(), self.ctx_ptr, 8);
                let over = self.b.ins().icmp(IntCC::UnsignedGreaterThan, d1, maxd);
                self.guard(over);
                self.b.ins().store(MemFlagsData::trusted(), d1, self.ctx_ptr, 0);
                // H2: pop the arguments into registers (a0..a7) and pass them
                // raw; the callee borrows them, the caller still owns them.
                let sp = self.b.use_var(self.sp);
                let new_sp = self.b.ins().iadd_imm(sp, -(argc as i64));
                self.b.def_var(self.sp, new_sp);
                let off = self.b.ins().ishl_imm(new_sp, 3);
                let base = self.b.ins().iadd(self.temp_base, off);
                let zero = self.b.ins().iconst(types::I64, 0);
                let mut regs: [CValue; 8] = [zero; 8];
                for (i, reg) in regs.iter_mut().enumerate() {
                    if i < argc as usize {
                        *reg = self.b.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            base,
                            (i * 8) as i32,
                        );
                    }
                }
                let rc = self.call(
                    target,
                    &[
                        self.ctx_ptr,
                        regs[0],
                        regs[1],
                        regs[2],
                        regs[3],
                        regs[4],
                        regs[5],
                        regs[6],
                        regs[7],
                    ],
                );
                let d2 = self.b.ins().load(types::I64, MemFlagsData::trusted(), self.ctx_ptr, 0);
                let d3 = self.b.ins().iadd_imm(d2, -1);
                self.b.ins().store(MemFlagsData::trusted(), d3, self.ctx_ptr, 0);
                // The callee borrowed the arguments; the caller still owns them.
                for reg in regs.iter().take(argc as usize) {
                    self.drop_if_handle(*reg);
                }
                let bad = self.b.ins().icmp_imm(IntCC::Equal, rc, FALLBACK as i64);
                self.guard(bad);
                self.push(rc);
                self.jump_next(next);
            }
            Instr::LoadName(idx) => {
                if !self.is_main {
                    self.b.ins().jump(self.fallback, &[]);
                    return;
                }
                let slot = self.globals[&idx];
                let v = self.b.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.globals_ptr,
                    (slot * 8) as i32,
                );
                let is_uninit = self.b.ins().icmp_imm(IntCC::Equal, v, UNINIT as i64);
                self.guard(is_uninit);
                let c = self.call(self.helpers.clone, &[v]);
                self.push(c);
                self.jump_next(next);
            }
            Instr::StoreName(idx) => {
                if !self.is_main {
                    self.b.ins().jump(self.fallback, &[]);
                    return;
                }
                let slot = self.globals[&idx];
                let v = self.pop();
                let old = self.b.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.globals_ptr,
                    (slot * 8) as i32,
                );
                self.drop_if_handle(old);
                self.b.ins().store(
                    MemFlagsData::trusted(),
                    v,
                    self.globals_ptr,
                    (slot * 8) as i32,
                );
                self.jump_next(next);
            }
            Instr::MakeFunc(_) => {
                if self.is_main {
                    // The VM replays MakeFunc up to the resume ip on a
                    // fallback; on the native path functions are resolved
                    // statically.
                    self.jump_next(next);
                } else {
                    self.b.ins().jump(self.fallback, &[]);
                }
            }
            Instr::SetIndex => {
                if !self.is_main {
                    self.b.ins().jump(self.fallback, &[]);
                    return;
                }
                let ix = self.pop();
                let o = self.pop();
                let v = self.pop();
                let r = self.call(self.helpers.index_assign, &[o, ix, v]);
                self.guard_err(r);
                self.drop_if_handle(o);
                self.drop_if_handle(ix);
                self.jump_next(next);
            }
            Instr::JumpIfFalseOrPop(t) => {
                if !self.is_main {
                    self.b.ins().jump(self.fallback, &[]);
                    return;
                }
                let sp = self.b.use_var(self.sp);
                let sp1 = self.b.ins().iadd_imm(sp, -1);
                let off = self.b.ins().ishl_imm(sp1, 3);
                let addr = self.b.ins().iadd(self.temp_base, off);
                let v = self.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
                let is_t = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_TRUE as i64);
                let is_f = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_FALSE as i64);
                let is_b = self.b.ins().bor(is_t, is_f);
                let not_b = self.b.ins().icmp_imm(IntCC::Equal, is_b, 0);
                self.guard(not_b);
                let pop_blk = self.b.create_block();
                let nxt = self.next_block(next);
                self.b.ins().brif(is_f, self.blocks[t as usize], &[], pop_blk, &[]);
                self.b.switch_to_block(pop_blk);
                self.b.seal_block(pop_blk);
                self.b.def_var(self.sp, sp1);
                self.b.ins().jump(nxt, &[]);
            }
            Instr::JumpIfTrueOrPop(t) => {
                if !self.is_main {
                    self.b.ins().jump(self.fallback, &[]);
                    return;
                }
                let sp = self.b.use_var(self.sp);
                let sp1 = self.b.ins().iadd_imm(sp, -1);
                let off = self.b.ins().ishl_imm(sp1, 3);
                let addr = self.b.ins().iadd(self.temp_base, off);
                let v = self.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
                let is_t = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_TRUE as i64);
                let is_f = self.b.ins().icmp_imm(IntCC::Equal, v, BOOL_FALSE as i64);
                let is_b = self.b.ins().bor(is_t, is_f);
                let not_b = self.b.ins().icmp_imm(IntCC::Equal, is_b, 0);
                self.guard(not_b);
                let pop_blk = self.b.create_block();
                let nxt = self.next_block(next);
                self.b.ins().brif(is_t, self.blocks[t as usize], &[], pop_blk, &[]);
                self.b.switch_to_block(pop_blk);
                self.b.seal_block(pop_blk);
                self.b.def_var(self.sp, sp1);
                self.b.ins().jump(nxt, &[]);
            }
            Instr::FailName(_) | Instr::FailType(_) => {
                self.b.ins().jump(self.fallback, &[]);
            }
            Instr::Ret => {
                self.b.ins().jump(self.ret_block, &[]);
            }
            _ => {
                self.b.ins().jump(self.fallback, &[]);
            }
        }
    }

    fn next_block(&mut self, next: Option<Block>) -> Block {
        match next {
            Some(b) => b,
            None => self.ret_block,
        }
    }

    fn emit_binop_instr(&mut self, op: u8, next: Option<Block>) {
        let b = self.pop();
        let a = self.pop();
        let r = self.emit_binop(op, a, b);
        self.drop_if_handle(a);
        self.drop_if_handle(b);
        self.guard_err(r);
        self.push(r);
        self.jump_next(next);
    }

    fn emit_inc(&mut self, slot: usize) {
        let v = self.slot(slot);
        let is_d = self.is_double(v);
        let is_i = self.is_imm_int(v);
        let fast = self.b.ins().bor(is_d, is_i);
        let not_fast = self.b.ins().icmp_imm(IntCC::Equal, fast, 0);
        self.guard(not_fast);
        let d_blk = self.b.create_block();
        let i_blk = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(is_d, d_blk, &[], i_blk, &[]);
        self.b.switch_to_block(d_blk);
        self.b.seal_block(d_blk);
        let f = self.b.ins().bitcast(types::F64, bitcast_flags(), v);
        let one = self.b.ins().f64const(1.0);
        let r = self.b.ins().fadd(f, one);
        let rb = self.b.ins().bitcast(types::I64, bitcast_flags(), r);
        let cb = self.canon_double(rb);
        self.b.ins().jump(merge, &[cb.into()]);
        self.b.switch_to_block(i_blk);
        self.b.seal_block(i_blk);
        let iv = self.sext47(v);
        let r = self.b.ins().iadd_imm(iv, 1);
        let in_range = self.int_in_range(r);
        let ok = self.b.create_block();
        self.b.ins().brif(in_range, ok, &[], self.fallback, &[]);
        self.b.switch_to_block(ok);
        self.b.seal_block(ok);
        let b = self.box_int(r);
        self.b.ins().jump(merge, &[b.into()]);
        self.b.switch_to_block(merge);
        let res = self.b.append_block_param(merge, types::I64);
        self.b.seal_block(merge);
        self.set_slot(slot, res);
    }

    /// Inlined list-index fast path: obj must be a list handle and idx an
    /// int-like in bounds; anything else bails out to the VM. Returns an
    /// owned element (cloned if it is a handle).
    /// I1b: true when the instruction's span is a counted integer
    /// reduction loop whose reassociated sum the same-compile discharge
    /// proved overflow-free.
    fn overflow_elided_at(&self, i: usize) -> bool {
        self.chunk
            .spans
            .get(i)
            .is_some_and(|s| self.overflow_elided.contains(s))
    }

    /// K2: true when the instruction's span is a counted elementwise loop
    /// whose output list the freshness analysis proved to be a fresh,
    /// unshared local list.
    fn list_ew_elided_at(&self, i: usize) -> bool {
        self.chunk
            .spans
            .get(i)
            .is_some_and(|s| self.list_ew_elided.contains(s))
    }

    fn bounds_elided_at(&self, i: usize) -> bool {
        self.chunk
            .spans
            .get(i)
            .is_some_and(|s| self.bounds_elided.contains(s))
    }

    fn fused_bounds_elided(&self, sp: usize) -> bool {
        self.chunk
            .fused_spans
            .get(sp)
            .is_some_and(|s| self.bounds_elided.contains(s))
    }

    /// D5: match the relu loop at instruction `i` (the loop header):
    /// `CmpLocalJump Lt i, n -> exit` followed by the if/else
    /// `out[i] = if xs[i] > 0.0 { xs[i] } else { 0.0 }` body, `IncLocal i`,
    /// `Jump header`. Returns `(xs, out, i, n, exit)`.
    fn relu_array_pattern(&self, i: usize) -> Option<(u16, u16, u16, u16, usize)> {
        let code = &self.chunk.code;
        let Instr::CmpLocalJump { op: 0, a: idx, b: n, target, .. } = *code.get(i)? else {
            return None;
        };
        let exit = target as usize;
        if exit != i + 13 {
            return None;
        }
        let Instr::GetIndexLL { obj: xs, idx: i1, .. } = *code.get(i + 1)? else {
            return None;
        };
        if i1 != idx {
            return None;
        }
        let Instr::Const(c0) = *code.get(i + 2)? else {
            return None;
        };
        if !matches!(self.chunk.consts.get(c0 as usize), Some(Const::Float(f)) if *f == 0.0) {
            return None;
        }
        if !matches!(code.get(i + 3)?, Instr::Gt) {
            return None;
        }
        if !matches!(code.get(i + 4)?, Instr::BoolCheck(_)) {
            return None;
        }
        let Instr::JumpIfFalsePop(else_pc) = *code.get(i + 5)? else {
            return None;
        };
        if else_pc as usize != i + 9 {
            return None;
        }
        let Instr::GetIndexLL { obj: xs2, idx: i2, .. } = *code.get(i + 6)? else {
            return None;
        };
        if xs2 != xs || i2 != idx {
            return None;
        }
        let Instr::SetIndexLL { obj: out, idx: i3, .. } = *code.get(i + 7)? else {
            return None;
        };
        if i3 != idx {
            return None;
        }
        let Instr::Jump(end_pc) = *code.get(i + 8)? else {
            return None;
        };
        if end_pc as usize != i + 11 {
            return None;
        }
        let Instr::Const(c1) = *code.get(i + 9)? else {
            return None;
        };
        if c1 != c0 {
            return None;
        }
        let Instr::SetIndexLL { obj: out2, idx: i4, .. } = *code.get(i + 10)? else {
            return None;
        };
        if out2 != out || i4 != idx {
            return None;
        }
        let Instr::IncLocal { slot: inc_slot, .. } = *code.get(i + 11)? else {
            return None;
        };
        if inc_slot != idx {
            return None;
        }
        let Instr::Jump(back) = *code.get(i + 12)? else {
            return None;
        };
        if back as usize != i {
            return None;
        }
        Some((xs, out, idx, n, exit))
    }

    /// D5: match the blocked-matmul loop nest at instruction `i` (the r
    /// loop header): `CmpLocalJump Lt r, n -> exit` with the body building
    /// `row = zeros(n)`, the c loop, the k loop with `MatmulStep`, `row[c] =
    /// cell`, `result = result + [row]`, `IncLocalJump r -> header`. Returns
    /// `(A, B, n, r, result, exit)`.
    fn matmul_array_pattern(&self, i: usize) -> Option<(u16, u16, u16, u16, u16, usize)> {
        let code = &self.chunk.code;
        let consts = &self.chunk.consts;
        let Instr::CmpLocalJump { op: 0, a: r, b: n, target, .. } = *code.get(i)? else {
            return None;
        };
        let exit = target as usize;
        if exit != i + 21 {
            return None;
        }
        let Instr::LoadLocal(n2) = *code.get(i + 1)? else {
            return None;
        };
        if n2 != n {
            return None;
        }
        let Instr::CallBuiltin(id, 1) = *code.get(i + 2)? else {
            return None;
        };
        if id != BuiltinId::Zeros as u8 {
            return None;
        }
        let Instr::StoreLocal(row) = *code.get(i + 3)? else {
            return None;
        };
        let Instr::Const(c0) = *code.get(i + 4)? else {
            return None;
        };
        if !matches!(consts.get(c0 as usize), Some(Const::Int(0))) {
            return None;
        }
        let Instr::StoreLocal(c) = *code.get(i + 5)? else {
            return None;
        };
        let Instr::CmpLocalJump { op: 0, a: c2, b: n2b, target: cexit, .. } = *code.get(i + 6)?
        else {
            return None;
        };
        if c2 != c || n2b != n || cexit as usize != i + 17 {
            return None;
        }
        let Instr::Const(c1) = *code.get(i + 7)? else {
            return None;
        };
        if !matches!(consts.get(c1 as usize), Some(Const::Float(f)) if *f == 0.0) {
            return None;
        }
        let Instr::StoreLocal(cell) = *code.get(i + 8)? else {
            return None;
        };
        let Instr::Const(c2) = *code.get(i + 9)? else {
            return None;
        };
        if c2 != c0 {
            return None;
        }
        let Instr::StoreLocal(k) = *code.get(i + 10)? else {
            return None;
        };
        let Instr::CmpLocalJump { op: 0, a: k2, b: n3, target: kexit, .. } = *code.get(i + 11)?
        else {
            return None;
        };
        if k2 != k || n3 != n || kexit as usize != i + 14 {
            return None;
        }
        let Instr::MatmulStep { acc, a, ia, ib, b, ib2, ic, .. } = *code.get(i + 12)? else {
            return None;
        };
        if acc != cell || ia != r || ib != k || ib2 != k || ic != c {
            return None;
        }
        let Instr::IncLocalJump { slot: k3, target: kback, .. } = *code.get(i + 13)? else {
            return None;
        };
        if k3 != k || kback as usize != i + 11 {
            return None;
        }
        let Instr::LoadLocal(cell2) = *code.get(i + 14)? else {
            return None;
        };
        if cell2 != cell {
            return None;
        }
        let Instr::SetIndexLL { obj: row2, idx: c3, .. } = *code.get(i + 15)? else {
            return None;
        };
        if row2 != row || c3 != c {
            return None;
        }
        let Instr::IncLocalJump { slot: c4, target: cback, .. } = *code.get(i + 16)? else {
            return None;
        };
        if c4 != c || cback as usize != i + 6 {
            return None;
        }
        let Instr::LoadLocal(row3) = *code.get(i + 17)? else {
            return None;
        };
        if row3 != row {
            return None;
        }
        let Instr::MakeList(1) = *code.get(i + 18)? else {
            return None;
        };
        let Instr::OpLocal { op: 0, slot: result, .. } = *code.get(i + 19)? else {
            return None;
        };
        let Instr::IncLocalJump { slot: r2, target: rback, .. } = *code.get(i + 20)? else {
            return None;
        };
        if r2 != r || rback as usize != i {
            return None;
        }
        Some((a, b, n, r, result, exit))
    }

    /// D5: match the softmax function body at instruction `i` (the max-scan
    /// loop header): max scan, sum-exp loop, normalize loop, `LoadLocal
    /// out; Ret`. Returns `(xs, n, out, exit)`.
    fn softmax_array_pattern(&self, i: usize) -> Option<(u16, u16, u16, u16, usize)> {
        let code = &self.chunk.code;
        let consts = &self.chunk.consts;
        let Instr::CmpLocalJump { op: 0, a: idx, b: n, target, .. } = *code.get(i)? else {
            return None;
        };
        if target as usize != i + 11 {
            return None;
        }
        let Instr::GetIndexLL { obj: xs, idx: i1, .. } = *code.get(i + 1)? else {
            return None;
        };
        if i1 != idx {
            return None;
        }
        let Instr::LoadLocal(m) = *code.get(i + 2)? else {
            return None;
        };
        if !matches!(code.get(i + 3)?, Instr::Gt) {
            return None;
        }
        if !matches!(code.get(i + 4)?, Instr::BoolCheck(_)) {
            return None;
        }
        let Instr::JumpIfFalsePop(else_pc) = *code.get(i + 5)? else {
            return None;
        };
        if else_pc as usize != i + 9 {
            return None;
        }
        let Instr::GetIndexLL { obj: xs2, idx: i2, .. } = *code.get(i + 6)? else {
            return None;
        };
        if xs2 != xs || i2 != idx {
            return None;
        }
        let Instr::StoreLocal(m2) = *code.get(i + 7)? else {
            return None;
        };
        if m2 != m {
            return None;
        }
        let Instr::Jump(end_pc) = *code.get(i + 8)? else {
            return None;
        };
        if end_pc as usize != i + 9 {
            return None;
        }
        let Instr::IncLocal { slot: i3, .. } = *code.get(i + 9)? else {
            return None;
        };
        if i3 != idx {
            return None;
        }
        let Instr::Jump(back) = *code.get(i + 10)? else {
            return None;
        };
        if back as usize != i {
            return None;
        }
        let Instr::Const(c0) = *code.get(i + 11)? else {
            return None;
        };
        if !matches!(consts.get(c0 as usize), Some(Const::Float(f)) if *f == 0.0) {
            return None;
        }
        let Instr::StoreLocal(s) = *code.get(i + 12)? else {
            return None;
        };
        let Instr::Const(c1) = *code.get(i + 13)? else {
            return None;
        };
        if !matches!(consts.get(c1 as usize), Some(Const::Int(0))) {
            return None;
        }
        let Instr::StoreLocal(i4) = *code.get(i + 14)? else {
            return None;
        };
        if i4 != idx {
            return None;
        }
        let Instr::CmpLocalJump { op: 0, a: i5, b: n2, target: exit2, .. } = *code.get(i + 15)?
        else {
            return None;
        };
        if i5 != idx || n2 != n || exit2 as usize != i + 22 {
            return None;
        }
        let Instr::GetIndexLL { obj: xs3, idx: i6, .. } = *code.get(i + 16)? else {
            return None;
        };
        if xs3 != xs || i6 != idx {
            return None;
        }
        let Instr::LoadLocal(m3) = *code.get(i + 17)? else {
            return None;
        };
        if m3 != m {
            return None;
        }
        if !matches!(code.get(i + 18)?, Instr::Sub) {
            return None;
        }
        let Instr::CallBuiltin(id, 1) = *code.get(i + 19)? else {
            return None;
        };
        if id != BuiltinId::Exp as u8 {
            return None;
        }
        let Instr::OpLocal { op: 0, slot: s2, .. } = *code.get(i + 20)? else {
            return None;
        };
        if s2 != s {
            return None;
        }
        let Instr::IncLocalJump { slot: i7, target: back2, .. } = *code.get(i + 21)? else {
            return None;
        };
        if i7 != idx || back2 as usize != i + 15 {
            return None;
        }
        let Instr::LoadLocal(n3) = *code.get(i + 22)? else {
            return None;
        };
        if n3 != n {
            return None;
        }
        let Instr::CallBuiltin(id2, 1) = *code.get(i + 23)? else {
            return None;
        };
        if id2 != BuiltinId::Zeros as u8 {
            return None;
        }
        let Instr::StoreLocal(out) = *code.get(i + 24)? else {
            return None;
        };
        let Instr::Const(c2) = *code.get(i + 25)? else {
            return None;
        };
        if c2 != c1 {
            return None;
        }
        let Instr::StoreLocal(i8) = *code.get(i + 26)? else {
            return None;
        };
        if i8 != idx {
            return None;
        }
        let Instr::CmpLocalJump { op: 0, a: i9, b: n4, target: exit3, .. } = *code.get(i + 27)?
        else {
            return None;
        };
        if i9 != idx || n4 != n || exit3 as usize != i + 36 {
            return None;
        }
        let Instr::GetIndexLL { obj: xs4, idx: i10, .. } = *code.get(i + 28)? else {
            return None;
        };
        if xs4 != xs || i10 != idx {
            return None;
        }
        let Instr::LoadLocal(m4) = *code.get(i + 29)? else {
            return None;
        };
        if m4 != m {
            return None;
        }
        if !matches!(code.get(i + 30)?, Instr::Sub) {
            return None;
        }
        let Instr::CallBuiltin(id3, 1) = *code.get(i + 31)? else {
            return None;
        };
        if id3 != BuiltinId::Exp as u8 {
            return None;
        }
        let Instr::LoadLocal(s3) = *code.get(i + 32)? else {
            return None;
        };
        if s3 != s {
            return None;
        }
        if !matches!(code.get(i + 33)?, Instr::Div) {
            return None;
        }
        let Instr::SetIndexLL { obj: out2, idx: i11, .. } = *code.get(i + 34)? else {
            return None;
        };
        if out2 != out || i11 != idx {
            return None;
        }
        let Instr::IncLocalJump { slot: i12, target: back3, .. } = *code.get(i + 35)? else {
            return None;
        };
        if i12 != idx || back3 as usize != i + 27 {
            return None;
        }
        let Instr::LoadLocal(out3) = *code.get(i + 36)? else {
            return None;
        };
        if out3 != out {
            return None;
        }
        if !matches!(code.get(i + 37)?, Instr::Ret) {
            return None;
        }
        Some((xs, n, out, idx, i + 36))
    }

    /// I1a: match a counted elementwise loop over arrays at instruction `i`
    /// (the loop header): `CmpLocalJump Lt idx, n -> exit`, a straight-line
    /// expression over `a[idx]` reads, scalar locals and constants, ending
    /// in `SetIndexLL out, idx`, then `IncLocalJump idx -> i`. Returns the
    /// helper op and operand slots; anything else (calls, branches, other
    /// index slots, non-float constants) does not match and stays scalar.
    fn elementwise_array_pattern(&self, i: usize) -> Option<EwPattern> {
        let code = &self.chunk.code;
        let Instr::CmpLocalJump { op: 0, a: idx, b: n, target, .. } = *code.get(i)? else {
            return None;
        };
        let exit = target as usize;
        if exit < i + 4 || exit > code.len() {
            return None;
        }
        let Instr::IncLocalJump { slot: inc_slot, target: back, .. } = *code.get(exit - 1)? else {
            return None;
        };
        if inc_slot != idx || back as usize != i {
            return None;
        }
        let Instr::SetIndexLL { obj: out, idx: st_idx, .. } = *code.get(exit - 2)? else {
            return None;
        };
        if st_idx != idx {
            return None;
        }
        let mut stack: Vec<EwExpr> = Vec::new();
        for ins in &code[i + 1..exit - 2] {
            match *ins {
                Instr::GetIndexLL { obj, idx: ix, .. } => {
                    if ix != idx {
                        return None;
                    }
                    stack.push(EwExpr::Read(obj));
                }
                Instr::LoadLocal(slot) => {
                    if slot == idx || slot == n {
                        return None;
                    }
                    stack.push(EwExpr::Scalar(slot));
                }
                Instr::Const(c) => match self.chunk.consts.get(c as usize)? {
                    Const::Float(f) => stack.push(EwExpr::Const(*f)),
                    Const::Int(v) if v.unsigned_abs() <= (1u64 << 53) => {
                        stack.push(EwExpr::Const(*v as f64))
                    }
                    _ => return None,
                },
                Instr::Add | Instr::Sub | Instr::Mul | Instr::Div => {
                    let r = stack.pop()?;
                    let l = stack.pop()?;
                    let op = match *ins {
                        Instr::Add => 0u8,
                        Instr::Sub => 1,
                        Instr::Mul => 2,
                        _ => 3,
                    };
                    stack.push(EwExpr::Bin(op, Box::new(l), Box::new(r)));
                }
                Instr::Neg => {
                    let x = stack.pop()?;
                    stack.push(EwExpr::Neg(Box::new(x)));
                }
                _ => return None,
            }
        }
        if stack.len() != 1 {
            return None;
        }
        let expr = stack.pop()?;
        // Map the expression to (helper op, a slot, b slot, scalar source).
        let mut op = 0u64;
        let mut a = 0u16;
        let mut b = 0u16;
        let mut sc: Option<EwExpr> = None;
        match &expr {
            EwExpr::Read(x) => {
                a = *x;
            }
            EwExpr::Neg(inner) => match inner.as_ref() {
                EwExpr::Read(x) => {
                    op = 1;
                    a = *x;
                }
                _ => return None,
            },
            EwExpr::Bin(bop, l, r) => match (l.as_ref(), r.as_ref()) {
                (EwExpr::Read(x), EwExpr::Read(y)) => {
                    op = 2 + *bop as u64;
                    a = *x;
                    b = *y;
                }
                (EwExpr::Read(x), EwExpr::Scalar(s)) => {
                    op = 6 + *bop as u64;
                    a = *x;
                    sc = Some(EwExpr::Scalar(*s));
                }
                (EwExpr::Read(x), EwExpr::Const(c)) => {
                    op = 6 + *bop as u64;
                    a = *x;
                    sc = Some(EwExpr::Const(*c));
                }
                (EwExpr::Scalar(s), EwExpr::Read(x)) => {
                    op = 10 + *bop as u64;
                    a = *x;
                    sc = Some(EwExpr::Scalar(*s));
                }
                (EwExpr::Const(c), EwExpr::Read(x)) => {
                    op = 10 + *bop as u64;
                    a = *x;
                    sc = Some(EwExpr::Const(*c));
                }
                (EwExpr::Bin(2, ml, mr), EwExpr::Read(y)) if *bop == 0 => {
                    // a[i] * s + b[i]
                    let (x, s) = match (ml.as_ref(), mr.as_ref()) {
                        (EwExpr::Read(x), EwExpr::Scalar(s)) => (*x, EwExpr::Scalar(*s)),
                        (EwExpr::Read(x), EwExpr::Const(c)) => (*x, EwExpr::Const(*c)),
                        (EwExpr::Scalar(s), EwExpr::Read(x)) => (*x, EwExpr::Scalar(*s)),
                        (EwExpr::Const(c), EwExpr::Read(x)) => (*x, EwExpr::Const(*c)),
                        _ => return None,
                    };
                    op = 14;
                    a = x;
                    b = *y;
                    sc = Some(s);
                }
                (EwExpr::Read(x), EwExpr::Bin(2, ml, mr)) if *bop == 0 => {
                    // a[i] + b[i] * s
                    let (y, s) = match (ml.as_ref(), mr.as_ref()) {
                        (EwExpr::Read(y), EwExpr::Scalar(s)) => (*y, EwExpr::Scalar(*s)),
                        (EwExpr::Read(y), EwExpr::Const(c)) => (*y, EwExpr::Const(*c)),
                        (EwExpr::Scalar(s), EwExpr::Read(y)) => (*y, EwExpr::Scalar(*s)),
                        (EwExpr::Const(c), EwExpr::Read(y)) => (*y, EwExpr::Const(*c)),
                        _ => return None,
                    };
                    op = 15;
                    a = *x;
                    b = y;
                    sc = Some(s);
                }
                _ => return None,
            },
            _ => return None,
        }
        let scalar = match sc {
            Some(EwExpr::Scalar(s)) => Some(EwScalar::Scalar(s)),
            Some(EwExpr::Const(c)) => Some(EwScalar::Const(c)),
            _ => None,
        };
        Some(EwPattern { op, a, b, scalar, out, idx, n, exit })
    }

    /// I1a: call the elementwise helper at the loop header; on success set
    /// the loop index slot to the final index and jump to the exit block.
    fn emit_elementwise_array(&mut self, i: usize, ew: &EwPattern) -> bool {
        // K2: the output assignment's span is the plan key. A proven
        // fresh/unshared list output runs the list-capable helper (which
        // also accepts list inputs with a float pre-scan); every other
        // loop keeps the array-only helper and bails to the VM on lists.
        let list_out = self.list_ew_elided_at(ew.exit - 2);
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            if list_out {
                eprintln!(
                    "native: elementwise list loop at {} (op {}, fresh unshared list)",
                    i, ew.op
                );
            } else {
                eprintln!("native: elementwise array loop at {} (op {})", i, ew.op);
            }
        }
        let av = self.slot(ew.a as usize);
        let bv = if ew.b == 0 && !matches!(ew.op, 2..=5 | 14 | 15) {
            av
        } else {
            self.slot(ew.b as usize)
        };
        let sv = match &ew.scalar {
            Some(EwScalar::Scalar(slot)) => self.slot(*slot as usize),
            Some(EwScalar::Const(c)) => self.b.ins().iconst(types::I64, c.to_bits() as i64),
            None => self.b.ins().iconst(types::I64, 0),
        };
        let outv = self.slot(ew.out as usize);
        let iv = self.slot(ew.idx as usize);
        let nv = self.slot(ew.n as usize);
        let opk = self.b.ins().iconst(types::I64, ew.op as i64);
        let helper = if list_out { self.helpers.ew_list } else { self.helpers.ew_array };
        let r = self.call(
            helper,
            &[opk, av, bv, sv, outv, iv, nv, self.vec_out],
        );
        let ok = self.b.ins().icmp_imm(IntCC::Equal, r, 0);
        let ok_blk = self.b.create_block();
        let fb_blk = self.b.create_block();
        self.b.ins().brif(ok, ok_blk, &[], fb_blk, &[]);
        self.b.switch_to_block(fb_blk);
        self.b.seal_block(fb_blk);
        self.b.ins().jump(self.fallback, &[]);
        self.b.switch_to_block(ok_blk);
        self.b.seal_block(ok_blk);
        let new_i = self
            .b
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.vec_out, 0);
        self.set_slot(ew.idx as usize, new_i);
        self.jump_next(Some(self.blocks[ew.exit]));
        true
    }

    /// D5: call the relu helper at the loop header; on success set the loop
    /// index slot to the final index and jump to the exit block.
    fn emit_relu_array(
        &mut self,
        i: usize,
        xs: u16,
        out: u16,
        idx: u16,
        n: u16,
        exit: usize,
    ) -> bool {
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!("native: relu array loop at {}", i);
        }
        let xsv = self.slot(xs as usize);
        let outv = self.slot(out as usize);
        let iv = self.slot(idx as usize);
        let nv = self.slot(n as usize);
        let r = self.call(self.helpers.relu_array, &[xsv, outv, iv, nv, self.vec_out]);
        let ok = self.b.ins().icmp_imm(IntCC::Equal, r, 0);
        let ok_blk = self.b.create_block();
        let fb_blk = self.b.create_block();
        self.b.ins().brif(ok, ok_blk, &[], fb_blk, &[]);
        self.b.switch_to_block(fb_blk);
        self.b.seal_block(fb_blk);
        self.b.ins().jump(self.fallback, &[]);
        self.b.switch_to_block(ok_blk);
        self.b.seal_block(ok_blk);
        let new_i = self
            .b
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.vec_out, 0);
        self.set_slot(idx as usize, new_i);
        self.jump_next(Some(self.blocks[exit]));
        true
    }

    /// D5: call the blocked-matmul helper at the r loop header; on success
    /// store the result list into the result slot, set the loop index slot
    /// to the final index and jump to the exit block.
    fn emit_matmul_array(
        &mut self,
        i: usize,
        aslot: u16,
        bslot: u16,
        n: u16,
        r: u16,
        result: u16,
        exit: usize,
    ) -> bool {
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!("native: blocked matmul array loop at {}", i);
        }
        let av = self.slot(aslot as usize);
        let bv = self.slot(bslot as usize);
        let nv = self.slot(n as usize);
        let rv = self.call(self.helpers.matmul_array, &[av, bv, nv, self.vec_out]);
        let ok = self.b.ins().icmp_imm(IntCC::Equal, rv, 0);
        let ok_blk = self.b.create_block();
        let fb_blk = self.b.create_block();
        self.b.ins().brif(ok, ok_blk, &[], fb_blk, &[]);
        self.b.switch_to_block(fb_blk);
        self.b.seal_block(fb_blk);
        self.b.ins().jump(self.fallback, &[]);
        self.b.switch_to_block(ok_blk);
        self.b.seal_block(ok_blk);
        let res = self
            .b
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.vec_out, 0);
        let new_r = self
            .b
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.vec_out, 8);
        let old = self.slot(result as usize);
        self.drop_if_handle(old);
        self.set_slot(result as usize, res);
        self.set_slot(r as usize, new_r);
        self.jump_next(Some(self.blocks[exit]));
        true
    }

    /// D5: call the softmax helper at the max-scan loop header; on success
    /// store the result array into the out slot, set the loop index slot to
    /// the final index and jump to the exit block.
    fn emit_softmax_array(
        &mut self,
        i: usize,
        xs: u16,
        n: u16,
        out: u16,
        idx: u16,
        exit: usize,
    ) -> bool {
        if std::env::var("HELIX_NATIVE_DEBUG").is_ok() {
            eprintln!("native: softmax array loop at {}", i);
        }
        let xsv = self.slot(xs as usize);
        let nv = self.slot(n as usize);
        let rv = self.call(self.helpers.softmax_array, &[xsv, nv, self.vec_out]);
        let ok = self.b.ins().icmp_imm(IntCC::Equal, rv, 0);
        let ok_blk = self.b.create_block();
        let fb_blk = self.b.create_block();
        self.b.ins().brif(ok, ok_blk, &[], fb_blk, &[]);
        self.b.switch_to_block(fb_blk);
        self.b.seal_block(fb_blk);
        self.b.ins().jump(self.fallback, &[]);
        self.b.switch_to_block(ok_blk);
        self.b.seal_block(ok_blk);
        let res = self
            .b
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.vec_out, 0);
        let new_i = self
            .b
            .ins()
            .load(types::I64, MemFlagsData::trusted(), self.vec_out, 8);
        let old = self.slot(out as usize);
        self.drop_if_handle(old);
        self.set_slot(out as usize, res);
        self.set_slot(idx as usize, new_i);
        self.jump_next(Some(self.blocks[exit]));
        true
    }

    /// C2: match the counted axpy loop at instruction `i`:
    /// `AxpyStep { acc, a, ia, b, ib }` followed by `IncLocalJump { slot: ia,
    /// target: t }` where `chunk.code[t]` is `CmpLocalJump { op: Lt, a: ia,
    /// b: n, target: exit }` and `exit == i + 2`. Returns `exit` when the
    /// pattern matches and `ia == ib`.
    fn axpy_vec_pattern(&self, i: usize, ia: u16, ib: u16) -> Option<usize> {
        if ia != ib {
            return None;
        }
        let code = &self.chunk.code;
        let inc = code.get(i + 1)?;
        let (slot, t) = match inc {
            Instr::IncLocalJump { slot, target, .. } => (*slot, *target as usize),
            _ => return None,
        };
        if slot != ia {
            return None;
        }
        let header = code.get(t)?;
        match header {
            Instr::CmpLocalJump { op, a, b, target, .. } => {
                if *op != 0 || *a != ia {
                    return None;
                }
                let exit = *target as usize;
                if exit != i + 2 {
                    return None;
                }
                let _ = b;
                Some(exit)
            }
            _ => None,
        }
    }

    /// The bound slot `n` of the counted axpy loop at instruction `i`.
    fn axpy_vec_bound(&self, i: usize) -> Option<u16> {
        let code = &self.chunk.code;
        let Instr::IncLocalJump { target, .. } = code.get(i + 1)? else {
            return None;
        };
        match code.get(*target as usize)? {
            Instr::CmpLocalJump { b, .. } => Some(*b),
            _ => None,
        }
    }

    fn emit_index_fast(&mut self, obj: CValue, idx: CValue, elide_bounds: bool) -> CValue {
        let is_h = self.is_handle(obj);
        let not_h = self.b.ins().icmp_imm(IntCC::Equal, is_h, 0);
        self.guard(not_h);
        let cell_ptr = self.b.ins().band_imm(obj, INT_PAYLOAD as i64);
        let tag = self.b.ins().load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
        // D1: lists (tag 1) and dense arrays (tag 3) share the same cell
        // layout (borrow at 8, ptr at 16, len at 24); anything else bails.
        let is_list = self.b.ins().icmp_imm(IntCC::Equal, tag, 1);
        let is_array = self.b.ins().icmp_imm(IntCC::Equal, tag, 3);
        let known = self.b.ins().bor(is_list, is_array);
        let not_known = self.b.ins().icmp_imm(IntCC::Equal, known, 0);
        self.guard(not_known);
        let borrow = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell_ptr, 8);
        let borrowed_mut = self.b.ins().icmp_imm(IntCC::SignedLessThan, borrow, 0);
        self.guard(borrowed_mut);
        let ptr = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell_ptr, 16);
        let len = self.b.ins().load(types::I64, MemFlagsData::trusted(), cell_ptr, 24);
        let is_int = self.is_imm_int(idx);
        let is_t = self.b.ins().icmp_imm(IntCC::Equal, idx, BOOL_TRUE as i64);
        let is_f = self.b.ins().icmp_imm(IntCC::Equal, idx, BOOL_FALSE as i64);
        let is_bool = self.b.ins().bor(is_t, is_f);
        let ok = self.b.ins().bor(is_int, is_bool);
        let not_ok = self.b.ins().icmp_imm(IntCC::Equal, ok, 0);
        self.guard(not_ok);
        let iv = self.sext47(idx);
        let one = self.b.ins().iconst(types::I64, 1);
        let zero = self.b.ins().iconst(types::I64, 0);
        let bv = self.b.ins().select(is_t, one, zero);
        let i = self.b.ins().select(is_int, iv, bv);
        if elide_bounds {
            self.bounds_elided_count += 1;
        } else {
            let neg = self.b.ins().icmp_imm(IntCC::SignedLessThan, i, 0);
            let ge = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, i, len);
            let oob = self.b.ins().bor(neg, ge);
            self.guard(oob);
        }
        let off = self.b.ins().ishl_imm(i, 3);
        let addr = self.b.ins().iadd(ptr, off);
        let arr_blk = self.b.create_block();
        let list_blk = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(is_array, arr_blk, &[], list_blk, &[]);
        // Array: load the raw f64 and box it as a double value (canonicalize
        // a negative NaN so it cannot collide with the tag band).
        self.b.switch_to_block(arr_blk);
        self.b.seal_block(arr_blk);
        let f = self.b.ins().load(types::F64, MemFlagsData::trusted(), addr, 0);
        let fb = self.b.ins().bitcast(types::I64, bitcast_flags(), f);
        let cb = self.canon_double(fb);
        self.b.ins().jump(merge, &[cb.into()]);
        // List: load the Value word, cloning a handle element.
        self.b.switch_to_block(list_blk);
        self.b.seal_block(list_blk);
        let elem = self.b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
        let is_eh = self.is_handle(elem);
        let call_blk = self.b.create_block();
        let plain_blk = self.b.create_block();
        self.b.ins().brif(is_eh, call_blk, &[], plain_blk, &[]);
        self.b.switch_to_block(call_blk);
        self.b.seal_block(call_blk);
        let c = self.call(self.helpers.clone, &[elem]);
        self.b.ins().jump(merge, &[c.into()]);
        self.b.switch_to_block(plain_blk);
        self.b.seal_block(plain_blk);
        self.b.ins().jump(merge, &[elem.into()]);
        self.b.switch_to_block(merge);
        let res = self.b.append_block_param(merge, types::I64);
        self.b.seal_block(merge);
        res
    }

    /// Double-only fast path with the generic `rt_binop` slow path: used by
    /// the fused accumulator instructions, whose hot operands are doubles.
    fn emit_double_binop(&mut self, op: u8, a: CValue, b: CValue) -> CValue {
        let da = self.is_double(a);
        let db = self.is_double(b);
        let both_d = self.b.ins().band(da, db);
        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(both_d, fast_blk, &[], slow_blk, &[]);
        self.b.switch_to_block(fast_blk);
        self.b.seal_block(fast_blk);
        let fa = self.b.ins().bitcast(types::F64, bitcast_flags(), a);
        let fb = self.b.ins().bitcast(types::F64, bitcast_flags(), b);
        let r = match op {
            0 => self.b.ins().fadd(fa, fb),
            1 => self.b.ins().fsub(fa, fb),
            2 => self.b.ins().fmul(fa, fb),
            _ => self.b.ins().fdiv(fa, fb),
        };
        let rb = self.b.ins().bitcast(types::I64, bitcast_flags(), r);
        let cb = self.canon_double(rb);
        self.b.ins().jump(merge, &[cb.into()]);
        self.b.switch_to_block(slow_blk);
        self.b.seal_block(slow_blk);
        let opk = self.b.ins().iconst(types::I64, op as i64);
        let s = self.call(self.helpers.binop, &[opk, a, b]);
        self.b.ins().jump(merge, &[s.into()]);
        self.b.switch_to_block(merge);
        let res = self.b.append_block_param(merge, types::I64);
        self.b.seal_block(merge);
        res
    }

    fn emit_binop(&mut self, op: u8, a: CValue, b: CValue) -> CValue {
        // Floor division and modulo have no inline fast path: the runtime
        // helper implements the exact Python-style semantics (and returns
        // RT_ERR on a zero divisor or overflow).
        if op == 4 || op == 5 {
            let opk = self.b.ins().iconst(types::I64, op as i64);
            return self.call(self.helpers.binop, &[opk, a, b]);
        }
        let da = self.is_double(a);
        let db = self.is_double(b);
        let both_d = self.b.ins().band(da, db);
        let ia_ = self.is_imm_int(a);
        let ib_ = self.is_imm_int(b);
        let both_i = self.b.ins().band(ia_, ib_);
        let fast = self.b.ins().bor(both_d, both_i);

        let fast_blk = self.b.create_block();
        let slow_blk = self.b.create_block();
        let merge_blk = self.b.create_block();
        self.b.ins().brif(fast, fast_blk, &[], slow_blk, &[]);

        self.b.switch_to_block(fast_blk);
        self.b.seal_block(fast_blk);
        let d_blk = self.b.create_block();
        let i_blk = self.b.create_block();
        let fmerge = self.b.create_block();
        self.b.ins().brif(both_d, d_blk, &[], i_blk, &[]);

        // Double path.
        self.b.switch_to_block(d_blk);
        self.b.seal_block(d_blk);
        let fa = self.b.ins().bitcast(types::F64, bitcast_flags(), a);
        let fb = self.b.ins().bitcast(types::F64, bitcast_flags(), b);
        let d_bits: CValue = match op {
            0..=3 => {
                if op == 3 {
                    let zero = self.b.ins().f64const(0.0);
                    let is_zero = self.b.ins().fcmp(FloatCC::Equal, fb, zero);
                    let ok = self.b.create_block();
                    self.b.ins().brif(is_zero, slow_blk, &[], ok, &[]);
                    self.b.switch_to_block(ok);
                    self.b.seal_block(ok);
                }
                let r = match op {
                    0 => self.b.ins().fadd(fa, fb),
                    1 => self.b.ins().fsub(fa, fb),
                    2 => self.b.ins().fmul(fa, fb),
                    _ => self.b.ins().fdiv(fa, fb),
                };
                let rb = self.b.ins().bitcast(types::I64, bitcast_flags(), r);
                self.canon_double(rb)
            }
            6..=11 => {
                let cc = match op {
                    6 => FloatCC::Equal,
                    7 => FloatCC::NotEqual,
                    8 => FloatCC::LessThan,
                    9 => FloatCC::LessThanOrEqual,
                    10 => FloatCC::GreaterThan,
                    _ => FloatCC::GreaterThanOrEqual,
                };
                let c = self.b.ins().fcmp(cc, fa, fb);
                self.bool_bits(c)
            }
            _ => unreachable!("binop op out of range"),
        };
        self.b.ins().jump(fmerge, &[d_bits.into()]);

        // Int path.
        self.b.switch_to_block(i_blk);
        self.b.seal_block(i_blk);
        let ia = self.sext47(a);
        let ib = self.sext47(b);
        let i_bits: CValue = match op {
            0 | 1 => {
                let r = if op == 0 {
                    self.b.ins().iadd(ia, ib)
                } else {
                    self.b.ins().isub(ia, ib)
                };
                let in_range = self.int_in_range(r);
                let ok = self.b.create_block();
                self.b.ins().brif(in_range, ok, &[], slow_blk, &[]);
                self.b.switch_to_block(ok);
                self.b.seal_block(ok);
                self.box_int(r)
            }
            2 => {
                let (r, ov) = self.b.ins().smul_overflow(ia, ib);
                let in_range = self.int_in_range(r);
                let not_ov = self.b.ins().icmp_imm(IntCC::Equal, ov, 0);
                let okc = self.b.ins().band(in_range, not_ov);
                let ok = self.b.create_block();
                self.b.ins().brif(okc, ok, &[], slow_blk, &[]);
                self.b.switch_to_block(ok);
                self.b.seal_block(ok);
                self.box_int(r)
            }
            3 => {
                let is_zero = self.b.ins().icmp_imm(IntCC::Equal, ib, 0);
                let ok = self.b.create_block();
                self.b.ins().brif(is_zero, slow_blk, &[], ok, &[]);
                self.b.switch_to_block(ok);
                self.b.seal_block(ok);
                let fa = self.b.ins().fcvt_from_sint(types::F64, ia);
                let fb = self.b.ins().fcvt_from_sint(types::F64, ib);
                let r = self.b.ins().fdiv(fa, fb);
                let rb = self.b.ins().bitcast(types::I64, bitcast_flags(), r);
                self.canon_double(rb)
            }
            6..=11 => {
                let cc = match op {
                    6 => IntCC::Equal,
                    7 => IntCC::NotEqual,
                    8 => IntCC::SignedLessThan,
                    9 => IntCC::SignedLessThanOrEqual,
                    10 => IntCC::SignedGreaterThan,
                    _ => IntCC::SignedGreaterThanOrEqual,
                };
                let c = self.b.ins().icmp(cc, ia, ib);
                self.bool_bits(c)
            }
            _ => unreachable!("binop op out of range"),
        };
        self.b.ins().jump(fmerge, &[i_bits.into()]);

        self.b.switch_to_block(fmerge);
        let f_bits = self.b.append_block_param(fmerge, types::I64);
        self.b.seal_block(fmerge);
        self.b.ins().jump(merge_blk, &[f_bits.into()]);

        self.b.switch_to_block(slow_blk);
        self.b.seal_block(slow_blk);
        let opk = self.b.ins().iconst(types::I64, op as i64);
        let s_bits = self.call(self.helpers.binop, &[opk, a, b]);
        self.b.ins().jump(merge_blk, &[s_bits.into()]);

        self.b.switch_to_block(merge_blk);
        let res = self.b.append_block_param(merge_blk, types::I64);
        self.b.seal_block(merge_blk);
        res
    }

    fn emit_cmp_jump(&mut self, op: u8, a: CValue, b: CValue, target: Block, next: Block) {
        let da = self.is_double(a);
        let db = self.is_double(b);
        let both_d = self.b.ins().band(da, db);
        let ia_ = self.is_imm_int(a);
        let ib_ = self.is_imm_int(b);
        let both_i = self.b.ins().band(ia_, ib_);
        let fast = self.b.ins().bor(both_d, both_i);

        let fast_blk = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(fast, fast_blk, &[], self.fallback, &[]);

        self.b.switch_to_block(fast_blk);
        self.b.seal_block(fast_blk);
        let d_blk = self.b.create_block();
        let i_blk = self.b.create_block();
        self.b.ins().brif(both_d, d_blk, &[], i_blk, &[]);

        self.b.switch_to_block(d_blk);
        self.b.seal_block(d_blk);
        let fa = self.b.ins().bitcast(types::F64, bitcast_flags(), a);
        let fb = self.b.ins().bitcast(types::F64, bitcast_flags(), b);
        let cc = match op {
            8 => FloatCC::LessThan,
            9 => FloatCC::LessThanOrEqual,
            10 => FloatCC::GreaterThan,
            _ => FloatCC::GreaterThanOrEqual,
        };
        let c = self.b.ins().fcmp(cc, fa, fb);
        self.b.ins().jump(merge, &[c.into()]);

        self.b.switch_to_block(i_blk);
        self.b.seal_block(i_blk);
        let ia = self.sext47(a);
        let ib = self.sext47(b);
        let cc = match op {
            8 => IntCC::SignedLessThan,
            9 => IntCC::SignedLessThanOrEqual,
            10 => IntCC::SignedGreaterThan,
            _ => IntCC::SignedGreaterThanOrEqual,
        };
        let c = self.b.ins().icmp(cc, ia, ib);
        self.b.ins().jump(merge, &[c.into()]);

        self.b.switch_to_block(merge);
        let cond = self.b.append_block_param(merge, types::I8);
        self.b.seal_block(merge);
        self.b.ins().brif(cond, next, &[], target, &[]);
    }
}
