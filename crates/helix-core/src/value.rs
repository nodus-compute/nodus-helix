//! Runtime values and shared numeric semantics.
//!
//! The tree-walking evaluator and the stack VM both call the helpers in this
//! module, which is what makes differential agreement possible: there is one
//! implementation of Helix arithmetic, comparison, and formatting, not two.
//!
//! ## Representation (perf-campaign P1): one 64-bit word per value
//!
//! Scalars are NaN-boxed into a single machine word; lists, strings, and
//! out-of-immediate-range ints live behind an `Rc<HeapCell>` handle.
//!
//! * Doubles are stored raw and bit-exact. The only rewrite: −NaN patterns
//!   whose top 16 bits fall in [0xFFF1, 0xFFFF] collide with the reserved tag
//!   band, so they are canonicalized to +NaN at construction. That is
//!   unobservable through the language: `nan` formats identically,
//!   comparisons stay unordered, and arithmetic propagates NaN identically.
//! * The reserved band (top 16 bits = 0xFFFF) holds immediates and handles:
//!   - payload bit 47 = 0 → `int`: two's-complement 47-bit payload covering
//!     |i| ≤ 2^46 − 1; anything else is boxed in a heap cell with identical
//!     semantics and identical `int` type name.
//!   - payload bit 47 = 1 → either an 8-byte-aligned `Rc<HeapCell>` handle
//!     or the bool/None sentinels (never 8-aligned), so the two classes
//!     cannot collide.
//!
//! Constructor invariants (canonicalization, range checks) make every
//! representable word decode to exactly one kind, and every value round-trips.

#![allow(non_snake_case, non_upper_case_globals)] // Value::Int etc. mirror the old variant names

use crate::ast::{BinOp, UnOp};
use crate::error::{err, ErrorKind};
use crate::span::Span;
use std::cell::Cell;
use std::mem::ManuallyDrop;
use std::rc::Rc;

const BAND: u64 = 0xFFFF_0000_0000_0000; // top-16 tag band
const NONINT: u64 = 0x8000_0000_0000; // payload bit 47: not an int immediate
const INT_PAYLOAD: u64 = 0x7FFF_FFFF_FFFF; // 47-bit int payload mask
const BOOL_FALSE: u64 = 0x7FFF_FFFF_FFFD; // + NONINT: `False`
const BOOL_TRUE: u64 = 0x7FFF_FFFF_FFFE; // + NONINT: `True`
const NONE_SENTINEL: u64 = 0x7FFF_FFFF_FFFF; // + NONINT: `None`
const NEG_NAN_MIN: u64 = 0xFFF1_0000_0000_0000; // smallest −NaN bit pattern
const POS_NAN: u64 = 0x7FF8_0000_0000_0000; // canonical +NaN

/// Heap payload behind a handle. Exactly one allocation per boxed value.
///
/// `#[repr(C)]` fixes the layout the native codegen relies on: the variant
/// tag is a `u32` at offset 0 (Str = 0, List = 1, Int = 2) and the payload
/// starts at offset 8. `heap_layout_ok` verifies this at runtime before any
/// native code is compiled.
#[repr(C)]
pub enum HeapCell {
    Str(String),
    List(ListCell),
    /// Int outside the ±(2^46 − 1) immediate range.
    Int(i64),
    /// Dense f64 array (D1): a contiguous raw f64 buffer, no per-element
    /// boxing. Tag 3 in the `#[repr(C)]` layout.
    Array(ArrayCell),
}

/// List storage with a layout the native codegen can address directly.
///
/// `#[repr(C)]` fixes the field offsets: `borrow` at 0, `ptr` at 8, `len` at
/// 16, `cap` at 24. The borrow flag follows RefCell's convention: 0 = free,
/// >0 = shared borrows, <0 = exclusive borrow. The native code reads the
/// flag and the fields directly and never holds a borrow across a call.
#[repr(C)]
pub struct ListCell {
    pub borrow: Cell<isize>,
    pub ptr: *mut Value,
    pub len: usize,
    pub cap: usize,
}

impl ListCell {
    fn new(items: Vec<Value>) -> ListCell {
        let mut items = ManuallyDrop::new(items);
        ListCell {
            borrow: Cell::new(0),
            ptr: items.as_mut_ptr(),
            len: items.len(),
            cap: items.capacity(),
        }
    }

    #[inline]
    fn slice(&self) -> &[Value] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    fn slice_mut(&mut self) -> &mut [Value] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    fn grow(&mut self, extra: usize) {
        let new_cap = (self.cap * 2).max(self.len + extra).max(4);
        let mut new_vec: Vec<Value> = Vec::with_capacity(new_cap);
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr, new_vec.as_mut_ptr(), self.len);
            new_vec.set_len(self.len);
        }
        unsafe {
            let old = Vec::from_raw_parts(self.ptr, 0, self.cap);
            drop(old);
        }
        let mut new_vec = ManuallyDrop::new(new_vec);
        self.ptr = new_vec.as_mut_ptr();
        self.cap = new_vec.capacity();
    }

    fn extend_from_slice(&mut self, other: &[Value]) {
        if self.len + other.len() > self.cap {
            self.grow(other.len());
        }
        for v in other {
            unsafe { self.ptr.add(self.len).write(v.clone()) };
            self.len += 1;
        }
    }

    #[inline]
    pub fn borrow(&self) -> ListRef<'_> {
        let b = self.borrow.get();
        assert!(b >= 0, "list already mutably borrowed");
        self.borrow.set(b + 1);
        ListRef(self)
    }

    #[inline]
    fn borrow_mut(&self) -> ListRefMut<'_> {
        let b = self.borrow.get();
        assert!(b == 0, "list already borrowed");
        self.borrow.set(-1);
        ListRefMut(self)
    }
}

impl Drop for ListCell {
    fn drop(&mut self) {
        unsafe {
            let v = Vec::from_raw_parts(self.ptr, self.len, self.cap);
            drop(v);
        }
    }
}

pub struct ListRef<'a>(&'a ListCell);

impl Drop for ListRef<'_> {
    fn drop(&mut self) {
        self.0.borrow.set(self.0.borrow.get() - 1);
    }
}

impl std::ops::Deref for ListRef<'_> {
    type Target = [Value];
    fn deref(&self) -> &[Value] {
        self.0.slice()
    }
}

pub struct ListRefMut<'a>(&'a ListCell);

impl Drop for ListRefMut<'_> {
    fn drop(&mut self) {
        self.0.borrow.set(0);
    }
}

impl std::ops::Deref for ListRefMut<'_> {
    type Target = [Value];
    fn deref(&self) -> &[Value] {
        self.0.slice()
    }
}

impl std::ops::DerefMut for ListRefMut<'_> {
    fn deref_mut(&mut self) -> &mut [Value] {
        if self.0.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.0.ptr, self.0.len) }
        }
    }
}

/// Dense f64 array storage with a layout the native codegen can address
/// directly. `#[repr(C)]` fixes the field offsets: `borrow` at 0, `ptr` at
/// 8, `len` at 16, `cap` at 24 (the same shape as `ListCell`, with a raw
/// `f64` buffer instead of `Value` words).
#[repr(C)]
pub struct ArrayCell {
    pub borrow: Cell<isize>,
    pub ptr: *mut f64,
    pub len: usize,
    pub cap: usize,
}

impl ArrayCell {
    fn new(items: Vec<f64>) -> ArrayCell {
        let mut items = ManuallyDrop::new(items);
        ArrayCell {
            borrow: Cell::new(0),
            ptr: items.as_mut_ptr(),
            len: items.len(),
            cap: items.capacity(),
        }
    }

    #[inline]
    fn slice(&self) -> &[f64] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    fn slice_mut(&mut self) -> &mut [f64] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn borrow(&self) -> ArrayRef<'_> {
        let b = self.borrow.get();
        assert!(b >= 0, "array already mutably borrowed");
        self.borrow.set(b + 1);
        ArrayRef(self)
    }

    #[inline]
    fn borrow_mut(&self) -> ArrayRefMut<'_> {
        let b = self.borrow.get();
        assert!(b == 0, "array already borrowed");
        self.borrow.set(-1);
        ArrayRefMut(self)
    }
}

/// J3: per-thread pool of f64 array buffers. The matmul helper builds n row
/// arrays per call; pooling the row buffers reuses the allocations across
/// calls (the ArrayCell owns its buffer exclusively, so a dropped array's
/// buffer is free to reuse). Bounded in count and size so the pool cannot
/// grow without limit.
const ARRAY_POOL_MAX_BUFS: usize = 256;
const ARRAY_POOL_MIN_CAP: usize = 16;
const ARRAY_POOL_MAX_CAP: usize = 4096;

thread_local! {
    static ARRAY_BUF_POOL: std::cell::RefCell<Vec<Vec<f64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// J3 gate: `HELIX_NO_ROW_POOL=1` disables the buffer pool for paired A/B.
fn row_pool_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HELIX_NO_ROW_POOL").is_none())
}

/// J3: take a pooled buffer of length `len` (contents uninitialized; the
/// caller must write every element before reading) or allocate a fresh one.
pub fn take_array_buffer(len: usize) -> Vec<f64> {
    let pooled = if row_pool_enabled() {
        ARRAY_BUF_POOL
            .try_with(|p| {
                let mut pool = p.borrow_mut();
                if let Some(pos) = pool.iter().position(|v| v.capacity() >= len) {
                    let mut v = pool.swap_remove(pos);
                    v.clear();
                    unsafe { v.set_len(len) };
                    return Some(v);
                }
                None
            })
            .ok()
            .flatten()
    } else {
        None
    };
    match pooled {
        Some(v) => v,
        None => {
            let mut v: Vec<f64> = Vec::with_capacity(len);
            unsafe { v.set_len(len) };
            v
        }
    }
}

impl Drop for ArrayCell {
    fn drop(&mut self) {
        let v = unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) };
        let cap = v.capacity();
        if row_pool_enabled() && cap >= ARRAY_POOL_MIN_CAP && cap <= ARRAY_POOL_MAX_CAP {
            let mut slot = Some(v);
            let _ = ARRAY_BUF_POOL.try_with(|p| {
                let mut pool = p.borrow_mut();
                if pool.len() < ARRAY_POOL_MAX_BUFS {
                    if let Some(v) = slot.take() {
                        pool.push(v);
                    }
                }
            });
            // `slot` drops the buffer if it was not pooled.
        }
    }
}

pub struct ArrayRef<'a>(&'a ArrayCell);

impl Drop for ArrayRef<'_> {
    fn drop(&mut self) {
        self.0.borrow.set(self.0.borrow.get() - 1);
    }
}

impl std::ops::Deref for ArrayRef<'_> {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        self.0.slice()
    }
}

pub struct ArrayRefMut<'a>(&'a ArrayCell);

impl Drop for ArrayRefMut<'_> {
    fn drop(&mut self) {
        self.0.borrow.set(0);
    }
}

impl std::ops::Deref for ArrayRefMut<'_> {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        self.0.slice()
    }
}

impl std::ops::DerefMut for ArrayRefMut<'_> {
    fn deref_mut(&mut self) -> &mut [f64] {
        if self.0.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.0.ptr, self.0.len) }
        }
    }
}

/// Verify the `#[repr(C)]` layout the native codegen relies on.
pub fn heap_layout_ok() -> bool {
    let cell = HeapCell::List(ListCell::new(vec![Value::Int(7), Value::Int(9)]));
    let base = &cell as *const HeapCell as *const u8;
    unsafe {
        let tag = *(base as *const u32);
        if tag != 1 {
            return false;
        }
        let list = base.add(8) as *const ListCell;
        let borrow = *(list as *const isize);
        let ptr = *((list as *const u8).add(8) as *const *const Value);
        let len = *((list as *const u8).add(16) as *const usize);
        if borrow != 0 || len != 2 {
            return false;
        }
        if (*ptr).to_bits() != Value::Int(7).to_bits() {
            return false;
        }
        if (*ptr.add(1)).to_bits() != Value::Int(9).to_bits() {
            return false;
        }
    }
    let acell = HeapCell::Array(ArrayCell::new(vec![1.5, -2.25]));
    let abase = &acell as *const HeapCell as *const u8;
    unsafe {
        let tag = *(abase as *const u32);
        if tag != 3 {
            return false;
        }
        let arr = abase.add(8) as *const ArrayCell;
        let borrow = *(arr as *const isize);
        let ptr = *((arr as *const u8).add(8) as *const *const f64);
        let len = *((arr as *const u8).add(16) as *const usize);
        if borrow != 0 || len != 2 {
            return false;
        }
        if *ptr != 1.5 || *ptr.add(1) != -2.25 {
            return false;
        }
    }
    true
}

#[repr(transparent)]
pub struct Value(u64);

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", format_repr(self))
    }
}

impl Value {
    #[inline]
    pub fn Int(i: i64) -> Value {
        if i >= -(1i64 << 46) && i < (1i64 << 46) {
            Value(BAND | ((i as u64) & INT_PAYLOAD))
        } else {
            Value::heap(HeapCell::Int(i))
        }
    }

    #[inline]
    pub fn Float(f: f64) -> Value {
        let b = f.to_bits();
        // −NaN patterns in [0xFFF1_0000…, 0xFFFF_FFFF…] collide with the tag
        // band; +NaN and ±inf never do. The canonicalization is invisible
        // through the language (module docs).
        if b >= NEG_NAN_MIN {
            Value(POS_NAN)
        } else {
            Value(b)
        }
    }

    #[inline]
    pub fn Bool(b: bool) -> Value {
        Value(BAND | NONINT | if b { BOOL_TRUE } else { BOOL_FALSE })
    }

    #[inline]
    pub fn Str(s: Rc<str>) -> Value {
        Value::heap(HeapCell::Str(s.to_string()))
    }

    pub const None: Value = Value(BAND | NONINT | NONE_SENTINEL);

    /// Dense f64 array value (D1): a contiguous raw f64 buffer.
    pub fn array(items: Vec<f64>) -> Value {
        Value::heap(HeapCell::Array(ArrayCell::new(items)))
    }

    pub fn list(items: Vec<Value>) -> Value {
        Value::heap(HeapCell::List(ListCell::new(items)))
    }

    #[inline]
    fn heap(cell: HeapCell) -> Value {
        let p = Rc::into_raw(Rc::new(cell)) as u64;
        debug_assert!(
            p < (1 << 47) && (p & 7) == 0,
            "heap pointer outside the representable range (user VAs must be < 2^47 and 8-aligned)"
        );
        Value(BAND | NONINT | p)
    }

    // ---- kind predicates: band invariants make these single compares ----

    #[inline]
    pub fn is_double(&self) -> bool {
        (self.0 >> 48) < 0xFFF1
    }

    #[inline]
    pub fn is_imm_int(&self) -> bool {
        (self.0 & (BAND | NONINT)) == BAND
    }

    #[inline]
    pub fn is_handle(&self) -> bool {
        (self.0 & (BAND | NONINT)) == (BAND | NONINT) && (self.0 & 7) == 0
    }

    #[inline]
    fn is_bool(&self) -> bool {
        (self.0 & INT_PAYLOAD) == BOOL_FALSE || (self.0 & INT_PAYLOAD) == BOOL_TRUE
    }

    #[inline]
    fn is_boxed_int(&self) -> bool {
        self.is_handle() && self.with_cell(|c| matches!(c, HeapCell::Int(_)))
    }

    #[inline]
    pub fn is_list_cell(&self) -> bool {
        self.is_handle() && self.with_cell(|c| matches!(c, HeapCell::List(_)))
    }

    #[inline]
    pub fn is_array_cell(&self) -> bool {
        self.is_handle() && self.with_cell(|c| matches!(c, HeapCell::Array(_)))
    }

    #[inline]
    fn is_num(&self) -> bool {
        self.is_double() || self.is_imm_int() || self.is_bool() || self.is_boxed_int()
    }

    #[inline]
    fn imm_int(&self) -> i64 {
        // Sign-extend the 47-bit payload.
        (((self.0 & INT_PAYLOAD) << 17) as i64) >> 17
    }

    /// The f64 behind a double value. Caller checked `is_double()`.
    #[inline]
    pub fn double_bits(&self) -> f64 {
        f64::from_bits(self.0)
    }

    /// The i64 behind an int immediate. Caller checked `is_imm_int()`.
    #[inline]
    pub fn imm_int_bits(&self) -> i64 {
        self.imm_int()
    }

    #[inline]
    fn handle_ptr(&self) -> *const HeapCell {
        (self.0 & INT_PAYLOAD) as *const HeapCell
    }

    /// Run `f` over the heap cell behind a handle. Borrows only; no refcount.
    #[inline]
    fn with_cell<R>(&self, f: impl FnOnce(&HeapCell) -> R) -> R {
        let rc = ManuallyDrop::new(unsafe { Rc::from_raw(self.handle_ptr()) });
        f(&rc)
    }

    /// Run `f` over the list contents behind a handle; `None` if not a list.
    #[inline]
    pub fn with_list<R>(&self, f: impl FnOnce(&[Value]) -> R) -> Option<R> {
        if !self.is_list_cell() {
            return None;
        }
        Some(self.with_cell(|cell| match cell {
            HeapCell::List(items) => f(&items.borrow()),
            _ => unreachable!("is_list_cell checked"),
        }))
    }

    /// Run `f` mutably over the list contents behind a handle.
    #[inline]
    pub fn with_list_mut<R>(&self, f: impl FnOnce(&mut [Value]) -> R) -> Option<R> {
        if !self.is_list_cell() {
            return None;
        }
        Some(self.with_cell(|cell| match cell {
            HeapCell::List(items) => f(&mut items.borrow_mut()),
            _ => unreachable!("is_list_cell checked"),
        }))
    }

    /// Run `f` over the array buffer behind a handle; `None` if not an array.
    #[inline]
    pub fn with_array<R>(&self, f: impl FnOnce(&[f64]) -> R) -> Option<R> {
        if !self.is_array_cell() {
            return None;
        }
        Some(self.with_cell(|cell| match cell {
            HeapCell::Array(items) => f(&items.borrow()),
            _ => unreachable!("is_array_cell checked"),
        }))
    }

    /// Run `f` mutably over the array buffer behind a handle.
    #[inline]
    pub fn with_array_mut<R>(&self, f: impl FnOnce(&mut [f64]) -> R) -> Option<R> {
        if !self.is_array_cell() {
            return None;
        }
        Some(self.with_cell(|cell| match cell {
            HeapCell::Array(items) => f(&mut items.borrow_mut()),
            _ => unreachable!("is_array_cell checked"),
        }))
    }

    /// Run `f` over the string behind a handle; `None` if not a string.
    #[inline]
    pub fn with_str<R>(&self, f: impl FnOnce(&str) -> R) -> Option<R> {
        if !self.is_handle() {
            return None;
        }
        self.with_cell(|cell| match cell {
            HeapCell::Str(s) => Some(f(s.as_str())),
            _ => None,
        })
    }

    pub fn type_name(&self) -> &'static str {
        if self.is_imm_int() || self.is_boxed_int() {
            "int"
        } else if self.is_double() {
            "float"
        } else if self.is_bool() {
            "bool"
        } else if self.is_handle() {
            self.with_cell(|cell| match cell {
                HeapCell::Str(_) => "str",
                HeapCell::List(_) => "list",
                HeapCell::Int(_) => "int",
                HeapCell::Array(_) => "array",
            })
        } else {
            "None"
        }
    }

    /// Strict truthiness: control flow and boolean operators require actual
    /// booleans. This is a deliberate deviation from Python (documented in
    /// the README): the typed core shows through the Python-shaped surface.
    pub fn expect_bool(&self, span: Span, context: &str) -> Result<bool, crate::error::HelixError> {
        if self.is_bool() {
            Ok((self.0 & INT_PAYLOAD) == BOOL_TRUE)
        } else {
            err(
                ErrorKind::Type,
                span,
                format!("{context} must be a bool, got {}", self.type_name()),
            )
        }
    }

    /// Coerce Int/Bool to i64 (Bool acts as 0/1, as in Python).
    pub fn as_i64(&self) -> Option<i64> {
        if self.is_imm_int() {
            return Some(self.imm_int());
        }
        if self.is_bool() {
            return Some(((self.0 & INT_PAYLOAD) == BOOL_TRUE) as i64);
        }
        if self.is_boxed_int() {
            return self.with_cell(|cell| match cell {
                HeapCell::Int(i) => Some(*i),
                _ => None,
            });
        }
        None
    }

    pub fn as_f64(&self) -> Option<f64> {
        if self.is_double() {
            return Some(f64::from_bits(self.0));
        }
        self.as_i64().map(|i| i as f64)
    }

    /// Validate a list index: Int (or Bool) within [0, len).
    pub fn check_index(&self, len: usize, span: Span) -> Result<usize, crate::error::HelixError> {
        let i = match self.as_i64() {
            Some(i) => i,
            None => {
                return err(
                    ErrorKind::Type,
                    span,
                    format!("list index must be an int, got {}", self.type_name()),
                )
            }
        };
        if i < 0 {
            return err(
                ErrorKind::IndexBounds,
                span,
                format!("list index {i} is negative; indices run from 0 to {}", len - 1.max(0)),
            );
        }
        if i as usize >= len {
            return err(
                ErrorKind::IndexBounds,
                span,
                format!("list index {i} is out of bounds for length {len}"),
            );
        }
        Ok(i as usize)
    }

    /// Bounds check for an array index: same rules as `check_index`, with
    /// array wording in the error messages.
    pub fn check_array_index(&self, len: usize, span: Span) -> Result<usize, crate::error::HelixError> {
        let i = match self.as_i64() {
            Some(i) => i,
            None => {
                return err(
                    ErrorKind::Type,
                    span,
                    format!("array index must be an int, got {}", self.type_name()),
                )
            }
        };
        if i < 0 {
            return err(
                ErrorKind::IndexBounds,
                span,
                format!("array index {i} is negative; indices run from 0 to {}", len.saturating_sub(1)),
            );
        }
        if i as usize >= len {
            return err(
                ErrorKind::IndexBounds,
                span,
                format!("array index {i} is out of bounds for length {len}"),
            );
        }
        Ok(i as usize)
    }

    /// Deep copy: lists are recursively duplicated so `old(x)` snapshots are
    /// immune to later mutation. Scalars are copied.
    pub fn deep_clone(&self) -> Value {
        if let Some(vals) =
            self.with_list(|items| items.iter().map(|v| v.deep_clone()).collect::<Vec<Value>>())
        {
            Value::list(vals)
        } else if let Some(vals) = self.with_array(|items| items.to_vec()) {
            Value::array(vals)
        } else {
            self.clone()
        }
    }
}

// ---------------------------------------------------------------------------
// Bit-level interface for native codegen (P3)
// ---------------------------------------------------------------------------

/// Bit patterns of the value encoding, for the native compiler.
pub const BITS_BAND: u64 = BAND;
pub const BITS_NONINT: u64 = NONINT;
pub const BITS_INT_PAYLOAD: u64 = INT_PAYLOAD;
pub const BITS_BOOL_FALSE: u64 = BAND | NONINT | BOOL_FALSE;
pub const BITS_BOOL_TRUE: u64 = BAND | NONINT | BOOL_TRUE;
pub const BITS_NONE: u64 = BAND | NONINT | NONE_SENTINEL;
pub const BITS_NEG_NAN_MIN: u64 = NEG_NAN_MIN;
pub const BITS_POS_NAN: u64 = POS_NAN;
/// Sentinel returned by native runtime helpers on any slow path or error:
/// an invalid Value word (NONINT set, not 8-aligned, not a bool/None
/// sentinel), so it can never collide with a real value.
pub const BITS_RT_ERR: u64 = 0xFFFF_8000_0000_0001;
/// Sentinel for an uninitialized native slot (also an invalid Value word).
pub const BITS_UNINIT: u64 = 0xFFFF_8000_0000_0002;

impl Value {
    #[inline]
    pub fn to_bits(&self) -> u64 {
        self.0
    }

    /// Transfer ownership out as raw bits (no drop).
    #[inline]
    pub fn into_bits(self) -> u64 {
        let b = self.0;
        std::mem::forget(self);
        b
    }

    /// Reconstruct a Value from bits that came from `to_bits`/`into_bits`
    /// on a live value (ownership transfers).
    #[inline]
    pub unsafe fn from_bits(b: u64) -> Value {
        Value(b)
    }
}

/// Decode an int-like value (imm int or bool) from raw bits.
#[inline]
pub fn bits_as_i64(b: u64) -> Option<i64> {
    if (b & (BAND | NONINT)) == BAND {
        return Some((((b & INT_PAYLOAD) << 17) as i64) >> 17);
    }
    if b == BAND | NONINT | BOOL_FALSE {
        return Some(0);
    }
    if b == BAND | NONINT | BOOL_TRUE {
        return Some(1);
    }
    None
}

/// True when raw bits encode a `Float`: doubles are stored raw and only
/// −NaN patterns whose top 16 bits fall in the reserved tag band are
/// canonicalized at construction, so a float word's top 16 bits are never
/// 0xFFFF (the band used by ints, bools, None, and handles).
#[inline]
pub fn bits_is_float(b: u64) -> bool {
    (b >> 48) != 0xFFFF
}

#[inline]
pub fn bits_is_handle(b: u64) -> bool {
    (b & (BAND | NONINT)) == (BAND | NONINT) && (b & 7) == 0
}

/// Clone the value behind raw bits (increments the refcount for handles).
#[inline]
pub unsafe fn bits_clone(b: u64) -> u64 {
    if bits_is_handle(b) {
        Rc::increment_strong_count((b & INT_PAYLOAD) as *const HeapCell);
    }
    b
}

/// Drop the value behind raw bits (decrements the refcount for handles).
#[inline]
pub unsafe fn bits_drop(b: u64) {
    if bits_is_handle(b) {
        Rc::decrement_strong_count((b & INT_PAYLOAD) as *const HeapCell);
    }
}

impl Drop for Value {    #[inline]
    fn drop(&mut self) {
        if self.is_handle() {
            unsafe { Rc::decrement_strong_count(self.handle_ptr()) }
        }
    }
}

impl Clone for Value {
    #[inline]
    fn clone(&self) -> Value {
        if self.is_handle() {
            unsafe { Rc::increment_strong_count(self.handle_ptr()) }
        }
        Value(self.0)
    }
}

// ---------------------------------------------------------------------------
// Binary operations
// ---------------------------------------------------------------------------

/// Apply a binary operator to two evaluated values.
///
/// `And`, `Or`, and `Implies` require both operands pre-evaluated; the
/// interpreter and VM implement short-circuiting on top of these arms.
pub fn binop(op: BinOp, a: &Value, b: &Value, span: Span) -> Result<Value, crate::error::HelixError> {
    match op {
        BinOp::Add => arith(a, b, span, ArithOp::Add),
        BinOp::Sub => arith(a, b, span, ArithOp::Sub),
        BinOp::Mul => arith(a, b, span, ArithOp::Mul),
        BinOp::Div => arith(a, b, span, ArithOp::Div),
        BinOp::FloorDiv => arith(a, b, span, ArithOp::FloorDiv),
        BinOp::Mod => arith(a, b, span, ArithOp::Mod),
        BinOp::Eq => Ok(Value::Bool(values_equal(a, b))),
        BinOp::Ne => Ok(Value::Bool(!values_equal(a, b))),
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => compare(op, a, b, span),
        BinOp::And | BinOp::Or | BinOp::Implies => {
            let x = a.expect_bool(span, format!("left operand of '{}'", op.as_str()).as_str())?;
            let y = b.expect_bool(span, format!("right operand of '{}'", op.as_str()).as_str())?;
            Ok(Value::Bool(match op {
                BinOp::And => x && y,
                BinOp::Or => x || y,
                _ => !x || y,
            }))
        }
    }
}

pub fn unary(op: UnOp, a: &Value, span: Span) -> Result<Value, crate::error::HelixError> {
    match op {
        UnOp::Not => {
            let b = a.expect_bool(span, "operand of 'not'")?;
            Ok(Value::Bool(!b))
        }
        UnOp::Neg => {
            if a.is_imm_int() {
                return match a.imm_int().checked_neg() {
                    Some(r) => Ok(Value::Int(r)),
                    None => overflow(span, "-"),
                };
            }
            if a.is_double() {
                return Ok(Value::Float(-f64::from_bits(a.0)));
            }
            if let Some(b) = a.as_i64() {
                return match b.checked_neg() {
                    Some(r) => Ok(Value::Int(r)),
                    None => overflow(span, "-"),
                };
            }
            err(
                ErrorKind::Type,
                span,
                format!("unary '-' expects a number, got {}", a.type_name()),
            )
        }
    }
}

enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
}

impl ArithOp {
    fn symbol(&self) -> &'static str {
        match self {
            ArithOp::Add => "+",
            ArithOp::Sub => "-",
            ArithOp::Mul => "*",
            ArithOp::Div => "/",
            ArithOp::FloorDiv => "//",
            ArithOp::Mod => "%",
        }
    }
}

fn overflow(span: Span, op: &str) -> Result<Value, crate::error::HelixError> {
    err(
        ErrorKind::Overflow,
        span,
        format!("integer overflow in '{op}' (values are 64-bit; there is no arbitrary-precision promotion)"),
    )
}

fn arith(a: &Value, b: &Value, span: Span, op: ArithOp) -> Result<Value, crate::error::HelixError> {
    let sym = op.symbol();
    if matches!(op, ArithOp::Add) {
        // String/string concatenation.
        if a.is_handle() && b.is_handle() {
            if let Some(s) = a
                .with_str(|x| {
                    b.with_str(|y| {
                        let mut s = String::with_capacity(x.len() + y.len());
                        s.push_str(x);
                        s.push_str(y);
                        s
                    })
                })
                .flatten()
            {
                return Ok(Value::heap(HeapCell::Str(s)));
            }
        }
        // List/list concatenation.
        if a.is_list_cell() && b.is_list_cell() {
            let items = a.with_list(|x| {
                b.with_list(|y| {
                    let mut items = x.to_vec();
                    items.extend(y.iter().cloned());
                    items
                })
            })
            .flatten();
            return Ok(Value::list(items.unwrap_or_default()));
        }
    }
    // List replication: [0.0] * n. Elements are aliased, as in Python.
    if matches!(op, ArithOp::Mul) && (a.is_list_cell() || b.is_list_cell()) {
        let (list_side, count_side) = if a.is_list_cell() { (a, b) } else { (b, a) };
        let n = match count_side.as_i64() {
            Some(n) if n >= 0 => n as usize,
            Some(n) => {
                return err(
                    ErrorKind::Type,
                    span,
                    format!("list replication count must be non-negative, got {n}"),
                )
            }
            None => {
                return err(
                    ErrorKind::Type,
                    span,
                    format!("list replication requires an int count, got '{}'", count_side.type_name()),
                )
            }
        };
        let items = list_side
            .with_list(|l| {
                if l.is_empty() {
                    Vec::new()
                } else {
                    let elem = l[0].clone();
                    vec![elem; n]
                }
            })
            .unwrap_or_default();
        return Ok(Value::list(items));
    }
    numeric_arith(a, b, span, op, sym)
}

fn numeric_arith(
    a: &Value,
    b: &Value,
    span: Span,
    op: ArithOp,
    sym: &str,
) -> Result<Value, crate::error::HelixError> {
    // Integer path when both sides are ints/bools; otherwise float.
    let ai = a.as_i64();
    let bi = b.as_i64();
    if let (Some(x), Some(y)) = (ai, bi) {
        return match op {
            ArithOp::Add => x
                .checked_add(y)
                .map(Value::Int)
                .ok_or_else(|| crate::error::HelixError::new(ErrorKind::Overflow, span, format!("integer overflow in '{sym}'"))),
            ArithOp::Sub => x
                .checked_sub(y)
                .map(Value::Int)
                .ok_or_else(|| crate::error::HelixError::new(ErrorKind::Overflow, span, format!("integer overflow in '{sym}'"))),
            ArithOp::Mul => x
                .checked_mul(y)
                .map(Value::Int)
                .ok_or_else(|| crate::error::HelixError::new(ErrorKind::Overflow, span, format!("integer overflow in '{sym}'"))),
            ArithOp::Div => {
                if y == 0 {
                    return err(ErrorKind::ZeroDivision, span, "division by zero");
                }
                Ok(Value::Float(x as f64 / y as f64))
            }
            ArithOp::FloorDiv => {
                if y == 0 {
                    return err(ErrorKind::ZeroDivision, span, "integer division by zero");
                }
                floor_div_i64(x, y, span).map(Value::Int)
            }
            ArithOp::Mod => {
                if y == 0 {
                    return err(ErrorKind::ZeroDivision, span, "integer modulo by zero");
                }
                mod_i64(x, y, span).map(Value::Int)
            }
        };
    }
    let x = a.as_f64();
    let y = b.as_f64();
    match (x, y) {
        (Some(x), Some(y)) => match op {
            ArithOp::Add => Ok(Value::Float(x + y)),
            ArithOp::Sub => Ok(Value::Float(x - y)),
            ArithOp::Mul => Ok(Value::Float(x * y)),
            ArithOp::Div => {
                if y == 0.0 {
                    return err(ErrorKind::ZeroDivision, span, "float division by zero");
                }
                Ok(Value::Float(x / y))
            }
            ArithOp::FloorDiv => {
                if y == 0.0 {
                    return err(ErrorKind::ZeroDivision, span, "float floor division by zero");
                }
                Ok(Value::Float((x / y).floor()))
            }
            ArithOp::Mod => {
                if y == 0.0 {
                    return err(ErrorKind::ZeroDivision, span, "float modulo by zero");
                }
                // Python semantics: result has the sign of the divisor.
                Ok(Value::Float(x - (x / y).floor() * y))
            }
        },
        _ => err(
            ErrorKind::Type,
            span,
            format!(
                "unsupported operand types for '{}': {} and {}",
                sym,
                a.type_name(),
                b.type_name()
            ),
        ),
    }
}

/// Python floor division on i64: round toward negative infinity.
fn floor_div_i64(x: i64, y: i64, span: Span) -> Result<i64, crate::error::HelixError> {
    let q = x
        .checked_div(y)
        .ok_or_else(|| crate::error::HelixError::new(ErrorKind::Overflow, span, "integer overflow in '//'"))?;
    let r = x.checked_rem(y).unwrap_or(0);
    if r != 0 && (r < 0) != (y < 0) {
        // Truncation rounded the wrong way; correct toward -inf.
        return q.checked_sub(1).ok_or_else(|| {
            crate::error::HelixError::new(ErrorKind::Overflow, span, "integer overflow in '//'")
        });
    }
    Ok(q)
}

/// Python modulo on i64: the result has the sign of the divisor.
fn mod_i64(x: i64, y: i64, span: Span) -> Result<i64, crate::error::HelixError> {
    if y == -1 || y == 1 {
        return Ok(0);
    }
    let q = floor_div_i64(x, y, span)?;
    let qy = q.checked_mul(y).ok_or_else(|| {
        crate::error::HelixError::new(ErrorKind::Overflow, span, "integer overflow in '%'")
    })?;
    x.checked_sub(qy).ok_or_else(|| {
        crate::error::HelixError::new(ErrorKind::Overflow, span, "integer overflow in '%'")
    })
}

fn compare(op: BinOp, a: &Value, b: &Value, span: Span) -> Result<Value, crate::error::HelixError> {
    let ordering = |ord: std::cmp::Ordering| -> Value {
        use std::cmp::Ordering::*;
        match (op, ord) {
            (BinOp::Lt, Less) | (BinOp::Le, Less) | (BinOp::Le, Equal) | (BinOp::Ge, Greater)
            | (BinOp::Ge, Equal) | (BinOp::Gt, Greater) => Value::Bool(true),
            _ => Value::Bool(false),
        }
    };
    if a.is_handle() && b.is_handle() {
        if let Some(ord) = a.with_str(|x| b.with_str(|y| x.cmp(y))).flatten() {
            return Ok(ordering(ord));
        }
    }
    let x = a.as_f64();
    let y = b.as_f64();
    match (x, y) {
        (Some(x), Some(y)) => {
            // Integer-exact when both are ints, else float compare.
            if let (Some(xi), Some(yi)) = (a.as_i64(), b.as_i64()) {
                Ok(ordering(xi.cmp(&yi)))
            } else {
                Ok(ordering(x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal)))
            }
        }
        _ => err(
            ErrorKind::Type,
            span,
            format!(
                "cannot order '{}' and '{}' with '{}'",
                a.type_name(),
                b.type_name(),
                op.as_str()
            ),
        ),
    }
}

/// Structural equality with Python-style numeric cross-type comparison
/// (1 == 1.0 is true; True == 1 is true). Unlike ordering, equality between
/// different kinds is simply false, not an error.
pub fn values_equal(a: &Value, b: &Value) -> bool {
    if a.is_num() && b.is_num() {
        if a.is_bool() && b.is_bool() {
            return a.0 == b.0;
        }
        if !a.is_double() && !b.is_double() && !a.is_bool() && !b.is_bool() {
            return a.as_i64() == b.as_i64();
        }
        // Any float involvement: f64 comparison (NaN is unequal to itself).
        return a.as_f64() == b.as_f64();
    }
    if a.is_handle() && b.is_handle() {
        let same_kind = a.with_cell(|c| std::mem::discriminant(c))
            == b.with_cell(|c| std::mem::discriminant(c));
        if !same_kind {
            return false;
        }
        if let Some(eq) = a.with_str(|x| b.with_str(|y| x == y)).flatten() {
            return eq;
        }
        if let (Some(x), Some(y)) = (a.as_i64(), b.as_i64()) {
            return x == y;
        }
        if let (Some(x), Some(y)) = (a.with_array(|l| l.to_vec()), b.with_array(|l| l.to_vec())) {
            return x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| p == q);
        }
        let (la, lb) = (a.with_list(|l| l.len()), b.with_list(|l| l.len()));
        if let (Some(la), Some(lb)) = (la, lb) {
            if la != lb {
                return false;
            }
            return (0..la).all(|i| {
                let va = a.with_list(|l| l[i].clone());
                let vb = b.with_list(|l| l[i].clone());
                match (va, vb) {
                    (Some(x), Some(y)) => values_equal(&x, &y),
                    _ => false,
                }
            });
        }
        return false;
    }
    if !a.is_num() && !b.is_num() && !a.is_handle() && !b.is_handle() {
        // None == None; nothing else is left.
        return a.0 == b.0;
    }
    false
}

// ---------------------------------------------------------------------------
// Indexing (shared by evaluator and VM so messages and spans agree)
// ---------------------------------------------------------------------------

/// `obj[index]` for lists and strings.
pub fn index_value(
    obj: &Value,
    idx: &Value,
    span: Span,
) -> Result<Value, crate::error::HelixError> {
    if obj.is_list_cell() {
        return obj
            .with_list(|items| {
                let i = idx.check_index(items.len(), span)?;
                Ok(items[i].clone())
            })
            .expect("is_list_cell checked");
    }
    if obj.is_array_cell() {
        return obj
            .with_array(|items| {
                let i = idx.check_array_index(items.len(), span)?;
                Ok(Value::Float(items[i]))
            })
            .expect("is_array_cell checked");
    }
    if obj.is_handle() {
        if let Some(r) = obj.with_str(|s| {
            let len = s.chars().count();
            idx.check_index(len, span)
                .map(|i| Value::Str(s.chars().nth(i).unwrap().to_string().into()))
        }) {
            return r;
        }
    }
    err(
        ErrorKind::Type,
        span,
        format!("{} is not indexable", obj.type_name()),
    )
}

/// `obj[index] = value`.
pub fn index_assign(
    obj: &Value,
    idx: &Value,
    value: Value,
    span: Span,
) -> Result<(), crate::error::HelixError> {
    if obj.is_array_cell() {
        let v = match value.as_f64() {
            Some(x) => x,
            None => {
                return err(
                    ErrorKind::Type,
                    span,
                    format!("array element must be a number, got {}", value.type_name()),
                )
            }
        };
        return obj
            .with_array_mut(|items| {
                let i = idx.check_array_index(items.len(), span)?;
                items[i] = v;
                Ok(())
            })
            .expect("is_array_cell checked");
    }
    if let Some(r) = obj.with_list_mut(|items| {
        let len = items.len();
        idx.check_index(len, span).map(|i| items[i] = value)
    }) {
        return r;
    }
    err(
        ErrorKind::Type,
        span,
        format!("cannot index-assign into {}", obj.type_name()),
    )
}

// ---------------------------------------------------------------------------
// Formatting (print output) — Python-repr-flavoured
// ---------------------------------------------------------------------------

pub fn format_value(v: &Value) -> String {
    format_inner(v, false)
}

pub fn format_repr(v: &Value) -> String {
    format_inner(v, true)
}

fn format_inner(v: &Value, repr: bool) -> String {
    if v.is_imm_int() {
        return v.imm_int().to_string();
    }
    if v.is_double() {
        return python_repr_float(f64::from_bits(v.0));
    }
    if v.is_bool() {
        return if (v.0 & INT_PAYLOAD) == BOOL_TRUE { "True" } else { "False" }.to_string();
    }
    if v.is_handle() {
        if let Some(s) = v.with_str(|s| s.to_string()) {
            return if repr { format!("'{s}'") } else { s };
        }
        if let Some(items) =
            v.with_list(|l| l.iter().map(|x| format_inner(x, true)).collect::<Vec<String>>())
        {
            return format!("[{}]", items.join(", "));
        }
        if let Some(items) = v.with_array(|l| {
            l.iter().map(|x| python_repr_float(*x)).collect::<Vec<String>>()
        }) {
            return format!("[{}]", items.join(", "));
        }
        if let Some(i) = v.as_i64() {
            return i.to_string();
        }
    }
    "None".to_string()
}

/// Python-style float repr: shortest round-trip digits, switching to
/// scientific notation outside [1e-4, 1e16), with a 2-digit exponent.
pub fn python_repr_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-inf" } else { "inf" }.to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let e_str = format!("{:e}", x); // e.g. "1.5e20", "-2e-7"
    let (mant, exp) = e_str.split_once('e').unwrap();
    let exp10: i32 = exp.parse().unwrap();
    if exp10 < -4 || exp10 >= 16 {
        let sign = if exp10 < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp10.abs())
    } else {
        let s = format!("{x}");
        if s.contains('.') {
            s
        } else {
            format!("{s}.0")
        }
    }
}
