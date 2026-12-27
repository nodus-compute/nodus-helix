//! Runtime values and shared numeric semantics.
//!
//! The tree-walking evaluator and the stack VM both call the helpers in this
//! module, which is what makes differential agreement possible: there is one
//! implementation of Braid arithmetic, comparison, and formatting, not two.

use crate::ast::{BinOp, UnOp};
use crate::error::{err, ErrorKind};
use crate::span::Span;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Clone, Debug)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Rc<str>),
    /// Lists have Python-style reference semantics: assignment aliases,
    /// index assignment mutates. `old(x)` snapshots with a deep copy.
    List(Rc<RefCell<Vec<Value>>>),
    None,
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Bool(_) => "bool",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::None => "None",
        }
    }

    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(items)))
    }

    /// Strict truthiness: control flow and boolean operators require actual
    /// booleans. This is a deliberate deviation from Python (documented in
    /// the README): the typed core shows through the Python-shaped surface.
    pub fn expect_bool(&self, span: Span, context: &str) -> Result<bool, crate::error::BraidError> {
        match self {
            Value::Bool(b) => Ok(*b),
            other => err(
                ErrorKind::Type,
                span,
                format!("{context} must be a bool, got {}", other.type_name()),
            ),
        }
    }

    /// Coerce Int/Bool to i64 (Bool acts as 0/1, as in Python).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(v) => Some(*v as f64),
            Value::Float(v) => Some(*v),
            Value::Bool(b) => Some(*b as i64 as f64),
            _ => None,
        }
    }

    /// Validate a list index: Int (or Bool) within [0, len).
    pub fn check_index(&self, len: usize, span: Span) -> Result<usize, crate::error::BraidError> {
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

    /// Deep copy: lists are recursively duplicated so `old(x)` snapshots are
    /// immune to later mutation. Scalars are copied.
    pub fn deep_clone(&self) -> Value {
        match self {
            Value::List(rc) => {
                let items: Vec<Value> = rc.borrow().iter().map(|v| v.deep_clone()).collect();
                Value::list(items)
            }
            other => other.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Binary operations
// ---------------------------------------------------------------------------

/// Apply a binary operator to two evaluated values.
///
/// `And`, `Or`, and `Implies` require both operands pre-evaluated; the
/// interpreter and VM implement short-circuiting on top of these arms.
pub fn binop(op: BinOp, a: &Value, b: &Value, span: Span) -> Result<Value, crate::error::BraidError> {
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

pub fn unary(op: UnOp, a: &Value, span: Span) -> Result<Value, crate::error::BraidError> {
    match op {
        UnOp::Not => {
            let b = a.expect_bool(span, "operand of 'not'")?;
            Ok(Value::Bool(!b))
        }
        UnOp::Neg => match a {
            Value::Int(v) => match v.checked_neg() {
                Some(r) => Ok(Value::Int(r)),
                None => overflow(span, "-"),
            },
            Value::Float(v) => Ok(Value::Float(-v)),
            Value::Bool(b) => Ok(Value::Int(-(*b as i64))),
            other => err(
                ErrorKind::Type,
                span,
                format!("unary '-' expects a number, got {}", other.type_name()),
            ),
        },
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

fn overflow(span: Span, op: &str) -> Result<Value, crate::error::BraidError> {
    err(
        ErrorKind::Overflow,
        span,
        format!("integer overflow in '{op}' (values are 64-bit; there is no arbitrary-precision promotion)"),
    )
}

fn arith(a: &Value, b: &Value, span: Span, op: ArithOp) -> Result<Value, crate::error::BraidError> {
    let sym = op.symbol();
    match (a, b) {
        // String/string and list/list concatenation.
        (Value::Str(x), Value::Str(y)) if matches!(op, ArithOp::Add) => {
            let mut s = String::with_capacity(x.len() + y.len());
            s.push_str(x);
            s.push_str(y);
            Ok(Value::Str(s.into()))
        }
        (Value::List(x), Value::List(y)) if matches!(op, ArithOp::Add) => {
            let mut items = x.borrow().clone();
            items.extend(y.borrow().iter().cloned());
            Ok(Value::list(items))
        }
        // List replication: [0.0] * n. Elements are aliased, as in Python.
        (Value::List(x), _) | (_, Value::List(x)) if matches!(op, ArithOp::Mul) => {
            let n = match (a, b) {
                (_, Value::List(_)) => a.as_i64(),
                _ => b.as_i64(),
            };
            let n = match n {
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
                        format!("list replication requires an int count, got '{}'", {
                            if matches!(b, Value::List(_)) { a.type_name() } else { b.type_name() }
                        }),
                    )
                }
            };
            let items = if x.borrow().is_empty() {
                Vec::new()
            } else {
                let elem = x.borrow()[0].clone();
                vec![elem; n]
            };
            Ok(Value::list(items))
        }
        _ => numeric_arith(a, b, span, op, sym),
    }
}

fn numeric_arith(
    a: &Value,
    b: &Value,
    span: Span,
    op: ArithOp,
    sym: &str,
) -> Result<Value, crate::error::BraidError> {
    // Integer path when both sides are ints/bools; otherwise float.
    let ai = a.as_i64();
    let bi = b.as_i64();
    if let (Some(x), Some(y)) = (ai, bi) {
        return match op {
            ArithOp::Add => x
                .checked_add(y)
                .map(Value::Int)
                .ok_or_else(|| crate::error::BraidError::new(ErrorKind::Overflow, span, format!("integer overflow in '{sym}'"))),
            ArithOp::Sub => x
                .checked_sub(y)
                .map(Value::Int)
                .ok_or_else(|| crate::error::BraidError::new(ErrorKind::Overflow, span, format!("integer overflow in '{sym}'"))),
            ArithOp::Mul => x
                .checked_mul(y)
                .map(Value::Int)
                .ok_or_else(|| crate::error::BraidError::new(ErrorKind::Overflow, span, format!("integer overflow in '{sym}'"))),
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
fn floor_div_i64(x: i64, y: i64, span: Span) -> Result<i64, crate::error::BraidError> {
    let q = x
        .checked_div(y)
        .ok_or_else(|| crate::error::BraidError::new(ErrorKind::Overflow, span, "integer overflow in '//'"))?;
    let r = x.checked_rem(y).unwrap_or(0);
    if r != 0 && (r < 0) != (y < 0) {
        // Truncation rounded the wrong way; correct toward -inf.
        return q.checked_sub(1).ok_or_else(|| {
            crate::error::BraidError::new(ErrorKind::Overflow, span, "integer overflow in '//'")
        });
    }
    Ok(q)
}

/// Python modulo on i64: the result has the sign of the divisor.
fn mod_i64(x: i64, y: i64, span: Span) -> Result<i64, crate::error::BraidError> {
    if y == -1 || y == 1 {
        return Ok(0);
    }
    let q = floor_div_i64(x, y, span)?;
    let qy = q.checked_mul(y).ok_or_else(|| {
        crate::error::BraidError::new(ErrorKind::Overflow, span, "integer overflow in '%'")
    })?;
    x.checked_sub(qy).ok_or_else(|| {
        crate::error::BraidError::new(ErrorKind::Overflow, span, "integer overflow in '%'")
    })
}

fn compare(op: BinOp, a: &Value, b: &Value, span: Span) -> Result<Value, crate::error::BraidError> {
    let ordering = |ord: std::cmp::Ordering| -> Value {
        use std::cmp::Ordering::*;
        match (op, ord) {
            (BinOp::Lt, Less) | (BinOp::Le, Less) | (BinOp::Le, Equal) | (BinOp::Ge, Greater)
            | (BinOp::Ge, Equal) | (BinOp::Gt, Greater) => Value::Bool(true),
            _ => Value::Bool(false),
        }
    };
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => Ok(ordering(x.as_ref().cmp(y.as_ref()))),
        _ => {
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
    }
}

/// Structural equality with Python-style numeric cross-type comparison
/// (1 == 1.0 is true; True == 1 is true). Unlike ordering, equality between
/// different kinds is simply false, not an error.
pub fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(_), Value::Float(_))
        | (Value::Float(_), Value::Int(_))
        | (Value::Bool(_), Value::Float(_))
        | (Value::Float(_), Value::Bool(_))
        | (Value::Int(_), Value::Bool(_))
        | (Value::Bool(_), Value::Int(_)) => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::None, Value::None) => true,
        (Value::List(x), Value::List(y)) => {
            let xs = x.borrow();
            let ys = y.borrow();
            xs.len() == ys.len() && xs.iter().zip(ys.iter()).all(|(p, q)| values_equal(p, q))
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Indexing (shared by evaluator and VM so messages and spans agree)
// ---------------------------------------------------------------------------

/// `obj[index]` for lists and strings.
pub fn index_value(
    obj: &Value,
    idx: &Value,
    span: Span,
) -> Result<Value, crate::error::BraidError> {
    match obj {
        Value::List(items) => {
            let len = items.borrow().len();
            let i = idx.check_index(len, span)?;
            Ok(items.borrow()[i].clone())
        }
        Value::Str(s) => {
            let len = s.chars().count();
            let i = idx.check_index(len, span)?;
            Ok(Value::Str(s.chars().nth(i).unwrap().to_string().into()))
        }
        other => err(
            ErrorKind::Type,
            span,
            format!("{} is not indexable", other.type_name()),
        ),
    }
}

/// `obj[index] = value`.
pub fn index_assign(
    obj: &Value,
    idx: &Value,
    value: Value,
    span: Span,
) -> Result<(), crate::error::BraidError> {
    match obj {
        Value::List(items) => {
            let len = items.borrow().len();
            let i = idx.check_index(len, span)?;
            items.borrow_mut()[i] = value;
            Ok(())
        }
        other => err(
            ErrorKind::Type,
            span,
            format!("cannot index-assign into {}", other.type_name()),
        ),
    }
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
    match v {
        Value::Int(i) => i.to_string(),
        Value::Float(f) => python_repr_float(*f),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::None => "None".to_string(),
        Value::Str(s) => {
            if repr {
                format!("'{s}'")
            } else {
                s.to_string()
            }
        }
        Value::List(items) => {
            let inner: Vec<String> = items.borrow().iter().map(|x| format_inner(x, true)).collect();
            format!("[{}]", inner.join(", "))
        }
    }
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
