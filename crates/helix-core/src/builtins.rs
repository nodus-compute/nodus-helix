//! Builtins. Kept deliberately small: `print` is the I/O surface; the math
//! helpers exist because the kernel corpus needs them (softmax needs `exp`,
//! contracts need `len`). Both backends call these directly.

use crate::error::{err, ErrorKind};
use crate::span::Span;
use crate::value::Value;
use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

/// Shared print sink; both backends route `print` through one of these so
/// their stdout bytes match exactly.
pub type SharedSink = Rc<RefCell<dyn FnMut(&str)>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinId {
    Len,
    Print,
    Min,
    Max,
    Abs,
    Exp,
    Log,
    Sqrt,
    Zeros,
}

pub const BUILTIN_NAMES: &[(&str, BuiltinId)] = &[
    ("len", BuiltinId::Len),
    ("print", BuiltinId::Print),
    ("min", BuiltinId::Min),
    ("max", BuiltinId::Max),
    ("abs", BuiltinId::Abs),
    ("exp", BuiltinId::Exp),
    ("log", BuiltinId::Log),
    ("sqrt", BuiltinId::Sqrt),
    ("zeros", BuiltinId::Zeros),
];

pub fn lookup(name: &str) -> Option<BuiltinId> {
    // F3: a direct match (length switch + compare) instead of a linear
    // scan over BUILTIN_NAMES on the per-call hot path.
    match name {
        "len" => Some(BuiltinId::Len),
        "print" => Some(BuiltinId::Print),
        "min" => Some(BuiltinId::Min),
        "max" => Some(BuiltinId::Max),
        "abs" => Some(BuiltinId::Abs),
        "exp" => Some(BuiltinId::Exp),
        "log" => Some(BuiltinId::Log),
        "sqrt" => Some(BuiltinId::Sqrt),
        "zeros" => Some(BuiltinId::Zeros),
        _ => None,
    }
}

pub fn name_of(id: BuiltinId) -> &'static str {
    BUILTIN_NAMES
        .iter()
        .find(|(_, i)| *i == id)
        .map(|(n, _)| *n)
        .unwrap()
}

/// Inverse of `id as u8`, for pre-resolved call instructions.
pub fn from_u8(id: u8) -> BuiltinId {
    match id {
        0 => BuiltinId::Len,
        1 => BuiltinId::Print,
        2 => BuiltinId::Min,
        3 => BuiltinId::Max,
        4 => BuiltinId::Abs,
        5 => BuiltinId::Exp,
        6 => BuiltinId::Log,
        7 => BuiltinId::Sqrt,
        _ => BuiltinId::Zeros,
    }
}

/// Arity constraint for a builtin (print is variadic).
pub fn arity_of(id: BuiltinId) -> (usize, usize) {
    match id {
        BuiltinId::Print => (0, usize::MAX),
        BuiltinId::Len => (1, 1),
        BuiltinId::Min | BuiltinId::Max => (2, 2),
        BuiltinId::Abs => (1, 1),
        BuiltinId::Exp | BuiltinId::Log | BuiltinId::Sqrt => (1, 1),
        BuiltinId::Zeros => (1, 1),
    }
}

/// Output sink shared by both backends so stdout bytes match exactly.
/// (See `SharedSink` above.)

pub fn call(
    id: BuiltinId,
    args: &[Value],
    span: Span,
    sink: &SharedSink,
) -> Result<Value, crate::error::HelixError> {
    let (lo, hi) = arity_of(id);
    if args.len() < lo || args.len() > hi {
        let name = name_of(id);
        let expected = if lo == hi {
            format!("{lo}")
        } else {
            format!("at least {lo}")
        };
        return err(
            ErrorKind::Type,
            span,
            format!("{name}() takes {expected} argument(s), found {}", args.len()),
        );
    }
    match id {
        BuiltinId::Len => {
            if let Some(n) = args[0].with_list(|items| items.len() as i64) {
                Ok(Value::Int(n))
            } else if let Some(n) = args[0].with_array(|items| items.len() as i64) {
                Ok(Value::Int(n))
            } else if let Some(n) = args[0].with_str(|s| s.chars().count() as i64) {
                Ok(Value::Int(n))
            } else {
                err(
                    ErrorKind::Type,
                    span,
                    format!("len() expects a list, array, or str, got {}", args[0].type_name()),
                )
            }
        }
        BuiltinId::Zeros => {
            let n = match args[0].as_i64() {
                Some(n) => n,
                None => {
                    return err(
                        ErrorKind::Type,
                        span,
                        format!("zeros() expects an int length, got {}", args[0].type_name()),
                    )
                }
            };
            if n < 0 {
                return err(
                    ErrorKind::Type,
                    span,
                    format!("zeros() length must be non-negative, got {n}"),
                );
            }
            Ok(Value::array(vec![0.0; n as usize]))
        }
        BuiltinId::Print => {
            let line = args
                .iter()
                .map(crate::value::format_value)
                .collect::<Vec<_>>()
                .join(" ");
            (sink.borrow_mut())(&format!("{line}\n"));
            Ok(Value::None)
        }
        BuiltinId::Min => min_max(args, span, true),
        BuiltinId::Max => min_max(args, span, false),
        BuiltinId::Abs => match args[0].as_i64() {
            Some(i) => match i.checked_abs() {
                Some(r) => Ok(Value::Int(r)),
                None => err(ErrorKind::Overflow, span, "integer overflow in abs()"),
            },
            None => match args[0].as_f64() {
                Some(x) => Ok(Value::Float(x.abs())),
                None => err(
                    ErrorKind::Type,
                    span,
                    format!("abs() expects a number, got {}", args[0].type_name()),
                ),
            },
        },
        BuiltinId::Exp => match args[0].as_f64() {
            Some(x) => {
                let r = x.exp();
                if r.is_infinite() {
                    return err(ErrorKind::Overflow, span, "math range error in exp()");
                }
                Ok(Value::Float(r))
            }
            None => err(
                ErrorKind::Type,
                span,
                format!("exp() expects a number, got {}", args[0].type_name()),
            ),
        },
        BuiltinId::Log => match args[0].as_f64() {
            Some(x) if x <= 0.0 => err(ErrorKind::Type, span, "math domain error in log()"),
            Some(x) => Ok(Value::Float(x.ln())),
            None => err(
                ErrorKind::Type,
                span,
                format!("log() expects a number, got {}", args[0].type_name()),
            ),
        },
        BuiltinId::Sqrt => match args[0].as_f64() {
            Some(x) if x < 0.0 => err(ErrorKind::Type, span, "math domain error in sqrt()"),
            Some(x) => Ok(Value::Float(x.sqrt())),
            None => err(
                ErrorKind::Type,
                span,
                format!("sqrt() expects a number, got {}", args[0].type_name()),
            ),
        },
    }
}

fn min_max(args: &[Value], span: Span, want_min: bool) -> Result<Value, crate::error::HelixError> {
    let (a, b) = (&args[0], &args[1]);
    let name = if want_min { "min" } else { "max" };
    let (x, y) = match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => (x, y),
        _ => {
            return err(
                ErrorKind::Type,
                span,
                format!("{}() expects numbers, got {} and {}", name, a.type_name(), b.type_name()),
            )
        }
    };
    let _ = (x, y);
    // Integer-exact when both are ints; otherwise float compare. The chosen
    // operand is returned as-is (so min(1, 2.5) is the int 1, as in Python).
    let pick_a = if let (Some(xi), Some(yi)) = (a.as_i64(), b.as_i64()) {
        if want_min {
            xi <= yi
        } else {
            xi >= yi
        }
    } else if want_min {
        x <= y
    } else {
        x >= y
    };
    Ok(if pick_a { a.clone() } else { b.clone() })
}

/// Format a value the way the disassembler and error messages show it.
pub fn debug_value(v: &Value) -> String {
    let mut s = String::new();
    let _ = write!(s, "{}", crate::value::format_repr(v));
    s
}
