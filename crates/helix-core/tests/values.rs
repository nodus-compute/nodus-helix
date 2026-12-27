//! Value semantics tests: the numeric kernel both backends share.
//! Python floor-division and modulo corners are pinned here explicitly.

use helix_core::ast::BinOp;
use helix_core::error::ErrorKind;
use helix_core::span::Span;
use helix_core::value::{self, python_repr_float, values_equal, Value};

fn s() -> Span {
    Span::ZERO
}

fn bin(op: BinOp, a: Value, b: Value) -> Result<Value, helix_core::HelixError> {
    value::binop(op, &a, &b, s())
}

fn i(v: i64) -> Value {
    Value::Int(v)
}

fn f(v: f64) -> Value {
    Value::Float(v)
}

#[test]
fn integer_arithmetic_and_overflow() {
    assert!(matches!(bin(BinOp::Add, i(2), i(3)), Ok(Value::Int(5))));
    assert!(matches!(bin(BinOp::Mul, i(-4), i(6)), Ok(Value::Int(-24))));
    let e = bin(BinOp::Add, i(i64::MAX), i(1)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Overflow);
    let e = bin(BinOp::Mul, i(i64::MIN), i(-1)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Overflow);
}

#[test]
fn true_division_is_always_float() {
    assert!(matches!(bin(BinOp::Div, i(7), i(2)), Ok(Value::Float(x)) if x == 3.5));
    assert!(matches!(bin(BinOp::Div, i(6), i(2)), Ok(Value::Float(x)) if x == 3.0));
    assert!(matches!(bin(BinOp::Div, i(7), f(2.0)), Ok(Value::Float(x)) if x == 3.5));
    let e = bin(BinOp::Div, i(1), i(0)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::ZeroDivision);
    let e = bin(BinOp::Div, f(1.0), f(0.0)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::ZeroDivision);
}

#[test]
fn floor_division_matches_python() {
    // (a, b, python result)
    for (a, b, expect) in [
        (7, 2, 3),
        (-7, 2, -4),
        (7, -2, -4),
        (-7, -2, 3),
        (6, 3, 2),
        (-6, 3, -2),
        (i64::MIN + 1, 2, -(i64::MAX / 2) - 1),
    ] {
        match bin(BinOp::FloorDiv, i(a), i(b)) {
            Ok(Value::Int(v)) => assert_eq!(v, expect, "{a} // {b}"),
            other => panic!("{a} // {b}: {other:?}"),
        }
    }
    let e = bin(BinOp::FloorDiv, i(i64::MIN), i(-1)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Overflow);
    assert!(matches!(bin(BinOp::FloorDiv, f(7.5), f(2.0)), Ok(Value::Float(x)) if x == 3.0));
    assert!(matches!(bin(BinOp::FloorDiv, f(-7.5), f(2.0)), Ok(Value::Float(x)) if x == -4.0));
}

#[test]
fn modulo_matches_python_sign_rules() {
    for (a, b, expect) in [(-7, 2, 1), (7, -2, -1), (-7, -2, -1), (7, 2, 1), (6, 3, 0)] {
        match bin(BinOp::Mod, i(a), i(b)) {
            Ok(Value::Int(v)) => assert_eq!(v, expect, "{a} % {b}"),
            other => panic!("{a} % {b}: {other:?}"),
        }
    }
    // i64::MIN % -1 == 0 in Python semantics.
    assert!(matches!(bin(BinOp::Mod, i(i64::MIN), i(-1)), Ok(Value::Int(0))));
    assert!(matches!(bin(BinOp::Mod, f(-5.5), f(2.0)), Ok(Value::Float(x)) if (x - 0.5).abs() < 1e-15));
    assert!(matches!(bin(BinOp::Mod, f(5.5), f(-2.0)), Ok(Value::Float(x)) if (x + 0.5).abs() < 1e-15));
}

#[test]
fn mixed_promotion_and_bool_coercion() {
    assert!(matches!(bin(BinOp::Add, i(1), f(0.5)), Ok(Value::Float(x)) if x == 1.5));
    assert!(matches!(bin(BinOp::Add, Value::Bool(true), i(1)), Ok(Value::Int(2))));
    assert!(matches!(bin(BinOp::Mul, Value::Bool(true), f(2.5)), Ok(Value::Float(x)) if x == 2.5));
}

#[test]
fn comparisons_and_equality() {
    assert!(matches!(bin(BinOp::Lt, i(1), i(2)), Ok(Value::Bool(true))));
    assert!(matches!(bin(BinOp::Eq, i(1), f(1.0)), Ok(Value::Bool(true))));
    assert!(matches!(bin(BinOp::Eq, Value::Bool(true), i(1)), Ok(Value::Bool(true))));
    assert!(values_equal(&i(1), &f(1.0)));
    assert!(!values_equal(&i(1), &Value::Str("1".into())));
    let a = Value::list(vec![i(1), f(2.0)]);
    let b = Value::list(vec![i(1), f(2.0)]);
    assert!(values_equal(&a, &b));
    // Ordering across kinds is an error; equality is just false.
    assert!(bin(BinOp::Lt, i(1), Value::Str("a".into())).is_err());
}

#[test]
fn list_concat_replication_and_indexing() {
    let a = Value::list(vec![i(1)]);
    let b = Value::list(vec![i(2), i(3)]);
    let c = bin(BinOp::Add, a.clone(), b.clone()).unwrap();
    let Value::List(items) = &c else { panic!() };
    assert_eq!(items.borrow().len(), 3);

    let zero = Value::list(vec![f(0.0)]);
    let rep = bin(BinOp::Mul, zero, i(4)).unwrap();
    let Value::List(items) = &rep else { panic!() };
    assert_eq!(items.borrow().len(), 4);

    let idx = value::index_value(&rep, &i(2), s()).unwrap();
    assert!(matches!(idx, Value::Float(x) if x == 0.0));
    let e = value::index_value(&rep, &i(4), s()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::IndexBounds);
    assert!(e.message.contains("out of bounds for length 4"));
    let e = value::index_value(&rep, &i(-1), s()).unwrap_err();
    assert_eq!(e.kind, ErrorKind::IndexBounds);
}

#[test]
fn float_repr_matches_python_style() {
    assert_eq!(python_repr_float(1.0), "1.0");
    assert_eq!(python_repr_float(-0.5), "-0.5");
    assert_eq!(python_repr_float(0.30000000000000004), "0.30000000000000004");
    assert_eq!(python_repr_float(1e20), "1e+20");
    assert_eq!(python_repr_float(1.5e20), "1.5e+20");
    assert_eq!(python_repr_float(1e16), "1e+16");
    assert_eq!(python_repr_float(1e15), "1000000000000000.0");
    assert_eq!(python_repr_float(1e-4), "0.0001");
    assert_eq!(python_repr_float(1e-5), "1e-05");
    assert_eq!(python_repr_float(-0.0), "-0.0");
    assert_eq!(python_repr_float(f64::INFINITY), "inf");
    assert_eq!(python_repr_float(f64::NAN), "nan");
}

#[test]
fn formatting_matches_python_print() {
    assert_eq!(value::format_value(&i(42)), "42");
    assert_eq!(value::format_value(&Value::Bool(true)), "True");
    assert_eq!(value::format_value(&Value::None), "None");
    assert_eq!(value::format_value(&f(2.5)), "2.5");
    assert_eq!(
        value::format_value(&Value::list(vec![i(1), Value::Str("a".into()), f(2.0)])),
        "[1, 'a', 2.0]"
    );
}

#[test]
fn deep_clone_snapshots_lists() {
    let orig = Value::list(vec![i(1), Value::list(vec![i(2)])]);
    let snap = orig.deep_clone();
    // Mutate the original through the shared handle.
    {
        let Value::List(items) = &orig else { panic!("orig is a list") };
        items.borrow_mut()[0] = i(99);
        let inner = {
            let b = items.borrow();
            match &b[1] {
                Value::List(inner) => inner.clone(),
                other => panic!("nested list: {other:?}"),
            }
        };
        inner.borrow_mut()[0] = i(42);
    }
    let Value::List(snap_items) = &snap else { panic!("snap is a list") };
    assert!(matches!(snap_items.borrow()[0], Value::Int(1)));
    let snap_inner = {
        let b = snap_items.borrow();
        match &b[1] {
            Value::List(inner) => inner.clone(),
            other => panic!("nested snap list: {other:?}"),
        }
    };
    assert!(matches!(snap_inner.borrow()[0], Value::Int(2)));
}
