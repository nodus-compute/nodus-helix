//! D1: dense typed arrays — surface, semantics, errors, and backend
//! agreement (evaluator, VM, and the native path with the VM fallback).

mod common;

use common::run_backend;
use helix_core::Backend;

fn both(src: &str) -> String {
    let i = run_backend(src, Backend::Interp);
    let v = run_backend(src, Backend::Vm);
    assert_eq!(i, v, "evaluator and VM disagree on:\n{src}");
    i.unwrap_or_else(|e| panic!("program failed:\n{src}\n{e}"))
}

#[test]
fn zeros_len_index_assign_print() {
    let out = both(
        "a = zeros(4)\na[0] = 1.5\na[1] = 2\na[2] = a[0] + a[1]\nprint(len(a))\nprint(a)\nprint(a[2])\n",
    );
    assert_eq!(out, "4\n[1.5, 2.0, 3.5, 0.0]\n3.5\n");
}

#[test]
fn zero_length_array() {
    let out = both("a = zeros(0)\nprint(len(a))\nprint(a)\n");
    assert_eq!(out, "0\n[]\n");
}

#[test]
fn arrays_alias_and_compare_by_value() {
    let out = both(
        "a = zeros(3)\nb = a\nb[1] = 7.5\nprint(a)\nprint(a == b)\nprint(a == zeros(3))\n",
    );
    assert_eq!(out, "[0.0, 7.5, 0.0]\nTrue\nFalse\n");
}

#[test]
fn array_bounds_errors_match_between_backends() {
    for (src, needle) in [
        ("a = zeros(3)\nprint(a[3])\n", "array index 3 is out of bounds for length 3"),
        ("a = zeros(3)\nprint(a[-1])\n", "array index -1 is negative; indices run from 0 to 2"),
        ("a = zeros(3)\na[3] = 1.0\n", "array index 3 is out of bounds for length 3"),
        ("a = zeros(3)\nprint(a[1.5])\n", "array index must be an int, got float"),
        ("a = zeros(3)\na[0] = \"x\"\n", "array element must be a number, got str"),
        ("print(zeros(-1))\n", "zeros() length must be non-negative, got -1"),
        ("print(zeros(1.5))\n", "zeros() expects an int length, got float"),
        ("a = zeros(2)\nprint(a + a)\n", "unsupported operand"),
        ("a = zeros(2)\nprint(a * 2)\n", "unsupported operand"),
    ] {
        let i = run_backend(src, Backend::Interp);
        let v = run_backend(src, Backend::Vm);
        assert_eq!(i, v, "error text differs on:\n{src}");
        let e = i.unwrap_err();
        assert!(e.contains(needle), "expected {needle:?} in:\n{e}");
    }
}

#[test]
fn array_contracts_discharge_and_check() {
    let out = both(
        "@requires(len(a) == n and len(b) == n and n >= 0)\n@ensures(result == sum(i, 0, n, a[i] * b[i]))\ndef dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = zeros(4)\nys = zeros(4)\ni = 0\nwhile i < 4:\n    xs[i] = i * 1.0\n    ys[i] = 2.0\n    i = i + 1\nprint(dot(xs, ys, 4))\n",
    );
    assert_eq!(out, "12.0\n");
    // A violated array requires is caught at the call boundary.
    let bad_src = "@requires(len(a) == n)\ndef f(a, n):\n    return n\n\nprint(f(zeros(2), 3))\n";
    let bad_i = run_backend(bad_src, Backend::Interp).unwrap_err();
    let bad_v = run_backend(bad_src, Backend::Vm).unwrap_err();
    assert_eq!(bad_i, bad_v);
    assert!(bad_i.contains("requires"), "{bad_i}");
}

#[test]
fn array_forall_ensures_checks() {
    let out = both(
        "@requires(len(a) == n and n >= 0)\n@ensures(forall(i, 0, n, result[i] == a[i] * 2.0))\ndef scale(a, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nxs = zeros(3)\nxs[0] = 1.0\nxs[1] = -2.0\nxs[2] = 0.5\nprint(scale(xs, 3))\n",
    );
    assert_eq!(out, "[2.0, -4.0, 1.0]\n");
}

#[test]
fn heap_layout_includes_arrays() {
    assert!(helix_core::value::heap_layout_ok());
}

#[test]
fn d5_helpers_match_scalar_loops_bit_for_bit() {
    use helix_core::value::Value;
    let mut res = [0u64; 2];

    // relu: exact max(x, 0.0) over the raw buffer; negative zero and
    // negative inputs become 0.0, positive values pass through.
    let xs = Value::array(vec![-1.0, 0.0, 2.5, -0.0, 3.0]);
    let out = Value::array(vec![9.0; 5]);
    let rc = helix_core::native::helix_rt_relu_array(
        xs.to_bits(),
        out.to_bits(),
        Value::Int(0).to_bits(),
        Value::Int(5).to_bits(),
        res.as_mut_ptr(),
    );
    assert_eq!(rc, 0);
    assert_eq!(
        out.with_array(|a| a.to_vec()).unwrap(),
        vec![0.0, 0.0, 2.5, 0.0, 3.0]
    );
    assert_eq!(res[0], Value::Int(5).to_bits());
    // Bail on a list (not an array), on a negative bound, and on a short
    // output buffer.
    let list = Value::list(vec![Value::Float(1.0)]);
    assert_eq!(
        helix_core::native::helix_rt_relu_array(
            list.to_bits(),
            out.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(1).to_bits(),
            res.as_mut_ptr()
        ),
        1
    );
    assert_eq!(
        helix_core::native::helix_rt_relu_array(
            xs.to_bits(),
            out.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(-1).to_bits(),
            res.as_mut_ptr()
        ),
        1
    );
    let short = Value::array(vec![0.0; 2]);
    assert_eq!(
        helix_core::native::helix_rt_relu_array(
            xs.to_bits(),
            short.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(5).to_bits(),
            res.as_mut_ptr()
        ),
        1
    );

    // matmul: blocked 4x4 i-k-j over row arrays; compare with the scalar
    // triple loop's k-order accumulation, bit for bit.
    let n = 5usize;
    let a_rows: Vec<Vec<f64>> = (0..n)
        .map(|r| (0..n).map(|c| ((r * n + c) % 7) as f64 * 0.5).collect())
        .collect();
    let b_rows: Vec<Vec<f64>> = (0..n)
        .map(|r| (0..n).map(|c| ((r + c) % 5) as f64 * 0.25).collect())
        .collect();
    let a = Value::list(a_rows.iter().map(|r| Value::array(r.clone())).collect());
    let b = Value::list(b_rows.iter().map(|r| Value::array(r.clone())).collect());
    let rc = helix_core::native::helix_rt_matmul_array(
        a.to_bits(),
        b.to_bits(),
        Value::Int(n as i64).to_bits(),
        res.as_mut_ptr(),
    );
    assert_eq!(rc, 0);
    let result = unsafe { Value::from_bits(res[0]) };
    assert_eq!(res[1], Value::Int(n as i64).to_bits());
    let mut expected = vec![vec![0.0f64; n]; n];
    for r in 0..n {
        for c in 0..n {
            let mut cell = 0.0f64;
            for k in 0..n {
                cell = cell + a_rows[r][k] * b_rows[k][c];
            }
            expected[r][c] = cell;
        }
    }
    let got: Vec<Vec<f64>> = result
        .with_list(|rows| {
            rows.iter()
                .map(|row| row.with_array(|r| r.to_vec()).unwrap())
                .collect()
        })
        .unwrap();
    for r in 0..n {
        for c in 0..n {
            assert_eq!(
                got[r][c].to_bits(),
                expected[r][c].to_bits(),
                "matmul cell ({r},{c}) differs"
            );
        }
    }
    // Bail when the rows are lists rather than arrays.
    let list_rows = Value::list(vec![Value::list(vec![Value::Float(1.0)])]);
    assert_eq!(
        helix_core::native::helix_rt_matmul_array(
            list_rows.to_bits(),
            list_rows.to_bits(),
            Value::Int(1).to_bits(),
            res.as_mut_ptr()
        ),
        1
    );

    // softmax: max scan + exp sum + normalize in the scalar loop's order.
    let xs = Value::array(vec![-1.4, -0.3, 0.8, 1.9, -0.7, 0.2, 1.3, -1.1]);
    let rc = helix_core::native::helix_rt_softmax_array(
        xs.to_bits(),
        Value::Int(8).to_bits(),
        res.as_mut_ptr(),
    );
    assert_eq!(rc, 0);
    let out = unsafe { Value::from_bits(res[0]) };
    assert_eq!(res[1], Value::Int(8).to_bits());
    let got = out.with_array(|a| a.to_vec()).unwrap();
    let raw = xs.with_array(|a| a.to_vec()).unwrap();
    let mut m = raw[0];
    for &x in &raw[1..] {
        if x > m {
            m = x;
        }
    }
    let mut s = 0.0f64;
    for &x in &raw {
        s = s + (x - m).exp();
    }
    for i in 0..8 {
        let want = (raw[i] - m).exp() / s;
        assert_eq!(got[i].to_bits(), want.to_bits(), "softmax[{i}] differs");
    }
    // Bail on n < 1 (the scalar loop's xs[0] would error) and on a list.
    assert_eq!(
        helix_core::native::helix_rt_softmax_array(
            xs.to_bits(),
            Value::Int(0).to_bits(),
            res.as_mut_ptr()
        ),
        1
    );
    let list = Value::list(vec![Value::Float(1.0)]);
    assert_eq!(
        helix_core::native::helix_rt_softmax_array(
            list.to_bits(),
            Value::Int(1).to_bits(),
            res.as_mut_ptr()
        ),
        1
    );
}

#[test]
fn d5_exp_approx_is_documented_tolerance_class() {
    // E3/F1: the vector exp approximation (degree-10 Taylor after range
    // reduction) is within 3e-13 relative error of libm exp over the
    // softmax range (x - m <= 0), inside the 1e-12 tolerance gate.
    let mut worst_rel = 0.0f64;
    let mut worst_x = 0.0;
    let mut x = -700.0f64;
    while x <= 0.0 {
        let a = helix_core::native::exp_approx(x);
        let b = x.exp();
        if b > 0.0 {
            let rel = (a - b).abs() / b;
            if rel > worst_rel {
                worst_rel = rel;
                worst_x = x;
            }
        }
        x += 0.00037;
    }
    assert!(
        worst_rel < 1e-12,
        "exp_approx max relative error {worst_rel:.3e} at x={worst_x}"
    );
    // Below the underflow threshold the approximation returns 0.0, like
    // the scalar exp.
    assert_eq!(helix_core::native::exp_approx(-746.0), 0.0);
    assert_eq!(helix_core::native::exp_approx(-1000.0), 0.0);
}
