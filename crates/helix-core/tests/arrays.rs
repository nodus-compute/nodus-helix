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
fn k2_list_elementwise_helper_matches_scalar_loops_bit_for_bit() {
    // K2: the raw-buffer elementwise helper over list storage. A list of
    // floats stores raw double bits in its Value buffer, so the same exact
    // loop runs over it; every op must match the scalar loop bit for bit,
    // mixed list/array inputs work, and every bail (non-float element,
    // zero divisor, short list, borrowed, non-double scalar, list output
    // without the plan) leaves the output untouched.
    use helix_core::value::Value;
    let canon = |x: f64| {
        if x.is_nan() {
            f64::from_bits(helix_core::value::BITS_POS_NAN)
        } else {
            x
        }
    };
    let xs = [1.5, -2.25, 0.5, 3.0, -0.5];
    let ys = [2.0, 4.0, -1.0, 3.0, 8.0];
    let list_of = |v: &[f64]| Value::list(v.iter().map(|x| Value::Float(*x)).collect());
    let a = list_of(&xs);
    let b = list_of(&ys);
    let mut res = [0u64; 2];
    let call_list = |op: u64, a: &Value, b: &Value, s: f64, out: &Value, res: &mut [u64; 2]| {
        helix_core::native::helix_rt_ew_list(
            op,
            a.to_bits(),
            b.to_bits(),
            Value::Float(s).to_bits(),
            out.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(5).to_bits(),
            res.as_mut_ptr(),
        )
    };
    let expect = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> {
        (0..5)
            .map(|i| {
                let r = canon(f(canon(xs[i]), canon(ys[i])));
                if (r.to_bits() >> 48) == 0xFFFF {
                    f64::from_bits(helix_core::value::BITS_POS_NAN)
                } else {
                    r
                }
            })
            .collect()
    };
    for (op, f) in [
        (0u64, Box::new(|x: f64, _y: f64| x) as Box<dyn Fn(f64, f64) -> f64>),
        (1, Box::new(|x, _| -x)),
        (2, Box::new(|x, y| x + y)),
        (3, Box::new(|x, y| x - y)),
        (4, Box::new(|x, y| x * y)),
        (5, Box::new(|x, y| x / y)),
        (6, Box::new(|x, _| x + 2.5)),
        (7, Box::new(|x, _| x - 2.5)),
        (8, Box::new(|x, _| x * 2.5)),
        (9, Box::new(|x, _| x / 2.5)),
        (10, Box::new(|x, _| 2.5 + x)),
        (11, Box::new(|x, _| 2.5 - x)),
        (12, Box::new(|x, _| 2.5 * x)),
        (13, Box::new(|x, _| 2.5 / x)),
        (14, Box::new(|x, y| x * 2.5 + y)),
        (15, Box::new(|x, y| x + y * 2.5)),
    ] {
        let out = list_of(&[7.0; 5]);
        let rc = call_list(op, &a, &b, 2.5, &out, &mut res);
        assert_eq!(rc, 0, "op {op} should take the list fast path");
        let got = out.with_list(|l| {
            l.iter()
                .map(|v| v.as_f64().unwrap())
                .collect::<Vec<f64>>()
        }).unwrap();
        let want = expect(&*f);
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.to_bits(), w.to_bits(), "op {op}: {g} vs {w}");
        }
        assert_eq!(res[0], Value::Int(5).to_bits());
        // Mixed: array input a, list input b, list output.
        let a_arr = Value::array(xs.to_vec());
        let out_m = list_of(&[7.0; 5]);
        let rc = call_list(op, &a_arr, &b, 2.5, &out_m, &mut res);
        assert_eq!(rc, 0, "op {op} mixed inputs");
        let got_m = out_m.with_list(|l| {
            l.iter().map(|v| v.as_f64().unwrap()).collect::<Vec<f64>>()
        }).unwrap();
        for (g, w) in got_m.iter().zip(want.iter()) {
            assert_eq!(g.to_bits(), w.to_bits(), "op {op} mixed: {g} vs {w}");
        }
    }
    // In-place: out and a are the same list handle (fresh local list).
    let out_ip = list_of(&xs);
    let rc = call_list(8, &out_ip, &b, 2.0, &out_ip, &mut res);
    assert_eq!(rc, 0);
    let got_ip = out_ip.with_list(|l| {
        l.iter().map(|v| v.as_f64().unwrap()).collect::<Vec<f64>>()
    }).unwrap();
    let want_ip: Vec<f64> = xs.iter().map(|x| x * 2.0).collect();
    for (g, w) in got_ip.iter().zip(want_ip.iter()) {
        assert_eq!(g.to_bits(), w.to_bits(), "in-place: {g} vs {w}");
    }
    // The array-only helper still bails on a list output (unchanged I1a).
    let out_arr = Value::array(vec![7.0; 5]);
    assert_eq!(
        helix_core::native::helix_rt_ew_array(
            0,
            a.to_bits(),
            b.to_bits(),
            Value::Int(0).to_bits(),
            out_arr.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(5).to_bits(),
            res.as_mut_ptr(),
        ),
        0
    );
    let out_list = list_of(&[7.0; 5]);
    assert_eq!(
        helix_core::native::helix_rt_ew_array(
            0,
            a.to_bits(),
            b.to_bits(),
            Value::Int(0).to_bits(),
            out_list.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(5).to_bits(),
            res.as_mut_ptr(),
        ),
        1
    );
    // Non-float elements in an input list bail before any write: ints,
    // strings, None, nested lists.
    for bad in [
        Value::Int(3),
        Value::Str("x".into()),
        Value::None,
        Value::list(vec![Value::Float(1.0)]),
    ] {
        let bad_list = Value::list(vec![Value::Float(1.0), bad, Value::Float(3.0)]);
        let out = list_of(&[7.0; 5]);
        assert_eq!(call_list(8, &bad_list, &b, 2.0, &out, &mut res), 1);
        assert_eq!(
            out.with_list(|l| l.iter().map(|v| v.as_f64().unwrap()).collect::<Vec<f64>>()).unwrap(),
            vec![7.0; 5],
            "a bailed list loop must not write any output"
        );
    }
    // Zero divisor anywhere in a list input bails without writing.
    let zero_b = list_of(&[1.0, 0.0, 2.0, 3.0, 4.0]);
    let out = list_of(&[7.0; 5]);
    assert_eq!(call_list(5, &a, &zero_b, 0.0, &out, &mut res), 1);
    assert_eq!(
        out.with_list(|l| l.iter().map(|v| v.as_f64().unwrap()).collect::<Vec<f64>>()).unwrap(),
        vec![7.0; 5]
    );
    // Short list output, non-double scalar, non-list output all bail.
    let short = list_of(&[0.0; 2]);
    assert_eq!(call_list(8, &a, &b, 2.0, &short, &mut res), 1);
    assert_eq!(
        helix_core::native::helix_rt_ew_list(
            6,
            a.to_bits(),
            b.to_bits(),
            Value::Bool(true).to_bits(),
            out_list.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(5).to_bits(),
            res.as_mut_ptr(),
        ),
        1
    );
    let not_a_list = Value::Int(4);
    assert_eq!(call_list(8, &a, &b, 2.0, &not_a_list, &mut res), 1);
}

#[test]
fn k1_matmul_large_n_matches_scalar_bit_for_bit() {
    // K1: the default exact matmul (8x4 NEON, no FMA) must stay bit-identical
    // to the scalar k-order loop at large n and on the column tails
    // (n=128 is 21x6+2 on the FMA blocking, n=256 is 42x6+4; default is
    // 4-wide so 7/13/14/16/128/256 cover the 1/2/3-column scalar tails and
    // the full 4-column blocks). Rounding inputs (0.1 steps) make any
    // k-order change visible in the bits.
    use helix_core::value::Value;
    let mut res = [0u64; 2];
    for n in [7usize, 13, 14, 16, 128, 256] {
        let a_rows: Vec<Vec<f64>> = (0..n)
            .map(|r| {
                (0..n)
                    .map(|c| ((r * n + c) % 7) as f64 * 0.1 + 0.3)
                    .collect()
            })
            .collect();
        let b_rows: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..n).map(|c| ((r + c) % 5) as f64 * 0.1 + 0.7).collect())
            .collect();
        let a = Value::list(a_rows.iter().map(|r| Value::array(r.clone())).collect());
        let b = Value::list(b_rows.iter().map(|r| Value::array(r.clone())).collect());
        let rc = helix_core::native::helix_rt_matmul_array(
            a.to_bits(),
            b.to_bits(),
            Value::Int(n as i64).to_bits(),
            res.as_mut_ptr(),
        );
        assert_eq!(rc, 0, "n={n} bailed out of the array fast path");
        let result = unsafe { Value::from_bits(res[0]) };
        let got: Vec<Vec<f64>> = result
            .with_list(|rows| {
                rows.iter()
                    .map(|row| row.with_array(|r| r.to_vec()).unwrap())
                    .collect()
            })
            .unwrap();
        for r in 0..n {
            for c in 0..n {
                let mut cell = 0.0f64;
                for k in 0..n {
                    cell = cell + a_rows[r][k] * b_rows[k][c];
                }
                assert_eq!(
                    got[r][c].to_bits(),
                    cell.to_bits(),
                    "n={n} matmul cell ({r},{c}) differs: got {} want {}",
                    got[r][c],
                    cell
                );
            }
        }
    }
}

#[test]
fn i2_matmul_nan_and_inf_match_scalar_canonicalization() {
    use helix_core::value::Value;
    // I2: the kernel skips per-operation canonicalization and canonicalizes
    // the output cells once; any NaN in a cell's computation must still map
    // to +NaN exactly like the scalar loop's per-operation canonicalization,
    // and inf cells must stay inf. n=64 exercises the threaded path.
    let n = 64usize;
    let neg_nan = f64::from_bits(0xfff8000000000001);
    let pos_inf = f64::INFINITY;
    let neg_inf = f64::NEG_INFINITY;
    let a_rows: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            (0..n)
                .map(|c| {
                    if r == 0 {
                        return pos_inf;
                    }
                    match (r + c) % 7 {
                        0 => neg_nan,
                        1 => pos_inf,
                        2 => neg_inf,
                        3 => 0.0,
                        _ => ((r * n + c) % 11) as f64 * 0.5 - 2.0,
                    }
                })
                .collect()
        })
        .collect();
    let b_rows: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            (0..n)
                .map(|c| {
                    if c == 0 {
                        return 1.0;
                    }
                    match (r * 3 + c) % 5 {
                        0 => neg_nan,
                        1 => pos_inf,
                        2 => neg_inf,
                        3 => 0.0,
                        _ => ((r + c) % 13) as f64 * 0.25 - 1.0,
                    }
                })
                .collect()
        })
        .collect();
    let a = Value::list(a_rows.iter().map(|r| Value::array(r.clone())).collect());
    let b = Value::list(b_rows.iter().map(|r| Value::array(r.clone())).collect());
    let mut res = [0u64; 2];
    let rc = helix_core::native::helix_rt_matmul_array(
        a.to_bits(),
        b.to_bits(),
        Value::Int(n as i64).to_bits(),
        res.as_mut_ptr(),
    );
    assert_eq!(rc, 0);
    let result = unsafe { Value::from_bits(res[0]) };
    let got: Vec<Vec<f64>> = result
        .with_list(|rows| {
            rows.iter()
                .map(|row| row.with_array(|r| r.to_vec()).unwrap())
                .collect()
        })
        .unwrap();
    let canon = |x: f64| {
        if x.is_nan() {
            f64::from_bits(helix_core::value::BITS_POS_NAN)
        } else {
            x
        }
    };
    let mut nan_cells = 0usize;
    let mut inf_cells = 0usize;
    for r in 0..n {
        for c in 0..n {
            let mut cell = 0.0f64;
            for k in 0..n {
                cell = canon(cell + canon(a_rows[r][k] * b_rows[k][c]));
            }
            if cell.is_nan() {
                nan_cells += 1;
            }
            if cell.is_infinite() {
                inf_cells += 1;
            }
            assert_eq!(
                got[r][c].to_bits(),
                cell.to_bits(),
                "matmul cell ({r},{c}) differs: got {} expected {}",
                got[r][c],
                cell
            );
        }
    }
    assert!(nan_cells > 0, "test must exercise NaN cells");
    assert!(inf_cells > 0, "test must exercise inf cells");
}

#[test]
fn i2_concurrent_matmul_calls_do_not_share_job_slots() {
    // The threaded matmul pool is process-wide; two host threads calling
    // the helper at the same time must both get their own exact result.
    use helix_core::value::Value;
    let n = 64usize;
    let a_rows: Vec<Vec<f64>> = (0..n)
        .map(|r| (0..n).map(|c| ((r * n + c) % 7) as f64 * 0.5).collect())
        .collect();
    let b_rows: Vec<Vec<f64>> = (0..n)
        .map(|r| (0..n).map(|c| ((r + c) % 5) as f64 * 0.25).collect())
        .collect();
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
    let handles: Vec<_> = (0..2)
        .map(|_| {
            let a_rows = a_rows.clone();
            let b_rows = b_rows.clone();
            let expected = expected.clone();
            std::thread::spawn(move || {
                let a = Value::list(a_rows.iter().map(|r| Value::array(r.clone())).collect());
                let b = Value::list(b_rows.iter().map(|r| Value::array(r.clone())).collect());
                let mut res = [0u64; 2];
                let rc = helix_core::native::helix_rt_matmul_array(
                    a.to_bits(),
                    b.to_bits(),
                    Value::Int(n as i64).to_bits(),
                    res.as_mut_ptr(),
                );
                assert_eq!(rc, 0);
                let result = unsafe { Value::from_bits(res[0]) };
                let got: Vec<Vec<f64>> = result
                    .with_list(|rows| {
                        rows.iter()
                            .map(|row| row.with_array(|r| r.to_vec()).unwrap())
                            .collect()
                    })
                    .unwrap();
                for r in 0..n {
                    for c in 0..n {
                        assert_eq!(got[r][c].to_bits(), expected[r][c].to_bits());
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("concurrent matmul thread");
    }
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

#[test]
fn i1a_elementwise_helper_matches_scalar_loops_bit_for_bit() {
    use helix_core::value::Value;
    let mut res = [0u64; 1];
    let a = Value::array(vec![1.0, -2.0, 3.5, 0.5, -0.25]);
    let b = Value::array(vec![2.0, 4.0, -0.5, 1.0, 3.0]);
    let out = Value::array(vec![9.0; 5]);
    fn call(op: u64, a: &Value, b: &Value, s: f64, out: &Value, res: &mut [u64; 1]) -> u64 {
        helix_core::native::helix_rt_ew_array(
            op,
            a.to_bits(),
            b.to_bits(),
            s.to_bits(),
            out.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(5).to_bits(),
            res.as_mut_ptr(),
        )
    }
    let av = a.with_array(|x| x.to_vec()).unwrap();
    let bv = b.with_array(|x| x.to_vec()).unwrap();
    let expect = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> {
        av.iter()
            .zip(bv.iter())
            .map(|(&x, &y)| {
                let r = f(x, y);
                if r.is_nan() && r.is_sign_negative() {
                    f64::NAN
                } else {
                    r
                }
            })
            .collect()
    };
    for (op, f) in [
        (0u64, Box::new(|x: f64, _y: f64| x) as Box<dyn Fn(f64, f64) -> f64>),
        (1, Box::new(|x, _| -x)),
        (2, Box::new(|x, y| x + y)),
        (3, Box::new(|x, y| x - y)),
        (4, Box::new(|x, y| x * y)),
        (5, Box::new(|x, y| x / y)),
        (6, Box::new(|x, _| x + 2.5)),
        (7, Box::new(|x, _| x - 2.5)),
        (8, Box::new(|x, _| x * 2.5)),
        (9, Box::new(|x, _| x / 2.5)),
        (10, Box::new(|x, _| 2.5 + x)),
        (11, Box::new(|x, _| 2.5 - x)),
        (12, Box::new(|x, _| 2.5 * x)),
        (13, Box::new(|x, _| 2.5 / x)),
        (14, Box::new(|x, y| x * 2.5 + y)),
        (15, Box::new(|x, y| x + y * 2.5)),
    ] {
        let rc = call(op, &a, &b, 2.5, &out, &mut res);
        assert_eq!(rc, 0, "op {op} should take the fast path");
        let got = out.with_array(|x| x.to_vec()).unwrap();
        let want = expect(&*f);
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.to_bits(), w.to_bits(), "op {op}: {g} vs {w}");
        }
        assert_eq!(res[0], Value::Int(5).to_bits());
    }
    // Division by zero bails without writing any output.
    let zero = Value::array(vec![1.0, 0.0, 1.0, 1.0, 1.0]);
    let out2 = Value::array(vec![7.0; 5]);
    assert_eq!(call(5, &a, &zero, 0.0, &out2, &mut res), 1);
    assert_eq!(out2.with_array(|x| x.to_vec()).unwrap(), vec![7.0; 5]);
    // Non-array, borrowed, short buffer, non-double scalar all bail.
    let list = Value::list(vec![Value::Float(1.0)]);
    assert_eq!(call(0, &list, &b, 0.0, &out, &mut res), 1);
    assert_eq!(call(0, &a, &b, 0.0, &list, &mut res), 1);
    let short = Value::array(vec![0.0; 2]);
    assert_eq!(call(0, &a, &b, 0.0, &short, &mut res), 1);
    assert_eq!(
        helix_core::native::helix_rt_ew_array(
            6,
            a.to_bits(),
            b.to_bits(),
            Value::Bool(true).to_bits(),
            out.to_bits(),
            Value::Int(0).to_bits(),
            Value::Int(5).to_bits(),
            res.as_mut_ptr(),
        ),
        1
    );
}
