use std::env;
use std::time::Instant;

fn dot(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut acc = 0.0;
    let mut i = 0;
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

fn matmul(a: &[Vec<f64>], b: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let mut result = vec![vec![0.0; n]; n];
    let mut r = 0;
    while r < n {
        let mut c = 0;
        while c < n {
            let mut cell = 0.0;
            let mut k = 0;
            while k < n {
                cell += a[r][k] * b[k][c];
                k += 1;
            }
            result[r][c] = cell;
            c += 1;
        }
        r += 1;
    }
    result
}

fn softmax(xs: &[f64], n: usize) -> Vec<f64> {
    let mut m = xs[0];
    let mut i = 1;
    while i < n {
        if xs[i] > m {
            m = xs[i];
        }
        i += 1;
    }
    let mut s = 0.0;
    let mut i = 0;
    while i < n {
        s += (xs[i] - m).exp();
        i += 1;
    }
    let mut out = vec![0.0; n];
    let mut i = 0;
    while i < n {
        out[i] = (xs[i] - m).exp() / s;
        i += 1;
    }
    out
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let kernel = &args[1];
    let n: usize = args[2].parse().unwrap();
    let calls: usize = args[3].parse().unwrap();
    let warm: usize = args[4].parse().unwrap();
    if kernel == "dot" {
        let xs: Vec<f64> = (0..n).map(|i| (i % 7) as f64 * 0.5).collect();
        let ys: Vec<f64> = (0..n).map(|i| (i % 5) as f64 * 0.25).collect();
        let mut r = dot(&xs, &ys, n);
        let t0 = Instant::now();
        for _ in 0..calls {
            r = dot(&xs, &ys, n);
        }
        let el = t0.elapsed().as_nanos() as f64 / 1000.0;
        println!("{} {}", r, el);
    } else if kernel == "matmul" {
        let a: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..n).map(|c| ((r * n + c) % 7) as f64 * 0.5).collect())
            .collect();
        let b: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..n).map(|c| ((r + c) % 5) as f64 * 0.25).collect())
            .collect();
        let mut r = matmul(&a, &b, n);
        let t0 = Instant::now();
        for _ in 0..calls {
            r = matmul(&a, &b, n);
        }
        let el = t0.elapsed().as_nanos() as f64 / 1000.0;
        println!("{} {}", r[0][0] + r[n - 1][n - 1], el);
    } else {
        let xs: Vec<f64> = (0..n).map(|i| ((i * 13) % 29) as f64 * 0.1 - 1.4).collect();
        let mut r = softmax(&xs, n);
        let t0 = Instant::now();
        for _ in 0..calls {
            r = softmax(&xs, n);
        }
        let el = t0.elapsed().as_nanos() as f64 / 1000.0;
        println!("{} {}", r[0], el);
    }
}
