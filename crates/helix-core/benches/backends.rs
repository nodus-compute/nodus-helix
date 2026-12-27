//! Criterion benches: tree-walking evaluator vs bytecode VM on the example
//! kernels, plus a scaled dot product to show the crossover beyond the
//! toy-size drivers. Compile time is excluded: each bench measures execution
//! only (parse once / compile once outside the timed loop).

use helix_core::compile::compile;
use helix_core::interp::{collecting_sink, Interp, Limits};
use helix_core::parser::parse;
use helix_core::vm::Vm;
use helix_core::{ast::Program, Backend};
use helix_core::{lexer::lex, run_source};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use std::time::Duration;

const EXAMPLES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");

fn load(name: &str) -> (String, Program) {
    let src = std::fs::read_to_string(format!("{EXAMPLES_DIR}/{name}")).unwrap();
    let tokens = lex(&src).unwrap();
    (src, parse(tokens).unwrap())
}

fn bench_example(c: &mut Criterion, name: &str) {
    let (src, program) = load(name);
    let limits = Limits::default();
    let module = compile(&program, &src);

    let mut group = c.benchmark_group("kernels");
    group.throughput(criterion::Throughput::Bytes(src.len() as u64));

    group.bench_function(BenchmarkId::new("eval", name), |b| {
        b.iter(|| {
            let (sink, _buf) = collecting_sink();
            let mut interp = Interp::new(&src, name.to_string(), limits, sink);
            let _ = interp.run(&program);
        })
    });

    group.bench_function(BenchmarkId::new("vm", name), |b| {
        b.iter(|| {
            let (sink, _buf) = collecting_sink();
            let vm = Vm::new(&src, name.to_string(), limits, sink, module.clone());
            let _ = vm.run();
        })
    });

    group.finish();
}

/// A scaled driver: same `dot` kernel as the example, but the driver builds
/// 256-element inputs and calls it 50 times, so the loop bodies dominate.
fn scaled_source() -> String {
    let mut s = String::new();
    s.push_str(
        "@requires(len(a) == n and len(b) == n and n >= 0)\n\
         @ensures(result == sum(i, 0, n, a[i] * b[i]))\n\
         def dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\n",
    );
    s.push_str("n = 256\nxs = [0.0] * n\nys = [0.0] * n\ni = 0\nwhile i < n:\n    xs[i] = (i % 7) * 0.5\n    ys[i] = (i % 5) * 0.25\n    i = i + 1\nk = 0\nr = 0.0\nwhile k < 50:\n    r = dot(xs, ys, n)\n    k = k + 1\nprint(r)\n");
    s
}

fn bench_scaled_dot(c: &mut Criterion) {
    let src = scaled_source();
    let tokens = lex(&src).unwrap();
    let program = parse(tokens).unwrap();
    let limits = Limits::default();
    let module = compile(&program, &src);

    let mut group = c.benchmark_group("scaled");
    group.measurement_time(Duration::from_secs(6));

    group.bench_function("eval_dot_n256_x50", |b| {
        b.iter(|| {
            let (sink, _buf) = collecting_sink();
            let mut interp = Interp::new(&src, "scaled.hx".to_string(), limits, sink);
            let _ = interp.run(&program);
        })
    });

    group.bench_function("vm_dot_n256_x50", |b| {
        b.iter(|| {
            let (sink, _buf) = collecting_sink();
            let vm = Vm::new(&src, "scaled.hx".to_string(), limits, sink, module.clone());
            let _ = vm.run();
        })
    });

    group.finish();
}

/// End-to-end (lex+parse+execute) per backend, for CLI-latency context.
fn bench_end_to_end(c: &mut Criterion) {
    let (src, _program) = load("dot.hx");
    let mut group = c.benchmark_group("end_to_end");
    group.bench_function(BenchmarkId::new("eval", "dot.hx"), |b| {
        b.iter(|| {
            let (sink, _buf) = collecting_sink();
            let _ = run_source(&src, "dot.hx", Backend::Interp, Limits::default(), sink);
        })
    });
    group.bench_function(BenchmarkId::new("vm", "dot.hx"), |b| {
        b.iter(|| {
            let (sink, _buf) = collecting_sink();
            let _ = run_source(&src, "dot.hx", Backend::Vm, Limits::default(), sink);
        })
    });
    group.finish();
}

fn bench_all(c: &mut Criterion) {
    for name in ["dot.hx", "matmul.hx", "softmax.hx"] {
        bench_example(c, name);
    }
    bench_scaled_dot(c);
    bench_end_to_end(c);
}

// Rc is not Send; run the whole bench suite on a current-thread tokio-style
// runtime is unnecessary — criterion's default is fine as long as benches
// stay on one thread, which they do.
criterion_group! {
    name = benches;
    config = Criterion::default().warm_up_time(Duration::from_millis(800)).measurement_time(Duration::from_secs(3));
    targets = bench_all
}
criterion_main!(benches);
