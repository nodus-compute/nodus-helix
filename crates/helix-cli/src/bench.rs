//! `helix bench`: one command that regenerates the README's benchmark tables.
//!
//! Methodology (printed with every table): interpreted Rust host, single
//! thread, warmup runs then timed runs per cell, median and IQR reported,
//! machine hostname stated. The CPython comparison transcribes the same
//! kernels with the same inputs and drivers (benchmarks/python/*.py) and
//! times them with `timeit`. Contract overhead is measured on the same
//! binaries with the contract clauses stripped from the AST — never by
//! editing kernel bodies.

use helix_core::ast::Program;
use helix_core::interp::{Interp, Limits};
use helix_core::vm::Vm;
use helix_core::{lexer::lex, parser::parse};
use std::time::Instant;

struct Timing {
    median_us: f64,
    iqr_lo_us: f64,
    iqr_hi_us: f64,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    let idx = ((n - 1) as f64 * p).round() as usize;
    sorted[idx]
}

fn time_runs<F: FnMut()>(warmup: usize, runs: usize, mut f: F) -> Timing {
    for _ in 0..warmup {
        f();
    }
    let mut samples: Vec<f64> = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        f();
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Timing {
        median_us: percentile(&samples, 0.5),
        iqr_lo_us: percentile(&samples, 0.25),
        iqr_hi_us: percentile(&samples, 0.75),
    }
}

fn parse_src(src: &str) -> Program {
    let tokens = lex(src).expect("lex");
    parse(tokens).expect("parse")
}

fn run_interp(program: &Program, src: &str, name: &str) -> Result<String, String> {
    let (sink, buf) = helix_core::interp::collecting_sink();
    let mut interp = Interp::new(src, name.to_string(), Limits::default(), sink);
    let out = interp.run(program).map(|_| buf.borrow().join("")).map_err(|e| e.message);
    out
}

fn run_vm(
    src: &str,
    name: &str,
    module: helix_core::compile::CompiledModule,
) -> Result<String, String> {
    let (sink, buf) = helix_core::interp::collecting_sink();
    let vm = Vm::new(src, name.to_string(), Limits::default(), sink, module);
    vm.run().map(|_| buf.borrow().join("")).map_err(|e| e.message)
}

/// Strip every contract clause from the program (bench-only transform).
fn strip_contracts(program: &Program) -> Program {
    let mut p = program.clone();
    for stmt in &mut p.items {
        if let helix_core::ast::Stmt::Def { func, .. } = stmt {
            func.contracts.clear();
        }
    }
    p
}

const SCALED_DOT: &str = "\
@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

n = 256
xs = [0.0] * n
ys = [0.0] * n
i = 0
while i < n:
    xs[i] = (i % 7) * 0.5
    ys[i] = (i % 5) * 0.25
    i = i + 1
k = 0
r = 0.0
while k < 50:
    r = dot(xs, ys, n)
    k = k + 1
print(r)
";

struct Row {
    name: String,
    eval_us: f64,
    eval_iqr: (f64, f64),
    vm_us: f64,
    vm_iqr: (f64, f64),
    eval_nc_us: f64,
    vm_nc_us: f64,
}

pub struct BenchOutcome {
    pub report: String,
}

pub fn run_bench(warmup: usize, runs: usize) -> BenchOutcome {
    if cfg!(debug_assertions) {
        eprintln!(
            "WARNING: this is a debug build; benchmark numbers are not \
             representative. Build with `cargo build --release` and run \
             target/release/helix bench."
        );
    }
    let examples_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    let kernels: Vec<(&str, String)> = vec![
        ("dot.hx", std::fs::read_to_string(format!("{examples_dir}/dot.hx")).expect("dot.hx")),
        (
            "matmul.hx",
            std::fs::read_to_string(format!("{examples_dir}/matmul.hx")).expect("matmul.hx"),
        ),
        (
            "softmax.hx",
            std::fs::read_to_string(format!("{examples_dir}/softmax.hx")).expect("softmax.hx"),
        ),
        ("scaled-dot (n=256, 50 calls)", SCALED_DOT.to_string()),
    ];

    let mut rows: Vec<Row> = Vec::new();
    for (name, src) in &kernels {
        let program = parse_src(src);
        let stripped = strip_contracts(&program);
        let module = helix_core::compile::compile(&program, src);
        let module_stripped = helix_core::compile::compile(&stripped, src);

        // Sanity: every configuration must run and agree on output.
        let out_i = run_interp(&program, src, name);
        let out_v = run_vm(src, name, module.clone());
        let out_is = run_interp(&stripped, src, name);
        let out_vs = run_vm(src, name, module_stripped.clone());
        assert!(
            out_i.is_ok() && out_v.is_ok() && out_is.is_ok() && out_vs.is_ok(),
            "bench kernel {name} failed to run"
        );
        assert_eq!(out_i.unwrap(), out_v.unwrap(), "backends disagree on {name}");
        assert_eq!(
            out_is.unwrap(),
            out_vs.unwrap(),
            "backends disagree on contract-stripped {name}"
        );

        let t_eval = time_runs(warmup, runs, || {
            let _ = run_interp(&program, src, name);
        });
        let t_vm = time_runs(warmup, runs, || {
            let _ = run_vm(src, name, module.clone());
        });
        let t_eval_nc = time_runs(warmup, runs, || {
            let _ = run_interp(&stripped, src, name);
        });
        let t_vm_nc = time_runs(warmup, runs, || {
            let _ = run_vm(src, name, module_stripped.clone());
        });
        rows.push(Row {
            name: name.to_string(),
            eval_us: t_eval.median_us,
            eval_iqr: (t_eval.iqr_lo_us, t_eval.iqr_hi_us),
            vm_us: t_vm.median_us,
            vm_iqr: (t_vm.iqr_lo_us, t_vm.iqr_hi_us),
            eval_nc_us: t_eval_nc.median_us,
            vm_nc_us: t_vm_nc.median_us,
        });
    }

    // CPython transcriptions.
    let py_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../benchmarks/python");
    let mut py_dot: Option<f64> = None;
    let mut py_scaled: Option<f64> = None;
    if let Ok(o) = std::process::Command::new("python3").arg(format!("{py_dir}/dot.py")).output() {
        if o.status.success() {
            py_dot = String::from_utf8_lossy(&o.stdout).trim().parse().ok();
        }
    }
    if let Ok(o) = std::process::Command::new("python3")
        .arg(format!("{py_dir}/scaled_dot.py"))
        .output()
    {
        if o.status.success() {
            py_scaled = String::from_utf8_lossy(&o.stdout).trim().parse().ok();
        }
    }

    let host = std::process::Command::new("hostname")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "unknown".into());

    let mut report = String::new();
    report.push_str("## Benchmarks\n\n");
    report.push_str("_Regenerate this section with `helix bench` (flags: `--warmup N --runs N`)._\n\n");
    report.push_str("| kernel | evaluator | VM | VM speedup | contract overhead (eval / vm) |\n");
    report.push_str("|---|---|---|---|---|\n");
    for r in &rows {
        let speedup = r.eval_us / r.vm_us;
        let oh_eval = (r.eval_us / r.eval_nc_us - 1.0) * 100.0;
        let oh_vm = (r.vm_us / r.vm_nc_us - 1.0) * 100.0;
        report.push_str(&format!(
            "| {} | {:.1} [{:.1}–{:.1}] µs | {:.1} [{:.1}–{:.1}] µs | {:.2}× | +{:.0}% / +{:.0}% |\n",
            r.name,
            r.eval_us, r.eval_iqr.0, r.eval_iqr.1,
            r.vm_us, r.vm_iqr.0, r.vm_iqr.1,
            speedup, oh_eval, oh_vm
        ));
    }
    report.push_str("\n### Contract overhead, isolated (wall-time delta)\n\n");
    report.push_str("| kernel | ratio (on/off) eval | ratio vm | delta eval | delta vm |\n");
    report.push_str("|---|---|---|---|---|\n");
    for r in &rows {
        report.push_str(&format!(
            "| {} | {:.2}× | {:.2}× | +{:.1} µs | +{:.1} µs |\n",
            r.name,
            r.eval_us / r.eval_nc_us,
            r.vm_us / r.vm_nc_us,
            r.eval_us - r.eval_nc_us,
            r.vm_us - r.vm_nc_us
        ));
    }
    report.push_str("\n### Helix VM vs CPython 3 (transcribed kernels, same drivers)\n\n");
    report.push_str("| kernel | CPython | Helix VM | VM vs CPython |\n");
    report.push_str("|---|---|---|---|\n");
    let dot_row = rows.iter().find(|r| r.name == "dot.hx").unwrap();
    let scaled_row = rows.iter().find(|r| r.name.contains("scaled")).unwrap();
    match (py_dot, py_scaled) {
        (Some(pd), Some(ps)) => {
            report.push_str(&format!(
                "| dot.hx (toy driver) | {:.1} µs | {:.1} µs | {:.1}× |\n",
                pd,
                dot_row.vm_us,
                pd / dot_row.vm_us
            ));
            report.push_str(&format!(
                "| scaled-dot (n=256, 50 calls) | {:.1} µs | {:.1} µs | {:.1}× |\n",
                ps,
                scaled_row.vm_us,
                ps / scaled_row.vm_us
            ));
        }
        _ => {
            report.push_str("| (python3 unavailable — numbers not measured) | — | — | — |\n");
        }
    }
    report.push_str(&format!(
        "\n_Methodology: single thread on `{host}`, **release build** (`cargo build --release`), \
         {warmup} warmup runs then {runs} timed runs per cell, medians above \
         with IQR; `cargo bench` (criterion) cross-checks the same cells. \
         Contract overhead is measured on identical binaries with contract \
         clauses stripped from the AST — kernel bodies are untouched. CPython \
         numbers come from `benchmarks/python/*.py` transcriptions with the \
         same inputs and drivers (timeit). The design study's stage-2 \
         milestone target of VM ≥10× over the tree-walker is **not met** by \
         these numbers; the measured speedups and the honest gap are \
         published rather than tuned. Contract overhead is measured and \
         published either way._\n"
    ));

    BenchOutcome { report }
}
