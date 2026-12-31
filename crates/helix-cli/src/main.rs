//! The `helix` command.
//!
//! Usage:
//!   helix run file.hx        run on the tree-walking evaluator
//!   helix run --vm file.hx   run on the bytecode VM
//!   helix build file.hx      compile with static discharge (Z3), report, and
//!                            write a native executable (-o path)
//!   helix dis file.hx        print the disassembly
//!
//! Verification is the compiler's default: `run`, `bench`, and `build` run
//! the Z3 discharge pass at compile time, print the per-clause rung report,
//! and compile VERIFIED clauses out of the runtime checks (the proof
//! replaces the check). CHECKED and UNSUPPORTED clauses keep their runtime
//! checks.
//!
//!   helix run --on nodus file.hx
//!                            check locally, then run in a Nodus Compute
//!                            sandbox (cargo feature `nodus`; docs/remote.md)
//!
//! Exit codes: 0 success, 1 runtime error (incl. contract violations),
//! 2 syntax error, 64 usage error, 130 interrupted (`--on nodus`).

mod bench;
mod lsp;
#[cfg(feature = "nodus")]
mod remote;
mod repl;

use helix_core::emit::EmitError;
use helix_core::{run_program_ast_with_all_plans, run_program_ast_with_plans, Backend, Limits};
use std::cell::RefCell;
use std::process::ExitCode;
use std::rc::Rc;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run_cli(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Usage(msg)) => {
            eprintln!("{msg}");
            eprintln!();
            eprintln!("{}", USAGE.trim());
            ExitCode::from(64)
        }
        Err(CliError::Syntax(err)) => {
            let src = match std::fs::read_to_string(&err.file) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("helix: cannot read {}: {e}", err.file);
                    return ExitCode::FAILURE;
                }
            };
            eprintln!("{}", helix_core::error::render_error_full(&err.error, &src, &err.file));
            ExitCode::from(2)
        }
        Err(CliError::Runtime(err, file, note)) => {
            let src = std::fs::read_to_string(&file).unwrap_or_default();
            eprintln!("{}", helix_core::error::render_error_full(&err, &src, &file));
            if let Some(n) = note {
                eprintln!("{n}");
            }
            ExitCode::from(1)
        }
        Err(CliError::Emit(msg)) => {
            eprintln!("helix: {msg}");
            ExitCode::FAILURE
        }
        Err(CliError::Io(msg)) => {
            eprintln!("helix: {msg}");
            ExitCode::FAILURE
        }
        Err(CliError::Unformatted(file)) => {
            eprintln!("helix fmt: {file} is not formatted");
            ExitCode::from(1)
        }
        Err(CliError::Nodus { code, message, retryable }) => {
            eprintln!("error[nodus-{code}]: {message}");
            if retryable {
                eprintln!("note: the Nodus API marked this retryable; the SDK already retried, so try again shortly");
            }
            ExitCode::FAILURE
        }
        Err(CliError::Exit(code)) => ExitCode::from(code),
    }
}

struct ReportedSyntax {
    file: String,
    error: helix_core::HelixError,
}

enum CliError {
    Usage(String),
    Syntax(ReportedSyntax),
    Runtime(helix_core::HelixError, String, Option<String>),
    Emit(String),
    Io(String),
    Unformatted(String),
    /// A Nodus API or remote-run failure, printed as `error[nodus-<code>]`.
    Nodus { code: String, message: String, retryable: bool },
    /// Already reported on stderr; exit with this status.
    #[cfg_attr(not(feature = "nodus"), allow(dead_code))]
    Exit(u8),
}

const USAGE: &str = "usage:
  helix run [--vm] [--max-steps N] <file.hx>
                                run a program (evaluator, or bytecode VM);
                                runs the Z3 discharge pass at compile time;
                                --max-steps raises the 50M-step safety net
                                (default 50000000)
  helix run --on nodus [--template ID] [--keep] [--timeout SECS]
            [--allow-checked-calls] [--vm] [--max-steps N] <file.hx>
                                check contracts locally, then run in a Nodus
                                Compute sandbox (needs the `nodus` cargo
                                feature and NODUS_API_KEY; docs/remote.md);
                                --gpu is planned, not yet supported
  helix nodus prepare [--rev REV] [--name NAME]
                                one-time: build helix in a Nodus sandbox and
                                snapshot it as the --on nodus template
  helix build <file.hx>         compile with the Z3 discharge pass and report
                                the per-clause rung report + elision summary
  helix verify <file.hx>        the single human-facing verification report:
                                per-file summary (functions, clauses, rungs,
                                elided checks, coverage %) + per-clause detail
  helix check [--json] <file.hx>  explicit static discharge report (Z3):
                                VERIFIED / CHECKED / UNSUPPORTED
  helix lsp                     Language Server Protocol server over stdio:
                                live diagnostics (parse + verification rungs),
                                hover (signature, contracts, status),
                                go-to-definition, document symbols
  helix repl                    interactive read-eval-print: the same evaluator
                                with live contract checks, verification status
                                per definition, multiline input, history
  helix fmt [--check] <file.hx> format the source in place (canonical spacing,
                                4-space indent, width 100, contract clauses
                                above their def); --check exits 1 if the file
                                would change; --stdout prints the result
  helix dis <file.hx>           print the compiled bytecode
  helix emit [--triton] <file.hx>
                                emit MLIR (scalar i64 fragment) or Triton
                                (elementwise/reduction fp64 kernels)
  helix bench [--warmup N] [--runs N] [--only <substr>]
                                regenerate the benchmark tables
  helix --help                   show this help";

fn run_cli(args: Vec<String>) -> Result<(), CliError> {
    let mut it = args.iter();
    let cmd = match it.next() {
        Some(c) => c.as_str(),
        None => return Err(CliError::Usage("missing command".into())),
    };
    match cmd {
        "--help" | "-h" | "help" => {
            println!("{}", USAGE.trim());
            Ok(())
        }
        "run" => {
            let mut vm = false;
            let mut file: Option<String> = None;
            let mut max_steps: Option<u64> = None;
            let mut on: Option<String> = None;
            let mut remote = RemoteFlags::default();
            let mut it = it.peekable();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--vm" => vm = true,
                    "--on" => {
                        on = Some(
                            it.next()
                                .ok_or_else(|| CliError::Usage("run: --on needs a target (nodus)".into()))?
                                .to_string(),
                        )
                    }
                    "--gpu" => {
                        remote.gpu = Some(
                            it.next()
                                .ok_or_else(|| CliError::Usage("run: --gpu needs a GPU type, e.g. H100 or H100:2".into()))?
                                .to_string(),
                        )
                    }
                    "--template" => {
                        remote.template = Some(
                            it.next()
                                .ok_or_else(|| CliError::Usage("run: --template needs a snapshot ID".into()))?
                                .to_string(),
                        )
                    }
                    "--timeout" => {
                        let v = it.next().ok_or_else(|| {
                            CliError::Usage("run: --timeout needs a value in seconds".into())
                        })?;
                        remote.timeout = Some(v.parse().ok().filter(|t| (1..=86_000).contains(t)).ok_or_else(|| {
                            CliError::Usage(format!("run: bad --timeout value '{v}' (1..86000 seconds)"))
                        })?);
                    }
                    "--keep" => remote.keep = true,
                    "--allow-checked-calls" => remote.allow_checked_calls = true,
                    "--max-steps" => {
                        let v = it.next().ok_or_else(|| {
                            CliError::Usage("run: --max-steps needs a value".into())
                        })?;
                        max_steps = Some(v.parse().map_err(|_| {
                            CliError::Usage(format!("run: bad --max-steps value '{v}'"))
                        })?);
                    }
                    f if f.starts_with('-') => {
                        return Err(CliError::Usage(format!("unknown flag '{a}'")))
                    }
                    f => {
                        if file.is_some() {
                            return Err(CliError::Usage("expected exactly one file".into()));
                        }
                        file = Some(f.to_string());
                    }
                }
            }
            let file = file.ok_or_else(|| CliError::Usage("run: missing file".into()))?;
            match on.as_deref() {
                None if remote.any() => {
                    return Err(CliError::Usage(
                        "run: --gpu, --template, --timeout, --keep and --allow-checked-calls need --on nodus".into(),
                    ))
                }
                None => {}
                Some("nodus") => return run_on_nodus(file, vm, max_steps, remote),
                Some(other) => {
                    return Err(CliError::Usage(format!("run: unknown --on target '{other}' (the only target is nodus)")))
                }
            }
            let mut limits = Limits::default();
            if let Some(m) = max_steps {
                limits.max_steps = m;
            }
            exec_file(&file, if vm { Backend::Vm } else { Backend::Interp }, limits)
        }
        "bench" => {
            let mut warmup = 10usize;
            let mut runs = 40usize;
            let mut only: Option<String> = None;
            let mut no_py = false;
            let mut no_contracts = false;
            let mut no_bounds_elision = false;
            let mut it = it.clone();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--warmup" => warmup = it.next().and_then(|v| v.parse().ok()).unwrap_or(warmup),
                    "--runs" => runs = it.next().and_then(|v| v.parse().ok()).unwrap_or(runs),
                    "--only" => only = it.next().map(|v| v.to_string()),
                    "--no-py" => no_py = true,
                    "--no-contracts" => no_contracts = true,
                    "--no-bounds-elision" => no_bounds_elision = true,
                    other => return Err(CliError::Usage(format!("unknown flag '{other}' for bench"))),
                }
            }
            let outcome = bench::run_bench(warmup, runs, only, no_py, no_contracts, no_bounds_elision);
            print!("{}", outcome.report);
            Ok(())
        }
        "build" => {
            let mut file: Option<String> = None;
            let mut out: Option<String> = None;
            let mut it = it.clone();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "-o" => {
                        out = Some(
                            it.next()
                                .ok_or_else(|| CliError::Usage("build: -o needs a path".into()))?
                                .to_string(),
                        )
                    }
                    other if other.starts_with('-') => {
                        return Err(CliError::Usage(format!("unknown flag '{other}' for build")))
                    }
                    other => {
                        if file.is_some() {
                            return Err(CliError::Usage("build: expected exactly one file".into()));
                        }
                        file = Some(other.to_string());
                    }
                }
            }
            let file = file.ok_or_else(|| CliError::Usage("build: missing file".into()))?;
            let src = std::fs::read_to_string(&file)
                .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
            let (program, report, plan, bounds) = compile_checked(&src, &file)?;
            eprint!("{}", helix_check::render_compile_log(&report, &src, &plan));
            eprint!("{}", bounds.render());
            let bounds_plan = bounds_plan_for(&bounds);
            let module = helix_core::compile::compile_with_plans(&program, &src, &plan, &bounds_plan);
            let instrs: usize = module
                .funcs
                .iter()
                .map(|f| f.body.code.len())
                .sum::<usize>()
                + module.main.as_ref().map_or(0, |m| m.code.len());
            let total = report.summary.verified + report.summary.checked + report.summary.unsupported;
            println!(
                "helix build: {file} — {} functions, {} instructions; {} of {} clauses VERIFIED and elided, {} kept at runtime; {} of {} index bounds discharged (native guard elided)",
                module.funcs.len(),
                instrs,
                plan.len(),
                total,
                total - plan.len(),
                bounds.discharged(),
                bounds.total()
            );
            let summary = helix_check::module_summary(&report, &plan, &bounds);
            print!("{}", summary.render(&file, &report, &plan));
            let native_plan = helix_core::native::plan(&module);
            let out_path = build_native(&file, &src, &module, &native_plan, out)?;
            let manifest = helix_check::manifest::build_manifest(
                &file, &src, &report, &plan, &bounds, &native_plan,
            );
            let manifest_path = format!("{out_path}.manifest.json");
            std::fs::write(&manifest_path, &manifest)
                .map_err(|e| CliError::Io(format!("build: cannot write {manifest_path}: {e}")))?;
            println!(
                "helix build: wrote {manifest_path} — verification manifest ({} clauses, {} bounds sites, discharge key {})",
                plan.len(),
                bounds.total(),
                helix_check::manifest::discharge_key(&src)
            );
            Ok(())
        }
        "verify" => {
            let mut file: Option<String> = None;
            let mut manifest: Option<String> = None;
            let mut it = it.clone();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--manifest" => {
                        manifest = Some(
                            it.next()
                                .ok_or_else(|| CliError::Usage("verify: --manifest needs a path".into()))?
                                .to_string(),
                        )
                    }
                    other if other.starts_with('-') => {
                        return Err(CliError::Usage(format!("unknown flag '{other}' for verify")))
                    }
                    other => {
                        if file.is_some() {
                            return Err(CliError::Usage("verify: expected exactly one file".into()));
                        }
                        file = Some(other.to_string());
                    }
                }
            }
            let file = file.ok_or_else(|| CliError::Usage("verify: missing file".into()))?;
            let src = std::fs::read_to_string(&file)
                .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
            let (program, report, plan, bounds) = compile_checked(&src, &file)?;
            let bounds_plan = bounds_plan_for(&bounds);
            let summary = helix_check::module_summary(&report, &plan, &bounds);
            print!("{}", summary.render(&file, &report, &plan));
            println!();
            print!("{}", helix_check::render_compile_log(&report, &src, &plan));
            print!("{}", bounds.render());
            let (overflow_report, _overflow_plan) = overflow_plan_for(&program, &src)?;
            print!("{}", overflow_report.render());
            let (list_ew_report, _list_ew_plan) = list_ew_plan_for(&program, &src)?;
            print!("{}", list_ew_report.render());
            let _ = bounds_plan;
            if let Some(mpath) = manifest {
                // R3: re-derive the manifest from the source (fresh check,
                // bypassing the discharge cache) and compare it with the
                // manifest that travelled with the build.
                let expected = std::fs::read_to_string(&mpath)
                    .map_err(|e| CliError::Io(format!("verify: cannot read {mpath}: {e}")))?;
                let fresh_report = helix_check::check_program(&program, &src);
                let fresh_bounds = helix_check::discharge_bounds(&program, &src);
                let fresh_plan = helix_check::verified_clauses(&fresh_report);
                let module = helix_core::compile::compile_with_plans(
                    &program,
                    &src,
                    &fresh_plan,
                    &bounds_plan_for(&fresh_bounds),
                );
                let native_plan = helix_core::native::plan(&module);
                let derived = helix_check::manifest::build_manifest(
                    &file,
                    &src,
                    &fresh_report,
                    &fresh_plan,
                    &fresh_bounds,
                    &native_plan,
                );
                match helix_check::manifest::compare_manifest(&expected, &derived) {
                    Ok(()) => println!(
                        "helix verify: manifest {mpath} matches the re-derived verification (discharge key {})",
                        helix_check::manifest::discharge_key(&src)
                    ),
                    Err(diff) => {
                        eprintln!("helix verify: manifest {mpath} does NOT match the re-derived verification");
                        eprintln!("{diff}");
                        return Err(CliError::Io("verify: manifest mismatch".into()));
                    }
                }
            }
            Ok(())
        }
        "check" => {
            let mut json = false;
            let mut file: Option<String> = None;
            for a in it {
                match a.as_str() {
                    "--json" => json = true,
                    f if f.starts_with('-') => {
                        return Err(CliError::Usage(format!("unknown flag '{a}' for check")))
                    }
                    f => {
                        if file.is_some() {
                            return Err(CliError::Usage("check: expected exactly one file".into()));
                        }
                        file = Some(f.to_string());
                    }
                }
            }
            let file = file.ok_or_else(|| CliError::Usage("check: missing file".into()))?;
            let src = std::fs::read_to_string(&file)
                .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
            let tokens = match helix_core::lexer::lex(&src) {
                Ok(t) => t,
                Err(e) => return Err(CliError::Syntax(ReportedSyntax { file, error: e })),
            };
            let program = match helix_core::parser::parse(tokens) {
                Ok(p) => p,
                Err(e) => return Err(CliError::Syntax(ReportedSyntax { file, error: e })),
            };
            let report = helix_check::check_program(&program, &src);
            if json {
                println!("{}", report.to_json());
            } else {
                print!("{}", report.render(&src));
            }
            Ok(())
        }
        "lsp" => {
            if it.next().is_some() {
                return Err(CliError::Usage("lsp: takes no arguments".into()));
            }
            lsp::run_lsp().map_err(CliError::Io)
        }
        "repl" => {
            if it.next().is_some() {
                return Err(CliError::Usage("repl: takes no arguments".into()));
            }
            repl::run_repl().map_err(CliError::Io)
        }
        "fmt" => {
            let mut check = false;
            let mut stdout = false;
            let mut file: Option<String> = None;
            for a in it {
                match a.as_str() {
                    "--check" => check = true,
                    "--stdout" => stdout = true,
                    f if f.starts_with('-') => {
                        return Err(CliError::Usage(format!("unknown flag '{a}' for fmt")))
                    }
                    f => {
                        if file.is_some() {
                            return Err(CliError::Usage("fmt: expected exactly one file".into()));
                        }
                        file = Some(f.to_string());
                    }
                }
            }
            let file = file.ok_or_else(|| CliError::Usage("fmt: missing file".into()))?;
            let src = std::fs::read_to_string(&file)
                .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
            let formatted = match helix_core::fmt::format_source(&src) {
                Ok(f) => f,
                Err(e) => return Err(CliError::Syntax(ReportedSyntax { file, error: e })),
            };
            if stdout {
                print!("{formatted}");
                return Ok(());
            }
            if formatted == src {
                return Ok(());
            }
            if check {
                return Err(CliError::Unformatted(file));
            }
            std::fs::write(&file, formatted)
                .map_err(|e| CliError::Io(format!("fmt: cannot write {file}: {e}")))?;
            Ok(())
        }
        "dis" => {
            let file = match it.next() {
                Some(f) => f.clone(),
                None => return Err(CliError::Usage("dis: missing file".into())),
            };
            if it.next().is_some() {
                return Err(CliError::Usage("dis: expected exactly one file".into()));
            }
            let src = std::fs::read_to_string(&file)
                .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
            let (program, report, plan, bounds) = compile_checked(&src, &file)?;
            let statuses = helix_check::function_statuses(&report, &plan);
            let bounds_plan = bounds_plan_for(&bounds);
            match helix_core::disassemble_with_plans(&src, &plan, &bounds_plan, &statuses) {
                Ok(text) => {
                    let _ = program;
                    print!("{text}");
                    Ok(())
                }
                Err(e) => Err(CliError::Syntax(ReportedSyntax { file, error: e })),
            }
        }
        "emit" => {
            let mut triton = false;
            let mut file: Option<String> = None;
            while let Some(arg) = it.next() {
                match arg.as_str() {
                    "--triton" => triton = true,
                    other if other.starts_with("--") => {
                        return Err(CliError::Usage(format!("unknown flag '{other}' for emit")))
                    }
                    other => {
                        if file.is_some() {
                            return Err(CliError::Usage("emit: expected exactly one file".into()));
                        }
                        file = Some(other.to_string());
                    }
                }
            }
            let file = match file {
                Some(f) => f,
                None => return Err(CliError::Usage("emit: missing file".into())),
            };
            let src = std::fs::read_to_string(&file)
                .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
            let result = if triton {
                helix_core::emit_triton::emit_triton(&src)
            } else {
                helix_core::emit::emit_mlir(&src)
            };
            match result {
                Ok(text) => {
                    print!("{text}");
                    Ok(())
                }
                Err(EmitError::Syntax(err)) => {
                    Err(CliError::Syntax(ReportedSyntax { file, error: err }))
                }
                Err(EmitError::Boundary { function, reason }) => Err(CliError::Emit(format!(
                    "emit boundary: function '{function}': {reason}"
                ))),
                Err(EmitError::Validation(reason)) => {
                    Err(CliError::Emit(format!("emit validation: {reason}")))
                }
            }
        }
        "nodus" => nodus_command(it.cloned().collect()),
        other => Err(CliError::Usage(format!("unknown command '{other}'"))),
    }
}

/// Flags that only mean something with `run --on nodus`.
#[derive(Default)]
struct RemoteFlags {
    gpu: Option<String>,
    template: Option<String>,
    timeout: Option<u64>,
    keep: bool,
    allow_checked_calls: bool,
}

impl RemoteFlags {
    fn any(&self) -> bool {
        self.gpu.is_some() || self.template.is_some() || self.timeout.is_some() || self.keep || self.allow_checked_calls
    }
}

fn run_on_nodus(file: String, vm: bool, max_steps: Option<u64>, flags: RemoteFlags) -> Result<(), CliError> {
    if let Some(gpu) = &flags.gpu {
        // The catalog has gpu.launch but no exec operation on a GPU
        // instance yet, so there is no supported way to run helix there.
        return Err(CliError::Nodus {
            code: "planned".into(),
            message: format!(
                "--gpu {gpu} is planned but not supported yet: the Nodus catalog has no operation to run a command on a GPU instance. Nothing was created or billed. Drop --gpu to run in a CPU sandbox."
            ),
            retryable: false,
        });
    }
    #[cfg(feature = "nodus")]
    {
        remote::run(remote::RemoteRun {
            file,
            vm,
            max_steps,
            template: flags.template,
            keep: flags.keep,
            timeout: flags.timeout.unwrap_or(300),
            allow_checked_calls: flags.allow_checked_calls,
        })
    }
    #[cfg(not(feature = "nodus"))]
    {
        let _ = (file, vm, max_steps, flags);
        Err(not_built())
    }
}

#[cfg(not(feature = "nodus"))]
fn not_built() -> CliError {
    CliError::Nodus {
        code: "not-built".into(),
        message: "this helix was built without the `nodus` feature; rebuild with `cargo build --release -p helix-cli --features nodus` (docs/remote.md)".into(),
        retryable: false,
    }
}

fn nodus_command(args: Vec<String>) -> Result<(), CliError> {
    let mut it = args.iter();
    match it.next().map(String::as_str) {
        Some("prepare") => {
            let mut rev = "main".to_string();
            let mut name: Option<String> = None;
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--rev" => {
                        rev = it.next().ok_or_else(|| CliError::Usage("nodus prepare: --rev needs a value".into()))?.clone()
                    }
                    "--name" => {
                        name = Some(it.next().ok_or_else(|| CliError::Usage("nodus prepare: --name needs a value".into()))?.clone())
                    }
                    other => return Err(CliError::Usage(format!("unknown argument '{other}' for nodus prepare"))),
                }
            }
            #[cfg(feature = "nodus")]
            {
                remote::prepare(rev, name)
            }
            #[cfg(not(feature = "nodus"))]
            {
                let _ = (rev, name);
                Err(not_built())
            }
        }
        Some(other) => Err(CliError::Usage(format!("unknown nodus subcommand '{other}' (expected: prepare)"))),
        None => Err(CliError::Usage("nodus: missing subcommand (expected: prepare)".into())),
    }
}

/// Parse, run the Z3 discharge pass, build the elision plan, and enforce
/// the honesty gate: every elided clause must be backed by a VERIFIED
/// (unsat) verdict in this same compile.
fn compile_checked(
    src: &str,
    file: &str,
) -> Result<
    (
        helix_core::ast::Program,
        helix_check::CheckReport,
        helix_core::VerifiedClauses,
        helix_check::BoundsReport,
    ),
    CliError,
> {
    let tokens = match helix_core::lexer::lex(src) {
        Ok(t) => t,
        Err(e) => {
            return Err(CliError::Syntax(ReportedSyntax {
                file: file.to_string(),
                error: e,
            }))
        }
    };
    let program = match helix_core::parser::parse(tokens) {
        Ok(p) => p,
        Err(e) => {
            return Err(CliError::Syntax(ReportedSyntax {
                file: file.to_string(),
                error: e,
            }))
        }
    };
    let (report, bounds) = helix_check::cached_check(&program, src);
    let plan = helix_check::verified_clauses(&report);
    if let Err(msg) = helix_check::assert_elision_backed(&report, &plan) {
        return Err(CliError::Emit(format!("honesty gate: {msg}")));
    }
    let bounds_plan = helix_check::bounds_elision(&bounds);
    if let Err(msg) = helix_check::assert_bounds_backed(&bounds, &bounds_plan) {
        return Err(CliError::Emit(format!("honesty gate: {msg}")));
    }
    Ok((program, report, plan, bounds))
}

/// I1b: overflow-freedom discharge for counted integer reductions and the
/// elision plan built from it (only unsat-backed loops enter the plan).
fn overflow_plan_for(
    program: &helix_core::ast::Program,
    src: &str,
) -> Result<(helix_check::OverflowReport, helix_core::OverflowElision), CliError> {
    let report = helix_check::discharge_overflow(program, src);
    let plan = helix_check::overflow_elision(&report);
    if let Err(msg) = helix_check::assert_overflow_backed(&report, &plan) {
        return Err(CliError::Emit(format!("honesty gate: {msg}")));
    }
    Ok((report, plan))
}

/// K2: freshness analysis for counted elementwise loops over list outputs
/// and the elision plan built from it (only loops whose output list is
/// proven fresh and unshared enter the plan).
fn list_ew_plan_for(
    program: &helix_core::ast::Program,
    src: &str,
) -> Result<(helix_check::ListElementwiseReport, helix_core::ListElementwiseElision), CliError> {
    let report = helix_check::discharge_list_elementwise(program, src);
    let plan = helix_check::list_elementwise_elision(&report);
    if let Err(msg) = helix_check::assert_list_elementwise_backed(&report, &plan) {
        return Err(CliError::Emit(format!("honesty gate: {msg}")));
    }
    Ok((report, plan))
}

/// A/B measurement switch: `HELIX_NO_BOUNDS_ELISION=1` keeps the native
/// bounds guards even at discharged sites (same binary, same discharge).
fn bounds_plan_for(report: &helix_check::BoundsReport) -> helix_core::BoundsElision {
    if std::env::var_os("HELIX_NO_BOUNDS_ELISION").is_some() {
        helix_core::BoundsElision::new()
    } else {
        helix_check::bounds_elision(report)
    }
}

/// C1: produce a native executable for `file`. The executable embeds the
/// program source and the Helix runtime (VM + Cranelift native codegen); at
/// startup the eligible functions are compiled to native code and the rest
/// run in the embedded VM, with contracts checked at call boundaries. The
/// build output labels the native/VM split.
fn build_native(
    file: &str,
    src: &str,
    module: &helix_core::compile::CompiledModule,
    native_plan: &[(String, bool)],
    out: Option<String>,
) -> Result<String, CliError> {
    let plan = native_plan;
    let native: Vec<&str> = plan.iter().filter(|(_, n)| *n).map(|(s, _)| s.as_str()).collect();
    let vm: Vec<&str> = plan.iter().filter(|(_, n)| !*n).map(|(s, _)| s.as_str()).collect();
    let out_path = out.unwrap_or_else(|| {
        std::path::Path::new(file)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("a.out")
            .to_string()
    });
    let cache = std::env::var_os("HELIX_AOT_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache/helix-aot")))
        .ok_or_else(|| CliError::Io("build: cannot locate a cache directory (set HELIX_AOT_DIR)".into()))?;
    let shim_dir = cache.join("shim");
    let target_dir = cache.join("target");
    std::fs::create_dir_all(shim_dir.join("src"))
        .map_err(|e| CliError::Io(format!("build: cannot create {}: {e}", shim_dir.display())))?;
    let core_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../helix-core");
    let cargo_toml = format!(
        "[package]\nname = \"helix-aot-shim\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\nhelix-core = {{ path = {:?} }}\n\n[profile.release]\nopt-level = 3\n",
        core_path.to_string_lossy()
    );
    std::fs::write(shim_dir.join("Cargo.toml"), cargo_toml)
        .map_err(|e| CliError::Io(format!("build: cannot write shim manifest: {e}")))?;
    let main_rs = format!(
        "use std::cell::RefCell;\nuse std::rc::Rc;\n\nconst SRC: &str = {src:?};\nconst FILE: &str = {file:?};\n\nfn main() {{\n    let sink: helix_core::interp::SharedSink = Rc::new(RefCell::new(|s: &str| {{\n        use std::io::Write;\n        let _ = std::io::stdout().write_all(s.as_bytes());\n    }}));\n    match helix_core::run_source(SRC, FILE, helix_core::Backend::Vm, helix_core::Limits::default(), sink) {{\n        Ok(()) => {{}}\n        Err(e) => {{\n            use std::io::Write;\n            let _ = std::io::stdout().flush();\n            eprintln!(\"{{}}\", helix_core::error::render_error_full(&e, SRC, FILE));\n            std::process::exit(1);\n        }}\n    }}\n}}\n"
    );
    std::fs::write(shim_dir.join("src/main.rs"), main_rs)
        .map_err(|e| CliError::Io(format!("build: cannot write shim source: {e}")))?;
    let status = std::process::Command::new("cargo")
        .arg("build")
        .arg("--release")
        .arg("--offline")
        .arg("--manifest-path")
        .arg(shim_dir.join("Cargo.toml"))
        .arg("--target-dir")
        .arg(&target_dir)
        .status()
        .map_err(|e| CliError::Io(format!("build: cannot run cargo: {e}")))?;
    if !status.success() {
        return Err(CliError::Io("build: shim compilation failed".into()));
    }
    let built = target_dir.join("release").join("helix-aot-shim");
    std::fs::copy(&built, &out_path)
        .map_err(|e| CliError::Io(format!("build: cannot write {out_path}: {e}")))?;
    println!(
        "helix build: wrote {out_path} — native executable (embedded Helix runtime: {} of {} functions run as native Cranelift code, {} in the embedded VM; contracts checked at call boundaries)",
        native.len(),
        plan.len(),
        vm.len()
    );
    if !native.is_empty() {
        println!("helix build: native functions: {}", native.join(", "));
    }
    if !vm.is_empty() {
        println!("helix build: VM functions: {}", vm.join(", "));
    }
    Ok(out_path)
}

fn exec_file(file: &str, backend: Backend, limits: Limits) -> Result<(), CliError> {
    let src = std::fs::read_to_string(file)
        .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
    let (program, report, plan, bounds) = compile_checked(&src, file)?;
    eprint!("{}", helix_check::render_compile_log(&report, &src, &plan));
    eprint!("{}", bounds.render());
    let (overflow_report, overflow_plan) = overflow_plan_for(&program, &src)?;
    eprint!("{}", overflow_report.render());
    let (list_ew_report, list_ew_plan) = list_ew_plan_for(&program, &src)?;
    eprint!("{}", list_ew_report.render());
    let stdout: Rc<RefCell<Vec<u8>>> = Rc::new(RefCell::new(Vec::new()));
    let writer = stdout.clone();
    let sink: helix_core::interp::SharedSink = Rc::new(RefCell::new(move |s: &str| {
        use std::io::Write;
        let mut w = writer.borrow_mut();
        let _ = w.write_all(s.as_bytes());
        let _ = std::io::stdout().write_all(s.as_bytes());
    }));
    let bounds_plan = bounds_plan_for(&bounds);
    match run_program_ast_with_all_plans(
        &program,
        &src,
        file,
        backend,
        limits,
        sink,
        &plan,
        &bounds_plan,
        &overflow_plan,
        &list_ew_plan,
    ) {
        Ok(()) => Ok(()),
        Err(e) => {
            // Flush any printed output before reporting the error.
            use std::io::Write;
            let _ = std::io::stdout().flush();
            if matches!(
                e.kind,
                helix_core::ErrorKind::Lex | helix_core::ErrorKind::Parse
            ) {
                Err(CliError::Syntax(ReportedSyntax {
                    file: file.to_string(),
                    error: e,
                }))
            } else {
                let note = e.contract.as_ref().and_then(|info| {
                    helix_check::clause_note(
                        &report,
                        &plan,
                        &info.function,
                        info.clause,
                        info.ordinal,
                    )
                });
                Err(CliError::Runtime(e, file.to_string(), note))
            }
        }
    }
}
