//! The `braid` command.
//!
//! Usage:
//!   braid run file.bra        run on the tree-walking evaluator
//!   braid run --vm file.bra   run on the bytecode VM
//!   braid dis file.bra        print the disassembly
//!
//! Exit codes: 0 success, 1 runtime error (incl. contract violations),
//! 2 syntax error, 64 usage error.

use braid_core::{run_source, Backend, Limits};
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
                    eprintln!("braid: cannot read {}: {e}", err.file);
                    return ExitCode::FAILURE;
                }
            };
            eprintln!("{}", braid_core::error::render_error_full(&err.error, &src, &err.file));
            ExitCode::from(2)
        }
        Err(CliError::Runtime(err, file)) => {
            let src = std::fs::read_to_string(&file).unwrap_or_default();
            eprintln!("{}", braid_core::error::render_error_full(&err, &src, &file));
            ExitCode::from(1)
        }
        Err(CliError::Io(msg)) => {
            eprintln!("braid: {msg}");
            ExitCode::FAILURE
        }
    }
}

struct ReportedSyntax {
    file: String,
    error: braid_core::BraidError,
}

enum CliError {
    Usage(String),
    Syntax(ReportedSyntax),
    Runtime(braid_core::BraidError, String),
    Io(String),
}

const USAGE: &str = "usage:
  braid run [--vm] <file.bra>    run a program (evaluator, or bytecode VM)
  braid dis <file.bra>           print the compiled bytecode
  braid --help                   show this help";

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
            for a in it {
                match a.as_str() {
                    "--vm" => vm = true,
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
            exec_file(&file, if vm { Backend::Vm } else { Backend::Interp })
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
            match braid_core::program::disassemble(&src) {
                Ok(text) => {
                    print!("{text}");
                    Ok(())
                }
                Err(e) => Err(CliError::Syntax(ReportedSyntax { file, error: e })),
            }
        }
        other => Err(CliError::Usage(format!("unknown command '{other}'"))),
    }
}

fn exec_file(file: &str, backend: Backend) -> Result<(), CliError> {
    let src = std::fs::read_to_string(file)
        .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
    let stdout: Rc<RefCell<Vec<u8>>> = Rc::new(RefCell::new(Vec::new()));
    let writer = stdout.clone();
    let sink: braid_core::interp::SharedSink = Rc::new(RefCell::new(move |s: &str| {
        use std::io::Write;
        let mut w = writer.borrow_mut();
        let _ = w.write_all(s.as_bytes());
        let _ = std::io::stdout().write_all(s.as_bytes());
    }));
    let limits = Limits::default();
    match run_source(&src, file, backend, limits, sink) {
        Ok(()) => Ok(()),
        Err(e) => {
            // Flush any printed output before reporting the error.
            use std::io::Write;
            let _ = std::io::stdout().flush();
            if matches!(
                e.kind,
                braid_core::ErrorKind::Lex | braid_core::ErrorKind::Parse
            ) {
                Err(CliError::Syntax(ReportedSyntax {
                    file: file.to_string(),
                    error: e,
                }))
            } else {
                Err(CliError::Runtime(e, file.to_string()))
            }
        }
    }
}
