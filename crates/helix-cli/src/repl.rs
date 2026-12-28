//! G3: the interactive REPL (`helix repl`).
//!
//! The REPL runs the same tree-walking evaluator as `helix run`, keeps
//! definitions and globals across inputs, checks contracts live at every
//! call, and prints the static verification status of each `def` when it is
//! entered. Input is multiline: a block (`def`/`if`/`while`/`else`/`elif`)
//! ends on a blank line, and an open bracket or string continues onto the
//! next line. Errors are rendered and the session continues; nothing a user
//! types can crash the session.

use helix_check::check_program;
use helix_core::ast::{Expr, Program, Stmt};
use helix_core::interp::{collecting_sink, Interp, Limits};
use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;

pub enum FeedOutcome {
    NeedMore,
    Evaluated,
    Quit,
}

pub struct Repl {
    interp: Interp<'static>,
    sink_buf: Rc<RefCell<Vec<String>>>,
    session_src: String,
    buffer: String,
    out: Box<dyn Write>,
    err: Box<dyn Write>,
}

impl Repl {
    pub fn new(out: Box<dyn Write>, err: Box<dyn Write>) -> Repl {
        let (sink, buf) = collecting_sink();
        let interp = Interp::new("", "<repl>".to_string(), Limits::default(), sink);
        Repl {
            interp,
            sink_buf: buf,
            session_src: String::new(),
            buffer: String::new(),
            out,
            err,
        }
    }

    pub fn prompt(&self) -> &'static str {
        if self.buffer.is_empty() {
            "helix> "
        } else {
            "...> "
        }
    }

    /// Ctrl-C: drop the partial input, keep the session.
    pub fn interrupt(&mut self) {
        self.buffer.clear();
        let _ = writeln!(self.err, "^C");
    }

    /// End of input: evaluate whatever is buffered.
    pub fn finish(&mut self) {
        if !self.buffer.trim().is_empty() {
            self.eval_buffer();
        }
        self.buffer.clear();
    }

    pub fn feed_line(&mut self, line: &str) -> FeedOutcome {
        let trimmed = line.trim();
        if self.buffer.is_empty() {
            if trimmed.is_empty() {
                return FeedOutcome::Evaluated;
            }
            match trimmed {
                ":quit" | ":exit" | ":q" => return FeedOutcome::Quit,
                ":help" => {
                    self.print_help();
                    return FeedOutcome::Evaluated;
                }
                ":clear" => {
                    self.reset();
                    let _ = writeln!(self.out, "(session cleared)");
                    return FeedOutcome::Evaluated;
                }
                _ => {}
            }
        }
        self.buffer.push_str(line);
        self.buffer.push('\n');
        if needs_more(&self.buffer) {
            return FeedOutcome::NeedMore;
        }
        self.eval_buffer();
        FeedOutcome::Evaluated
    }

    fn print_help(&mut self) {
        let _ = writeln!(
            self.out,
            "helix repl — the same evaluator as `helix run`, with live contract checks.\n\
             \n\
             Enter an expression to print its value, or a statement to run it.\n\
             A block (def/if/while/else/elif) ends on a blank line; an open\n\
             bracket or string continues onto the next line.\n\
             \n\
             :help    this message\n\
             :clear   forget all definitions and globals\n\
             :quit    leave the REPL (also Ctrl-D)\n\
             Ctrl-C   drop the current input and keep the session"
        );
    }

    fn reset(&mut self) {
        let (sink, buf) = collecting_sink();
        self.interp = Interp::new("", "<repl>".to_string(), Limits::default(), sink);
        self.sink_buf = buf;
        self.session_src.clear();
        self.buffer.clear();
    }

    fn eval_buffer(&mut self) {
        let src = std::mem::take(&mut self.buffer);
        let tokens = match helix_core::lexer::lex(&src) {
            Ok(t) => t,
            Err(e) => {
                let _ = writeln!(
                    self.err,
                    "{}",
                    helix_core::error::render_error_full(&e, &src, "<repl>")
                );
                return;
            }
        };
        let input_program = match helix_core::parser::parse(tokens) {
            Ok(p) => p,
            Err(e) => {
                let _ = writeln!(
                    self.err,
                    "{}",
                    helix_core::error::render_error_full(&e, &src, "<repl>")
                );
                return;
            }
        };
        let n_new = input_program.items.len();
        if !self.session_src.is_empty() && !self.session_src.ends_with('\n') {
            self.session_src.push('\n');
        }
        self.session_src.push_str(&src);
        // Parse the whole session so every span (including functions defined
        // in earlier inputs) indexes into one append-only source.
        let acc_tokens = match helix_core::lexer::lex(&self.session_src) {
            Ok(t) => t,
            Err(e) => {
                let _ = writeln!(
                    self.err,
                    "{}",
                    helix_core::error::render_error_full(&e, &self.session_src, "<repl>")
                );
                return;
            }
        };
        let mut acc_program = match helix_core::parser::parse(acc_tokens) {
            Ok(p) => p,
            Err(e) => {
                let _ = writeln!(
                    self.err,
                    "{}",
                    helix_core::error::render_error_full(&e, &self.session_src, "<repl>")
                );
                return;
            }
        };
        let start = acc_program.items.len().saturating_sub(n_new);
        let new_items = acc_program.items.split_off(start);
        let run_program = wrap_expressions(Program { items: new_items });
        self.report_definitions(&run_program);
        let leaked: &'static str = Box::leak(self.session_src.clone().into_boxed_str());
        self.interp.src = leaked;
        self.interp.filename = "<repl>".to_string();
        let result = self.interp.run(&run_program);
        let printed: String = self.sink_buf.borrow_mut().drain(..).collect();
        if !printed.is_empty() {
            let _ = write!(self.out, "{printed}");
            let _ = self.out.flush();
        }
        if let Err(e) = result {
            let _ = writeln!(
                self.err,
                "{}",
                helix_core::error::render_error_full(&e, leaked, "<repl>")
            );
        }
        let _ = self.out.flush();
        let _ = self.err.flush();
    }

    /// Print the static verification status of every function defined in the
    /// current input, checked against the whole session so far.
    fn report_definitions(&mut self, program: &Program) {
        let defined: Vec<String> = program
            .items
            .iter()
            .filter_map(|s| match s {
                Stmt::Def { func, .. } => Some(func.name.clone()),
                _ => None,
            })
            .collect();
        if defined.is_empty() {
            return;
        }
        let acc_tokens = match helix_core::lexer::lex(&self.session_src) {
            Ok(t) => t,
            Err(_) => return,
        };
        let acc_program = match helix_core::parser::parse(acc_tokens) {
            Ok(p) => p,
            Err(_) => return,
        };
        let report = check_program(&acc_program, &self.session_src);
        for name in defined {
            let Some(f) = report.functions.iter().rev().find(|f| f.name == name) else {
                continue;
            };
            if f.clauses.is_empty() {
                let _ = writeln!(self.out, "{name}: no contracts (unchecked)");
                continue;
            }
            let parts: Vec<String> = f
                .clauses
                .iter()
                .map(|c| {
                    let mut s = format!("{} #{} {}", c.clause.as_str(), c.ordinal, c.status.label());
                    if let Some(d) = c.status.detail() {
                        s.push_str(&format!(" ({d})"));
                    }
                    s
                })
                .collect();
            let _ = writeln!(self.out, "{name}: {}", parts.join("; "));
        }
        let _ = self.out.flush();
    }
}

/// Wrap top-level expression statements in `print(...)` so the REPL shows
/// their value, except calls that already print.
fn wrap_expressions(program: Program) -> Program {
    let items = program
        .items
        .into_iter()
        .map(|stmt| match stmt {
            Stmt::Expr { expr } => {
                let already_print = matches!(&expr, Expr::Call { name, .. } if name == "print");
                if already_print {
                    Stmt::Expr { expr }
                } else {
                    let span = expr.span();
                    Stmt::Expr {
                        expr: Expr::Call {
                            name: "print".to_string(),
                            args: vec![expr],
                            span,
                        },
                    }
                }
            }
            other => other,
        })
        .collect();
    Program { items }
}

/// Whether the buffered input needs another line: an open bracket or string
/// always does; a block (first code line ends with `:`) ends on a blank line;
/// a line ending with `:` opens a block.
fn needs_more(buf: &str) -> bool {
    let (depth, in_str) = scan_brackets(buf);
    if depth > 0 || in_str.is_some() {
        return true;
    }
    let last = buf.lines().last().unwrap_or("");
    if last.trim().is_empty() {
        return false;
    }
    let first_code = buf
        .lines()
        .map(strip_comment)
        .find(|l| !l.trim().is_empty());
    if first_code.map_or(false, |l| {
        let t = l.trim();
        t.ends_with(':') || t.starts_with('@')
    }) {
        return true;
    }
    strip_comment(last).trim_end().ends_with(':')
}

fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str: Option<u8> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if let Some(q) = in_str {
            if b == q {
                in_str = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => in_str = Some(b),
            b'#' => return &line[..i],
            _ => {}
        }
    }
    line
}

fn scan_brackets(src: &str) -> (i32, Option<u8>) {
    let mut depth = 0i32;
    let mut in_str: Option<u8> = None;
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = in_str {
            if b == q {
                in_str = None;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' | b'\'' => in_str = Some(b),
            b'#' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    (depth, in_str)
}

/// Run the interactive session on stdin/stdout. Uses rustyline when stdin is
/// a terminal (arrow-key editing, history); reads plain lines when piped.
pub fn run_repl() -> Result<(), String> {
    use std::io::IsTerminal;
    let mut repl = Repl::new(Box::new(std::io::stdout()), Box::new(std::io::stderr()));
    if std::io::stdin().is_terminal() {
        let mut rl = rustyline::DefaultEditor::new().map_err(|e| format!("repl: {e}"))?;
        loop {
            match rl.readline(repl.prompt()) {
                Ok(line) => {
                    let outcome = repl.feed_line(&line);
                    if !line.trim().is_empty() {
                        let _ = rl.add_history_entry(line.as_str());
                    }
                    if matches!(outcome, FeedOutcome::Quit) {
                        break;
                    }
                }
                Err(rustyline::error::ReadlineError::Interrupted) => {
                    repl.interrupt();
                }
                Err(rustyline::error::ReadlineError::Eof) => {
                    repl.finish();
                    break;
                }
                Err(e) => return Err(format!("repl: {e}")),
            }
        }
    } else {
        use std::io::BufRead;
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = line.map_err(|e| format!("repl: {e}"))?;
            if matches!(repl.feed_line(&line), FeedOutcome::Quit) {
                break;
            }
        }
        repl.finish();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone)]
    struct SharedBuf(Rc<RefCell<Vec<u8>>>);
    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    impl SharedBuf {
        fn text(&self) -> String {
            String::from_utf8_lossy(&self.0.borrow()).to_string()
        }
    }

    fn session() -> (Repl, SharedBuf, SharedBuf) {
        let out = SharedBuf(Rc::new(RefCell::new(Vec::new())));
        let err = SharedBuf(Rc::new(RefCell::new(Vec::new())));
        let repl = Repl::new(Box::new(out.clone()), Box::new(err.clone()));
        (repl, out, err)
    }

    fn feed(repl: &mut Repl, input: &str) {
        for line in input.lines() {
            repl.feed_line(line);
        }
    }

    #[test]
    fn expressions_print_values_and_globals_persist() {
        let (mut repl, out, _err) = session();
        feed(&mut repl, "1 + 2\nx = 10\nx * 2\n");
        assert_eq!(out.text(), "3\n20\n");
    }

    #[test]
    fn multiline_blocks_and_brackets() {
        let (mut repl, out, _err) = session();
        feed(&mut repl, "xs = [1.0,\n  2.0,\n  3.0]\nlen(xs)\n");
        assert_eq!(out.text(), "3\n");
        feed(&mut repl, "def sq(x):\n    return x * x\n\nsq(7)\n");
        assert_eq!(out.text(), "3\nsq: no contracts (unchecked)\n49\n");
    }

    #[test]
    fn contracts_are_checked_live_and_status_is_shown() {
        let (mut repl, out, err) = session();
        feed(
            &mut repl,
            "@requires(n > 0)\n@ensures(result > 0)\ndef f(n):\n    return n\n\nf(3)\nf(-1)\n",
        );
        let o = out.text();
        assert!(o.contains("f: requires #1"), "{o}");
        assert!(o.contains("ensures #1 VERIFIED"), "{o}");
        assert!(o.contains("3\n"), "{o}");
        let e = err.text();
        assert!(e.contains("error[contract-violation]"), "{e}");
        assert!(e.contains("requires #1 of 'f' failed: n > 0 is false"), "{e}");
        // The session survives the violation.
        feed(&mut repl, "f(5)\n");
        assert!(out.text().ends_with("5\n"), "{}", out.text());
    }

    #[test]
    fn verified_definition_shows_verified_status() {
        let (mut repl, out, _err) = session();
        feed(
            &mut repl,
            "@requires(n >= 0)\n@ensures(result == sum(i, 0, n, a[i]))\ndef total(a, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i]\n        i = i + 1\n    return acc\n\n",
        );
        let o = out.text();
        assert!(o.contains("ensures #1 VERIFIED"), "{o}");
    }

    #[test]
    fn errors_never_crash_the_session() {
        let (mut repl, out, err) = session();
        feed(&mut repl, "x = = 1\n1 / 0\nmissing\nprint(\"alive\")\n");
        let e = err.text();
        assert!(e.contains("error[syntax]"), "{e}");
        assert!(e.contains("error[zero-division]"), "{e}");
        assert!(e.contains("error[name]"), "{e}");
        assert_eq!(out.text(), "alive\n");
    }

    #[test]
    fn redefinition_and_clear() {
        let (mut repl, out, _err) = session();
        feed(&mut repl, "def f():\n    return 1\n\nf()\n");
        feed(&mut repl, "def f():\n    return 2\n\nf()\n");
        assert_eq!(
            out.text(),
            "f: no contracts (unchecked)\n1\nf: no contracts (unchecked)\n2\n"
        );
        feed(&mut repl, ":clear\n");
        assert!(out.text().contains("(session cleared)"));
        feed(&mut repl, "f()\n");
        assert!(out.text().contains("(session cleared)"));
    }

    #[test]
    fn quit_command_stops_the_session() {
        let (mut repl, _out, _err) = session();
        assert!(matches!(repl.feed_line(":quit"), FeedOutcome::Quit));
        assert!(matches!(repl.feed_line(":q"), FeedOutcome::Quit));
    }

    #[test]
    fn multiline_detection() {
        assert!(!needs_more("x = 1\n"));
        assert!(needs_more("def f(x):\n"));
        assert!(needs_more("def f(x):\n    return x\n"));
        assert!(!needs_more("def f(x):\n    return x\n\n"));
        assert!(needs_more("xs = [1.0,\n"));
        assert!(!needs_more("xs = [1.0,\n  2.0]\n"));
        assert!(needs_more("@requires(n > 0)\n"));
        assert!(!needs_more("@requires(n > 0)\ndef f(n):\n    return n\n\n"));
    }
}
