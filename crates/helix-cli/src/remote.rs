//! `helix run --on nodus`: run a kernel in a Nodus Compute sandbox.
//!
//! Compiled only with the `nodus` cargo feature. `helix-core` and
//! `helix-check` stay I/O-free; every network call lives here and goes
//! through the generated Nodus Rust SDK (`nodus_compute::BlockingClient`).
//!
//! Order of operations (docs/remote.md has the user-facing version):
//!
//! 1. **Local gate.** Parse, run the Z3 discharge pass, and enforce the
//!    honesty gates, exactly as `helix run` does. If a call site's
//!    `requires` clause has a Z3 counterexample, refuse. Nothing has been
//!    sent over the network at this point, so nothing is billed.
//! 2. **Manifest.** Build the verification manifest locally (the same bytes
//!    `helix build` writes).
//! 3. **Sandbox.** `sandbox.create` from a snapshot that has `helix`
//!    installed, `sandbox.write_file` for the source, the manifest and a
//!    runner script, `sandbox.run_command` for the runner, which first runs
//!    `helix verify --manifest` (so a version skew between the local and the
//!    remote helix fails loudly) and then `helix run`. Then
//!    `sandbox.read_file` for stdout and stderr, and `sandbox.kill`.
//!
//! The sandbox is killed on success, on every error after it was created,
//! on a worker panic (the main thread sees the channel close) and on Ctrl-C (a SIGINT flag that the main thread
//! watches while a worker thread makes the calls). Its `timeout_seconds` is
//! the backstop if the process is killed outright.

use crate::{bounds_plan_for, compile_checked, list_ew_plan_for, overflow_plan_for, CliError};
use nodus_compute::{
    BlockingClient, NodusError, SandboxCreateInput, SandboxKillInput, SandboxReadFileInput,
    SandboxRunCommandInput, SandboxSnapshotCreateInput, SandboxSnapshotListInput,
    SandboxWriteFileInput,
};
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

/// Snapshot name `helix nodus prepare` writes and `helix run --on nodus`
/// looks up when no `--template` is given.
fn snapshot_name() -> String {
    format!("helix-{}", env!("CARGO_PKG_VERSION"))
}

const REMOTE_DIR: &str = "/work";
const HELIX_REPO: &str = "https://github.com/nodus-compute/nodus-helix";

pub struct RemoteRun {
    pub file: String,
    pub vm: bool,
    pub max_steps: Option<u64>,
    pub template: Option<String>,
    pub keep: bool,
    pub timeout: u64,
    pub allow_checked_calls: bool,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

fn nodus_err(e: NodusError) -> CliError {
    CliError::Nodus { code: e.code, message: e.message, retryable: e.retryable }
}

fn nerr(code: &str, message: impl Into<String>) -> CliError {
    CliError::Nodus { code: code.into(), message: message.into(), retryable: false }
}

// ---------------------------------------------------------------------------
// Step 1 and 2: the local gate and the manifest (no network)
// ---------------------------------------------------------------------------

struct Prepared {
    src: String,
    manifest: String,
    remote_name: String,
}

fn local_gate(opts: &RemoteRun) -> Result<Prepared, CliError> {
    let file = &opts.file;
    let src = std::fs::read_to_string(file)
        .map_err(|e| CliError::Io(format!("cannot read {file}: {e}")))?;
    let (program, report, plan, bounds) = compile_checked(&src, file)?;
    eprint!("{}", helix_check::render_compile_log(&report, &src, &plan));
    eprint!("{}", bounds.render());
    let (overflow_report, _) = overflow_plan_for(&program, &src)?;
    eprint!("{}", overflow_report.render());
    let (list_ew_report, _) = list_ew_plan_for(&program, &src)?;
    eprint!("{}", list_ew_report.render());

    // A call site whose `requires` clause Z3 could not entail and for which
    // it produced a model: the caller may break the callee's contract. The
    // label is a solver hint, not a run, so the local run would keep the
    // runtime check; a remote run is refused because it would be billed.
    let mut refuted = Vec::new();
    for site in &report.call_sites {
        for (ordinal, status) in &site.requires {
            if let helix_check::DischargeStatus::Checked { reason } = status {
                if reason.starts_with("counterexample") {
                    refuted.push((site.line, site.callee.clone(), *ordinal, reason.clone()));
                }
            }
        }
    }
    if !refuted.is_empty() {
        for (line, callee, ordinal, reason) in &refuted {
            eprintln!(
                "error[remote-gate]: {file}:{line}: the call to '{callee}' may violate requires #{ordinal}: {reason}"
            );
        }
        if opts.allow_checked_calls {
            eprintln!(
                "nodus: --allow-checked-calls given; running remotely with the runtime check kept"
            );
        } else {
            eprintln!(
                "helix: not creating a Nodus sandbox: fix the call or the contract, or pass --allow-checked-calls to run it remotely with the runtime check kept. No API call was made and nothing was billed."
            );
            return Err(CliError::Exit(1));
        }
    }

    let remote_name = std::path::Path::new(file)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| s.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)))
        .unwrap_or("kernel.hx")
        .to_string();
    let module = helix_core::compile::compile_with_plans(&program, &src, &plan, &bounds_plan_for(&bounds));
    let native_plan = helix_core::native::plan(&module);
    let manifest = helix_check::manifest::build_manifest(
        &remote_name, &src, &report, &plan, &bounds, &native_plan,
    );
    Ok(Prepared { src, manifest, remote_name })
}

// ---------------------------------------------------------------------------
// Sandbox lifecycle: create, always kill
// ---------------------------------------------------------------------------

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

extern "C" fn on_sigint(_: libc::c_int) {
    INTERRUPTED.store(true, Ordering::SeqCst);
    // A second Ctrl-C ends the process at once (the sandbox's own timeout
    // reclaims it then). `signal` is async-signal-safe.
    unsafe {
        libc::signal(libc::SIGINT, libc::SIG_DFL);
    }
}

fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

/// What the cleanup paths share: the sandbox ID once `sandbox.create`
/// returned, and whether a kill has been sent.
#[derive(Default)]
struct Shared {
    id: Mutex<Option<String>>,
    killed: AtomicBool,
}

impl Shared {
    /// Send `sandbox.kill` once, from whichever path gets here first.
    fn kill(&self, client: &BlockingClient) -> Option<Duration> {
        let id = self.id.lock().ok()?.clone()?;
        if self.killed.swap(true, Ordering::SeqCst) {
            return None;
        }
        let t = Instant::now();
        match client.call(SandboxKillInput { sandbox_id: id.clone() }) {
            Ok(_) => Some(t.elapsed()),
            Err(e) => {
                eprintln!(
                    "warning: could not kill sandbox {id}: error[nodus-{}]: {}; it ends by itself when its timeout passes",
                    e.code, e.message
                );
                None
            }
        }
    }
}

pub struct Session {
    client: BlockingClient,
    id: String,
    timings: Vec<(&'static str, Duration)>,
}

impl Session {
    fn step<T>(&mut self, label: &'static str, f: impl FnOnce(&BlockingClient, &str) -> Result<T, CliError>) -> Result<T, CliError> {
        if interrupted() {
            return Err(nerr("interrupted", "interrupted"));
        }
        let t = Instant::now();
        let out = f(&self.client, &self.id);
        self.timings.push((label, t.elapsed()));
        out
    }
}

/// Create a sandbox, run `body` against it on a worker thread, and kill it
/// afterwards unless `keep` (Ctrl-C always kills). Prints one timing line.
fn with_sandbox<T: Send + 'static>(
    create: SandboxCreateInput,
    keep: bool,
    body: impl FnOnce(&mut Session) -> Result<T, CliError> + Send + 'static,
) -> Result<T, CliError> {
    // Fail before anything is sent if the credential is missing.
    if std::env::var("NODUS_API_KEY").map(|k| k.is_empty()).unwrap_or(true) {
        return Err(nerr(
            "auth",
            "NODUS_API_KEY is not set; create a key in the Nodus console and export it (NODUS_API_URL overrides https://api.nodus-compute.ai)",
        ));
    }
    INTERRUPTED.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, on_sigint as extern "C" fn(libc::c_int) as libc::sighandler_t);
    }
    let shared = Arc::new(Shared::default());
    let worker_shared = shared.clone();
    let (tx, rx) = mpsc::channel();
    let total = Instant::now();
    let template = create.template.clone().unwrap_or_else(|| "base".into());
    std::thread::spawn(move || {
        let result = (|| {
            let client = BlockingClient::from_env().map_err(nodus_err)?;
            let t = Instant::now();
            let out = client.call(create).map_err(nodus_err)?;
            let create_time = t.elapsed();
            let id = sandbox_id(&out)
                .ok_or_else(|| nerr("decode_error", format!("sandbox.create returned no sandbox ID: {out}")))?;
            *worker_shared.id.lock().unwrap() = Some(id.clone());
            eprintln!("nodus: sandbox {id} created from template {template} in {:.2} s", create_time.as_secs_f64());
            let mut session = Session { client, id: id.clone(), timings: vec![("create", create_time)] };
            let result = body(&mut session);
            // Kill here, on success and on error, so its time is reported.
            if !keep || interrupted() {
                if let Some(d) = worker_shared.kill(&session.client) {
                    session.timings.push(("kill", d));
                }
            } else {
                eprintln!("nodus: --keep: sandbox {id} left running; it ends by itself when its timeout passes");
            }
            Ok((result, session.timings))
        })();
        let _ = tx.send(result);
    });

    let mut interrupt_reported = false;
    let outcome = loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(r) => break r,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                // The worker panicked: kill from here.
                if let Ok(c) = BlockingClient::from_env() {
                    shared.kill(&c);
                }
                break Err(nerr("internal", "the Nodus worker thread stopped unexpectedly"));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        if interrupted() && !interrupt_reported {
            interrupt_reported = true;
            eprintln!("\nnodus: interrupted; killing the sandbox");
            let id_known = shared.id.lock().map(|g| g.is_some()).unwrap_or(false);
            if id_known {
                if let Ok(c) = BlockingClient::from_env() {
                    shared.kill(&c);
                }
                unsafe {
                    libc::signal(libc::SIGINT, libc::SIG_DFL);
                }
                return Err(CliError::Exit(130));
            }
            // sandbox.create is still in flight: the worker kills the
            // sandbox as soon as it returns (it checks the flag after
            // storing the ID), so keep waiting for it.
        }
    };
    unsafe {
        libc::signal(libc::SIGINT, libc::SIG_DFL);
    }
    let (result, timings) = outcome?;
    let mut line: Vec<String> = timings.iter().map(|(l, d)| format!("{l} {:.2} s", d.as_secs_f64())).collect();
    line.push(format!("total {:.2} s", total.elapsed().as_secs_f64()));
    eprintln!("nodus: {}", line.join(" · "));
    if interrupted() {
        return Err(CliError::Exit(130));
    }
    result
}

fn sandbox_id(v: &Value) -> Option<String> {
    ["sandboxID", "sandbox_id", "id"]
        .iter()
        .find_map(|k| v.get(*k).and_then(Value::as_str))
        .map(str::to_string)
}

// ---------------------------------------------------------------------------
// helix run --on nodus
// ---------------------------------------------------------------------------

/// The runner script. `start` launches the job once (an exclusive mkdir, so
/// an SDK retry cannot start it twice) and both modes then wait up to 45 s
/// for it, so a short kernel finishes in a single `run_command` and a long
/// one is polled without hitting the HTTP client's 60 s timeout.
fn runner_script(name: &str, run_args: &str) -> String {
    format!(
        r#"#!/bin/sh
# Written by `helix run --on nodus`.
cd {REMOTE_DIR} || exit 96
finish() {{ echo "$1" > exit_code.tmp && mv exit_code.tmp exit_code; }}
if [ "$1" = job ]; then
  if ! command -v helix >/dev/null 2>&1; then
    echo "helix is not installed in this sandbox; run 'helix nodus prepare' and pass its snapshot with --template" > stderr.txt
    : > stdout.txt; finish 95; exit 0
  fi
  if ! helix verify --manifest {name}.manifest.json {name} > verify.log 2>&1; then
    cp verify.log stderr.txt; : > stdout.txt; finish 97; exit 0
  fi
  helix run {run_args} {name} > stdout.txt 2> stderr.txt
  finish $?
  exit 0
fi
if [ "$1" = start ] && mkdir .started 2>/dev/null; then
  nohup sh {REMOTE_DIR}/run.sh job > /dev/null 2>&1 &
fi
i=0
while [ ! -f exit_code ] && [ $i -lt 900 ]; do sleep 0.05; i=$((i+1)); done
if [ -f exit_code ]; then cat exit_code; else echo pending; fi
"#
    )
}

fn write(c: &BlockingClient, id: &str, path: String, content: String) -> Result<(), CliError> {
    c.call(SandboxWriteFileInput { sandbox_id: id.into(), path, content, user: Some("root".into()) })
        .map(|_| ())
        .map_err(nodus_err)
}

fn read(c: &BlockingClient, id: &str, path: String) -> Result<String, CliError> {
    let out = c
        .call(SandboxReadFileInput { sandbox_id: id.into(), path: path.clone(), user: Some("root".into()) })
        .map_err(nodus_err)?;
    if out.encoding.as_deref().is_some_and(|e| e != "utf-8" && e != "utf8" && e != "text") {
        return Err(nerr("decode_error", format!("{path} is not UTF-8 text")));
    }
    Ok(out.content.unwrap_or_default())
}

fn sh(c: &BlockingClient, id: &str, command: &str, timeout: i64) -> Result<(i64, String, String), CliError> {
    let out = c
        .call(SandboxRunCommandInput {
            sandbox_id: id.into(),
            command: command.into(),
            cwd: None,
            timeout_seconds: Some(timeout),
            user: Some("root".into()),
        })
        .map_err(nodus_err)?;
    if out.timed_out == Some(true) {
        return Err(nerr("timeout", format!("`{command}` timed out after {timeout} s")));
    }
    Ok((out.exit_code.unwrap_or(-1), out.stdout.unwrap_or_default(), out.stderr.unwrap_or_default()))
}

/// Find the newest snapshot named `helix-<version>` in this workspace.
fn find_template(client: &BlockingClient) -> Result<String, CliError> {
    let name = snapshot_name();
    let list = client
        .call(SandboxSnapshotListInput { sandbox_id: None, name: Some(name.clone()) })
        .map_err(nodus_err)?;
    let mut best: Option<(String, String)> = None;
    for s in &list {
        if s.get("name").and_then(Value::as_str).is_some_and(|n| n != name) {
            continue;
        }
        let id = match ["snapshot_id", "snapshotID", "id"].iter().find_map(|k| s.get(*k).and_then(Value::as_str)) {
            Some(id) => id.to_string(),
            None => continue,
        };
        let at = ["created_at", "createdAt"]
            .iter()
            .find_map(|k| s.get(*k).map(|v| v.to_string()))
            .unwrap_or_default();
        if best.as_ref().is_none_or(|(_, b)| at >= *b) {
            best = Some((id, at));
        }
    }
    best.map(|(id, _)| id).ok_or_else(|| {
        nerr(
            "no-template",
            format!(
                "this workspace has no '{name}' snapshot with helix installed; run `helix nodus prepare` once (it builds helix in a sandbox and snapshots it), or pass --template <snapshot-id>"
            ),
        )
    })
}

pub fn run(opts: RemoteRun) -> Result<(), CliError> {
    let prepared = local_gate(&opts)?;

    let template = match opts.template.clone().or_else(|| std::env::var("NODUS_HELIX_TEMPLATE").ok().filter(|s| !s.is_empty())) {
        Some(t) => t,
        None => {
            if std::env::var("NODUS_API_KEY").map(|k| k.is_empty()).unwrap_or(true) {
                return Err(nerr("auth", "NODUS_API_KEY is not set; create a key in the Nodus console and export it (NODUS_API_URL overrides https://api.nodus-compute.ai)"));
            }
            let client = BlockingClient::from_env().map_err(nodus_err)?;
            let t = Instant::now();
            let id = find_template(&client)?;
            eprintln!("nodus: template {id} ('{}') found in {:.2} s", snapshot_name(), t.elapsed().as_secs_f64());
            id
        }
    };

    let mut run_args = Vec::new();
    if opts.vm {
        run_args.push("--vm".to_string());
    }
    if let Some(m) = opts.max_steps {
        run_args.push(format!("--max-steps {m}"));
    }
    let run_args = run_args.join(" ");
    let timeout = opts.timeout;
    let create = SandboxCreateInput {
        template: Some(template),
        // The backstop: even if this process dies, the sandbox ends.
        timeout_seconds: Some(timeout as i64 + 120),
    };

    let (code, stdout, stderr) = with_sandbox(create, opts.keep, move |s| {
        let name = prepared.remote_name.clone();
        s.step("upload", |c, id| {
            write(c, id, format!("{REMOTE_DIR}/{name}"), prepared.src.clone())?;
            write(c, id, format!("{REMOTE_DIR}/{name}.manifest.json"), prepared.manifest.clone())?;
            write(c, id, format!("{REMOTE_DIR}/run.sh"), runner_script(&name, &run_args))
        })?;
        let deadline = Instant::now() + Duration::from_secs(timeout);
        let code = s.step("run", |c, id| {
            let mut mode = "start";
            loop {
                let (rc, out, err) = sh(c, id, &format!("sh {REMOTE_DIR}/run.sh {mode}"), 55)?;
                if rc != 0 {
                    return Err(nerr("runner", format!("the runner script failed (exit {rc}): {}", err.trim())));
                }
                match out.trim().parse::<i32>() {
                    Ok(code) => return Ok(code),
                    Err(_) if out.trim() == "pending" => {}
                    Err(_) => return Err(nerr("runner", format!("unexpected runner output: {}", out.trim()))),
                }
                if interrupted() {
                    return Err(nerr("interrupted", "interrupted"));
                }
                if Instant::now() >= deadline {
                    return Err(nerr("timeout", format!("the kernel did not finish within --timeout {timeout} s")));
                }
                mode = "wait";
            }
        })?;
        let (stdout, stderr) = s.step("read", |c, id| {
            Ok((read(c, id, format!("{REMOTE_DIR}/stdout.txt"))?, read(c, id, format!("{REMOTE_DIR}/stderr.txt"))?))
        })?;
        Ok((code, stdout, stderr))
    })?;

    print!("{stdout}");
    use std::io::Write;
    let _ = std::io::stdout().flush();
    match code {
        0 => Ok(()),
        95 => Err(nerr("helix-missing", stderr.trim().to_string())),
        97 => {
            eprint!("{stderr}");
            Err(nerr(
                "version-skew",
                "the sandbox's helix derived a different verification manifest than this helix; rebuild the template with `helix nodus prepare` at this helix's commit",
            ))
        }
        c => {
            eprintln!("nodus: remote helix exited with status {c}; its stderr follows");
            eprint!("{stderr}");
            Err(CliError::Exit(u8::try_from(c).unwrap_or(1)))
        }
    }
}

// ---------------------------------------------------------------------------
// helix nodus prepare
// ---------------------------------------------------------------------------

fn prepare_script(rev: &str) -> String {
    format!(
        r#"#!/bin/bash
# Written by `helix nodus prepare`: installs helix into /usr/local/bin.
set -euo pipefail
exec > /root/helix-prepare.log 2>&1
s=$(date +%s)
export DEBIAN_FRONTEND=noninteractive
( apt-get update -qq && apt-get install -y -qq libz3-dev libclang-dev clang ) &
( curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal ) &
wait
echo "deps $(( $(date +%s) - s )) s"
Z3_SYS_Z3_HEADER=/usr/include/z3.h ~/.cargo/bin/cargo install --locked --quiet \
  --git {HELIX_REPO} --rev {rev} --root /usr/local helix-cli
rm -rf ~/.cargo/registry ~/.cargo/git
helix --help > /dev/null
echo "total $(( $(date +%s) - s )) s"
"#
    )
}

pub fn prepare(rev: String, name: Option<String>) -> Result<(), CliError> {
    if !rev.chars().all(|c| c.is_ascii_alphanumeric() || "._-/".contains(c)) {
        return Err(CliError::Usage(format!("nodus prepare: bad --rev '{rev}'")));
    }
    let name = name.unwrap_or_else(snapshot_name);
    eprintln!("nodus: building helix at {HELIX_REPO} rev {rev} in a sandbox (a few minutes, once per workspace)");
    let create = SandboxCreateInput { template: None, timeout_seconds: Some(45 * 60) };
    let snap = with_sandbox(create, false, move |s| {
        s.step("upload", |c, id| write(c, id, "/root/helix-prepare.sh".into(), prepare_script(&rev)))?;
        s.step("install", |c, id| {
            let (rc, _, err) = sh(c, id, "rm -f /root/helix-prepare.rc; (nohup bash -c 'bash /root/helix-prepare.sh; echo $? > /root/helix-prepare.rc' >/dev/null 2>&1 &)", 30)?;
            if rc != 0 {
                return Err(nerr("runner", format!("could not start the install: {}", err.trim())));
            }
            let deadline = Instant::now() + Duration::from_secs(40 * 60);
            loop {
                let (_, out, _) = sh(
                    c,
                    id,
                    "i=0; while [ ! -f /root/helix-prepare.rc ] && [ $i -lt 450 ]; do sleep 0.1; i=$((i+1)); done; cat /root/helix-prepare.rc 2>/dev/null || echo pending",
                    55,
                )?;
                match out.trim() {
                    "0" => return Ok(()),
                    "pending" if Instant::now() < deadline && !interrupted() => continue,
                    "pending" => return Err(nerr("timeout", "the helix install did not finish")),
                    other => {
                        let (_, log, _) = sh(c, id, "tail -30 /root/helix-prepare.log", 30)?;
                        return Err(nerr("install-failed", format!("the helix install exited {other}:\n{log}")));
                    }
                }
            }
        })?;
        let (_, log, _) = sh(&s.client, &s.id, "cat /root/helix-prepare.log; helix --help | head -1", 30)?;
        eprint!("{}", log.lines().filter(|l| l.starts_with("deps ") || l.starts_with("total ")).map(|l| format!("nodus: install {l}\n")).collect::<String>());
        s.step("snapshot", |c, id| {
            let out = c
                .call(SandboxSnapshotCreateInput { sandbox_id: id.into(), name: Some(name.clone()) })
                .map_err(nodus_err)?;
            ["snapshot_id", "snapshotID", "id"]
                .iter()
                .find_map(|k| out.get(*k).and_then(Value::as_str))
                .map(str::to_string)
                .ok_or_else(|| nerr("decode_error", format!("sandbox.snapshot.create returned no ID: {out}")))
        })
    })?;
    println!("{snap}");
    eprintln!("nodus: snapshot {snap} is ready; `helix run --on nodus` finds it by name, or pass --template {snap}");
    Ok(())
}
