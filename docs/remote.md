# Remote runs on Nodus Compute (`helix run --on nodus`)

`helix run --on nodus <file.hx>` checks a kernel locally, then runs it in a
[Nodus Compute](https://nodus-compute.ai) sandbox and prints the remote
stdout as if it had run locally. Contracts are checked on your machine
first, so a kernel the gate refuses never creates (or bills) a sandbox.

It is behind the `nodus` cargo feature, off by default. `helix-core` and
`helix-check` stay I/O-free; all network code is in
`crates/helix-cli/src/remote.rs`, which calls the Nodus Rust SDK's
`BlockingClient` from the public [Nodus SDK](https://github.com/nodus-compute/sdk)
(`nodus-compute`, pinned to tag `v0.1.0`).

## Build and set up

```console
$ cargo build --release -p helix-cli --features nodus
$ export NODUS_API_KEY=...            # a Nodus API key; never commit it
$ # optional: export NODUS_API_URL=... (default https://api.nodus-compute.ai)

# once per workspace: build helix in a sandbox and snapshot it (~105 s)
$ target/release/helix nodus prepare --rev <helix commit>
snap-788ee820f4944965b77139b8
```

`helix nodus prepare` creates a base sandbox, installs Z3, libclang and
Rust, runs `cargo install --locked --git https://github.com/nodus-compute/nodus-helix --rev <rev> helix-cli`,
snapshots the sandbox as `helix-<version>` and kills it. `helix run --on
nodus` finds that snapshot by name; `--template <snapshot-id>` or
`NODUS_HELIX_TEMPLATE` picks one explicitly.

## Usage

```text
helix run --on nodus [--template ID] [--keep] [--timeout SECS]
          [--allow-checked-calls] [--vm] [--max-steps N] <file.hx>
```

| Flag | Meaning |
|---|---|
| `--template ID` | Snapshot to start from (default: the newest `helix-<version>` snapshot) |
| `--timeout SECS` | How long the kernel may run (default 300). The sandbox itself ends 120 s after that whatever happens |
| `--keep` | Leave the sandbox running after a normal finish or an error, for debugging. Ctrl-C still kills it |
| `--allow-checked-calls` | Run even if the remote gate refuses (see below); the runtime check stays on |
| `--vm`, `--max-steps N` | Passed through to the remote `helix run` |
| `--gpu TYPE[:N]` | Planned, not supported: the Nodus catalog has no operation that runs a command on a GPU instance yet, so it fails with `error[nodus-planned]` before any call |

Stdout is the kernel's stdout only, so it can be diffed against a local
run. Progress and timings go to stderr as `nodus:` lines. Exit codes
match `helix run` (0, 1 runtime error or contract violation, 2 syntax
error, 64 usage), plus 130 after Ctrl-C. A Nodus API failure prints
`error[nodus-<code>]: <message>` and exits 1.

## What happens, in order

1. **Local gate (no network).** Parse, run the Z3 discharge pass, and
   enforce the honesty gates, exactly as `helix run` does, printing the
   same compile log. Then the remote gate: if any call site's `requires`
   clause is CHECKED with a Z3 counterexample, print
   `error[remote-gate]`, make no API call and exit 1.
2. **Manifest.** Build the verification manifest locally (the bytes
   `helix build` writes).
3. **Template.** `sandbox.snapshot.list {name: "helix-<version>"}` unless
   `--template` was given.
4. **Sandbox.** `sandbox.create {template, timeout_seconds: timeout+120}`,
   then three `sandbox.write_file` calls (source, manifest, runner script),
   then `sandbox.run_command` for the runner. The runner first runs `helix
   verify --manifest`, so if the sandbox's helix derives a different
   verification result the run fails with `error[nodus-version-skew]`.
   It then runs `helix run`, then waits up to 45 s for it. A longer kernel
   is polled with further `run_command` calls, because the SDK's HTTP
   timeout is 60 s. Then come two `sandbox.read_file` calls for stdout and
   stderr, and finally `sandbox.kill`.

The worker thread makes the API calls while the main thread watches a
SIGINT flag. The sandbox is killed on success, on any error after
`create`, if the worker panics, and on Ctrl-C, including a Ctrl-C while
`create` is still in flight: the worker kills it as soon as the ID
arrives. A second Ctrl-C exits at once and leaves the sandbox to its own
timeout.

## Design choices

* **A pinned git dependency on the public SDK.** The SDK crate
  `nodus-compute` lives in the public
  [nodus-compute/sdk](https://github.com/nodus-compute/sdk) repository,
  generated from the Nodus API catalog. helix-cli depends on it by git
  tag (`v0.1.0`), and Cargo finds the crate inside that repository by
  name. Cargo resolves optional dependencies into `Cargo.lock`, so the
  default build fetches the repository once when resolving, but compiles
  none of it unless `--features nodus` is on; `helix-core`, `helix-check`
  and the default `helix` binary have no network code. To move to a newer
  SDK, change the tag and run `cargo update -p nodus-compute`. Once the
  crate is on crates.io this becomes a plain version requirement.
* **Snapshot template, not a per-run install.** I measured each option
  live on the base image (Ubuntu 22.04, x86_64, 4 vCPU). Building helix
  in a sandbox takes about 100 s: 17–22 s for apt and rustup, then
  80–83 s for cargo. Creating a sandbox from the snapshot afterwards
  takes 0.74–0.98 s, so every run after the first skips the install. A
  static x86_64-musl upload would also need Z3 linked statically.
  `sandbox.write_file` takes UTF-8 text of at most 1 MiB, so a binary of
  about 10 MB (dynamic, against `libz3.so.4`) would need about 14 base64
  chunks and an apt install on every run. Both are slower than one
  snapshot create, so neither was built.
* **Contracts gate locally.** The discharge runs where the source is, so
  its report and any refusal appear before anything is billed. The gate
  acts on solver hints (THREAT_MODEL hole 4), so it can refuse a correct
  program. That is the reason for `--allow-checked-calls`, and THREAT_MODEL
  hole 21 states the limits.
* **The manifest check catches version skew.** The template's helix comes
  from git at a revision you choose, and the sandbox's Z3 is Ubuntu's. A
  different verdict anywhere shows up as a manifest mismatch rather than
  as different output.

## Formal model (`proofs/lean/RemoteGate.lean`)

| Lean | Rust (`crates/helix-cli/src/remote.rs`) |
|---|---|
| `driver` | `run`: `local_gate` → `find_template` (unless `--template`) → `with_sandbox` |
| `Env.gateOk` | `local_gate` returning `Ok` (honesty gates and the remote gate) |
| `withSandbox` | `with_sandbox`: `create`, the body, then `Shared::kill` unless `keep && !interrupted()` |
| `body` | the `Session::step` calls `upload`, `run`, `read`; each checks `interrupted()` first and stops on error |
| `attempt` / `Shared` | `Shared::kill`: no ID means no call; `killed.swap(true)` means only the first caller sends |
| `Killer.worker` / `ctrlC` / `panicked` | the kill after the body, the main thread's SIGINT branch, the main thread's `Disconnected` branch |

The theorems are N1 (`gate_refusal_sends_nothing`), N2
(`created_then_killed`, `kill_is_last`, `at_most_one_kill`,
`failed_create_ends`) and N3 (`shared_kill_once`). The model is not
extracted from the Rust, so the table above is the correspondence. It
holds by inspection at the commit that adds this file.

```console
$ cd proofs/lean && lake build
$ lake env lean <file with `import RemoteGate` and `#print axioms ...`>
```

## Manual workflow (live)

This is the workflow evidence for the feature. It runs against production
and needs a key. Run it from a scratch directory with `H=<path to the
feature build>`:

```console
$ cp <repo>/examples/*.hx .
$ $H run dot.hx > local.out; $H run --on nodus dot.hx > remote.out; diff local.out remote.out
$ for f in bsearch clamp matmul relu softmax under_contracted; do
    $H run $f.hx > l.out; $H run --on nodus --vm $f.hx > r.out; cmp l.out r.out; done
# a call that breaks dot's contract (b has 3 elements, n = 4), against a
# local recording server, to show no request is made:
$ NODUS_API_URL=http://127.0.0.1:18777 $H run --on nodus dot_bad.hx   # recorder logs 0 requests
$ $H run --on nodus --allow-checked-calls dot_bad.hx                 # remote contract violation, exit 1
$ $H run --on nodus --template base dot.hx                           # error[nodus-helix-missing]
$ $H run --on nodus --gpu H100 dot.hx                                # error[nodus-planned]
# Ctrl-C at several points, then confirm `GET /v1/sandboxes` lists nothing:
$ $H run --on nodus --max-steps 4000000000 long.hx & sleep 1.2; kill -INT $!
```

The transcripts below come from a build of the working tree that became the commit adding this file. The only edit after the runs was the `nodus-not-built` message, and that transcript was taken after the edit. The
client was macOS arm64 and the sandboxes ran in production at
api.nodus-compute.ai. The template was built from nodus-helix `4de595e`
(main); helix-check is unchanged on this branch, and the manifest check
passed on every run. The local compile log on stderr is cut down to its
`nodus:` lines and errors.

### 1. dot.hx locally and on Nodus (stdout identical)

```console
$ helix run dot.hx > local.out
$ helix run --on nodus dot.hx > remote.out
nodus: template snap-788ee820f4944965b77139b8 ('helix-0.1.0') found in 0.22 s
nodus: sandbox 1389df5187b74f69829c370fa008df4a created from template snap-788ee820f4944965b77139b8 in 0.88 s
nodus: create 0.88 s · upload 0.58 s · run 0.94 s · read 0.38 s · kill 0.32 s · total 3.11 s
$ diff local.out remote.out && echo IDENTICAL; cat remote.out
IDENTICAL
70.0
```

### 2. Every other example, remote on the VM vs local evaluator

| kernel | local exit | remote exit | stdout | create | upload | run | read | kill | total |
|---|---|---|---|---|---|---|---|---|---|
| bsearch | 0 | 0 | identical | 0.81 s | 0.55 s | 1.42 s | 0.35 s | 0.30 s | 3.43 s |
| clamp | 0 | 0 | identical | 0.76 s | 0.51 s | 0.49 s | 0.37 s | 0.30 s | 2.42 s |
| matmul | 0 | 0 | identical | 0.75 s | 0.50 s | 0.96 s | 0.32 s | 0.31 s | 2.84 s |
| relu | 0 | 0 | identical | 0.74 s | 0.49 s | 0.91 s | 0.36 s | 0.31 s | 2.80 s |
| softmax | 0 | 0 | identical | 0.77 s | 0.52 s | 1.01 s | 0.33 s | 0.31 s | 2.94 s |
| under_contracted | 0 | 0 | identical | 0.76 s | 0.55 s | 0.87 s | 0.32 s | 0.31 s | 2.80 s |

### 3. A contract violation is refused locally: zero requests

`dot_bad.hx` is `examples/dot.hx` with the call changed to `dot([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0], 4)`. `NODUS_API_URL` points at a local server that logs every request.

```console
$ NODUS_API_URL=http://127.0.0.1:18777 NODUS_API_KEY=<redacted> helix run --on nodus dot_bad.hx
error[remote-gate]: dot_bad.hx:19: the call to 'dot' may violate requires #1: counterexample (a solver hint, not a run): n = 4, b.len = 3, a.len = 4
helix: not creating a Nodus sandbox: fix the call or the contract, or pass --allow-checked-calls to run it remotely with the runtime check kept. No API call was made and nothing was billed.
exit=1
--- recorder: requests received ---
(0 requests)
```

Positive control, same recorder, the correct `dot.hx` (the request reaches it; the recorder answers 500):

```console
$ NODUS_API_URL=http://127.0.0.1:18777 NODUS_API_KEY=<redacted> helix run --on nodus dot.hx   # positive control
error[nodus-http_500]: 500 Internal Server Error
--- recorder ---
GET /v1/snapshots?name=helix-0.1.0
```

### 4. The same kernel with the override: the remote runtime check catches it

```console
$ helix run --on nodus --allow-checked-calls dot_bad.hx
error[remote-gate]: dot_bad.hx:19: the call to 'dot' may violate requires #1: counterexample (a solver hint, not a run): n = 4, b.len = 3, a.len = 4
nodus: --allow-checked-calls given; running remotely with the runtime check kept
nodus: template snap-788ee820f4944965b77139b8 ('helix-0.1.0') found in 0.19 s
nodus: sandbox c53baf6a9779414e82d8349f476d692f created from template snap-788ee820f4944965b77139b8 in 0.74 s
nodus: create 0.74 s · upload 0.53 s · run 0.82 s · read 0.30 s · kill 0.32 s · total 2.71 s
nodus: remote helix exited with status 1; its stderr follows
error[contract-violation]: requires #1 of 'dot' failed: len(a) == n and len(b) == n and n >= 0 is false
7 | @requires(len(a) == n and len(b) == n and n >= 0)

help: the contract is the specification: fix the body or the contract

note: failing clause: requires #1 of function 'dot'
note: 'dot' is 1/2 VERIFIED (1 elided), 1 kept at runtime; this clause is CHECKED, kept at runtime
exit=1
```

### 5. Errors

```console
$ helix run --on nodus --template base dot.hx
nodus: sandbox b6d56f3c4a3c44a0b5e710f5c8946e81 created from template base in 0.74 s
nodus: create 0.74 s · upload 0.48 s · run 0.26 s · read 0.33 s · kill 0.35 s · total 2.16 s
error[nodus-helix-missing]: helix is not installed in this sandbox; run 'helix nodus prepare' and pass its snapshot with --template
exit=1
$ helix run --on nodus --gpu H100 dot.hx
error[nodus-planned]: --gpu H100 is planned but not supported yet: the Nodus catalog has no operation to run a command on a GPU instance. Nothing was created or billed. Drop --gpu to run in a CPU sandbox.
exit=1
$ NODUS_API_KEY= helix run --on nodus dot.hx
error[nodus-auth]: NODUS_API_KEY is not set; create a key in the Nodus console and export it (NODUS_API_URL overrides https://api.nodus-compute.ai)
exit=1
$ helix-without-feature run --on nodus dot.hx
error[nodus-not-built]: this helix was built without the `nodus` feature; rebuild with `cargo build --release -p helix-cli --features nodus` (docs/remote.md)
exit=1
```

### 6. Ctrl-C always kills

`long.hx` counts to 400,000,000. A SIGINT during the run, and one during `sandbox.create` (the worker kills the sandbox when the ID arrives). After each, `GET /v1/sandboxes` lists nothing:

```console
$ helix run --on nodus --max-steps 4000000000 long.hx   # SIGINT after 1.2 s
exit=130
nodus: template snap-788ee820f4944965b77139b8 ('helix-0.1.0') found in 0.14 s
nodus: sandbox 1d0951d511a445409bc0767e452dedf0 created from template snap-788ee820f4944965b77139b8 in 0.81 s

nodus: interrupted; killing the sandbox
running sandboxes: []
$ helix run --on nodus --template snap-788ee820f4944965b77139b8 --max-steps 4000000000 long.hx   # SIGINT after 0.5 s
exit=130

nodus: interrupted; killing the sandbox
nodus: sandbox 1a78352f5bdf4e72bf856036f64c7111 created from template snap-788ee820f4944965b77139b8 in 0.82 s
nodus: create 0.82 s · kill 0.36 s · total 1.18 s
running sandboxes: []
```

### 7. Long kernels: polling past 45 s, and the timeout

```console
$ helix run --on nodus --max-steps 100000000000 long600.hx
nodus: template snap-788ee820f4944965b77139b8 ('helix-0.1.0') found in 0.33 s
nodus: sandbox 8f0830e320254d9fba532ea0ec2c3806 created from template snap-788ee820f4944965b77139b8 in 0.87 s
nodus: create 0.87 s · upload 0.61 s · run 67.37 s · read 0.32 s · kill 0.34 s · total 69.51 s
600000000
exit=0
$ helix run --max-steps 100000000000 long600.hx   # local
600000000
exit=0
$ helix run --on nodus --timeout 70 --max-steps 100000000000 long1200.hx
nodus: template snap-788ee820f4944965b77139b8 ('helix-0.1.0') found in 0.33 s
nodus: sandbox 5b54154ef7364ec2b1c95e74256b2402 created from template snap-788ee820f4944965b77139b8 in 0.87 s
nodus: create 0.87 s · upload 0.58 s · run 94.51 s · kill 0.42 s · total 96.38 s
error[nodus-timeout]: the kernel did not finish within --timeout 70 s
exit=1
running sandboxes: []
```

### 8. One-time template build

```console
$ helix nodus prepare --rev 4de595eb112dec7499a0bf2b1aa448f7f6362a8d
nodus: building helix at https://github.com/nodus-compute/nodus-helix rev 4de595eb112dec7499a0bf2b1aa448f7f6362a8d in a sandbox (a few minutes, once per workspace)
nodus: sandbox 3ecdf606c69f4ae2ae26da2eb283faad created from template base in 0.77 s
nodus: install deps 17 s
nodus: install total 101 s
nodus: create 0.77 s · upload 0.18 s · install 101.03 s · snapshot 2.50 s · kill 0.31 s · total 105.07 s
nodus: snapshot snap-788ee820f4944965b77139b8 is ready; `helix run --on nodus` finds it by name, or pass --template snap-788ee820f4944965b77139b8
(wall clock 1:45.08)
snap-788ee820f4944965b77139b8
```

### Timings

Measured live, as above:

* Template build (once): about 105 s. That is create 0.77 s, then apt and rustup in parallel 17 s, then cargo install about 84 s, then snapshot 2.5 s and kill 0.3 s.
* Each run: 2.2–3.4 s end to end for the examples. That is the snapshot lookup 0.14–0.33 s, create from the snapshot 0.74–0.98 s, three writes 0.48–0.61 s, run 0.26–1.42 s (helix's own compile and Z3 pass included), two reads 0.29–0.38 s and kill 0.30–0.42 s.
* An exploratory create from `base` made by hand with curl took 21.4 s cold. The tool's own creates, from `base` and from snapshots, took 0.74–0.98 s.
