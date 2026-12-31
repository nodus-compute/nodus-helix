/-!
# N1–N3: `helix run --on nodus` control flow

A model of the remote-run driver in `crates/helix-cli/src/remote.rs`
(`run`, `with_sandbox`, `Shared::kill`). The model is a separate program,
not extracted from the Rust; docs/remote.md maps each definition below to
the Rust function it models. Proved, with no `sorry`:

* **N1 — the gate comes first.** If the local gate refuses (`gateOk =
  false`), the driver makes no Nodus call at all, so `create` is never
  sent and nothing is billed (`gate_refusal_sends_nothing`).
* **N2 — every created sandbox is killed.** Whatever step fails and
  wherever a Ctrl-C lands, once `create` succeeded the trace ends with
  exactly one `kill`, unless `--keep` was given and no Ctrl-C arrived
  (`created_then_killed`, `kill_is_last`, `at_most_one_kill`).
* **N3 — one kill across threads.** The worker and the Ctrl-C path share
  an atomic `killed` flag (`swap(true)`). For any interleaving of kill
  attempts, at most one `sandbox.kill` is sent, and exactly one is sent if
  the sandbox ID is known and any attempt is made (`shared_kill_once`).

Scope (declared): the order of API calls and the kill bookkeeping. Not
modeled: HTTP, the SDK's retries, the runner script, what the remote
helix computes, a SIGKILL of the client (the sandbox's `timeout_seconds`
backstop covers that), and a kill request that the API itself rejects
(reported as a warning; the timeout reclaims the sandbox).
-/

/-- The Nodus API calls the driver can make, in the order it makes them. -/
inductive Op where
  | listSnapshots | create | upload | run | read | kill
  deriving DecidableEq, Repr

/-- One remote run: the local gate verdict, whether each API step
succeeds, `--keep`, `--template` given, and the step before which a
Ctrl-C arrives (`none` = never). Steps after `create` are numbered
0 = upload, 1 = run, 2 = read. -/
structure Env where
  gateOk : Bool
  templateGiven : Bool
  listOk : Bool
  createOk : Bool
  stepOk : Nat → Bool
  keep : Bool
  interruptBefore : Option Nat

def Env.interrupted (e : Env) : Bool := e.interruptBefore.isSome

/-- The body after `create` (`Session::step` calls): each step first
checks the interrupt flag, then makes its call, and stops on error. -/
def body (e : Env) : List Op → Nat → List Op
  | [], _ => []
  | op :: rest, i =>
      if e.interruptBefore = some i then []
      else if e.stepOk i then op :: body e rest (i + 1) else [op]

/-- `with_sandbox`: create, the body, then the kill (skipped only for
`--keep` without a Ctrl-C). -/
def withSandbox (e : Env) : List Op :=
  if e.createOk then
    Op.create :: body e [Op.upload, Op.run, Op.read] 0
      ++ (if e.keep && !e.interrupted then [] else [Op.kill])
  else [Op.create]

/-- `run`: the local gate, the template lookup, then `with_sandbox`. -/
def driver (e : Env) : List Op :=
  if !e.gateOk then []
  else if e.templateGiven then withSandbox e
  else if e.listOk then Op.listSnapshots :: withSandbox e
  else [Op.listSnapshots]

theorem gate_refusal_sends_nothing (e : Env) (h : e.gateOk = false) :
    driver e = [] := by
  simp [driver, h]

theorem gate_refusal_never_creates (e : Env) (h : e.gateOk = false) :
    Op.create ∉ driver e := by
  simp [gate_refusal_sends_nothing e h]

theorem body_no_kill (e : Env) (ops : List Op) (i : Nat) (h : Op.kill ∉ ops) :
    Op.kill ∉ body e ops i := by
  induction ops generalizing i with
  | nil => simp [body]
  | cons op rest ih =>
      simp only [List.mem_cons, not_or] at h
      unfold body
      split
      · simp
      · split
        · simp only [List.mem_cons, not_or]
          exact ⟨fun h' => h.1 h', ih (i + 1) h.2⟩
        · simp only [List.mem_cons, not_or]
          exact ⟨fun h' => h.1 h', by simp⟩

theorem body_no_create (e : Env) (ops : List Op) (i : Nat) (h : Op.create ∉ ops) :
    Op.create ∉ body e ops i := by
  induction ops generalizing i with
  | nil => simp [body]
  | cons op rest ih =>
      simp only [List.mem_cons, not_or] at h
      unfold body
      split
      · simp
      · split
        · simp only [List.mem_cons, not_or]
          exact ⟨fun h' => h.1 h', ih (i + 1) h.2⟩
        · simp only [List.mem_cons, not_or]
          exact ⟨fun h' => h.1 h', by simp⟩

/-- N2: if `create` was sent and succeeded, and neither `--keep` holds nor
was it interrupted-free with `--keep`, the trace contains a kill. -/
theorem created_then_killed (e : Env) (hc : e.createOk = true)
    (hk : (e.keep && !e.interrupted) = false) (hcr : Op.create ∈ driver e) :
    Op.kill ∈ driver e := by
  unfold driver at *
  by_cases hg : e.gateOk = true
  · by_cases ht : e.templateGiven = true
    · simp_all [withSandbox]
    · by_cases hl : e.listOk = true
      · simp_all [withSandbox]
      · simp_all
  · simp_all

/-- N2: the kill is the last call: nothing is sent to a sandbox after it. -/
theorem kill_is_last (e : Env) (hc : e.createOk = true)
    (hk : (e.keep && !e.interrupted) = false) :
    withSandbox e = (Op.create :: body e [Op.upload, Op.run, Op.read] 0) ++ [Op.kill] := by
  simp [withSandbox, hc, hk]

/-- N2: at most one kill in any trace. -/
theorem at_most_one_kill (e : Env) : (driver e).count Op.kill ≤ 1 := by
  have hb : (body e [Op.upload, Op.run, Op.read] 0).count Op.kill = 0 :=
    List.count_eq_zero.mpr (body_no_kill e _ 0 (by simp))
  unfold driver withSandbox
  split <;> (try split) <;> (try split) <;> (try split) <;> (try split) <;>
    simp_all [List.count_append]

/-- N2 in words: `create` is sent at most once and is the first sandbox
call; a failed `create` is never followed by any other call. -/
theorem failed_create_ends (e : Env) (h : e.createOk = false) :
    withSandbox e = [Op.create] := by
  simp [withSandbox, h]

/-! ## N3: the shared kill flag (`Shared::kill`) -/

/-- Who tries to kill: the worker after its body, the main thread on
Ctrl-C, or the main thread when the worker panicked. -/
inductive Killer where
  | worker | ctrlC | panicked
  deriving DecidableEq, Repr

/-- `Shared`: the sandbox ID once `create` returned, the `killed` flag,
and the number of `sandbox.kill` requests sent. -/
structure Shared where
  idKnown : Bool
  killed : Bool
  sent : Nat

/-- `Shared::kill`: no ID, nothing to do; otherwise `killed.swap(true)`,
and only the caller that saw `false` sends the request. -/
def attempt (s : Shared) (_ : Killer) : Shared :=
  if !s.idKnown then s
  else if s.killed then s
  else { s with killed := true, sent := s.sent + 1 }

def attempts (s : Shared) : List Killer → Shared
  | [] => s
  | k :: ks => attempts (attempt s k) ks

/-- Once the flag is set, no attempt changes anything: no second kill. -/
theorem attempts_after_killed (s : Shared) (ks : List Killer) (h : s.killed = true) :
    attempts s ks = s := by
  induction ks with
  | nil => rfl
  | cons k ks ih =>
      simp only [attempts]
      have : attempt s k = s := by unfold attempt; split <;> simp_all
      rw [this]; exact ih

/-- Without an ID (create still in flight or failed), attempts send nothing. -/
theorem attempts_no_id (s : Shared) (ks : List Killer) (h : s.idKnown = false) :
    attempts s ks = s := by
  induction ks with
  | nil => rfl
  | cons k ks ih =>
      simp only [attempts]
      have : attempt s k = s := by simp [attempt, h]
      rw [this]; exact ih

/-- N3: from a fresh `Shared` with the ID known, any non-empty
interleaving of kill attempts sends exactly one `sandbox.kill`. -/
theorem shared_kill_once (k : Killer) (ks : List Killer) :
    (attempts { idKnown := true, killed := false, sent := 0 } (k :: ks)).sent = 1 := by
  simp only [attempts]
  rw [show attempt { idKnown := true, killed := false, sent := 0 } k
      = { idKnown := true, killed := true, sent := 1 } by simp [attempt]]
  rw [attempts_after_killed _ ks rfl]

/-- Witness: the Ctrl-C path and the worker both try; one request goes out. -/
example : (attempts { idKnown := true, killed := false, sent := 0 }
    [Killer.ctrlC, Killer.worker]).sent = 1 := by decide
