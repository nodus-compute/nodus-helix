/-!
# Refinement: the Helix fragment's evaluator and its compiled VM agree

Scope (declared, not implied). This development machine-checks the core
refinement for the **integer fragment with bounded loops** of the Helix
kernel language:

* integer state (`State := String → Int`);
* integer expressions built from constants, variables, `+`, `-`, `*`;
* boolean conditions over integer expressions (`<`, `=`), encoded on the
  VM operand stack as integers (`1` = true, `0` = false, as in C);
* statements: `skip`, assignment, sequencing, `if/else`, and
  `whileLoop c body bound` (a `while` with a syntactic trip-count bound,
  R1).

Bounded loops are compiled by unrolling the bound: `bound` copies of
`cond; jmpIfFalse exit; body`, with the exit offset skipping the body
and the remaining unrolled iterations. The loop case of `compile_exact`
is proved by induction on the bound, and `while_lenS` states the exact
budget `bound * (lenB c + 1 + lenS body)`. A back-edge loop machine and
loops with non-static bounds are outside this development; the
runtime-checked loop bounds Helix enforces are the pragmatic counterpart
for the full language.

Within that scope two machines are defined:

* `evalS` — the tree-walking evaluator (the executable specification);
* `compileS` + `run` — a compiler to flat bytecode and a code-carrying
  stack machine whose state is `(remaining code, operand stack, state)`.

Main theorem (`vm_refines_eval_bounded`): for every fragment program and
state, the compiled bytecode run with any instruction budget at least its
own length halts with exactly the state the evaluator computes.
`vm_refines_eval` is the same statement at the exact budget `lenS s`.

The proof is compositional: `evalE_lem`/`compileB_lem` say that compiled
expression/condition code consumes exactly its own length in
instructions and pushes exactly the evaluated value, and `compile_exact`
says a compiled statement run inside an arbitrary code context consumes
at most `lenS s` instructions and lands on the continuation with the
evaluated state. Composition across `seq`/`ite` uses fuel additivity
(`run_add`).
-/

/-- Program state: a total map from names to integers. -/
def State := String → Int

/-- Statement-level update, as a function. -/
def upd (σ : State) (x : String) (v : Int) : State :=
  fun y => if y = x then v else σ y

@[simp] theorem upd_self (σ : State) (x : String) (v : Int) : upd σ x v x = v := by
  simp [upd]

@[simp] theorem upd_ne (σ : State) (x y : String) (v : Int) (h : y ≠ x) : upd σ x v y = σ y := by
  simp [upd, h]

/-!
## The source language
-/

inductive Expr where
  | const : Int → Expr
  | var : String → Expr
  | add : Expr → Expr → Expr
  | sub : Expr → Expr → Expr
  | mul : Expr → Expr → Expr

def evalE : Expr → State → Int
  | .const n, _ => n
  | .var x, σ => σ x
  | .add a b, σ => evalE a σ + evalE b σ
  | .sub a b, σ => evalE a σ - evalE b σ
  | .mul a b, σ => evalE a σ * evalE b σ

inductive BExpr where
  | lt : Expr → Expr → BExpr
  | eq : Expr → Expr → BExpr

/-- Conditions evaluate to `Bool`. -/
def evalB : BExpr → State → Bool
  | .lt a b, σ => decide (evalE a σ < evalE b σ)
  | .eq a b, σ => decide (evalE a σ = evalE b σ)

inductive Stmt where
  | skip
  | assign : String → Expr → Stmt
  | seq : Stmt → Stmt → Stmt
  | ite : BExpr → Stmt → Stmt → Stmt
  /-- A bounded loop: run `body` at most `bound` times, checking the
  condition before each iteration (R1). -/
  | whileLoop : BExpr → Stmt → Nat → Stmt

mutual
/-- The evaluator: the executable specification of the fragment. -/
def evalS : Stmt → State → State
  | .skip, σ => σ
  | .assign x e, σ => upd σ x (evalE e σ)
  | .seq a b, σ => evalS b (evalS a σ)
  | .ite c t e, σ => if evalB c σ then evalS t σ else evalS e σ
  | .whileLoop c body bound, σ => evalWhile c body bound σ

/-- Bounded loop evaluation: at most `bound` iterations, checking the
condition before each body run. -/
def evalWhile (c : BExpr) (body : Stmt) : Nat → State → State
  | 0, σ => σ
  | n + 1, σ => if evalB c σ then evalWhile c body n (evalS body σ) else σ
end

/-!
## Bytecode and the stack machine
-/

inductive Instr where
  | push : Int → Instr
  | load : String → Instr
  | store : String → Instr
  | add | sub | mul | ltI | eqI
  | jmp : Nat → Instr
  | jmpIfFalse : Nat → Instr

abbrev Prog := List Instr

/-- Execute one instruction against `(remaining code, stack, state)`.
Non-jump instructions consume the head; jumps also drop the instructions
they skip over. -/
def stepI (i : Instr) (rest : Prog) (stack : List Int) (σ : State) : Prog × List Int × State :=
  match i with
  | .push n => (rest, n :: stack, σ)
  | .load x => (rest, σ x :: stack, σ)
  | .store x =>
      match stack with
      | v :: tl => (rest, tl, upd σ x v)
      | [] => (rest, stack, σ)
  | .add =>
      match stack with
      | b :: a :: tl => (rest, (a + b) :: tl, σ)
      | _ => (rest, stack, σ)
  | .sub =>
      match stack with
      | b :: a :: tl => (rest, (a - b) :: tl, σ)
      | _ => (rest, stack, σ)
  | .mul =>
      match stack with
      | b :: a :: tl => (rest, (a * b) :: tl, σ)
      | _ => (rest, stack, σ)
  | .ltI =>
      match stack with
      | b :: a :: tl => (rest, (if a < b then (1 : Int) else 0) :: tl, σ)
      | _ => (rest, stack, σ)
  | .eqI =>
      match stack with
      | b :: a :: tl => (rest, (if a = b then (1 : Int) else 0) :: tl, σ)
      | _ => (rest, stack, σ)
  | .jmp off => (rest.drop off, stack, σ)
  | .jmpIfFalse off =>
      match stack with
      | v :: tl => if v = 0 then (rest.drop off, tl, σ) else (rest, tl, σ)
      | [] => (rest, stack, σ)

/-- Run the code for at most `fuel` instructions; the machine carries its
remaining code, so an empty code halts regardless of fuel. -/
def run : Prog → Nat → List Int → State → Prog × List Int × State
  | code, 0, stack, σ => (code, stack, σ)
  | [], _ + 1, stack, σ => ([], stack, σ)
  | i :: rest, fuel + 1, stack, σ =>
      let (rest', stack', σ') := stepI i rest stack σ
      run rest' fuel stack' σ'

/-!
## The compiler
-/

def compileE : Expr → Prog
  | .const n => [.push n]
  | .var x => [.load x]
  | .add a b => compileE a ++ compileE b ++ [.add]
  | .sub a b => compileE a ++ compileE b ++ [.sub]
  | .mul a b => compileE a ++ compileE b ++ [.mul]

def compileB : BExpr → Prog
  | .lt a b => compileE a ++ compileE b ++ [.ltI]
  | .eq a b => compileE a ++ compileE b ++ [.eqI]

def lenB (c : BExpr) : Nat := (compileB c).length

def lenS : Stmt → Nat
  | .skip => 0
  | .assign _ e => (compileE e).length + 1
  | .seq a b => lenS a + lenS b
  | .ite c t e => lenB c + 1 + lenS t + 1 + lenS e
  | .whileLoop c body bound =>
      match bound with
      | 0 => 0
      | n + 1 => (lenB c + 1 + lenS body) + lenS (.whileLoop c body n)

def compileS : Stmt → Prog
  | .skip => []
  | .assign x e => compileE e ++ [.store x]
  | .seq a b => compileS a ++ compileS b
  | .ite c t e =>
      compileB c
        ++ [.jmpIfFalse (lenS t + 1)]
        ++ compileS t
        ++ [.jmp (lenS e)]
        ++ compileS e
  | .whileLoop c body bound =>
      match bound with
      | 0 => []
      | n + 1 =>
          compileB c
            ++ [.jmpIfFalse (lenS body + lenS (.whileLoop c body n))]
            ++ compileS body
            ++ compileS (.whileLoop c body n)

/-- Syntax-only upper bound on the instructions a compiled statement
executes: its own code length. -/
def stepsBound : Stmt → Nat := lenS

/-!
## Machine infrastructure
-/

theorem run_zero (code : Prog) (stack : List Int) (σ : State) :
    run code 0 stack σ = (code, stack, σ) := rfl

theorem run_halted_any (fuel : Nat) (stack : List Int) (σ : State) :
    run [] fuel stack σ = ([], stack, σ) := by
  cases fuel with
  | zero => rfl
  | succ f => rfl

theorem run_succ (i : Instr) (rest : Prog) (fuel : Nat) (stack : List Int) (σ : State) :
    run (i :: rest) (fuel + 1) stack σ
      = let (rest', stack', σ') := stepI i rest stack σ
        run rest' fuel stack' σ' := rfl

/-- Fuel additivity: running `a + b` instructions is running `a` and then
`b` more from wherever the machine ended up. -/
theorem run_add : ∀ (code : Prog) (a b : Nat) (stack : List Int) (σ : State),
    run code (a + b) stack σ
      = run (run code a stack σ).1 b (run code a stack σ).2.1 (run code a stack σ).2.2 := by
  intro code a
  induction a generalizing code with
  | zero => intro b stack σ; simp [run, Nat.zero_add]
  | succ k ih =>
      intro b stack σ
      have hF : k + 1 + b = (k + b) + 1 := by omega
      rw [hF]
      cases code with
      | nil => cases b <;> rfl
      | cons i rest =>
          simp only [run]
          rw [ih]

/-- Jump instructions drop exactly the instructions they skip. -/
theorem stepI_jmp (off : Nat) (rest : Prog) (stack : List Int) (σ : State) :
    stepI (.jmp off) rest stack σ = (rest.drop off, stack, σ) := rfl

/-- A true condition (encoded `1`) does not jump. -/
theorem stepI_jiff_true (off : Nat) (rest : Prog) (stack : List Int) (σ : State) :
    stepI (.jmpIfFalse off) rest ((1 : Int) :: stack) σ = (rest, stack, σ) := by
  simp [stepI]

/-- A false condition (encoded `0`) jumps over `off` instructions. -/
theorem stepI_jiff_false (off : Nat) (rest : Prog) (stack : List Int) (σ : State) :
    stepI (.jmpIfFalse off) rest (0 :: stack) σ = (rest.drop off, stack, σ) := by
  simp [stepI]

/-- One-instruction compositions used by the `ite` proof, stated without
`let` so later rewrites can match. -/
theorem run_jmp (off : Nat) (rest : Prog) (fuel : Nat) (stack : List Int) (σ : State) :
    run (.jmp off :: rest) (fuel + 1) stack σ = run (rest.drop off) fuel stack σ := by
  rw [run_succ, stepI_jmp]

theorem run_jiff_true (off : Nat) (rest : Prog) (fuel : Nat) (stack : List Int) (σ : State) :
    run (.jmpIfFalse off :: rest) (fuel + 1) ((1 : Int) :: stack) σ
      = run rest fuel stack σ := by
  rw [run_succ, stepI_jiff_true]

theorem run_jiff_false (off : Nat) (rest : Prog) (fuel : Nat) (stack : List Int) (σ : State) :
    run (.jmpIfFalse off :: rest) (fuel + 1) (0 :: stack) σ
      = run (rest.drop off) fuel stack σ := by
  rw [run_succ, stepI_jiff_false]

/-- Dropping a whole prefix: `(A ++ X).drop |A| = X`. -/
theorem drop_append_self (A X : Prog) : (A ++ X).drop A.length = X := by
  induction A with
  | nil => simp
  | cons a as ih =>
      simp only [List.cons_append, List.length_cons]
      simp [List.drop, ih]

/-- Dropping two whole prefixes: `(A ++ (B ++ X)).drop (|A| + |B|) = X`. -/
theorem drop_append_two (A B X : Prog) : (A ++ (B ++ X)).drop (A.length + B.length) = X := by
  rw [← List.append_assoc, ← List.length_append, drop_append_self]

/-- Dropping one past a whole prefix: `(A ++ X).drop (|A| + 1) = X.drop 1`. -/
theorem drop_append_one (A X : Prog) : (A ++ X).drop (A.length + 1) = X.drop 1 := by
  induction A with
  | nil => simp
  | cons a as ih =>
      simp only [List.cons_append, List.length_cons]
      simp [List.drop, ih]

/-!
## Segment correctness
-/

/-- Compiled expression code consumes exactly its own length in
instructions and pushes exactly the evaluated value. -/
theorem evalE_lem (e : Expr) : ∀ (cont : Prog) (fuel : Nat) (stack : List Int) (σ : State),
    run (compileE e ++ cont) (fuel + (compileE e).length) stack σ
      = run cont fuel (evalE e σ :: stack) σ := by
  induction e with
  | const n =>
      intro cont fuel stack σ
      simp only [compileE, List.cons_append, List.nil_append, List.length_cons, List.length_nil,
        Nat.zero_add]
      rw [run_succ]
      simp [stepI, evalE]
  | var x =>
      intro cont fuel stack σ
      simp only [compileE, List.cons_append, List.nil_append, List.length_cons, List.length_nil,
        Nat.zero_add]
      rw [run_succ]
      simp [stepI, evalE]
  | add a b ih_a ih_b =>
      intro cont fuel stack σ
      simp only [compileE, List.append_assoc, List.length_append, List.length_cons, List.length_nil,
        Nat.zero_add]
      have hF1 : fuel + ((compileE a).length + ((compileE b).length + 1))
          = (fuel + ((compileE b).length + 1)) + (compileE a).length := by omega
      have hF2 : fuel + ((compileE b).length + 1) = (fuel + 1) + (compileE b).length := by omega
      rw [hF1, ih_a, hF2, ih_b, List.cons_append, List.nil_append, run_succ]
      simp [stepI, evalE]
  | sub a b ih_a ih_b =>
      intro cont fuel stack σ
      simp only [compileE, List.append_assoc, List.length_append, List.length_cons, List.length_nil,
        Nat.zero_add]
      have hF1 : fuel + ((compileE a).length + ((compileE b).length + 1))
          = (fuel + ((compileE b).length + 1)) + (compileE a).length := by omega
      have hF2 : fuel + ((compileE b).length + 1) = (fuel + 1) + (compileE b).length := by omega
      rw [hF1, ih_a, hF2, ih_b, List.cons_append, List.nil_append, run_succ]
      simp [stepI, evalE]
  | mul a b ih_a ih_b =>
      intro cont fuel stack σ
      simp only [compileE, List.append_assoc, List.length_append, List.length_cons, List.length_nil,
        Nat.zero_add]
      have hF1 : fuel + ((compileE a).length + ((compileE b).length + 1))
          = (fuel + ((compileE b).length + 1)) + (compileE a).length := by omega
      have hF2 : fuel + ((compileE b).length + 1) = (fuel + 1) + (compileE b).length := by omega
      rw [hF1, ih_a, hF2, ih_b, List.cons_append, List.nil_append, run_succ]
      simp [stepI, evalE]

/-- Compiled condition code consumes exactly its own length and pushes
the C-style encoding of the truth value (`1` true, `0` false). -/
theorem compileB_lem (c : BExpr) : ∀ (cont : Prog) (fuel : Nat) (stack : List Int) (σ : State),
    run (compileB c ++ cont) (fuel + (compileB c).length) stack σ
      = run cont fuel ((if evalB c σ then (1 : Int) else 0) :: stack) σ := by
  induction c with
  | lt a b =>
      intro cont fuel stack σ
      simp only [compileB, evalB, List.append_assoc, List.length_append, List.length_cons,
        List.length_nil, Nat.zero_add]
      have hF1 : fuel + ((compileE a).length + ((compileE b).length + 1))
          = (fuel + ((compileE b).length + 1)) + (compileE a).length := by omega
      have hF2 : fuel + ((compileE b).length + 1) = (fuel + 1) + (compileE b).length := by omega
      rw [hF1, evalE_lem, hF2, evalE_lem, List.cons_append, List.nil_append, run_succ]
      simp [stepI]
  | eq a b =>
      intro cont fuel stack σ
      simp only [compileB, evalB, List.append_assoc, List.length_append, List.length_cons,
        List.length_nil, Nat.zero_add]
      have hF1 : fuel + ((compileE a).length + ((compileE b).length + 1))
          = (fuel + ((compileE b).length + 1)) + (compileE a).length := by omega
      have hF2 : fuel + ((compileE b).length + 1) = (fuel + 1) + (compileE b).length := by omega
      rw [hF1, evalE_lem, hF2, evalE_lem, List.cons_append, List.nil_append, run_succ]
      simp [stepI]

/-- The compiled length of a statement is its code length. -/
theorem lenS_eq (s : Stmt) : lenS s = (compileS s).length := by
  induction s with
  | skip => simp [lenS, compileS]
  | assign x e => simp [lenS, compileS, List.length_append]
  | seq a b ih_a ih_b => simp [lenS, compileS, List.length_append, ih_a, ih_b]
  | ite c t e ih_t ih_e =>
      simp only [lenS, compileS, lenB, List.length_append, List.length_cons,
        List.length_nil, Nat.zero_add, ih_t, ih_e]
  | whileLoop c body bound ih_body =>
      induction bound with
      | zero => simp [lenS, compileS]
      | succ n ih =>
          simp only [lenS, compileS, lenB, List.length_append, List.length_cons,
            List.length_nil, Nat.zero_add, ih_body, ih]

/-!
## Statement-level refinement
-/

/-- A compiled statement, run inside an arbitrary code context, consumes
at most `lenS s` instructions and lands on the continuation with the
evaluated state and a balanced operand stack. The instruction count
`used` is independent of the fuel (the statement is loop-free after
compilation: a bounded loop is unrolled to its syntactic bound). -/
theorem compile_exact (s : Stmt) : ∀ (cont : Prog) (stack : List Int) (σ : State),
    ∃ used, used ≤ lenS s ∧
      ∀ fuel, run (compileS s ++ cont) (fuel + used) stack σ
        = run cont fuel stack (evalS s σ) := by
  induction s with
  | skip =>
      intro cont stack σ
      refine ⟨0, by simp [lenS], ?_⟩
      intro fuel
      simp only [compileS, List.nil_append, Nat.add_zero, evalS]
  | assign x e =>
      intro cont stack σ
      refine ⟨(compileE e).length + 1, by simp [lenS], ?_⟩
      intro fuel
      have hF : fuel + ((compileE e).length + 1) = (fuel + 1) + (compileE e).length := by omega
      simp only [compileS, List.append_assoc]
      rw [hF, evalE_lem, List.cons_append, List.nil_append, run_succ]
      simp [stepI, evalS]
  | seq a b ih_a ih_b =>
      intro cont stack σ
      obtain ⟨used_a, hA, hrun_a⟩ := ih_a (compileS b ++ cont) stack σ
      obtain ⟨used_b, hB, hrun_b⟩ := ih_b cont stack (evalS a σ)
      refine ⟨used_a + used_b, by simp only [lenS]; omega, ?_⟩
      intro fuel
      have hF : fuel + (used_a + used_b) = (fuel + used_b) + used_a := by omega
      simp only [compileS, List.append_assoc]
      rw [hF, hrun_a (fuel + used_b), hrun_b fuel]
      simp [evalS]
  | ite c t e ih_t ih_e =>
      intro cont stack σ
      by_cases hc : evalB c σ = true
      · -- true branch: cond, jiff falls through, then-branch, jmp over else
        obtain ⟨used_t, hT, hrun_t⟩ :=
          ih_t ([.jmp (lenS e)] ++ (compileS e ++ cont)) stack σ
        refine ⟨lenB c + 1 + used_t + 1, by simp only [lenS]; omega, ?_⟩
        intro fuel
        simp only [compileS, List.append_assoc, lenB, evalS]
        have hR : (if evalB c σ then evalS t σ else evalS e σ) = evalS t σ := by simp [hc]
        rw [hR]
        have hF1 : fuel + ((compileB c).length + 1 + used_t + 1)
            = (fuel + 1 + used_t + 1) + (compileB c).length := by omega
        rw [hF1, compileB_lem]
        have hval : (if evalB c σ then (1 : Int) else 0) = 1 := by simp [hc]
        rw [hval, List.cons_append, List.nil_append, run_jiff_true, hrun_t (fuel + 1),
          List.cons_append, List.nil_append, run_jmp]
        simp only [lenS_eq]
        rw [drop_append_self]
      · -- false branch: cond, jiff jumps over then-branch and jmp, else-branch
        obtain ⟨used_e, hE, hrun_e⟩ := ih_e cont stack σ
        refine ⟨lenB c + 1 + used_e, by simp only [lenS]; omega, ?_⟩
        intro fuel
        simp only [compileS, List.append_assoc, lenB, evalS]
        have hR : (if evalB c σ then evalS t σ else evalS e σ) = evalS e σ := by simp [hc]
        rw [hR]
        have hF1 : fuel + ((compileB c).length + 1 + used_e)
            = (fuel + used_e + 1) + (compileB c).length := by omega
        rw [hF1, compileB_lem]
        have hval : (if evalB c σ then (1 : Int) else 0) = 0 := by simp [hc]
        rw [hval, List.cons_append, List.nil_append, run_jiff_false]
        simp only [lenS_eq]
        rw [drop_append_one]
        simp
        rw [hrun_e fuel]
  | whileLoop c body bound ih_body =>
      -- R1: induction on the trip-count bound. The compiled loop is the
      -- bound unrolled: each iteration is `cond; jmpIfFalse exit; body`,
      -- and the exit offset skips the body and the remaining unrolled
      -- iterations.
      intro cont stack σ
      induction bound generalizing cont stack σ with
      | zero =>
          refine ⟨0, by simp [lenS], ?_⟩
          intro fuel
          simp [compileS, evalS, evalWhile]
      | succ n ih =>
          by_cases hc : evalB c σ = true
          · -- condition holds: run the body, then the remaining n iterations
            obtain ⟨used_b, hB, hrun_b⟩ :=
              ih_body (compileS (.whileLoop c body n) ++ cont) stack σ
            obtain ⟨used_r, hR, hrun_r⟩ := ih cont stack (evalS body σ)
            refine ⟨lenB c + 1 + used_b + used_r, by simp only [lenS]; omega, ?_⟩
            intro fuel
            simp only [compileS, List.append_assoc, lenB, evalS]
            have hE : evalWhile c body (n + 1) σ = evalWhile c body n (evalS body σ) := by
              simp [evalWhile, hc]
            rw [hE]
            have hF1 : fuel + ((compileB c).length + 1 + used_b + used_r)
                = (fuel + 1 + used_b + used_r) + (compileB c).length := by omega
            rw [hF1, compileB_lem]
            have hval : (if evalB c σ then (1 : Int) else 0) = 1 := by simp [hc]
            rw [hval, List.cons_append, List.nil_append]
            have hF2 : fuel + 1 + used_b + used_r = (fuel + used_b + used_r) + 1 := by omega
            rw [hF2, run_jiff_true]
            have hF3 : fuel + used_b + used_r = (fuel + used_r) + used_b := by omega
            rw [hF3, hrun_b (fuel + used_r)]
            rw [hrun_r fuel]
            simp [evalS]
          · -- condition fails: jump over the body and the remaining iterations
            refine ⟨lenB c + 1, by simp only [lenS]; omega, ?_⟩
            intro fuel
            simp only [compileS, List.append_assoc, lenB, evalS]
            have hE : evalWhile c body (n + 1) σ = σ := by simp [evalWhile, hc]
            rw [hE]
            have hF1 : fuel + ((compileB c).length + 1)
                = (fuel + 1) + (compileB c).length := by omega
            rw [hF1, compileB_lem]
            have hval : (if evalB c σ then (1 : Int) else 0) = 0 := by simp [hc]
            rw [hval, List.cons_append, List.nil_append, run_jiff_false]
            rw [lenS_eq body, lenS_eq (.whileLoop c body n), drop_append_two]

/-- Exact budget accounting for a bounded loop: the compiled length of
`whileLoop c body bound` is exactly `bound` copies of the condition plus
body code (the unrolled loop). -/
theorem while_lenS (c : BExpr) (body : Stmt) (bound : Nat) :
    lenS (.whileLoop c body bound) = bound * (lenB c + 1 + lenS body) := by
  induction bound with
  | zero => simp [lenS]
  | succ n ih =>
      simp only [lenS, ih]
      rw [Nat.succ_mul]
      omega

/-!
## Main theorems
-/

/-- Exact-budget refinement: the compiled program, run with exactly its
own length in instructions, halts in the state the evaluator computes. -/
theorem vm_refines_eval (s : Stmt) (σ : State) :
    ∃ used, used ≤ lenS s ∧ run (compileS s) used [] σ = ([], [], evalS s σ) := by
  obtain ⟨used, hU, hRun⟩ := compile_exact s [] [] σ
  refine ⟨used, hU, ?_⟩
  have hnil : compileS s ++ [] = compileS s := List.append_nil _
  have hzero : (0 : Nat) + used = used := Nat.zero_add used
  have h := hRun 0
  rw [hnil, hzero] at h
  rw [h, run_halted_any]

/-- Bounded-budget refinement: any instruction budget at least the
program's compiled length suffices; the machine halts with exactly the
evaluator's state. -/
theorem vm_refines_eval_bounded (s : Stmt) (σ : State) (fuel : Nat) (hf : lenS s ≤ fuel) :
    run (compileS s) fuel [] σ = ([], [], evalS s σ) := by
  obtain ⟨used, hU, hRun⟩ := vm_refines_eval s σ
  have hsplit : fuel = used + (fuel - used) := by omega
  have h1 : run (compileS s) fuel [] σ
      = run (run (compileS s) used [] σ).1 (fuel - used)
          (run (compileS s) used [] σ).2.1 (run (compileS s) used [] σ).2.2 := by
    have h2 := run_add (compileS s) used (fuel - used) [] σ
    rw [← hsplit] at h2
    exact h2
  rw [h1, hRun]
  simp [run_halted_any]

/-- R1 corollary: a bounded loop refines the evaluator at its exact
unrolled budget. -/
theorem vm_refines_eval_while (c : BExpr) (body : Stmt) (bound : Nat) (σ : State) :
    run (compileS (.whileLoop c body bound))
        (bound * (lenB c + 1 + lenS body)) [] σ
      = ([], [], evalWhile c body bound σ) := by
  have h := vm_refines_eval_bounded (.whileLoop c body bound) σ
    (bound * (lenB c + 1 + lenS body)) (by rw [while_lenS]; exact Nat.le_refl _)
  simpa [evalS] using h



/-!
## R1 witness: a bounded loop, evaluated and run
-/

/-- The all-zero initial state. -/
def zeroState : State := fun _ => 0

/-- Loop body: increment both `x` and `i`. -/
def incBoth : Stmt :=
  .seq (.assign "x" (.add (.var "x") (.const 1)))
       (.assign "i" (.add (.var "i") (.const 1)))

/-- `while i < 3: x += 1; i += 1` with trip-count bound 3. -/
def whileWitness : Stmt :=
  .whileLoop (.lt (.var "i") (.const 3)) incBoth 3

/-- The evaluator computes `x = 3` after the bounded loop. -/
theorem while_witness_eval :
    evalS whileWitness zeroState "x" = 3 := by
  simp only [whileWitness, incBoth]
  rw [evalS.eq_5]
  simp [evalWhile.eq_1, evalWhile.eq_2, evalS.eq_2, evalS.eq_3, evalE, evalB, upd, zeroState]

/-- The compiled loop, run at its exact unrolled budget, computes the same
state as the evaluator (via the refinement theorem). -/
theorem while_witness_run :
    (run (compileS whileWitness) (lenS whileWitness) [] zeroState).2.2 "x" = 3 := by
  have h := vm_refines_eval_bounded whileWitness zeroState (lenS whileWitness)
    (Nat.le_refl _)
  rw [h]
  simp only [whileWitness, incBoth]
  rw [evalS.eq_5]
  simp [evalWhile.eq_1, evalWhile.eq_2, evalS.eq_2, evalS.eq_3, evalE, evalB, upd, zeroState]
