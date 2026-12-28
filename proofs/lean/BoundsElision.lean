/-!
# R2: bounds-elision soundness

The Z3 gate (V2) elides the native bounds guard at an index site when the
discharge proves `0 ≤ i ∧ i < len(a)` under the function's `requires`
facts and the path condition at the site. This file states and proves the
formal counterpart for the modeled fragment: a counted loop that reads
`a[i]` for `i = 0..n-1` with the bounds guard elided at the index site is
in bounds for every input satisfying the contracts (`len(a) = n`, `n ≥ 0`).

Scope (declared): integer lists, a counted loop, the index site's
obligation under the requires facts and the loop guard. The Z3 gate
covers the general case (arbitrary expressions, 2-D lists, `forall`
quantifiers); this theorem covers the modeled fragment and is cited as
its formal counterpart, not as a replacement.
-/

/-- A compiled list-indexing operation: `none` when the index is out of
bounds (the runtime guard would raise), `some v` when in bounds. -/
def indexOp (a : List Int) (i : Int) : Option Int :=
  if 0 ≤ i ∧ i < (a.length : Int) then a[i.toNat]? else none

/-- The requires facts of the modeled function: the list length is `n`
and `n` is non-negative. -/
def requiresFacts (a : List Int) (n : Int) : Prop :=
  (a.length : Int) = n ∧ 0 ≤ n

/-- The bounds obligation at an index site under the requires facts and
the path condition (`0 ≤ i`, `i < n`). -/
def dischargedAt (a : List Int) (n i : Int) : Prop :=
  requiresFacts a n ∧ 0 ≤ i ∧ i < n

/-- The obligation the Z3 gate discharges: under the requires facts and
the path condition, the index is in bounds. -/
theorem bounds_obligation_discharged (a : List Int) (n i : Int)
    (h : dischargedAt a n i) : 0 ≤ i ∧ i < (a.length : Int) := by
  obtain ⟨⟨hlen, _hn⟩, hi0, hin⟩ := h
  constructor
  · exact hi0
  · omega

/-- The compiled form of a counted loop `while i < n: acc = acc + a[i];
i = i + 1` with the bounds guard elided at the index site. `r` is the
remaining iteration budget, `i` the counter, `acc` the accumulator. -/
def compiledSumGo (a : List Int) (n : Nat) : Nat → Nat → Int → Option Int
  | 0, _, acc => some acc
  | r + 1, i, acc =>
      if i < n then
        match indexOp a (i : Int) with
        | some v => compiledSumGo a n r (i + 1) (acc + v)
        | none => none
      else some acc

/-- The compiled loop run from `i = 0`, `acc = 0` for `n` iterations. -/
def compiledSum (a : List Int) (n : Nat) : Option Int :=
  compiledSumGo a n n 0 0

/-- Every indexing operation in the compiled form is in bounds: for any
list `a` with `a.length = n`, the compiled loop returns `some s` (the
`none` branch — an out-of-bounds index — is never taken). -/
theorem compiledSumGo_in_bounds (a : List Int) (n : Nat) (hlen : a.length = n) :
    ∀ (r i : Nat) (acc : Int), i + r ≤ n → ∃ s, compiledSumGo a n r i acc = some s := by
  intro r
  induction r with
  | zero =>
      intro i acc _
      exact ⟨acc, rfl⟩
  | succ r ih =>
      intro i acc hle
      have hlt : i < n := by omega
      have h0 : (0 : Int) ≤ (i : Int) := Int.natCast_nonneg i
      have hlenI : (a.length : Int) = (n : Int) := by exact_mod_cast hlen
      have h1 : (i : Int) < (a.length : Int) := by omega
      have hget : indexOp a (i : Int) = some (a.get ⟨i, by omega⟩) := by
        unfold indexOp
        rw [if_pos ⟨h0, h1⟩]
        simp only [Int.toNat_natCast]
        rw [List.getElem?_eq_getElem (by omega)]
        rfl
      unfold compiledSumGo
      simp only [hlt, if_true, hget]
      obtain ⟨s, hs⟩ := ih (i + 1) (acc + a.get ⟨i, by omega⟩) (by omega)
      exact ⟨s, hs⟩

/-- R2 main theorem: for a function whose index sites are discharged under
its requires facts, every indexing operation in its compiled form is in
bounds for any input satisfying the contracts. -/
theorem bounds_elision_sound (a : List Int) (n : Nat) (hlen : a.length = n) :
    ∃ s, compiledSum a n = some s :=
  compiledSumGo_in_bounds a n hlen n 0 0 (by omega)
