# Helix

**Helix** is a small Python-shaped kernel DSL whose functions carry Rattle-style `@requires` / `@ensures` contracts that are always **checked at run time** and additionally **statically discharged where an SMT solver can** — every obligation carries an honest label, and a label that outruns its evidence is a bug. It ships with two execution backends (a tree-walking evaluator and a bytecode stack VM) that are kept bit-for-bit in agreement by differential testing, and a bug-injection harness that proves the contracts catch the classic kernel bugs.

This is **stage 1** of the Nodus roadmap (see the design study): the evaluator is the executable specification, the VM is its compiled twin, and contracts are the verification floor. Static discharge (Z3), a machine-checked VM refinement, and codegen are explicitly *later stages* — see [What this is not](#what-this-is-not).

```helix
@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc
```

The `ensures` clause is the *mathematical definition* of the dot product, not a restatement of the loop. If the loop's accumulator starts at 1.0 instead of 0.0, if a bound is off by one, or if the last element is skipped, the clause fails and Helix names the function, the clause, and the failing expression:

```text
error[contract-violation]: ensures #1 of 'dot' failed: result == sum(i, 0, n, a[i] * b[i]) is false
  --> examples/dot.hx:5:14
   |
 5 | @ensures(result == sum(i, 0, n, a[i] * b[i]))
   |              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

note: failing clause: ensures #1 of function 'dot'
```

---

## Quick start

```console
$ cargo build --release
$ ./target/release/helix run examples/dot.hx          # tree-walking evaluator
70.0
$ ./target/release/helix run --vm examples/dot.hx     # bytecode compiler + stack VM
70.0
$ ./target/release/helix dis examples/dot.hx          # documented bytecode listing
$ cargo test                                           # 65 tests, incl. the bug-injection harness
```

The CLI: `helix run [--vm] <file.hx>`, `helix check [--json] <file.hx>`, `helix bench`, `helix dis <file.hx>`, `helix --help`. Exit codes: 0 ok, 1 runtime error (including contract violations), 2 syntax error, 64 usage error.

## The language in five minutes

Helix is the Python a kernel engineer writes, minus the parts that resist a typed core. One file is a module: top-level statements run top to bottom; `def` registers a function at its line (calling before the `def` line fails, like Python).

```helix
# literals: 42  3.5  1e-9  True  False  None  "text"
# arithmetic: + - * / % //     ( / is true division; // and % are Python floor semantics)
# comparisons: == != < <= > >=   booleans: and or not   contracts: implies
x = 7 // 2              # 3
y = -7 % 3              # 1 (sign of the divisor, like Python)
z = x < 10 and y >= 0   # True

if x > 5:
    print("big")
elif x == 5:
    print("five")
else:
    print("small")

i = 0
while i < 3:
    print(i)
    i = i + 1

def clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v

xs = [1.0, 2.0, 3.0]    # lists: literals, indexing, index assignment
xs[0] = 10.0
ys = [0.0] * 3          # replication
zs = xs + ys            # concatenation
print(len(zs))
```

Builtins: `print` (space-separated, newline), `len`, `min`, `max` (two numeric args), `abs`, `exp`, `log`, `sqrt`. That is the whole standard library.

### Deliberate deviations from Python

Helix is a *typed core under a Python-shaped surface*, and the core shows through in a few places:

* **Conditions must be bools.** `if 1:` is a type error ("if condition must be a bool, got int"). Comparisons, `and`/`or`/`not`, and contract binders produce booleans; nothing is truthy-coerced.
* **64-bit integers, checked.** Integers are `i64`; overflow is a runtime error, not silent wrapping and not a bigint promotion.
* **No chained comparisons** (`a < b < c` is a syntax error — write `a < b and b < c`), no `for` loops (use `while`), no `+=` (write `x = x + 1`), no closures, no classes, no imports, no negative indexing, no f-strings.
* **Functions are not first-class values.** `x = f` and passing functions as arguments are errors; calls are by name only.

Everything else follows Python semantics: `/` always yields a float, `//` floors toward negative infinity, `%` takes the divisor's sign, lists have reference semantics (assignment aliases; `b = a; b[0] = 9` is visible through `a`), `and`/`or` short-circuit, and `print` formats values Python-style (`1.0`, `True`, `[1, 'a', 2.5]`, `1e+20`, `1e-05`).

## Contracts

Contracts are expressions attached to a function and evaluated by the runtime — this is the *checked* floor of the verification ladder, the inverse of Rattle (whose contracts are proven and never run).

```helix
@requires(n == len(xs) and n > 0)
@requires(forall(i, 0, n, xs[i] >= 0.0))          # sortedness/shape/guard preconditions
@ensures(len(result) == n)
@ensures(forall(i, 0, n, result[i] == max(old(xs)[i], 0.0)))
def relu(xs, n):
    out = [0.0] * n
    ...
    return out
```

Rules:

* `@requires(cond)` clauses are checked at entry, in source order; `@ensures(cond)` clauses are checked at **every** return point, in source order. A violation aborts with `error[contract-violation]` naming the function, the clause and its ordinal, and the failing expression's source text and location.
* **`result`** names the return value and is available only in `ensures`.
* **`old(x)`** gives the pre-call value of parameter `x` — a deep snapshot, so it stays correct even if the body mutates the list. Available only in `ensures`; `old` of a non-parameter is a precise error.
* **Binder forms** make element-wise statements expressible: `forall(i, lo, hi, body)` (true iff `body` holds for every `i` in `[lo, hi)`, short-circuiting on the first false), `sum(i, lo, hi, body)` (numeric sum), `maxof(i, lo, hi, body)` (maximum; an empty range is an error). Range bounds must be ints and are evaluated once.
* Contracts see the function's **interface**: parameters (with their current, possibly rebound values), `result`, `old(...)` snapshots, module-level globals, and builtins. They may **not** call user-defined functions — contracts are pure expressions over the interface, which is what keeps them checkable and, later, provable.
* Omitting contracts entirely is fine; the function is simply *unchecked* (see labeling below).

### Checked, not verified — the honest label

Every function in Helix falls in one of two classes, and the README of any Helix codebase should say which:

| Label | Meaning |
|---|---|
| **checked** (has contracts) | Every `@requires`/`@ensures` clause is evaluated at runtime on every call. A violation is a precise, attributed runtime error. This is *testing with teeth*, not proof: it says nothing about inputs you did not feed it. |
| **unchecked** (no contracts) | Only the always-on runtime floor applies (bounds, zero-division, overflow, arity, type errors). |

These contracts are **always runtime-checked**; `helix check` additionally discharges them statically where an SMT solver can, with explicit labels for what it could not. A machine-checked statement that the VM implements the evaluator (the exprc-style refinement, stated here only as tests) remains future work.

### What weak contracts let through

`examples/under_contracted.hx` contains a `mean` kernel whose only postcondition is `result >= 0.0` — true of the correct kernel and of several wrong ones. The harness injects three classic bugs into it (wrong accumulator init, skipped last element, flipped loop bound) and asserts that **all three slip through with changed outputs**. Contract strength is a design choice: had the clause been the definition (`result * n == sum(i, 0, n, xs[i])`), all three would be caught. Weaker contracts are not a stylistic variation; they are a different guarantee.

One finding from building the corpus is worth internalizing: `softmax`'s stability trick makes its output *shift-invariant* in the max estimate, so mutations that corrupt the max scan produce the same numbers and there is nothing to catch. The harness documents this and mutates the accumulation/output loops instead; the one max-scan mutation that bites (`<` → `<=`) walks off the end and is caught by the bounds floor.

## The bug-injection harness

`cargo test --test mutation_harness` is stage 1's headline milestone. For each example kernel it applies typed **AST mutations** (never source-string patching), re-runs the mutated program, and asserts:

1. the correct program passes on **both backends** with identical output;
2. every mutant fails on both backends with **byte-identical diagnostics**;
3. mutants expected to be caught by contracts are caught by a **contract clause** (not merely by a runtime check);
4. mutants that necessarily crash first (reads past the end) are caught by the always-on runtime floor;
5. the under-contracted kernel slips its three bugs with changed outputs — asserted, not assumed.

Current catch table (25 injections): 16 caught by contract clauses, 6 by the runtime floor, 3 documented slips. By class: flipped comparison 7 (5 contract, 2 floor), off-by-one 6 (5, 1), wrong accumulator init 6 (5, 1), swapped operand 1 (1, 0), bounds violation 5 (0, 5). Mutation classes: flipped comparison, off-by-one (bound shrink or stride bump), wrong accumulator init, swapped operand (non-commutative sites only), bounds violation.

## Static discharge: VERIFIED / CHECKED / UNSUPPORTED

`helix check <file.hx>` runs a Z3-backed discharge pass over every contract in the module and labels each obligation:

* **VERIFIED** — Z3 returned `unsat` for the negated obligation. No other condition produces this label.
* **CHECKED** — translated faithfully but not proven. Carries a Z3 counterexample, explicitly marked *a solver hint, not a run*: lists are summarized by length, so a hint is not an executable witness.
* **UNSUPPORTED** — outside the fragment, with the reason stated (`exp`/`log`/`sqrt` are transcendental; `%`, strings, `sum` over a symbolic range whose accumulator loop is not walked on some path, …). Unsupported is a fragment boundary, never a failure of the contract.

`--json` emits the same report machine-readably for the obligation-report gate.

### How discharge works

* **Ensures, module level.** The function body is walked symbolically: straight-line code, per-path `if`/`else` (with a sound havoc-join when several paths continue), and while loops in three regimes — exact unrolling when the trip count is concrete, a counting-loop summary (trip count `max(0, bound − start)`; list lengths tracked, contents havocked), and a full havoc otherwise. Counted accumulator loops of the form `acc = acc + g(i); i = i + 1` get an uninterpreted partial-sum function Σ with `Σ(0) = 0`; a definitional clause like `result == sum(i, 0, n, a[i] * b[i])` maps to the *same* Σ, so the obligation becomes an identity and discharges exactly. Translated `requires` clauses are assumed, as modular semantics allows.
* **Call sites.** Every call of a module function is checked against the callee's `requires` under the caller's argument terms — with exact facts for literal arguments (a literal list carries its exact contents into array theory). At call sites whose arguments are concrete, the body is **unrolled** (bounded, 64 iterations, step-capped) and the `ensures` clauses are discharged for those arguments; those labels are printed as `VERIFIED(bounded)` — verified for *these* arguments by bounded model checking, not a symbolic theorem.
* **Requires at module level** aggregate their call-site verdicts: all sites verified ⇒ VERIFIED; any site unsupported ⇒ UNSUPPORTED; any site checked ⇒ CHECKED; no call sites ⇒ CHECKED "no call sites in module; runtime-checked". Each function's `requires` conjunction is also checked for satisfiability so dead contracts are visible.

### The corpus, honestly

| kernel | requires | ensures (module level) | driver call sites (bounded) |
|---|---|---|---|
| dot | #1 VERIFIED | #1 VERIFIED — the definitional sum, via the Σ encoding | requires VERIFIED; ensures VERIFIED |
| matmul | #1–#3 VERIFIED | #1 VERIFIED (length through the append loop); #2 UNSUPPORTED (its sum's accumulator is nested inside a summarized loop) | requires all VERIFIED; ensures both VERIFIED — the full definitional postcondition holds at the concrete call |
| softmax | #1 VERIFIED | #1–#2 UNSUPPORTED (`exp` is transcendental) | requires VERIFIED; ensures UNSUPPORTED |
| relu | #1 VERIFIED | #1 VERIFIED (length); #2 CHECKED (contents havocked after the loop; hint counterexample shown) | requires VERIFIED; ensures both VERIFIED |
| bsearch | #1 VERIFIED (sortedness enumerated at the concrete sites) | #1 CHECKED (absence needs more than the fragment); #2 VERIFIED (the hit postcondition, from the return-path conditions) | requires VERIFIED; hit targets VERIFIED, absent targets CHECKED |
| mean (deliberately under-contracted) | #1–#2 VERIFIED | #1 CHECKED | requires VERIFIED; ensures VERIFIED — the weak contract verifies on the weak driver input, exactly as designed |

Read the table as the ladder it is: length and shape properties verify; definitional scalar postconditions verify (dot fully, matmul at concrete sizes); loop-content postconditions verify only under bounded unrolling; transcendental and absence arguments stay runtime-checked. Nothing is claimed beyond the solver run that backs it.

## Two backends, one semantics

* **Evaluator** (`interp.rs`): walks the AST directly. It is the executable specification; every construct's meaning is defined by what it does here.
* **Compiler + VM** (`compile.rs`, `vm.rs`): lowers the same AST to bytecode for a stack machine. Contracts compile into their own chunks — `requires` chunks run in a prologue, `ensures` chunks run at every `Ret` — using the same slot layout in both backends (params, `$result`, `old:param` snapshots, binder temporaries).

Agreement is not accidental: both backends call the **same** value module (`value.rs`) for arithmetic, comparison, indexing, formatting, and error construction, carry **the same spans**, and run **the same limits**. `cargo test --test vm_differential` runs a 46-program corpus — every feature, every error kind, every contract mechanism — and asserts evaluator and VM produce identical stdout and byte-identical error renderings. The example kernels and all 21 caught mutants are differential-tested the same way.

### Bytecode

36 opcodes; the full listing format comes from `helix dis`. A sketch of the set:

```text
constants/names   Const(idx) Null LoadLocal(s) StoreLocal(s) LoadName(n) StoreName(n)
data              MakeList(n) GetIndex SetIndex Pop
arithmetic        Add Sub Mul Div FloorDiv Mod Neg
comparison        Eq Ne Lt Le Gt Ge Not
control           Jump(t) JumpIfFalsePop(t) JumpIfFalseOrPop(t) JumpIfTrueOrPop(t) JumpIfTruePop(t)
checks            BoolCheck(ctx) AssertInt FailName(msg) FailType(msg)
calls             MakeFunc(name) Call(name, argc) Ret
```

Design notes:

* **Module scope is dynamic**: `LoadName`/`StoreName` against the globals map (with function bindings released on reassignment), exactly like the evaluator's name resolution. **Function scope uses slots**: parameters and assigned names (computed by the same `collect_assigned_names` rule the evaluator uses); other names fall back to `LoadName`.
* **Short-circuiting is compiled**, not evaluated eagerly: `and`/`or`/`implies` emit `BoolCheck` on each operand before the branch, so the strict-bool errors and evaluation order match the evaluator exactly. `a implies b` compiles as `(not a) or b`.
* **Binders compile to plain slot loops with jumps** — no special opcodes. `forall` early-exits on the first false body, matching the evaluator.
* **`MakeFunc` registers functions at their `def` line**, so a call that textually precedes its definition fails at the same program point as in the evaluator.
* **Uninitialized slots** (locals read before assignment) raise the evaluator's name error, with the slot's name recovered from the chunk's slot table.
* **Contract chunks** run in a single-frame loop (contracts cannot call user functions, so no nesting is possible); a non-bool contract result is the same `contract condition must be a bool` error the evaluator raises.

`helix dis` prints every chunk (module, functions, contracts) with constants, slot tables, jump targets, and source lines.

## Grammar

Informal EBNF; `+`/`*` are repetition as usual. Indentation defines blocks; tabs in indentation are rejected.

```ebnf
program        = statement* ;
statement      = simple-stmt NEWLINE | compound-stmt ;
simple-stmt    = return-stmt | "pass" | assignment | expr-stmt ;
assignment     = name "=" expr | expr "[" expr "]" "=" expr ;
expr-stmt      = expr ;
return-stmt    = "return" [ expr ] ;
compound-stmt  = if-stmt | while-stmt | decorated-def ;
decorated-def  = ( decorator NEWLINE )* def-stmt ;
decorator      = "@" ( "requires" | "ensures" ) "(" expr ")" ;
def-stmt       = "def" NAME "(" [ params ] ")" ":" block ;
params         = NAME ( "," NAME )* ;
if-stmt        = "if" expr ":" block ( "elif" expr ":" block )* ( "else" ":" block )? ;
while-stmt     = "while" expr ":" block ;
block          = NEWLINE INDENT statement+ DEDENT ;

expr           = implies ;
implies        = or-expr [ "implies" implies ]        (* right-assoc, loosest *)
or-expr        = and-expr ( "or" and-expr )* ;
and-expr       = not-expr ( "and" not-expr )* ;
not-expr       = "not" not-expr | comparison ;
comparison     = arith ( compare-op arith )?          (* chaining rejected *)
compare-op     = "==" | "!=" | "<" | "<=" | ">" | ">=" ;
arith          = term ( ("+" | "-") term )* ;
term           = unary ( ("*" | "/" | "//" | "%") unary )* ;
unary          = "-" unary | "+" unary | postfix ;
postfix        = primary ( "[" expr "]" )* ;
primary        = INT | FLOAT | STRING | "True" | "False" | "None"
               | name-call | "(" expr ")" | list-literal ;
name-call      = NAME [ "(" args ")" ] ;
args           = expr ( "," expr )* ;
list-literal   = "[" [ expr ( "," expr )* ] "]" ;
```

Reserved names (cannot be redefined by `def`): the builtins `len print min max abs exp log sqrt` and the contract words `forall sum maxof old`. `result` is ordinary code-wise, but inside `ensures` clauses it resolves to the return value (shadowing any parameter of that name, in both backends).

Line continuations inside `(...)` and `[...]` work as in Python; comments (`#`) run to end of line, and blank/comment-only lines carry no structure.

## Semantics notes

* **Values**: `int` (i64, checked), `float` (f64), `bool`, `str`, `list` (mutable, reference semantics), `None`. Equality is Python-like across numeric types (`1 == 1.0`, `True == 1`) and structural for lists; ordering across kinds is a type error, while equality across kinds is simply false.
* **Numeric edge semantics** are Python's, pinned by unit tests: `7 // 2 = 3`, `-7 // 2 = -4`, `-7 % 3 = 1`, `7 / 2 = 3.5`, division by zero (int or float) is a runtime error, float modulo takes the divisor's sign.
* **Evaluation order** matters for error attribution and is fixed: for `a[i] = v` the right-hand side is evaluated first, then `a`, then `i` (both backends compile in this order).
* **Errors** all carry file:line:col with a caret excerpt: syntax, name, type, zero-division, index-out-of-bounds, overflow, contract-violation, recursion-limit, step-budget. A run that exceeds `max_call_depth` (64) or the step budget aborts with those errors; the same limits apply to both backends. The step budget exists so a runaway loop fails fast in tests, not as a semantic feature.
* **`old(x)` cost**: taking snapshots deep-copies list parameters once per call when the function has any `ensures` clause. For a kernel DSL at toy scale this is fine; a later stage can snapshot lazily.

## Repository layout

```text
crates/helix-core/    lexer, parser, ast, values, errors, evaluator,
                      bytecode compiler, VM, disassembler, mutators
crates/helix-check/   Z3 static discharge: VERIFIED / CHECKED / UNSUPPORTED
crates/helix-cli/     the `helix` binary (run, run --vm, check, bench, dis)
examples/             dot, matmul, softmax, bsearch, relu, under_contracted
tests/                lexer_parser, values, eval_contracts, vm_differential,
                      mutation_harness, plus the checker's corpus/mutant
                      agreement gates in crates/helix-check/tests/
```

## What this is not

Out of scope by design, listed here so nobody has to guess:

* **No static discharge.** Contracts are never proven; there is no SMT solver in the build. (Stage 3.)
* **No machine-checked refinement.** Evaluator/VM agreement is differential-tested, not proven in Lean/Coq. (Stage 4.)
* **No codegen to native/LLVM/MLIR/Triton**, no GPU story, no performance claims. The VM exists to pin semantics and measure later, not to be fast. (Stage 5.)
* **No ownership system**, no borrow checking, no concurrency.
* **No package manager, macros, or module system** beyond one file = one module.

The verification boundary is declared honestly, in Rattle's own style: Helix checks contracts when programs run, agrees with itself bit-for-bit across two implementations, and claims nothing beyond that.
