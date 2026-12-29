# Helix bytecode reference

The Helix compiler (`crates/helix-core/src/compile.rs`) lowers the AST to a
stack-machine bytecode; the VM (`vm.rs`) executes it and `helix dis` prints
it. The bytecode is an internal format, but it is stable enough to
document: the disassembler output is the reference view, and the
differential corpus keeps VM behavior byte-identical to the tree-walking
evaluator that defines Helix semantics.

## Module and chunks

A compiled module is one `<module>` chunk plus one body chunk and one
contract chunk per `@requires` / `@ensures` clause of each `def`.

* **Module scope is dynamic.** Top-level names live in a globals map:
  `LoadName(idx)` / `StoreName(idx)` resolve a name at run time (globals
  first, then builtins; a builtin used as a value is an error).
  `MakeFunc(idx)` registers the function prototype at its `def` line, so a
  call that textually precedes its definition fails at the same program
  point as in the evaluator.
* **Function scope uses slots.** Parameters and every name assigned in the
  body get a slot (the same `collect_assigned_names` rule the evaluator
  uses, assigned names in sorted order); other names fall back to
  `LoadName`. Slots start uninitialized; reading one before assignment
  raises the evaluator's name error, with the slot's name recovered from
  the chunk's slot table.
* **Contract chunks** have the same slot layout as the function:
  parameters, then `$result`, then `old:<param>` snapshots (for `ensures`),
  then binder temporaries. `requires` chunks run in a prologue before the
  body; `ensures` chunks run at every `Ret`. Contracts cannot call user
  functions, so contract evaluation never nests frames. A non-bool
  contract result is the same `contract condition must be a bool` error the
  evaluator raises.

## Chunk layout

Each `Chunk` carries:

| field | meaning |
|---|---|
| `name` | `fn <name>`, `contract <fn> requires #<k>`, or `<module>` |
| `code` | the instruction vector |
| `spans` | source span of the AST node that produced each instruction |
| `consts` | string, float, and int constants |
| `nlocals` | number of local slots (0 for the module chunk) |
| `slot_names` | slot name table for precise read-before-assign errors |
| `fused_spans` | extra spans for fused superinstructions (see below) |
| `stmt_resume` | per-instruction statement-start ip used by the native main chunk to resume in the VM after a bailout |

Every instruction has a span, so errors carry the exact `file:line:col`
and source excerpt of the generic instruction sequence they replaced.

## Instruction set

`helix dis` renders every instruction with its operands, jump targets, and
source line. Stack effects are noted for the generic instructions.

### Constants, names, slots, stack

| opcode | operands | effect |
|---|---|---|
| `Const` | const index | push a constant |
| `Null` | — | push `None` |
| `LoadLocal` | slot | push slot value (error if uninitialized) |
| `StoreLocal` | slot | pop into slot |
| `LoadName` | name const | push global or builtin lookup (error if missing) |
| `StoreName` | name const | pop into the globals map (releases a function binding on reassignment) |
| `Pop` | — | pop one value (expression statements) |

### Lists and indexing

| opcode | operands | effect |
|---|---|---|
| `MakeList` | n | pop n values (pushed left-to-right), push a list |
| `GetIndex` | — | pop index, pop obj, push `obj[index]` (bounds/type errors like the evaluator) |
| `SetIndex` | — | pop value, pop index, pop obj; `obj[index] = value` |

### Arithmetic, comparison, logic

`Add`, `Sub`, `Mul`, `Div`, `FloorDiv`, `Mod` (binary, pop 2 push 1),
`Neg` (unary), `Eq`, `Ne`, `Lt`, `Le`, `Gt`, `Ge` (pop 2 push bool), `Not`
(pop 1 push bool). All call the shared `value.rs` operations, so rounding,
int overflow checks, and type errors match the evaluator exactly.

### Control flow

| opcode | operands | effect |
|---|---|---|
| `Jump` | target | unconditional jump |
| `JumpIfFalsePop` | target | pop bool; jump when false |
| `JumpIfFalseOrPop` | target | peek bool; jump when false, else pop (`and`) |
| `JumpIfTrueOrPop` | target | peek bool; jump when true, else pop (`or`) |
| `JumpIfTruePop` | target | pop bool; jump when true (`forall` early exit) |

Short-circuiting is compiled, not evaluated eagerly: `and`/`or`/`implies`
emit a `BoolCheck` on each operand before the branch, so strict-bool errors
and evaluation order match the evaluator. `a implies b` compiles as
`(not a) or b`. Binders (`forall`, `sum`, `maxof`) compile to plain slot
loops with jumps — no special opcodes.

### Checks and failures

| opcode | operands | effect |
|---|---|---|
| `BoolCheck` | ctx const | pop; require a bool, else `"<ctx> must be a bool, got <type>"` |
| `AssertInt` | — | pop; require an int (`range bound must be an int, got <type>`) |
| `AssertList` | — | pop; require a list (`list comprehension expects a list, got <type>`) |
| `FailName` | msg const | raise a runtime name error |
| `FailType` | msg const | raise a runtime type error |

### Calls and returns

| opcode | operands | effect |
|---|---|---|
| `MakeFunc` | const index | register the function prototype (module scope, at the `def` line) |
| `Call` | name const, argc | pop `argc` args (pushed left-to-right), call the user function |
| `CallBuiltin` | builtin id, argc | pop `argc` args, call the builtin resolved at compile time (builtins shadow user functions, so the resolution is exact) |
| `Ret` | — | return the value on top of the stack (`None` if the stack is empty) |

### Superinstructions

Fused instructions preserve the generic sequence's semantics, evaluation
order, and error spans exactly; the extra uninitialized-read spans live in
the chunk's `fused_spans` table, and the instruction's own span is the span
of the operation it replaced. The native compiler and the VM recognize the
same shapes.

| opcode | generic sequence | notes |
|---|---|---|
| `IncLocal { slot, sp }` | `x = x + 1` | read slot (error at `sp`), add 1 with generic `+`, store |
| `IncLocalJump { slot, sp, target }` | `IncLocal` fused with the loop back-edge `Jump` | the jump cannot fail |
| `OpLocal { op, slot, sp }` | `x = x OP e`, `OP` in `{+,-,*}` | compile `e`, read slot, apply OP with generic semantics, store |
| `GetIndexLL { obj, idx, sp }` | `a[i]` with both names slots | read both (errors at `fused_spans`), generic `GetIndex` |
| `GetIndexSL { idx, sp }` | `E[i]` with a slot index | pop the object, read the index slot, generic `GetIndex` |
| `SetIndexLL { obj, idx, sp }` | `a[i] = e` with both names slots | value below on the stack; read both slots, index-assign |
| `AxpyStep { acc, a, ia, b, ib, sp }` | `acc = acc + a[i] * b[j]` | reads in generic order, rounds the product before the add exactly like separate `Mul` and `Add` |
| `MatmulStep { acc, a, ia, ib, b, ib2, ic, sp }` | `acc = acc + A[r][k] * B[k][c]` | two-level indexed axpy, same rounding |
| `CmpLocalJump { op, a, b, sp, target }` | `a OP b` fused with the conditional jump | `OP` in `{<,>,<=,>=}`; the result is always a bool so the dropped `BoolCheck` could never fire; jumps when false |

## Disassembly format

`helix dis <file.hx>` prints every chunk (module, functions, contract
chunks) with its constants, slot table, and each instruction with its
address, operands, comment, and source line:

```text
== fn dot [VERIFIED 2/2 (elided)] (5 locals) ==
consts:
  [0] Float 0.0
  [1] Int 0
slots: 0=a 1=b 2=n 3=acc 4=i
code:
  00000  Const 0           ; 0.0  (line 10)
  00001  StoreLocal 3      ; acc  (line 10)
  00002  Const 1           ; 0  (line 11)
  00003  StoreLocal 4      ; i  (line 11)
  00004  CmpLocalJump Lt, 4, 2, sp0 -> 7; i[n]  (line 12)
  00005  AxpyStep 3 += 0[4] * 1[4], sp3; acc = acc + a[i] * b[i]  (line 13)
  00006  IncLocalJump 4, sp11 -> 00004; i  (line 14)
  00007  LoadLocal 3       ; acc  (line 15)
  00008  Ret                (line 15)
  00009  Null               (line 1)
  00010  Ret                (line 9)
```

The function header carries the verification status when the disassembler
is given one (`[VERIFIED 2/2 (elided)]`, `[unchecked (no contracts)]`,
etc.). `helix build`/`helix run` print the same information as a compile
log; see the README's "Static discharge" section.

## Semantics guarantees

* Every generic and fused instruction calls the shared `value.rs`
  operations, so the VM's results, rounding, int-overflow checks, and
  error text match the evaluator byte for byte. `cargo test --release -p
  helix-core --test vm_differential` runs the whole corpus on both
  backends and asserts identical stdout and error renderings.
* The compile-time elision plans (`VerifiedClauses`, `BoundsElision`,
  `OverflowElision`, `ListElementwiseElision`) only remove work at spans
  a same-compile proof discharged; each plan is re-checked by an honesty
  gate (`assert_elision_backed`, `assert_bounds_backed`,
  `assert_overflow_backed`, `assert_list_elementwise_backed`) before any
  backend runs, and the corpus is run with and without the plans to prove
  the plans change nothing observable.
* The native compiler (`native.rs`) compiles eligible functions from the
  same chunk and is speculative: any shape outside its fast path bails to
  the VM at the same statement, so semantics are always the VM's.
