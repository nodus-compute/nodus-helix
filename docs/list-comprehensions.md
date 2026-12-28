# List comprehensions — specification (written before implementation)

Stage N4 adds one syntax form to Helix: the list comprehension. This
document is the specification it is implemented against; the grammar,
semantics, desugaring, and differential coverage below are normative.

## Grammar

```
list_expr   := '[' ']'
             | '[' expr (',' expr)* ']'                  -- list literal (existing)
             | '[' expr 'for' NAME 'in' expr ('if' expr)? ']'
```

* A `[` starts a list literal unless the first expression is followed by
  `for`, in which case it is a comprehension.
* Exactly one `for` clause and at most one `if` filter. Multiple `for`
  clauses (`[x for x in a for y in b]`) and a bare `if` without `for` are
  syntax errors with a named reason.
* `for` and `in` are keywords (reserved; they cannot be used as identifiers).
* The loop variable is a NAME; it may shadow an outer variable inside the
  comprehension only.
* The iterable, the filter, and the element expression are arbitrary
  expressions, including nested comprehensions.

## Semantics (normative)

`[e for x in it if c]` evaluates as follows:

1. Evaluate `it` once. It must be a list; any other value raises
   `error[type]: list comprehension expects a list, got <type>` at the
   comprehension's span.
2. Let `acc = []`, `i = 0`.
3. While `i < len(it)`:
   1. Bind `x` to `it[i]` in a fresh scope that shadows any outer `x` for
      the rest of the comprehension body.
   2. If a filter `c` is present, evaluate `c`; it must be a bool (the same
      strict-bool rule as `if`/`while` conditions: a non-bool raises the
      condition type error at the filter's span). If false, skip to (4).
   3. Evaluate `e` and append its value to `acc` (a new list; the iterable
      is never mutated).
   4. `i = i + 1`.
4. The result is `acc`. The loop variable does not leak: after the
   comprehension, `x` has its previous binding (or is unbound if it was not
   bound before).

Errors inside `it`, `c`, or `e` propagate with their own spans. The step
budget is charged as for the desugared loop below.

## Desugaring (the reference semantics)

The comprehension is defined as the following desugaring into the existing
language, with fresh temporaries `__it`, `__acc`, `__i` that cannot collide
with user names:

```
__it = it
__acc = []
__i = 0
while __i < len(__it):
    x = __it[__i]
    if c:
        __acc = __acc + [e]
    __i = __i + 1
__acc
```

(Without a filter, the `if c:` wrapper is omitted.) The evaluator and the VM
both implement this shape; the differential corpus asserts they agree
byte-for-byte on stdout and error renderings.

## Differential coverage

`cargo test --test vm_differential` includes comprehension programs:

* basic mapping (`[x * 2 for x in xs]`);
* filter (`[x for x in xs if x > 0]`);
* empty iterable (`[x for x in [] if x > 0]`);
* shadowing an outer variable, and the outer binding surviving afterwards;
* nested comprehension (`[[y * 2 for y in row] for row in m]`);
* comprehension inside a contract (`@ensures(result == ...)`);
* comprehension over a list returned by a function call;
* non-list iterable error;
* non-bool filter error;
* error inside the element expression (bounds / zero division).

## Boundary (outside the fragment)

* Multiple `for` clauses, `if` without `for`, and any other Python
  comprehension form (dict/set/generator) are syntax errors.
* Comprehensions are expressions; they cannot contain statements.
* The static discharge pass (`helix check`) translates a comprehension in a
  contract only where it has a witness (stage G1):
  * `len([x for x in xs])` is `len(xs)` — a copy has the iterable's length.
  * `len([x for x in xs if c])` discharges against the exact
    conditional-count loop walked in the body (`while i < n: if c: acc = acc + 1`),
    or against the comprehension itself when the body returns one
    (`return [x for x in xs if c]`): the comprehension's own counting loop
    supplies the uninterpreted count function Σ for that predicate, applied
    to the iterable's length, so the obligation is an identity in Σ.
  * A comprehension whose count the body does not witness stays
    UNSUPPORTED (or CHECKED with a counterexample at concrete call sites);
    the checker never guesses a comprehension's length.
  * Element claims (`result == [x for x in xs if c]`) stay UNSUPPORTED:
    the elements of a filtered comprehension are uninterpreted.
