# Grammar and semantics

The formal grammar and the edge-case semantics.

[Back to the README](../README.md)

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
list-comp      = "[" expr "for" NAME "in" expr [ "if" expr ] "]" ;   (* stage N4 *)
```

Reserved names (cannot be redefined by `def`): the builtins `len print min max abs exp log sqrt`, the contract words `forall sum maxof old`, and the comprehension keywords `for` and `in`. `result` is ordinary code-wise, but inside `ensures` clauses it resolves to the return value (shadowing any parameter of that name, in both backends).

Line continuations inside `(...)` and `[...]` work as in Python; comments (`#`) run to end of line, and blank/comment-only lines carry no structure.

## Semantics notes

* **List comprehensions** (`[e for x in it if c]`, stage N4): one `for` clause and an optional `if` filter; the iterable must be a list (`error[type]: list comprehension expects a list, got <type>`), the filter must be a bool, the loop variable is scoped to the comprehension (it shadows an outer binding inside only and does not leak), and the result is a new list. The normative desugaring and the full spec live in `docs/list-comprehensions.md`; multiple `for` clauses and `if` without `for` are syntax errors. A comprehension-returning function compiles to native code when its body fits the native instruction set (G1: `AssertList`/`AssertInt` are native-eligible), and its length contract `@ensures(len(result) == len([x for x in xs if c]))` discharges against the comprehension's own counting loop.
* **Values**: `int` (i64, checked), `float` (f64), `bool`, `str`, `list` (mutable, reference semantics), `None`. Equality is Python-like across numeric types (`1 == 1.0`, `True == 1`) and structural for lists; ordering across kinds is a type error, while equality across kinds is simply false.
* **Numeric edge semantics** are Python's, pinned by unit tests: `7 // 2 = 3`, `-7 // 2 = -4`, `-7 % 3 = 1`, `7 / 2 = 3.5`, division by zero (int or float) is a runtime error, float modulo takes the divisor's sign.
* **Evaluation order** matters for error attribution and is fixed: for `a[i] = v` the right-hand side is evaluated first, then `a`, then `i` (both backends compile in this order).
* **Errors** all carry `error[tag]: message`, a `--> file:line:col` location, the source line with a caret excerpt, and a plain-English `help:` suggestion where one exists (G5): syntax, name, type, zero-division, index-out-of-bounds, overflow, contract-violation, recursion-limit, step-budget. Name errors suggest the closest defined name (`did you mean 'total'?`); the evaluator and the VM render identical text, including the help line. A run that exceeds `max_call_depth` (64) or the step budget aborts with those errors; the same limits apply to both backends. The step budget exists so a runaway loop fails fast in tests, not as a semantic feature; the two backends count steps differently, so the step-budget caret marks the expression/instruction where the budget tripped (the tag and message are identical).
* **`old(x)` cost**: taking snapshots deep-copies list parameters once per call when the function has any `ensures` clause. For a kernel DSL at toy scale this is fine; a later stage can snapshot lazily.
