# Toolchain

`helix fmt`, `repl`, `lsp`, and error rendering.

[Back to the README](../README.md)

## Toolchain

### `helix fmt` (G2)

`helix fmt <file.hx>` formats a program in place; `--check` exits 1 if the file would change; `--stdout` prints the result without touching the file. The formatter is token-based and deterministic:

* **Spacing.** Canonical spaces around binary operators (`+ - * / // % == != < <= > >= = and or implies`), after `,`, after keywords (`if`, `elif`, `while`, `def`, `return`, `for`, `in`, `not`), no space inside `(...)`/`[...]`, no space before `,`/`:`/`)`/`]`, no space between a callee/indexed name and its `(`/`[`, unary `-` tight to its operand (`-x`, `a - b`, `return -1`), `@requires(...)`/`@ensures(...)` tight.
* **Indentation.** 4 spaces per block level, derived from the source's own INDENT/DEDENT structure (the lexer validates it first).
* **Contract clause placement.** `@requires`/`@ensures` clauses sit directly above the `def` they decorate, with no blank line between clauses or between the last clause and the `def`; comments between them stay in place.
* **Line width.** Lines longer than 100 columns wrap at the outermost bracket group with at least two comma-separated items (one item per line, closing bracket at the statement's indent); an item that is still too long breaks at its shallowest binary operator first, then at its own bracket groups. No trailing commas are added (the grammar does not accept them).
* **Comments and blank lines.** Full-line and trailing comments are preserved (trailing comments normalized to two spaces before `#`); runs of blank lines collapse to one; a comment inside a bracket continuation is kept and moved above the logical line.
* **Idempotent and semantics-preserving.** Formatting twice is a no-op, and formatting never changes what a program does: `crates/helix-core/tests/fmt.rs` formats every program in the differential corpus and every example and asserts byte-identical stdout and error renderings on both backends; programs that do not parse are refused with the normal syntax diagnostic (exit 2). CLI tests in `crates/helix-cli/tests/fmt.rs` cover in-place formatting, `--check`, `--stdout`, and refusal.

### `helix repl` (G3)

`helix repl` is an interactive read-eval-print loop over the same tree-walking evaluator as `helix run`:

* **Values and state.** A top-level expression prints its value (`1 + 2` → `3`, `xs` → `[1.0, 2.0, 3.0]`); statements run for effect; assignments, globals, and `def`s persist across inputs, and a redefinition replaces the earlier one.
* **Live contract checking.** Every call checks its `requires`/`ensures` clauses at runtime (the REPL keeps all runtime checks; nothing is elided), and a violation is rendered with the normal `error[contract-violation]` diagnostic and the failing clause, then the session continues.
* **Verification status per definition.** When a `def` is entered, the static discharge pass runs over the whole session so far and prints the function's clause rungs, e.g. `total: requires #1 CHECKED (no call sites in module; runtime-checked); ensures #1 VERIFIED` or `f: no contracts (unchecked)`.
* **Multiline input.** A block (`def`/`if`/`while`/`else`/`elif`, or a contract clause block starting with `@`) continues until a blank line; an open bracket or string continues onto the next line; the prompt changes to `...> ` while a continuation is pending.
* **Editing and history.** On a terminal the REPL uses `rustyline` (arrow-key editing, history, Ctrl-C to drop the current input, Ctrl-D to leave); when stdin is piped it reads plain lines with the same multiline rules, so the REPL is scriptable and tested that way.
* **Errors never end the session.** Syntax, name, type, bounds, zero-division, and contract errors are rendered and the loop continues. `:help`, `:clear` (forget definitions and globals), and `:quit`/`:exit` are the session commands.
* **Tests.** `crates/helix-cli/src/repl.rs` unit tests (8: values, multiline, live contracts and status, verified status, error survival, redefinition/clear, quit, multiline detection) and `crates/helix-cli/tests/repl.rs` (5 subprocess tests over piped stdin).

### `helix lsp` (G4)

`helix lsp` is a Language Server Protocol server over stdio (JSON-RPC 2.0 with `Content-Length` framing). It advertises full-document sync, hover, go-to-definition, and document symbols:

* **Live diagnostics.** On `didOpen`/`didChange` the document is lexed and parsed; a lex/parse error is published as an Error diagnostic with the error's span and message. A well-formed document is run through the static discharge pass and every contract clause is published as a Hint carrying its rung (`requires #1: VERIFIED`, `ensures #1: UNSUPPORTED — …`), so the verification ladder is visible in the editor as you type.
* **Hover.** Over a function name (definition or call site) the hover shows the signature, the contract clauses verbatim, and the verification status of each clause (`ensures #1 VERIFIED`, `requires #1 CHECKED (…)`); over a builtin it names the builtin.
* **Go-to-definition.** Over a call site (or any mention of a defined function) it returns the location of the `def` name.
* **Document symbols.** Every `def` is a Function symbol (kind 12) with its full range and the name as the selection range.
* **Protocol loop.** `initialize`/`initialized`, `textDocument/didOpen`/`didChange`/`didClose`, `textDocument/hover`, `textDocument/definition`, `textDocument/documentSymbol`, `shutdown`/`exit`; unknown requests get JSON-RPC `-32601`.
* **Tests.** In-process unit tests in `crates/helix-cli/src/lsp.rs` (8: capabilities, rung hints, parse-error diagnostics, hover, definition, symbols, didChange, shutdown/exit) and a scripted JSON-RPC client over the real binary's stdio in `crates/helix-cli/tests/lsp.rs` (initialize → didOpen → diagnostics → hover → definition → documentSymbol → didChange → shutdown → exit).

### Error quality (G5)

Every error the toolchain emits — lexer, parser, runtime (evaluator and VM), contract violations — renders the same four-part shape:

```text
error[type]: if condition must be a bool, got int
  --> test.hx:1:4
   |
1 | if 1:
   |    ^
help: Helix has no truthiness; compare explicitly, e.g. `x != 0`
```

* **Location and caret.** Every error carries `--> file:line:col` and a caret under the offending span (clamped to the line).
* **Plain-English explanation.** Messages state what went wrong in terms of the language: `Helix has no truthiness`, `Helix has no negative indexing`, `Helix integers are 64-bit signed; there is no arbitrary-precision promotion`, `functions are not first-class`.
* **`help:` suggestions.** The suggestion table lives in one place (`help_for` in `crates/helix-core/src/error.rs`), so the evaluator and the VM render identical help text; name errors add a context-aware `did you mean '<name>'?` from the defined functions, globals, locals, and builtins (the same candidate set in both backends). Contract violations suggest fixing the body or the contract; `old(...)`/`result` misuse suggests moving the clause; truthiness errors suggest an explicit comparison; bounds errors give the valid range; overflow suggests 64-bit limits; and so on.
* **Fragment refusals.** The static checker's UNSUPPORTED verdicts are not errors: they are reported in the verification report with a plain-English reason (`'exp()' is transcendental and outside the SMT fragment; runtime-checked`, `calls to 'h' are outside the SMT fragment (contracts are pure expressions over the interface)`, …) and the clause stays runtime-checked.
* **Tests.** `crates/helix-core/tests/error_quality.rs` pins the exact header, location, caret, and `help:` line for 40 top errors (and asserts the evaluator and VM render them byte-identically), plus a broader sweep asserting every error has a location and caret.
