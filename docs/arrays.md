# Dense typed arrays (D1)

A dense array is a contiguous, unboxed `f64` buffer with a Pythonic surface
that mirrors lists. It is the structural fix for the gap between Helix's
boxed-list kernels and the compiled tier: elements are raw 8-byte doubles,
not NaN-boxed `Value` words, and the native path reads and writes the
buffer directly.

## Surface

```helix
a = zeros(n)        # array of n f64 zeros (n >= 0, int)
a[i]                # element i, as a float
a[i] = v            # store v (int or float) as f64
len(a)              # number of elements, as an int
print(a)            # formatted like a list of floats: [0.0, 1.0]
```

* `zeros(n)` is a builtin. `n` must be an int and `n >= 0`; anything else is
  a type error (`zeros() expects an int length, got <type>`) or a value
  error (`zeros() length must be non-negative, got <n>`).
* Indexing uses the same syntax as lists: `a[i]` reads, `a[i] = v` writes.
  The index must be an int (`array index must be an int, got <type>`), and
  must be in `0 <= i < len(a)`:
  * negative: `array index <i> is negative; indices run from 0 to <len-1>`
  * too large: `array index <i> is out of bounds for length <len>`
  These are the same `IndexBounds` errors lists raise, with "array" in the
  message.
* `a[i] = v` accepts an int or a float and stores it as f64 (an int is
  converted to f64). Any other value is a type error:
  `array element must be a number, got <type>`.
* `len(a)` returns the length; `len()` accepts arrays, lists, and strings.
* `print(a)` formats an array like a list of floats (`[0.0, 1.0]`), using
  the same float repr as list elements.
* Arrays are not lists: `a + b`, `a * 2`, list concatenation, and `for x in a`
  are not defined on arrays (they raise the usual type errors). There is no
  slicing. `a == b` compares by identity (like lists).
* Arrays are mutable and shared by reference (like lists): assigning an
  array to another name aliases the same buffer.

## Representation

`HeapCell::Array(ArrayCell)` with the `#[repr(C)]` layout the native codegen
addresses directly:

| offset | field | type |
|---|---|---|
| 0 | variant tag | `u32` (Str = 0, List = 1, Int = 2, Array = 3) |
| 8 | `borrow` | `isize` (0 free, >0 shared, <0 exclusive) |
| 16 | `ptr` | `*mut f64` (contiguous buffer) |
| 24 | `len` | `usize` |
| 32 | `cap` | `usize` |

`heap_layout_ok()` verifies the Array layout at startup alongside the List
layout; native code is only compiled when it holds. The buffer is a
`Vec<f64>` moved into the cell (no per-element boxing, no `Value` words).
`zeros(n)` allocates one `Vec<f64>` of `n` zeros.

## Semantics and the backends

The evaluator, the VM, and the native path share one implementation of
array indexing, assignment, length, and formatting (`value.rs` /
`builtins.rs`), so the backends agree by construction:

* `value::index_value` / `value::index_assign` handle arrays (raw f64 load /
  store, bounds-checked with the array error messages).
* `builtins::call` handles `zeros` and `len` on arrays.
* The VM's fused slot ops (`GetIndexLL`, `GetIndexSL`, `SetIndexLL`,
  `AxpyStep`, `MatmulStep`) have array fast paths: a raw f64 load/store on
  the buffer, with the same bounds check (elided only where the V2 discharge
  proves the index in bounds).
* The native path (`native.rs`) has array fast paths in `emit_index_fast`,
  `SetIndexLL`, `AxpyStep`, `MatmulStep`, and the C2 vectorized axpy helper:
  the array buffer is read as raw f64 (no NaN-boxing, no clone), and the
  bounds guard is emitted unless the site is discharged. The native path
  bails to the VM on anything outside the fast path (non-array, non-double
  element, out-of-bounds, borrowed buffer), so results and error text are
  exactly the VM's.

## Contracts and verification

Arrays are modeled like lists of `Real` in the contract fragment:

* `len(a) == n` in `@requires` / `@ensures` works (array length).
* `a[i]` in clauses works (array select); `forall(i, 0, n, a[i] >= 0.0)`
  works (quantified over the array).
* `zeros(n)` in a function body is modeled as an array of length `n` whose
  elements are `0.0` (so `len(zeros(n)) == n` and `zeros(n)[i] == 0.0`
  discharge when the index is in bounds).
* Bounds discharge (V2) covers array index sites: a site `a[i]` is
  discharged when the requires facts (`len(a) == n`) and the path condition
  (`0 <= i < n`) prove it in bounds. The same honesty gates apply
  (`assert_bounds_backed`, the differential corpus with and without the
  plan), and the verification manifest (R3) lists array bounds sites like
  list sites.
* `helix verify` covers array programs (clauses, bounds, elision counts).

## Native raw-buffer kernel paths (D5)

The native compiler recognizes three counted-loop shapes over dense arrays
and runs them in `extern "C"` helpers that read and write the raw `f64`
buffers directly (no NaN-boxing per element). The helpers are speculative:
anything outside the fast path (a list instead of an array, a borrowed
array, a short buffer, a negative bound, an exp overflow, a division by
zero) returns 1 and the VM runs the original loop, so results, error text,
and spans stay the VM's.

* **Elementwise relu** (`out[i] = if xs[i] > 0.0 { xs[i] } else { 0.0 }`):
  exact, no reassociation, no tolerance gate. Only this if/else shape is
  matched; mask/select shapes stay on the scalar native path.
* **Blocked matmul** over row arrays: register-blocked 4x4 i-k-j over the
  raw buffers, sequential, no BLAS, no threads. Each cell accumulates over
  k in increasing order — the same order as the scalar triple loop — so
  the result is bit-identical to the loop (no tolerance gate). The helper
  builds the result list of row arrays; the native code stores it into the
  `result` slot.
* **Softmax** over an array: max scan, sum of `exp(x - m)`, and normalize
  run over the raw buffer in the scalar loop's order; `exp` stays the
  scalar libm call per element (no vector exp), so the result is
  bit-identical to the loop (no tolerance gate).

`HELIX_NO_ARRAY_HELPERS=1` disables the helpers (scalar native loops) for
paired A/B measurement; outputs are identical either way. The differential
corpus covers the three kernel shapes over arrays plus the list relu
(scalar path), byte-identical across evaluator, VM, and native.

E3 variants on the raw-buffer helpers:

* **Vector exp for softmax** (`HELIX_VEC_EXP=1`, opt-in and
  tolerance-only): a branchless range-reduced polynomial exp (degree-13
  Taylor on `|r| <= ln2/2`, bit-built `2^k` scale, max error 1 ulp over
  [-700, 10]) and four sum accumulators (reassociated sum). The default
  path keeps the scalar libm exp and stays bit-identical; the vec-exp
  path is covered by a tolerance test (max rel error < 1e-12) and a 1-ulp
  accuracy test.
* **8x4 matmul micro-kernel** (default; `HELIX_MATMUL_4X4=1` selects the
  4x4 variant for A/B): 8 rows x 4 columns, the 4 B values loaded once per
  k and reused across the 8 rows, 32 fp64 accumulators; per-cell k order
  is unchanged, so it stays bit-identical to the scalar loop. F2 adds a
  2-wide NEON variant (separate vmulq + vaddq, no FMA, same rounding) and
  a no-canonicalization fast path when the inputs contain no NaN (invalid
  operations produce the positive default NaN, so the `Value::Float`
  canonicalization is a no-op; NaN inputs take the canonicalizing path).
* **Threaded matmul** (`HELIX_MATMUL_THREADS=N`, default 1 = serial,
  clamped to 1..=16; active for n >= 128): rows are split across a lazy
  persistent worker pool (the calling thread runs one row block); each
  cell still accumulates over k in increasing order, so the result is
  bit-identical to the serial path (a CLI test checks it). Parallelism is
  over rows only; contract checks are unchanged at the call boundary.
* **F1 vector exp**: the `HELIX_VEC_EXP=1` path uses a degree-10
  polynomial (max relative error 3.0e-13 over [-700, 0], inside the 1e-12
  tolerance gate), a four-lane max scan with the same `>` semantics
  (bit-identical max), four sum accumulators (reassociated sum) and a
  vectorizable normalize pass.

## Scope (declared)

* Element type is `f64` only; there is no integer or generic array type.
* No slicing, no array arithmetic operators, no `for` iteration over arrays,
  no array literals (construct with `zeros(n)` and fill by index).
* Arrays are not hashable, not comparable by value, and not deep-cloned by
  `old()` (like lists, `old(a)` snapshots the reference; the contract
  fragment treats arrays as immutable values).
* The Lean refinement (R1/R2) models integer lists and a counted loop; it
  does not model arrays. The array bounds-elision story is the Z3 gate plus
  the differential corpus, stated honestly in THREAT_MODEL.
