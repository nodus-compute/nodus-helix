# Cross-language benchmark matrix

The programs behind the "How Helix compares" section of the README: the
same dot, matmul, and softmax kernels in Helix (contract-free bodies),
CPython, NumPy, Numba, Codon, Julia (naive loops and broadcast), and Rust.

* `kernels/` — the kernel programs (`py_kernels.py`, `numpy_kernels.py`,
  `numba_kernels.py`, `codon_kernels.py`, `julia_kernels.jl`,
  `julia_bc_kernels.jl`, `rust_kernels.rs`). Each takes
  `kernel n calls warm` and prints `result elapsed_us` (in-process
  monotonic clock around the `calls` loop, after a warmup call).
* `helix_nc/` — the Helix programs (`<kernel>_<n>_warm.hx` with 1 call,
  `<kernel>_<n>_timed.hx` with 1 + calls calls), contract-free bodies over
  lists.
* `helix_array/` — the same programs over dense `zeros(n)` arrays (D1/D3);
  the driver's `helix_array` column runs them with the default scalar
  native path and `helix_array_vec` with `HELIX_SIMD_REASSOC=1` (the
  vectorized dot loop, opt-in and tolerance-only). The fast vectorized
  cells use `*_timed_vec.hx` (5× the calls, 25–70 ms of kernel work per
  timed run) so the timed-vs-warm difference stays above startup noise;
  `helix_nc/softmax_1024_timed_vm.hx` uses 1000 calls so the VM column
  stays under the 50M-step budget (the F4 timed file hit the budget and
  timed the error path).
* `xlang_bench.py` — the driver: builds/uses the binaries, runs the
  matrix, prints µs per kernel call. Tool paths can be overridden with
  `HELIX_BIN`, `PYTHON`, `VENV_PYTHON`, `JULIA`, `CODON_BIN`, `RUST_BIN`.

Build the non-Helix binaries first:

```console
$ rustc -O kernels/rust_kernels.rs -o kernels/rust_kernels
$ codon build -release -o kernels/codon_kernels kernels/codon_kernels.py
$ python3 -m venv venv && ./venv/bin/pip install numpy numba
$ python3 xlang_bench.py
```

Methodology: CPU time; non-Helix tools time the kernel loop in-process
(min of 3 runs, per call); Helix is the child process CPU time of a timed
run minus a one-call warm run (min of 3 interleaved pairs, per call).
