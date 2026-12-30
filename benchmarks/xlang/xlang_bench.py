#!/usr/bin/env python3
"""Cross-language benchmark matrix for the Helix kernels (dot, matmul,
softmax). Non-Helix tools time the kernel loop in-process with a monotonic
clock (after a warmup call) and print `result elapsed_us`; the cell is the
minimum over 3 runs of elapsed_us / calls. Helix has no in-language clock,
so its cell is the child process CPU time (user+sys) of a timed run
(1 + calls kernel calls) minus a one-call warm run, minimum over 3
interleaved pairs, divided by calls."""
import os, resource, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
K = f"{ROOT}/kernels"
H = f"{ROOT}/helix_nc"
REPO = os.path.dirname(os.path.dirname(ROOT))
HELIX = os.environ.get("HELIX_BIN", f"{REPO}/target/release/helix")
PY = os.environ.get("PYTHON", "/usr/bin/python3")
VENV = os.environ.get("VENV_PYTHON", f"{ROOT}/venv/bin/python")
JULIA = os.environ.get("JULIA", os.path.expanduser("~/.juliaup/bin/julia"))
CODON = os.environ.get("CODON_BIN", f"{K}/codon_kernels")
RUST = os.environ.get("RUST_BIN", f"{K}/rust_kernels")

SIZES = {"dot": [256, 512, 1024], "matmul": [16, 32, 64, 128, 256], "softmax": [256, 512, 1024]}

def calls_for(tool, kernel, n):
    if tool in ("helix_native", "helix_vm"):
        return {("dot", 256): 40000, ("dot", 512): 20000, ("dot", 1024): 10000,
                ("matmul", 16): 600, ("matmul", 32): 75, ("matmul", 64): 10,
                ("matmul", 128): 3, ("matmul", 256): 2,
                ("softmax", 256): 2500, ("softmax", 512): 4000, ("softmax", 1024): 2500}[(kernel, n)]
    if tool == "helix_array_vec":
        # H: the vectorized cells are fast (0.03-4 us), so use 5x the calls
        # (25-70 ms of kernel work per timed run) to stay above startup noise.
        return {("dot", 256): 1000000, ("dot", 512): 500000, ("dot", 1024): 250000,
                ("matmul", 16): 40000, ("matmul", 32): 8000, ("matmul", 64): 2000,
                ("matmul", 128): 2001, ("matmul", 256): 1001,
                ("softmax", 256): 40000, ("softmax", 512): 20000, ("softmax", 1024): 10000}[(kernel, n)]
    if tool in ("helix_array", "helix_array_mt", "helix_array_fma"):
        # F4: larger call counts so the timed-vs-warm CPU-time difference is
        # well above process-startup noise (25-120 ms of kernel work).
        return {("dot", 256): 200000, ("dot", 512): 100000, ("dot", 1024): 50000,
                ("matmul", 16): 40000, ("matmul", 32): 8000, ("matmul", 64): 2000,
                ("matmul", 128): 2001, ("matmul", 256): 1001,
                ("softmax", 256): 20000, ("softmax", 512): 10000, ("softmax", 1024): 5000}[(kernel, n)]
    if tool == "cpython":
        return {("dot", 256): 20000, ("dot", 512): 10000, ("dot", 1024): 5000,
                ("matmul", 16): 500, ("matmul", 32): 100, ("matmul", 64): 15,
                ("matmul", 128): 30, ("matmul", 256): 8,
                ("softmax", 256): 4000, ("softmax", 512): 2000, ("softmax", 1024): 1000}[(kernel, n)]
    if tool == "numpy":
        return {("dot", 256): 100000, ("dot", 512): 50000, ("dot", 1024): 25000,
                ("matmul", 16): 20000, ("matmul", 32): 5000, ("matmul", 64): 500,
                ("matmul", 128): 200, ("matmul", 256): 50,
                ("softmax", 256): 20000, ("softmax", 512): 10000, ("softmax", 1024): 5000}[(kernel, n)]
    # numba, codon, julia, julia_bc, rust
    return {("dot", 256): 200000, ("dot", 512): 100000, ("dot", 1024): 50000,
            ("matmul", 16): 20000, ("matmul", 32): 5000, ("matmul", 64): 500,
            ("matmul", 128): 500, ("matmul", 256): 100,
            ("softmax", 256): 20000, ("softmax", 512): 10000, ("softmax", 1024): 5000}[(kernel, n)]

def run(cmd, env_extra=None, wall=False):
    env = dict(os.environ)
    env.pop("HELIX_NO_NATIVE", None)
    env.pop("HELIX_SIMD_REASSOC", None)
    env.pop("HELIX_VEC_EXP", None)
    env.pop("HELIX_MATMUL_THREADS", None)
    if env_extra:
        env.update(env_extra)
    if wall:
        import time as _time
        t0 = _time.perf_counter()
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        t1 = _time.perf_counter()
        return (t1 - t0) * 1e6, p.stdout.decode().strip()
    t0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    t1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (t1.ru_utime - t0.ru_utime) + (t1.ru_stime - t0.ru_stime)
    return cpu * 1e6, p.stdout.decode().strip()

def helix_cell(tool, kernel, n, pairs=3):
    calls = calls_for(tool, kernel, n)
    env = None
    if tool == "helix_vm":
        env = {"HELIX_NO_NATIVE": "1"}
    elif tool == "helix_array_vec":
        env = {"HELIX_SIMD_REASSOC": "1", "HELIX_VEC_EXP": "1"}
    elif tool == "helix_array_mt":
        env = {"HELIX_MATMUL_THREADS": "4"}
    elif tool == "helix_array_fma":
        env = {"HELIX_MATMUL_FMA": "1"}
    hdir = f"{ROOT}/helix_array" if tool in ("helix_array", "helix_array_vec", "helix_array_mt", "helix_array_fma") else f"{ROOT}/helix_nc"
    extra = []
    if tool in ("helix_native", "helix_vm") and kernel == "matmul" and n >= 128:
        # A single n=256 scalar list matmul exceeds the default 50M-step
        # safety net (16.7M inner iterations); raise it for the scalar cells.
        extra = ["--max-steps", "1000000000"]
    warm_cmd = [HELIX, "run", "--vm"] + extra + [f"{hdir}/{kernel}_{n}_warm.hx"]
    suffix = "_timed_vec" if tool == "helix_array_vec" and kernel in ("dot", "softmax") else "_timed"
    if tool == "helix_vm" and kernel == "softmax" and n == 1024:
        # 2500 calls exceed the 50M-step budget on the VM; 1000 calls stay
        # under it (the F4 cell timed the error path).
        calls = 1000
        suffix = "_timed_vm"
    timed_cmd = [HELIX, "run", "--vm"] + extra + [f"{hdir}/{kernel}_{n}{suffix}.hx"]
    warm_t, timed_t = [], []
    out = None
    # I2: the default matmul auto-picks threads at n >= 32, so its cell is
    # wall time (like the mt column and the non-Helix columns); single-
    # threaded Helix cells stay child CPU time.
    wall = tool == "helix_array_mt" or (
        tool in ("helix_array", "helix_array_vec", "helix_array_fma") and kernel == "matmul" and n >= 32
    )
    for i in range(pairs):
        if i % 2 == 0:
            a, _ = run(warm_cmd, env, wall); b, out = run(timed_cmd, env, wall)
        else:
            b, out = run(timed_cmd, env, wall); a, _ = run(warm_cmd, env, wall)
        warm_t.append(a); timed_t.append(b)
    kt = max(min(timed_t) - min(warm_t), 0.0)
    return kt / calls, out.split()[0] if out else ""

def inproc_cell(tool, kernel, n, runs=3):
    calls = calls_for(tool, kernel, n)
    if tool == "cpython":
        cmd = [PY, f"{K}/py_kernels.py", kernel, str(n), str(calls), "1"]
    elif tool == "numba":
        cmd = [VENV, f"{K}/numba_kernels.py", kernel, str(n), str(calls), "1"]
    elif tool == "codon":
        cmd = [CODON, kernel, str(n), str(calls), "1"]
    elif tool == "julia":
        cmd = [JULIA, "--startup-file=no", f"{K}/julia_kernels.jl", kernel, str(n), str(calls), "1"]
    elif tool == "julia_bc":
        cmd = [JULIA, "--startup-file=no", f"{K}/julia_bc_kernels.jl", kernel, str(n), str(calls), "1"]
    elif tool == "rust":
        cmd = [RUST, kernel, str(n), str(calls), "1"]
    elif tool == "numpy":
        cmd = [VENV, f"{K}/numpy_kernels.py", kernel, str(n), str(calls), "1"]
    else:
        raise ValueError(tool)
    best = None
    out = ""
    for _ in range(runs):
        _, o = run(cmd)
        parts = o.split()
        if len(parts) < 2:
            continue
        res, el = parts[0], float(parts[1])
        out = res
        best = el if best is None else min(best, el)
    return (best / calls if best is not None else float("nan")), out

TOOLS = ["helix_native", "helix_vm", "helix_array", "helix_array_vec", "helix_array_mt", "helix_array_fma", "cpython", "numba", "codon", "julia", "julia_bc", "rust", "numpy"]
# XLANG_TOOLS selects a subset of columns (for re-measuring the columns
# whose binaries changed, on a machine without every toolchain installed).
TOOL_FILTER = [t for t in os.environ.get("XLANG_TOOLS", "").split(",") if t]
if TOOL_FILTER:
    TOOLS = [t for t in TOOLS if t in TOOL_FILTER]
ONLY = [k for k in os.environ.get("XLANG_ONLY", "").split(",") if k]
KERNELS = [k for k in ["dot", "matmul", "softmax"] if not ONLY or k in ONLY]
results = {}
for kernel in KERNELS:
    for n in SIZES[kernel]:
        for tool in TOOLS:
            if tool in ("helix_native", "helix_vm", "helix_array", "helix_array_vec", "helix_array_mt", "helix_array_fma"):
                us, out = helix_cell(tool, kernel, n)
            else:
                us, out = inproc_cell(tool, kernel, n)
            results[(kernel, n, tool)] = (us, out)
            print(f"{kernel:8s} n={n:<5d} {tool:12s} {us:12.3f} us/call  out={out}", flush=True)

print("\n=== matrix (us per kernel call) ===")
print(f"{'kernel':8s} {'n':>5s} " + " ".join(f"{t:>12s}" for t in TOOLS))
for kernel in KERNELS:
    for n in SIZES[kernel]:
        row = f"{kernel:8s} {n:5d} "
        for tool in TOOLS:
            row += f" {results[(kernel, n, tool)][0]:12.3f}"
        print(row)
