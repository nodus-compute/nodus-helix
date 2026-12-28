#!/usr/bin/env python3
"""E2: GPU throughput benchmark on the A6000 box.

Compares, for the same fp64 inputs on the same GPU:
  * emitted   — the Triton kernels emitted by `helix emit --triton`
                (gpu/emitted/*.py), launched with the emitted driver's
                launch configuration;
  * reference — hand-written idiomatic Triton kernels (gpu/reference_triton.py);
  * pytorch   — PyTorch eager (torch.dot / torch.softmax / torch.matmul).

Sizes: dot n = 1M, 4M, 16M elements; matmul n = 512, 1024, 2048;
softmax n = 1M, 4M, 16M elements. Wall time via CUDA events (median of
`iters` runs after warmup), plus achieved GFLOP/s. GPU clocks are printed
before and after. Outputs are checked against PyTorch (max relative error)
so a wrong kernel cannot look fast.
"""
import importlib.util
import os
import subprocess
import sys
import time

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))


def load_emitted(name):
    path = os.path.join(HERE, "emitted", f"{name}_triton.py")
    spec = importlib.util.spec_from_file_location(f"emitted_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clocks():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.mem,power.draw,temperature.gpu",
             "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
        ).stdout.decode().strip()
        return out
    except Exception as e:  # pragma: no cover
        return f"nvidia-smi unavailable: {e}"


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def max_rel(got, ref):
    got = got.double()
    ref = ref.double()
    denom = torch.maximum(torch.maximum(got.abs(), ref.abs()), torch.tensor(1e-300, dtype=torch.float64, device=got.device))
    return float(((got - ref).abs() / denom).max().item())


def main():
    if not torch.cuda.is_available():
        print("throughput bench: no CUDA device visible", file=sys.stderr)
        return 2
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch {torch.__version__} | triton {triton.__version__} | cuda {torch.version.cuda}")
    print(f"clocks before: {clocks()}")
    torch.manual_seed(20261228)

    emitted = {k: load_emitted(k) for k in ["dot", "softmax", "matmul"]}
    import reference_triton as ref

    rows = []
    for n in [1 << 20, 4 << 20, 16 << 20]:
        a = torch.randn(n, dtype=torch.float64, device="cuda")
        b = torch.randn(n, dtype=torch.float64, device="cuda")
        out = torch.zeros(1, dtype=torch.float64, device="cuda")
        grid = (triton.cdiv(n, 1024),)
        emitted_dot = lambda: emitted["dot"].dot_kernel[grid](a, b, out, n, BLOCK=1024, num_warps=4)
        ref_dot = lambda: ref.ref_dot_kernel[grid](a, b, out, n, BLOCK=1024, num_warps=4)
        torch_dot = lambda: torch.dot(a, b)
        emitted_dot()
        got = out.clone()
        out.zero_()
        ref_dot()
        got_ref = out.clone()
        want = torch_dot()
        e1, e2 = max_rel(got, want), max_rel(got_ref, want)
        t_em = bench(emitted_dot)
        t_rf = bench(ref_dot)
        t_pt = bench(torch_dot)
        rows.append(("dot", n, t_em, t_rf, t_pt, 2 * n, e1, e2))

    for n in [1 << 20, 4 << 20, 16 << 20]:
        x = torch.randn(n, dtype=torch.float64, device="cuda")
        out = torch.empty_like(x)
        block = 1024
        nblocks = triton.cdiv(n, block)
        m_buf = torch.empty(nblocks, dtype=torch.float64, device="cuda")
        s_buf = torch.empty(nblocks, dtype=torch.float64, device="cuda")
        ms = torch.empty(2, dtype=torch.float64, device="cuda")

        def emitted_softmax():
            emitted["softmax"].softmax_stats_kernel[(nblocks,)](x, m_buf, s_buf, n, BLOCK=block, num_warps=4)
            emitted["softmax"].softmax_reduce_kernel[(1,)](m_buf, s_buf, ms, nblocks, BLOCK=block, num_warps=4)
            emitted["softmax"].softmax_norm_kernel[(nblocks,)](x, out, ms, n, BLOCK=block, num_warps=4)

        def ref_softmax():
            ref.ref_softmax_stats_kernel[(nblocks,)](x, m_buf, s_buf, n, BLOCK=block, num_warps=4)
            ref.ref_softmax_reduce_kernel[(1,)](m_buf, s_buf, ms, nblocks, BLOCK=block, num_warps=4)
            ref.ref_softmax_norm_kernel[(nblocks,)](x, out, ms, n, BLOCK=block, num_warps=4)

        torch_softmax = lambda: torch.softmax(x, dim=0)
        emitted_softmax()
        got = out.clone()
        ref_softmax()
        got_ref = out.clone()
        want = torch_softmax()
        e1, e2 = max_rel(got, want), max_rel(got_ref, want)
        t_em = bench(emitted_softmax)
        t_rf = bench(ref_softmax)
        t_pt = bench(torch_softmax)
        rows.append(("softmax", n, t_em, t_rf, t_pt, 5 * n, e1, e2))

    for n in [512, 1024, 2048]:
        a2 = torch.randn((n, n), dtype=torch.float64, device="cuda")
        b2 = torch.randn((n, n), dtype=torch.float64, device="cuda")
        a = a2.reshape(-1).contiguous()
        b = b2.reshape(-1).contiguous()
        c = torch.empty((n, n), dtype=torch.float64, device="cuda")
        grid = (triton.cdiv(n, 32), triton.cdiv(n, 32))
        emitted_mm = lambda: emitted["matmul"].matmul_kernel[grid](a, b, c, n, BLOCK_M=32, BLOCK_N=32, BLOCK_K=16, num_warps=4)
        ref_mm = lambda: ref.ref_matmul_kernel[grid](a, b, c, n, BLOCK_M=32, BLOCK_N=32, BLOCK_K=16, num_warps=4)
        torch_mm = lambda: torch.matmul(a2, b2)
        emitted_mm()
        got = c.clone()
        ref_mm()
        got_ref = c.clone()
        want = torch_mm()
        e1, e2 = max_rel(got, want), max_rel(got_ref, want)
        t_em = bench(emitted_mm)
        t_rf = bench(ref_mm)
        t_pt = bench(torch_mm)
        rows.append(("matmul", n, t_em, t_rf, t_pt, 2 * n * n * n, e1, e2))

    print(f"{'kernel':8s} {'n':>10s} {'emitted ms':>11s} {'ref triton ms':>14s} {'pytorch ms':>11s} {'emitted/ref':>11s} {'emitted/pt':>10s} {'emitted GFLOP/s':>15s} {'rel err em':>11s} {'rel err ref':>11s}")
    for kernel, n, t_em, t_rf, t_pt, flops, e1, e2 in rows:
        gflops = flops / (t_em * 1e-3) / 1e9
        print(f"{kernel:8s} {n:10d} {t_em:11.4f} {t_rf:14.4f} {t_pt:11.4f} {t_em / t_rf:10.2f}x {t_em / t_pt:9.2f}x {gflops:15.1f} {e1:11.2e} {e2:11.2e}", flush=True)
    print(f"clocks after: {clocks()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
