"""Hand-written reference Triton kernels (fp64) for the E2 throughput
benchmark: dot, softmax, matmul. Idiomatic Triton, same fp64 constraint as
the emitted kernels (Triton 3.3's tl.dot rejects fp64, so matmul uses the
broadcast multiply + sum). Used only by gpu/throughput_bench.py."""
import triton
import triton.language as tl


@triton.jit
def ref_dot_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    partial = tl.sum(a * b, axis=0)
    tl.atomic_add(out_ptr, partial)


@triton.jit
def ref_softmax_stats_kernel(x_ptr, m_ptr, s_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=-float("inf"))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(tl.where(mask, e, 0.0), axis=0)
    tl.store(m_ptr + pid, m)
    tl.store(s_ptr + pid, s)


@triton.jit
def ref_softmax_reduce_kernel(m_ptr, s_ptr, ms_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = tl.full((), -float("inf"), tl.float64)
    s = tl.full((), 0.0, tl.float64)
    for start in range(0, n, BLOCK):
        idx = start + offs
        mask = idx < n
        mb = tl.load(m_ptr + idx, mask=mask, other=-float("inf"))
        sb = tl.load(s_ptr + idx, mask=mask, other=0.0)
        bm = tl.max(mb, axis=0)
        nm = tl.maximum(m, bm)
        s = s * tl.exp(m - nm) + tl.sum(tl.where(mask, sb * tl.exp(mb - nm), 0.0), axis=0)
        m = nm
    tl.store(ms_ptr, m)
    tl.store(ms_ptr + 1, s)


@triton.jit
def ref_softmax_norm_kernel(x_ptr, out_ptr, ms_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    m = tl.load(ms_ptr)
    s = tl.load(ms_ptr + 1)
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.exp(x - m) / s
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def ref_matmul_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    for k0 in range(0, n, BLOCK_K):
        k = k0 + offs_k
        a = tl.load(a_ptr + offs_m[:, None] * n + k[None, :], mask=(offs_m[:, None] < n) & (k[None, :] < n), other=0.0)
        b = tl.load(b_ptr + k[:, None] * n + offs_n[None, :], mask=(k[:, None] < n) & (offs_n[None, :] < n), other=0.0)
        acc += tl.sum(a[:, :, None] * b[None, :, :], axis=1)
    tl.store(c_ptr + offs_m[:, None] * n + offs_n[None, :], acc, mask=(offs_m[:, None] < n) & (offs_n[None, :] < n))
