# Bounds-checked ReLU over a dense f64 array (D1 representation).
#
# The emitted Triton kernel takes the contiguous f64 buffer directly: one
# pointer plus the length n as a kernel argument.

@requires(n == len(xs) and n >= 0)
@ensures(len(result) == n)
@ensures(forall(i, 0, n, result[i] == max(old(xs)[i], 0.0)))
def relu(xs, n):
    out = zeros(n)
    i = 0
    while i < n:
        if xs[i] > 0.0:
            out[i] = xs[i]
        else:
            out[i] = 0.0
        i = i + 1
    return out
