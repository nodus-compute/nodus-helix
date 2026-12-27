# Bounds-checked ReLU on a 1-D list.
#
# old(xs) is the pre-call snapshot of the argument: the ensures clause sees
# the values the caller passed in, even if the body had mutated xs.

@requires(n == len(xs) and n >= 0)
@ensures(len(result) == n)
@ensures(forall(i, 0, n, result[i] == max(old(xs)[i], 0.0)))
def relu(xs, n):
    out = [0.0] * n
    i = 0
    while i < n:
        if xs[i] < 0.0:
            out[i] = 0.0
        else:
            out[i] = xs[i]
        i = i + 1
    return out

xs = [-2.0, 3.0, -0.5, 7.0]
out = relu(xs, 4)
print(out)
# expected: [0.0, 3.0, 0.0, 7.0]
