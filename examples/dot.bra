# Dot product of two equal-length vectors.
#
# The ensures clause is the mathematical definition of the dot product, not
# a restatement of the loop: any implementation that computes a different
# number violates it. Runtime-checked (not statically proven) at this stage.

@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

# Driver. Inputs are chosen so every mutation the bug-injection harness
# applies changes the observable result (last terms are nonzero, etc).
print(dot([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], 4))
# expected: 1*5 + 2*6 + 3*7 + 4*8 = 70.0
