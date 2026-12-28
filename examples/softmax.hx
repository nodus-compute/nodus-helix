# Numerically stable softmax over a 1-D list.
#
# Subtracting the maximum keeps every exponent argument <= 0, so exp cannot
# overflow for any finite input; that is a design property, not a contract.
# The second ensures clause is the definitional postcondition: for each i,
# result[i] * sum_j exp(xs[j] - max(xs)) equals exp(xs[i] - max(xs)) within
# floating-point tolerance. It is what catches a wrong maximum, a wrong
# denominator, or swapped operands — properties like "sums to 1" cannot.

@requires(len(xs) == n and n >= 1)
@ensures(forall(i, 0, n, result[i] > 0.0) and abs(sum(i, 0, n, result[i]) - 1.0) < 1e-9)
@ensures(forall(
    i,
    0,
    n,
    abs(result[i] * sum(j, 0, n, exp(xs[j] - maxof(k, 0, n, xs[k])))
        - exp(xs[i] - maxof(k, 0, n, xs[k])))
        < 1e-12
))
def softmax(xs, n):
    m = xs[0]
    i = 1
    while i < n:
        if xs[i] > m:
            m = xs[i]
        i = i + 1
    s = 0.0
    i = 0
    while i < n:
        s = s + exp(xs[i] - m)
        i = i + 1
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = exp(xs[i] - m) / s
        i = i + 1
    return out

xs = [1.0, 2.0, 3.0, 4.0]
p = softmax(xs, 4)
i = 0
while i < 4:
    print(p[i])
    i = i + 1
# expected (6 decimal places): 0.0871, 0.2368, 0.6439... in full precision
# p = exp(x-m)/s with m=4: exp(-3), exp(-2), exp(-1), exp(0)
# s = 0.049787068 + 0.135335283 + 0.367879441 + 1.0 = 1.553001792
