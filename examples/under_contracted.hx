# mean: a deliberately UNDER-CONTRACTED kernel.
#
# The ensures clause states only a weak property (the mean of non-negative
# data is non-negative). It is true of the correct kernel — and true of
# several wrong ones. The bug-injection harness applies three classic bugs
# to this kernel and asserts that all three slip through, which is the
# point: a contract catches exactly what it states, nothing more. Had the
# ensures clause been the definition (result * n == sum(i, 0, n, xs[i])),
# all three would be caught; see README "What weak contracts let through".

@requires(n == len(xs) and n > 0)
@requires(forall(i, 0, n, xs[i] >= 0.0))
@ensures(result >= 0.0)
def mean(xs, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + xs[i]
        i = i + 1
    return acc / n

print(mean([1.0, 5.0], 2))
# expected: 3.0
