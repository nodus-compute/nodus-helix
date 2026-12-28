@requires(len(xs) == n and n >= 1)
@ensures(forall(i, 0, n, result[i] > 0.0) and abs(sum(i, 0, n, result[i]) - 1.0) < 1e-9)
@ensures(forall(i, 0, n, abs(result[i] * sum(j, 0, n, exp(xs[j] - maxof(k, 0, n, xs[k]))) - exp(xs[i] - maxof(k, 0, n, xs[k]))) < 1e-12))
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
    out = zeros(n)
    i = 0
    while i < n:
        out[i] = exp(xs[i] - m) / s
        i = i + 1
    return out

xs_data = [1.0, 2.0, 3.0, 4.0]
xs = zeros(len(xs_data))
i = 0
while i < len(xs_data):
    xs[i] = xs_data[i]
    i = i + 1
print(softmax(xs, len(xs)))
