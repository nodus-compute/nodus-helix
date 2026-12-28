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

n = 1024
xs = [0.0] * n
i = 0
while i < n:
    xs[i] = ((i * 13) % 29) * 0.1 - 1.4
    i = i + 1
k = 0
while k < 1001:
    p = softmax(xs, n)
    k = k + 1
print(p[0])
