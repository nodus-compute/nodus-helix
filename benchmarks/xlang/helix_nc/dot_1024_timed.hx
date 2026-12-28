def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

n = 1024
xs = [0.0] * n
ys = [0.0] * n
i = 0
while i < n:
    xs[i] = (i % 7) * 0.5
    ys[i] = (i % 5) * 0.25
    i = i + 1
k = 0
r = 0.0
while k < 10001:
    r = dot(xs, ys, n)
    k = k + 1
print(r)
