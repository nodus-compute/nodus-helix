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

xs_data = [-2.0, 3.0, -0.5, 7.0]
xs = zeros(len(xs_data))
i = 0
while i < len(xs_data):
    xs[i] = xs_data[i]
    i = i + 1
print(relu(xs, len(xs)))
