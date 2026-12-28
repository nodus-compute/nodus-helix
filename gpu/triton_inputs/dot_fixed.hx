@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

a_data = [1.0, 2.0, 3.0, 4.0]
a = zeros(len(a_data))
i = 0
while i < len(a_data):
    a[i] = a_data[i]
    i = i + 1
b_data = [5.0, 6.0, 7.0, 8.0]
b = zeros(len(b_data))
i = 0
while i < len(b_data):
    b[i] = b_data[i]
    i = i + 1
print(dot(a, b, len(a)))
