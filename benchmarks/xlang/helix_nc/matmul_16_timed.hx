def matmul(A, B, n):
    result = []
    r = 0
    while r < n:
        row = [0.0] * n
        c = 0
        while c < n:
            cell = 0.0
            k = 0
            while k < n:
                cell = cell + A[r][k] * B[k][c]
                k = k + 1
            row[c] = cell
            c = c + 1
        result = result + [row]
        r = r + 1
    return result

n = 16
A = []
r = 0
while r < n:
    row = [0.0] * n
    c = 0
    while c < n:
        row[c] = ((r * n + c) % 7) * 0.5
        c = c + 1
    A = A + [row]
    r = r + 1
B = []
r = 0
while r < n:
    row = [0.0] * n
    c = 0
    while c < n:
        row[c] = ((r + c) % 5) * 0.25
        c = c + 1
    B = B + [row]
    r = r + 1
k = 0
while k < 601:
    C = matmul(A, B, n)
    k = k + 1
print(C[0][0] + C[n - 1][n - 1])
