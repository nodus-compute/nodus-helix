@requires(n >= 0)
@requires(len(A) == n and len(B) == n)
@requires(forall(r, 0, n, len(A[r]) == n and len(B[r]) == n))
@ensures(len(result) == n)
@ensures(forall(r, 0, n, forall(c, 0, n, result[r][c] == sum(k, 0, n, A[r][k] * B[k][c]))))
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

A = [[1.0, 2.0], [3.0, 4.0]]
B = [[5.0, 6.0], [7.0, 8.0]]
print(matmul(A, B, len(A)))
