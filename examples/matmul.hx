# Square matrix multiply on nested lists (row-major: A[r] is row r).
#
# The shape contract (requires #3) is what Rattle-style kernel contracts
# look like: element-wise, over indices and lengths. The ensures clauses
# restate the definition of matrix multiplication, so any wrong cell value
# or wrong loop bound violates them.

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
C = matmul(A, B, 2)
print(C[0][0])
print(C[0][1])
print(C[1][0])
print(C[1][1])
# expected: 19.0, 22.0, 43.0, 50.0
