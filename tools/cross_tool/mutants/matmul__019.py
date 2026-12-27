# Helix kernel matmul transcribed to typed Python (cross-tool runner, N4)
# mutation: row loop condition negated (result stays empty)
# class: flipped-comparison
from math import exp, log, sqrt
def matmul(A: list[list[float]], B: list[list[float]], n: int) -> list[list[float]]:
    result: list[list[float]] = []
    r: int = 0
    while (not (r < n)):
        row: list[float] = ([0.0] * n)
        c: int = 0
        while (c < n):
            cell: float = 0.0
            k: int = 0
            while (k < n):
                cell = (cell + (A[r][k] * B[k][c]))
                k = (k + 1)
            row[c] = cell
            c = (c + 1)
        result = (result + [row])
        r = (r + 1)
    return result

