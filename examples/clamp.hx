def clamp(x, lo, hi):
    if x < lo:
        r = lo
    else:
        r = x
    if r > hi:
        r = hi
    return r + 0 * lo

x = clamp(-5, 0, 10)
print(x)
# expected: 0
