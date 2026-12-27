# The smallest integer scalar function: a contract on the result.
@requires(x < 255)
@ensures(result == x + 1)
def inc(x):
    return x + 1
