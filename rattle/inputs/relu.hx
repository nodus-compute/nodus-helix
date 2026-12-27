# Element-wise relu over signed lanes: the ensures is the AnTT relu-list spec.
@ensures(forall(i, 0, len(xs), result[i] == max(xs[i], 0)))
def relu(xs):
    kept = []
    i = 0
    while i < len(xs):
        if xs[i] < 0:
            kept = kept + [0]
        else:
            kept = kept + [xs[i]]
        i = i + 1
    return kept
