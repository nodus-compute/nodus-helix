# Element-wise lower clamp: the ensures is the AnTT clamp-list spec.
@ensures(forall(i, 0, len(xs), result[i] == max(xs[i], cap)))
def clamp(xs, cap):
    kept = []
    i = 0
    while i < len(xs):
        if xs[i] < cap:
            kept = kept + [cap]
        else:
            kept = kept + [xs[i]]
        i = i + 1
    return kept
