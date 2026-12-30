//! The shared differential corpus: programs covering every language
//! feature, every contract mechanism, and every example kernel.

pub const CORPUS: &[&str] = &[
    // Arithmetic, precedence, division semantics.
    "print(1 + 2 * 3 - 4 // 2)\nprint(7 / 2)\nprint(-7 // 2)\nprint(-7 % 3)\nprint(2.5 * 4 + 0.5)\n",
    // Unary and comparison.
    "print(-3 + 1)\nprint(3 > 2)\nprint(3 <= 3)\nprint(2 == 2.0)\nprint(True == 1)\nprint(1 != 2)\n",
    // Booleans and short-circuit (including division guarded by `and`).
    "n = 0\nprint(n != 0 and 10 / n > 1)\nprint(True and False)\nprint(False or True)\nprint(not False)\nprint(1 > 2 implies 2 > 1)\n",
    // Strict bool errors.
    "if 1:\n    pass\n",
    "x = 1 and 2\n",
    // If/elif/else.
    "x = 7\nif x < 5:\n    print(\"low\")\nelif x == 7:\n    print(\"seven\")\nelse:\n    print(\"high\")\n",
    // While with early return.
    "def first_neg(xs):\n    i = 0\n    while i < len(xs):\n        if xs[i] < 0:\n            return xs[i]\n        i = i + 1\n    return None\n\nprint(first_neg([1, -2, 3]))\nprint(first_neg([1, 2]))\n",
    // Lists: literals, indexing, index assignment, concat, replication.
    "xs = [1, 2, 3]\nxs[0] = 10\nprint(xs)\nprint(xs + [4])\nprint([0] * 3)\nprint(len([]))\nprint([1.5])\n",
    // Bounds errors.
    "xs = [1]\nprint(xs[1])\n",
    "xs = [1]\nxs[5] = 0\n",
    // Zero division.
    "print(1 / 0)\n",
    "print(5 // (2 - 2))\n",
    // Overflow.
    "print(9223372036854775807 + 1)\n",
    // Strings.
    "print(\"ab\" + \"cd\")\nprint(len(\"abcd\"))\nprint(\"abc\"[2])\n",
    // Functions: params, returns, None default, recursion.
    "def f(a, b):\n    return a * b\n\nprint(f(6, 7))\nprint(f(6))\n",
    "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\nprint(fib(10))\n",
    // Name errors.
    "print(missing)\n",
    "def f():\n    print(zzz)\n    zzz = 1\n\nf()\n",
    // Globals read from functions; local writes.
    "g = 5\n\ndef f():\n    return g + 1\n\nprint(f())\n",
    // Builtin errors.
    "print(len(3))\n",
    "print(sqrt(-1.0))\n",
    "print(exp(1000.0))\n",
    "print(min(1, \"a\"))\n",
    // Functions not first-class; redefinition; call-before-def.
    "def f():\n    return 1\n\nx = f\n",
    "def f():\n    return 1\nf = 2\nprint(f)\n",
    "print(g(1))\n\ndef g(x):\n    return x\n",
    // Print formatting.
    "print(1.0)\nprint(1e20)\nprint(1e-5)\nprint(True)\nprint(None)\nprint([1, \"a\", 2.5])\nprint()\n",
    // Contracts: requires, ensures, old, binders, ordinals.
    "@requires(n > 0)\ndef f(n):\n    return n\n\nprint(f(0))\n",
    "@requires(n > 0)\ndef f(n):\n    return n\n\nprint(f(-1))\n",
    "@ensures(result > 0)\ndef f(n):\n    return 0\n\nprint(f(1))\n",
    "@requires(len(xs) == n)\n@requires(n >= 0)\n@ensures(result == sum(i, 0, n, xs[i]))\ndef total(xs, n):\n    acc = 0\n    i = 0\n    while i < n:\n        acc = acc + xs[i]\n        i = i + 1\n    return acc\n\nprint(total([1, 2, 3], 3))\nprint(total([1, 2], 3))\n",
    "@ensures(result == old(x) + x)\ndef f(x):\n    x = x + 1\n    return x\n\nprint(f(1))\n",
    "@ensures(result == old(x))\ndef f(x):\n    x = x + 1\n    return x\n\nprint(f(1))\n",
    "@requires(old(x) > 0)\ndef f(x):\n    return x\n\nprint(f(1))\n",
    "@ensures(old(zz) > 0)\ndef f(x):\n    return x\n\nprint(f(1))\n",
    "@requires(result > 0)\ndef f(x):\n    return x\n\nprint(f(1))\n",
    "@requires(forall(i, 0, n, xs[i] >= 0.0))\n@ensures(result == sum(i, 0, n, xs[i]))\ndef total(xs, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + xs[i]\n        i = i + 1\n    return acc\n\nprint(total([1.0, -2.0], 2))\n",
    "@ensures(result == maxof(i, 0, len(xs), xs[i]))\ndef biggest(xs):\n    best = xs[0]\n    i = 1\n    while i < len(xs):\n        if xs[i] > best:\n            best = xs[i]\n        i = i + 1\n    return best\n\nprint(biggest([3, 9, 2]))\n",
    "@ensures(result == maxof(i, 0, 0, xs[i]))\ndef f(xs):\n    return 0.0\n\nprint(f([1.0]))\n",
    // Contract: user calls forbidden.
    "def h(x):\n    return x\n\n@ensures(result == h(x))\ndef f(x):\n    return x\n\nprint(f(1))\n",
    // Contract: non-bool condition.
    "@requires(1)\ndef f(x):\n    return x\n\nprint(f(1))\n",
    // Contract with a global read.
    "k = 2.0\n@ensures(result == x * k)\ndef f(x):\n    return x\n\nprint(f(3.0))\n",
    // Multiple ensures clauses; ordinal numbering.
    "@ensures(result > 0)\n@ensures(result < 1)\ndef f(x):\n    return x\n\nprint(f(2.0))\n",
    // Deep snapshot aliasing: old() immune to in-body mutation of lists.
    "@ensures(result[0] == old(xs)[0])\ndef f(xs):\n    xs[0] = 99\n    return [1]\n\nprint(f([5]))\n",
    // Index-assignment evaluation order: RHS first.
    "xs = [1, 2]\nxs[0] = xs[5]\n",
    "xs = [1, 2]\nxs[9] = xs[0]\n",
    // Recursion limit, identically on both backends.
    "def r(n):\n    return r(n + 1)\n\nprint(r(0))\n",
    // None literal.
    "print(None)\nx = None\nprint(x == None)\n",
    // Empty program and pass/whitespace handling.
    "\n\n\n",
    "def f():\n    pass\n\nf()\nprint(\"done\")\n",
    // Comments and blank lines.
    "# header\nx = 1  # trailing\n\n# blank above\nprint(x)\n",
    // List comprehensions (stage N4; spec: docs/list-comprehensions.md).
    "xs = [1.0, 2.0, 3.0, 4.0]\nprint([x * 2.0 for x in xs])\n",
    "xs = [1.0, -2.0, 3.0, -4.0]\nprint([x for x in xs if x > 0.0])\n",
    "print([x for x in [] if x > 0.0])\n",
    "x = 99.0\nys = [x + 1.0 for x in [1.0, 2.0]]\nprint(x)\nprint(ys)\n",
    "m = [[1.0, 2.0], [3.0, 4.0]]\nprint([[y * 2.0 for y in row] for row in m])\n",
    "def make():\n    return [5.0, 6.0]\n\nprint([z + 1.0 for z in make()])\n",
    "xs = [1.0, 2.0, 3.0]\nprint([x * x for x in xs if x != 2.0])\nprint(len([x for x in xs]))\n",
    "@requires(n >= 0)\n@ensures(result == len([x for x in xs if x > 0.0]))\ndef count_pos(xs, n):\n    c = 0\n    i = 0\n    while i < n:\n        if xs[i] > 0.0:\n            c = c + 1\n        i = i + 1\n    return c\n\nprint(count_pos([1.0, -2.0, 3.0], 3))\n",
    "@requires(len(xs) == n and n >= 0)\n@ensures(len(result) == len([x for x in xs if x > 0.0]))\ndef positives(xs, n):\n    return [x for x in xs if x > 0.0]\n\nprint(len(positives([1.0, -2.0, 3.0, 0.0], 4)))\nprint(positives([1.0, -2.0, 3.0, 0.0], 4))\n",
    "@requires(len(xs) == n and n >= 0)\n@ensures(len(result) == len(xs))\ndef copy_all(xs, n):\n    return [x for x in xs]\n\nprint(copy_all([1.0, -2.0, 3.0], 3))\n",
    "@requires(len(xs) == n and n >= 0)\n@ensures(len(result) == len([x for x in xs if x > 0.0]))\ndef wrong_body(xs, n):\n    return xs\n\nprint(len(wrong_body([1.0, -2.0, 3.0], 3)))\n",
    "print([x for x in 3])\n",
    "print([x for x in [1.0] if 1])\n",
    "print([x / 0.0 for x in [1.0]])\n",
    "print([x for x in [1.0] for y in [2.0]])\n",
    "print([x if x > 0.0])\n",
    "xs = [1.0, 2.0]\nprint([xs[i] for i in [0, 5]])\n",
    // D1: dense typed arrays — construction, indexing, assignment, len, print.
    "a = zeros(4)\na[0] = 1.5\na[1] = 2\na[2] = a[0] + a[1]\nprint(len(a))\nprint(a)\nprint(a[2])\n",
    "a = zeros(0)\nprint(len(a))\nprint(a)\n",
    "a = zeros(3)\nb = a\nb[1] = 7.5\nprint(a)\nprint(a == b)\nprint(a == zeros(3))\n",
    "a = zeros(2)\na[0] = 1\na[1] = 2.5\nprint(a[0] + a[1])\nprint(a[0] * 2)\n",
    // Array errors: bounds, index type, element type, zeros arguments.
    "a = zeros(3)\nprint(a[3])\n",
    "a = zeros(3)\nprint(a[-1])\n",
    "a = zeros(3)\nprint(a[1.5])\n",
    "a = zeros(3)\na[3] = 1.0\n",
    "a = zeros(3)\na[0] = \"x\"\n",
    "a = zeros(3)\na[0] = None\n",
    "print(zeros(-1))\n",
    "print(zeros(1.5))\n",
    "print(zeros(\"a\"))\n",
    "a = zeros(2)\nprint(a + a)\n",
    "a = zeros(2)\nprint(a * 2)\n",
    "a = zeros(2)\nprint(len(a[0]))\n",
    // Arrays in contracts: requires, ensures, forall, bounds discharge.
    "@requires(len(a) == n and len(b) == n and n >= 0)\n@ensures(result == sum(i, 0, n, a[i] * b[i]))\ndef dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = zeros(4)\nys = zeros(4)\ni = 0\nwhile i < 4:\n    xs[i] = i * 1.0\n    ys[i] = 2.0\n    i = i + 1\nprint(dot(xs, ys, 4))\n",
    "@requires(len(a) == n and n >= 0)\n@ensures(forall(i, 0, n, result[i] == a[i] * 2.0))\ndef scale(a, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nxs = zeros(3)\nxs[0] = 1.0\nxs[1] = -2.0\nxs[2] = 0.5\nprint(scale(xs, 3))\n",
    "@requires(len(a) == n and n >= 0)\n@ensures(result == sum(i, 0, n, a[i]))\ndef total(a, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i]\n        i = i + 1\n    return acc\n\nxs = zeros(3)\nprint(total(xs, 3))\n",
    // Array contract violation: requires fails at the call boundary.
    "@requires(len(a) == n)\ndef f(a, n):\n    return n\n\nprint(f(zeros(2), 3))\n",
    // Array in a function with a bounds error inside (runtime check kept).
    "def get(a, i):\n    return a[i]\n\nprint(get(zeros(2), 1))\nprint(get(zeros(2), 2))\n",
    // D5: elementwise relu over arrays (native raw-buffer helper, exact).
    "@requires(len(xs) == n and n >= 0)\n@ensures(len(result) == n)\ndef relu(xs, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        if xs[i] > 0.0:\n            out[i] = xs[i]\n        else:\n            out[i] = 0.0\n        i = i + 1\n    return out\n\nxs = zeros(8)\ni = 0\nwhile i < 8:\n    xs[i] = ((i * 7) % 13) * 0.5 - 3.0\n    i = i + 1\nprint(relu(xs, 8))\nprint(relu(xs, 0))\n",
    // D5: softmax over arrays (raw-buffer max scan + exp + normalize).
    "@requires(len(xs) == n and n >= 1)\ndef softmax(xs, n):\n    m = xs[0]\n    i = 1\n    while i < n:\n        if xs[i] > m:\n            m = xs[i]\n        i = i + 1\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + exp(xs[i] - m)\n        i = i + 1\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = exp(xs[i] - m) / s\n        i = i + 1\n    return out\n\nxs = zeros(8)\ni = 0\nwhile i < 8:\n    xs[i] = ((i * 13) % 29) * 0.1 - 1.4\n    i = i + 1\nprint(softmax(xs, 8))\n",
    // D5: blocked matmul over arrays (raw-buffer 4x4 i-k-j helper).
    "@requires(n >= 0)\n@requires(len(A) == n and len(B) == n)\n@requires(forall(r, 0, n, len(A[r]) == n and len(B[r]) == n))\ndef matmul(A, B, n):\n    result = []\n    r = 0\n    while r < n:\n        row = zeros(n)\n        c = 0\n        while c < n:\n            cell = 0.0\n            k = 0\n            while k < n:\n                cell = cell + A[r][k] * B[k][c]\n                k = k + 1\n            row[c] = cell\n            c = c + 1\n        result = result + [row]\n        r = r + 1\n    return result\n\nn = 5\nA = []\nr = 0\nwhile r < n:\n    row = zeros(n)\n    c = 0\n    while c < n:\n        row[c] = ((r * n + c) % 7) * 0.5\n        c = c + 1\n    A = A + [row]\n    r = r + 1\nB = []\nr = 0\nwhile r < n:\n    row = zeros(n)\n    c = 0\n    while c < n:\n        row[c] = ((r + c) % 5) * 0.25\n        c = c + 1\n    B = B + [row]\n    r = r + 1\nprint(matmul(A, B, n))\n",
    // F3: a call with more than 8 arguments exercises the heap-args
    // fallback of the VM call path (the <= 8 path uses a stack array).
    "def sum10(a, b, c, d, e, f, g, h, i, j):\n    return a + b + c + d + e + f + g + h + i + j\n\nprint(sum10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))\n",
    // I1a: elementwise loops over arrays (exact raw-buffer helper, default
    // path, no tolerance gate): scale, add, saxpy, neg, copy, div.
    "@requires(len(a) == n and n >= 0)\ndef scale(a, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nxs = zeros(5)\ni = 0\nwhile i < 5:\n    xs[i] = i * 0.5 - 1.0\n    i = i + 1\nprint(scale(xs, 5))\nprint(scale(xs, 0))\n",
    "@requires(len(a) == n and len(b) == n and n >= 0)\ndef add(a, b, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = a[i] + b[i]\n        i = i + 1\n    return out\n\nxs = zeros(4)\nys = zeros(4)\ni = 0\nwhile i < 4:\n    xs[i] = i * 1.5\n    ys[i] = -i * 0.25\n    i = i + 1\nprint(add(xs, ys, 4))\n",
    "@requires(len(a) == n and len(b) == n and n >= 0)\ndef saxpy(a, b, s, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = a[i] * s + b[i]\n        i = i + 1\n    return out\n\nxs = zeros(4)\nys = zeros(4)\ni = 0\nwhile i < 4:\n    xs[i] = i * 1.0\n    ys[i] = 0.5\n    i = i + 1\nprint(saxpy(xs, ys, 2.0, 4))\n",
    "@requires(len(a) == n and n >= 0)\ndef neg(a, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = -a[i]\n        i = i + 1\n    return out\n\nxs = zeros(3)\nxs[0] = 1.0\nxs[1] = -0.0\nxs[2] = 2.5\nprint(neg(xs, 3))\n",
    "@requires(len(a) == n and len(b) == n and n >= 0)\ndef div(a, b, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = a[i] / b[i]\n        i = i + 1\n    return out\n\nxs = zeros(3)\nys = zeros(3)\nxs[0] = 1.0\nxs[1] = -3.0\nxs[2] = 2.0\nys[0] = 2.0\nys[1] = 4.0\nys[2] = -0.5\nprint(div(xs, ys, 3))\n",
    "@requires(len(a) == n and len(b) == n and n >= 0)\ndef div(a, b, n):\n    out = zeros(n)\n    i = 0\n    while i < n:\n        out[i] = a[i] / b[i]\n        i = i + 1\n    return out\n\nxs = zeros(3)\nys = zeros(3)\nxs[0] = 1.0\nys[0] = 2.0\nprint(div(xs, ys, 3))\n",
    // I1a/K2: the same elementwise loop over lists: the output `out` is a
    // fresh, unshared local list, so it takes the exact raw-buffer list
    // helper by default (byte-identical to the scalar loop).
    "def scale(a, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(scale([1.0, -2.0, 3.0], 3))\nprint(scale([], 0))\n",
    // K2 accept boundary: two list inputs, scalar local, fresh output.
    "def add(a, b, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] + b[i]\n        i = i + 1\n    return out\n\ndef saxpy(a, b, s, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] * s + b[i]\n        i = i + 1\n    return out\n\nprint(add([1.0, 2.5, -3.0], [0.5, -1.0, 2.0], 3))\nprint(saxpy([1.0, 2.0], [3.0, 4.0], 1.5, 2))\n",
    // K2 accept boundary: fresh local list input and fresh local output.
    "def double_all(n):\n    xs = [0.0] * n\n    i = 0\n    while i < n:\n        xs[i] = i * 0.5 - 1.0\n        i = i + 1\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = xs[i] * 2.0\n        i = i + 1\n    return out\n\nprint(double_all(4))\n",
    // K2 accept boundary: in-place on a fresh unshared local list, and a
    // partial range loop that leaves the tail untouched.
    "def dbl_inplace(n):\n    xs = [1.0] * n\n    i = 0\n    while i < n:\n        xs[i] = xs[i] * 2.0\n        i = i + 1\n    return xs\n\ndef part(a, n, m):\n    out = [7.0] * n\n    i = 0\n    while i < m:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(dbl_inplace(4))\nprint(part([1.0, 2.0, 3.0], 3, 2))\n",
    // K2 runtime bail: a list input with int elements is pre-scanned and
    // the VM runs the scalar loop (int*float coercion); NaN/inf inputs take
    // the raw-buffer path with canonicalized results.
    "def scale(a, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(scale([1, 2, 3], 3))\ninf = 1.0e308 * 10.0\nprint(scale([inf, -inf, inf - inf, 0.0], 4))\n",
    // K2 reject boundary: the output is a parameter (aliased argument).
    "def scale_into(a, n):\n    i = 0\n    while i < n:\n        a[i] = a[i] * 2.0\n        i = i + 1\n    return a\n\nprint(scale_into([1.0, 2.0], 2))\n",
    // K2 reject boundary: the fresh output list is shared by an alias.
    "def shared(a, n):\n    out = [0.0] * n\n    alias = out\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(shared([1.0, 2.0], 2))\n",
    // K2 reject boundary: the fresh output list is captured in another list.
    "def captured(a, n):\n    out = [0.0] * n\n    rows = [] + [out]\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(captured([1.0, 2.0], 2))\n",
    // K2 reject boundary: the output comes from a call, is passed to a
    // call, or aliases an argument.
    "def scale(a, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\ndef fromcall(a, n):\n    out = scale(a, n)\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\ndef cap_call(a, n):\n    out = [0.0] * n\n    tmp = scale(out, n)\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\ndef alias_arg(a, n):\n    out = a\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(fromcall([1.0, 2.0], 2))\nprint(cap_call([1.0, 2.0], 2))\nprint(alias_arg([1.0, 2.0], 2))\n",
    // K2 errors inside list elementwise loops: type error on a string
    // element (pre-scan bail to the VM's error), zero division (divisor
    // pre-scan bail), and a bounds error.
    "def scale(a, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(scale([\"a\"], 1))\n",
    "def div(a, b, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] / b[i]\n        i = i + 1\n    return out\n\nprint(div([1.0, 2.0], [1.0, 0.0], 2))\n",
    "def scale(a, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = a[i] * 2.0\n        i = i + 1\n    return out\n\nprint(scale([1.0, 2.0], 3))\n",
    // I1b: integer reductions. The discharged loop (element bounds + trip
    // bound prove |acc0| + trip * max|g| <= i64::MAX) runs the reassociated
    // integer helper; the unproved loop stays scalar; both are byte-identical
    // to the evaluator. The overflow case raises the exact error.
    "@requires(len(a) == n and len(b) == n and n >= 0 and n <= 1000000)\n@requires(forall(i, 0, n, a[i] >= 0 and a[i] <= 1000 and b[i] >= 0 and b[i] <= 1000))\ndef dot_int(a, b, n):\n    acc = 0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = [0] * 8\nys = [0] * 8\ni = 0\nwhile i < 8:\n    xs[i] = i + 1\n    ys[i] = 2\n    i = i + 1\nprint(dot_int(xs, ys, 8))\nprint(dot_int(xs, ys, 0))\n",
    "def dot_plain(a, b, n):\n    acc = 0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = [3, -4, 5]\nys = [2, 6, -1]\nprint(dot_plain(xs, ys, 3))\n",
    "def dot_plain(a, b, n):\n    acc = 0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = [4611686018427387904, 1]\nys = [4, 1]\nprint(dot_plain(xs, ys, 2))\n",
    "@requires(len(a) == n and len(b) == n and n >= 0 and n <= 10)\n@requires(forall(i, 0, n, a[i] >= 0 and a[i] <= 100000000 and b[i] >= 0 and b[i] <= 100000000))\ndef dot_int(a, b, n):\n    acc = 0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = [100000000, 1]\nys = [100000000, 1]\nprint(dot_int(xs, ys, 2))\n",
    // D5: the same kernels on lists stay on the scalar path (no helper).
    "def relu(xs, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        if xs[i] > 0.0:\n            out[i] = xs[i]\n        else:\n            out[i] = 0.0\n        i = i + 1\n    return out\n\nprint(relu([1.0, -2.0, 3.0], 3))\n",

    // N1: typed counted-loop lowering (zero-VM loops). The corpus covers
    // every shape the lowering accepts and every bail boundary: each
    // program is run evaluator-vs-VM(native) and must stay byte-identical.
    // Dot over lists without contracts: bounds hoisted once at loop entry;
    // n = 0..5 and 17 cover the skip path, the 8x unrolled main loop, and
    // the scalar epilogue (remainder 0..7).
    "def dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]\nys = [0.5] * 17\nprint(dot(xs, ys, 0))\nprint(dot(xs, ys, 1))\nprint(dot(xs, ys, 2))\nprint(dot(xs, ys, 3))\nprint(dot(xs, ys, 4))\nprint(dot(xs, ys, 5))\nprint(dot(xs, ys, 17))\n",
    // Dot over arrays, same shapes.
    "def dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nxs = zeros(17)\nys = zeros(17)\ni = 0\nwhile i < 17:\n    xs[i] = i * 0.5\n    ys[i] = 1.0 / (i + 1.0)\n    i = i + 1\nprint(dot(xs, ys, 0))\nprint(dot(xs, ys, 3))\nprint(dot(xs, ys, 8))\nprint(dot(xs, ys, 17))\n",
    // Integer scalar reduction (i64 typed path): s = s + i.
    "def tri(n):\n    s = 0\n    i = 0\n    while i < n:\n        s = s + i\n        i = i + 1\n    return s\n\nprint(tri(-3))\nprint(tri(0))\nprint(tri(1))\nprint(tri(9))\nprint(tri(100))\n",
    // Conditioned reduction (softmax max scan): ties, negatives, n = 1.
    "def maxc(a, n):\n    m = a[0]\n    i = 1\n    while i < n:\n        if a[i] > m:\n            m = a[i]\n        i = i + 1\n    return m\n\nprint(maxc([3.0, 9.0, 2.0, 7.0], 4))\nprint(maxc([-5.0, -2.0, -9.0], 3))\nprint(maxc([4.0, 4.0, 4.0], 3))\nprint(maxc([8.0], 1))\n",
    // If/else with two stores (clamp) over lists: both arms write.
    "def clamp(xs, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        x = xs[i]\n        if x < 0.0:\n            out[i] = 0.0\n        else:\n            out[i] = x\n        i = i + 1\n    return out\n\nprint(clamp([-2.0, 3.0, -0.5, 7.0, 0.0], 5))\nprint(clamp([1.0, 2.0], 0))\nprint(clamp([-1.0], 1))\n",
    // elif chain inside a typed loop.
    "def bucket(xs, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        x = xs[i]\n        if x < 0.0:\n            out[i] = -1.0\n        elif x == 0.0:\n            out[i] = 0.0\n        else:\n            out[i] = 1.0\n        i = i + 1\n    return out\n\nprint(bucket([-3.0, 0.0, 5.0, -0.1, 0.1], 5))\n",
    // `while i <= n` (Le) loop: no unrolling, scalar body.
    "def incl(a, n):\n    s = 0.0\n    i = 0\n    while i <= n:\n        s = s + a[i]\n        i = i + 1\n    return s\n\nprint(incl([1.0, 2.0, 3.0, 4.0], 3))\nprint(incl([1.0, 2.0], 0))\n",
    // Bool-valued slot in a typed loop, and `and`/`or`/`not` conditions.
    "def any_neg(a, n):\n    found = False\n    i = 0\n    while i < n:\n        if a[i] < 0.0 and not found:\n            found = True\n        i = i + 1\n    return found\n\nprint(any_neg([1.0, -2.0, 3.0], 3))\nprint(any_neg([1.0, 2.0], 2))\n",
    // Nested counted loops over rows (matmul over lists), with the r-loop
    // left generic (it allocates a row per iteration).
    "def matmul(A, B, n):\n    result = []\n    r = 0\n    while r < n:\n        row = [0.0] * n\n        c = 0\n        while c < n:\n            cell = 0.0\n            k = 0\n            while k < n:\n                cell = cell + A[r][k] * B[k][c]\n                k = k + 1\n            row[c] = cell\n            c = c + 1\n        result = result + [row]\n        r = r + 1\n    return result\n\nA = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]\nB = [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]]\nprint(matmul(A, B, 3))\nprint(matmul(A, B, 1))\n",
    // Nested counted loops over arrays (matmul over rows of arrays).
    "def matmul(A, B, n):\n    result = []\n    r = 0\n    while r < n:\n        row = zeros(n)\n        c = 0\n        while c < n:\n            cell = 0.0\n            k = 0\n            while k < n:\n                cell = cell + A[r][k] * B[k][c]\n                k = k + 1\n            row[c] = cell\n            c = c + 1\n        result = result + [row]\n        r = r + 1\n    return result\n\nn = 4\nA = []\nr = 0\nwhile r < n:\n    row = zeros(n)\n    c = 0\n    while c < n:\n        row[c] = (r * n + c) * 0.5\n        c = c + 1\n    A = A + [row]\n    r = r + 1\nB = []\nr = 0\nwhile r < n:\n    row = zeros(n)\n    c = 0\n    while c < n:\n        row[c] = (r + c) * 0.25\n        c = c + 1\n    B = B + [row]\n    r = r + 1\nprint(matmul(A, B, n))\n",
    // Math builtins in typed loops: exp / sqrt, including an overflow bail
    // that must reproduce the VM's exact "math range error in exp()".
    "def softmax(xs, n):\n    m = xs[0]\n    i = 1\n    while i < n:\n        if xs[i] > m:\n            m = xs[i]\n        i = i + 1\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + exp(xs[i] - m)\n        i = i + 1\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = exp(xs[i] - m) / s\n        i = i + 1\n    return out\n\nprint(softmax([1.0, 2.0, -1.0, 0.5], 4))\nprint(softmax([-1.4, 0.3, 1.7, 0.1, -0.6], 5))\n",
    "def roots(xs, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        out[i] = sqrt(xs[i])\n        i = i + 1\n    return out\n\nprint(roots([0.0, 4.0, 2.25], 3))\nprint(roots([1.0, -4.0], 2))\n",
    "def exps(xs, n):\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + exp(xs[i])\n        i = i + 1\n    return s\n\nprint(exps([1.0, 2.0], 2))\nprint(exps([1000.0], 1))\n",
    // N1 bail boundaries: the entry guards / per-access guards fail and the
    // VM re-runs the function with exact semantics.
    // (a) int list elements in a float loop: the float check bails.
    "def dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nprint(dot([1, 2, 3], [4, 5, 6], 3))\n",
    // (b) int accumulator in a float loop: the double guard bails.
    "def total(a, n):\n    acc = 0\n    i = 0\n    while i < n:\n        acc = acc + a[i]\n        i = i + 1\n    return acc\n\nprint(total([1.0, 2.5, 3.0], 3))\nprint(total([1, 2, 3], 3))\n",
    // (c) float induction variable: the int guard bails.
    "def upto(n):\n    s = 0.0\n    i = 0.0\n    while i < n:\n        s = s + i\n        i = i + 1\n    return s\n\nprint(upto(4))\nprint(upto(2.5))\n",
    // (d) division by zero inside a typed loop: bail at the exact iteration.
    "def inv(a, n):\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + 1.0 / a[i]\n        i = i + 1\n    return s\n\nprint(inv([2.0, 4.0], 2))\nprint(inv([2.0, 0.0], 2))\n",
    // (e) bounds error: n past the end of the container.
    "def dot(a, b, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i] * b[i]\n        i = i + 1\n    return acc\n\nprint(dot([1.0, 2.0], [1.0, 1.0], 3))\n",
    // (f) integer overflow inside a typed loop: the overflow guard bails
    // and the VM's arbitrary-precision ints give the exact big value.
    "def grow(n):\n    s = 0\n    i = 0\n    while i < n:\n        s = s + 4611686018427387904\n        i = i + 1\n    return s\n\nprint(grow(0))\nprint(grow(1))\nprint(grow(2))\nprint(grow(5))\n",
    // (g) negative induction start / loop that runs zero times.
    "def from(a, n, start):\n    acc = 0.0\n    i = start\n    while i < n:\n        acc = acc + a[i]\n        i = i + 1\n    return acc\n\nprint(from([1.0, 2.0, 3.0], 3, 1))\nprint(from([1.0, 2.0, 3.0], 3, 3))\nprint(from([1.0, 2.0, 3.0], 3, 9))\nprint(from([1.0, 2.0, 3.0], 3, 0))\n",
    // (h) non-float element in a nested rows loop (bails to the VM).
    "def rows_sum(A, n, r):\n    s = 0.0\n    i = 0\n    while i < n:\n        s = s + A[r][i]\n        i = i + 1\n    return s\n\nprint(rows_sum([[1.0, 2.0], [3.0, 4.0]], 2, 1))\nprint(rows_sum([[1, 2], [3, 4]], 2, 0))\n",
    // (i) NaN and infinity flow through a typed loop with canonicalized
    // results (bit-identical to the VM's canonicalization).
    "def total(a, n):\n    acc = 0.0\n    i = 0\n    while i < n:\n        acc = acc + a[i]\n        i = i + 1\n    return acc\n\ninf = 1.0e308 * 10.0\nnan = inf - inf\nprint(total([1.0, inf], 2))\nprint(total([1.0, nan, 2.0], 3))\nprint(total([nan, -inf, 0.0], 3))\n",
    // (j) `and`/`or` short-circuit whose right side would bail (div by zero)
    // stays exact: the bail re-runs the function in the VM.
    "def guarded(a, n):\n    s = 0.0\n    i = 0\n    while i < n:\n        if a[i] != 0.0 and 1.0 / a[i] > 0.5:\n            s = s + 1.0\n        i = i + 1\n    return s\n\nprint(guarded([2.0, 0.0, 0.5, 4.0], 4))\n",
    // (k) a loop that is NOT lowered: the induction variable is written
    // inside the body, and the body allocates a list.
    "def step2(n):\n    s = 0\n    i = 0\n    while i < n:\n        if i < 4:\n            i = i + 2\n        else:\n            i = i + 1\n        s = s + i\n    return s\n\nprint(step2(10))\n",
    // (l) comparisons and equality on doubles inside a typed loop
    // (including NaN: all comparisons false, != true).
    "def count_eq(a, n, x):\n    c = 0\n    i = 0\n    while i < n:\n        if a[i] == x:\n            c = c + 1\n        i = i + 1\n    return c\n\nnan = 1.0e308 * 10.0 - 1.0e308 * 10.0\nprint(count_eq([1.0, 2.0, 1.0, nan], 4, 1.0))\nprint(count_eq([nan, nan], 2, nan))\n",
];
