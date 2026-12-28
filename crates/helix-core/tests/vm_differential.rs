//! Differential tests: the bytecode VM must behave exactly like the
//! tree-walking evaluator — same stdout bytes, same errors, byte-identical
//! diagnostics — across a corpus covering every language feature, every
//! contract mechanism, and every example kernel.

mod common;

use helix_core::{disassemble, Backend};
use common::run_backend;

const CORPUS: &[&str] = &[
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
    // D5: the same kernels on lists stay on the scalar path (no helper).
    "def relu(xs, n):\n    out = [0.0] * n\n    i = 0\n    while i < n:\n        if xs[i] > 0.0:\n            out[i] = xs[i]\n        else:\n            out[i] = 0.0\n        i = i + 1\n    return out\n\nprint(relu([1.0, -2.0, 3.0], 3))\n",
];

#[test]
fn vm_matches_evaluator_on_corpus() {
    for (i, src) in CORPUS.iter().enumerate() {
        let interp = run_backend(src, Backend::Interp);
        let vm = run_backend(src, Backend::Vm);
        match (&interp, &vm) {
            (Ok(a), Ok(b)) => {
                assert_eq!(a, b, "corpus[{i}] outputs differ:\n{src}");
            }
            (Err(a), Err(b)) => {
                assert_eq!(a, b, "corpus[{i}] errors differ:\n{src}\ninterp: {a}\nvm: {b}");
                assert!(!a.is_empty());
            }
            (Ok(a), Err(b)) => panic!("corpus[{i}] evaluator ok ({a:?}) but VM failed:\n{b}\n{src}"),
            (Err(a), Ok(b)) => panic!("corpus[{i}] evaluator failed:\n{a}\nbut VM ok ({b:?})\n{src}"),
        }
    }
}

#[test]
fn vm_matches_evaluator_on_examples() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("examples dir")
        .filter_map(|e| {
            let p = e.unwrap().path();
            if p.extension()?.to_str()? == "hx" {
                Some(p.file_name().unwrap().to_string_lossy().to_string())
            } else {
                None
            }
        })
        .collect();
    names.sort();
    assert!(names.len() >= 6, "expected the six example kernels");
    for name in &names {
        let path = format!("{dir}/{name}");
        let src = std::fs::read_to_string(&path).unwrap();
        let interp = run_backend(&src, Backend::Interp);
        let vm = run_backend(&src, Backend::Vm);
        match (&interp, &vm) {
            (Ok(a), Ok(b)) => assert_eq!(a, b, "{name}: outputs differ"),
            (Err(a), Err(b)) => assert_eq!(a, b, "{name}: errors differ"),
            _ => panic!("{name}: one backend failed: {interp:?} vs {vm:?}"),
        }
        assert!(!interp.unwrap_or_default().trim().is_empty(), "{name}: no output");
    }
}

#[test]
fn disassembly_renders_every_opcode_shape() {
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/softmax.hx"
    ))
    .unwrap();
    let text = disassemble(&src).expect("dis");
    // Module, function, and contract chunks all appear.
    assert!(text.contains("== <module>"), "{text}");
    assert!(text.contains("== fn softmax"), "{text}");
    assert!(text.contains("== contract softmax requires #1"), "{text}");
    assert!(text.contains("== contract softmax ensures #1"), "{text}");
    assert!(text.contains("== contract softmax ensures #2"), "{text}");
    // A representative spread of opcodes with arguments and comments.
    for op in [
        "LoadName", "StoreName", "LoadLocal", "StoreLocal", "MakeList", "GetIndex",
        "Call", "Jump", "JumpIfFalsePop", "BoolCheck", "Ret", "MakeFunc",
        // Fused superinstructions (this kernel exercises all five shapes).
        "IncLocal", "OpLocal", "GetIndexLL", "SetIndexLL", "CmpLocalJump",
    ] {
        assert!(text.contains(op), "missing {op} in disassembly:\n{text}");
    }
    // Constants and slot tables render.
    assert!(text.contains("consts:"), "{text}");
    assert!(text.contains("slots:"), "{text}");
    assert!(text.contains("Str \"exp\""), "{text}");

    // The stacked-object fused index appears where an inner index reads a
    // slot while the object itself was just computed (`A[r][k]`).
    let matmul_src =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/matmul.hx"))
            .unwrap();
    let matmul_text = disassemble(&matmul_src).expect("dis matmul");
    assert!(matmul_text.contains("GetIndexSL"), "{matmul_text}");
}

/// Verification is the compiler's default: with the same-compile Z3
/// discharge plan, VERIFIED clauses lose their runtime checks. The corpus
/// must stay byte-identical with and without the plan on both backends.
#[test]
fn elision_keeps_corpus_byte_identical() {
    let parse_opt = |src: &str| -> Option<helix_core::ast::Program> {
        let tokens = helix_core::lexer::lex(src).ok()?;
        helix_core::parser::parse(tokens).ok()
    };
    let run_with = |program: &helix_core::ast::Program,
                    src: &str,
                    backend: Backend,
                    plan: &helix_core::VerifiedClauses,
                    bounds: &helix_core::BoundsElision|
     -> Result<String, String> {
        let (sink, buf) = helix_core::interp::collecting_sink();
        let result = helix_core::run_program_ast_with_plans(
            program,
            src,
            "test.hx",
            backend,
            helix_core::interp::Limits::default(),
            sink,
            plan,
            bounds,
        );
        let out = buf.borrow().join("");
        result
            .map(|_| out)
            .map_err(|e| helix_core::error::render_error_full(&e, src, "test.hx"))
    };
    let mut elided_total = 0usize;
    for (i, src) in CORPUS.iter().enumerate() {
        let Some(program) = parse_opt(src) else {
            continue;
        };
        let report = helix_check::check_program(&program, src);
        let plan = helix_check::verified_clauses(&report);
        helix_check::assert_elision_backed(&report, &plan).expect("honesty gate");
        let bounds_report = helix_check::discharge_bounds(&program, src);
        let bounds = helix_check::bounds_elision(&bounds_report);
        helix_check::assert_bounds_backed(&bounds_report, &bounds).expect("bounds honesty gate");
        elided_total += plan.len();
        for backend in [Backend::Interp, Backend::Vm] {
            let plain = run_with(
                &program,
                src,
                backend,
                &helix_core::VerifiedClauses::new(),
                &helix_core::BoundsElision::new(),
            );
            let elided = run_with(&program, src, backend, &plan, &bounds);
            assert_eq!(
                plain, elided,
                "corpus[{i}] {backend:?} differs with elision:\n{src}"
            );
        }
    }
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("examples dir")
        .filter_map(|e| {
            let p = e.unwrap().path();
            if p.extension()?.to_str()? == "hx" {
                Some(p.file_name().unwrap().to_string_lossy().to_string())
            } else {
                None
            }
        })
        .collect();
    names.sort();
    for name in &names {
        let src = std::fs::read_to_string(format!("{dir}/{name}")).unwrap();
        let program = parse_opt(&src).expect("example parses");
        let report = helix_check::check_program(&program, &src);
        let plan = helix_check::verified_clauses(&report);
        helix_check::assert_elision_backed(&report, &plan).expect("honesty gate");
        let bounds_report = helix_check::discharge_bounds(&program, &src);
        let bounds = helix_check::bounds_elision(&bounds_report);
        helix_check::assert_bounds_backed(&bounds_report, &bounds).expect("bounds honesty gate");
        elided_total += plan.len();
        for backend in [Backend::Interp, Backend::Vm] {
            let plain = run_with(
                &program,
                &src,
                backend,
                &helix_core::VerifiedClauses::new(),
                &helix_core::BoundsElision::new(),
            );
            let elided = run_with(&program, &src, backend, &plan, &bounds);
            assert_eq!(plain, elided, "{name} {backend:?} differs with elision");
        }
    }
    assert!(
        elided_total > 0,
        "corpus and examples should exercise at least one VERIFIED elision"
    );
}
