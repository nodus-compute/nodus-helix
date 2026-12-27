//! Evaluator and contract tests, plus the language corpus.

mod common;

use braid_core::Backend;
use common::run_backend;

#[test]
fn arithmetic_and_precedence() {
    let src = r#"
print(1 + 2 * 3)
print((1 + 2) * 3)
print(7 / 2)
print(7 // 2)
print(-7 // 2)
print(7 % 3)
print(-7 % 3)
print(2.5 * 4)
print(1 + 0.5)
"#;
    let expect = "7\n9\n3.5\n3\n-4\n1\n2\n10.0\n1.5\n";
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), expect);
}

#[test]
fn booleans_and_conditions() {
    let src = r#"
x = 5
if x > 3 and x < 10:
    print("mid")
if x < 3 or x > 4:
    print("outer")
if not (x == 5):
    print("no")
else:
    print("yes")
if x == 1:
    print("one")
elif x == 5:
    print("five")
else:
    print("other")
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "mid\nouter\nyes\nfive\n");
}

#[test]
fn strict_bool_conditions_reject_non_bools() {
    let src = "if 1:\n    print(1)\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("if condition must be a bool"), "{err}");
}

#[test]
fn while_loops_and_accumulation() {
    let src = r#"
i = 0
total = 0
while i < 5:
    total = total + i
    i = i + 1
print(total)
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "10\n");
}

#[test]
fn functions_params_and_returns() {
    let src = r#"
def add(a, b):
    return a + b

def no_return(x):
    x = x + 1

def early(n):
    if n > 0:
        return "pos"
    return "nonpos"

print(add(2, 3))
print(no_return(1))
print(early(1))
print(early(-1))
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "5\nNone\npos\nnonpos\n");
}

#[test]
fn scoping_locals_globals_and_shadowing() {
    let src = r#"
g = 10

def f():
    g = 99
    return g

def h():
    return g

print(f())
print(h())
print(g)
"#;
    // Assignment inside a function is local; global reads see the module value.
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "99\n10\n10\n");
}

#[test]
fn read_before_assignment_is_a_name_error() {
    let src = "def f():\n    print(y)\n    y = 1\n\nf()\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("name 'y' is not defined"), "{err}");
}

#[test]
fn lists_and_index_assignment() {
    let src = r#"
xs = [1, 2, 3]
xs[1] = 20
print(xs)
print(len(xs))
ys = [0.0] * 3
ys[2] = 2.5
print(ys)
zs = xs + ys
print(len(zs))
print(xs[0] + ys[2])
"#;
    assert_eq!(
        run_backend(src, Backend::Interp).unwrap(),
        "[1, 20, 3]\n3\n[0.0, 0.0, 2.5]\n6\n3.5\n"
    );
}

#[test]
fn index_bounds_are_runtime_checked() {
    let src = "xs = [1, 2]\nprint(xs[2])\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("index-out-of-bounds"), "{err}");
    assert!(err.contains("out of bounds for length 2"), "{err}");
    let src = "xs = [1, 2]\nxs[-1] = 0\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("index-out-of-bounds"), "{err}");
}

#[test]
fn division_by_zero_is_runtime_checked() {
    let err = run_backend("print(1 / 0)\n", Backend::Interp).unwrap_err();
    assert!(err.contains("zero-division"), "{err}");
    let err = run_backend("print(1 // 0)\n", Backend::Interp).unwrap_err();
    assert!(err.contains("zero-division"), "{err}");
}

#[test]
fn integer_overflow_is_runtime_checked() {
    let src = "big = 9223372036854775807\nprint(big + 1)\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("overflow"), "{err}");
}

#[test]
fn print_formats_python_style() {
    let src = r#"
print(1.0)
print(0.5)
print(True)
print(False)
print(None)
print("text")
print([1, 2.0, "a", True])
print()
print("a", "b", 3)
"#;
    assert_eq!(
        run_backend(src, Backend::Interp).unwrap(),
        "1.0\n0.5\nTrue\nFalse\nNone\ntext\n[1, 2.0, 'a', True]\n\na b 3\n"
    );
}

#[test]
fn builtins_math() {
    let src = r#"
print(exp(0.0))
print(abs(-3))
print(abs(-3.5))
print(min(2, 3))
print(max(2, 3))
print(min(2.0, 3))
print(sqrt(9.0))
print(log(exp(1.0)))
"#;
    assert_eq!(
        run_backend(src, Backend::Interp).unwrap(),
        "1.0\n3\n3.5\n2\n3\n2.0\n3.0\n1.0\n"
    );
}

#[test]
fn math_domain_and_range_errors() {
    let err = run_backend("print(sqrt(-1.0))\n", Backend::Interp).unwrap_err();
    assert!(err.contains("math domain error"), "{err}");
    let err = run_backend("print(exp(1000.0))\n", Backend::Interp).unwrap_err();
    assert!(err.contains("math range error"), "{err}");
}

#[test]
fn functions_are_not_values() {
    let src = "def f():\n    return 1\n\nx = f\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("cannot be used as a value"), "{err}");
}

#[test]
fn call_before_def_is_a_name_error_like_python() {
    let src = "print(g(1))\n\ndef g(x):\n    return x\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("unknown function 'g'"), "{err}");
}

#[test]
fn strings_concatenate_and_index() {
    let src = r#"
s = "kernel" + " " + "braid"
print(s)
print(len(s))
print(s[0])
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "kernel braid\n12\nk\n");
}

// ---------------------------------------------------------------------------
// Contracts
// ---------------------------------------------------------------------------

#[test]
fn requires_failure_names_function_clause_and_expression() {
    let src = r#"
@requires(n >= 0)
@requires(len(xs) == n)
def total(xs, n):
    i = 0
    acc = 0
    while i < n:
        acc = acc + xs[i]
        i = i + 1
    return acc

print(total([1, 2], 3))
"#;
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("contract-violation"), "{err}");
    assert!(err.contains("requires #2 of 'total'"), "{err}");
    assert!(err.contains("len(xs) == n is false"), "{err}");
}

#[test]
fn ensures_failure_includes_result() {
    let src = r#"
@ensures(result >= 0.0)
def neg(x):
    return x

print(neg(-1.0))
"#;
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("ensures #1 of 'neg'"), "{err}");
    assert!(err.contains("result >= 0.0 is false"), "{err}");
}

#[test]
fn old_gives_pre_state_even_after_mutation() {
    let src = r#"
@ensures(result == old(x) * 10)
def twist(x):
    x = x * 10
    return x

print(twist(2))
"#;
    // old(x) = 2; the body rebinds x = 20 and returns it. The clause reads
    // the PRE-state x only through old(), so 20 == 2 * 10 holds.
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "20\n");

    let src2 = r#"
@ensures(result == old(x))
def bad(x):
    x = x + 1
    return x

print(bad(1))
"#;
    let err = run_backend(src2, Backend::Interp).unwrap_err();
    assert!(err.contains("contract-violation"), "{err}");
}

#[test]
fn old_in_requires_is_rejected() {
    let src = r#"
@requires(old(x) > 0)
def f(x):
    return x

print(f(1))
"#;
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("old(x) is only available in ensures clauses"), "{err}");
}

#[test]
fn old_of_non_parameter_is_rejected() {
    let src = r#"
@ensures(old(zzz) > 0)
def f(x):
    return x

print(f(1))
"#;
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("not a parameter"), "{err}");
}

#[test]
fn result_in_requires_is_rejected() {
    let src = r#"
@requires(result > 0)
def f(x):
    return x

print(f(1))
"#;
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("'result' names the return value"), "{err}");
}

#[test]
fn unverified_functions_run_without_contracts() {
    let src = r#"
def free(x):
    return x * 2

print(free(21))
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "42\n");
}

#[test]
fn contract_binder_forms() {
    let src = r#"
@requires(forall(i, 0, len(xs), xs[i] >= 0.0))
@ensures(result == sum(i, 0, len(xs), xs[i]) / len(xs))
def mean(xs):
    acc = 0.0
    i = 0
    while i < len(xs):
        acc = acc + xs[i]
        i = i + 1
    return acc / len(xs)

print(mean([2.0, 4.0, 6.0]))
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "4.0\n");

    // Negative entry violates the forall precondition.
    let src2 = src.replace("[2.0, 4.0, 6.0]", "[2.0, -4.0, 6.0]");
    let err = run_backend(&src2, Backend::Interp).unwrap_err();
    assert!(err.contains("requires #1 of 'mean'"), "{err}");
}

#[test]
fn forall_is_vacuously_true_on_empty_range() {
    let src = r#"
@ensures(forall(i, 0, 0, False))
@ensures(result == 0)
def f(n):
    return n

print(f(0))
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "0\n");
}

#[test]
fn maxof_empty_range_is_an_error() {
    let src = r#"
@ensures(result == maxof(i, 0, 0, xs[i]))
def f(xs):
    return 1.0

print(f([1.0]))
"#;
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("maxof() over an empty range"), "{err}");
}

#[test]
fn user_functions_cannot_be_called_in_contracts() {
    let src = r#"
def helper(x):
    return x + 1

@ensures(result == helper(x))
def f(x):
    return x

print(f(1))
"#;
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("may not be called inside contract expressions"), "{err}");
}

#[test]
fn contract_condition_must_be_bool() {
    let src = r#"
@requires(1 + 1)
def f(x):
    return x

print(f(1))
"#;
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("contract condition must be a bool"), "{err}");
}

#[test]
fn ensures_checked_at_every_return_point() {
    let src = r#"
@ensures(result >= 0.0)
def sign(x):
    if x > 0.0:
        return x
    return 0.0 - x

print(sign(3.0))
print(sign(-3.0))
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "3.0\n3.0\n");

    let bad = src.replace("return x\n    return 0.0 - x", "return 0.0 - x\n    return x");
    // sign(3.0) now returns -3.0 from the first return → violation
    let err = run_backend(&bad, Backend::Interp).unwrap_err();
    assert!(err.contains("ensures #1 of 'sign'"), "{err}");
}

#[test]
fn deep_snapshot_for_list_params_in_old() {
    let src = r#"
@ensures(len(result) == len(old(xs)))
def mutate(xs):
    xs[0] = 999
    return xs

print(mutate([1, 2, 3]))
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "[999, 2, 3]\n");
}

#[test]
fn error_spans_point_at_source() {
    let src = "def f():\n    return 1 / 0\n\nprint(f())\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("test.bra:2:"), "{err}");
    assert!(err.contains("1 / 0"), "{err}");
}

#[test]
fn recursion_limit_is_enforced() {
    let src = "def r(n):\n    return r(n + 1)\n\nprint(r(0))\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("recursion limit"), "{err}");
}

#[test]
fn step_budget_stops_infinite_loops() {
    let src = "while True:\n    pass\n";
    let err = run_backend(src, Backend::Interp).unwrap_err();
    assert!(err.contains("step budget"), "{err}");
}

#[test]
fn language_corpus_smoke() {
    // A grab-bag program exercising the whole documented subset.
    let src = r#"
# a tiny saxpy over lists
def saxpy(a, b, alpha):
    n = len(a)
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = alpha * a[i] + b[i]
        i = i + 1
    return out

@requires(len(xs) > 0)
@ensures(result >= 0 and result < len(xs) and xs[result] == maxof(i, 0, len(xs), xs[i]))
def argmax(xs):
    best = 0
    i = 1
    while i < len(xs):
        if xs[i] > xs[best]:
            best = i
        i = i + 1
    return best

def fib(n):
    if n < 2:
        return n
    a = 0
    b = 1
    k = 2
    while k <= n:
        t = a + b
        a = b
        b = t
        k = k + 1
    return b

print(saxpy([1.0, 2.0], [10.0, 20.0], 2.0))
print(argmax([3, 9, 2]))
print(fib(10))
"#;
    assert_eq!(run_backend(src, Backend::Interp).unwrap(), "[12.0, 24.0]\n1\n55\n");
}
