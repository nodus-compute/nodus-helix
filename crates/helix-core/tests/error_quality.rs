//! G5: error-quality audit. Every error the toolchain emits carries
//! `error[tag]: message`, a `--> file:line:col` location, a source line with
//! a caret, and a plain-English `help:` suggestion where one exists. This
//! file pins the message text for the top errors and asserts the evaluator
//! and the VM render them byte-identically.

mod common;

use common::run_backend;
use helix_core::Backend;

struct Case {
    name: &'static str,
    src: &'static str,
    header: &'static str,
    location: &'static str,
    help: &'static str,
}

const CASES: &[Case] = &[
    Case {
        name: "name typo suggests the close function",
        src: "def total(xs):\n    return xs\n\nprint(totl([1]))\n",
        header: "error[name]: unknown function 'totl'",
        location: "--> test.hx:4:7",
        help: "help: did you mean 'total'?",
    },
    Case {
        name: "undefined name",
        src: "print(missing)\n",
        header: "error[name]: name 'missing' is not defined",
        location: "--> test.hx:1:7",
        help: "help: assign it before use, or check the spelling",
    },
    Case {
        name: "unknown function",
        src: "print(foo(2))\n",
        header: "error[name]: unknown function 'foo'",
        location: "--> test.hx:1:7",
        help: "help: define it with `def` before calling it, or check the spelling",
    },
    Case {
        name: "if condition must be bool",
        src: "if 1:\n    pass\n",
        header: "error[type]: if condition must be a bool, got int",
        location: "--> test.hx:1:4",
        help: "help: Helix has no truthiness; compare explicitly, e.g. `x != 0`",
    },
    Case {
        name: "and operand must be bool",
        src: "x = 1 and 2\n",
        header: "error[type]: left operand of 'and' must be a bool, got int",
        location: "--> test.hx:1:5",
        help: "help: Helix has no truthiness; compare explicitly, e.g. `x != 0`",
    },
    Case {
        name: "index out of bounds",
        src: "xs = [1, 2]\nprint(xs[5])\n",
        header: "error[index-out-of-bounds]: list index 5 is out of bounds for length 2",
        location: "--> test.hx:2:7",
        help: "help: valid indices are 0 to len(xs) - 1",
    },
    Case {
        name: "negative index",
        src: "xs = [1, 2]\nprint(xs[-1])\n",
        header: "error[index-out-of-bounds]: list index -1 is negative; indices run from 0 to 1",
        location: "--> test.hx:2:7",
        help: "help: Helix has no negative indexing; use `xs[len(xs) - 1]`",
    },
    Case {
        name: "division by zero",
        src: "print(1 / 0)\n",
        header: "error[zero-division]: division by zero",
        location: "--> test.hx:1:7",
        help: "help: guard the divisor, e.g. `if d != 0:`",
    },
    Case {
        name: "integer overflow",
        src: "print(9223372036854775807 + 1)\n",
        header: "error[overflow]: integer overflow in '+'",
        location: "--> test.hx:1:7",
        help: "help: Helix integers are 64-bit signed; there is no arbitrary-precision promotion",
    },
    Case {
        name: "tab indentation",
        src: "def f():\n\treturn 1\n",
        header: "error[syntax]: tabs are not allowed in indentation; use spaces",
        location: "--> test.hx:2:1",
        help: "help: replace the tab with spaces (4 per block level)",
    },
    Case {
        name: "chained comparison",
        src: "print(1 < 2 < 3)\n",
        header: "error[syntax]: chained comparisons are not supported; combine with 'and' explicitly",
        location: "--> test.hx:1:13",
        help: "help: combine with `and`: `1 < 2 and 2 < 3`",
    },
    Case {
        name: "reserved name",
        src: "def len(x):\n    return x\n",
        header: "error[syntax]: 'len' is a reserved builtin or contract binder and cannot be redefined",
        location: "--> test.hx:1:5",
        help: "help: choose a different function name",
    },
    Case {
        name: "requires violation",
        src: "@requires(n > 0)\ndef f(n):\n    return n\n\nprint(f(0))\n",
        header: "error[contract-violation]: requires #1 of 'f' failed: n > 0 is false",
        location: "--> test.hx:1:11",
        help: "help: the contract is the specification: fix the body or the contract",
    },
    Case {
        name: "ensures violation",
        src: "@ensures(result > 0)\ndef f(n):\n    return 0\n\nprint(f(1))\n",
        header: "error[contract-violation]: ensures #1 of 'f' failed: result > 0 is false",
        location: "--> test.hx:1:10",
        help: "help: the contract is the specification: fix the body or the contract",
    },
    Case {
        name: "old() in requires",
        src: "@requires(old(x) > 0)\ndef f(x):\n    return x\n\nprint(f(1))\n",
        header: "error[name]: old(x) is only available in ensures clauses",
        location: "--> test.hx:1:15",
        help: "help: move old(...) to an @ensures clause",
    },
    Case {
        name: "result in requires",
        src: "@requires(result > 0)\ndef f(x):\n    return x\n\nprint(f(1))\n",
        header: "error[name]: 'result' names the return value and is only available in ensures clauses",
        location: "--> test.hx:1:11",
        help: "help: move `result` to an @ensures clause",
    },
    Case {
        name: "user function in contract",
        src: "def h(x):\n    return x\n\n@ensures(result == h(x))\ndef f(x):\n    return x\n\nprint(f(1))\n",
        header: "error[type]: user-defined functions may not be called inside contract expressions: 'h'",
        location: "--> test.hx:4:20",
        help: "help: contracts are pure expressions over the function's parameters",
    },
    Case {
        name: "recursion limit",
        src: "def r(n):\n    return r(n + 1)\n\nprint(r(0))\n",
        header: "error[recursion-limit]: recursion limit exceeded (64 nested calls) calling 'r'",
        location: "--> test.hx:2:12",
        help: "help: check the base case; the limit is 64 nested calls",
    },
    Case {
        name: "len of scalar",
        src: "print(len(3))\n",
        header: "error[type]: len() expects a list, array, or str, got int",
        location: "--> test.hx:1:7",
        help: "help: len() works on lists, arrays, and strings",
    },
    Case {
        name: "sqrt domain",
        src: "print(sqrt(-1.0))\n",
        header: "error[type]: math domain error in sqrt()",
        location: "--> test.hx:1:7",
        help: "help: sqrt() needs a non-negative argument",
    },
    Case {
        name: "exp overflow",
        src: "print(exp(1000.0))\n",
        header: "error[overflow]: math range error in exp()",
        location: "--> test.hx:1:7",
        help: "help: exp() overflows above about 709.78",
    },
    Case {
        name: "comprehension over non-list",
        src: "print([x for x in 3])\n",
        header: "error[type]: list comprehension expects a list, got int",
        location: "--> test.hx:1:7",
        help: "help: comprehensions iterate over lists; use a list literal or a list variable",
    },
    Case {
        name: "trailing comma",
        src: "xs = [1, 2,]\n",
        header: "error[syntax]: a trailing comma before ']' is not supported",
        location: "--> test.hx:1:12",
        help: "help: remove the comma after the last element",
    },
    Case {
        name: "function as value",
        src: "def f():\n    return 1\n\nx = f\n",
        header: "error[type]: function 'f' cannot be used as a value; functions are not first-class",
        location: "--> test.hx:4:5",
        help: "help: call it instead, e.g. `f(...)`; functions are not first-class",
    },
    Case {
        name: "arity mismatch",
        src: "def f(a, b):\n    return a\n\nprint(f(1))\n",
        header: "error[type]: f() takes 2 argument(s), found 1",
        location: "--> test.hx:4:7",
        help: "help: check the call's argument count",
    },
    Case {
        name: "zeros negative length",
        src: "print(zeros(-1))\n",
        header: "error[type]: zeros() length must be non-negative, got -1",
        location: "--> test.hx:1:7",
        help: "help: pass a length >= 0",
    },
    Case {
        name: "array element type",
        src: "a = zeros(2)\na[0] = \"x\"\n",
        header: "error[type]: array element must be a number, got str",
        location: "--> test.hx:2:1",
        help: "help: dense arrays hold floats; assign a number",
    },
    Case {
        name: "cannot order mixed kinds",
        src: "print(1 < \"a\")\n",
        header: "error[type]: cannot order 'int' and 'str' with '<'",
        location: "--> test.hx:1:7",
        help: "help: compare values of the same kind (numbers with numbers, strings with strings)",
    },
    Case {
        name: "unary minus on string",
        src: "print(-\"a\")\n",
        header: "error[type]: unary '-' expects a number, got str",
        location: "--> test.hx:1:7",
        help: "help: unary '-' needs an int or float",
    },
    Case {
        name: "unexpected indent at top level",
        src: "  x = 1\n",
        header: "error[syntax]: unexpected indent at top level",
        location: "--> test.hx:1:3",
        help: "help: remove the leading spaces; only blocks after ':' are indented",
    },
    Case {
        name: "return outside a function",
        src: "return 1\n",
        header: "error[syntax]: 'return' outside of a function",
        location: "--> test.hx:1:1",
        help: "help: `return` can only appear inside a `def` body",
    },
    Case {
        name: "unknown decorator",
        src: "@foo(x)\ndef f():\n    return 1\n",
        header: "error[syntax]: unknown decorator '@foo'; only @requires and @ensures are supported",
        location: "--> test.hx:1:1",
        help: "help: use @requires(...) or @ensures(...)",
    },
    Case {
        name: "duplicate parameter",
        src: "def f(a, a):\n    return a\n",
        header: "error[syntax]: duplicate parameter name 'a'",
        location: "--> test.hx:1:10",
        help: "help: rename one of the parameters",
    },
    Case {
        name: "nested def",
        src: "def f():\n    def g():\n        return 1\n    return g()\n",
        header: "error[syntax]: nested function definitions are not supported; define functions at the top level",
        location: "--> test.hx:2:5",
        help: "help: move the inner `def` to the top level",
    },
    Case {
        name: "missing colon",
        src: "def f()\n    return 1\n",
        header: "error[syntax]: expected ':', found end of line",
        location: "--> test.hx:1:8",
        help: "help: block headers (def/if/elif/else/while) end with ':'",
    },
    Case {
        name: "unterminated string",
        src: "print(\"abc)\n",
        header: "error[syntax]: unterminated string literal (newline before closing quote)",
        location: "--> test.hx:1:7",
        help: "help: close the string with a matching quote on the same line",
    },
    Case {
        name: "integer literal overflow",
        src: "print(999999999999999999999999)\n",
        header: "error[syntax]: integer literal does not fit in 64 bits",
        location: "--> test.hx:1:7",
        help: "help: Helix integers are 64-bit signed; there is no arbitrary-precision promotion",
    },
    Case {
        name: "maxof over empty range",
        src: "@ensures(result == maxof(i, 0, 0, xs[i]))\ndef f(xs):\n    return 0.0\n\nprint(f([1.0]))\n",
        header: "error[type]: maxof() over an empty range has no maximum; the surrounding requires clause must guarantee lo < hi",
        location: "--> test.hx:1:20",
        help: "help: guard with a requires clause that lo < hi",
    },
    Case {
        name: "old() of a non-parameter",
        src: "@ensures(old(zz) > 0)\ndef f(x):\n    return x\n\nprint(f(1))\n",
        header: "error[name]: old(zz) refers to 'zz', which is not a parameter of 'f'",
        location: "--> test.hx:1:14",
        help: "help: old(...) takes the name of one of the function's parameters",
    },
    Case {
        name: "contract condition must be bool",
        src: "@requires(1)\ndef f(x):\n    return x\n\nprint(f(1))\n",
        header: "error[type]: contract condition must be a bool, got int",
        location: "--> test.hx:1:11",
        help: "help: Helix has no truthiness; compare explicitly, e.g. `x != 0`",
    },
];

#[test]
fn top_errors_have_message_location_caret_and_help() {
    for case in CASES {
        let interp = run_backend(case.src, Backend::Interp).expect_err(case.name);
        let vm = run_backend(case.src, Backend::Vm).expect_err(case.name);
        assert_eq!(interp, vm, "{}: evaluator and VM render differently", case.name);
        let lines: Vec<&str> = interp.lines().collect();
        assert_eq!(lines[0], case.header, "{}: header\n{interp}", case.name);
        assert!(
            lines.iter().any(|l| l.trim() == case.location),
            "{}: missing location {:?}\n{interp}",
            case.name,
            case.location
        );
        assert!(
            lines.iter().any(|l| l.contains('^')),
            "{}: missing caret line\n{interp}",
            case.name
        );
        assert!(
            lines.iter().any(|l| *l == case.help),
            "{}: missing help {:?}\n{interp}",
            case.name,
            case.help
        );
    }
}

#[test]
fn every_swept_error_has_location_and_caret() {
    // A broader sweep: every error renders a location and a caret, and the
    // two backends agree byte-for-byte.
    let programs = [
        "x = 1 $ 2\n",
        "def f():\n    x = 1\n  return x\n",
        "1 = 2\n",
        "print(x(2))\n",
        "x = len\n",
        "print(1 // 0)\n",
        "print(1 % 0)\n",
        "print(xs[1.5])\n",
        "x = 1\nprint(x[0])\n",
        "a = zeros(2)\nprint(a[5])\n",
        "print(zeros(1.5))\n",
        "print(log(-1.0))\n",
        "print(min(1, \"a\"))\n",
        "print([x for x in [1.0] if 1])\n",
        "print([x for x in [1.0] for y in [2.0]])\n",
        "print([x if x > 0.0])\n",
        "print([1] * -1)\n",
        "print([1] * 1.5)\n",
        "x = 1\nx[0] = 2\n",
        "def f():\n    print(zzz)\n    zzz = 1\n\nf()\n",
        "print(1 + 2\n",
    ];
    for src in programs {
        let interp = run_backend(src, Backend::Interp).expect_err(src);
        let vm = run_backend(src, Backend::Vm).expect_err(src);
        assert_eq!(interp, vm, "backends differ on:\n{src}");
        assert!(interp.starts_with("error["), "{interp}");
        assert!(interp.contains("--> test.hx:"), "{interp}");
        assert!(interp.lines().any(|l| l.contains('^')), "{interp}");
    }
}
