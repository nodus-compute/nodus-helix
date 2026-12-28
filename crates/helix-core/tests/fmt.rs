//! G2 acceptance tests: `helix fmt` is deterministic, idempotent, and never
//! changes what a program does.

mod common;

use common::corpus::CORPUS;
use common::run_backend;
use helix_core::fmt::{format_source, LINE_WIDTH};
use helix_core::Backend;

fn fmt(src: &str) -> String {
    format_source(src).unwrap_or_else(|e| panic!("format failed: {e:?}\n{src}"))
}

fn assert_idempotent(src: &str) {
    let once = fmt(src);
    let twice = fmt(&once);
    assert_eq!(once, twice, "formatting is not idempotent for:\n{src}");
}

fn assert_same_behavior(src: &str, what: &str) {
    let formatted = fmt(src);
    assert_idempotent(src);
    for backend in [Backend::Interp, Backend::Vm] {
        let a = run_backend(src, backend);
        let b = run_backend(&formatted, backend);
        assert_eq!(a, b, "{what} {backend:?} behavior changed by formatting:\n{src}\n---\n{formatted}");
    }
}

#[test]
fn formatting_preserves_corpus_behavior() {
    let mut formatted_count = 0usize;
    for (i, src) in CORPUS.iter().enumerate() {
        match format_source(src) {
            Ok(formatted) => {
                formatted_count += 1;
                assert_eq!(fmt(&formatted), formatted, "corpus[{i}] not idempotent:\n{src}");
                for backend in [Backend::Interp, Backend::Vm] {
                    let a = run_backend(src, backend);
                    let b = run_backend(&formatted, backend);
                    assert_eq!(
                        a, b,
                        "corpus[{i}] {backend:?} behavior changed by formatting:\n{src}\n---\n{formatted}"
                    );
                }
            }
            Err(_) => {
                // The formatter refuses only programs that do not parse.
                let tokens = helix_core::lexer::lex(src);
                let parses = tokens
                    .ok()
                    .and_then(|t| helix_core::parser::parse(t).ok())
                    .is_some();
                assert!(!parses, "corpus[{i}] parses but fmt refused it:\n{src}");
            }
        }
    }
    assert!(formatted_count > 80, "expected most of the corpus to format ({formatted_count})");
}

#[test]
fn formatting_preserves_examples_behavior() {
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
    assert!(names.len() >= 6);
    for name in &names {
        let src = std::fs::read_to_string(format!("{dir}/{name}")).unwrap();
        assert_same_behavior(&src, name);
    }
}

#[test]
fn canonical_spacing_and_indentation() {
    let src = "def f(a,b):\n  x=a+b*2\n  if x>0:\n      return -x\n  return  a - 1\n\nprint(f(1,2))\n";
    let expected = "def f(a, b):\n    x = a + b * 2\n    if x > 0:\n        return -x\n    return a - 1\n\nprint(f(1, 2))\n";
    assert_eq!(fmt(src), expected);
    assert_idempotent(src);

    // Calls, indexing, list literals, comprehensions, unary minus, `not`.
    let src = "xs=[1.0,-2.0,3.0]\nprint( len( xs ) )\nprint(xs[ 0 ])\nprint([x*2.0 for x in xs if x>0.0])\nprint(not False)\nprint(xs + [ 4.0 ])\n";
    let expected = "xs = [1.0, -2.0, 3.0]\nprint(len(xs))\nprint(xs[0])\nprint([x * 2.0 for x in xs if x > 0.0])\nprint(not False)\nprint(xs + [4.0])\n";
    assert_eq!(fmt(src), expected);
}

#[test]
fn contract_clauses_sit_directly_above_their_def() {
    let src = "@requires(n > 0)\n\n\n@ensures(result > 0)\n\n# note\ndef f(n):\n    return n\n\n\nprint(f(1))\n";
    let expected = "@requires(n > 0)\n@ensures(result > 0)\n# note\ndef f(n):\n    return n\n\nprint(f(1))\n";
    assert_eq!(fmt(src), expected);
    assert_idempotent(src);
}

#[test]
fn comments_and_blank_lines_are_preserved() {
    let src = "# header\n\n\nx = 1   # trailing\n\n# between\nprint(x)\n";
    let expected = "# header\n\nx = 1  # trailing\n\n# between\nprint(x)\n";
    assert_eq!(fmt(src), expected);
    assert_idempotent(src);

    // A comment inside a bracket continuation is kept, moved above the line.
    let src = "xs = [\n    1.0,  # first\n    2.0\n]\nprint(xs)\n";
    let out = fmt(src);
    assert!(out.contains("# first"), "{out}");
    assert!(out.contains("xs = [1.0, 2.0]"), "{out}");
    assert_idempotent(src);
}

#[test]
fn strings_keep_their_text() {
    let src = "print('abc')\nprint(\"a'b\")\nprint('a\"b')\n";
    let expected = "print(\"abc\")\nprint(\"a'b\")\nprint('a\"b')\n";
    assert_eq!(fmt(src), expected);
    assert_idempotent(src);
}

#[test]
fn long_lines_wrap_within_the_width() {
    let args: Vec<String> = (0..30).map(|i| format!("{i}.0")).collect();
    let src = format!("xs = [{}]\nprint(len(xs))\n", args.join(", "));
    let out = fmt(&src);
    for line in out.lines() {
        assert!(line.len() <= LINE_WIDTH, "line exceeds {LINE_WIDTH}: {line:?}");
    }
    assert!(out.contains("xs = [\n"), "{out}");
    assert_idempotent(&src);
    assert_same_behavior(&src, "long list");

    // A long contract clause wraps at its bracket group and stays valid.
    let long = "def f(x):\n    return x\n\n@requires(x > 0 and x < 100 and x != 50 and x != 51 and x != 52 and x != 53 and x != 54)\ndef g(x):\n    return x\n\nprint(g(1))\n";
    let out = fmt(long);
    for line in out.lines() {
        assert!(line.len() <= LINE_WIDTH, "line exceeds {LINE_WIDTH}: {line:?}");
    }
    assert_idempotent(long);
    assert_same_behavior(long, "long requires");
}

#[test]
fn fmt_refuses_programs_that_do_not_parse() {
    assert!(format_source("def f(:\n    pass\n").is_err());
    assert!(format_source("x = [1, 2\n").is_err());
    assert!(format_source("print([x for x in [1.0] for y in [2.0]])\n").is_err());
}

#[test]
fn empty_and_comment_only_programs() {
    assert_eq!(fmt(""), "");
    assert_eq!(fmt("\n\n\n"), "");
    assert_eq!(fmt("# only a comment\n\n"), "# only a comment\n");
}
