//! Lexer and parser tests: tokens, spans, layout, precedence, errors.

mod common;

use helix_core::ast::{BinOp, Expr, Stmt};
use helix_core::lexer::lex;
use helix_core::parser::parse;
use helix_core::token::Tok;

fn lex_kinds(src: &str) -> Vec<Tok> {
    lex(src).expect("lex").into_iter().map(|t| t.kind).collect()
}

#[test]
fn lexes_numbers_strings_and_operators() {
    let toks = lex_kinds("12 3.5 1e-9 \"hi\" 'yo' + - * / // % == != < <= > >= = ( ) [ ] , : @");
    assert!(matches!(
        toks.as_slice(),
        [
            Tok::Int(12),
            Tok::Float(_),
            Tok::Float(_),
            Tok::Str(_),
            Tok::Str(_),
            Tok::Plus,
            Tok::Minus,
            Tok::Star,
            Tok::Slash,
            Tok::SlashSlash,
            Tok::Percent,
            Tok::Eq,
            Tok::Ne,
            Tok::Lt,
            Tok::Le,
            Tok::Gt,
            Tok::Ge,
            Tok::Assign,
            Tok::LParen,
            Tok::RParen,
            Tok::LBracket,
            Tok::RBracket,
            Tok::Comma,
            Tok::Colon,
            Tok::At,
            Tok::Newline,
            Tok::Eof
        ]
    ));
}

#[test]
fn lexes_indentation_and_dedents() {
    let toks = lex_kinds("if x:\n    y = 1\n    z = 2\nw = 3\n");
    assert!(toks.iter().any(|t| *t == Tok::Indent));
    assert_eq!(toks.iter().filter(|t| **t == Tok::Dedent).count(), 1);
    // The dedent appears before `w`.
    let dedent_pos = toks.iter().position(|t| *t == Tok::Dedent).unwrap();
    let w_pos = toks
        .iter()
        .position(|t| matches!(t, Tok::Ident(n) if n == "w"))
        .unwrap();
    assert!(dedent_pos < w_pos);
}

#[test]
fn rejects_tabs_in_indentation() {
    let err = lex("if x:\n\ty = 1").unwrap_err();
    assert!(err.message.contains("tabs are not allowed"), "{err:?}");
}

#[test]
fn brackets_continue_lines() {
    // A list spanning lines: no INDENT/DEDENT inside brackets.
    let toks = lex_kinds("a = [1,\n    2,\n    3]\nb = 4\n");
    assert!(!toks.iter().any(|t| matches!(t, Tok::Indent | Tok::Dedent)));
    assert!(matches!(toks[0], Tok::Ident(_)));
}

#[test]
fn float_notation_variants() {
    for (text, expect) in [
        ("1.5", 1.5),
        ("0.25", 0.25),
        ("1e3", 1000.0),
        ("2.5e-2", 0.025),
        ("3E+2", 300.0),
    ] {
        let toks = lex(text).expect("lex");
        match &toks[0].kind {
            Tok::Float(v) => assert!((v - expect).abs() < 1e-12, "{text}"),
            other => panic!("{text}: {other:?}"),
        }
    }
}

#[test]
fn rejects_bad_characters_and_unclosed_strings() {
    assert!(lex("a $ b").is_err());
    assert!(lex("'abc").is_err());
    assert!(lex("a != b").is_ok());
    assert!(lex("a ! b").is_err());
}

#[test]
fn parses_precedence_chain() {
    let program = common::parse("x = 1 + 2 * 3 - 4 // 2\n");
    match &program.items[0] {
        Stmt::Assign { value, .. } => match value {
            Expr::Binary { op: BinOp::Sub, left, right, .. } => {
                // (1 + 2*3) - (4//2)
                assert!(matches!(right.as_ref(), Expr::Binary { op: BinOp::FloorDiv, .. }));
                match left.as_ref() {
                    Expr::Binary { op: BinOp::Add, right: r, .. } => {
                        assert!(matches!(r.as_ref(), Expr::Binary { op: BinOp::Mul, .. }));
                    }
                    other => panic!("left: {other:?}"),
                }
            }
            other => panic!("top: {other:?}"),
        },
        other => panic!("{other:?}"),
    }
}

#[test]
fn parses_bool_and_not_or_implies_precedence() {
    // not binds tighter than and; implies binds loosest, right-assoc.
    let program = common::parse("flag = not a == b and c or d implies e\n");
    match &program.items[0] {
        Stmt::Assign { value, .. } => {
            assert!(matches!(value, Expr::Binary { op: BinOp::Implies, .. }));
        }
        _ => panic!(),
    }
    let program = common::parse("flag = not a == b\n");
    match &program.items[0] {
        Stmt::Assign { value, .. } => {
            assert!(matches!(value, Expr::Unary { .. }));
            if let Expr::Unary { expr, .. } = value {
                assert!(matches!(expr.as_ref(), Expr::Binary { op: BinOp::Eq, .. }));
            }
        }
        _ => panic!(),
    }
}

#[test]
fn parses_if_elif_else_while_def() {
    let program = common::parse(
        "\ndef f(a, b):\n    if a > b:\n        return a\n    elif a == b:\n        pass\n    else:\n        return b\n\nwhile False:\n    pass\n",
    );
    assert_eq!(program.items.len(), 2);
    assert!(matches!(program.items[0], Stmt::Def { .. }));
    if let Stmt::Def { func, .. } = &program.items[0] {
        assert_eq!(func.name, "f");
        assert_eq!(func.params, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(func.body.len(), 1); // one If statement
        if let Stmt::If { arms, else_body, .. } = &func.body[0] {
            assert_eq!(arms.len(), 2); // if + elif
            assert!(else_body.is_some());
        }
    }
    assert!(matches!(program.items[1], Stmt::While { .. }));
}

#[test]
fn parses_contracts_as_part_of_def() {
    let program = common::parse(
        "\n@requires(n > 0)\n@ensures(result >= 0.0)\n@ensures(result <= old(n))\ndef f(n):\n    return 1.0\n",
    );
    if let Stmt::Def { func, .. } = &program.items[0] {
        assert_eq!(func.contracts.len(), 3);
        assert_eq!(func.requires().count(), 1);
        assert_eq!(func.ensures().count(), 2);
        // old(n) parses to an Old node.
        let second = &func.contracts[2];
        assert!(matches!(second.expr, Expr::Binary { .. }));
    } else {
        panic!("expected def");
    }
}

#[test]
fn rejects_unknown_decorators_and_nested_defs() {
    let tokens = lex("\n@memoized\ndef f():\n    pass\n").unwrap();
    let e = parse(tokens).unwrap_err();
    assert!(e.message.contains("unknown decorator"), "{e:?}");

    let tokens = lex("def f():\n    def g():\n        pass\n").unwrap();
    let e = parse(tokens).unwrap_err();
    assert!(e.message.contains("nested"), "{e:?}");

    let tokens = lex("return 1\n").unwrap();
    let e = parse(tokens).unwrap_err();
    assert!(e.message.contains("outside"), "{e:?}");
}

#[test]
fn rejects_assignment_to_non_targets_and_chained_comparisons() {
    let tokens = lex("1 = 2\n").unwrap();
    assert!(parse(tokens).is_err());
    let tokens = lex("a = 1 < 2 < 3\n").unwrap();
    let e = parse(tokens).unwrap_err();
    assert!(e.message.contains("chained"), "{e:?}");
}

#[test]
fn parses_binder_forms_and_rejects_wrong_arity() {
    let program = common::parse("b = forall(i, 0, n, xs[i] >= 0.0)\n");
    match &program.items[0] {
        Stmt::Assign { value, .. } => assert!(matches!(value, Expr::Forall { .. })),
        _ => panic!(),
    }
    let program = common::parse("s = sum(i, 0, n, a[i])\n");
    assert!(matches!(&program.items[0], Stmt::Assign { value, .. } if matches!(value, Expr::Sum { .. })));
    let tokens = lex("s = sum(i, 0, n)\n").unwrap();
    let e = parse(tokens).unwrap_err();
    assert!(e.message.contains("exactly 4"), "{e:?}");
    let tokens = lex("o = old(1)\n").unwrap();
    let e = parse(tokens).unwrap_err();
    assert!(e.message.contains("name of a parameter"), "{e:?}");
}

#[test]
fn parses_index_assign_and_index_chains() {
    let program = common::parse("a[i][j] = v\n");
    match &program.items[0] {
        Stmt::IndexAssign { obj, .. } => {
            assert!(matches!(obj, Expr::Index { .. }));
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn spans_point_at_the_right_lines() {
    let src = "x = 1\ny = 2 +\n3\n";
    let tokens = lex(src).unwrap();
    let e = parse(tokens).unwrap_err();
    let map = helix_core::span::SourceMap::new(src);
    let (line, _) = map.line_col(e.span.start);
    // `2 +` then newline then `3` — the + at end of line has no right operand
    // before the newline (no implicit continuation outside brackets).
    assert!(line == 2, "got line {line}");
}
