//! Cross-tool runner export (stage N4): transcribe the mutation corpus to
//! typed Python so mypy and pyright can be run on the same mutants.
//!
//! `cargo test --release --test cross_tool -- --ignored` writes
//! `tools/cross_tool/mutants/*.py` and `tools/cross_tool/manifest.json`;
//! `python3 tools/cross_tool/run.py` then runs mypy and pyright on them and
//! compares their catch rate with the Helix harness's.

mod common;

use common::cases::cases;
use helix_core::ast::{BinOp, Expr, FunctionDef, Stmt, UnOp};
use helix_core::mutate;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
}

fn load(name: &str) -> (String, helix_core::ast::Program) {
    let path = root().join("examples").join(name);
    let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let program = common::parse(&src);
    (src, program)
}

// ---------------------------------------------------------------------------
// Typed-Python transcription of a kernel function
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Ty {
    Int,
    Float,
    List(Box<Ty>),
}

impl Ty {
    fn py(&self) -> String {
        match self {
            Ty::Int => "int".into(),
            Ty::Float => "float".into(),
            Ty::List(t) => format!("list[{}]", t.py()),
        }
    }
}

fn has_float(e: &Expr) -> bool {
    match e {
        Expr::Float { .. } => true,
        Expr::Int { .. } | Expr::Bool { .. } | Expr::None_ { .. } | Expr::Str { .. }
        | Expr::Name { .. } | Expr::Old { .. } => false,
        Expr::List { items, .. } => items.iter().any(has_float),
        Expr::Unary { expr, .. } => has_float(expr),
        Expr::Binary { left, right, .. } => has_float(left) || has_float(right),
        Expr::Call { args, .. } => args.iter().any(has_float),
        Expr::Index { obj, index, .. } => has_float(obj) || has_float(index),
        Expr::Forall { lo, hi, body, .. } | Expr::Sum { lo, hi, body, .. }
        | Expr::MaxOf { lo, hi, body, .. } => has_float(lo) || has_float(hi) || has_float(body),
        Expr::ListComp { expr, iter, cond, .. } => {
            has_float(expr) || has_float(iter) || cond.as_ref().is_some_and(|c| has_float(c))
        }
    }
}

fn body_has_float(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|s| match s {
        Stmt::Assign { value, .. } => has_float(value),
        Stmt::IndexAssign { obj, index, value, .. } => {
            has_float(obj) || has_float(index) || has_float(value)
        }
        Stmt::If { arms, else_body, .. } => {
            arms.iter().any(|a| has_float(&a.cond) || body_has_float(&a.body))
                || else_body.as_ref().is_some_and(|b| body_has_float(b))
        }
        Stmt::While { cond, body, .. } => has_float(cond) || body_has_float(body),
        Stmt::Return { value: Some(v), .. } => has_float(v),
        _ => false,
    })
}

fn collect_list_params(stmts: &[Stmt], out: &mut BTreeMap<String, usize>) {
    fn walk_expr(e: &Expr, out: &mut BTreeMap<String, usize>) {
        match e {
            Expr::Index { obj, index, .. } => {
                if let Expr::Name { name, .. } = obj.as_ref() {
                    let depth = out.entry(name.clone()).or_insert(1);
                    *depth = (*depth).max(1);
                }
                if let Expr::Index { obj: inner, .. } = obj.as_ref() {
                    if let Expr::Name { name, .. } = inner.as_ref() {
                        let depth = out.entry(name.clone()).or_insert(2);
                        *depth = (*depth).max(2);
                    }
                }
                walk_expr(obj, out);
                walk_expr(index, out);
            }
            Expr::Unary { expr, .. } => walk_expr(expr, out),
            Expr::Binary { left, right, .. } => {
                walk_expr(left, out);
                walk_expr(right, out);
            }
            Expr::Call { args, .. } => {
                for a in args {
                    walk_expr(a, out);
                }
            }
            Expr::List { items, .. } => {
                for i in items {
                    walk_expr(i, out);
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        match s {
            Stmt::Assign { value, .. } => walk_expr(value, out),
            Stmt::IndexAssign { obj, index, value, .. } => {
                walk_expr(obj, out);
                walk_expr(index, out);
                walk_expr(value, out);
            }
            Stmt::If { arms, else_body, .. } => {
                for a in arms {
                    walk_expr(&a.cond, out);
                    collect_list_params(&a.body, out);
                }
                if let Some(b) = else_body {
                    collect_list_params(b, out);
                }
            }
            Stmt::While { cond, body, .. } => {
                walk_expr(cond, out);
                collect_list_params(body, out);
            }
            Stmt::Return { value: Some(v), .. } => walk_expr(v, out),
            _ => {}
        }
    }
}

fn collect_float_names(stmts: &[Stmt], out: &mut BTreeMap<String, bool>) {
    fn walk_expr(e: &Expr, out: &mut BTreeMap<String, bool>) {
        match e {
            Expr::Binary { op, left, right, .. } => {
                let arith_or_cmp = matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div
                        | BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                );
                let list_replication = matches!(op, BinOp::Mul)
                    && (matches!(left.as_ref(), Expr::List { .. })
                        || matches!(right.as_ref(), Expr::List { .. }));
                if arith_or_cmp && !list_replication {
                    let floatish = |e: &Expr| matches!(e, Expr::Float { .. } | Expr::Index { .. });
                    if let Expr::Name { name, .. } = left.as_ref() {
                        if floatish(right) {
                            out.insert(name.clone(), true);
                        }
                    }
                    if let Expr::Name { name, .. } = right.as_ref() {
                        if floatish(left) {
                            out.insert(name.clone(), true);
                        }
                    }
                }
                walk_expr(left, out);
                walk_expr(right, out);
            }
            Expr::Unary { expr, .. } => walk_expr(expr, out),
            Expr::Call { args, .. } => {
                for a in args {
                    walk_expr(a, out);
                }
            }
            Expr::Index { obj, index, .. } => {
                walk_expr(obj, out);
                walk_expr(index, out);
            }
            Expr::List { items, .. } => {
                for i in items {
                    walk_expr(i, out);
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        match s {
            Stmt::Assign { value, .. } => walk_expr(value, out),
            Stmt::IndexAssign { obj, index, value, .. } => {
                walk_expr(obj, out);
                walk_expr(index, out);
                walk_expr(value, out);
            }
            Stmt::If { arms, else_body, .. } => {
                for a in arms {
                    walk_expr(&a.cond, out);
                    collect_float_names(&a.body, out);
                }
                if let Some(b) = else_body {
                    collect_float_names(b, out);
                }
            }
            Stmt::While { cond, body, .. } => {
                walk_expr(cond, out);
                collect_float_names(body, out);
            }
            Stmt::Return { value: Some(v), .. } => walk_expr(v, out),
            _ => {}
        }
    }
}

fn expr_type(e: &Expr, env: &BTreeMap<String, Ty>, elem: &Ty) -> Ty {
    match e {
        Expr::Float { .. } => Ty::Float,
        Expr::Int { .. } => Ty::Int,
        Expr::Bool { .. } => Ty::Int,
        Expr::Name { name, .. } => env.get(name).cloned().unwrap_or(Ty::Int),
        Expr::Unary { expr, .. } => expr_type(expr, env, elem),
        Expr::Binary { op, left, right, .. } => {
            let l = expr_type(left, env, elem);
            let r = expr_type(right, env, elem);
            match op {
                BinOp::Div => Ty::Float,
                BinOp::Add | BinOp::Sub | BinOp::Mul => {
                    if matches!(l, Ty::List(_)) {
                        l
                    } else if matches!(r, Ty::List(_)) {
                        r
                    } else if l == Ty::Float || r == Ty::Float {
                        Ty::Float
                    } else {
                        Ty::Int
                    }
                }
                _ => Ty::Int,
            }
        }
        Expr::Index { obj, .. } => match expr_type(obj, env, elem) {
            Ty::List(t) => *t,
            _ => elem.clone(),
        },
        Expr::List { items, .. } => {
            if items.is_empty() {
                Ty::List(Box::new(elem.clone()))
            } else {
                Ty::List(Box::new(expr_type(&items[0], env, elem)))
            }
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "len" => Ty::Int,
            "exp" | "sqrt" | "log" | "abs" => Ty::Float,
            "max" | "min" => args
                .first()
                .map(|a| expr_type(a, env, elem))
                .unwrap_or(Ty::Float),
            _ => Ty::Int,
        },
        _ => Ty::Int,
    }
}

fn py_expr(e: &Expr) -> String {
    match e {
        Expr::Int { value, .. } => value.to_string(),
        Expr::Float { value, .. } => {
            if value.fract() == 0.0 && value.abs() < 1e15 {
                format!("{value:.1}")
            } else {
                format!("{value:?}")
            }
        }
        Expr::Bool { value, .. } => if *value { "True" } else { "False" }.into(),
        Expr::Name { name, .. } => name.clone(),
        Expr::Unary { op, expr, .. } => match op {
            UnOp::Neg => format!("(-{})", py_expr(expr)),
            UnOp::Not => format!("(not {})", py_expr(expr)),
        },
        Expr::Binary { op, left, right, .. } => {
            let l = py_expr(left);
            let r = py_expr(right);
            let sym = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::FloorDiv => "//",
                BinOp::Mod => "%",
                BinOp::Eq => "==",
                BinOp::Ne => "!=",
                BinOp::Lt => "<",
                BinOp::Le => "<=",
                BinOp::Gt => ">",
                BinOp::Ge => ">=",
                BinOp::And => "and",
                BinOp::Or => "or",
                BinOp::Implies => {
                    return format!("((not {l}) or {r})");
                }
            };
            format!("({l} {sym} {r})")
        }
        Expr::Call { name, args, .. } => {
            let parts: Vec<String> = args.iter().map(py_expr).collect();
            format!("{name}({})", parts.join(", "))
        }
        Expr::Index { obj, index, .. } => format!("{}[{}]", py_expr(obj), py_expr(index)),
        Expr::List { items, .. } => {
            let parts: Vec<String> = items.iter().map(py_expr).collect();
            format!("[{}]", parts.join(", "))
        }
        _ => "0".into(),
    }
}

fn py_stmt(
    stmt: &Stmt,
    indent: usize,
    env: &mut BTreeMap<String, Ty>,
    annotated: &mut std::collections::BTreeSet<String>,
    elem: &Ty,
    out: &mut String,
) {
    let pad = "    ".repeat(indent);
    match stmt {
        Stmt::Assign { target, value, .. } => {
            let v = py_expr(value);
            if annotated.contains(target) {
                let _ = writeln!(out, "{pad}{target} = {v}");
            } else {
                let ty = env
                    .get(target)
                    .cloned()
                    .unwrap_or_else(|| expr_type(value, env, elem));
                env.insert(target.clone(), ty.clone());
                annotated.insert(target.clone());
                let _ = writeln!(out, "{pad}{target}: {} = {v}", ty.py());
            }
        }
        Stmt::IndexAssign { obj, index, value, .. } => {
            let _ = writeln!(out, "{pad}{}[{}] = {}", py_expr(obj), py_expr(index), py_expr(value));
        }
        Stmt::If { arms, else_body, .. } => {
            for (i, arm) in arms.iter().enumerate() {
                let kw = if i == 0 { "if" } else { "elif" };
                let _ = writeln!(out, "{pad}{kw} {}:", py_expr(&arm.cond));
                for st in &arm.body {
                    py_stmt(st, indent + 1, env, annotated, elem, out);
                }
            }
            if let Some(eb) = else_body {
                let _ = writeln!(out, "{pad}else:");
                for st in eb {
                    py_stmt(st, indent + 1, env, annotated, elem, out);
                }
            }
        }
        Stmt::While { cond, body, .. } => {
            let _ = writeln!(out, "{pad}while {}:", py_expr(cond));
            for st in body {
                py_stmt(st, indent + 1, env, annotated, elem, out);
            }
        }
        Stmt::Return { value: Some(v), .. } => {
            let _ = writeln!(out, "{pad}return {}", py_expr(v));
        }
        Stmt::Pass { .. } => {
            let _ = writeln!(out, "{pad}pass");
        }
        _ => {}
    }
}

fn transpile(func: &FunctionDef) -> String {
    let elem = if body_has_float(&func.body) { Ty::Float } else { Ty::Int };
    let mut list_params: BTreeMap<String, usize> = BTreeMap::new();
    collect_list_params(&func.body, &mut list_params);
    let mut float_names: BTreeMap<String, bool> = BTreeMap::new();
    collect_float_names(&func.body, &mut float_names);

    let mut env: BTreeMap<String, Ty> = BTreeMap::new();
    let mut params = Vec::new();
    for p in &func.params {
        let ty = if let Some(depth) = list_params.get(p) {
            if *depth >= 2 {
                Ty::List(Box::new(Ty::List(Box::new(elem.clone()))))
            } else {
                Ty::List(Box::new(elem.clone()))
            }
        } else if float_names.get(p).copied().unwrap_or(false) {
            Ty::Float
        } else {
            Ty::Int
        };
        env.insert(p.clone(), ty.clone());
        params.push(format!("{p}: {}", ty.py()));
    }

    // Pre-pass: type empty-list locals from their later `x = x + [item]` append.
    fn find_append(stmts: &[Stmt], target: &str, env: &BTreeMap<String, Ty>, elem: &Ty) -> Option<Ty> {
        for stmt in stmts {
            match stmt {
                Stmt::Assign { target: t2, value, .. } if t2 == target => {
                    if let Expr::Binary { op: BinOp::Add, right, .. } = value {
                        if let Expr::List { items: it, .. } = right.as_ref() {
                            if let Some(first) = it.first() {
                                return Some(Ty::List(Box::new(expr_type(first, env, elem))));
                            }
                        }
                    }
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms {
                        if let Some(t) = find_append(&arm.body, target, env, elem) {
                            return Some(t);
                        }
                    }
                    if let Some(eb) = else_body {
                        if let Some(t) = find_append(eb, target, env, elem) {
                            return Some(t);
                        }
                    }
                }
                Stmt::While { body, .. } => {
                    if let Some(t) = find_append(body, target, env, elem) {
                        return Some(t);
                    }
                }
                _ => {}
            }
        }
        None
    }
    fn collect_empty_lists(stmts: &[Stmt], out: &mut Vec<String>) {
        for stmt in stmts {
            match stmt {
                Stmt::Assign { target, value: Expr::List { items, .. }, .. } if items.is_empty() => {
                    out.push(target.clone());
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms {
                        collect_empty_lists(&arm.body, out);
                    }
                    if let Some(eb) = else_body {
                        collect_empty_lists(eb, out);
                    }
                }
                Stmt::While { body, .. } => collect_empty_lists(body, out),
                _ => {}
            }
        }
    }
    let mut body = String::new();
    let mut env2 = env.clone();
    fn pretype(stmts: &[Stmt], env: &mut BTreeMap<String, Ty>, elem: &Ty) {
        for stmt in stmts {
            match stmt {
                Stmt::Assign { target, value, .. } => {
                    if env.contains_key(target) {
                        continue;
                    }
                    if matches!(value, Expr::List { items, .. } if items.is_empty()) {
                        continue;
                    }
                    let ty = expr_type(value, env, elem);
                    env.insert(target.clone(), ty);
                }
                Stmt::If { arms, else_body, .. } => {
                    for arm in arms {
                        pretype(&arm.body, env, elem);
                    }
                    if let Some(eb) = else_body {
                        pretype(eb, env, elem);
                    }
                }
                Stmt::While { body, .. } => pretype(body, env, elem),
                _ => {}
            }
        }
    }
    pretype(&func.body, &mut env2, &elem);
    let mut empties = Vec::new();
    collect_empty_lists(&func.body, &mut empties);
    for target in empties {
        if !env2.contains_key(&target) {
            let ty = find_append(&func.body, &target, &env2, &elem)
                .unwrap_or_else(|| Ty::List(Box::new(elem.clone())));
            env2.insert(target, ty);
        }
    }

    let mut annotated = std::collections::BTreeSet::new();
    for stmt in &func.body {
        py_stmt(stmt, 1, &mut env2, &mut annotated, &elem, &mut body);
    }

    let ret_ty = match func.body.last() {
        Some(Stmt::Return { value: Some(v), .. }) => expr_type(v, &env2, &elem),
        _ => Ty::Int,
    };

    format!(
        "def {}({}) -> {}:\n{}",
        func.name,
        params.join(", "),
        ret_ty.py(),
        body
    )
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

fn export_contents() -> (BTreeMap<String, String>, String) {
    let mut files: BTreeMap<String, String> = BTreeMap::new();
    let mut manifest = String::from("[\n");
    let mut first = true;

    for case in cases() {
        let (_src, program) = load(case.file);
        let mut good_program = program.clone();
        let kernel = mutate::find_kernel_mut(&mut good_program, case.kernel).expect("kernel");
        let good_py = transpile(kernel);
        let good_file = format!("{}__good.py", case.kernel);
        files.insert(
            good_file.clone(),
            format!(
                "# Helix kernel {} transcribed to typed Python (cross-tool runner, N4)\n# mutation: none (correct kernel)\nfrom math import exp, log, sqrt\n{}\n",
                case.kernel, good_py
            ),
        );
        if !first {
            manifest.push_str(",\n");
        }
        first = false;
        let _ = write!(
            manifest,
            "  {{\"file\": \"{good_file}\", \"kernel\": \"{}\", \"mutation\": \"none (correct kernel)\", \"class\": \"correct\", \"expect\": \"pass\"}}",
            case.kernel
        );

        for (i, spec) in case.mutations.iter().enumerate() {
            let mut mutated = program.clone();
            let k = mutate::find_kernel_mut(&mut mutated, case.kernel).expect("kernel");
            (spec.apply)(k).unwrap_or_else(|e| panic!("{}: {}: {e}", case.file, spec.name));
            let py = transpile(k);
            let file = format!("{}__{:03}.py", case.kernel, i);
            files.insert(
                file.clone(),
                format!(
                    "# Helix kernel {} transcribed to typed Python (cross-tool runner, N4)\n# mutation: {}\n# class: {}\nfrom math import exp, log, sqrt\n{}\n",
                    case.kernel,
                    spec.name,
                    spec.class.label(),
                    py
                ),
            );
            let expect = match spec.expect {
                helix_core::mutate::Catch::Contract(k) => format!("contract:{}", k.as_str()),
                helix_core::mutate::Catch::RuntimeCheck => "runtime-check".into(),
                helix_core::mutate::Catch::Slip => "slip".into(),
            };
            manifest.push_str(",\n");
            let _ = write!(
                manifest,
                "  {{\"file\": \"{file}\", \"kernel\": \"{}\", \"mutation\": \"{}\", \"class\": \"{}\", \"expect\": \"{expect}\"}}",
                case.kernel,
                spec.name.replace('"', "'"),
                spec.class.label()
            );
        }
    }
    manifest.push_str("\n]\n");
    (files, manifest)
}

#[test]
#[ignore]
fn export_mutants_for_cross_tool() {
    let out_dir = root().join("tools/cross_tool/mutants");
    std::fs::create_dir_all(&out_dir).expect("create mutants dir");
    let (files, manifest) = export_contents();
    for (name, content) in &files {
        std::fs::write(out_dir.join(name), content).expect("write mutant");
    }
    std::fs::write(root().join("tools/cross_tool/manifest.json"), manifest).expect("write manifest");
    println!("exported {} typed-Python files to {out_dir:?}", files.len());
}

#[test]
fn committed_cross_tool_files_match_the_exporter() {
    let dir = root().join("tools/cross_tool/mutants");
    let (files, manifest) = export_contents();
    let committed_manifest = std::fs::read_to_string(root().join("tools/cross_tool/manifest.json"))
        .expect("manifest.json committed");
    assert_eq!(committed_manifest, manifest, "manifest.json is stale");
    for (name, content) in &files {
        let committed = std::fs::read_to_string(dir.join(name))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(&committed, content, "{name} is stale");
    }
    let count = std::fs::read_dir(&dir).expect("mutants dir").count();
    assert_eq!(count, files.len(), "unexpected extra files in mutants/");
}
