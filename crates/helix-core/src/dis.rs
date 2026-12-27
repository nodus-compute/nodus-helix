//! Disassembler: renders compiled chunks in a documented text format.
//!
//! ```text
//! == module "<module>" (0 locals) ==
//! consts:
//!   [0] Str "n"
//! code:
//!   00000  LoadName     1          ; n        (line 4)
//! ```
//!
//! Every instruction is listed with its argument and, where meaningful, the
//! name/constant it refers to and the source line it came from.

use crate::compile::{CompiledModule, Const, Instr};
use crate::span::SourceMap;

pub fn disassemble(module: &CompiledModule) -> String {
    // Line resolution needs source text; spans are absolute byte offsets, so
    // the caller supplies the source via `disassemble_source`.
    dis_chunks(module, None, None)
}

/// Disassemble with source lines resolved (preferred output).
pub fn disassemble_source(module: &CompiledModule, src: &str) -> String {
    dis_chunks(module, Some(src), None)
}

/// Disassemble with each function's verification status shown in its header
/// (`== fn dot (3 locals) [1/2 VERIFIED (1 elided), 1 kept at runtime] ==`).
pub fn disassemble_source_with_status(
    module: &CompiledModule,
    src: &str,
    statuses: &std::collections::HashMap<String, String>,
) -> String {
    dis_chunks(module, Some(src), Some(statuses))
}

fn dis_chunks(
    module: &CompiledModule,
    src: Option<&str>,
    statuses: Option<&std::collections::HashMap<String, String>>,
) -> String {
    let mut out = String::new();
    let map = src.map(SourceMap::new);
    let line_of = |span: crate::span::Span| -> Option<usize> {
        map.as_ref().map(|m| m.line_col(span.start).0)
    };

    if let Some(main) = &module.main {
        out.push_str(&chunk_header(main, "<module>"));
        out.push_str(&render_chunk(main, &line_of));
    }
    for proto in &module.funcs {
        let status = statuses
            .and_then(|m| m.get(&proto.name))
            .map(|s| format!(" [{s}]"))
            .unwrap_or_default();
        out.push_str(&chunk_header(
            &proto.body,
            &format!("fn {}{}", proto.name, status),
        ));
        out.push_str(&render_chunk(&proto.body, &line_of));
        for contract in &proto.contracts {
            let name = format!(
                "contract {} {} #{}",
                proto.name,
                contract.clause.as_str(),
                contract.ordinal
            );
            out.push_str(&chunk_header(&contract.chunk, &name));
            out.push_str(&render_chunk(&contract.chunk, &line_of));
        }
    }
    out
}

fn chunk_header(chunk: &crate::compile::Chunk, name: &str) -> String {
    format!("== {name} ({} locals) ==\n", chunk.nlocals)
}

fn render_chunk(
    chunk: &crate::compile::Chunk,
    line_of: &impl Fn(crate::span::Span) -> Option<usize>,
) -> String {
    let mut out = String::new();
    if !chunk.consts.is_empty() {
        out.push_str("consts:\n");
        for (i, c) in chunk.consts.iter().enumerate() {
            out.push_str(&format!("  [{i}] {}\n", format_const(c)));
        }
    }
    if !chunk.slot_names.is_empty() {
        let slots: Vec<String> = chunk
            .slot_names
            .iter()
            .enumerate()
            .map(|(i, n)| format!("{i}={n}"))
            .collect();
        out.push_str(&format!("slots: {}\n", slots.join(" ")));
    }
    out.push_str("code:\n");
    for (i, instr) in chunk.code.iter().enumerate() {
        let span = chunk.spans[i];
        let line = line_of(span).map(|l| format!(" (line {l})")).unwrap_or_default();
        let comment = instr_comment(instr, chunk);
        out.push_str(&format!(
            "  {i:05}  {:<18}{}\n",
            format_instr(instr),
            format!("{comment}{line}")
        ));
    }
    out
}

fn format_const(c: &Const) -> String {
    match c {
        Const::Int(v) => format!("Int {v}"),
        Const::Float(v) => format!("Float {}", crate::value::python_repr_float(*v)),
        Const::Bool(v) => format!("Bool {v}"),
        Const::Str(s) => format!("Str {s:?}"),
        Const::None => "None".to_string(),
    }
}

fn format_instr(instr: &Instr) -> String {
    let (name, arg) = match instr {
        Instr::Const(a) => ("Const", Some(a.to_string())),
        Instr::Null => ("Null", None),
        Instr::LoadLocal(a) => ("LoadLocal", Some(a.to_string())),
        Instr::StoreLocal(a) => ("StoreLocal", Some(a.to_string())),
        Instr::LoadName(a) => ("LoadName", Some(a.to_string())),
        Instr::StoreName(a) => ("StoreName", Some(a.to_string())),
        Instr::MakeList(a) => ("MakeList", Some(a.to_string())),
        Instr::GetIndex => ("GetIndex", None),
        Instr::SetIndex => ("SetIndex", None),
        Instr::Pop => ("Pop", None),
        Instr::Add => ("Add", None),
        Instr::Sub => ("Sub", None),
        Instr::Mul => ("Mul", None),
        Instr::Div => ("Div", None),
        Instr::FloorDiv => ("FloorDiv", None),
        Instr::Mod => ("Mod", None),
        Instr::Neg => ("Neg", None),
        Instr::Eq => ("Eq", None),
        Instr::Ne => ("Ne", None),
        Instr::Lt => ("Lt", None),
        Instr::Le => ("Le", None),
        Instr::Gt => ("Gt", None),
        Instr::Ge => ("Ge", None),
        Instr::Not => ("Not", None),
        Instr::Jump(t) => ("Jump", Some(t.to_string())),
        Instr::JumpIfFalsePop(t) => ("JumpIfFalsePop", Some(t.to_string())),
        Instr::JumpIfFalseOrPop(t) => ("JumpIfFalseOrPop", Some(t.to_string())),
        Instr::JumpIfTrueOrPop(t) => ("JumpIfTrueOrPop", Some(t.to_string())),
        Instr::JumpIfTruePop(t) => ("JumpIfTruePop", Some(t.to_string())),
        Instr::BoolCheck(a) => ("BoolCheck", Some(a.to_string())),
        Instr::AssertInt => ("AssertInt", None),
        Instr::AssertList => ("AssertList", None),
        Instr::FailName(a) => ("FailName", Some(a.to_string())),
        Instr::FailType(a) => ("FailType", Some(a.to_string())),
        Instr::MakeFunc(a) => ("MakeFunc", Some(a.to_string())),
        Instr::Call(n, argc) => ("Call", Some(format!("{n}, {argc}"))),
        Instr::CallBuiltin(id, argc) => (
            "CallBuiltin",
            Some(format!("{}, {argc}", crate::builtins::name_of(crate::builtins::from_u8(*id)))),
        ),
        Instr::Ret => ("Ret", None),
        Instr::IncLocal { slot, sp } => ("IncLocal", Some(format!("{slot}, sp{sp}"))),
        Instr::IncLocalJump { slot, sp, target } => (
            "IncLocalJump",
            Some(format!("{slot}, sp{sp} -> {target:05}")),
        ),
        Instr::OpLocal { op, slot, sp } => (
            "OpLocal",
            Some(format!("{}, {}, sp{}", match op {
                0 => "Add",
                1 => "Sub",
                2 => "Mul",
                3 => "Add*Mul",
                4 => "Sub*Mul",
                _ => "Mul*Mul",
            }, slot, sp)),
        ),
        Instr::GetIndexLL { obj, idx, sp } => {
            ("GetIndexLL", Some(format!("{obj}, {idx}, sp{sp}")))
        }
        Instr::SetIndexLL { obj, idx, sp } => {
            ("SetIndexLL", Some(format!("{obj}, {idx}, sp{sp}")))
        }
        Instr::CmpLocalJump { op, a, b, sp, target } => (
            "CmpLocalJump",
            Some(format!(
                "{}, {}, {}, sp{} -> {}",
                match op {
                    0 => "Lt",
                    1 => "Gt",
                    2 => "Le",
                    _ => "Ge",
                },
                a, b, sp, target
            )),
        ),
        Instr::GetIndexSL { idx, sp } => ("GetIndexSL", Some(format!("{idx}, sp{sp}"))),
        Instr::AxpyStep { acc, a, ia, b, ib, sp } => (
            "AxpyStep",
            Some(format!("{acc} += {a}[{ia}] * {b}[{ib}], sp{sp}")),
        ),
        Instr::MatmulStep { acc, a, ia, ib, b, ib2, ic, sp } => (
            "MatmulStep",
            Some(format!("{acc} += {a}[{ia}][{ib}] * {b}[{ib2}][{ic}], sp{sp}")),
        ),
    };
    match arg {
        Some(a) => format!("{name} {a}"),
        None => name.to_string(),
    }
}

fn instr_comment(instr: &Instr, chunk: &crate::compile::Chunk) -> String {
    match instr {
        Instr::LoadLocal(slot) | Instr::StoreLocal(slot) => {
            let name = chunk
                .slot_names
                .get(*slot as usize)
                .cloned()
                .unwrap_or_default();
            format!("; {name} ")
        }
        Instr::IncLocal { slot, .. } | Instr::IncLocalJump { slot, .. } | Instr::OpLocal { slot, .. } => {
            let name = chunk
                .slot_names
                .get(*slot as usize)
                .cloned()
                .unwrap_or_default();
            format!("; {name} ")
        }
        Instr::AxpyStep { acc, a, ia, b, ib, .. } => {
            let n = |s: &u16| chunk.slot_names.get(*s as usize).cloned().unwrap_or_default();
            format!("; {} = {} + {}[{}] * {}[{}] ", n(acc), n(acc), n(a), n(ia), n(b), n(ib))
        }
        Instr::MatmulStep { acc, a, ia, ib, b, ib2, ic, .. } => {
            let n = |s: &u16| chunk.slot_names.get(*s as usize).cloned().unwrap_or_default();
            format!(
                "; {} = {} + {}[{}][{}] * {}[{}][{}] ",
                n(acc), n(acc), n(a), n(ia), n(ib), n(b), n(ib2), n(ic)
            )
        }
        Instr::GetIndexLL { obj, idx, .. } | Instr::SetIndexLL { obj, idx, .. }
        | Instr::CmpLocalJump { a: obj, b: idx, .. } => {
            let a = chunk.slot_names.get(*obj as usize).cloned().unwrap_or_default();
            let b = chunk.slot_names.get(*idx as usize).cloned().unwrap_or_default();
            format!("; {a}[{b}] ")
        }
        Instr::LoadName(idx) | Instr::StoreName(idx) | Instr::MakeFunc(idx) => {
            format!("; {} ", const_str(chunk, *idx))
        }
        Instr::BoolCheck(idx) | Instr::FailName(idx) | Instr::FailType(idx) => {
            format!("; {:?} ", const_str(chunk, *idx))
        }
        Instr::Call(n, _) => format!("; {} ", const_str(chunk, *n)),
        Instr::CallBuiltin(id, _) => {
            format!("; {} ", crate::builtins::name_of(crate::builtins::from_u8(*id)))
        }
        Instr::Const(idx) => {
            let c = chunk.consts.get(*idx as usize);
            match c {
                Some(Const::Str(s)) => format!("; {s:?} "),
                Some(Const::Int(v)) => format!("; {v} "),
                Some(Const::Float(v)) => format!("; {} ", crate::value::python_repr_float(*v)),
                Some(Const::Bool(v)) => format!("; {v} "),
                _ => String::new(),
            }
        }
        Instr::Jump(t)
        | Instr::JumpIfFalsePop(t)
        | Instr::JumpIfFalseOrPop(t)
        | Instr::JumpIfTrueOrPop(t)
        | Instr::JumpIfTruePop(t) => format!("; -> {t:05} "),
        _ => String::new(),
    }
}

fn const_str(chunk: &crate::compile::Chunk, idx: u16) -> &str {
    match chunk.consts.get(idx as usize) {
        Some(Const::Str(s)) => s.as_ref(),
        _ => "?",
    }
}
