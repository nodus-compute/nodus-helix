//! Triton emission tests (stage N2): the four shipped kernel templates emit
//! valid Triton, the structural validator accepts the output and rejects
//! tampered text, scalar/control-flow examples are rejected with a named
//! reason, and the committed gpu/emitted files are exactly what the emitter
//! produces.

mod common;

use helix_core::emit::EmitError;
use helix_core::emit_triton::{emit_triton, validate_triton, TRITON_BOUNDARY_HEADER};

fn example(name: &str) -> String {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");
    std::fs::read_to_string(format!("{dir}/{name}.hx")).expect("example exists")
}

fn array_kernel(name: &str) -> String {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../gpu/array_kernels");
    std::fs::read_to_string(format!("{dir}/{name}.hx")).expect("array kernel exists")
}

#[test]
fn shipped_kernels_emit_valid_triton() {
    for kernel in ["relu", "dot", "softmax", "matmul"] {
        for (kind, src) in [("list", example(kernel)), ("array", array_kernel(kernel))] {
            let out = emit_triton(&src).unwrap_or_else(|e| panic!("{kernel} ({kind}): {e:?}"));
            assert!(out.starts_with(TRITON_BOUNDARY_HEADER));
            assert!(
                out.contains(&format!("def {kernel}_")) && out.contains("_kernel("),
                "{kernel}: kernel fn"
            );
            assert!(out.contains("@triton.jit"));
            validate_triton(&out).unwrap_or_else(|e| panic!("{kernel} ({kind}): {e}"));
        }
    }
}

#[test]
fn array_fed_kernels_take_dense_buffers_directly() {
    // E1: the emitted kernel takes the dense array buffers directly — a
    // contiguous f64 pointer per array plus the length n as a kernel arg —
    // and the driver passes contiguous f64 buffers.
    for kernel in ["relu", "dot", "softmax", "matmul"] {
        let out = emit_triton(&array_kernel(kernel)).unwrap();
        let def = out
            .lines()
            .find(|l| l.trim_start().starts_with("def ") && l.contains("_kernel("))
            .expect("kernel def");
        assert!(def.contains("_ptr"), "{kernel}: pointer args: {def}");
        assert!(def.contains(", n"), "{kernel}: length arg: {def}");
        assert!(out.contains("dtype=torch.float64"), "{kernel}: f64 buffers");
        assert!(out.contains(".contiguous()"), "{kernel}: contiguous buffers");
        if kernel == "matmul" {
            // Row arrays are flattened into one contiguous n*n buffer.
            assert!(out.contains("for row in a_list for v in row"), "{kernel}: flat buffer");
            assert!(out.contains("n = len(a_list)"), "{kernel}: length arg");
        } else {
            assert!(out.contains("n = x.numel()") || out.contains("n = a.numel()"), "{kernel}: length arg");
        }
    }
}

#[test]
fn scalar_and_control_flow_examples_are_outside_the_boundary() {
    for kernel in ["clamp", "bsearch"] {
        match emit_triton(&example(kernel)) {
            Err(EmitError::Boundary { function, reason }) => {
                assert_eq!(function, kernel);
                assert!(reason.contains("Triton kernel templates"), "{reason}");
            }
            other => panic!("{kernel}: expected boundary error, got {other:?}"),
        }
    }
}

#[test]
fn validator_rejects_tampered_output() {
    let good = emit_triton(&example("relu")).unwrap();
    validate_triton(&good).unwrap();
    assert!(validate_triton(&good.replace("tl.store", "tl.nothing")).is_err());
    assert!(validate_triton(&good.replace("import ast", "exec(\"x\")")).is_err());
    assert!(validate_triton(&good.replace("def relu_kernel(", "def relu_kernel((")).is_err());
    assert!(validate_triton(&good.replace(TRITON_BOUNDARY_HEADER, "# no header")).is_err());
    assert!(validate_triton(&good.replace("sys.exit(main())", "pass")).is_err());
    // E1: the array-fed skeleton checks.
    assert!(validate_triton(&good.replace("x_ptr, out_ptr, n", "x_ptr, out_ptr")).is_err());
    assert!(validate_triton(&good.replace(".contiguous()", "")).is_err());
}

#[test]
fn committed_references_match_the_vm_on_the_committed_inputs() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    for kernel in ["relu", "dot", "softmax", "matmul"] {
        for case in ["fixed", "random"] {
            let driver = std::fs::read_to_string(format!(
                "{dir}/gpu/triton_inputs/{kernel}_{case}.hx"
            ))
            .unwrap_or_else(|e| panic!("{kernel}_{case}.hx: {e}"));
            let expected = std::fs::read_to_string(format!(
                "{dir}/gpu/reference/{kernel}_triton_{case}.expected"
            ))
            .unwrap_or_else(|e| panic!("{kernel}_{case}.expected: {e}"));
            let out = common::run_backend(&driver, helix_core::Backend::Vm)
                .unwrap_or_else(|e| panic!("{kernel}_{case}: {e}"));
            assert_eq!(out, expected, "{kernel}_{case}: reference is stale");
        }
    }
}

#[test]
fn committed_emitted_files_match_the_emitter() {
    // E1: the committed emitted files are the array-fed templates
    // (gpu/array_kernels/<kernel>.hx), exactly what the emitter produces.
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../gpu/emitted");
    for kernel in ["relu", "dot", "softmax", "matmul"] {
        let committed = std::fs::read_to_string(format!("{dir}/{kernel}_triton.py"))
            .unwrap_or_else(|e| panic!("{kernel}: {e}"));
        let emitted = emit_triton(&array_kernel(kernel)).unwrap();
        assert_eq!(committed, emitted, "{kernel}: gpu/emitted is stale");
    }
}
