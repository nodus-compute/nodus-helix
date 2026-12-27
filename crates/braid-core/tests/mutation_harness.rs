//! The bug-injection harness — stage 1's headline milestone.
//!
//! For each example kernel with contracts, the harness applies systematic
//! AST mutations (flipped comparison, off-by-one, wrong accumulator init,
//! swapped operand, bounds violation) and asserts:
//!
//! 1. the correct program passes on BOTH backends with identical output;
//! 2. every mutant fails on BOTH backends with byte-identical diagnostics;
//! 3. mutants expected to be caught by contracts are caught by a contract
//!    clause naming the function and clause (not merely by a runtime check);
//! 4. mutants expected to hit the always-on runtime floor (bounds checks)
//!    fail there;
//! 5. the deliberately under-contracted kernel slips the bugs it was written
//!    to slip — the outputs change but nothing catches them — which is the
//!    honest demonstration of what weak contracts let through.
//!
//! Run with `cargo test --test mutation_harness -- --nocapture` to see the
//! catch table printed.

mod common;

use braid_core::ast::Program;
use braid_core::error::ClauseKind;
use braid_core::mutate::{self, Catch, Mutation, MutationClass};
use braid_core::Backend;
use common::run_program_on;

const EXAMPLES_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples");

fn load(name: &str) -> (String, Program) {
    let path = format!("{EXAMPLES_DIR}/{name}");
    let src = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    let program = common::parse(&src);
    (src, program)
}

struct KernelCase {
    file: &'static str,
    kernel: &'static str,
    mutations: Vec<Mutation>,
}

fn cases() -> Vec<KernelCase> {
    use Catch::{Contract, RuntimeCheck, Slip};
    use MutationClass as MC;
    vec![
        KernelCase {
            file: "dot.bra",
            kernel: "dot",
            mutations: vec![
                Mutation {
                    name: "loop bound skips last element (i < n -> i < n-1)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::shrink_first_while_bound(k),
                },
                Mutation {
                    name: "loop bound flipped (i < n -> i > n)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_first_while(k, braid_core::ast::BinOp::Lt, braid_core::ast::BinOp::Gt),
                },
                Mutation {
                    name: "accumulator init 0.0 -> 1.0",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_first_zero_init(k, "acc"),
                },
                Mutation {
                    name: "a[i] -> a[i+1] (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::first_index_in_first_while_plus_one(k),
                },
            ],
        },
        KernelCase {
            file: "matmul.bra",
            kernel: "matmul",
            mutations: vec![
                Mutation {
                    name: "row loop bound skips last row (r < n -> r < n-1)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::shrink_first_while_bound(k),
                },
                Mutation {
                    name: "row loop bound flipped (r < n -> r > n)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_first_while(k, braid_core::ast::BinOp::Lt, braid_core::ast::BinOp::Gt),
                },
                Mutation {
                    name: "cell accumulator init 0.0 -> 1.0",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_first_zero_init(k, "cell"),
                },
                Mutation {
                    name: "A[r][k] -> A[r+1][k] (reads past the rows)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::first_index_in_first_while_plus_one(k),
                },
            ],
        },
        KernelCase {
            file: "softmax.bra",
            kernel: "softmax",
            // Note on softmax's stability trick: the output is *shift
            // invariant* in the max estimate, so corrupting the max scan
            // (flipping its bound to `>`, or shrinking it) produces the same
            // numbers — there is no bug to catch. Mutations therefore target
            // the accumulation and output loops; the one max-scan mutation
            // that does bite (`<` -> `<=`) walks off the end and is caught
            // by the always-on bounds floor.
            mutations: vec![
                Mutation {
                    name: "swapped operand: xs[i] - m -> m - xs[i]",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::swap_first_operand_order(k, braid_core::ast::BinOp::Sub),
                },
                Mutation {
                    name: "output loop bound flipped (i < n -> i > n)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_while_at(k, 2, braid_core::ast::BinOp::Lt, braid_core::ast::BinOp::Gt),
                },
                Mutation {
                    name: "sum loop skips last element (i < n -> i < n-1)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::shrink_while_bound_at(k, 1),
                },
                Mutation {
                    name: "denominator init 0.0 -> 1.0",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_first_zero_init(k, "s"),
                },
                Mutation {
                    name: "max-scan bound < -> <= (walks off the end)",
                    class: MC::FlippedComparison,
                    expect: RuntimeCheck,
                    apply: |k| mutate::flip_cmp_in_while_at(k, 0, braid_core::ast::BinOp::Lt, braid_core::ast::BinOp::Le),
                },
                Mutation {
                    name: "xs[i] -> xs[i+1] in the max scan (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::first_index_in_first_while_plus_one(k),
                },
            ],
        },
        KernelCase {
            file: "bsearch.bra",
            kernel: "bsearch",
            mutations: vec![
                Mutation {
                    name: "loop bound flipped (lo < hi -> lo > hi)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_first_while(k, braid_core::ast::BinOp::Lt, braid_core::ast::BinOp::Gt),
                },
                Mutation {
                    name: "lo = mid + 1 -> mid + 2 (off-by-one stride)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_first_plus_one(k),
                },
                Mutation {
                    name: "lo init 0 -> 1 (skips index 0)",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_first_zero_init(k, "lo"),
                },
                Mutation {
                    name: "hi init len(a) -> len(a) + 1 (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::wrap_first_init(k, "hi", 1),
                },
            ],
        },
        KernelCase {
            file: "relu.bra",
            kernel: "relu",
            mutations: vec![
                Mutation {
                    name: "branch comparison flipped (x < 0 -> x > 0)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_first_if(k, braid_core::ast::BinOp::Lt, braid_core::ast::BinOp::Gt),
                },
                Mutation {
                    name: "loop bound skips last element (i < n -> i < n-1)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::shrink_first_while_bound(k),
                },
                Mutation {
                    name: "negative branch writes 1.0 instead of 0.0",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_first_zero_init_inside_if(k, "out"),
                },
                Mutation {
                    name: "xs[i] -> xs[i+1] (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::first_index_in_first_while_plus_one(k),
                },
            ],
        },
        KernelCase {
            file: "under_contracted.bra",
            kernel: "mean",
            mutations: vec![
                Mutation {
                    name: "accumulator init 0.0 -> 1.0 (slips by design)",
                    class: MC::WrongInit,
                    expect: Slip,
                    apply: |k| mutate::bump_first_zero_init(k, "acc"),
                },
                Mutation {
                    name: "loop bound skips last element (slips by design)",
                    class: MC::OffByOne,
                    expect: Slip,
                    apply: |k| mutate::shrink_first_while_bound(k),
                },
                Mutation {
                    name: "loop bound flipped (slips by design)",
                    class: MC::FlippedComparison,
                    expect: Slip,
                    apply: |k| mutate::flip_cmp_in_first_while(k, braid_core::ast::BinOp::Lt, braid_core::ast::BinOp::Gt),
                },
            ],
        },
    ]
}

#[test]
fn mutation_harness_catches_every_injected_bug() {
    let mut total = 0usize;
    let mut by_class: std::collections::BTreeMap<&'static str, (usize, usize)> = Default::default();
    let mut by_catch: std::collections::BTreeMap<String, usize> = Default::default();

    println!(
        "{:<12} {:<46} {:<20} {:<14} {}",
        "kernel", "mutation", "class", "caught-by", "backend-agreement"
    );
    println!("{}", "-".repeat(110));

    for case in cases() {
        let (src, program) = load(case.file);

        // 1. The correct program passes on both backends, identically.
        let good_interp = run_program_on(&program, &src, Backend::Interp)
            .unwrap_or_else(|e| panic!("{}: correct program failed on evaluator: {e}", case.file));
        let good_vm = run_program_on(&program, &src, Backend::Vm)
            .unwrap_or_else(|e| panic!("{}: correct program failed on VM: {e}", case.file));
        assert_eq!(
            good_interp, good_vm,
            "{}: evaluator and VM disagree on the correct program",
            case.file
        );
        assert!(
            !good_interp.trim().is_empty(),
            "{}: driver printed nothing",
            case.file
        );

        for spec in &case.mutations {
            let mut mutated = program.clone();
            let kernel = mutate::find_kernel_mut(&mut mutated, case.kernel)
                .unwrap_or_else(|| panic!("kernel '{}' not found in {}", case.kernel, case.file));
            (spec.apply)(kernel)
                .unwrap_or_else(|e| panic!("{}: mutation '{}' failed to apply: {e}", case.file, spec.name));

            let interp = run_program_on(&mutated, &src, Backend::Interp);
            let vm = run_program_on(&mutated, &src, Backend::Vm);

            if matches!(spec.expect, Catch::Slip) {
                // 5. Under-contracted: the mutant must RUN on both backends,
                // produce identical (wrong) output, and that output must
                // differ from the correct one — the bug manifests and
                // nothing catches it.
                let out_i = interp.unwrap_or_else(|e| {
                    panic!("{}: mutant '{}' was caught ({}), but the point of the under-contracted kernel is that it slips:\n{e}", case.file, spec.name, "unexpected error")
                });
                let out_v = vm.unwrap_or_else(|e| {
                    panic!("{}: mutant '{}' was caught on the VM; expected a slip:\n{e}", case.file, spec.name)
                });
                assert_eq!(out_i, out_v, "backends disagree on a slipping mutant");
                assert_ne!(
                    out_i, good_interp,
                    "mutant '{}' did not change the output; it demonstrates nothing",
                    spec.name
                );
                total += 1;
                let entry = by_class.entry(spec.class.label()).or_insert((0, 0));
                entry.0 += 1;
                *by_catch.entry("SLIP (by design)".to_string()).or_insert(0) += 1;
                println!(
                    "{:<12} {:<46} {:<20} {:<14} {}",
                    case.kernel,
                    spec.name,
                    spec.class.label(),
                    "SLIP (by design)",
                    "identical"
                );
                continue;
            }

            // 2. The mutant fails on both backends, identically.
            let interp_err = interp.err().unwrap_or_else(|| {
                panic!(
                    "{}: mutant '{}' ran cleanly on the evaluator (expected a catch)",
                    case.file, spec.name
                )
            });
            let vm_err = vm.err().unwrap_or_else(|| {
                panic!(
                    "{}: mutant '{}' ran cleanly on the VM (expected a catch)",
                    case.file, spec.name
                )
            });
            assert_eq!(
                interp_err, vm_err,
                "{}: mutant '{}' reports differently across backends\ninterp: {interp_err}\nvm: {vm_err}",
                case.file, spec.name
            );

            // 3/4. Classify the catch and compare with the expectation.
            let (caught_by, detail) = classify(&interp_err);
            let expected = match spec.expect {
                Catch::Contract(kind) => format!("contract:{}", kind.as_str()),
                Catch::RuntimeCheck => "runtime-check".to_string(),
                Catch::Slip => "SLIP".to_string(),
            };
            assert_eq!(
                caught_by, expected,
                "{}: mutant '{}' was caught by {caught_by} ({detail}), expected {expected}\n{interp_err}",
                case.file, spec.name
            );
            assert!(
                caught_by != "SLIP",
                "{}: mutant '{}' slipped but was expected to be caught",
                case.file,
                spec.name
            );

            total += 1;
            let entry = by_class.entry(spec.class.label()).or_insert((0, 0));
            entry.0 += 1;
            if caught_by.starts_with("contract") {
                entry.1 += 1;
            }
            *by_catch.entry(expected.clone()).or_insert(0) += 1;
            println!(
                "{:<12} {:<46} {:<20} {:<14} {}",
                case.kernel,
                spec.name,
                spec.class.label(),
                caught_by,
                "identical"
            );
        }
    }

    // 5 is handled inline above: slip-classified mutants must run cleanly,
    // identically on both backends, and change the output.
    println!("{}", "-".repeat(110));
    println!("total mutations: {total} (including documented slips)");
    for (class, (n, by_contract)) in &by_class {
        println!(
            "  {class:<24} {n} injected, {by_contract} caught by contracts, {} by runtime checks/floor",
            n - by_contract
        );
    }
    for (c, n) in &by_catch {
        println!("  catch[{c}] = {n}");
    }
    assert!(total >= 20, "expected at least 20 injected bugs, got {total}");
    assert!(
        by_catch.get("SLIP (by design)").copied().unwrap_or(0) >= 3,
        "expected at least three documented slips in the under-contracted kernel"
    );
}

fn classify(rendered: &str) -> (String, String) {
    if let Some(rest) = rendered.strip_prefix("error[contract-violation]: ") {
        let clause = if rest.starts_with("requires") {
            "requires"
        } else if rest.starts_with("ensures") {
            "ensures"
        } else {
            "?"
        };
        let function = rest
            .split(" of '")
            .nth(1)
            .and_then(|s| s.split('\'').next())
            .unwrap_or("?")
            .to_string();
        (format!("contract:{clause}"), function)
    } else if rendered.starts_with("error[index-out-of-bounds]:") {
        ("runtime-check".to_string(), "bounds".to_string())
    } else if rendered.starts_with("error[zero-division]:") {
        ("runtime-check".to_string(), "zero-division".to_string())
    } else {
        ("other".to_string(), rendered.lines().next().unwrap_or("").to_string())
    }
}

/// The rendered error text is part of the contract: show one full example in
/// the log so the milestone report can quote it.
#[test]
fn contract_violation_message_names_function_clause_and_expression() {
    let src = r#"
@requires(n >= 1)
@ensures(result == sum(i, 0, n, xs[i]))
def total(xs, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + xs[i]
        i = i + 1
    return acc

print(total([1.0, 2.0, 3.0], 3))
"#;
    // Inject the classic wrong-init bug by hand in the source.
    let bad = src.replace("acc = 0.0", "acc = 1.0");
    let interp = common::run_backend(&bad, Backend::Interp).unwrap_err();
    let vm = common::run_backend(&bad, Backend::Vm).unwrap_err();
    assert_eq!(interp, vm);
    assert!(interp.contains("contract-violation"), "{interp}");
    assert!(interp.contains("ensures #1 of 'total'"), "{interp}");
    assert!(interp.contains("result == sum(i, 0, n, xs[i]) is false"), "{interp}");
    assert!(interp.contains("test.bra:3:"), "{interp}");
    println!("{interp}");
}
