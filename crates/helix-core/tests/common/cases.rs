//! The shared mutation corpus: kernel cases and their typed AST mutations.
//! Used by the mutation harness and by the cross-tool (mypy/pyright) runner.

use helix_core::ast::Program;
use helix_core::error::ClauseKind;
use helix_core::mutate::{self, Catch, Mutation, MutationClass};

pub struct KernelCase {
    pub file: &'static str,
    pub kernel: &'static str,
    pub mutations: Vec<Mutation>,
}

pub fn cases() -> Vec<KernelCase> {
    use Catch::{Contract, RuntimeCheck, Slip};
    use helix_core::ast::BinOp;
    use MutationClass as MC;
    vec![
        KernelCase {
            file: "dot.hx",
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
                    apply: |k| mutate::flip_cmp_in_first_while(k, BinOp::Lt, BinOp::Gt),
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
                Mutation {
                    name: "loop bound i < n -> i < n+1 (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 0, 1),
                },
                Mutation {
                    name: "loop bound i < n -> i < n-2 (skips last two)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_while_bound_at(k, 0, -2),
                },
                Mutation {
                    name: "loop bound i < n -> i <= n (reads past the end)",
                    class: MC::FlippedComparison,
                    expect: RuntimeCheck,
                    apply: |k| mutate::flip_cmp_in_while_at(k, 0, BinOp::Lt, BinOp::Le),
                },
                Mutation {
                    name: "accumulator init 0.0 -> 2.0",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_init_at(k, "acc", 2),
                },
                Mutation {
                    name: "accumulator update + -> -",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_arith_in_assign(k, "acc", BinOp::Add, BinOp::Sub),
                },
                Mutation {
                    name: "accumulator update + -> *",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_arith_in_assign(k, "acc", BinOp::Add, BinOp::Mul),
                },
                Mutation {
                    name: "b[i] -> b[i+1] (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "b", 0, 1),
                },
                Mutation {
                    name: "stride i = i + 1 -> i + 2 (skips elements)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_stride_at(k, 0),
                },
                Mutation {
                    name: "float literal 0.0 -> 0.5 (wrong init)",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_float_literal_at(k, 0, 0.5),
                },
                Mutation {
                    name: "loop condition negated (loop never runs)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::negate_while_cond_at(k, 0),
                },
                Mutation {
                    name: "counter init 0 -> 1 (skips first element)",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_return_int(k, 1),
                },
                Mutation {
                    name: "a[i] -> a[i-1] (negative index at i=0)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "a", 0, -1),
                },
                Mutation {
                    name: "b[i] -> b[i-1] (negative index at i=0)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "b", 0, -1),
                },
            ],
        },
        KernelCase {
            file: "matmul.hx",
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
                    apply: |k| mutate::flip_cmp_in_first_while(k, BinOp::Lt, BinOp::Gt),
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
                Mutation {
                    name: "row bound r < n -> r < n+1 (reads past the rows)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 0, 1),
                },
                Mutation {
                    name: "col bound c < n -> c < n-1 (skips last column)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_while_bound_at(k, 1, -1),
                },
                Mutation {
                    name: "col bound c < n -> c < n+1 (writes past the row)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 1, 1),
                },
                Mutation {
                    name: "k bound k < n -> k < n-1 (skips last product)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_while_bound_at(k, 2, -1),
                },
                Mutation {
                    name: "k bound k < n -> k < n+1 (reads past the row)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 2, 1),
                },
                Mutation {
                    name: "k bound k < n -> k <= n (reads past the row)",
                    class: MC::FlippedComparison,
                    expect: RuntimeCheck,
                    apply: |k| mutate::flip_cmp_in_while_at(k, 2, BinOp::Lt, BinOp::Le),
                },
                Mutation {
                    name: "cell accumulator init 0.0 -> 1.0 (bump_init_at)",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_init_at(k, "cell", 1),
                },
                Mutation {
                    name: "cell update + -> -",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_arith_in_assign(k, "cell", BinOp::Add, BinOp::Sub),
                },
                Mutation {
                    name: "cell update + -> *",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_arith_in_assign(k, "cell", BinOp::Add, BinOp::Mul),
                },
                Mutation {
                    name: "A[r][k] -> A[r][k+1] (reads past the row)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_second_index_at(k, "A", 0, 1),
                },
                Mutation {
                    name: "B[k][c] -> B[k+1][c] (reads past the rows)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "B", 0, 1),
                },
                Mutation {
                    name: "row stride r = r + 1 -> r + 2 (skips rows)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_stride_at(k, 0),
                },
                Mutation {
                    name: "col stride c = c + 1 -> c + 2 (skips columns)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_stride_at(k, 1),
                },
                Mutation {
                    name: "k stride k = k + 1 -> k + 2 (skips products)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_stride_at(k, 2),
                },
                Mutation {
                    name: "cell init float 0.0 -> 0.5",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_float_literal_at(k, 1, 0.5),
                },
                Mutation {
                    name: "row loop condition negated (result stays empty)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::negate_while_cond_at(k, 0),
                },
                Mutation {
                    name: "B[k][c] -> B[k][c+1] (reads past the row)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_second_index_at(k, "B", 0, 1),
                },
                Mutation {
                    name: "row[c] = cell -> cell * 2.0",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::scale_index_assign_at(k, "row", 0, 2.0),
                },
            ],
        },
        KernelCase {
            file: "softmax.hx",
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
                    apply: |k| mutate::swap_first_operand_order(k, BinOp::Sub),
                },
                Mutation {
                    name: "output loop bound flipped (i < n -> i > n)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_while_at(k, 2, BinOp::Lt, BinOp::Gt),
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
                    apply: |k| mutate::flip_cmp_in_while_at(k, 0, BinOp::Lt, BinOp::Le),
                },
                Mutation {
                    name: "xs[i] -> xs[i+1] in the max scan (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::first_index_in_first_while_plus_one(k),
                },
                Mutation {
                    name: "max-scan bound i < n -> i < n+1 (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 0, 1),
                },
                Mutation {
                    name: "sum loop bound i < n -> i < n+1 (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 1, 1),
                },
                Mutation {
                    name: "sum loop bound i < n -> i <= n (reads past the end)",
                    class: MC::FlippedComparison,
                    expect: RuntimeCheck,
                    apply: |k| mutate::flip_cmp_in_while_at(k, 1, BinOp::Lt, BinOp::Le),
                },
                Mutation {
                    name: "output loop skips last element (i < n -> i < n-1)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_while_bound_at(k, 2, -1),
                },
                Mutation {
                    name: "output loop bound i < n -> i < n+1 (writes past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 2, 1),
                },
                Mutation {
                    name: "denominator init 0.0 -> 1.0 (bump_init_at)",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_init_at(k, "s", 1),
                },
                Mutation {
                    name: "denominator init float 0.0 -> 0.5",
                    class: MC::WrongInit,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_float_literal_at(k, 0, 0.5),
                },
                Mutation {
                    name: "sum update + -> -",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_arith_in_assign(k, "s", BinOp::Add, BinOp::Sub),
                },
                Mutation {
                    name: "sum update + -> * (s stays 0.0 -> zero division)",
                    class: MC::SwappedOperands,
                    expect: RuntimeCheck,
                    apply: |k| mutate::flip_arith_in_assign(k, "s", BinOp::Add, BinOp::Mul),
                },
                Mutation {
                    name: "output division swapped: exp/s -> s/exp",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::swap_operands_at(k, BinOp::Div, 0),
                },
                Mutation {
                    name: "xs[i] -> xs[i+1] in the sum loop (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "xs", 1, 1),
                },
                Mutation {
                    name: "sum stride i = i + 1 -> i + 2 (skips elements)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_stride_at(k, 1),
                },
                Mutation {
                    name: "output stride i = i + 1 -> i + 2 (leaves zeros)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_stride_at(k, 2),
                },
                Mutation {
                    name: "sum loop condition negated (s stays 0.0 -> zero division)",
                    class: MC::FlippedComparison,
                    expect: RuntimeCheck,
                    apply: |k| mutate::negate_while_cond_at(k, 1),
                },
                Mutation {
                    name: "xs[i] -> xs[i+1] in the output loop (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "xs", 4, 1),
                },
                Mutation {
                    name: "out[i] = exp/s -> exp/s * 2.0",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::scale_index_assign_at(k, "out", 0, 2.0),
                },
            ],
        },
        KernelCase {
            file: "bsearch.hx",
            kernel: "bsearch",
            mutations: vec![
                Mutation {
                    name: "loop bound flipped (lo < hi -> lo > hi)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_first_while(k, BinOp::Lt, BinOp::Gt),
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
                Mutation {
                    name: "hi = mid -> mid - 1 (skips the midpoint)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::wrap_assign_at(k, "hi", 1, -1),
                },
                Mutation {
                    name: "loop bound lo < hi -> lo < hi - 1 (misses the last gap)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_while_bound_at(k, 0, -1),
                },
                Mutation {
                    name: "post-loop check a[lo] == target -> != target",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_if_at(k, 1, BinOp::Eq, BinOp::Ne),
                },
                Mutation {
                    name: "branch comparison xs[mid] < key -> <= key",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_if_at(k, 0, BinOp::Lt, BinOp::Le),
                },
                Mutation {
                    name: "branch comparison a[mid] < target -> <= target",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_if_at(k, 0, BinOp::Lt, BinOp::Le),
                },
                Mutation {
                    name: "if/else branches swapped (lo/hi updates exchanged)",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::swap_if_branches_at(k, 0),
                },
                Mutation {
                    name: "a[mid] -> a[mid+1] in the first branch (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "a", 0, 1),
                },
                Mutation {
                    name: "a[mid] -> a[mid+1] in the second branch (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "a", 1, 1),
                },
                Mutation {
                    name: "miss sentinel -1 -> -2 (contract does not pin the sentinel)",
                    class: MC::WrongInit,
                    expect: Slip,
                    apply: |k| mutate::bump_return_literal(k, -1),
                },
                Mutation {
                    name: "loop condition negated (never searches)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::negate_while_cond_at(k, 0),
                },
                Mutation {
                    name: "hi = mid -> mid - 1 (skips the midpoint)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::wrap_assign_at(k, "hi", 1, -1),
                },
            ],
        },
        KernelCase {
            file: "relu.hx",
            kernel: "relu",
            mutations: vec![
                Mutation {
                    name: "branch comparison flipped (x < 0 -> x > 0)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_first_if(k, BinOp::Lt, BinOp::Gt),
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
                Mutation {
                    name: "loop bound i < n -> i < n+1 (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 0, 1),
                },
                Mutation {
                    name: "loop bound i < n -> i < n-2 (skips last two)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_while_bound_at(k, 0, -2),
                },
                Mutation {
                    name: "branch comparison x < 0 -> x >= 0",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_cmp_in_first_if(k, BinOp::Lt, BinOp::Ge),
                },
                Mutation {
                    name: "xs[i] -> xs[i+1] in the else branch (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "xs", 1, 1),
                },
                Mutation {
                    name: "stride i = i + 1 -> i + 2 (leaves zeros)",
                    class: MC::OffByOne,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::bump_stride_at(k, 0),
                },
                Mutation {
                    name: "loop condition negated (out stays all zeros)",
                    class: MC::FlippedComparison,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::negate_while_cond_at(k, 0),
                },
                Mutation {
                    name: "if/else branches swapped (relu becomes -relu)",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::swap_if_branches_at(k, 0),
                },
                Mutation {
                    name: "else branch out[i] = xs[i] -> xs[i] * 2.0",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::scale_index_assign_at(k, "out", 1, 2.0),
                },
            ],
        },
        KernelCase {
            file: "under_contracted.hx",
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
                    apply: |k| mutate::flip_cmp_in_first_while(k, BinOp::Lt, BinOp::Gt),
                },
                Mutation {
                    name: "accumulator update + -> - (negative mean is caught)",
                    class: MC::SwappedOperands,
                    expect: Contract(ClauseKind::Ensures),
                    apply: |k| mutate::flip_arith_in_assign(k, "acc", BinOp::Add, BinOp::Sub),
                },
                Mutation {
                    name: "accumulator update + -> * (slips by design)",
                    class: MC::SwappedOperands,
                    expect: Slip,
                    apply: |k| mutate::flip_arith_in_assign(k, "acc", BinOp::Add, BinOp::Mul),
                },
                Mutation {
                    name: "accumulator init 0.0 -> 2.0 (slips by design)",
                    class: MC::WrongInit,
                    expect: Slip,
                    apply: |k| mutate::bump_init_at(k, "acc", 2),
                },
                Mutation {
                    name: "stride i = i + 1 -> i + 2 (slips by design)",
                    class: MC::OffByOne,
                    expect: Slip,
                    apply: |k| mutate::bump_stride_at(k, 0),
                },
                Mutation {
                    name: "return acc / n -> n / acc (slips by design)",
                    class: MC::SwappedOperands,
                    expect: Slip,
                    apply: |k| mutate::swap_operands_at(k, BinOp::Div, 0),
                },
                Mutation {
                    name: "loop condition negated (returns 0.0, slips by design)",
                    class: MC::FlippedComparison,
                    expect: Slip,
                    apply: |k| mutate::negate_while_cond_at(k, 0),
                },
                Mutation {
                    name: "counter init 0 -> 1 (skips first element, slips)",
                    class: MC::WrongInit,
                    expect: Slip,
                    apply: |k| mutate::bump_return_int(k, 1),
                },
                Mutation {
                    name: "loop bound i < n -> i < n+1 (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_while_bound_at(k, 0, 1),
                },
                Mutation {
                    name: "xs[i] -> xs[i+1] (reads past the end)",
                    class: MC::BoundsViolation,
                    expect: RuntimeCheck,
                    apply: |k| mutate::bump_index_at(k, "xs", 0, 1),
                },
            ],
        },
    ]
}

