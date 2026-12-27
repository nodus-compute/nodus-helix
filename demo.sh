#!/usr/bin/env bash
# Helix end-to-end demo: every verification rung, honestly labeled.
#
#   L1 runtime-checked   helix run / helix run --vm / the mutation harness
#   L2 statically discharged   helix check (Z3)
#   L3 proof-assistant-refined   proofs/lean (Lean 4, no sorry)
#   L4 backend-trust boundary declared   helix emit (MLIR)
#
# Labels and their exact meanings live in THREAT_MODEL.md.
set -uo pipefail
cd "$(dirname "$0")"

# macOS with an unagreed Xcode license: fall back to the CommandLineTools
# SDK and linker so the build does not die in `xcrun`.
if ! cargo build -q -p helix-cli 2>/dev/null; then
  if [ -d /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk ]; then
    echo "(note: using CommandLineTools SDK/linker — Xcode license not agreed)"
    export SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
    export RUSTFLAGS="-C linker=/Library/Developer/CommandLineTools/usr/bin/cc -L ${HOMEBREW_PREFIX:-/opt/homebrew}/lib"
    cargo build -q -p helix-cli || exit 1
  else
    cargo build -p helix-cli || exit 1
  fi
fi
HELIX() { cargo run -q -p helix-cli -- "$@"; }

step() { printf '\n\033[1;36m== %s ==\033[0m\n' "$1"; }

step "1/7  L1 runtime floor — the evaluator runs the kernel, contracts enforced"
HELIX run examples/dot.hx || exit 1

step "2/7  L1 differential agreement — same program on the bytecode VM"
HELIX run --vm examples/dot.hx || exit 1

step "3/7  the compiler's view — helix dis (bytecode listing)"
HELIX dis examples/clamp.hx | head -14

step "4/7  L2 static discharge — Z3 labels: VERIFIED / CHECKED / UNSUPPORTED"
HELIX check examples/dot.hx || exit 1

step "5/7  L1 honesty gate — the mutation harness (seeded bugs must be caught)"
cargo test -q -p helix-core --test mutation_harness 2>&1 | tail -2

step "6/7  L3 machine-checked refinement — Lean 4, no sorry, mutant caught"
if command -v lake >/dev/null 2>&1; then
  (cd proofs/lean && lake build >/dev/null 2>&1) || { echo "lake build failed"; exit 1; }
  TMP_AX="/tmp/helix-axioms-$$.lean"
  printf 'import MutantCheck\n#print axioms vm_refines_eval_bounded\n#print axioms mutant_breaks_refinement\n' > "$TMP_AX"
  (cd proofs/lean && lake env lean "$TMP_AX")
  rm -f "$TMP_AX"
else
  echo "(lake not found — skipping the Lean rung; see proofs/lean/README.md)"
fi

step "7/7  L4 declared boundary — helix emit, parsed by mlir-opt"
OUT="/tmp/helix-emit-$$.mlir"
HELIX emit examples/clamp.hx > "$OUT" || exit 1
head -9 "$OUT"
if command -v mlir-opt >/dev/null 2>&1; then
  mlir-opt "$OUT" -o /dev/null && echo "mlir-opt: parse + verify OK"
  mlir-opt "$OUT" --canonicalize -o /dev/null && echo "mlir-opt --canonicalize: OK"
elif [ -x /opt/homebrew/opt/llvm/bin/mlir-opt ]; then
  /opt/homebrew/opt/llvm/bin/mlir-opt "$OUT" -o /dev/null && echo "mlir-opt (homebrew llvm): parse + verify OK"
  /opt/homebrew/opt/llvm/bin/mlir-opt "$OUT" --canonicalize -o /dev/null && echo "mlir-opt --canonicalize: OK"
else
  echo "(mlir-opt not found — emitted file kept at $OUT; parse it with any MLIR toolchain)"
fi

printf '\nDone. Rung meanings: THREAT_MODEL.md. Emitted boundary: the header of the emitted file.\n'
