#!/usr/bin/env bash
# Stage N2 differential: run the EMITTED Triton kernels (gpu/emitted/*.py,
# produced by `helix emit --triton examples/<kernel>.hx`) on this box's GPU
# and compare against the Helix VM reference outputs in gpu/reference/.
# Run this ON the GPU box from the repo root.
#
# Claim under test (see gpu/README.md):
#   * elementwise (relu): BYTE-IDENTICAL to the Helix VM;
#   * reductions (dot, softmax, matmul): tolerance comparison only — GPU
#     reductions reorder floating-point adds, so bit-exactness is NOT claimed.
set -uo pipefail
cd "$(dirname "$0")/.."

echo "== box =="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || exit 2
python3 -c 'import torch, triton; print("torch", torch.__version__, "| triton", triton.__version__, "| cuda", torch.version.cuda)'

PASS=1
compare_tolerance() {
  python3 - "$1" "$2" <<'PY'
import ast, sys
got = ast.literal_eval(open(sys.argv[1]).read().strip())
ref = ast.literal_eval(open(sys.argv[2]).read().strip())

def flat(v):
    if isinstance(v, list):
        out = []
        for e in v:
            out.extend(flat(e))
        return out
    return [v]

g, r = flat(got), flat(ref)
if len(g) != len(r):
    print(f"  length mismatch: got {len(g)} ref {len(r)}")
    sys.exit(1)
worst = 0.0
for a, b in zip(g, r):
    denom = max(abs(a), abs(b), 1e-300)
    worst = max(worst, abs(a - b) / denom)
print(f"  max relative error: {worst:.3e}")
sys.exit(0 if worst < 1e-12 else 1)
PY
}

for kernel in relu dot softmax matmul; do
  for case in fixed random; do
    echo "== $kernel ($case): emitted Triton kernel vs Helix VM reference =="
    python3 "gpu/emitted/${kernel}_triton.py" "gpu/triton_inputs/${kernel}_${case}.txt" > "/tmp/helix-triton-${kernel}-${case}.txt" || { echo "  RUN FAILED"; PASS=0; continue; }
    ref="gpu/reference/${kernel}_triton_${case}.expected"
    if [ "$kernel" = "relu" ]; then
      if diff -q "$ref" "/tmp/helix-triton-${kernel}-${case}.txt" >/dev/null; then
        echo "  elementwise differential: BYTE-IDENTICAL"
      else
        echo "  elementwise differential: MISMATCH"; PASS=0
        diff -u "$ref" "/tmp/helix-triton-${kernel}-${case}.txt" | head -10
      fi
    else
      if compare_tolerance "/tmp/helix-triton-${kernel}-${case}.txt" "$ref"; then
        echo "  reduction differential: TOLERANCE-AGREE (not byte-identical; reduction order differs)"
      else
        echo "  reduction differential: MISMATCH"; PASS=0
      fi
    fi
  done
done

if [ "$PASS" = 1 ]; then
  echo "TRITON DIFFERENTIAL: PASS — elementwise byte-identical; reductions agree within 1e-12 relative error"
  exit 0
else
  echo "TRITON DIFFERENTIAL: FAIL — see above"
  exit 1
fi
