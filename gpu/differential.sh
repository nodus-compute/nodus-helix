#!/usr/bin/env bash
# Stage 6 differential: run the pilot Triton kernels on this box's GPU and
# compare byte-for-byte against the Helix VM reference outputs committed in
# gpu/reference/. Run this ON the GPU box from the repo root.
set -uo pipefail
cd "$(dirname "$0")/.."

echo "== box =="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || exit 2
python3 -c 'import torch, triton; print("torch", torch.__version__, "| triton", triton.__version__, "| cuda", torch.version.cuda)'

PASS=1
echo "== run: Triton fp64 elementwise relu (hand-written bridge, not emitted code) =="
python3 gpu/pilot_relu.py > /tmp/helix-gpu-fixed.txt || PASS=0
echo "fixed input (examples/relu.hx):"
cat /tmp/helix-gpu-fixed.txt
if diff -u gpu/reference/relu.expected /tmp/helix-gpu-fixed.txt; then
  echo "  fixed-input differential: BYTE-IDENTICAL"
else
  echo "  fixed-input differential: MISMATCH"; PASS=0
fi

if [ -f gpu/random_inputs.txt ]; then
  python3 gpu/pilot_relu.py gpu/random_inputs.txt > /tmp/helix-gpu-random.txt || PASS=0
  echo "randomized input (4096 seeded doubles, seed 20261227):"
  head -c 120 /tmp/helix-gpu-random.txt; echo " ..."
  if diff -q gpu/reference/relu_random.expected /tmp/helix-gpu-random.txt >/dev/null; then
    echo "  randomized differential (4096): BYTE-IDENTICAL"
  else
    echo "  randomized differential (4096): MISMATCH"
    diff -u gpu/reference/relu_random.expected /tmp/helix-gpu-random.txt | head -10
    PASS=0
  fi
fi

if [ "$PASS" = 1 ]; then
  echo "DIFFERENTIAL: BYTE-IDENTICAL — GPU output matches the Helix VM on the pilot kernel(s)"
  exit 0
else
  echo "DIFFERENTIAL: MISMATCH — see above"
  exit 1
fi
