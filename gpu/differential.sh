#!/usr/bin/env bash
# Stage 6 differential: run the pilot Triton kernel on this box's GPU and
# compare byte-for-byte against the Helix VM reference output committed in
# gpu/reference/. Run this ON the Lambda box from the repo root.
set -uo pipefail
cd "$(dirname "$0")/.."

echo "== box =="
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || exit 2
python3 -c 'import torch, triton; print("torch", torch.__version__, "| triton", triton.__version__, "| cuda", torch.version.cuda)'

echo "== run: Triton fp64 elementwise relu (hand-written bridge, not emitted code) =="
python3 gpu/pilot_relu.py > /tmp/helix-gpu-actual.txt
rc=$?
if [ $rc -ne 0 ]; then echo "pilot run FAILED (rc=$rc)"; exit $rc; fi
cat /tmp/helix-gpu-actual.txt

echo "== compare vs VM reference =="
if diff -u gpu/reference/relu.expected /tmp/helix-gpu-actual.txt; then
  echo "DIFFERENTIAL: BYTE-IDENTICAL — GPU output matches the Helix VM on the pilot kernel"
else
  echo "DIFFERENTIAL: MISMATCH — see the diff above"
  exit 1
fi
