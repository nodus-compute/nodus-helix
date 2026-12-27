#!/usr/bin/env bash
# Stage N3 verification: drop the EMITTED Rattle (rattle/emitted/*.rt, produced
# by `helix emit --rattle rattle/inputs/*.hx`) into a bootstrapped Rattle clone
# and verify it with the handoff's specs and proofs.
#
# Run ON the x86_64 Linux box, from the Helix repo root, after the Rattle
# bootstrap (see the stage-7 RUNBOOK):
#   RATTLE=/root/rattle PREP=/root/prep/rattle-helix-stage7 bash rattle/verify.sh
set -uo pipefail
cd "$(dirname "$0")/.."

RATTLE="${RATTLE:-/root/rattle}"
PREP="${PREP:-/root/prep/rattle-helix-stage7}"
HELIX_DIR="$RATTLE/rattle/helix"

if [ ! -x "$RATTLE/rattle/build/rattle" ]; then
  echo "rattle compiler not bootstrapped at $RATTLE/rattle/build/rattle" >&2
  exit 2
fi
if [ ! -d "$PREP/helixk" ]; then
  echo "handoff crate not found at $PREP/helixk" >&2
  exit 2
fi

echo "== box =="
hostname
uname -a
nproc
free -g | head -2

mkdir -p "$HELIX_DIR"
rm -rf "$HELIX_DIR/helixk" "$HELIX_DIR/emitted-inc"

echo "== install the handoff crate with the EMITTED lib.rt =="
cp -a "$PREP/helixk" "$HELIX_DIR/helixk"
cp rattle/emitted/kernels.rt "$HELIX_DIR/helixk/src/lib.rt"
diff -q rattle/golden/lib.rt "$HELIX_DIR/helixk/src/lib.rt" >/dev/null && echo "emitted lib.rt is byte-identical to the golden handoff source" || echo "emitted lib.rt differs from the golden handoff source (see diff above)"

echo "== build the emitted kernels library =="
cd "$RATTLE/rattle"
PASS=1
if bazel build //helix/helixk 2>&1 | tee /tmp/helix-emitted-kernels.log | tail -20; then
  echo "EMITTED KERNELS: VERIFIED (bazel build //helix/helixk succeeded)"
else
  echo "EMITTED KERNELS: OPEN GOALS / FAILED — see /tmp/helix-emitted-kernels.log"
  grep -E '^error|goal' /tmp/helix-emitted-kernels.log | head -20
  PASS=0
fi

echo "== build the emitted scalar inc =="
mkdir -p "$HELIX_DIR/emitted-inc/src"
cp "$OLDPWD/rattle/emitted/inc.rt" "$HELIX_DIR/emitted-inc/src/lib.rt"
cat > "$HELIX_DIR/emitted-inc/BUILD.bazel" <<'BUILD'
load("//bazel:rules.bzl", "rattle_library")

rattle_library(
    name = "emitted_inc",
    deps = ["//library/std"],
)
BUILD
if bazel build //helix/emitted-inc 2>&1 | tee /tmp/helix-emitted-inc.log | tail -10; then
  echo "EMITTED SCALAR inc: VERIFIED (bazel build //helix/emitted-inc succeeded)"
else
  echo "EMITTED SCALAR inc: OPEN GOALS / FAILED — see /tmp/helix-emitted-inc.log"
  grep -E '^error|goal' /tmp/helix-emitted-inc.log | head -20
  PASS=0
fi

if [ "$PASS" = 1 ]; then
  echo "RATTLE EMIT VERIFICATION: PASS — emitted Rattle verifies with the handoff's specs and proofs"
  exit 0
else
  echo "RATTLE EMIT VERIFICATION: FAIL — see above"
  exit 1
fi
