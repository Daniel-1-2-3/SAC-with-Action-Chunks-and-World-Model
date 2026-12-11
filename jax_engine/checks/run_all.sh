#!/bin/bash
# Runs every equivalence check in sequence inside the JAX venv and tees
# each output to /workspace/jax_checks/. Usage (pod):
#   cd ~/SAC-with-Action-Chunks-and-World-Model
#   nohup bash jax_engine/checks/run_all.sh > /workspace/jax_checks/all.log 2>&1 &
set -u
PY=${JAX_PY:-/workspace/jax_venv/bin/python}
OUT=${CHECK_OUT:-/workspace/jax_checks}
mkdir -p "$OUT"
cd "$(dirname "$0")/../.."
# Preflight: everything the checks import, checked up front so a missing
# package fails here with one clear message instead of mid-suite.
if ! "$PY" -c "import jax, torch, numpy, yaml, elements, ruamel.yaml, \
gymnasium, ogbench, mujoco" 2>/tmp/preflight_err; then
  echo "PREFLIGHT FAILED: the JAX venv is missing imports -- rerun"
  echo "  bash install_jax.sh"
  cat /tmp/preflight_err
  exit 1
fi
echo "preflight imports OK"
for c in e1_forward e2_gradients e3_one_update e4_sequence e5_selection \
         e6_bandit e7_replay e8_e9_b123 b1_env; do
  echo "=== $c ==="
  "$PY" "jax_engine/checks/$c.py" 2>&1 | tee "$OUT/$c.log" | tail -6
done
echo "=== e3 float64 (the E3 verdict per the ruling) ==="
E3_DTYPE=float64 "$PY" jax_engine/checks/e3_one_update.py 2>&1 \
  | tee "$OUT/e3_float64.log" | tail -3
echo "all check logs in $OUT"
