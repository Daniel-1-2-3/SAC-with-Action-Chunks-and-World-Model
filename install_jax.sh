#!/bin/bash
# Builds the JAX virtual environment at /workspace/jax_venv. JAX never goes
# in the training environment: jax[cuda12] wheels have replaced torch's CUDA
# libraries before. The torch installed HERE is CPU-only, present only so
# the PyTorch-vs-JAX equivalence checks can run inside this venv without
# touching the training env's GPU torch.
set -e
# EGL/GL system libraries: env workers run MUJOCO_GL=egl, and dm_control
# (imported by the OGBench envs) needs libEGL even without rendering.
apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglvnd0
VENV=/workspace/jax_venv
python -m venv "$VENV"
"$VENV/bin/pip" install -U pip
"$VENV/bin/pip" install -U "jax[cuda12]"
"$VENV/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install gymnasium ogbench mujoco numpy pyyaml wandb \
    "elements>=3.17.0" ruamel.yaml
"$VENV/bin/python" - <<'EOF'
import jax, torch
print('jax', jax.__version__, jax.devices())
print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())
assert not torch.cuda.is_available(), (
    'torch in the JAX venv must be CPU-only; a CUDA torch here can clobber '
    'or be clobbered by the jax[cuda12] CUDA libraries')
EOF
echo "JAX venv ready at $VENV"
# bash install_jax.sh
