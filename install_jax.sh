#!/bin/bash
# Builds the JAX virtual environment at /workspace/jax_venv_mj331.
# The simulator is pinned to the versions official QC pins (mujoco 3.3.1,
# dm_control 1.0.28): newer MuJoCo resolves the stacked start of
# cube-quadruple task 3 differently, which changes the task. ogbench is
# 1.2.2 (same physics as QC's 1.1.2; needed for loading datasets by path).
set -e
# EGL/GL system libraries: env workers run MUJOCO_GL=egl, and dm_control
# (imported by the OGBench envs) needs libEGL even without rendering.
apt-get update -qq && apt-get install -y -qq libegl1 libgl1 libglvnd0
VENV=/workspace/jax_venv_mj331
python -m venv "$VENV"
"$VENV/bin/pip" install -U pip
"$VENV/bin/pip" install -U "jax[cuda12]"
"$VENV/bin/pip" install mujoco==3.3.1 gymnasium==1.4.0 numpy scipy requests \
    tqdm wandb pyyaml "elements>=3.17.0" ruamel.yaml \
    absl-py dm-env dm-tree glfw lxml protobuf pyopengl pyparsing setuptools
# --no-deps: dm_control's labmaze dependency has no wheels for new Pythons
# and OGBench does not use it.
"$VENV/bin/pip" install --no-deps dm_control==1.0.28 ogbench==1.2.2
MUJOCO_GL=egl "$VENV/bin/python" - <<'PY'
import jax, mujoco, ogbench
print('jax', jax.__version__, jax.devices())
ogbench.make_env_and_datasets('cube-quadruple-play-singletask-task3-v0',
                              env_only=True).reset()
assert mujoco.__version__ == '3.3.1', mujoco.__version__
print('mujoco', mujoco.__version__, '| cube env OK')
PY
echo "JAX venv ready at $VENV"
# bash install_jax.sh
