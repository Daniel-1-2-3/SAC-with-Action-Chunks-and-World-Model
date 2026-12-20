#!/bin/bash
# Builds the ROBOMIMIC JAX virtual environment at /workspace/jax_venv_rm.
# This is a SEPARATE venv from /workspace/jax_venv (the OGBench one):
# robosuite 1.5.x needs mujoco 3.3.1 while OGBench env creation needs
# mujoco 4.x, so the two stacks cannot share a venv. launch_robomimic.sh
# runs everything from this venv; the OGBench venv stays untouched.
#
# Pins, validated against the official QC stack (ColinQiyangLi/qc):
#   mujoco 3.3.1       the qc repo's requirements.txt pin; robosuite 1.5.x
#                      does NOT work with mujoco 4.x (joint-enum assert).
#   robosuite 1.5.1    the exact env_version recorded inside the v1.5
#                      dataset files' metadata.
#   robomimic 0.5.0    from the ARISE-Initiative/robomimic master branch
#                      (not on PyPI; the v1.5 DATASET_REGISTRY lives
#                      there). Installed --no-deps: its transformers==
#                      4.41.2 / diffusers==0.11.1 pins do not build or
#                      import on modern python/jax, and nothing in the
#                      engine's code path uses them; current releases
#                      satisfy the imports.
#   numpy >= 2.1       robosuite's install downgrades numpy to 1.26,
#                      which breaks jaxlib; restore it LAST. robosuite
#                      1.5.1 runs under numpy 2 (the port's bitwise
#                      equivalence checks passed on this exact stack).
set -e
VENV=/workspace/jax_venv_rm
python -m venv "$VENV"
"$VENV/bin/pip" install -U pip
"$VENV/bin/pip" install -U "jax[cuda12]"
"$VENV/bin/pip" install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"$VENV/bin/pip" install gymnasium numpy pyyaml wandb \
    "elements>=3.17.0" ruamel.yaml
"$VENV/bin/pip" install mujoco==3.3.1 robosuite==1.5.1
"$VENV/bin/pip" install h5py psutil termcolor tensorboardX egl_probe \
    imageio imageio-ffmpeg matplotlib tqdm tensorboard \
    "huggingface_hub==0.23.4" diffusers transformers
rm -rf /tmp/robomimic_master
git clone --depth 1 https://github.com/ARISE-Initiative/robomimic \
    /tmp/robomimic_master
"$VENV/bin/pip" install --no-deps /tmp/robomimic_master
"$VENV/bin/pip" install "numpy>=2.1"
"$VENV/bin/python" - <<'EOF'
import jax, torch
import mujoco, robosuite, robomimic
import robomimic.utils.env_utils, robomimic.utils.file_utils
print('robomimic', robomimic.__version__, '| robosuite',
      robosuite.__version__, '| mujoco', mujoco.__version__)
print('jax', jax.__version__, jax.devices())
print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())
assert not torch.cuda.is_available(), (
    'torch in the JAX venv must be CPU-only; a CUDA torch here can clobber '
    'or be clobbered by the jax[cuda12] CUDA libraries')
EOF
echo "robomimic JAX venv ready at $VENV"
# bash install_jax_rm.sh
