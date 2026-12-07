#!/bin/bash
set -e

DATA=/workspace/ogbench_data
ENV=cube-double-play-singletask-task4-v0

[ -f quick_test_aqc_wm.py ] || { echo "run this from the repository folder"; exit 1; }
git log --oneline -1
mountpoint -q /workspace || echo "WARNING: /workspace is not a mount point; checkpoints will not survive this pod"

pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
fi
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('GPU', torch.cuda.get_device_name(0))"

apt-get update
apt-get install -y libgl1-mesa-glx libglu1-mesa libosmesa6 libosmesa6-dev libegl1 libglx-mesa0 \
  || apt-get install -y libgl1 libglu1-mesa libosmesa6 libosmesa6-dev libegl1 libglx-mesa0

mkdir -p "$DATA" ~/.ogbench/data
for f in cube-double-play-v0 cube-double-play-v0-val; do
  if [ ! -s "$DATA/$f.npz" ]; then
    curl -fL -A "Mozilla/5.0" -o "$DATA/$f.npz.tmp" https://rail.eecs.berkeley.edu/datasets/ogbench/$f.npz
    mv "$DATA/$f.npz.tmp" "$DATA/$f.npz"
  fi
  ln -sf "$DATA/$f.npz" ~/.ogbench/data/$f.npz
done
python -c "
import ogbench
env, tr, va = ogbench.make_env_and_datasets('$ENV')
print('dataset OK', len(tr['terminals']), 'train transitions')
"

if [ -n "$WANDB_API_KEY" ]; then
  wandb login "$WANDB_API_KEY"
elif ! wandb login --verify >/dev/null 2>&1; then
  wandb login
fi

OMP_NUM_THREADS=2 nohup python quick_test_aqc_wm.py --general.env_name=$ENV \
  --general.wandb_project=aqc-wm --general.run_name=quick_aqc_wm \
  --general.out_dir=/workspace/quick_aqc_wm --seed=0 > quick_aqc_wm.log 2>&1 &
echo "quick test launched; tail -f quick_aqc_wm.log"
