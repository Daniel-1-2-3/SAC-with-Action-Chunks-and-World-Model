#!/bin/bash
set -e

DATA=/workspace/ogbench_data
ENV=cube-triple-play-singletask-task5-v0

[ -f train_aqc.py ] || { echo "run this from the repository folder"; exit 1; }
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
for f in cube-triple-play-v0 cube-triple-play-v0-val; do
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

COMMON="--general.env_name=$ENV --general.num_offline_steps=1000000 --general.save_every=100000 --general.wandb_project=aqc-wm --seed=0"
OUT=/workspace/runs
OMP_NUM_THREADS=2 nohup python train_aqc.py $COMMON --general.run_name=t5_aqc_s0 --general.out_dir=$OUT/t5_aqc_s0 > t5_aqc_s0.log 2>&1 &
OMP_NUM_THREADS=2 nohup python train_aqc_wm.py $COMMON --general.run_name=t5_aqc_wm_s0 --general.out_dir=$OUT/t5_aqc_wm_s0 > t5_aqc_wm_s0.log 2>&1 &
sleep 60
tail -n 3 t5_*.log
