#!/bin/bash
set -e

DATA=/workspace/ogbench_data
ENV=cube-triple-play-singletask-task4-v0

[ -f train_combined.py ] || { echo "run this from the repository folder"; exit 1; }
git log --oneline -1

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

rm -rf /workspace/smoke/gpu_tree
OMP_NUM_THREADS=2 python train_tree_explore.py --general.env_name=$ENV --general.wandb_mode=disabled \
  --general.num_offline_steps=2000 --general.num_online_steps=6000 --general.start_training=1000 \
  --general.eval_every=3000 --general.eval_episodes=2 --tree.bandit=False \
  --general.out_dir=/workspace/smoke/gpu_tree --seed=0
python -c "
import json, statistics
ms = [json.loads(l)['select/tree_milliseconds'] for l in open('/workspace/smoke/gpu_tree/metrics.jsonl') if 'select/tree_milliseconds' in l]
print('tree milliseconds: median', round(statistics.median(ms[1:] or ms), 2), 'over', len(ms), 'logs')
"
rm -f /workspace/smoke/gpu_tree/*.pt

CKPT=$(find /workspace -name "model_*.pt" -path "*explore*" -not -path "/workspace/smoke/*" 2>/dev/null | head -1)
if [ -n "$CKPT" ]; then
  python scripts/check_tree_drift.py --model_ckpt "$CKPT" --env_name $ENV --num_dyn 4 --depth 4 --windows 1024
fi

COMMON="--general.env_name=$ENV --general.num_offline_steps=1000000 --seed=0"
OUT=runs/seed-task-testing
OMP_NUM_THREADS=2 nohup python train_combined.py $COMMON --general.run_name=t4_combined_s0 --general.out_dir=$OUT/t4_combined_s0 > t4_combined_s0.log 2>&1 &
OMP_NUM_THREADS=2 nohup python train_tree_explore.py $COMMON --general.run_name=t4_tree_explore_s0 --general.out_dir=$OUT/t4_tree_explore_s0 > t4_tree_explore_s0.log 2>&1 &
OMP_NUM_THREADS=2 nohup python train_tree_switch.py $COMMON --general.run_name=t4_tree_switch_s0 --general.out_dir=$OUT/t4_tree_switch_s0 > t4_tree_switch_s0.log 2>&1 &
OMP_NUM_THREADS=2 nohup python train_tree_explore.py --tree.depth=1 $COMMON --general.run_name=t4_tree_depth1_s0 --general.out_dir=$OUT/t4_tree_depth1_s0 > t4_tree_depth1_s0.log 2>&1 &
sleep 60
tail -n 3 t4_*.log