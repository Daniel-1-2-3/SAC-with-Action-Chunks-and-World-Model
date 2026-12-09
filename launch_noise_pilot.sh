#!/bin/bash
set -e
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
if [ -n "$WANDB_API_KEY" ]; then
  wandb login "$WANDB_API_KEY"
elif ! wandb login --verify >/dev/null 2>&1; then
  wandb login
fi
mountpoint -q /workspace || echo "WARNING: /workspace is not a mount point"
P=/workspace/noise_pilot
T=$P/timings.txt
mkdir -p $P
for S in 0.00 0.05 0.10 0.20 0.30; do
  mkdir -p $P/sigma$S
  ( if [ ! -s $P/sigma$S/cube-double-play-v0.npz ]; then
      t0=$(date +%s)
      OMP_NUM_THREADS=1 python collect_noisy_data.py --env_name=cube-double-v0 \
        --save_path=$P/sigma$S/cube-double-play-v0.npz --num_episodes=50 \
        --max_episode_steps=1001 --dataset_type=play --execution_sigma=$S \
        > $P/sigma$S/collect.log 2>&1
      echo "collect_$S $(( $(date +%s) - t0 )) seconds" >> $T
    fi
    OMP_NUM_THREADS=1 python measure_luck.py --dataset_folder=$P/sigma$S \
      --env_name=cube-double-play-singletask-v0 --execution_sigma=$S \
      > $P/sigma$S/luck.log 2>&1 ) &
done
wait
python - <<'EOF'
import json
pilot = '/workspace/noise_pilot'
timings = {}
for line in open(f'{pilot}/timings.txt'):
    parts = line.split()
    if parts[0].startswith('collect_'):
        timings[parts[0].split('_')[1]] = int(parts[1])
print(f'{"sigma":>6} {"reward luck mean/p99":>22} {"end-state cubes p50/p90 [mm]":>29} '
      f'{"completion":>11} {"s per 100k":>11}')
for level in ['0.00', '0.05', '0.10', '0.20', '0.30']:
    luck = json.load(open(f'{pilot}/sigma{level}/luck.json'))
    collection = json.load(open(
        f'{pilot}/sigma{level}/cube-double-play-v0-collection.json'))
    moving = luck['cube_moving_windows']
    reward_luck = moving['reward_luck']
    cubes = moving['end_state_luck_cubes_m']
    seconds = timings.get(level)
    per_100k = f'{seconds * 100000 / collection["total_steps"]:.0f}' \
        if seconds else 'cached'
    print(f'{level:>6} {reward_luck["mean"]:+.4f} / {reward_luck["p99"]:+.4f}'
          f'{cubes["p50"] * 1000:>15.1f} / {cubes["p90"] * 1000:.1f}'
          f'{collection["completion_rate"]:>12.3f} {per_100k:>11}')
EOF
