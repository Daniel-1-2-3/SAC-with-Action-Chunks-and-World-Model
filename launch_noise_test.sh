#!/bin/bash
set -e
[ -n "$2" ] || { echo "usage: bash launch_noise_test.sh SIGMA_A SIGMA_B"; exit 1; }
SIGMA_A=$(printf '%.2f' "$1")
SIGMA_B=$(printf '%.2f' "$2")
ENV=${ENV:-cube-double-play-singletask-task1-v0}
[ -f train_combined.py ] || { echo "run this from the repository folder"; exit 1; }
git log --oneline -1
mountpoint -q /workspace || echo "WARNING: /workspace is not a mount point"
DATA=/workspace/noise_data
RUNS=/workspace/noise_runs
mkdir -p $DATA $RUNS

for S in 0.00 $SIGMA_A $SIGMA_B; do
  mkdir -p $DATA/sigma$S
  if [ ! -s $DATA/sigma$S/cube-double-play-v0-val.npz ]; then
    OMP_NUM_THREADS=1 nohup python collect_noisy_data.py --env_name=cube-double-v0 \
      --save_path=$DATA/sigma$S/cube-double-play-v0.npz --num_episodes=1000 \
      --max_episode_steps=1001 --dataset_type=play --execution_sigma=$S \
      > $DATA/sigma$S/collect.log 2>&1 &
  fi
done
wait

python - "$ENV" "$DATA/sigma0.00" <<'EOF'
import sys

import numpy as np
import ogbench

from helpers.ogbench_methods import OGBenchMethods

env_name, recollected_folder = sys.argv[1], sys.argv[2]
official_train, official_val = OGBenchMethods.ensure_datasets(env_name)
ours_train, ours_val = OGBenchMethods.ensure_datasets(env_name,
                                                      recollected_folder)
problems = []
for label, official_path, ours_path in [('train', official_train, ours_train),
                                        ('val', official_val, ours_val)]:
    official = np.load(official_path)
    ours = np.load(ours_path)
    if sorted(official.keys()) != sorted(ours.keys()):
        problems.append(f'{label}: fields {sorted(ours.keys())} != official '
                        f'{sorted(official.keys())}')
        continue
    for key in official:
        if official[key].dtype != ours[key].dtype:
            problems.append(f'{label} {key}: dtype {ours[key].dtype} != '
                            f'{official[key].dtype}')
        if official[key].shape != ours[key].shape:
            problems.append(f'{label} {key}: shape {ours[key].shape} != '
                            f'{official[key].shape}')
    if 'terminals' in official and not np.array_equal(
            np.flatnonzero(official['terminals']),
            np.flatnonzero(ours['terminals'])):
        problems.append(f'{label}: episode boundaries differ from official')
environment = ogbench.make_env_and_datasets(env_name, env_only=True)
official_set, _ = ogbench.make_env_and_datasets(
    env_name, dataset_only=True, cur_env=environment)
ours_set, _ = ogbench.make_env_and_datasets(
    env_name, dataset_path=ours_train, dataset_only=True, cur_env=environment)
for name, dataset in [('official', official_set), ('recollected', ours_set)]:
    values = np.unique(dataset['rewards'])
    success = float((dataset['rewards'] == 0).mean())
    print(f'{name}: reward values {values} mean {dataset["rewards"].mean():.4f} '
          f'success-state fraction {success:.4f} '
          f'mask-rule ok {bool(((dataset["masks"] == 0) == (dataset["rewards"] == 0)).all())}')
if not np.array_equal(np.unique(official_set['rewards']),
                      np.unique(ours_set['rewards'])):
    problems.append('relabelled reward value sets differ')
if problems:
    print('RECOLLECTED SIGMA-0 DATASET DOES NOT MATCH THE OFFICIAL ONE:')
    for problem in problems:
        print(' -', problem)
    print('stopping before any training')
    sys.exit(1)
print('sigma-0 dataset matches the official structure')
EOF

CHECK="--general.env_name=$ENV --general.dataset_path=$DATA/sigma0.00 \
  --noise.execution_sigma=0.00 --seed=0 --general.num_offline_steps=2000 \
  --general.num_online_steps=0 --general.eval_every=100000 \
  --general.wandb_mode=disabled"
t0=$(date +%s)
OMP_NUM_THREADS=2 python train_combined.py $CHECK \
  --general.out_dir=$RUNS/engine_check_old_a > $RUNS/engine_check_old_a.log 2>&1
old_a=$(( $(date +%s) - t0 ))
t0=$(date +%s)
OMP_NUM_THREADS=2 python train_combined.py $CHECK \
  --general.out_dir=$RUNS/engine_check_old_b > $RUNS/engine_check_old_b.log 2>&1
old_b=$(( $(date +%s) - t0 ))
t0=$(date +%s)
OMP_NUM_THREADS=2 python fast_combined.py $CHECK --engine.seeds=0 \
  --general.out_dir=$RUNS/engine_check_fast > $RUNS/engine_check_fast.log 2>&1
fast=$(( $(date +%s) - t0 ))
echo "seconds per 10000 steps: old $(( (old_a + old_b) * 5 / 2 ))  fast $(( fast * 5 ))"
ENGINE=$(python - "$RUNS" <<'EOF'
import json
import sys
runs_root = sys.argv[1]
def series(path):
    rows = {}
    for line in open(path):
        row = json.loads(line)
        if 'sac/critic_loss' in row:
            rows[row['step']] = (row['sac/critic_loss'], row['sac/critic_q'])
    return rows
old_a = series(f'{runs_root}/engine_check_old_a/metrics.jsonl')
old_b = series(f'{runs_root}/engine_check_old_b/metrics.jsonl')
fast = series(f'{runs_root}/engine_check_fast/s0/metrics.jsonl')
inside = True
degenerate = True
for step in (500, 1000, 2000):
    for index, name in enumerate(('critic_loss', 'critic_q')):
        low = min(old_a[step][index], old_b[step][index])
        high = max(old_a[step][index], old_b[step][index])
        if high > low:
            degenerate = False
        value = fast[step][index]
        print(f'step {step} {name}: old [{low:.5f}, {high:.5f}] '
              f'fast {value:.5f}', file=sys.stderr)
        if not (low <= value <= high):
            inside = False
if degenerate:
    inside = all(abs(fast[step][index] - old_a[step][index])
                 <= 0.02 * max(abs(old_a[step][index]), 1e-8)
                 for step in (500, 1000, 2000) for index in (0, 1))
    print('old runs identical; using a 2% relative tolerance instead',
          file=sys.stderr)
print('fast' if inside else 'old')
EOF
)
echo "engine: $ENGINE (fast is used only if its critic loss and mean Q at steps 500, 1000, 2000 fall within the two old runs' spread; details above)"
if [ "$ENGINE" = fast ]; then
  SEEDS=1,2,3,4,5
  SEEDLIST="1 2 3 4 5"
else
  SEEDS=1,2,3
  SEEDLIST="1 2 3"
fi
echo "seeds: $SEEDLIST"

TRAIN="--general.env_name=$ENV --general.num_offline_steps=1000000 \
  --general.num_online_steps=0 --general.eval_every=100000 \
  --general.eval_episodes=20 --general.offline_save_every=100000 \
  --general.upload_checkpoints=True --general.wandb_project=noise-test \
  --general.wandb_mode=online"
FINAL="--general.env_name=$ENV --general.wandb_mode=disabled \
  --eval.final_episodes=200"
for S in 0.00 $SIGMA_A $SIGMA_B; do
  for L in 5 1; do
    NAME=noise${S}_chunk${L}
    if [ "$ENGINE" = fast ]; then
      OMP_NUM_THREADS=2 nohup bash -c "
        python fast_combined.py $TRAIN --engine.seeds=$SEEDS \
          --chunk.chunk_len=$L --noise.execution_sigma=$S \
          --general.dataset_path=$DATA/sigma$S --general.run_name=$NAME \
          --general.out_dir=$RUNS/$NAME
        for SEED in $SEEDLIST; do
          mkdir -p $RUNS/${NAME}_seed\$SEED
          python evaluate_final.py $FINAL --chunk.chunk_len=$L --seed=\$SEED \
            --noise.execution_sigma=$S --eval.execution=full_chunk \
            --eval.checkpoint=$RUNS/$NAME/s\$SEED/chunk_final.pt \
            --eval.out_path=$RUNS/${NAME}_seed\$SEED/final_eval_full_chunk.json
          if [ $L = 5 ]; then
            python evaluate_final.py $FINAL --chunk.chunk_len=$L --seed=\$SEED \
              --noise.execution_sigma=$S --eval.execution=every_step \
              --eval.checkpoint=$RUNS/$NAME/s\$SEED/chunk_final.pt \
              --eval.out_path=$RUNS/${NAME}_seed\$SEED/final_eval_every_step.json
          fi
        done" > $RUNS/$NAME.log 2>&1 &
    else
      for SEED in $SEEDLIST; do
        OMP_NUM_THREADS=2 nohup bash -c "
          python train_combined.py $TRAIN --seed=$SEED \
            --chunk.chunk_len=$L --noise.execution_sigma=$S \
            --general.dataset_path=$DATA/sigma$S \
            --general.run_name=${NAME}_seed$SEED \
            --general.out_dir=$RUNS/${NAME}_seed$SEED
          python evaluate_final.py $FINAL --chunk.chunk_len=$L --seed=$SEED \
            --noise.execution_sigma=$S --eval.execution=full_chunk \
            --eval.checkpoint=$RUNS/${NAME}_seed$SEED/chunk_final.pt \
            --eval.out_path=$RUNS/${NAME}_seed$SEED/final_eval_full_chunk.json
          if [ $L = 5 ]; then
            python evaluate_final.py $FINAL --chunk.chunk_len=$L --seed=$SEED \
              --noise.execution_sigma=$S --eval.execution=every_step \
              --eval.checkpoint=$RUNS/${NAME}_seed$SEED/chunk_final.pt \
              --eval.out_path=$RUNS/${NAME}_seed$SEED/final_eval_every_step.json
          fi" > $RUNS/${NAME}_seed$SEED.log 2>&1 &
      done
    fi
  done
done
sleep 60
tail -n 2 $RUNS/noise*.log
echo "when every run has finished: python analyze_noise_test.py --runs_root=$RUNS --luck_root=$DATA --noise_levels=0.00,$SIGMA_A,$SIGMA_B --seeds=$SEEDS"
