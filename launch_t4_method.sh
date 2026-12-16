#!/bin/bash
# Task-4 branch of the FIXED METHOD -- PREPARED, NOT LAUNCHED.
#
# One branch: explore_v1 at the new defaults (wm_online_frac 0.5,
# wm_online_min_rows 10000, controller always -- no wm flags passed),
# branched from the task-4 kill-test offline checkpoint, 6 seeds, 1M
# online steps, eval every 50k with 50 episodes. Pairs with the existing
# kill1m_control run: same launch shape, only the out_dir and run_name
# differ. run_name kill1m_new logs to wandb as kill1m_new_explore_v1
# (run.py appends the arm), so it does not collide with the old-method
# kill1m_explore_v1.
#
# Usage: bash launch_t4_method.sh
set -e
cd /workspace/SAC-with-Action-Chunks-and-World-Model
PY=/workspace/jax_venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
OFFCKPT=/workspace/explore_kill/offline/engine_offline.ckpt
test -f $OFFCKPT || { echo "missing $OFFCKPT"; exit 1; }
mkdir -p /workspace/explore_1m
nohup $PY train_jax.py --arm=explore_v1 --seeds=0,1,2,3,4,5 \
  --load=$OFFCKPT \
  --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
  --general.eval_every=50000 --general.eval_episodes=50 \
  --general.save_every=100000 \
  --general.wandb_mode=online --general.wandb_project=seed-task-testing \
  --general.run_name=kill1m_new --general.upload_checkpoints=True \
  --general.out_dir=/workspace/explore_1m/explore_new \
  > /workspace/explore_1m/explore_new.log 2>&1 &
echo "log: /workspace/explore_1m/explore_new.log"
