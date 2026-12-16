#!/bin/bash
# Task-4 method branches -- PREPARED, NOT LAUNCHED.
#
#   new   explore_v1 with the 10c7f1f method (novelty_mode ref_ratio,
#         wm_online_min_rows 10000, pinned by flag so the script keeps
#         reproducing the kill1m_new_explore_v1 run as launched from
#         10c7f1f), out /workspace/explore_1m/explore_new, wandb
#         kill1m_new_explore_v1.
#   dis   explore_v1 at the NEW defaults (novelty_mode disagreement,
#         wm_online_min_rows 0), out /workspace/explore_1m/explore_dis,
#         wandb kill1m_dis_explore_v1. Everything else identical.
#
# Both branch from the task-4 kill-test offline checkpoint, 6 seeds, 1M
# online steps, eval every 50k with 50 episodes, and pair with the
# existing kill1m_control run.
#
# Usage: bash launch_t4_method.sh new | dis
set -e
cd /workspace/SAC-with-Action-Chunks-and-World-Model
PY=/workspace/jax_venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
OFFCKPT=/workspace/explore_kill/offline/engine_offline.ckpt

case "$1" in
new) NAME=explore_new; RUN=kill1m_new
     EXTRA="--wm_explore.novelty_mode=ref_ratio --wm_explore.wm_online_min_rows=10000" ;;
dis) NAME=explore_dis; RUN=kill1m_dis; EXTRA="" ;;
*)   echo "usage: $0 new | dis"; exit 1 ;;
esac
test -f $OFFCKPT || { echo "missing $OFFCKPT"; exit 1; }
mkdir -p /workspace/explore_1m
nohup $PY train_jax.py --arm=explore_v1 --seeds=0,1,2,3,4,5 \
  --load=$OFFCKPT \
  $EXTRA \
  --general.env_name=cube-triple-play-singletask-task4-v0 \
  --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
  --general.eval_every=50000 --general.eval_episodes=50 \
  --general.save_every=100000 \
  --general.wandb_mode=online --general.wandb_project=seed-task-testing \
  --general.run_name=$RUN --general.upload_checkpoints=True \
  --general.out_dir=/workspace/explore_1m/$NAME \
  > /workspace/explore_1m/$NAME.log 2>&1 &
echo "log: /workspace/explore_1m/$NAME.log"
