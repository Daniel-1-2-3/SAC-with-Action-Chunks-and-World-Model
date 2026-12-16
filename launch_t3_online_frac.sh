#!/bin/bash
# Task-3 wm_online_frac test -- PREPARED, NOT LAUNCHED. Daniel launches
# each stage by hand; stage 2 only runs after stage 1's checkpoint exists.
#
#   stage 1   one SHARED 1M-step offline phase, 6 seeds, control arm
#             (same settings as the task-4 kill test's offline run, just
#             env task3 and out_dir /workspace/t3/offline). The offline
#             phase trains no online data, so wm_online_frac is left at
#             its 0.0 default here; each branch sets its own value.
#   stage 2   two 1M-online-step branches from that checkpoint, 6 seeds,
#             eval every 50k with 50 episodes, BOTH at the fixed method's
#             defaults (wm_online_frac 0.5, wm_online_min_rows 10000,
#             controller always -- no flags passed; control's gate is
#             never consulted for picks):
#               control
#               explore    (explore_v1)
#
# Dataset: cube-triple-play-singletask-task3-v0 reads the SAME official
# file as task 4 (run.py:271-272 maps any -singletask-* suffix to
# cube-triple-play-v0.npz), and the loader gate refuses a hash mismatch
# (run.py OFFICIAL_HASHES: 4e09a9f5ba7e... / val bd6cb3817fc4...), so the
# hash check is automatic at every launch below.
#
# Usage: bash launch_t3_online_frac.sh offline
#        bash launch_t3_online_frac.sh branch <name>   # one branch at a
#        time, after the offline checkpoint exists; names listed below.
set -e
cd /workspace/SAC-with-Action-Chunks-and-World-Model
PY=/workspace/jax_venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
T3ENV=cube-triple-play-singletask-task3-v0
OFFCKPT=/workspace/t3/offline/engine_offline.ckpt

case "$1" in
offline)
  mkdir -p /workspace/t3
  nohup $PY train_jax.py --arm=control --seeds=0,1,2,3,4,5 \
    --general.env_name=$T3ENV \
    --general.num_offline_steps=1000000 --general.num_online_steps=0 \
    --general.eval_every=100000 --general.eval_episodes=50 \
    --general.offline_save_every=100000 \
    --general.wandb_mode=online --general.wandb_project=seed-task-testing \
    --general.run_name=t3_offline --general.upload_checkpoints=True \
    --general.out_dir=/workspace/t3/offline \
    > /workspace/t3/offline.log 2>&1 &
  echo "log: /workspace/t3/offline.log"
  ;;
branch)
  NAME="$2"
  case "$NAME" in
    control) ARM=control    ;;
    explore) ARM=explore_v1 ;;
    *) echo "branch name must be one of: control explore"; exit 1 ;;
  esac
  test -f $OFFCKPT || { echo "missing $OFFCKPT -- run the offline stage first"; exit 1; }
  nohup $PY train_jax.py --arm=$ARM --seeds=0,1,2,3,4,5 \
    --load=$OFFCKPT \
    --general.env_name=$T3ENV \
    --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
    --general.eval_every=50000 --general.eval_episodes=50 \
    --general.save_every=100000 \
    --general.wandb_mode=online --general.wandb_project=seed-task-testing \
    --general.run_name=t3 --general.upload_checkpoints=True \
    --general.out_dir=/workspace/t3/$NAME \
    > /workspace/t3/$NAME.log 2>&1 &
  echo "log: /workspace/t3/$NAME.log"
  ;;
*)
  echo "usage: $0 offline | branch <control|explore>"
  exit 1
  ;;
esac
