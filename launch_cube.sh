#!/bin/bash
# QC vs QC + explore on OGBench cube-triple task 4, 3 seeds each.
#
#   offline  1M offline steps, --arm=qc_wm (official QC best-of-n training
#            plus world-model training; the bonus is off)
#   qc       1M online steps from that checkpoint, --arm=qc_wm (no bonus)
#   qc_explore  1M online steps from the same checkpoint,
#            --arm=qc_explore (novelty bonus on the 32 BC-flow candidates'
#            critic scores during collection; eval is bonus-off)
#
# Offline eval every 100k x 50 episodes; online eval every 50k x 50.
# wandb project exploration, run names cube_<task>_<method>.
# Output under /workspace/cube/<task>/.
#
# Usage:
#   bash launch_cube.sh data
#   bash launch_cube.sh offline t4
#   bash launch_cube.sh branch t4 qc        # and: branch t4 qc_explore
#   bash launch_cube.sh all t4              # all of the above, in order
#   bash launch_cube.sh resume t4 <wandb_id>  # after a crash: continue
#                                           # the offline phase from its last
#                                           # 100k checkpoint (logging into
#                                           # the original wandb run when its
#                                           # id is given), then the rest

set -e
cd /workspace/SAC-with-Action-Chunks-and-World-Model
PY=/workspace/jax_venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=/workspace/cube
SEEDS=0,1,2

usage() { echo "usage: $0 data | offline <t4> | branch <t4> <qc|qc_explore> | all <t4> | resume <t4> [wandb_run_id]"; exit 1; }

env_for() {
    case "$1" in
    t4) echo cube-triple-play-singletask-task4-v0 ;;
    *)  usage ;;
    esac
}

offline() {
    TASK=$1; RESUME=$2; WID=$3; ENV=$(env_for $TASK)
    DIR=$OUT/$TASK/offline
    mkdir -p $DIR
    EXTRA=""
    WENV=""
    if [ -n "$RESUME" ]; then
        # wandb reads WANDB_RUN_ID/WANDB_RESUME itself: the resumed phase
        # appends to the original run, plotted against env_step.
        [ -n "$WID" ] && WENV="WANDB_RUN_ID=$WID WANDB_RESUME=must"
        test -f $DIR/engine_latest.ckpt || { echo "no $DIR/engine_latest.ckpt to resume from"; exit 1; }
        EXTRA="--load=$DIR/engine_latest.ckpt --resume-offline"
    fi
    env $WENV $PY train_jax.py --arm=qc_wm --seeds=$SEEDS $EXTRA \
      --general.env_name=$ENV \
      --general.num_offline_steps=1000000 --general.num_online_steps=0 \
      --general.eval_every=100000 --general.eval_episodes=50 \
      --general.save_every=100000 --general.offline_save_every=100000 \
      --general.wandb_mode=online --general.wandb_project=exploration \
      --general.run_name=cube_${TASK}_offline \
      --general.out_dir=$DIR \
      >> $DIR.log 2>&1
}

branch() {
    TASK=$1; METHOD=$2; ENV=$(env_for $TASK)
    case "$METHOD" in
    qc)         ARM=qc_wm ;;
    qc_explore) ARM=qc_explore ;;
    *)          usage ;;
    esac
    OFFCKPT=$OUT/$TASK/offline/engine_offline.ckpt
    test -f $OFFCKPT || { echo "missing $OFFCKPT (run: $0 offline $TASK)"; exit 1; }
    DIR=$OUT/$TASK/$METHOD
    mkdir -p $DIR
    $PY train_jax.py --arm=$ARM --seeds=$SEEDS --load=$OFFCKPT \
      --general.env_name=$ENV \
      --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
      --general.eval_every=50000 --general.eval_episodes=50 \
      --general.save_every=100000 \
      --general.wandb_mode=online --general.wandb_project=exploration \
      --general.run_name=cube_${TASK}_${METHOD} \
      --general.out_dir=$DIR \
      > $DIR.log 2>&1
}

case "${1:-}" in
data)
    $PY -c "from helpers.ogbench_methods import OGBenchMethods as O; O.ensure_datasets('$(env_for t4)')"
    sha256sum ~/.ogbench/data/cube-triple-play-v0.npz ~/.ogbench/data/cube-triple-play-v0-val.npz
    ;;
offline)
    offline $2 &
    echo "offline $2 launched; log: $OUT/$2/offline.log"
    ;;
branch)
    branch $2 $3 &
    echo "branch $2 $3 launched; log: $OUT/$2/$3.log"
    ;;
all|resume)
    TASK=$2; env_for $TASK > /dev/null
    if [ "$1" = resume ]; then offline $TASK resume "$3"; else offline $TASK; fi
    test -f $OUT/$TASK/offline/engine_offline.ckpt || { echo "offline failed: see $OUT/$TASK/offline.log"; exit 1; }
    branch $TASK qc &
    branch $TASK qc_explore &
    wait
    ANALYZE_TASKS=$TASK $PY analyze_cube.py $OUT > $OUT/$TASK/analysis.txt 2>&1
    echo "all done: $OUT/$TASK/analysis.txt"
    ;;
*)  usage ;;
esac
