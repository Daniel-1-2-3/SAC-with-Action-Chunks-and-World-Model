#!/bin/bash
# QC vs QC + explore on OGBench cube-triple tasks 2/4 (t2, t4) and
# cube-quadruple tasks 2/3/4 with the 10M dataset (q2, q3, q4), 3 seeds
# each.
#
# 10M cube-quadruple = the first 10 files (000-009, 1M transitions each)
# of the official cube-quadruple-play-100m-v0 set, swapped every 1000
# offline steps as official QC does (general.dataset_dir); the online
# phase keeps the file in use at the end of the offline phase.
#
#   offline  1M offline steps, --arm=qc_wm (official QC best-of-n training
#            plus world-model training; the bonus is off)
#   qc       1M online steps from that checkpoint, --arm=qc_wm (no bonus)
#   qc_explore  1M online steps from the same checkpoint,
#            --arm=qc_explore (novelty bonus on the 32 BC-flow candidates'
#            critic scores during collection; eval is bonus-off)
#
#   lookahead  the bonus looking further ahead, from the same checkpoint:
#            qc_explore_mid (50 steps) and qc_explore_far (200 steps);
#            qc_explore is the 5-step version. Needs only
#            <task>/offline/engine_offline.ckpt
#
#   sqc        the SQC pair on the same task: its own 1M offline phase
#            (--arm=control: QC-FQL training, alpha 300, best of 16 actor
#            samples, plus world-model training) into <task>/offline_sqc,
#            then sqc (no bonus) and explore (SQC + the 5-step bonus)
#
#   fresh      the SQC pair again with a fresh critic (Critic-Free
#            Pretraining, arXiv 2608.10473): from <task>/offline_sqc, reset
#            the critic, train on offline data for the paper's warm-up (200k
#            steps on quadruple, 10k on triple) into <task>_fresh/offline_sqc,
#            then sqc and explore from there. Needs only
#            <task>/offline_sqc/engine_offline.ckpt
#
#   frontier   SQC plus an explorer that takes over collection when SQC stops
#            making progress (jax_engine/frontier.py), from
#            <task>/offline_sqc; compare with <task>/sqc and <task>/explore.
#            Needs only <task>/offline_sqc/engine_offline.ckpt
#   frontier_cube  the same takeover with the one-cube critic, trained on
#            the dataset alone and then frozen (quadruple tasks)
#   frontier_cube_always  the control for WHEN to take over: the same critic
#            collects all the time instead of only when SQC is stuck
#   frontier_check  the two runs that test it: frontier_rep (the same method
#            again, new random numbers) and frontier_random (the same
#            takeover, random chunks), side by side
#
# Offline eval every 100k x 50 episodes; online eval every 50k x 50.
# wandb project exploration, run names cube_<task>_<method>.
# Output under /workspace/cube/<task>/.
#
# Usage:
#   bash launch_cube.sh data t4             # also for t2; or: data q (both quadruple tasks)
#   bash launch_cube.sh offline t4
#   bash launch_cube.sh branch t4 qc        # and: branch t4 qc_explore
#   bash launch_cube.sh all t4              # all of the above, in order
#   bash launch_cube.sh resume t4 <wandb_id>  # after a crash: continue
#                                           # the offline phase from its last
#                                           # 100k checkpoint (logging into
#                                           # the original wandb run when its
#                                           # id is given), then the rest
#   bash launch_cube.sh sqc q4              # SQC offline, then SQC and
#                                           # SQC + explore
#   bash launch_cube.sh sqc_resume q4 <wandb_id>

set -e
cd "$(dirname "$(readlink -f "$0")")"
PY=${PY:-/workspace/jax_venv_mj331/bin/python}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=/workspace/cube
SEEDS=0,1,2
BASE=qc
QUAD_DIR=/workspace/datasets/cube-quadruple-10m
QUAD_URL=https://rail.eecs.berkeley.edu/datasets/ogbench/cube-quadruple-play-100m-v0

# ALPHA=<value> in the environment trains the sqc stages with that alpha
# instead of 300, as a separate task folder and wandb name: <task>_a<value>.
SFX=${ALPHA:+_a$ALPHA}
AARG=${ALPHA:+--chunk.alpha=$ALPHA}

usage() { echo "usage: $0 data <t4|q> | offline <task> | branch <task> <qc|qc_explore> | all <task> | resume <task> [wandb_run_id] | sqc <task> | fresh <task> | frontier <task> | frontier_cube <task> | frontier_cube_always <task> | frontier_check <task> | sqc_resume <task> [wandb_run_id]   (task: t2 t4 q2 q3 q4)"; exit 1; }

env_for() {
    case "$1" in
    t2) echo cube-triple-play-singletask-task2-v0 ;;
    t4) echo cube-triple-play-singletask-task4-v0 ;;
    q2) echo cube-quadruple-play-singletask-task2-v0 ;;
    q3) echo cube-quadruple-play-singletask-task3-v0 ;;
    q4) echo cube-quadruple-play-singletask-task4-v0 ;;
    *)  usage ;;
    esac
}

data_args() {
    case "$1" in
    q2|q3|q4) echo "--general.dataset_dir=$QUAD_DIR --general.num_datasets=10 --general.dataset_replace_interval=1000" ;;
    esac
}

offline() {
    TASK=$1; RESUME=$2; WID=$3; ENV=$(env_for $TASK)
    case "$BASE" in
    sqc) NAME=offline_sqc; ARM=control ;;
    *)   NAME=offline;     ARM=qc_wm ;;
    esac
    DIR=$OUT/$TASK$SFX/$NAME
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
    env $WENV $PY train_jax.py --arm=$ARM --seeds=$SEEDS $EXTRA $AARG \
      --general.env_name=$ENV $(data_args $TASK) \
      --general.num_offline_steps=1000000 --general.num_online_steps=0 \
      --general.eval_every=100000 --general.eval_episodes=50 \
      --general.save_every=100000 --general.offline_save_every=100000 \
      --general.wandb_mode=online --general.wandb_project=exploration \
      --general.run_name=cube_${TASK}${SFX}_${NAME} \
      --general.out_dir=$DIR \
      >> $DIR.log 2>&1
}

branch() {
    TASK=$1; METHOD=$2; ENV=$(env_for $TASK); MARGS=""; NAME=offline
    case "$METHOD" in
    qc)         ARM=qc_wm ;;
    qc_explore) ARM=qc_explore ;;
    qc_explore_mid) ARM=qc_explore; MARGS="--wm_explore.novelty_horizon_steps=50" ;;
    qc_explore_far) ARM=qc_explore; MARGS="--wm_explore.novelty_horizon_steps=200" ;;
    sqc)        ARM=control;    NAME=offline_sqc ;;
    explore)    ARM=explore_v1; NAME=offline_sqc ;;
    frontier)   ARM=frontier;   NAME=offline_sqc ;;
    frontier_rep) ARM=frontier; NAME=offline_sqc; MARGS="--wm_explore.frontier_repeat=1" ;;
    frontier_random) ARM=frontier; NAME=offline_sqc; MARGS="--wm_explore.frontier_pick=random" ;;
    frontier_cube) ARM=frontier; NAME=offline_sqc; MARGS="--wm_explore.frontier_critic=one_cube --wm_explore.frontier_pretrain_steps=40000" ;;
    frontier_cube_always) ARM=frontier; NAME=offline_sqc; MARGS="--wm_explore.frontier_critic=one_cube --wm_explore.frontier_pretrain_steps=40000 --wm_explore.frontier_stuck_steps=1 --wm_explore.frontier_holdout=0.0" ;;
    *)          usage ;;
    esac
    OFFCKPT=$OUT/$TASK$SFX/$NAME/engine_offline.ckpt
    test -f $OFFCKPT || { echo "missing $OFFCKPT (run: $0 offline $TASK)"; exit 1; }
    DIR=$OUT/$TASK$SFX/$METHOD
    mkdir -p $DIR
    $PY train_jax.py --arm=$ARM --seeds=$SEEDS --load=$OFFCKPT $MARGS $AARG \
      --general.env_name=$ENV $(data_args $TASK) \
      --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
      --general.eval_every=50000 --general.eval_episodes=50 \
      --general.save_every=100000 \
      --general.wandb_mode=online --general.wandb_project=exploration \
      --general.run_name=cube_${TASK}${SFX}_${METHOD} \
      --general.out_dir=$DIR \
      > $DIR.log 2>&1
}

case "${1:-}" in
data)
    case "${2:-}" in
    t4)
        $PY -c "from helpers.ogbench_methods import OGBenchMethods as O; O.ensure_datasets('$(env_for t4)')"
        sha256sum ~/.ogbench/data/cube-triple-play-v0.npz ~/.ogbench/data/cube-triple-play-v0-val.npz
        ;;
    q)
        # Training reads only the 10 train files (no -val files).
        mkdir -p $QUAD_DIR
        for i in 0 1 2 3 4 5 6 7 8 9; do
            F=cube-quadruple-play-v0-00$i.npz
            wget -q -c -O $QUAD_DIR/$F $QUAD_URL/$F
        done
        ls -l $QUAD_DIR
        ;;
    *)  usage ;;
    esac
    ;;
offline)
    offline $2 &
    echo "offline $2 launched; log: $OUT/$2/offline.log"
    ;;
branch)
    branch $2 $3 &
    echo "branch $2 $3 launched; log: $OUT/$2/$3.log"
    ;;
lookahead)
    TASK=$2; env_for $TASK > /dev/null
    branch $TASK qc_explore_mid &
    branch $TASK qc_explore_far &
    wait
    ANALYZE_TASKS=$TASK$SFX $PY analyze_cube.py $OUT > $OUT/$TASK$SFX/analysis.txt 2>&1
    echo "all done: $OUT/$TASK$SFX/analysis.txt"
    ;;
frontier)
    TASK=$2; env_for $TASK > /dev/null
    branch $TASK frontier || { echo "failed: see $OUT/$TASK$SFX/frontier.log"; exit 1; }
    ANALYZE_TASKS=$TASK$SFX $PY analyze_cube.py $OUT > $OUT/$TASK$SFX/analysis_frontier.txt 2>&1
    echo "all done: $OUT/$TASK$SFX/analysis_frontier.txt"
    ;;
frontier_cube|frontier_cube_always)
    TASK=$2; env_for $TASK > /dev/null
    branch $TASK $1 || { echo "failed: see $OUT/$TASK$SFX/$1.log"; exit 1; }
    ANALYZE_TASKS=$TASK$SFX $PY analyze_cube.py $OUT > $OUT/$TASK$SFX/analysis_frontier.txt 2>&1
    echo "all done: $OUT/$TASK$SFX/analysis_frontier.txt"
    ;;
frontier_check)
    TASK=$2; env_for $TASK > /dev/null
    branch $TASK frontier_rep & A=$!
    branch $TASK frontier_random & B=$!
    wait $A || echo "failed: see $OUT/$TASK$SFX/frontier_rep.log"
    wait $B || echo "failed: see $OUT/$TASK$SFX/frontier_random.log"
    ANALYZE_TASKS=$TASK$SFX $PY analyze_cube.py $OUT > $OUT/$TASK$SFX/analysis_frontier.txt 2>&1
    echo "all done: $OUT/$TASK$SFX/analysis_frontier.txt"
    ;;
fresh)
    TASK=$2; ENV=$(env_for $TASK); BASE=sqc
    SRC=$OUT/$TASK$SFX/offline_sqc/engine_offline.ckpt
    test -f $SRC || { echo "missing $SRC (run: $0 sqc $TASK)"; exit 1; }
    case "$TASK" in q*) WARM=200000 ;; *) WARM=10000 ;; esac
    SFX=${SFX}_fresh
    DIR=$OUT/$TASK$SFX/offline_sqc
    mkdir -p $DIR
    $PY train_jax.py --arm=control --seeds=$SEEDS --load=$SRC --resume-offline \
      --chunk.fresh_critic=True $AARG \
      --general.env_name=$ENV $(data_args $TASK) \
      --general.num_offline_steps=$((1000000 + WARM)) --general.num_online_steps=0 \
      --general.eval_every=$WARM --general.eval_episodes=50 \
      --general.wandb_mode=online --general.wandb_project=exploration \
      --general.run_name=cube_${TASK}${SFX}_offline_sqc \
      --general.out_dir=$DIR \
      > $DIR.log 2>&1 || { echo "warm-up failed: see $DIR.log"; exit 1; }
    branch $TASK sqc &
    branch $TASK explore &
    wait
    ANALYZE_TASKS=$TASK$SFX $PY analyze_cube.py $OUT > $OUT/$TASK$SFX/analysis_sqc.txt 2>&1
    echo "all done: $OUT/$TASK$SFX/analysis_sqc.txt"
    ;;
sqc|sqc_resume)
    TASK=$2; env_for $TASK > /dev/null; BASE=sqc
    if [ "$1" = sqc_resume ]; then offline $TASK resume "$3"; else offline $TASK; fi
    test -f $OUT/$TASK$SFX/offline_sqc/engine_offline.ckpt || { echo "offline failed: see $OUT/$TASK$SFX/offline_sqc.log"; exit 1; }
    branch $TASK sqc &
    branch $TASK explore &
    wait
    ANALYZE_TASKS=$TASK$SFX $PY analyze_cube.py $OUT > $OUT/$TASK$SFX/analysis_sqc.txt 2>&1
    echo "all done: $OUT/$TASK$SFX/analysis_sqc.txt"
    ;;
all|resume)
    TASK=$2; env_for $TASK > /dev/null
    if [ "$1" = resume ]; then offline $TASK resume "$3"; else offline $TASK; fi
    test -f $OUT/$TASK$SFX/offline/engine_offline.ckpt || { echo "offline failed: see $OUT/$TASK$SFX/offline.log"; exit 1; }
    branch $TASK qc &
    branch $TASK qc_explore &
    wait
    ANALYZE_TASKS=$TASK$SFX $PY analyze_cube.py $OUT > $OUT/$TASK$SFX/analysis.txt 2>&1
    echo "all done: $OUT/$TASK$SFX/analysis.txt"
    ;;
*)  usage ;;
esac
