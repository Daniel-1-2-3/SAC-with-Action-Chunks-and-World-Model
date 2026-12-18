#!/bin/bash
# Two hard OGBench tasks x 4 methods x 3 seeds -- PREPARED, NOT LAUNCHED.
#
# Tasks:
#   p4   puzzle-4x4-play-singletask-task4-v0   (1M-transition dataset)
#   q3   cube-quadruple-play-singletask-task3-v0 (standard 5M dataset;
#        published QC/ACH numbers used the 100M/10M variants -- see
#        analyze_hard2.py, which prints that caveat)
#
# Stages (run in order; every stage is idempotent to re-invoke):
#   data                          download + hash + shape-check both datasets
#   offline <task> <fql|fql100|qc>  one 1M-step offline phase, 3 seeds:
#       fql     --arm=control, chunk.alpha 300
#               (p4: shared by qcfql/sqc/explore; q3: shared by sqc/explore)
#       fql100  --arm=control, chunk.alpha 100  (q3 ONLY: QC-FQL's published
#               alpha for cube-quadruple -- QC paper Table 4)
#       qc      --arm=qc (official best-of-n; ignores alpha)
#   branch  <task> <qc|qcfql|sqc|explore>  1M online steps from the matching
#       offline checkpoint:
#       qc       --arm=qc            from offline qc
#       qcfql    --arm=control --chunk.select_n=1
#                  p4: from offline fql (alpha 300, the published puzzle-4x4
#                      value); q3: from offline fql100 (alpha 100)
#       sqc      --arm=control       from offline fql (alpha 300)
#       explore  --arm=explore_v1    from offline fql (alpha 300)
#   The branch stage REFUSES an offline checkpoint whose arm or chunk.alpha
#   (read from the offline run's run_info.json) does not match the method.
#
# Offline: eval every 100k x 50 episodes. Online: eval every 50k x 50.
# Seeds 0,1,2. Deterministic ops on. wandb project seed-task-testing, run
# names h2_<task>_<method> (the engine appends _<arm>, so wandb shows
# h2_<task>_<method>_<arm>). Output under /workspace/hard2/<task>/.
#
# Usage:
#   bash launch_hard2.sh data
#   bash launch_hard2.sh offline p4 fql      # and: p4 qc
#   bash launch_hard2.sh offline q3 fql      # and: q3 fql100, q3 qc
#   bash launch_hard2.sh branch  p4 sqc      # etc.
set -e
cd /workspace/SAC-with-Action-Chunks-and-World-Model
PY=/workspace/jax_venv/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
DATA=/workspace/hard2_data
OUT=/workspace/hard2
SEEDS=0,1,2

usage() { echo "usage: $0 data | offline <p4|q3> <fql|fql100|qc> | branch <p4|q3> <qc|qcfql|sqc|explore>"; exit 1; }

env_for() {
    case "$1" in
    p4) echo puzzle-4x4-play-singletask-task4-v0 ;;
    q3) echo cube-quadruple-play-singletask-task3-v0 ;;
    *)  usage ;;
    esac
}

dataset_base() {
    case "$1" in
    p4) echo puzzle-4x4-play-v0 ;;
    q3) echo cube-quadruple-play-v0 ;;
    esac
}

STAGE=${1:-}
case "$STAGE" in

data)
    mkdir -p $DATA
    for f in puzzle-4x4-play-v0.npz puzzle-4x4-play-v0-val.npz \
             cube-quadruple-play-v0.npz cube-quadruple-play-v0-val.npz; do
        if [ ! -f $DATA/$f ]; then
            echo "downloading $f"
            wget -q -O $DATA/$f \
                "https://rail.eecs.berkeley.edu/datasets/ogbench/$f"
        fi
        sha256sum $DATA/$f
    done
    $PY - <<'PYEOF'
import numpy as np
for f in ('puzzle-4x4-play-v0', 'cube-quadruple-play-v0'):
    d = np.load(f'/workspace/hard2_data/{f}.npz')
    print(f, {k: v.shape for k, v in d.items()})
PYEOF
    # The engine's own hash gate (jax_engine/run.py OFFICIAL_HASHES) is the
    # authority; it refuses a mismatch at every run start.
    ;;

offline)
    TASK=$2; KIND=$3
    ENV=$(env_for $TASK)
    case "$KIND" in
    fql)    ARM=control; ALPHA=300.0 ;;
    fql100) ARM=control; ALPHA=100.0
            [ "$TASK" = q3 ] || { echo "fql100 is a q3-only stage (QC-FQL's published alpha 100 is for cube-quadruple; puzzle-4x4 uses 300)"; exit 1; } ;;
    qc)     ARM=qc;      ALPHA=300.0 ;;  # the qc arm never reads alpha
    *)      usage ;;
    esac
    DIR=$OUT/$TASK/offline_$KIND
    mkdir -p $DIR
    nohup $PY train_jax.py --arm=$ARM --seeds=$SEEDS \
      --chunk.alpha=$ALPHA \
      --general.env_name=$ENV --general.dataset_path=$DATA \
      --general.num_offline_steps=1000000 --general.num_online_steps=0 \
      --general.eval_every=100000 --general.eval_episodes=50 \
      --general.save_every=100000 --general.offline_save_every=100000 \
      --general.wandb_mode=online --general.wandb_project=seed-task-testing \
      --general.run_name=h2_${TASK}_off_${KIND} \
      --general.out_dir=$DIR \
      > $DIR.log 2>&1 &
    echo "offline $TASK $KIND launched; log: $DIR.log"
    ;;

branch)
    TASK=$2; METHOD=$3
    ENV=$(env_for $TASK)
    case "$METHOD" in
    qc)      ARM=qc;         ALPHA=300.0; FROM=qc;  EXTRA="" ;;
    qcfql)   ARM=control
             if [ "$TASK" = q3 ]; then ALPHA=100.0; FROM=fql100
             else ALPHA=300.0; FROM=fql; fi
             EXTRA="--chunk.select_n=1" ;;
    sqc)     ARM=control;    ALPHA=300.0; FROM=fql; EXTRA="" ;;
    explore) ARM=explore_v1; ALPHA=300.0; FROM=fql; EXTRA="" ;;
    *)       usage ;;
    esac
    OFFDIR=$OUT/$TASK/offline_$FROM
    OFFCKPT=$OFFDIR/engine_offline.ckpt
    test -f $OFFCKPT || { echo "missing $OFFCKPT (run: $0 offline $TASK $FROM)"; exit 1; }
    # Refuse a mismatched offline checkpoint: the offline run's
    # run_info.json records its arm and chunk.alpha.
    $PY - "$OFFDIR/run_info.json" "$ARM" "$ALPHA" <<'PYEOF'
import json, sys
info = json.load(open(sys.argv[1]))
want_arm, want_alpha = sys.argv[2], float(sys.argv[3])
groups = {'control': 'fql', 'explore_v1': 'fql', 'qc': 'qc'}
if groups[info['arm']] != groups[want_arm]:
    raise SystemExit(f"offline checkpoint arm {info['arm']!r} does not "
                     f"match branch arm {want_arm!r}")
if want_arm != 'qc' and float(info['chunk_alpha']) != want_alpha:
    raise SystemExit(f"offline checkpoint chunk.alpha "
                     f"{info['chunk_alpha']} does not match the method's "
                     f"alpha {want_alpha}")
print(f"offline checkpoint OK: arm {info['arm']}, "
      f"alpha {info['chunk_alpha']}")
PYEOF
    DIR=$OUT/$TASK/$METHOD
    mkdir -p $DIR
    nohup $PY train_jax.py --arm=$ARM --seeds=$SEEDS \
      --load=$OFFCKPT \
      --chunk.alpha=$ALPHA $EXTRA \
      --general.env_name=$ENV --general.dataset_path=$DATA \
      --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
      --general.eval_every=50000 --general.eval_episodes=50 \
      --general.save_every=100000 \
      --general.wandb_mode=online --general.wandb_project=seed-task-testing \
      --general.run_name=h2_${TASK}_${METHOD} \
      --general.out_dir=$DIR \
      > $DIR.log 2>&1 &
    echo "branch $TASK $METHOD launched; log: $DIR.log"
    ;;

*)  usage ;;
esac
