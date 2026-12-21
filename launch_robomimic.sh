#!/bin/bash
# Robomimic (transport-MH, tool_hang-PH) x 4 methods x 3 seeds --
# PREPARED, NOT LAUNCHED. Replaces the retired hard2 (OGBench) kit.
#
# Tasks:
#   tr   transport-mh-low_dim   (300 demos, 195,800 transitions, two arms,
#        14-dim actions, obs 50; episode cap 800 -- the official QC
#        wrapper's value)
#   th   tool_hang-ph-low_dim   (200 demos, 95,962 transitions, 7-dim
#        actions, obs 53; episode cap 1000)
#
# Runs from the DEDICATED robomimic venv (install_jax_rm.sh ->
# /workspace/jax_venv_rm: mujoco 3.3.1 + robosuite 1.5.1 + robomimic
# 0.5.0). The OGBench venv at /workspace/jax_venv is untouched.
#
# Stages:
#   data                    download (hugging face robomimic_datasets
#                           v1.5) + hash + loader stats
#   offline <tr|th> <fql|qc>   1M offline steps, 3 seeds:
#       fql  --arm=control, chunk.alpha 10000 (QC/ACH's published
#            robomimic value; shared by qcfql/sqc/explore)
#       qc   --arm=qc (official best-of-n; ignores alpha)
#   branch <tr|th> <qc|qcfql|sqc|explore>   1M online steps from the
#       matching offline checkpoint; sqc and explore run with the bonus
#       diagnostics on (JAX_ENGINE_BONUS_DIAG=1; log-only, bitwise-proven
#       no-op on training).
#
# Offline eval every 100k x 50 episodes; online eval every 50k x 50;
# eval episodes run in 8 parallel env workers per seed (eval_workers;
# bitwise E-invariant by construction and proof). Deterministic ops on.
# wandb project seed-task-testing, run names rm_<task>_<method> (the
# engine appends _<arm>). Output under /workspace/robomimic/<task>/.
#
# QC SANITY (run before the branches): after `offline tr qc` finishes,
#   /workspace/jax_venv_rm/bin/python analyze_robomimic.py --qc-sanity
# prints the offline eval success next to ACH's reported 13+-4 for QC on
# transport-MH. If it is far off, STOP and report before launching
# anything else.
#
# Usage:
#   bash launch_robomimic.sh data
#   bash launch_robomimic.sh offline tr fql    # and: tr qc, th fql, th qc
#   bash launch_robomimic.sh branch  tr sqc    # etc.
set -e
cd /workspace/SAC-with-Action-Chunks-and-World-Model
PY=/workspace/jax_venv_rm/bin/python
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=/workspace/robomimic_data
OUT=/workspace/robomimic
SEEDS=0,1,2
ALPHA=10000.0

usage() { echo "usage: $0 data | offline <tr|th> <fql|qc> | branch <tr|th> <qc|qcfql|sqc|explore>"; exit 1; }

env_for() {
    case "$1" in
    tr) echo transport-mh-low_dim ;;
    th) echo tool_hang-ph-low_dim ;;
    *)  usage ;;
    esac
}

STAGE=${1:-}
case "$STAGE" in

data)
    mkdir -p $DATA/transport/mh $DATA/tool_hang/ph
    for p in transport/mh tool_hang/ph; do
        f=$DATA/$p/low_dim_v15.hdf5
        if [ ! -f $f ]; then
            echo "downloading $p"
            wget -q -O $f "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/v1.5/$p/low_dim_v15.hdf5"
        fi
        sha256sum $f
    done
    $PY - <<'PYEOF'
# Demo counts/lengths come from the hdf5 structure: robomimic 'dones' can
# be 1 on success steps inside a demo, so terminals do not delimit demos.
import h5py, numpy as np
for task, dt in (('transport', 'mh'), ('tool_hang', 'ph')):
    f = h5py.File(f'/workspace/robomimic_data/{task}/{dt}/low_dim_v15.hdf5',
                  'r')
    lens = [int(f[f'data/{ep}/actions'].shape[0]) for ep in f['data']]
    print(f'{task}-{dt}: demos {len(lens)}, transitions {sum(lens)}, '
          f'demo lengths min/mean/max {min(lens)}/'
          f'{round(float(np.mean(lens)), 1)}/{max(lens)}')
    f.close()
PYEOF
    # The engine's hash gate (jax_engine/run.py OFFICIAL_HASHES) is the
    # authority; it refuses a mismatch at every run start.
    ;;

offline)
    TASK=$2; KIND=$3
    ENV=$(env_for $TASK)
    case "$KIND" in
    fql)    ARM=control ;;
    qc)     ARM=qc ;;   # the qc arm never reads alpha
    *)      usage ;;
    esac
    DIR=$OUT/$TASK/offline_$KIND
    mkdir -p $DIR
    nohup $PY train_jax.py --arm=$ARM --seeds=$SEEDS \
      --chunk.alpha=$ALPHA \
      --general.env_name=$ENV --general.dataset_path=$DATA \
      --general.num_offline_steps=1000000 --general.num_online_steps=0 \
      --general.eval_every=100000 --general.eval_episodes=50 \
      --general.eval_workers=${EVAL_WORKERS:-2} \
      --general.save_every=100000 --general.offline_save_every=100000 \
      --general.wandb_mode=online --general.wandb_project=seed-task-testing \
      --general.run_name=rm_${TASK}_off_${KIND} \
      --general.out_dir=$DIR \
      > $DIR.log 2>&1 &
    echo "offline $TASK $KIND launched; log: $DIR.log"
    ;;

branch)
    TASK=$2; METHOD=$3
    ENV=$(env_for $TASK)
    DIAG=""
    case "$METHOD" in
    qc)      ARM=qc;         FROM=qc;  EXTRA="" ;;
    qcfql)   ARM=control;    FROM=fql; EXTRA="--chunk.select_n=1" ;;
    sqc)     ARM=control;    FROM=fql; EXTRA=""; DIAG=1 ;;
    explore) ARM=explore_v1; FROM=fql; EXTRA=""; DIAG=1 ;;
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
    JAX_ENGINE_BONUS_DIAG=$DIAG nohup $PY train_jax.py --arm=$ARM --seeds=$SEEDS \
      --load=$OFFCKPT \
      --chunk.alpha=$ALPHA $EXTRA \
      --general.env_name=$ENV --general.dataset_path=$DATA \
      --general.num_offline_steps=1000000 --general.num_online_steps=1000000 \
      --general.eval_every=50000 --general.eval_episodes=50 \
      --general.eval_workers=${EVAL_WORKERS:-2} \
      --general.save_every=100000 \
      --general.wandb_mode=online --general.wandb_project=seed-task-testing \
      --general.run_name=rm_${TASK}_${METHOD} \
      --general.out_dir=$DIR \
      > $DIR.log 2>&1 &
    echo "branch $TASK $METHOD launched; log: $DIR.log"
    ;;

*)  usage ;;
esac
