#!/bin/bash
# Trains a method on a task: 1M offline steps once, then 1M online steps
# without and with the exploration bonus, both from that same offline model.
# 3 seeds per process. Output in /workspace/runs/<task>/<method>/.
#
#   bash launch.sh data q4                   download the task's data
#   bash launch.sh all sqc_dqc q4            offline, then both online runs
#   bash launch.sh offline sqc q4            only the offline phase
#   bash launch.sh arms sqc q2               the method: offline if missing, then
#                                            online plain, bonus, imagined, both
#   bash launch.sh controls sqc q2           its controls, same offline model:
#                                            shuffled and random bonus, real next
#                                            chunk instead of an imagined one
#   CRITICS=10 bash launch.sh critics sqc q2 10 critics: plain and DF-ExpEnse's
#                                            bonus, from an offline model of their own
#   bash launch.sh online sqc q4 on          only one online run:
#                                            <bonus> [target], for example
#                                            on|off|shuffled|random|critics and
#                                            plain|imagined|real
#   bash launch.sh resume sqc q4             continue a crashed offline phase
#
# Methods: qc sqc sqc_dqc sqc_dqc_contrast.   Tasks: t2 t3 t4 (cube-triple), q1..q4
# (cube-quadruple with the first 10M steps of its 100M dataset).
# Environment: SEEDS=3,4,5 (own folder), OFFLINE=/path/engine_offline.ckpt
# (an older offline model for `online`), ARGS="--qc.alpha=100" (any setting),
# CRITICS=10 (critic networks, own folder), PARALLEL=2 (online runs at once).
# arms, controls and critics skip what is finished, so they can be run again.

set -e
cd "$(dirname "$(readlink -f "$0")")"
PY=${PY:-/workspace/jax_venv_mj331/bin/python}
OUT=${OUT:-/workspace/runs}
SEEDS=${SEEDS:-0,1,2}
PARALLEL=${PARALLEL:-2}
NAMES=; [ "$SEEDS" = 0,1,2 ] || NAMES=_seeds${SEEDS//,/}
[ -z "$CRITICS" ] || { NAMES=_${CRITICS}critics$NAMES; ARGS="--qc.ensemble=$CRITICS $ARGS"; }
QUAD=/workspace/datasets/cube-quadruple-10m
QUAD_URL=https://rail.eecs.berkeley.edu/datasets/ogbench/cube-quadruple-play-100m-v0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

usage() { sed -n '2,30p' "$0"; exit 1; }

task() {
    case "$1" in
    t[1-5]) ENV=cube-triple-play-singletask-task${1:1}-v0; DATA= ;;
    q[1-5]) ENV=cube-quadruple-play-singletask-task${1:1}-v0
            DATA="--general.dataset_dir=$QUAD --general.num_datasets=10" ;;
    *) usage ;;
    esac
}

# train <method> <task> <run name> <arguments...>
train() {
    METHOD=$1; TASK=$2; RUN=$3; shift 3
    case "$METHOD" in qc|sqc|sqc_dqc|sqc_dqc_contrast) ;; *) usage ;; esac
    task "$TASK"
    RUN=$RUN$NAMES
    DIR=$OUT/$TASK/$METHOD/$RUN
    mkdir -p "$DIR"
    echo "log: $DIR.log"
    $PY $METHOD.py --seeds=$SEEDS --general.env_name=$ENV $DATA \
        --general.run_name=${TASK}_${METHOD}_$RUN --general.out_dir="$DIR" \
        $ARGS "$@" >> "$DIR.log" 2>&1
}

offline() {
    train $1 $2 offline --bonus=off --general.num_online_steps=0 \
        --general.eval_every=100000 $3
}

online() {
    R=$(run_name $3 $4) || usage
    FROM=${OFFLINE:-$OUT/$2/$1/offline$NAMES/engine_offline.ckpt}
    [ -f "$FROM" ] || { echo "missing $FROM"; exit 1; }
    train $1 $2 $R --bonus=$3 --target=${4:-plain} --load="$FROM"
}

# run_name <bonus> [target]
run_name() {
    case "$1" in on) N=bonus ;; off) N=no_bonus ;;
                 shuffled|random|critics) N=bonus_$1 ;; *) return 1 ;; esac
    case "${2:-plain}" in plain) ;; imagined|real) N=${N}_$2 ;; *) return 1 ;; esac
    echo $N
}

# several <method> <task> <bonus:target>...: offline if missing, then the online
# runs that are not finished yet, PARALLEL at a time.
several() {
    M=$1; T=$2; shift 2
    O=$OUT/$T/$M/offline$NAMES
    if [ -z "$OFFLINE" ] && [ ! -f $O/engine_offline.ckpt ]; then
        if [ -f $O/engine_latest.ckpt ]; then
            offline $M $T "--resume=$O/engine_latest.ckpt"
        else
            offline $M $T
        fi
    fi
    PIDS=
    for A in "$@"; do
        R=$(run_name ${A%:*} ${A#*:})$NAMES
        D=$OUT/$T/$M/$R
        if grep -qs "RUN DONE" $D.log; then echo "finished: $R"; continue; fi
        if [ -d $D ]; then      # stopped halfway: start it again, keep the rest
            mkdir -p $OUT/stopped
            mv $D $OUT/stopped/${T}_${M}_${R}_$(date +%s)
            mv $D.log $OUT/stopped/${T}_${M}_${R}_$(date +%s).log
        fi
        while [ $(jobs -rp | wc -l) -ge $PARALLEL ]; do sleep 5; done
        (online $M $T ${A%:*} ${A#*:} || echo "FAILED: $R, see $D.log") &
    done
    wait
    $PY analyze.py $OUT/$T/$M
}

case "$1" in
data)
    task "$2"
    if [ -n "$DATA" ]; then
        mkdir -p $QUAD
        for i in 0 1 2 3 4 5 6 7 8 9; do
            F=cube-quadruple-play-v0-00$i.npz
            wget -q -c -O $QUAD/$F $QUAD_URL/$F
        done
        ls -l $QUAD
    else
        $PY -c "from common import data; from types import SimpleNamespace as N; print(data.checksums(data.files(N(dataset_dir='', env_name='$ENV'))))"
    fi ;;
offline) offline "$2" "$3" ;;
resume)  offline "$2" "$3" "--resume=$OUT/$3/$2/offline$NAMES/engine_latest.ckpt" ;;
online)  online "$2" "$3" "$4" "$5" ;;
arms)     several "$2" "$3" off:plain on:plain off:imagined on:imagined ;;
controls) several "$2" "$3" shuffled:plain random:plain off:real ;;
critics)  [ -n "$CRITICS" ] || usage
          several "$2" "$3" off:plain critics:plain ;;
all)     offline "$2" "$3"
         online "$2" "$3" off &
         online "$2" "$3" on &
         wait
         $PY analyze.py "$OUT/$3/$2" ;;
*) usage ;;
esac
