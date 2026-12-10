#!/bin/bash
set -e
[ -f evaluate_gated.py ] || { echo "run this from the repository folder"; exit 1; }
git log --oneline -1
R=/workspace/gate_eval
C=$R/gate_calibration.json
[ -s $C ] || { echo "missing $C: run launch_gate_calibration.sh first"; exit 1; }
mkdir -p $R/logs
ENV=$(python -c "import json; print(json.load(open('/workspace/noise_runs/noise0.00_chunk5_seed1/final_eval_full_chunk.json'))['env_name'])")
echo "env from final_eval_full_chunk.json: $ENV"
t0=$(date +%s)
OMP_NUM_THREADS=2 MUJOCO_GL=egl python evaluate_gated.py \
  --eval.checkpoint=/workspace/noise_runs/noise0.10_chunk5_seed1/chunk_final.pt \
  --general.env_name=$ENV --general.wandb_mode=disabled \
  --noise.execution_sigma=0.10 --seed=1 \
  --gate.mode=gated --gate.margin=0.0 --gate.episodes=2 \
  --gate.reset_offset=100000 \
  --gate.out_path=$R/logs/timing_probe.json > $R/logs/timing.log 2>&1
DT=$(( $(date +%s) - t0 ))
python -c "print(f'timing: 2 gated episodes took ${DT}s; estimated total for 90 evaluations x 200 episodes with 9 jobs in parallel: {$DT / 2.0 * 200 * 10 / 3600:.1f} hours')"
for S in 0.00 0.10 0.20; do
  for N in 1 2 3; do
    nohup env ENV="$ENV" S=$S N=$N C=$C bash -c '
      COMMON="--eval.checkpoint=/workspace/noise_runs/noise${S}_chunk5_seed${N}/chunk_final.pt \
        --general.env_name=$ENV --general.wandb_mode=disabled \
        --noise.execution_sigma=$S --seed=$N --gate.episodes=200 \
        --gate.reset_offset=0"
      OUT=/workspace/gate_eval/noise${S}_seed${N}
      mkdir -p $OUT
      OMP_NUM_THREADS=2 MUJOCO_GL=egl python evaluate_gated.py $COMMON \
        --gate.mode=full_chunk --gate.out_path=$OUT/full_chunk_0.json
      OMP_NUM_THREADS=2 MUJOCO_GL=egl python evaluate_gated.py $COMMON \
        --gate.mode=every_step --gate.out_path=$OUT/every_step_0.json
      I=0
      for M in $(python -c "import json; print(\" \".join(repr(m) for m in json.load(open(\"$C\"))[\"margins\"]))"); do
        OMP_NUM_THREADS=2 MUJOCO_GL=egl python evaluate_gated.py $COMMON \
          --gate.mode=gated --gate.margin=$M --gate.out_path=$OUT/gated_$I.json
        I=$((I + 1))
      done
      I=0
      for W in $(python -c "import json; print(\" \".join(repr(w) for w in json.load(open(\"$C\"))[\"weights\"]))"); do
        OMP_NUM_THREADS=2 MUJOCO_GL=egl python evaluate_gated.py $COMMON \
          --gate.mode=distance --gate.weight=$W --gate.out_path=$OUT/distance_$I.json
        I=$((I + 1))
      done
    ' > $R/logs/eval_noise${S}_seed${N}.log 2>&1 &
  done
done
echo "launched: 9 jobs, each running its 10 evaluations in sequence"
echo "logs: /workspace/gate_eval/logs/eval_noise{S}_seed{N}.log"
echo "done when: ls /workspace/gate_eval/noise*_seed*/*.json | wc -l  prints 90"
