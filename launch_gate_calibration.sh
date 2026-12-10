#!/bin/bash
set -e
[ -f evaluate_gated.py ] || { echo "run this from the repository folder"; exit 1; }
git log --oneline -1
R=/workspace/gate_eval
mkdir -p $R/calibration $R/logs
ENV=$(python -c "import json; print(json.load(open('/workspace/noise_runs/noise0.00_chunk5_seed1/final_eval_full_chunk.json'))['env_name'])")
echo "env from final_eval_full_chunk.json: $ENV"
nohup env ENV="$ENV" bash -c '
for S in 0.00 0.10 0.20; do
  for N in 1 2 3; do
    OMP_NUM_THREADS=2 MUJOCO_GL=egl nohup python evaluate_gated.py \
      --eval.checkpoint=/workspace/noise_runs/noise${S}_chunk5_seed${N}/chunk_final.pt \
      --general.env_name=$ENV --general.wandb_mode=disabled \
      --noise.execution_sigma=$S --seed=$N \
      --gate.mode=gated --gate.margin=0.0 --gate.episodes=50 \
      --gate.reset_offset=100000 --gate.record_gaps=True \
      --gate.out_path=/workspace/gate_eval/calibration/noise${S}_seed${N}.json \
      > /workspace/gate_eval/logs/calibration_noise${S}_seed${N}.log 2>&1 &
  done
done
wait
python calibrate_gate.py --calibration_folder=/workspace/gate_eval/calibration \
  --out_path=/workspace/gate_eval/gate_calibration.json \
  > /workspace/gate_eval/logs/calibrate.log 2>&1
' > $R/logs/calibration_master.log 2>&1 &
echo "launched: 9 calibration jobs then calibrate_gate.py"
echo "logs: /workspace/gate_eval/logs/calibration_noise{S}_seed{N}.log, calibrate.log, calibration_master.log"
echo "done when /workspace/gate_eval/gate_calibration.json exists"
