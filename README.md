# World-model exploration for action-chunked RL

Four methods, each in one file, each with the exploration bonus on or off.

| File | Method |
|---|---|
| `qc.py` | Official QC: 32 chunks from a flow that copies the data, the critic picks one |
| `sqc.py` | SQC: official QC-FQL training, 16 chunks from its one-step actor, the critic picks one |
| `sqc_dqc.py` | SQC with the goal-conditioned critic of DQC (Decoupled Q-chunking) |
| `sqc_dqc_contrast.py` | The same, and the critic also learns to tell a goal that was really reached from ones that were not |

The bonus (`--bonus=on`, `common/bonus.py`) adds the disagreement of a world
model's dynamics heads to the critic's scores, only when choosing what to play
while collecting online data. Training code and evaluation are the same either
way.

## Running

    bash install.sh                      # once per pod
    bash launch.sh data q4               # 10M cube-quadruple data
    bash launch.sh all sqc_dqc q4        # offline, then both online runs

`launch.sh` lists the other commands. Every setting is in `configs.yaml`.

## Shared code (`common/`)

`train.py` the loop: offline, then online, 3 seeds in one process.
`data.py` dataset files, including the 10M rotation. `replay.py` the buffer.
`world_model.py` TD-MPC2's latent model. `bonus.py` the bonus. `flow.py`,
`nets.py`, `optim.py` losses, networks and Adam. `envs.py` the simulators.
