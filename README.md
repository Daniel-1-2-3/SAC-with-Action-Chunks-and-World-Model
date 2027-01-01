# A one-chunk world model for action-chunked RL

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

The one-chunk target (`--target=imagined`, `common/chunk_model.py`; `qc.py` and
`sqc.py`) is the second use of a world model: while training online, the
critic's target goes one imagined chunk past the real one. The model behind it
predicts the state, reward and end of the episode after a chunk.

| Arm | Flags |
|---|---|
| Plain | `--bonus=off` |
| Bonus only | `--bonus=on` |
| One-chunk target only | `--bonus=off --target=imagined` |
| Both (the method) | `--bonus=on --target=imagined` |

| Control | Flags | Question |
|---|---|---|
| Shuffled bonus | `--bonus=shuffled` | Does it matter which chunk is uncertain? |
| Random | `--bonus=random` | Is leaving the critic's choice as often enough? |
| DF-ExpEnse's score | `--bonus=critics --qc.ensemble=10` | Do critics do as well as a world model? |
| Real next chunk | `--target=real` | Does the longer target need a model? |
| More imagined chunks | `--target=imagined --chunk_model.imagined_chunks=2` | Is one the limit? |

## Running

    bash install.sh                      # once per pod
    bash launch.sh data q4               # 10M cube-quadruple data
    bash launch.sh arms sqc q2           # offline, then the four arms
    bash launch.sh controls sqc q2       # the controls, same offline model
    CRITICS=10 bash launch.sh critics sqc q2

`launch.sh` lists the other commands. Every setting is in `configs.yaml`.

## Shared code (`common/`)

`train.py` the loop: offline, then online, 3 seeds in one process.
`data.py` dataset files, including the 10M rotation. `replay.py` the buffer.
`world_model.py` TD-MPC2's latent model. `bonus.py` the bonus. `flow.py`,
`nets.py`, `optim.py` losses, networks and Adam. `envs.py` the simulators.
