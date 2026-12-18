""" JAX engine entry point: SQC control / explore_v1 / qc (official
    best-of-n QC) with seeds batched in one process. Usage (inside the JAX
    venv):

        /workspace/jax_venv/bin/python train_jax.py \
            --arm=control --seeds=0,1,2,3,4,5 \
            [--load=/path/engine_offline.ckpt] \
            [--general.num_offline_steps=...] [any config override]

    --arm and --seeds and --load are consumed here; everything else goes
    through the shared config loader, so config keys keep their names and
    meanings. Prints jax.devices() and exits without a GPU; asserts torch
    in this venv is CPU-only (the jax[cuda12]-clobbers-torch trap).
"""

import os

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('WANDB_BASE_URL', 'https://api.wandb.ai')

import pathlib
import sys


def main(argv):
    arm, seeds, load, resume = 'control', [0, 1, 2, 3, 4, 5], None, False
    rest = []
    for a in argv:
        if a.startswith('--arm='):
            arm = a.split('=', 1)[1]
        elif a.startswith('--seeds='):
            seeds = [int(x) for x in a.split('=', 1)[1].split(',')]
        elif a.startswith('--load='):
            load = a.split('=', 1)[1]
        elif a == '--resume-offline':
            resume = True
        else:
            rest.append(a)

    import jax
    print('jax devices:', jax.devices())
    import torch
    print('torch cuda available:', torch.cuda.is_available())
    assert not torch.cuda.is_available(), \
        'torch in the JAX venv must be CPU-only'

    from jax_engine import run as jrun
    from sac_chunked import experiment
    folder = pathlib.Path(__file__).resolve().parent
    config = experiment.load_config(folder, rest)
    out_dir = pathlib.Path(config.general.out_dir)
    print(f'ARM {arm} | seeds {seeds} | out {out_dir}'
          + (f' | {"resume" if resume else "branch"} from {load}'
             if load else ''))
    jrun.run(config, arm, seeds, out_dir, load_ckpt=load,
             resume_offline=resume)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
