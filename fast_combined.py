""" FAST COMBINED: the combined method (QC-FQL training + critic
    best-of-16 over the one-step actor) on the fast engine -- seeds batched
    into one stacked model, the whole update compiled, replay on the GPU,
    vectorized environments. Same configs.yaml and the same command-line
    overrides as train_combined.py, plus --engine.seeds=0,1,2 to train all
    listed seeds in one process.

      python fast_combined.py --engine.seeds=0 --general.run_name=NAME
      python fast_combined.py --engine.seeds=0,1,2 --general.run_name=NAME
"""

import os
os.environ.setdefault('MUJOCO_GL', 'egl')

from fast.arms import FastCombinedArm
from fast.experiment import main

if __name__ == '__main__':
    main(FastCombinedArm)
