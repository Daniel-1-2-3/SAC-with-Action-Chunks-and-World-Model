""" FAST TREE-EXPLORE: the tree-exploration arm (combined training + the
    world-model tree at online collection decisions, per-episode bandit) on
    the fast engine. Same configs.yaml and command-line overrides as
    train_tree_explore.py, plus --engine.seeds=0,1,2.

      python fast_tree_explore.py --engine.seeds=0 --general.run_name=NAME
      python fast_tree_explore.py --engine.seeds=0,1,2 --general.run_name=NAME
"""

import os
os.environ.setdefault('MUJOCO_GL', 'egl')

from fast.arms import FastTreeExploreArm
from fast.experiment import main

if __name__ == '__main__':
    main(FastTreeExploreArm)
