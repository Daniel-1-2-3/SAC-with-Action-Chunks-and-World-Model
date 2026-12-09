""" FAST TREE-SWITCH: the tree arm whose explore amount is set per decision
    by the critic's stuck score, on the fast engine. Same configs.yaml and
    command-line overrides as train_tree_switch.py, plus --engine.seeds.

      python fast_tree_switch.py --engine.seeds=0 --general.run_name=NAME
      python fast_tree_switch.py --engine.seeds=0,1,2 --general.run_name=NAME
"""

import os
os.environ.setdefault('MUJOCO_GL', 'egl')

from fast.arms import FastTreeSwitchArm
from fast.experiment import main

if __name__ == '__main__':
    main(FastTreeSwitchArm)
