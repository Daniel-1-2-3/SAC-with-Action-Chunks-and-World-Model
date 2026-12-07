""" E2 analysis: old vs fast tree-arm metrics side by side.

      python tests/fast/analyze_e2.py /workspace/e2/old_explore /workspace/e2/fast_explore/s0
      python tests/fast/analyze_e2.py /workspace/e2/old_switch /workspace/e2/fast_switch/s0 --switch
"""

import json
import pathlib
import sys

import numpy as np

KEYS = ('wm/loss_consistency', 'wm/loss_reward', 'wm/loss_value',
        'wm/loss_pi', 'wm/proposer_loss', 'sac/critic_loss',
        'sac/diagnosis/critic_q_real',
        'select/tree_grown_frac', 'select/pick_changed',
        'select/reach_picked',
        'select/trusted_frac_d1', 'select/trusted_frac_d2',
        'select/trusted_frac_d3', 'select/trusted_frac_d4',
        'wm/tree_drift_ratio_d1', 'wm/tree_drift_ratio_d2',
        'wm/tree_drift_ratio_d3', 'wm/tree_drift_ratio_d4')
SWITCH_KEYS = ('select/switch_stuck', 'select/switch_expected_progress',
               'select/switch_low_progress_rank',
               'select/switch_broken_promise_rank')


def load(path):
    series = {}
    for line in open(pathlib.Path(path) / 'metrics.jsonl'):
        row = json.loads(line)
        for key, value in row.items():
            if key != 'step':
                series.setdefault(key, []).append((row['step'], value))
    return series


def summarize(values):
    arr = np.array([v for _, v in values], dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return 'all-nan'
    tail = arr[len(arr) // 2:]
    return (f'first {arr[0]:+.4g}  last {arr[-1]:+.4g}  '
            f'secondhalf mean {tail.mean():+.4g} std {tail.std():.3g}')


def main():
    old = load(sys.argv[1])
    new = load(sys.argv[2])
    keys = KEYS + (SWITCH_KEYS if '--switch' in sys.argv else ())
    for key in keys:
        print(f'{key}:')
        print(f'  old : {summarize(old[key]) if key in old else "MISSING"}')
        print(f'  fast: {summarize(new[key]) if key in new else "MISSING"}')


if __name__ == '__main__':
    main()
