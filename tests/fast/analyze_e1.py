""" E1 analysis: old run-to-run spread, fast-vs-old curve tracking, and the
    exact equality of seed 0 between the 1-seed and 3-seed fast runs.

      python tests/fast/analyze_e1.py /workspace/e1
"""

import json
import pathlib
import sys

import numpy as np

KEYS = ('sac/critic_loss', 'sac/diagnosis/critic_q_real', 'sac/actor_loss',
        'sac/bc_flow_loss', 'sac/distill_loss')
TIME_KEYS = {'wall_time_s'}


def load_metrics(path):
    rows = [json.loads(line) for line in open(path)]
    series = {}
    for row in rows:
        for key, value in row.items():
            if key == 'step':
                continue
            series.setdefault(key, []).append((row['step'], value))
    return series


def align(a, b):
    sa = dict(a)
    sb = dict(b)
    steps = sorted(set(sa) & set(sb))
    return (np.array(steps), np.array([sa[s] for s in steps]),
            np.array([sb[s] for s in steps]))


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '/workspace/e1')
    old_a = load_metrics(root / 'old_a' / 'metrics.jsonl')
    old_b = load_metrics(root / 'old_b' / 'metrics.jsonl')
    fast1 = load_metrics(root / 'fast1' / 's0' / 'metrics.jsonl')
    fast3 = load_metrics(root / 'fast3' / 's0' / 'metrics.jsonl')

    print('--- old run-to-run spread (seed 0 twice) and fast-vs-old gap')
    for key in KEYS:
        if key not in old_a or key not in fast1:
            print(f'{key}: MISSING (old has {key in old_a}, fast has {key in fast1})')
            continue
        steps, va, vb = align(old_a[key], old_b[key])
        spread = np.abs(va - vb)
        _, vo, vf = align(old_a[key], fast1[key])
        gap = np.abs(vo - vf)
        scale = np.abs(vo).mean() + 1e-8
        print(f'{key}:')
        print(f'  old spread  max {spread.max():.6g}  mean {spread.mean():.6g}')
        print(f'  fast gap    max {gap.max():.6g}  mean {gap.mean():.6g} '
              f'({gap.mean() / scale * 100:.1f}% of scale)')

    print('--- seed 0: 1-seed fast run vs 3-seed fast run (must be exact)')
    mismatches = 0
    checked = 0
    keys = sorted(set(fast1) & set(fast3))
    for key in keys:
        if key in TIME_KEYS:
            continue
        steps, v1, v3 = align(fast1[key], fast3[key])
        checked += len(steps)
        bad = np.nonzero(v1 != v3)[0]
        nan_both = np.isnan(v1) & np.isnan(v3)
        bad = [i for i in bad if not nan_both[i]]
        if bad:
            mismatches += len(bad)
            i = bad[0]
            print(f'  MISMATCH {key} at step {steps[i]}: {v1[i]!r} vs {v3[i]!r} '
                  f'({len(bad)} of {len(steps)})')
    print(f'  {checked} metric values compared across {len(keys)} keys; '
          f'{mismatches} mismatches')

    print('--- eval rows')
    for name in ('old_a', 'old_b'):
        print(f'{name}: ', (root / name / 'eval_log.csv').read_text())
    for name in ('fast1', 'fast3'):
        print(f'{name}/s0: ', (root / name / 's0' / 'eval_log.csv').read_text())

    import torch
    c1 = torch.load(root / 'fast1' / 's0' / 'chunk_final.pt', map_location='cpu')
    c3 = torch.load(root / 'fast3' / 's0' / 'chunk_final.pt', map_location='cpu')
    identical = all(torch.equal(c1[g][k], c3[g][k])
                    for g in c1 for k in c1[g])
    print(f'final checkpoints of seed 0 bit-identical: {identical}')
    return 0 if (mismatches == 0 and identical) else 1


if __name__ == '__main__':
    raise SystemExit(main())
