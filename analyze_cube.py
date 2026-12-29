""" Analysis for the cube runs (launch_cube.sh): per task, method and seed,
    every eval row, the mean and final eval success; and the paired per-seed
    differences of each exploration version against its own backbone
    (qc_explore vs qc, explore and frontier vs sqc). Everything read from files the runs
    wrote.

    Usage: python analyze_cube.py [/workspace/cube]
    ANALYZE_TASKS=t4,t3 selects tasks (default t4).
"""

import csv
import os
import pathlib
import sys

TASKS = tuple(os.environ.get('ANALYZE_TASKS', 't4').split(','))
METHODS = ('qc', 'qc_explore', 'qc_explore_mid', 'qc_explore_far', 'qcfql',
           'sqc', 'explore', 'frontier',
           'frontier_rep', 'frontier_random', 'frontier_cube',
           'frontier_cube_always')
PAIRS = (('qc_explore', 'qc'), ('qc_explore_mid', 'qc'),
         ('qc_explore_far', 'qc'), ('qc_explore_mid', 'qc_explore'),
         ('qc_explore_far', 'qc_explore'), ('explore', 'sqc'),
         ('frontier', 'sqc'), ('frontier', 'explore'),
         ('frontier_rep', 'sqc'), ('frontier_random', 'sqc'),
         ('frontier_rep', 'frontier_random'), ('frontier', 'qc'),
         ('frontier_cube', 'sqc'), ('frontier_cube', 'frontier'),
         ('frontier_cube', 'qc'),
         ('frontier_cube', 'frontier_cube_always'))
SEEDS = (0, 1, 2)


def read_eval(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main(base):
    base = pathlib.Path(base)
    for task in TASKS:
        seed_means = {}
        for method in METHODS:
            seed_means[method] = {}
            if not (base / task / method).exists():
                continue
            for s in SEEDS:
                p = base / task / method / f'seed{s}' / 'eval_log.csv'
                if not p.exists():
                    print(f'[{task}/{method}/seed{s}] MISSING {p}')
                    continue
                rows = read_eval(p)
                if not rows:
                    continue
                succ = [float(r['success_rate']) for r in rows]
                seed_means[method][s] = sum(succ) / len(succ)
                print(f'--- {task}/{method}/seed{s} ({len(rows)} evals)')
                for r in rows:
                    print(f"  step {int(r['env_step']):>8d}  success "
                          f"{float(r['success_rate']):.4f}  return "
                          f"{float(r['mean_return']):.3f}")
                print(f'  mean_eval_success {seed_means[method][s]:.4f}  '
                      f'final {succ[-1]:.4f}')

        for ex, bb in PAIRS:
            common = sorted(set(seed_means.get(ex, {}))
                            & set(seed_means.get(bb, {})))
            if not common:
                continue
            print(f'\n----- {task}: paired per-seed mean eval success, '
                  f'{ex} vs {bb} -----')
            wins = 0
            for s in common:
                va = seed_means[ex][s]
                vb = seed_means[bb][s]
                wins += int(va > vb)
                print(f'  seed{s}: {ex} {va:.4f}  {bb} {vb:.4f}  '
                      f'diff {va - vb:+.4f}')
            print(f'  seeds where {ex} > {bb}: {wins}/{len(common)}')

    return 0


if __name__ == '__main__':
    args = sys.argv[1:]
    sys.exit(main(args[0] if args else '/workspace/cube'))
