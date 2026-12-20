""" Analysis for the hard2 runs (launch_hard2.sh): 2 tasks x 4 methods x 3
    seeds, 1M offline + 1M online.

    Per (task, method, seed): every online eval row is printed, then the
    mean eval success over the online phase, the final eval, and whether
    any eval reached success_rate >= 0.5. Per task: the 4-method table
    (mean over seeds). Disk usage is measured from the checkpoint files on
    disk; walltime from the runs' own eval_log wall_time_s column. Nothing
    here is estimated from anything but files the runs wrote.

    Usage: python analyze_hard2.py [/workspace/hard2]
"""

import csv
import pathlib
import sys

TASKS = ('p4', 'q3', 'q4')
METHODS = ('qc', 'qcfql', 'sqc', 'explore')
SEEDS = (0, 1, 2)


def read_eval(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def main(base):
    base = pathlib.Path(base)
    print('NOTE: q3 (cube-quadruple) runs here use the STANDARD 5M-'
          'transition cube-quadruple-play-v0 dataset. The published QC '
          'numbers for this environment used a 100M-transition dataset '
          '(qc repo README) and the published ACH numbers a 10M one '
          '(ACH paper App. D), so those published success rates are not '
          'directly comparable to this table.\n')
    for task in TASKS:
        per_method = {}
        for method in METHODS:
            rows_by_seed = {}
            for s in SEEDS:
                p = base / task / method / f'seed{s}' / 'eval_log.csv'
                if not p.exists():
                    print(f'[{task}/{method}/seed{s}] MISSING {p}')
                    continue
                rows = read_eval(p)
                if not rows:
                    print(f'[{task}/{method}/seed{s}] empty eval log')
                    continue
                rows_by_seed[s] = rows
                print(f'--- {task}/{method}/seed{s} '
                      f'({len(rows)} online evals)')
                for r in rows:
                    print(f"  step {int(r['env_step']):>8d}  "
                          f"success {float(r['success_rate']):.4f}  "
                          f"return {float(r['mean_return']):.2f}  "
                          f"wall {float(r['wall_time_s']):.0f}s")
                succ = [float(r['success_rate']) for r in rows]
                print(f"  seed{s}: mean_eval_success {sum(succ)/len(succ):.4f}"
                      f"  final {succ[-1]:.4f}"
                      f"  ever>=0.5 {int(max(succ) >= 0.5)}")
            if rows_by_seed:
                means, finals, evers = [], [], []
                for rows in rows_by_seed.values():
                    succ = [float(r['success_rate']) for r in rows]
                    means.append(sum(succ) / len(succ))
                    finals.append(succ[-1])
                    evers.append(int(max(succ) >= 0.5))
                n = len(means)
                per_method[method] = (sum(means) / n, sum(finals) / n,
                                      sum(evers) / n, n)
        # Per-seed mean eval success, kept for the paired comparisons.
        seed_means = {}
        for method in METHODS:
            seed_means[method] = {}
            for s in SEEDS:
                p = base / task / method / f'seed{s}' / 'eval_log.csv'
                if p.exists():
                    rows = read_eval(p)
                    if rows:
                        succ = [float(r['success_rate']) for r in rows]
                        seed_means[method][s] = sum(succ) / len(succ)

        print(f'\n===== {task}: method table (mean over seeds) =====')
        print(f'{"method":<9} {"seeds":>5} {"mean_eval_succ":>14} '
              f'{"final_succ":>10} {"frac_ever>=0.5":>14}')
        for method in METHODS:
            if method in per_method:
                m, f_, e, n = per_method[method]
                print(f'{method:<9} {n:>5d} {m:>14.4f} {f_:>10.4f} '
                      f'{e:>14.2f}')
            else:
                print(f'{method:<9} {"-":>5} {"(no runs found)":>14}')
        print()

        # Paired seed-by-seed comparisons (same seed, same offline data):
        # explore vs sqc shares the alpha-300 offline checkpoint, so each
        # seed pair differs only in the online method; sqc vs qcfql also
        # differs in select_n (and on q3 in alpha/offline phase).
        for a, b in (('explore', 'sqc'), ('sqc', 'qcfql')):
            common = sorted(set(seed_means.get(a, {}))
                            & set(seed_means.get(b, {})))
            print(f'----- {task}: paired per-seed mean eval success, '
                  f'{a} vs {b} -----')
            if not common:
                print('  (no seed present in both)\n')
                continue
            wins = 0
            for s in common:
                va, vb = seed_means[a][s], seed_means[b][s]
                wins += int(va > vb)
                print(f'  seed{s}: {a} {va:.4f}  {b} {vb:.4f}  '
                      f'diff {va - vb:+.4f}')
            print(f'  seeds where {a} > {b}: {wins}/{len(common)}\n')

    # ------------------------------------------------ disk (measured)
    ckpts = sorted(base.glob('*/*/engine_*.ckpt')) \
        + sorted(base.glob('*/*/*.ckpt'))
    seen = set()
    total = 0
    print('===== checkpoints on disk (measured) =====')
    for c in ckpts:
        if c in seen:
            continue
        seen.add(c)
        sz = c.stat().st_size
        total += sz
        print(f'  {sz / 1e9:7.2f} GB  {c}')
    print(f'  total {total / 1e9:.2f} GB in {len(seen)} checkpoint files')

    # ---------------------------------------------- walltime (measured)
    print('\n===== walltime (from each run\'s own eval_log wall_time_s) ====')
    for task in TASKS:
        for kind in sorted(base.glob(f'{task}/*')):
            if not kind.is_dir():
                continue
            p = kind / 'seed0' / 'eval_log.csv'
            if not p.exists():
                continue
            rows = read_eval(p)
            if rows:
                last = rows[-1]
                print(f'  {task}/{kind.name}: {float(last["wall_time_s"])/3600:.1f} h '
                      f'to env_step {int(last["env_step"])} '
                      f'(seed0 log, all seeds run in one process)')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else '/workspace/hard2'))
