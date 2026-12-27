""" How a --arm=frontier run is doing, from its files: when SQC got stuck,
    how often the explorer and SQC itself found new progress, per 100k steps.

    Usage: python -m jax_engine.checks.freed_rate RUN_DIR """

import csv
import pathlib
import sys

KEYS = ('spells_explorer', 'freed_explorer', 'spells_sqc', 'freed_sqc')


def pct(a, b):
    return f'{100 * a / b:3.0f}% of {b:<5}' if b else '   - of 0    '


def main(run):
    rows = [r for p in sorted(pathlib.Path(run).glob('seed*/episodes.csv'))
            for r in csv.DictReader(open(p))]
    if not rows:
        raise SystemExit('no finished episodes yet')
    bins = {}
    for r in rows:
        bins.setdefault((int(r['end_step']) - 1) // 100000, []).append(r)
    print('online steps   explorer freed   SQC freed       solved  '
          'most cubes in place')
    for b, rs in sorted(bins.items()) + [('all', rows)]:
        n = {k: sum(int(r[k]) for r in rs) for k in KEYS}
        name = b if b == 'all' else f'{b}00k-{b + 1}00k'
        most = [int(r['most_progress']) for r in rs]
        print(f'{name:<14} {pct(n[KEYS[1]], n[KEYS[0]]):<16} '
              f'{pct(n[KEYS[3]], n[KEYS[2]]):<15} '
              f'{sum(int(r["success_ever"]) for r in rs):>4}/{len(rs):<5}'
              + '  '.join(f'{k}:{100 * most.count(k) / len(most):.0f}%'
                          for k in range(max(most) + 1)))


if __name__ == '__main__':
    main(sys.argv[1])
