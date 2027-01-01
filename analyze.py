""" Success of every seed over training, without and with the bonus.

    python analyze.py /workspace/runs/q4/sqc_dqc

    The last table compares whole learning curves: a seed's success averaged
    over all its online evaluations, minus the plain run's with the same seed
    and number of critics, with a 95% bootstrap interval over seeds. """

import csv
import pathlib
import re
import sys

import numpy as np


def main(folder):
    runs = {}
    for f in sorted(pathlib.Path(folder).glob('*/seed*/eval_log.csv')):
        with open(f) as h:
            runs.setdefault(f.parts[-3], {})[f.parts[-2]] = {
                int(r['env_step']): r for r in csv.DictReader(h)}
    last = {}
    for name, seeds in runs.items():
        print(f'\n{name}: success per seed ({", ".join(seeds)}), average, '
              'average return')
        for step in sorted(set.intersection(*(set(s) for s in
                                              seeds.values()))):
            p = [100 * float(s[step]['success_rate']) for s in seeds.values()]
            r = [float(s[step]['mean_return']) for s in seeds.values()]
            last[name] = sum(p) / len(p)
            print(f'  {step:8d}  ' + ' '.join(f'{x:4.0f}%' for x in p)
                  + f'  {last[name]:5.1f}%  {sum(r) / len(r):7.0f}')
    print('\nfinal success: '
          + ', '.join(f'{k} {v:.1f}%' for k, v in last.items()))
    compare(runs)


def compare(runs):
    arms = {}       # arm, seeds of all its folders together
    for name, seeds in runs.items():
        if name.startswith('offline'):
            continue
        arm = arms.setdefault(re.sub(r'_seeds\d+$', '', name), {})
        for s, rows in seeds.items():
            if rows:
                arm[s] = {k: 100 * float(r['success_rate'])
                          for k, r in rows.items()}
    print('\naverage success over the online phase, and minus plain:')
    for name, arm in arms.items():
        if not arm:
            continue
        critics = re.search(r'_\d+critics$', name)
        plain = arms.get('no_bonus' + (critics.group() if critics else ''), {})
        both = sorted(set(arm) & set(plain))
        mean = np.mean([np.mean(list(v.values())) for v in arm.values()])
        text = f'  {name:28s} {mean:5.1f}%'
        if name != 'no_bonus' and arm is not plain and both:
            d = []
            for s in both:      # the steps both runs have reached
                steps = sorted(set(arm[s]) & set(plain[s]))
                d.append(np.mean([arm[s][k] - plain[s][k] for k in steps]))
            d = np.array(d)
            draws = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
            lo, hi = np.percentile(draws, [2.5, 97.5])
            text += (f'   {d.mean():+5.1f} [{lo:+.1f}, {hi:+.1f}] over '
                     f'{len(d)} seeds: ' + ' '.join(f'{x:+.0f}' for x in d))
        print(text)


if __name__ == '__main__':
    main(sys.argv[1])
