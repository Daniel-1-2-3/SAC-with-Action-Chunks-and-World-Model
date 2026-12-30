""" Success of every seed over training, without and with the bonus.

    python analyze.py /workspace/runs/q4/sqc_dqc """

import csv
import pathlib
import sys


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


if __name__ == '__main__':
    main(sys.argv[1])
