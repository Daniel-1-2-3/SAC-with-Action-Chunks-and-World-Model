""" Part 5.1: per-eval comparison of the reference PyTorch run and the JAX
    engine run (control arm, same task, same seed, offline only), read
    ONLY from the files the runs wrote:

      reference out_dir:  eval_log.csv, metrics.jsonl
      jax out_dir:        seed<k>/eval_log.csv, seed<k>/metrics.jsonl

    Per eval step: success rate and mean return (from the eval CSVs), mean
    critic Q ('sac/critic_q') and mean world-model value (the TD-target
    mean: 'wm/diagnosis/td_target_mean' reference / 'wm/td_target_mean'
    jax), each from the last metrics row at or before the eval step.
    A sanity check, not a significance test.

    Usage:
      python compare_behaviour.py --torch-dir /workspace/behav/torch \
          --jax-dir /workspace/behav/jax --seed 0
"""

import argparse
import csv
import json
import pathlib


def read_evals(path):
    with open(path, newline='') as f:
        return {int(r['env_step']): (float(r['success_rate']),
                                     float(r['mean_return']))
                for r in csv.DictReader(f)}


def read_metrics(path, keys):
    """ Per key: a sorted list of (step, value) -- rows that lack a key
        (the reference's eval rows, or an arm that trains no world model)
        simply contribute nothing for it. """
    series = {k: [] for k in keys}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if 'step' not in d:
                continue
            for k in keys:
                if d.get(k) is not None:
                    series[k].append((int(d['step']), float(d[k])))
    for k in keys:
        series[k].sort(key=lambda r: r[0])
    return series


def at_or_before(series, key, step):
    best = None
    for s, v in series[key]:
        if s > step:
            break
        best = v
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--torch-dir', required=True)
    ap.add_argument('--jax-dir', required=True)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    tdir = pathlib.Path(args.torch_dir)
    jdir = pathlib.Path(args.jax_dir) / f'seed{args.seed}'

    t_evals = read_evals(tdir / 'eval_log.csv')
    j_evals = read_evals(jdir / 'eval_log.csv')
    t_m = read_metrics(tdir / 'metrics.jsonl',
                       ('sac/critic_q', 'wm/diagnosis/td_target_mean'))
    j_m = read_metrics(jdir / 'metrics.jsonl',
                       ('sac/critic_q', 'wm/td_target_mean'))

    steps = sorted(set(t_evals) & set(j_evals))
    if not steps:
        raise SystemExit(f'no common eval steps: reference '
                         f'{sorted(t_evals)}, jax {sorted(j_evals)}')
    missing = sorted(set(t_evals) ^ set(j_evals))
    if missing:
        print(f'WARNING: eval steps present in only one run: {missing}')

    def cell(a, b, w):
        if a is None or b is None:
            at = '   --' if a is None else f'{a:9.4f}'
            bt = '   --' if b is None else f'{b:9.4f}'
            return f'{at}/{bt} {"--":>{w}}'
        return f'{a:9.4f}/{b:9.4f} {b - a:+{w}.4f}'

    hdr = (f'{"step":>8} | {"success t/j":>15} {"diff":>7} | '
           f'{"return t/j":>17} {"diff":>8} | '
           f'{"critic_q t/j & diff":>29} | {"wm_value t/j & diff":>29}')
    print(hdr)
    for s in steps:
        ts, tr = t_evals[s]
        js, jr = j_evals[s]
        tq = at_or_before(t_m, 'sac/critic_q', s)
        jq = at_or_before(j_m, 'sac/critic_q', s)
        tw = at_or_before(t_m, 'wm/diagnosis/td_target_mean', s)
        jw = at_or_before(j_m, 'wm/td_target_mean', s)
        print(f'{s:>8} | {ts:7.3f}/{js:7.3f} {js - ts:+7.3f} | '
              f'{tr:8.2f}/{jr:8.2f} {jr - tr:+8.2f} | '
              f'{cell(tq, jq, 9)} | {cell(tw, jw, 9)}')
    if not t_m['wm/diagnosis/td_target_mean']:
        print('\nNOTE: the reference run wrote no world-model metrics -- '
              'train_combined.py trains NO world model. For the wm_value '
              'column the reference counterpart is train_wm_explore.py '
              'with --wm_explore.beta=0.')
    print('\nsanity check, not a significance test: different engines, '
          'different inits, same algorithm -- the curves should tell the '
          'same story, not match pointwise.')


if __name__ == '__main__':
    main()
