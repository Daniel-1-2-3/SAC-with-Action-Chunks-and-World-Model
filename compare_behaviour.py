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
    rows = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            rows.append((int(d['step']),
                         tuple(d.get(k) for k in keys)))
    rows.sort()
    return rows


def at_or_before(rows, step):
    best = None
    for s, vals in rows:
        if s <= step and all(v is not None for v in vals):
            best = vals
        if s > step:
            break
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

    hdr = (f'{"step":>8} | {"success t/j":>15} {"diff":>7} | '
           f'{"return t/j":>17} {"diff":>8} | {"critic_q t/j":>19} '
           f'{"diff":>9} | {"wm_value t/j":>19} {"diff":>9}')
    print(hdr)
    for s in steps:
        ts, tr = t_evals[s]
        js, jr = j_evals[s]
        tm = at_or_before(t_m, s)
        jm = at_or_before(j_m, s)
        tq, tw = (tm if tm else (float('nan'),) * 2)
        jq, jw = (jm if jm else (float('nan'),) * 2)
        print(f'{s:>8} | {ts:7.3f}/{js:7.3f} {js - ts:+7.3f} | '
              f'{tr:8.2f}/{jr:8.2f} {jr - tr:+8.2f} | '
              f'{tq:9.4f}/{jq:9.4f} {jq - tq:+9.4f} | '
              f'{tw:9.4f}/{jw:9.4f} {jw - tw:+9.4f}')
    print('\nsanity check, not a significance test: different engines, '
          'different inits, same algorithm -- the curves should tell the '
          'same story, not match pointwise.')


if __name__ == '__main__':
    main()
