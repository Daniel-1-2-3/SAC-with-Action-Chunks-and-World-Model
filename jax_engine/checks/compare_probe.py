""" Compare the per-decision logs of the Sep-16 torch probe
    (sep_online_probe.py CSV) and the JAX engine's explore_v1 run
    (seed<k>/decision_log.csv, written with JAX_ENGINE_DECISION_LOG=1),
    both branched from the same offline checkpoint.

    Distributional comparison, NOT bitwise: the two engines draw their
    candidate noise from different RNG streams, so individual decisions
    differ by construction; what must match is the mechanism --
    pick_changed rate, the novelty distribution, d_ref's trajectory,
    sigma_Q, and the bandit's behaviour.

      python compare_probe.py --sep sep_probe_seed0.csv \
          --jax .../explore_probe/seed0/decision_log.csv [more jax csvs]
"""

import argparse
import csv


# sep field -> jax field
PAIRS = [('pick_changed', 'pick_changed'),
         ('sigma_q', 'sigma_q'),
         ('novelty_mean', 'nu_mean'),
         ('disagreement_ratio', 'ratio_mean'),
         ('novelty_frac_active', 'nu_frac_active'),
         ('novelty_frac_saturated', 'nu_frac_saturated'),
         ('d_ref', 'd_ref'),
         ('bandit_arm', 'bandit_arm')]


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: (float(v) if v not in ('', 'nan') else
                             float('nan'))
                         for k, v in r.items()})
    return rows


def col(rows, key):
    import numpy as np
    v = np.asarray([r[key] for r in rows if key in r], float)
    return v[~np.isnan(v)]


def describe(v):
    import numpy as np
    if len(v) == 0:
        return 'n=0'
    return (f'n={len(v)} mean={v.mean():.4g} p10={np.percentile(v, 10):.4g} '
            f'p50={np.percentile(v, 50):.4g} p90={np.percentile(v, 90):.4g}')


def summarize(name, rows, field_of):
    import numpy as np
    print(f'\n== {name}: {len(rows)} decisions ==')
    for sep_f, jax_f in PAIRS:
        f = field_of(sep_f, jax_f)
        v = col(rows, f)
        if sep_f == 'pick_changed':
            print(f'  pick_changed: {int(v.sum())}/{len(v)} '
                  f'({v.mean():.4f})' if len(v) else '  pick_changed: n=0')
        elif sep_f == 'bandit_arm':
            if len(v):
                switches = int((v[1:] != v[:-1]).sum())
                print(f'  bandit_arm: frac explore={v.mean():.4f} '
                      f'switches={switches} (over {len(v)} decisions)')
        elif sep_f == 'd_ref':
            if len(v):
                print(f'  d_ref: first={v[0]:.4e} last={v[-1]:.4e} '
                      f'min={v.min():.4e} max={v.max():.4e}')
        else:
            print(f'  {sep_f}: {describe(v)}')
    # quarter-wise novelty + d_ref to see the warm-up
    steps = col(rows, 'step')
    if len(steps):
        import numpy as np
        qs = np.percentile(steps, [25, 50, 75])
        nu_f = field_of('novelty_mean', 'nu_mean')
        for lo, hi, tag in [(steps.min(), qs[0], 'Q1'),
                            (qs[2], steps.max(), 'Q4')]:
            sel = [r for r in rows
                   if lo <= r.get('step', float('nan')) <= hi]
            print(f'  [{tag} steps {int(lo)}-{int(hi)}] '
                  f'nu: {describe(col(sel, nu_f))} | d_ref last: '
                  f'{col(sel, "d_ref")[-1]:.4e}'
                  if col(sel, 'd_ref').size else f'  [{tag}] n=0')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sep', required=True,
                    help='sep_online_probe.py output CSV')
    ap.add_argument('--jax', nargs='+', required=True,
                    help='one or more seed<k>/decision_log.csv')
    args = ap.parse_args()

    summarize(f'SEP torch probe ({args.sep})', load(args.sep),
              lambda s, j: s)
    for p in args.jax:
        summarize(f'JAX engine ({p})', load(p), lambda s, j: j)
    print('\nBar: same mechanism = same ORDER of pick_changed rate, '
          'novelty distribution, d_ref trajectory, sigma_Q and bandit '
          'behaviour; decisions are not paired (different RNG streams), '
          'so bitwise equality is not expected.')


if __name__ == '__main__':
    main()
