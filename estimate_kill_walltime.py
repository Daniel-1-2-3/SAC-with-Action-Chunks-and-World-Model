""" Kill-test wall-time estimate from bench JSON files -- no hand
    arithmetic. Reads the jax_6seeds timings (from the merged bench.json
    or a standalone bench_jax_part output) and prints the estimate for:

      offline phase: 1M offline steps, 6 seeds, one process
      branches:      2 arms x 500k online steps, 6 seeds each, sequential

    Evaluations are EXCLUDED (the bench excludes them by design); the
    printed figure is gradient/interaction wall time only.

    Usage:
      python estimate_kill_walltime.py --bench /workspace/bench/bench.json
      python estimate_kill_walltime.py --bench /workspace/bench/jax6_fixed.json
"""

import argparse
import json

OFFLINE_STEPS = 1_000_000
ONLINE_STEPS = 500_000
ARMS = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bench', required=True)
    args = ap.parse_args()
    with open(args.bench) as f:
        d = json.load(f)
    r = d.get('jax_6seeds', d)
    assert r.get('engine') == 'jax' and int(r.get('seeds', 0)) == 6, \
        'need jax_6seeds timings'
    off = r['s_per_10k_offline'] / 10_000
    on = r['s_per_10k_online'] / 10_000
    t_off = OFFLINE_STEPS * off
    t_on = ARMS * ONLINE_STEPS * on
    print(f'from {args.bench} (jax_6seeds: '
          f'{r["s_per_10k_offline"]:.1f} s/10k offline, '
          f'{r["s_per_10k_online"]:.1f} s/10k online):')
    print(f'  offline phase, 1M steps, 6 seeds, one process: '
          f'{t_off:,.0f} s = {t_off / 3600:.1f} h')
    print(f'  online branches, 2 arms x 500k steps, sequential: '
          f'{t_on:,.0f} s = {t_on / 3600:.1f} h')
    print(f'  TOTAL (evals excluded): {(t_off + t_on) / 3600:.1f} h')
    print('  evals excluded by design: add ~(number of evals) x (50 '
          'episodes x episode seconds) on top; eval cadence 50k gives '
          '20 evals offline + 10 per branch.')


if __name__ == '__main__':
    main()
