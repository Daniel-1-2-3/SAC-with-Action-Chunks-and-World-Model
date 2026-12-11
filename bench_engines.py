""" Part 5 speed benchmark: PyTorch 1 seed vs JAX 1 seed vs JAX 6 seeds,
    explore_v1 arm, one command:

        nohup python bench_engines.py \
            --general.env_name=cube-triple-play-singletask-task4-v0 \
            > /workspace/bench/bench.log 2>&1 &

    Runs the three configurations SEQUENTIALLY (each subprocess gets the
    whole GPU), writes /workspace/bench/bench.json, and prints a table --
    every number in the table is read back from the JSON, nothing is
    hand-copied. The torch part runs in THIS interpreter's env (the
    training env); the JAX parts run in the JAX venv
    (--jax-python, default /workspace/jax_venv/bin/python).
"""

import argparse
import json
import pathlib
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jax-python',
                    default='/workspace/jax_venv/bin/python')
    ap.add_argument('--out-dir', default='/workspace/bench')
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--split-steps', type=int, default=500)
    ap.add_argument('--parse-only', action='store_true',
                    help='print the parsed arguments and exit (command '
                         'verification)')
    ap.add_argument('overrides', nargs='*')
    args, unknown = ap.parse_known_args()
    for u in unknown:
        if not u.startswith('--'):
            ap.error(f'unrecognized argument: {u}')
    args.overrides = list(args.overrides) + list(unknown)
    if args.parse_only:
        print(f'parse OK: overrides={args.overrides}')
        raise SystemExit(0)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    here = pathlib.Path(__file__).resolve().parent

    jobs = [
        ('pytorch_1seed', [sys.executable, str(here / 'bench_torch_part.py'),
                           '--out', str(out_dir / 'torch1.json')]),
        ('jax_1seed', [args.jax_python, str(here / 'bench_jax_part.py'),
                       '--seeds', '1',
                       '--out', str(out_dir / 'jax1.json')]),
        ('jax_6seeds', [args.jax_python, str(here / 'bench_jax_part.py'),
                        '--seeds', '6',
                        '--out', str(out_dir / 'jax6.json')]),
    ]
    results = {}
    for name, cmd in jobs:
        full = cmd + ['--warmup', str(args.warmup), '--steps',
                      str(args.steps), '--split-steps',
                      str(args.split_steps)] + list(args.overrides)
        print(f'=== {name}: {" ".join(full)}', flush=True)
        subprocess.run(full, check=True)
        with open(cmd[cmd.index('--out') + 1]) as f:
            results[name] = json.load(f)

    merged = out_dir / 'bench.json'
    with open(merged, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nwrote {merged}\n')

    cols = ('s_per_10k_offline', 's_per_10k_online',
            's_per_10k_online_per_seed', 'compilations_after_warmup',
            'peak_gpu_bytes')
    header = f'{"config":<14}' + ''.join(f'{c:>28}' for c in cols)
    print(header)
    for name, r in results.items():
        row = f'{name:<14}'
        for c in cols:
            v = r[c]
            row += f'{v:>28.1f}' if isinstance(v, float) else f'{v:>28}'
        print(row)
    print('\nper-section split of the instrumented online segment '
          '(seconds; see split_note in the JSON):')
    for name, r in results.items():
        parts = '  '.join(f'{k} {v:.1f}' for k, v in r['split_s'].items())
        print(f'  {name:<14} {parts}')
    speedup = (results['pytorch_1seed']['s_per_10k_online_per_seed']
               / results['jax_6seeds']['s_per_10k_online_per_seed'])
    speedup_off = (results['pytorch_1seed']['s_per_10k_offline']
                   / (results['jax_6seeds']['s_per_10k_offline'] / 6))
    print(f'\nspeedup of JAX 6 seeds over PyTorch 1 seed, PER SEED: '
          f'online {speedup:.2f}x, offline {speedup_off:.2f}x')


if __name__ == '__main__':
    main()
