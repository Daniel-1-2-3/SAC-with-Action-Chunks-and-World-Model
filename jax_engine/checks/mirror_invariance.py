""" The wandb mirror is LOG-ONLY: a run with the mirror on (wandb offline
    mode) must produce bitwise-identical local files -- episodes.csv,
    eval_log.csv, metrics.jsonl per seed, and the final checkpoint -- to a
    run with it off (wandb disabled). Both runs use identical settings and
    seeds, with --xla_gpu_deterministic_ops=true appended to XLA_FLAGS so
    any difference is the mirror's, not kernel noise.

    Usage (tiny counts; add config overrides as needed):
      python jax_engine/checks/mirror_invariance.py \
          --offline 8 --online 20 --seeds 0,1 --work /workspace/mirror_check
"""

import argparse
import filecmp
import os
import pathlib
import pickle
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]


def ckpt_equal(a, b):
    import jax
    import numpy as np
    with open(a, 'rb') as f:
        xa = pickle.load(f)
    with open(b, 'rb') as f:
        xb = pickle.load(f)
    la, lb = jax.tree.leaves(xa['stacked']), jax.tree.leaves(xb['stacked'])
    return len(la) == len(lb) and all(
        np.array_equal(p, q) for p, q in zip(la, lb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--offline', type=int, default=8)
    ap.add_argument('--online', type=int, default=20)
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--work', default='/workspace/mirror_check')
    args, overrides = ap.parse_known_args()
    work = pathlib.Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    common = [
        '--arm=explore_v1', f'--seeds={args.seeds}',
        f'--general.num_offline_steps={args.offline}',
        f'--general.num_online_steps={args.online}',
        '--general.num_seed_steps=0', '--general.start_training=1',
        '--general.eval_every=10', '--general.eval_episodes=1',
        '--general.log_every=5',
        '--general.save_every=1000000000',
        '--general.offline_save_every=0',
    ] + list(overrides)
    env = dict(os.environ)
    env['XLA_FLAGS'] = (env.get('XLA_FLAGS', '')
                        + ' --xla_gpu_deterministic_ops=true').strip()
    env['WANDB_DIR'] = str(work / 'wandb_home')
    # The reference evaluates on UNSEEDED env resets, so eval trajectories
    # differ between ANY two runs (mirror or not). For this check both runs
    # seed their eval resets identically, so every eval column except the
    # wall clock must match bitwise.
    env['JAX_ENGINE_SEED_EVAL_RESETS'] = '1'

    for name, mode in (('off', 'disabled'), ('on', 'offline')):
        print(f'=== mirror {name} (wandb_mode={mode})')
        subprocess.run([sys.executable, str(REPO / 'train_jax.py'),
                        f'--general.wandb_mode={mode}',
                        f'--general.out_dir={work / name}'] + common,
                       check=True, cwd=REPO, env=env)

    def eval_rows_sans_wallclock(path):
        """ eval_log.csv minus the wall_time_s column: wall clock is the
            one field no two runs of anything share. """
        import csv
        with open(path, newline='') as f:
            return [[v for k, v in row.items() if k != 'wall_time_s']
                    for row in csv.DictReader(f)]

    seeds = [int(s) for s in args.seeds.split(',')]
    ok = True
    for s in seeds:
        for fname in ('episodes.csv', 'metrics.jsonl'):
            a = work / 'off' / f'seed{s}' / fname
            b = work / 'on' / f'seed{s}' / fname
            same = a.exists() and b.exists() and \
                filecmp.cmp(a, b, shallow=False)
            print(f'seed {s} {fname}: identical (bitwise): {same}')
            ok &= same
        a = work / 'off' / f'seed{s}' / 'eval_log.csv'
        b = work / 'on' / f'seed{s}' / 'eval_log.csv'
        same = a.exists() and b.exists() and \
            eval_rows_sans_wallclock(a) == eval_rows_sans_wallclock(b)
        print(f'seed {s} eval_log.csv: identical except wall_time_s: '
              f'{same}')
        ok &= same
    same_ckpt = ckpt_equal(work / 'off' / 'engine_final.ckpt',
                           work / 'on' / 'engine_final.ckpt')
    print(f'final checkpoints bitwise identical: {same_ckpt}')
    ok &= same_ckpt
    if ok:
        print('MIRROR INVARIANCE PASSED: the wandb mirror changes no local '
              'file and no parameter')
        return 0
    print('MIRROR INVARIANCE FAILED')
    return 1


if __name__ == '__main__':
    sys.exit(main())
