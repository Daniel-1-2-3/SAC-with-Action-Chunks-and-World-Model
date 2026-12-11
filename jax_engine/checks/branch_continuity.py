""" Part 6's branching check: a control branch started from the offline
    checkpoint must reproduce the continuous run's online phase exactly.
    Runs the engine twice -- (A) offline + online in one process, (B) load
    A's offline checkpoint, online only -- and compares every seed's
    episodes.csv and the final checkpoints bitwise.

    Step counts come from flags so the pod runs the brief's 2000 online
    steps against a real offline phase while the sandbox smoke stays tiny:

        /workspace/jax_venv/bin/python jax_engine/checks/branch_continuity.py \
            --offline 1000 --online 2000 [config overrides...]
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
    import numpy as np
    with open(a, 'rb') as f:
        xa = pickle.load(f)
    with open(b, 'rb') as f:
        xb = pickle.load(f)
    import jax
    la = jax.tree.leaves(xa['stacked'])
    lb = jax.tree.leaves(xb['stacked'])
    if len(la) != len(lb):
        return False
    return all(np.array_equal(p, q) for p, q in zip(la, lb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--offline', type=int, default=1000)
    ap.add_argument('--online', type=int, default=2000)
    ap.add_argument('--seeds', default='0,1,2,3,4,5')
    ap.add_argument('--work', default='/workspace/branch_check')
    # Dotted config overrides (--general.env_name=...) pass through to the
    # shared config loader.
    args, overrides = ap.parse_known_args()
    args.overrides = overrides
    work = pathlib.Path(args.work)
    if work.exists():
        shutil.rmtree(work)

    common = [
        '--arm=control', f'--seeds={args.seeds}',
        f'--general.num_offline_steps={args.offline}',
        f'--general.num_online_steps={args.online}',
        '--general.num_seed_steps=0', '--general.start_training=1',
        '--general.eval_every=1000000000',
        '--general.save_every=1000000000',
        '--general.offline_save_every=0',
        '--general.wandb_mode=disabled',
    ] + list(args.overrides)
    py = sys.executable
    env = dict(os.environ)

    print('=== continuous run (offline + online in one process)')
    subprocess.run([py, str(REPO / 'train_jax.py'),
                    f'--general.out_dir={work / "continuous"}'] + common,
                   check=True, cwd=REPO, env=env)
    print('=== branch run (load the offline checkpoint, online only)')
    subprocess.run([py, str(REPO / 'train_jax.py'),
                    f'--load={work / "continuous" / "engine_offline.ckpt"}',
                    f'--general.out_dir={work / "branch"}'] + common,
                   check=True, cwd=REPO, env=env)

    seeds = [int(s) for s in args.seeds.split(',')]
    ok = True
    for s in seeds:
        a = work / 'continuous' / f'seed{s}' / 'episodes.csv'
        b = work / 'branch' / f'seed{s}' / 'episodes.csv'
        same = a.exists() and b.exists() and filecmp.cmp(a, b, shallow=False)
        print(f'seed {s}: episodes.csv identical: {same}')
        ok &= same
    same_final = ckpt_equal(work / 'continuous' / 'engine_final.ckpt',
                            work / 'branch' / 'engine_final.ckpt')
    print(f'final checkpoints bitwise identical: {same_final}')
    ok &= same_final
    if ok:
        print(f'BRANCH CONTINUITY PASSED: the branch reproduces the '
              f'continuous run\'s {args.online} online steps exactly')
        return 0
    print('BRANCH CONTINUITY FAILED')
    return 1


if __name__ == '__main__':
    sys.exit(main())
