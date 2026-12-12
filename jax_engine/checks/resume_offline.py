""" Offline-resume checks (the crash-recovery mode), two parts:

    1. E9 equivalence: a continuous offline run of N steps vs an offline
       run of N/2 steps resumed (--resume-offline) to N in the SAME
       out_dir. The final checkpoints must be bitwise identical; the
       concatenated metrics.jsonl bitwise identical; eval_log.csv identical
       except wall_time_s (eval resets seeded for the check, as in
       mirror_invariance; deterministic ops on).

    2. Overflow-point plumbing: resume from a checkpoint whose update
       counter is EDITED to 499,998 (labeled: a doctored artifact, proving
       only the key-derivation path), run to 500,001 with an eval at step
       500,000 -- the exact step whose eval crashed the pod on 2026-12-12.

    Usage:
      python jax_engine/checks/resume_offline.py --steps 40 \
          --work /workspace/resume_check [config overrides...]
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


def eval_rows_sans_wallclock(path):
    import csv
    with open(path, newline='') as f:
        return [[v for k, v in row.items() if k != 'wall_time_s']
                for row in csv.DictReader(f)]


def run_train(env, out_dir, offline_steps, extra_args, overrides):
    cmd = [sys.executable, str(REPO / 'train_jax.py'), '--arm=control',
           '--seeds=0,1',
           f'--general.num_offline_steps={offline_steps}',
           '--general.num_online_steps=0',
           '--general.eval_episodes=1',
           '--general.save_every=1000000000',
           '--general.offline_save_every=0',
           '--general.wandb_mode=disabled',
           f'--general.out_dir={out_dir}'] + extra_args + list(overrides)
    subprocess.run(cmd, check=True, cwd=REPO, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=40)
    ap.add_argument('--work', default='/workspace/resume_check')
    args, overrides = ap.parse_known_args()
    work = pathlib.Path(args.work)
    if work.exists():
        shutil.rmtree(work)
    env = dict(os.environ)
    env['XLA_FLAGS'] = (env.get('XLA_FLAGS', '')
                        + ' --xla_gpu_deterministic_ops=true').strip()
    env['JAX_ENGINE_SEED_EVAL_RESETS'] = '1'
    half, full = args.steps // 2, args.steps
    eval_every = ['--general.eval_every=' + str(half),
                  '--general.log_every=' + str(max(half // 4, 1))]

    print(f'=== continuous run ({full} offline steps)')
    run_train(env, work / 'continuous', full, eval_every, overrides)
    print(f'=== first half ({half} steps)')
    run_train(env, work / 'resumed', half, eval_every, overrides)
    print(f'=== resume to {full}')
    run_train(env, work / 'resumed', full, eval_every + [
        f'--load={work / "resumed" / "engine_offline.ckpt"}',
        '--resume-offline'], overrides)

    ok = ckpt_equal(work / 'continuous' / 'engine_offline.ckpt',
                    work / 'resumed' / 'engine_offline.ckpt')
    print(f'final offline checkpoints bitwise identical: {ok}')
    for s in (0, 1):
        m = filecmp.cmp(work / 'continuous' / f'seed{s}' / 'metrics.jsonl',
                        work / 'resumed' / f'seed{s}' / 'metrics.jsonl',
                        shallow=False)
        e = (eval_rows_sans_wallclock(
                work / 'continuous' / f'seed{s}' / 'eval_log.csv')
             == eval_rows_sans_wallclock(
                work / 'resumed' / f'seed{s}' / 'eval_log.csv'))
        print(f'seed {s}: metrics.jsonl bitwise: {m}; eval_log.csv '
              f'identical except wall_time_s: {e}')
        ok &= m and e

    # ---- part 2: the overflow-point eval (PLUMBING ONLY: the checkpoint's
    # update counter is edited so the next eval lands on step 500,000; the
    # parameters inside are the tiny run's, so nothing here is a result)
    print('=== overflow-point probe (doctored update counter, plumbing '
          'only)')
    with open(work / 'resumed' / 'engine_offline.ckpt', 'rb') as f:
        blob = pickle.load(f)
    blob['extra']['n_updates'] = 499_998
    probe = work / 'probe'
    probe.mkdir(parents=True)
    with open(probe / 'doctored.ckpt', 'wb') as f:
        pickle.dump(blob, f)
    run_train(env, probe, 500_001, [
        f'--load={probe / "doctored.ckpt"}', '--resume-offline',
        '--general.eval_every=500000', '--general.log_every=500000'],
        overrides)
    rows = eval_rows_sans_wallclock(probe / 'seed0' / 'eval_log.csv')
    probe_ok = any(r[4] == '500000' for r in rows)
    print(f'eval at step 500000 completed (the step whose eval overflowed '
          f'uint32 before the fix): {probe_ok}')
    ok &= probe_ok

    if ok:
        print('RESUME OFFLINE PASSED: resumed run bitwise-identical to '
              'uninterrupted; step-500k eval runs')
        return 0
    print('RESUME OFFLINE FAILED')
    return 1


if __name__ == '__main__':
    sys.exit(main())
