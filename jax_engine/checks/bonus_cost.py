""" What the exploration bonus costs RIGHT NOW: play a saved qc_explore policy
    from the same starting states with the same candidate noise, bonus on and
    bonus off, and compare solves. Reads the checkpoint only; trains nothing.
    It measures the immediate cost of the changed picks, not their effect on
    what later training learns.

    Usage: python -m jax_engine.checks.bonus_cost CHECKPOINT ENV [EPISODES] """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import pathlib
import sys
import time


def free_gb():
    """ Container RAM left, counting reclaimable file cache as free. """
    for d, used, cap, key in (
            ('/sys/fs/cgroup/memory', 'memory.usage_in_bytes',
             'memory.limit_in_bytes', 'total_inactive_file'),
            ('/sys/fs/cgroup', 'memory.current', 'memory.max',
             'inactive_file')):
        try:
            u = int(open(f'{d}/{used}').read())
            c = int(open(f'{d}/{cap}').read())
            stat = dict(x.split() for x in open(f'{d}/memory.stat'))
            return (c - u + int(stat.get(key, 0))) / 1e9
        except (OSError, ValueError):
            pass
    return float('inf')


def main(ckpt, env_name, episodes):
    free = free_gb()
    print(f'free RAM {free:.0f} GB')
    if free < 12:
        raise SystemExit('under 12 GB free: not starting, it could crash the '
                         'training runs on this pod')
    import jax.numpy as jnp
    import numpy as np

    from jax_engine import engine as je
    from jax_engine import run as jrun
    from jax_engine.config import load_config

    root = pathlib.Path(__file__).resolve().parents[2]
    config = load_config(root, [f'--general.env_name={env_name}'])
    stacked, extra = je.load_checkpoint(ckpt)
    assert extra['arm'] == 'qc_explore' and 'nov' not in stacked, \
        'needs a 5-step qc_explore checkpoint'
    seeds, S = extra['seeds'], len(extra['seeds'])
    w = jnp.asarray(extra['calibration']['w'], jnp.float32)
    print(f'checkpoint at {extra["replay_n_added"]} online steps, '
          f'seeds {seeds}')
    envs = jrun.ParallelEnvs(config.general, seeds + seeds)
    L, A = int(config.chunk.chunk_len), envs.action_dim
    qc_cfg, _ = jrun.cfgs_from_config(config, A)
    select = je.make_select_fn(qc_cfg, {
        'n_candidates': int(config.chunk.qc_num_samples),
        'beta': float(config.wm_explore.beta), 'nu_cap': 1.0,
        'novelty_mode': 'disagreement', 'candidate_source': 'bc'})
    gate = jnp.ones(S, jnp.float32)
    wins, t0 = np.zeros((2, S, episodes)), time.time()
    changed = [0, 0]
    for ep in range(episodes):
        start = [900_000_000 + 1000 * int(s) + ep for s in seeds]
        obs = envs.reset(seeds=start + start)
        alive, k = np.ones(2 * S, bool), 0
        while alive.any():
            keys = jnp.stack([jrun._folded_key(15, (int(s), ep, k))
                              for s in seeds])
            acts = []
            for on in (True, False):
                part = obs[:S] if on else obs[S:]
                idx, crit, take, _, _ = select(
                    stacked['qc'], stacked['wm'], jnp.asarray(part), keys,
                    stacked['ema'], gate, w, on, None)
                acts.append(np.asarray(take).reshape(S, L, A))
                if on:
                    diff = np.asarray(idx != crit)[alive[:S]]
                    changed[0] += int(diff.sum())
                    changed[1] += len(diff)
            acts, k = np.concatenate(acts), k + 1
            for j in range(L):
                if not alive.any():
                    break
                for i, o in enumerate(envs.step(acts[:, j], alive=alive)):
                    if o is None:
                        continue
                    obs[i] = o[0]
                    wins[i // S, i % S, ep] = max(wins[i // S, i % S, ep],
                                                  float(o[4]))
                    if o[2] or o[3]:
                        alive[i] = False
        n = ep + 1
        if n % 10 == 0 or n == episodes:
            on, off = wins[0, :, :n], wins[1, :, :n]
            print(f'{n} episodes per seed, {(time.time() - t0) / 60:.0f} min '
                  f'| picks changed by the bonus '
                  f'{100 * changed[0] / max(changed[1], 1):.0f}%')
            for i, s in enumerate(seeds):
                print(f'   seed{s}  bonus ON {int(on[i].sum()):3d}/{n}   '
                      f'OFF {int(off[i].sum()):3d}/{n}')
            lost = int(((off == 1) & (on == 0)).sum())
            won = int(((off == 0) & (on == 1)).sum())
            print(f'   total  bonus ON {int(on.sum())}/{n * S}   OFF '
                  f'{int(off.sum())}/{n * S}   (same start: only OFF solved '
                  f'{lost}, only ON solved {won})', flush=True)
    envs.close()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2],
         int(sys.argv[3]) if len(sys.argv) > 3 else 100)
