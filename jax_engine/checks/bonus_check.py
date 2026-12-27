""" Does the exploration bonus point at the chunks that put a new cube in
    place? Reads checkpoints and the dataset; trains nothing.

    Dataset moments are grouped by the cubes in place now and by how many
    steps later the next cube lands. Two scores per group, each for the bonus
    (world-model disagreement) and the critic. 50% = no better than chance.

        moment  how often a moment before a new cube scores higher than a
                moment with as many cubes in place and none in 200 steps
        chunk   how often the chunk the dataset played there beats a chunk
                the offline flow policy proposes at the same moment. This is
                the choice the bonus makes during collection. Compare with
                the "none" row, the same number where no cube follows.

    Usage: python -m jax_engine.checks.bonus_check ENV DATASET_DIR
           ENGINE_OFFLINE_CKPT CKPT... """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import pathlib
import sys

import numpy as np

from jax_engine.checks.data_coverage import in_place, task_goals

BINS = {'1-5': (1, 5), '6-50': (6, 50), '51-100': (51, 100),
        '101-200': (101, 200), 'none': None}
MAX_ROWS = 2000


def next_rise(k, end):
    """ Per step: steps until more cubes are in place than now, within the
        episode (a large number if never), and steps left in the episode. """
    n = len(k)
    last = np.flatnonzero(end)[np.searchsorted(np.flatnonzero(end),
                                               np.arange(n))]
    out = np.full(n, 10 ** 9)
    for c in range(k.max()):
        pos = np.where(k > c, np.arange(n), 10 ** 9)
        nxt = np.minimum.accumulate(pos[::-1])[::-1]
        sel = (k == c) & (nxt <= last)
        out[sel] = nxt[sel] - np.flatnonzero(sel)
    return out, last - np.arange(n)


def win_rate(a, b):
    """ How often a value of a beats a value of b, ties half. """
    b = np.sort(b)
    return float((np.searchsorted(b, a, 'left')
                  + np.searchsorted(b, a, 'right')).mean() / (2 * len(b)))


def collect(folder, goals, L):
    rng = np.random.default_rng(0)
    got = {}
    for fi, f in enumerate(sorted(pathlib.Path(folder).glob('*[0-9].npz'))):
        with np.load(f) as d:
            obs, act = d['observations'], d['actions']
            end = d['terminals'].astype(bool)
        end[-1] = True
        k = in_place(obs, goals)
        rise, left = next_rise(k, end)
        for c in range(len(goals)):
            for name, b in BINS.items():
                ok = (k == c) & (left >= L)
                ok &= ((rise > 200) & (left >= 200) if b is None
                       else (rise >= b[0]) & (rise <= b[1]))
                t = np.flatnonzero(ok)
                if len(t) == 0:
                    continue
                t = rng.permutation(t)[:MAX_ROWS]
                got.setdefault((c, name), []).append(
                    (obs[t], np.stack([act[t + j] for j in range(L)], 1),
                     fi * 10 ** 8 + t + rise[t]))
    out = {}
    for key, parts in got.items():
        o, a, e = (np.concatenate(x) for x in zip(*parts))
        p = rng.permutation(len(o))[:MAX_ROWS]
        out[key] = (o[p].astype(np.float32),
                    np.clip(a[p].reshape(len(p), -1), -1, 1).astype(
                        np.float32),
                    len(np.unique(e[p])))
    return out


def make_score_fn(qc_cfg, n):
    """ Per seed and moment: disagreement and critic score of the dataset's
        chunk (first) and of n chunks from the offline flow policy. """
    import jax
    import jax.numpy as jnp

    from jax_engine import nets as jn
    from jax_engine import qc as jqc
    from jax_engine import wm as jwm
    L, A = qc_cfg['chunk_len'], qc_cfg['action_dim']

    def one(qc, wm, off_flow, state, chunk, key):
        s = jnp.broadcast_to(state, (n + 1, state.shape[-1]))
        flow = jqc.flow_actions(off_flow, s[1:],
                                jax.random.normal(key, (n, L * A)),
                                qc_cfg['flow_steps'])
        c = jnp.concatenate([chunk[None], flow])
        q = jqc.agg(jn.critic_apply(qc['critic'], s, c), qc_cfg['q_agg'])
        d = jwm.path_disagreement(wm, jn.encode(wm, s), c.reshape(-1, L, A))
        return d, q.squeeze(-1)

    over_rows = jax.vmap(one, in_axes=(None, None, None, 0, 0, 0))
    return jax.jit(jax.vmap(over_rows, in_axes=(0, 0, 0, None, None, None)))


def main(env_name, folder, offline, paths):
    import jax

    from jax_engine import engine as je
    from jax_engine import run as jrun
    from jax_engine.config import load_config

    root = pathlib.Path(__file__).resolve().parents[2]
    config = load_config(root, [f'--general.env_name={env_name}'])
    goals = task_goals(env_name)
    L = int(config.chunk.chunk_len)
    data = collect(folder, goals, L)
    qc_cfg, _ = jrun.cfgs_from_config(
        config, next(iter(data.values()))[1].shape[1] // L)
    score = make_score_fn(qc_cfg, 16)
    off = je.load_checkpoint(offline)[0]['qc']['actor_bc_flow']
    for path in [offline] + paths:
        st = je.load_checkpoint(path)[0]
        res = {}
        for key, (o, a, _) in data.items():
            keys = jax.random.split(jax.random.PRNGKey(0), len(o))
            parts = [score(st['qc'], st['wm'], off, o[i:i + 100],
                           a[i:i + 100], keys[i:i + 100])
                     for i in range(0, len(o), 100)]
            res[key] = [np.concatenate([np.asarray(p[j]) for p in parts], 1)
                        for j in (0, 1)]
        print(f'\n===== {pathlib.Path(path).parent.name}/'
              f'{pathlib.Path(path).name}')
        print('cubes  new cube in  cubes     moment          chunk')
        print('now    (steps)      landed    bonus  critic   bonus  critic')
        for (c, name) in sorted(res, key=lambda x: (x[0], list(BINS).index(
                x[1]))):
            cols = []
            for x in res[(c, name)]:
                base = res.get((c, 'none'))
                y = base[0 if x is res[(c, name)][0] else 1] if base else None
                m = (np.nan if y is None or name == 'none' else np.mean(
                    [win_rate(x[s, :, 0], y[s, :, 0]) for s in range(len(x))]))
                r = ((x[:, :, :1] > x[:, :, 1:]).mean()
                     + (x[:, :, :1] == x[:, :, 1:]).mean() / 2)
                cols.append((m, r))
            ev = '' if name == 'none' else data[(c, name)][2]
            t = [f'{100 * v:5.0f}%' if np.isfinite(v) else '     -'
                 for v in (cols[0][0], cols[1][0], cols[0][1], cols[1][1])]
            print(f'{c:<6} {name:<12} {ev!s:<8} {t[0]}  {t[1]}  {t[2]}  '
                  f'{t[3]}')
    print('\nBONUS CHECK DONE')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
