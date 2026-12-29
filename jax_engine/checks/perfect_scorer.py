""" When a --arm=frontier policy is stuck, are its 32 chunks bad or is the
    scoring bad?

    SQC plays until it is stuck (no new best number of cubes for 200 steps).
    From then on every one of the 32 chunks is tried in the real simulator,
    which is rewound afterwards, and the one that truly gets closest to
    placing one more cube is played. "Closest" is written by hand from the
    cube and gripper positions, so this is a yardstick, not a method.

        all     best of the explorer's 32 chunks
        actor   best of SQC's 16
        wide    best of the 16 from the policy saved before online training

    At every stuck decision it also prints how SQC's critic and the
    explorer's critic rank the 32 chunks against the truth.

    Usage: python -m jax_engine.checks.perfect_scorer ENV EPISODES OUT_CSV
           CKPT            (EPISODES per seed and pool) """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import csv
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np

STUCK, N_ACT, REPS = 200, 16, 2
POOLS = {'all': slice(0, 32), 'actor': slice(0, 16), 'wide': slice(16, 32)}
CENTER = np.array([0.425, 0.0, 0.0])


def in_place(obs, goals):
    n = len(goals)
    c = obs[19:19 + 9 * n].reshape(n, 9)[:, :3] / 10.0 + CENTER
    return np.linalg.norm(c - goals, axis=1) <= 0.04


def to_go(obs, goals):
    """ Hand-written distance to one more cube in place. """
    n = len(goals)
    c = obs[19:19 + 9 * n].reshape(n, 9)[:, :3] / 10.0 + CENTER
    grip = obs[12:15] / 10.0 + CENTER
    closed = obs[17] / 3.0
    # fingers stopped by a cube between them, not shut beside it
    grasped = obs[18] > 0.5 and 0.4 < closed < 0.77
    ok = np.linalg.norm(c - goals, axis=1) <= 0.04
    if ok.all():
        return 0.0
    best = 15.0

    def move(i, spot):
        """ carry cube i to spot """
        flat = np.linalg.norm(c[i, :2] - spot[:2])
        gap = np.linalg.norm(grip - c[i])
        if gap < 0.035 and grasped:
            z = spot[2] + 0.08 * np.clip((flat - 0.025) / 0.035, 0, 1)
            return 3.5 * flat + abs(c[i, 2] - z)
        side = np.linalg.norm(grip[:2] - c[i, :2])
        z = c[i, 2] + 0.09 * np.clip((side - 0.015) / 0.035, 0, 1)
        reach = 3.5 * side + abs(grip[2] - z)
        reach += 0.1 * (closed if gap > 0.02 else 1 - closed)
        return 0.6 + 3.5 * flat + reach

    for i in range(n):
        if ok[i]:
            continue
        near = np.linalg.norm(c[:, :2] - goals[i, :2], axis=1)
        near[i] = 9.0
        j = int(near.argmin())
        if near[j] > 0.045:
            best = min(best, move(i, goals[i]))
        else:
            # the spot is taken: that cube has to leave it first
            away = goals[i] + np.array([0.0, 0.08 if c[j, 1] >= goals[i, 1]
                                        else -0.08, 0.0])
            best = min(best, 2.5 + move(j, away))
    return best + 10.0 * (n - ok.sum())


def worker(conn, env_name):
    import mujoco
    import ogbench
    env = ogbench.make_env_and_datasets(env_name, env_only=True)
    u = env.unwrapped
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    keep = ('_success', '_reset_next_step', '_prev_qpos', '_prev_qvel',
            '_prev_ob_info')

    def save():
        s = np.empty(mujoco.mj_stateSize(u._model, spec))
        mujoco.mj_getState(u._model, u._data, s, spec)
        return s, {k: getattr(u, k) for k in keep if hasattr(u, k)}

    def load(x):
        mujoco.mj_setState(u._model, u._data, x[0], spec)
        mujoco.mj_forward(u._model, u._data)
        for k, v in x[1].items():
            setattr(u, k, v)

    conn.send('ready')
    while True:
        cmd, arg = conn.recv()
        if cmd == 'reset':
            obs, _ = env.reset(seed=arg)
            conn.send((np.asarray(obs, np.float32),
                       np.asarray(u.cur_task_info['goal_xyzs'])))
        elif cmd == 'try':
            chunks, goals = arg
            x, out = save(), []
            for c in chunks:
                load(x)
                for a in c:
                    o, _, done, *_ = u.step(a)
                    if done:
                        break
                out.append(0.0 if done else to_go(np.asarray(o), goals))
            load(x)
            conn.send(np.array(out))
        elif cmd == 'step':
            o, r, term, trunc, _ = env.step(arg)
            conn.send((np.asarray(o, np.float32), float(r), bool(term),
                       bool(trunc)))
        else:
            env.close()
            return


def ask(conns, idx, msgs):
    for i, m in zip(idx, msgs):
        conns[i].send(m)
    return [conns[i].recv() for i in idx]


def corr(a, b):
    return (np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 and b.std() > 1e-9
            else np.nan)


def main(env_name, episodes, out_csv, path):
    import jax
    import jax.numpy as jnp

    from jax_engine import engine as je
    from jax_engine import frontier as jfr
    from jax_engine import nets as jn
    from jax_engine import qc as jqc
    from jax_engine import run as jrun
    from jax_engine.checks.bonus_cost import free_gb
    from jax_engine.config import load_config

    root = pathlib.Path(__file__).resolve().parents[2]
    config = load_config(root, [f'--general.env_name={env_name}'])
    st = je.load_checkpoint(path)[0]
    assert 'frontier' in st, 'needs a --arm=frontier checkpoint'
    S = jax.tree.leaves(st['frontier']['d0'])[0].shape[0]
    qc_cfg, _ = jrun.cfgs_from_config(config, 5)
    L, A = qc_cfg['chunk_len'], qc_cfg['action_dim']
    pools = list(POOLS)
    who = [(s, p) for s in range(S) for p in pools for _ in range(REPS)]
    R, W = len(who), len(who) // S
    need, free = 7 + 0.75 * R, free_gb()
    print(f'free RAM {free:.0f} GB, needs {need:.0f} GB', flush=True)
    if free < need:
        raise SystemExit('not enough RAM free, not starting')

    def score(qc, fr, obs, key):
        c = jfr.candidates(qc, fr['flow'], obs, jax.random.normal(
            key, (2, obs.shape[0], N_ACT, L * A)), qc_cfg)
        s = jnp.repeat(obs, c.shape[1], axis=0)
        q = jqc.agg(jn.critic_apply(qc['critic'], s,
                                    c.reshape(-1, L * A)), qc_cfg['q_agg'])
        return c, q.reshape(c.shape[:2]), jfr.values(fr['critic'], obs, c)
    score = jax.jit(jax.vmap(score))

    ctx = mp.get_context('spawn')
    conns = []
    for _ in range(R):
        a, b = ctx.Pipe()
        ctx.Process(target=worker, args=(b, env_name), daemon=True).start()
        conns.append(a)
    [c.recv() for c in conns]
    rows, t0 = [], time.time()
    for ep in range(0, episodes, REPS):
        got = ask(conns, range(R), [('reset', 900_000_000 + 100_000 * s
                                     + ep + i % REPS)
                                    for i, (s, _) in enumerate(who)])
        obs, goals = np.stack([g[0] for g in got]), got[0][1]
        N = len(goals)
        best = np.array([in_place(o, goals).sum() for o in obs])
        since, alive = np.zeros(R, int), np.ones(R, bool)
        spell = np.zeros(R, bool)
        k = 0
        while alive.any():
            keys = jax.random.split(jax.random.PRNGKey(1000 * ep + k), S)
            k += 1
            c, q, e = (np.asarray(x).reshape((R,) + x.shape[2:]) for x in
                       score(st['qc'], st['frontier'],
                             jnp.asarray(obs.reshape(S, W, -1)), keys))
            c = c.reshape(R, -1, L, A)
            pick = q[:, :N_ACT].argmax(1)
            stuck = [i for i in range(R) if alive[i] and since[i] >= STUCK]
            for i in stuck:
                if not spell[i]:
                    spell[i] = True
                    rows.append(dict(kind='spell', seed=who[i][0],
                                     pool=who[i][1], at=int(best[i]),
                                     freed=0, i=i, ep=ep))
            for i, cost in zip(stuck, ask(conns, stuck, [
                    ('try', (c[i], goals)) for i in stuck])):
                gain = to_go(obs[i], goals) - cost
                p = np.arange(32)[POOLS[who[i][1]]]
                pick[i] = p[gain[p].argmax()]
                rows.append(dict(
                    kind='choice', seed=who[i][0], pool=who[i][1],
                    at=int(best[i]), best=gain.max(), random=gain.mean(),
                    best_actor=gain[:16].max(), best_wide=gain[16:].max(),
                    sqc=gain[q[i, :N_ACT].argmax()], explorer=gain[e[i].argmax()],
                    corr_sqc=corr(q[i], gain), corr_explorer=corr(e[i], gain)))
            for h in range(L):
                live = [i for i in range(R) if alive[i]]
                for i, (o, r, term, trunc) in zip(live, ask(conns, live, [
                        ('step', c[i, pick[i], h]) for i in live])):
                    obs[i] = o
                    n = int(in_place(o, goals).sum())
                    since[i] += 1
                    if n > best[i]:
                        if spell[i]:
                            next(x for x in reversed(rows) if x['kind'] ==
                                 'spell' and x['i'] == i)['freed'] = 1
                        best[i], since[i], spell[i] = n, 0, False
                    if term or trunc:
                        alive[i] = False
                        rows.append(dict(kind='episode', seed=who[i][0],
                                         pool=who[i][1], solved=int(term),
                                         most=int(best[i])))
        print(f'{ep + REPS}/{episodes} episodes, {time.time() - t0:.0f}s',
              flush=True)
    for c in conns:
        c.send(('close', None))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    print('\nnew cube placed after getting stuck, always playing the chunk '
          'that is truly best,\nby the most cubes in place until then')
    for p in pools:
        eps = [r for r in rows if r['kind'] == 'episode' and r['pool'] == p]
        t = []
        for a in range(N):
            x = [r['freed'] for r in rows if r['kind'] == 'spell'
                 and r['pool'] == p and r['at'] == a]
            t.append(f'{a}: {100 * np.mean(x):3.0f}% of {len(x):<4d}' if x
                     else f'{a}:    - of 0   ')
        print(f'{p:6s} ' + '   '.join(t) + f'   solved '
              f'{100 * np.mean([r["solved"] for r in eps]):.0f}% of '
              f'{len(eps)}')
    print('\nat each stuck decision: true progress of a chunk (roughly '
          'cm), and how far each critic\'s ranking of the 32 agrees with '
          'the truth (1 = fully, 0 = not at all)')
    for a in range(N):
        x = [r for r in rows if r['kind'] == 'choice' and r['at'] == a]
        if x:
            m = lambda k: np.nanmean([r[k] for r in x])
            print(f'{a} cubes, {len(x):5d} decisions   ' + '  '.join(
                f'{n} {100 * m(k):6.2f}' for n, k in (
                    ('best', 'best'), ('best SQC chunk', 'best_actor'),
                    ('best wide', 'best_wide'), ('random', 'random'),
                    ('SQC picks', 'sqc'), ('explorer picks', 'explorer')))
                  + f'   agreement SQC {m("corr_sqc"):+.2f}, explorer '
                  f'{m("corr_explorer"):+.2f}')
    print('PERFECT SCORER DONE')


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4])
