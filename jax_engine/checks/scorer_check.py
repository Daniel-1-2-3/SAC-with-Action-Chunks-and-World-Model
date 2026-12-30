""" Which way of training a critic can tell good chunks from bad ones when
    the policy is stuck? Nothing here touches a training run.

    1. SQC plays until stuck (no new best number of cubes for 200 steps).
       From there all 32 chunks are tried in the simulator, which is rewound,
       to get the true progress of each (perfect_scorer.py's yardstick).
    2. Critics are trained on the dataset alone. All learn "how soon
       will one more cube be in place": 1 when the count rises, 0 when it
       drops, else 0.95 x the best candidate's value at the next state.
           real       the dataset as it is
           mix_near   half the rows with the idle cubes put in their spots
                      (mixing.py), after renumbering the identical cubes, and
                      with more chunks that START with the handled cube near
                      a spot. Never chosen by how the chunk ends.
           one_cube   judges one cube and one spot at a time and does not see
                      the other cubes, so every placement anywhere on the
                      table is an example. Its value for a chunk is that of
                      the best cube that is not in place yet.
           one_cube_low   the same, the lower of its two heads in the target
           learned    one_cube_low without being told anything about cubes:
                      the parts of the state and their targets are found from
                      observations and rewards (jax_engine/parts.py)
    3. Every critic ranks the 32 chunks of 1.
    4. Every critic plays on from the same stuck moments, 300 steps, picking
       among the same kind of candidates. THIS is the result that counts.
           sqc, explorer   the critics in the checkpoint
           random          one of the 32 at random
           truth           the chunk that is truly best

    Usage: python -m jax_engine.checks.scorer_check ENV DATASET_DIR OUT_DIR
           CKPT [EPISODES] [TRAIN_STEPS]      (needs --arm=frontier's CKPT)
    VARIANTS=learned (or a comma list) in the environment picks the critics.
    A second run with the same OUT_DIR reuses the stuck moments. With
    TRAIN_STEPS 0 it only plays whole episodes (EPISODES per seed) with the
    critics trained before:
        sqc              SQC alone, as in the training runs' evals
        <critic> stuck   SQC, the critic takes over whenever it is stuck
        <critic> always  the critic picks among all 32 from the first step
        <critic> flow    the same among the 16 chunks of the flow policy
                         saved before online training: no online data at all
    """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import multiprocessing as mp
import pathlib
import pickle
import sys
import time

import numpy as np

from jax_engine import parts
from jax_engine.checks import mixing
from jax_engine.checks.perfect_scorer import corr, in_place, to_go

STUCK, LIMIT, PLAY, N_ACT = 200, 1000, 300, 16
VARIANTS = tuple(os.environ.get(
    'VARIANTS', 'real,mix_near,one_cube,one_cube_low').split(','))
BATCH, N_TARGET, DISCOUNT = 256, 8, 0.95
KEEP = ('_success', '_reset_next_step', '_prev_qpos', '_prev_qvel',
        '_prev_ob_info')


# ------------------------------------------------------------ simulator pool

def start_env(env_name):
    global U, SPEC, GOALS
    import mujoco
    import ogbench
    U = ogbench.make_env_and_datasets(env_name, env_only=True).unwrapped
    U.reset(seed=0)
    SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
    GOALS = np.asarray(U.cur_task_info['goal_xyzs'])


def save():
    import mujoco
    s = np.empty(mujoco.mj_stateSize(U._model, SPEC))
    mujoco.mj_getState(U._model, U._data, s, SPEC)
    return s, {k: getattr(U, k) for k in KEEP if hasattr(U, k)}


def load(x):
    import mujoco
    mujoco.mj_setState(U._model, U._data, x[0], SPEC)
    mujoco.mj_forward(U._model, U._data)
    for k, v in x[1].items():
        setattr(U, k, v)


def reset(seed):
    obs, _ = U.reset(seed=seed)
    return np.asarray(obs, np.float32), save(), GOALS


def step(job):
    """ (state, chunk) -> obs, state, cubes in place after each step. """
    load(job[0])
    n = []
    for a in job[1]:
        o, *_ = U.step(a)
        n.append(int(in_place(o, GOALS).sum()))
        if n[-1] == len(GOALS):
            break
    return np.asarray(o, np.float32), save(), n


def truth(job):
    """ (state, chunks) -> yardstick distance left after each chunk. """
    out = []
    for c in job[1]:
        load(job[0])
        for a in c:
            o, *_ = U.step(a)
            if in_place(o, GOALS).all():
                break
        out.append(to_go(np.asarray(o), GOALS))
    return np.array(out)


# --------------------------------------------------------------------- main

def collect(pool, S, episodes, cand, sqc_values):
    """ Stuck moments and the truth about the 32 chunks there. Half of the
        episodes go on with SQC's pick, half with the truly best chunk, so
        that enough of them get as far as the last cube. """
    who = [(s, m, e) for s in range(S) for m in ('sqc', 'best')
           for e in range(episodes)]
    got = pool.map(reset, [700_000_000 + 100_000 * s + e + 50_000 *
                           (m == 'best') for s, m, e in who], chunksize=1)
    obs, state, goals = [g[0] for g in got], [g[1] for g in got], got[0][2]
    best = [int(in_place(o, goals).sum()) for o in obs]
    R = len(who)
    since, alive, spell = [0] * R, [True] * R, [False] * R
    seed = np.array([w[0] for w in who])
    starts, picks = [], []
    for k in range(LIMIT // 5):
        if not any(alive):
            break
        o = np.stack(obs)
        c = cand(o, seed, k)
        q = sqc_values(o, seed, c)
        pick = q[:, :N_ACT].argmax(1)
        ask = [i for i in range(R) if alive[i] and since[i] >= STUCK
               and (who[i][1] == 'best' or k % 4 == 0)]
        for i in range(R):
            if alive[i] and since[i] >= STUCK and not spell[i]:
                spell[i] = True
                starts.append(dict(seed=who[i][0], at=best[i], obs=obs[i],
                                   state=state[i]))
        for i, cost in zip(ask, pool.map(truth, [(state[i], c[i])
                                                 for i in ask], chunksize=1)):
            gain = to_go(obs[i], goals) - cost
            picks.append(dict(seed=who[i][0], at=best[i], obs=obs[i],
                              chunks=c[i], gain=gain,
                              now=int(in_place(obs[i], goals).sum())))
            if who[i][1] == 'best':
                pick[i] = gain.argmax()
        live = [i for i in range(R) if alive[i]]
        for i, (o1, s1, n) in zip(live, pool.map(step, [
                (state[i], c[i, pick[i]]) for i in live], chunksize=1)):
            obs[i], state[i] = o1, s1
            for x in n:
                since[i] += 1
                if x > best[i]:
                    best[i], since[i], spell[i] = x, 0, False
            alive[i] = n[-1] < len(goals)
        if k % 40 == 39:
            print(f'  step {5 * k + 5}: {len(starts)} stuck moments, '
                  f'{sum(x["at"] == len(goals) - 1 for x in starts)} of '
                  'them with one cube left', flush=True)
    return dict(starts=starts, picks=picks, goals=goals)


def read_data(folder):
    obs, act, start, ends, n = [], [], [], [], 0
    for f in sorted(pathlib.Path(folder).glob('*.npz')):
        if f.name.endswith('-val.npz'):
            continue
        with np.load(f) as d:
            o, a = d['observations'], d['actions']
            end = np.flatnonzero(d['terminals'])
        last = end[np.minimum(np.searchsorted(end, np.arange(len(o))),
                              len(end) - 1)]
        start.append(n + np.flatnonzero(np.arange(len(o)) + 5 <= last))
        ends.append((n + last).astype(np.int32))
        obs.append(o.astype(np.float32))
        act.append(np.clip(a, -1 + 1e-5, 1 - 1e-5).astype(np.float32))
        n += len(o)
    return tuple(np.concatenate(x) for x in (obs, act, start, ends))


def near_rows(obs, start, goals):
    """ rows where a cube in or by the gripper is within 8 cm of a spot """
    keep = []
    for j in range(0, len(start), 500_000):
        t = start[j:j + 500_000]
        _, a, _, b = mixing.handled(obs[t], goals)
        keep.append(t[(a < 0.08) & (b < 0.08)])
    return np.concatenate(keep)


def make_batch(rng, data, goals, variant, m):
    obs, act, start, near = data
    t = start[rng.integers(0, len(start), m)]
    if variant == 'mix_near':
        t[:m // 4] = near[rng.integers(0, len(near), m // 4)]
    win = obs[t[:, None] + np.arange(6)]
    chunk = act[t[:, None] + np.arange(5)].reshape(m, -1)
    if variant == 'mix_near':
        win = mixing.swap_names(rng, win, len(goals))
        win[:m // 4] = mixing.name_nearest(win[:m // 4], goals)
    s, s2 = win[:, 0].copy(), win[:, -1].copy()
    if variant != 'real':
        h = m // 2
        # half of these with every idle cube moved, the rest with a few
        p = np.where(np.arange(h) % 2, 1.0, rng.random(h))
        a, b, ok = mixing.mix(rng, win[:h], goals, p)
        s[:h][ok], s2[:h][ok] = a[ok], b[ok]
    n, n2 = mixing.count(s, goals), mixing.count(s2, goals)
    return s, chunk, s2, np.sign(n2 - n).astype(np.float32), n, s2


def make_batch_one(rng, data, goals, m):
    """ One cube and one spot per row. The spot is where the cube lies later
        in the same episode (half the rows), a spot of the task or a random
        place on the table. """
    obs, act, start, _, end = data
    t = start[rng.integers(0, len(start), m)]
    s, s2 = obs[t], obs[t + 5]
    chunk = act[t[:, None] + np.arange(5)].reshape(m, -1)
    N, r = len(goals), np.arange(m)
    i = np.where(rng.random(m) < 0.75, mixing.handled(s, goals)[0],
                 rng.integers(0, N, m))
    later = np.minimum(t + rng.integers(5, 200, m), end[t])
    spot = mixing.cubes(obs[later], N)[r, i].astype(np.float64)
    lies = np.abs(spot[:, 2] - 0.02) < 0.01
    spot[:, :2] += rng.uniform(-0.02, 0.02, (m, 2))
    table = np.c_[rng.uniform(0.3, 0.55, m), rng.uniform(-0.3, 0.3, m)]
    u = rng.random(m)
    task = u < 0.25
    spot[task] = goals[rng.integers(0, N, m)][task]
    other = ~task & ((u < 0.5) | ~lies)
    spot[other, :2] = table[other]
    spot[:, 2] = 0.02
    there = [np.linalg.norm(mixing.cubes(x, N)[r, i] - spot, axis=1) <= 0.04
             for x in (s, s2)]
    sign = np.where(there[1], 1.0, 0.0).astype(np.float32)
    sign[there[0]] = np.where(there[1], 2.0, -1.0)[there[0]]   # 2: skipped
    return (mixing.one_cube(s, i, spot), chunk, mixing.one_cube(s2, i, spot),
            sign, mixing.count(s, goals), s2)


def batch_for(rng, data, goals, variant, m, found=None):
    if variant == 'learned':
        f, moved = found
        s, chunk, s2, sign, full = parts.batch(
            f, rng, data[0], data[1], data[2], data[4], moved, m)
        # padded to the size of an observation, so all variants share a shape
        pad = lambda x: np.pad(x, ((0, 0), (0, full.shape[1] - x.shape[1])))
        return pad(s), chunk, pad(s2), sign, np.zeros(m, int), full
    if variant.startswith('one_cube'):
        return make_batch_one(rng, data, goals, m)
    return make_batch(rng, data[:4], goals, variant, m)


def main(env_name, folder, out, ckpt, episodes=12, steps=40_000):
    import jax
    import jax.numpy as jnp

    from jax_engine import engine as je
    from jax_engine import frontier as jfr
    from jax_engine import nets as jn
    from jax_engine import novelty, optim
    from jax_engine import qc as jqc
    from jax_engine import run as jrun
    from jax_engine.checks.bonus_cost import free_gb
    from jax_engine.config import load_config

    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = pathlib.Path(__file__).resolve().parents[2]
    config = load_config(root, [f'--general.env_name={env_name}'])
    st = je.load_checkpoint(ckpt)[0]
    if 'frontier' not in st:
        # an SQC run without an explorer: whole episodes only, and "flow" is
        # its current flow policy
        assert steps == 0, 'training needs a --arm=frontier checkpoint'
        st = {**st, 'frontier': {
            'critic': st['qc']['critic'], 'flow': st['qc']['actor_bc_flow'],
            'd0': np.ones(jax.tree.leaves(st['qc']['critic'])[0].shape[0])}}
    qc_cfg, _ = jrun.cfgs_from_config(config, 5)
    D = qc_cfg['chunk_len'] * qc_cfg['action_dim']
    assert D == 25
    fr = st['frontier']
    S = jax.tree.leaves(fr['d0'])[0].shape[0]
    size = sum(f.stat().st_size for f in pathlib.Path(folder).glob('*.npz'))
    W = min(16, max(2, (os.cpu_count() or 4) // 2))
    need, free = 10 + 0.8 * W, free_gb()
    print(f'free RAM {free:.0f} GB, needs about {need:.0f} GB, dataset files '
          f'{size / 1e9:.1f} GB, {W} simulators', flush=True)
    if free < need:
        raise SystemExit('not enough RAM free, not starting')
    pool = mp.get_context('spawn').Pool(W, start_env, (env_name,))

    at = lambda tree, i: jax.tree.map(lambda x: x[i], tree)

    @jax.jit
    def _cand(qc, flow, o, key):
        return jfr.candidates(qc, flow, o, jax.random.normal(
            key, (2, o.shape[0], N_ACT, D)), qc_cfg)

    @jax.jit
    def _sqc(critic, o, c):
        s = jnp.repeat(o, c.shape[1], axis=0)
        return jqc.agg(jn.critic_apply(critic, s, c.reshape(-1, D)),
                       qc_cfg['q_agg']).reshape(c.shape[:2])

    _val = jax.jit(jfr.values)

    def by_seed(f, seed, o, *rest):
        """ f(seed, obs, ...) on each seed's rows, padded to a fixed size """
        res = None
        for s in range(S):
            idx = np.flatnonzero(seed == s)
            for j in range(0, len(idx), 128):
                i = idx[j:j + 128]
                pad = np.resize(i, 128)
                x = np.asarray(f(s, o[pad], *[r[pad] for r in rest]))
                if res is None:
                    res = np.zeros((len(o),) + x.shape[1:], np.float32)
                res[i] = x[:len(i)]
        return res

    def cand(o, seed, k):
        return by_seed(lambda s, x: _cand(
            at(st['qc'], s), at(fr['flow'], s), x, jax.random.PRNGKey(
                7919 * k + s)), seed, o).reshape(len(o), 2 * N_ACT, 5, 5)

    def scorer(name):
        def f(o, seed, c):
            c = c.reshape(len(o), 2 * N_ACT, D)
            if name == 'sqc':
                return by_seed(lambda s, x, y: _sqc(
                    at(st['qc']['critic'], s), x, y), seed, o, c)
            i = None if name == 'explorer' else VARIANTS.index(name)
            if name == 'learned':
                f = found[0]
                look = lambda j: np.pad(v := parts.view(
                    f, o, np.full(len(o), j), np.tile(f['goal'][j], (
                        len(o), 1))), ((0, 0), (0, o.shape[1] - v.shape[1])))
                v = [by_seed(lambda s, x, y: _val(
                    at(new['critic'], i * S + s), x, y), seed, look(j), c)
                    for j in range(len(f['idx']))]
                return np.where(parts.done(f, o).T[:, :, None], -1.0,
                                v).max(0)
            if name.startswith('one_cube'):
                v = [by_seed(lambda s, x, y: _val(
                    at(new['critic'], i * S + s), x, y), seed,
                    mixing.one_cube(o, np.full(len(o), j), np.broadcast_to(
                        goals[j], (len(o), 3))), c) for j in range(N)]
                there = np.linalg.norm(mixing.cubes(o, N) - goals,
                                       axis=-1) <= 0.04
                return np.where(there.T[:, :, None], -1.0, v).max(0)
            return by_seed(lambda s, x, y: _val(
                at(fr['critic'], s) if i is None else at(new['critic'],
                                                        i * S + s), x, y),
                seed, o, c)
        return f

    # 1. stuck moments ----------------------------------------------------
    f = out / 'stuck.pkl'
    t0 = time.time()
    if f.exists():
        stuck = pickle.load(open(f, 'rb'))
    else:
        print('1. playing until stuck', flush=True)
        stuck = collect(pool, S, episodes, cand, scorer('sqc'))
        pickle.dump(stuck, open(f, 'wb'))
    goals = stuck['goals']
    N = len(goals)
    print(f'{len(stuck["starts"])} stuck moments, {len(stuck["picks"])} '
          f'decisions with the truth, {time.time() - t0:.0f}s', flush=True)

    if steps == 0:
        new = jax.tree.map(jnp.asarray, pickle.load(open(
            out / 'critics.pkl', 'rb')))
        ones = [v for v in VARIANTS if v != 'real' and v != 'mix_near']
        if 'learned' in VARIANTS:
            found = (pickle.load(open(out / 'parts.pkl', 'rb')), None)
        players = [('sqc', '')] + [(v, h) for v in ones
                                   for h in ('stuck', 'always', 'flow')]
        eps = [dict(by=p, seed=s, e=e) for p in players for s in range(S)
               for e in range(episodes)]
        for x, (o, st0, _) in zip(eps, pool.map(reset, [
                300_000_000 + 100_000 * x['seed'] + x['e'] for x in eps],
                chunksize=4)):
            n = int(in_place(o, goals).sum())
            x.update(obs=o, state=st0, best=n, since=0, ret=0, done=False)
        t0 = time.time()
        for k in range(LIMIT // 5):
            live = [x for x in eps if not x['done']]
            if not live:
                break
            o = np.stack([x['obs'] for x in live])
            seed = np.array([x['seed'] for x in live])
            c = cand(o, seed, 200_000 + k)
            pick = scorer('sqc')(o, seed, c)[:, :N_ACT].argmax(1)
            for v, how in players[1:]:
                i = np.array([j for j, x in enumerate(live)
                              if x['by'] == (v, how) and
                              (how != 'stuck' or x['since'] >= STUCK)], int)
                if len(i):
                    q = scorer(v)(o[i], seed[i], c[i])
                    if how == 'flow':
                        q[:, :N_ACT] = -np.inf
                    pick[i] = q.argmax(1)
            for x, (o1, s1, n) in zip(live, pool.map(step, [
                    (x['state'], c[j, pick[j]]) for j, x in enumerate(live)],
                    chunksize=4)):
                x['obs'], x['state'] = o1, s1
                x['done'] = n[-1] == N
                for a in n:
                    x['ret'] += a - N
                    x['since'] += 1
                    if a > x['best']:
                        x['best'], x['since'] = a, 0
            if k % 40 == 39:
                print(f'  step {5 * k + 5}, {time.time() - t0:.0f}s',
                      flush=True)
        pool.close()
        print(f'\nwhole episodes, {episodes} per seed')
        for p in players:
            x = [y for y in eps if y['by'] == p]
            per = '/'.join(f'{100 * np.mean([y["done"] for y in x if y["seed"] == s]):.0f}'
                           for s in range(S))
            most = np.bincount([y['best'] for y in x], minlength=N + 1)
            print(f'   {" ".join(p):21s} solved '
                  f'{100 * np.mean([y["done"] for y in x]):3.0f}%  per seed '
                  f'{per:12s} return {np.mean([y["ret"] for y in x]):6.0f}  '
                  f'most cubes in place 0..{N}: {most.tolist()}')
        print('WHOLE EPISODES DONE')
        return

    # 2. critics ----------------------------------------------------------
    data = read_data(folder)
    data = data[:3] + (near_rows(data[0], data[2], goals), data[3])
    print(f'2. training on {len(data[0])} steps, '
          f'{len(data[3])} of them with a cube handled near a spot', flush=True)
    found = None
    if 'learned' in VARIANTS:
        # the task's reward: minus the number of cubes not in place
        reward = np.concatenate([mixing.count(data[0][j:j + 500_000], goals)
                                 for j in range(0, len(data[0]), 500_000)]
                                ).astype(np.float32) - N
        f = parts.find(data[0], reward, data[4], 5)
        assert parts.view_dim(f) <= data[0].shape[1]
        found = (f, parts.moves(f, data[0], data[4]))
        with open(out / 'parts.pkl', 'wb') as h:
            pickle.dump(f, h)
        print(f'   learned: {f["reward_steps"]} reward steps -> '
              f'{len(f["idx"])} parts, first entries '
              f'{f["idx"][:, 0].tolist()}, kinds {f["kind"].tolist()}, '
              f'entries that matter {f["use"][0].astype(int).tolist()}, '
              f'targets {np.round(f["goal"][:, :3] * f["use"][:, :3], 2).tolist()}, '
              f'reward explained {f["explained"]:.3f}', flush=True)
    rng = np.random.default_rng(1)
    for v in VARIANTS:
        x = [batch_for(rng, data, goals, v, 2048, found) for _ in range(40)]
        n = np.concatenate([b[4] for b in x])
        up = np.concatenate([b[3] for b in x]) == 1
        print(f'   {v:9s} of 81920 practice chunks: ' + ', '.join(
            f'{k} in place {(n == k).sum()} ({(up & (n == k)).sum()} place '
            'one more)' for k in range(N)), flush=True)
    V = len(VARIANTS) * S
    obs_dim = data[0].shape[1]
    new = jax.tree.map(lambda *x: jnp.stack(x), *[
        novelty.init(jax.random.PRNGKey(100 + s), obs_dim, qc_cfg)
        for _ in VARIANTS for s in range(S)])
    tile = lambda t: jax.tree.map(lambda x: jnp.concatenate(
        [x] * len(VARIANTS)), t)
    onestep = {'actor_onestep_flow': tile(st['qc']['actor_onestep_flow'])}
    flow = tile(fr['flow'])

    low = jnp.array([float(v.endswith('low') or v == 'learned') for v in VARIANTS
                     for _ in range(S)])

    def update(new, qc, flow, low, s, chunk, s2, sign, s2_full, key):
        c = jfr.candidates(qc, flow, s2_full, jax.random.normal(
            key, (2, s.shape[0], N_TARGET, D)), qc_cfg)
        m = c.shape[1]
        q = jn.critic_apply(new['target'], jnp.repeat(s2, m, axis=0),
                            c.reshape(-1, D)).reshape(-1, s.shape[0], m)
        q = low * q.min(0) + (1 - low) * q.mean(0)
        boot = jnp.clip(q.max(1), 0, 1)
        use = sign < 1.5
        y = jax.lax.stop_gradient(jnp.where(
            sign > 0, 1.0, jnp.where(sign < 0, 0.0, DISCOUNT * boot)))

        def loss_fn(p):
            e = jn.critic_apply(p, s, chunk).squeeze(-1)
            return (use * (e - y[None]) ** 2).mean(), e.mean()
        (loss, m), g = jax.value_and_grad(loss_fn, has_aux=True)(
            new['critic'])
        critic, opt = optim.adam_step(new['critic'], g, new['opt'],
                                      qc_cfg['lr'])
        tau = qc_cfg['critic_target_tau']
        return {'critic': critic, 'opt': opt, 'target': jax.tree.map(
            lambda t, p: (1 - tau) * t + tau * p, new['target'],
            critic)}, loss, m
    update = jax.jit(jax.vmap(update))
    rngs = [np.random.default_rng(10 + i) for i in range(V)]

    def ranks(names):
        """ agreement with the truth, and true progress of the pick """
        p = stuck['picks']
        o = np.stack([x['obs'] for x in p])
        c = np.stack([x['chunks'] for x in p])
        g = np.stack([x['gain'] for x in p])
        sd = np.array([x['seed'] for x in p])
        cubes = np.array([x['at'] for x in p])
        for a in range(N):
            m = cubes == a
            if not m.any():
                continue
            line = (f'   {a} cubes, {m.sum()} decisions: best '
                    f'{100 * g[m].max(1).mean():.1f}, random '
                    f'{100 * g[m].mean():.1f}')
            for name in names:
                v = scorer(name)(o[m], sd[m], c[m])
                r = np.nanmean([corr(x, y) for x, y in zip(v, g[m])])
                k = g[m][np.arange(m.sum()), v.argmax(1)].mean()
                line += f' | {name} {100 * k:.1f} (agree {r:+.2f})'
            print(line, flush=True)

    t0 = time.time()
    for j in range(1, steps + 1):
        b = [batch_for(rngs[i], data, goals, VARIANTS[i // S], BATCH, found)
             for i in range(V)]
        new, loss, mean = update(
            new, onestep, flow, low,
            *[jnp.asarray(np.stack([x[k] for x in b]))
              for k in (0, 1, 2, 3, 5)],
            jax.random.split(jax.random.PRNGKey(j), V))
        if j % max(steps // 5, 1) == 0:
            print(f'{j}/{steps} updates, {time.time() - t0:.0f}s, value '
                  f'{np.asarray(mean).round(3).tolist()}', flush=True)
            if j < steps:
                ranks(VARIANTS)
    with open(out / 'critics.pkl', 'wb') as h:
        pickle.dump(jax.tree.map(np.asarray, new), h)

    print('\n3. true progress of the chunk each critic picks (roughly cm), '
          'and how far its ranking agrees with the truth (1 = fully)')
    ranks(('sqc', 'explorer') + VARIANTS)

    # 4. play on from the same moments -------------------------------------
    names = ('sqc', 'random', 'explorer') + VARIANTS + ('truth',)
    late = [x for x in stuck['starts'] if x['at'] >= N - 2]
    jobs = [dict(x, by=n, most=x['at'], lost=False, end=None)
            for n in names for x in late]
    pick_rng = np.random.default_rng(5)
    for k in range(PLAY // 5):
        live = [x for x in jobs if x['end'] is None]
        if not live:
            break
        o = np.stack([x['obs'] for x in live])
        seed = np.array([x['seed'] for x in live])
        c = cand(o, seed, 100_000 + k)
        pick = pick_rng.integers(0, 2 * N_ACT, len(live))
        for n in names:
            i = np.array([j for j, x in enumerate(live) if x['by'] == n])
            if n == 'random' or not len(i):
                continue
            if n == 'truth':
                cost = pool.map(truth, [(live[j]['state'], c[j]) for j in i],
                                chunksize=1)
                pick[i] = np.stack(cost).argmin(1)
            else:
                v = scorer(n)(o[i], seed[i], c[i])
                pick[i] = v[:, :N_ACT if n == 'sqc' else None].argmax(1)
        for x, (o1, s1, n) in zip(live, pool.map(step, [
                (x['state'], c[j, pick[j]]) for j, x in enumerate(live)],
                chunksize=4)):
            x['obs'], x['state'] = o1, s1
            x['lost'] |= min(n) < x['at']
            if max(n) > x['at']:
                x['end'] = 5 * k + 5
    pool.close()
    print(f'\n4. one more cube placed within {PLAY} steps, from the same '
          'stuck moments')
    for a in range(N - 1, N - 3, -1):
        n = sum(x['at'] == a for x in late)
        print(f' {a} cubes in place, {n} moments')
        for who in names if n else ():
            x = [y for y in jobs if y['by'] == who and y['at'] == a]
            f = [y['end'] is not None for y in x]
            per = [f'{100 * np.mean(z):.0f}' if (z := [
                b for b, y in zip(f, x) if y['seed'] == s]) else '-'
                for s in range(S)]
            print(f'   {who:9s} {100 * np.mean(f):4.0f}%   per seed '
                  f'{"/".join(per):12s} dropped below {a} cubes '
                  f'{100 * np.mean([y["lost"] for y in x]):.0f}%')
    print('SCORER CHECK DONE')


if __name__ == '__main__':
    main(*sys.argv[1:5], *[int(x) for x in sys.argv[5:]])
