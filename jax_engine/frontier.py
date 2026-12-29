""" --arm=frontier: SQC plus an explorer that takes over collection when SQC
    stops making progress. Training of SQC and eval are exactly --arm=control.

    Progress k = reward - lowest reward in the dataset (cubes in place).

    Rarity     rare(k) = -log P(progress >= k) over the data in the buffer,
               divided by its value for a solved task, so 0..1. "At least k"
               keeps it from ever preferring less progress; it fades for
               levels that become common.
    Reward     rare(k after the chunk) * (1 + novelty) / 2
               novelty = d / (d + d0), d the world-model ensemble's
               disagreement on the chunk. Without it, sitting still at a rare
               level would pay as much as trying something new there.
    Critic E   E(s, chunk) <- reward + discount * max E_target(s', chunk')
               over fresh candidates, a solved state worth reward 1 forever,
               lookahead frontier_horizon_steps. Trained on its own batches,
               half of them the seed's own data, rows drawn per level with
               weight sqrt(count) so rare levels are seen.
    Takeover   no new best progress for frontier_stuck_steps: E picks among
               16 actor chunks and 16 chunks of the flow policy as it was
               before online training, until a new best or the episode ends.
               A random frontier_holdout share of these spells is left to
               SQC: the comparison is logged as freed_explorer / freed_sqc.

    Rows are drawn by the level at the START of the chunk, never by how the
    chunk ended: drawing the ones that got a cube in place more often than
    the near misses beside them makes E overrate both (tried in
    <task>/frontier2). Few solves are therefore used.

    frontier_pick=random is the control: same takeover, same 32 chunks, one
    at random. frontier_repeat=<n> redraws the explorer's random numbers, for
    a second run from the same checkpoint.

    frontier_critic=one_cube replaces E, for cube tasks: a critic that judges
    one cube and one spot at a time and does not see the other cubes, so
    every placement anywhere on the table is an example
    (checks/scorer_check.py, one_cube_low). Value: how soon will the cube be
    in the spot, 0.95 per chunk; a chunk is worth its best cube that is not in
    place yet. Trained once on all dataset files before the first online step,
    then frozen. Rarity and novelty are not used. It knows which observation
    entries belong to which cube, and the spots of the task.

    E never touches SQC's critic, policies, stored rewards or eval. """

import jax
import jax.numpy as jnp
import numpy as np

from jax_engine import nets as jn
from jax_engine import optim
from jax_engine import qc as jqc
from jax_engine.novelty import disagreement, init

N_ACT, N_TARGET = 16, 8     # candidates per policy: acting, TD target


def candidates(qc, flow, obs, noise, qc_cfg):
    """ obs (B, obs), noise (2, B, n, chunk_dim) -> (B, 2n, chunk_dim). """
    _, B, n, D = noise.shape
    s = jnp.repeat(obs, n, axis=0)
    a = jnp.clip(jn.actor_vf_apply(qc['actor_onestep_flow'], s,
                                   noise[0].reshape(-1, D)), -1.0, 1.0)
    f = jqc.flow_actions(flow, s, noise[1].reshape(-1, D),
                         qc_cfg['flow_steps'])
    return jnp.concatenate([a.reshape(B, n, D), f.reshape(B, n, D)], 1)


def values(critic, obs, cands):
    """ (B, m): E of every candidate, mean of its heads. """
    B, m, D = cands.shape
    return jn.critic_apply(critic, jnp.repeat(obs, m, axis=0),
                           cands.reshape(-1, D)).mean(0).reshape(B, m)


def cube_view(obs, i, spot):
    """ checks/mixing.py one_cube() for one cube index. obs (B, obs). """
    center = jnp.array([0.425, 0.0, 0.0])
    c = obs[:, 19 + 9 * i:28 + 9 * i]
    p = c[:, :3] / 10.0 + center
    grip = obs[:, 12:15] / 10.0 + center
    out = jnp.zeros_like(obs).at[:, :19].set(obs[:, :19])
    out = out.at[:, 19:28].set(c).at[:, 28:31].set((spot - p) * 10.0)
    return out.at[:, 31:34].set((grip - p) * 10.0)


def cube_values(critic, obs, cands, spots):
    """ (B, m): the best cube that is not in place yet. """
    v = []
    for i, spot in enumerate(spots):
        s = cube_view(obs, i, jnp.asarray(spot, jnp.float32))
        there = jnp.linalg.norm(s[:, 28:31] / 10.0, axis=1) <= 0.04
        v.append(jnp.where(there[:, None], -1.0, values(critic, s, cands)))
    return jnp.stack(v).max(0)


def make_cube_fns(qc_cfg, spots):
    """ The one_cube_low critic of checks/scorer_check.py. """
    D = qc_cfg['action_dim'] * qc_cfg['chunk_len']

    def update(fr, qc, s, chunk, s2, sign, s2_full, key):
        B = s.shape[0]
        c = candidates(qc, fr['flow'], s2_full,
                       jax.random.normal(key, (2, B, N_TARGET, D)), qc_cfg)
        m = c.shape[1]
        q = jn.critic_apply(fr['target'], jnp.repeat(s2, m, axis=0),
                            c.reshape(-1, D)).reshape(-1, B, m)
        boot = jnp.clip(q.min(0).max(1), 0.0, 1.0)
        y = jax.lax.stop_gradient(jnp.where(
            sign > 0, 1.0, jnp.where(sign < 0, 0.0, 0.95 * boot)))

        def loss_fn(p):
            e = jn.critic_apply(p, s, chunk).squeeze(-1)
            return ((sign < 1.5) * (e - y[None]) ** 2).mean(), e.mean()
        (loss, e_mean), g = jax.value_and_grad(loss_fn, has_aux=True)(
            fr['critic'])
        critic, opt = optim.adam_step(fr['critic'], g, fr['opt'],
                                      qc_cfg['lr'])
        tau = qc_cfg['critic_target_tau']
        return {**fr, 'critic': critic, 'opt': opt,
                'target': jax.tree.map(lambda t, p: (1.0 - tau) * t + tau * p,
                                       fr['target'], critic)}, {
            'loss': loss, 'value_mean': e_mean}

    def pick(fr, qc, state, key):
        c = candidates(qc, fr['flow'], state[None],
                       jax.random.normal(key, (2, 1, N_ACT, D)), qc_cfg)
        i = jnp.argmax(cube_values(fr['critic'], state[None], c, spots)[0])
        return c[0, i], i

    return jax.jit(jax.vmap(update)), jax.jit(jax.vmap(pick))


def make_fns(qc_cfg, discount, random_pick=False):
    D = qc_cfg['action_dim'] * qc_cfg['chunk_len']
    top = 1.0 / (1.0 - discount)

    def update(fr, qc, wm, w, rare, r_min, key):
        B, H = w['obs'].shape[:2]
        obs, chunk = w['obs'][:, 0], w['action'].reshape(B, D)
        s2 = w['next_obs'][:, -1]
        level = jnp.clip(jnp.round(w['reward'][:, -1, 0] - r_min), 0,
                         rare.shape[0] - 1).astype(jnp.int32)
        d = disagreement(wm, obs, chunk, qc_cfg)
        r = rare[level] * 0.5 * (1.0 + d / (d + fr['d0']))
        nxt = candidates(qc, fr['flow'], s2,
                         jax.random.normal(key, (2, B, N_TARGET, D)), qc_cfg)
        boot = values(fr['target'], s2, nxt).max(1)
        solved = w['mask'][:, -1, 0] < 0.5
        target = jax.lax.stop_gradient(jnp.clip(jnp.where(
            solved, top, r + discount * boot), 0.0, top))
        ok = w['valid'][:, -1, 0]

        def loss_fn(p):
            e = jn.critic_apply(p, obs, chunk).squeeze(-1)
            return (ok * (e - target[None]) ** 2).mean(), e.mean()
        (loss, e_mean), g = jax.value_and_grad(loss_fn, has_aux=True)(
            fr['critic'])
        critic, opt = optim.adam_step(fr['critic'], g, fr['opt'],
                                      qc_cfg['lr'])
        tau = qc_cfg['critic_target_tau']
        fr = {**fr, 'critic': critic, 'opt': opt,
              'target': jax.tree.map(lambda t, p: (1.0 - tau) * t + tau * p,
                                     fr['target'], critic)}
        return fr, {'loss': loss, 'value_mean': e_mean,
                    'target_mean': target.mean(), 'reward_mean': r.mean(),
                    'novelty_mean': (d / (d + fr['d0'])).mean()}

    def pick(fr, qc, state, key):
        c = candidates(qc, fr['flow'], state[None],
                       jax.random.normal(key, (2, 1, N_ACT, D)), qc_cfg)
        i = (jax.random.randint(jax.random.fold_in(key, 1), (), 0, c.shape[1])
             if random_pick else
             jnp.argmax(values(fr['critic'], state[None], c)[0]))
        return c[0, i], i

    return (jax.jit(jax.vmap(update, in_axes=(0, 0, 0, 0, 0, None, 0))),
            jax.jit(jax.vmap(pick)))


def rarity(counts):
    """ counts (K,) of rows per progress level -> rare(k), 0..1. """
    c = np.asarray(counts, np.float64)
    at_least = np.cumsum(c[::-1])[::-1]
    v = -np.log((at_least + 1.0) / (c.sum() + 1.0))
    return (v / max(v[-1], 1e-9)).astype(np.float32)


class Frontier:
    def __init__(self, config, qc_cfg, seeds, replay):
        e = config.wm_explore
        self.stuck_steps = int(e.frontier_stuck_steps)
        self.holdout = float(e.frontier_holdout)
        horizon = int(e.frontier_horizon_steps)
        assert horizon > qc_cfg['chunk_len'] and 0.0 <= self.holdout < 1.0
        self.discount = 1.0 - qc_cfg['chunk_len'] / horizon
        self.qc_cfg, self.seeds, self.S = qc_cfg, list(seeds), len(seeds)
        self.L = qc_cfg['chunk_len']
        self.batch = int(config.chunk.batch_size)
        self.replay = replay
        r = np.asarray(replay.shared['reward']).ravel()
        assert np.allclose(r, np.round(r)), 'progress needs integer rewards'
        self.r_min = float(r.min())
        self.K = int(round(-self.r_min)) + 1        # reward 0 = solved
        assert self.K >= 2 and r.max() <= 0, (r.min(), r.max())
        assert e.frontier_pick in ('explorer', 'random'), e.frontier_pick
        self._update, self._pick = make_fns(qc_cfg, self.discount,
                                            e.frontier_pick == 'random')
        assert e.frontier_critic in ('level', 'one_cube'), e.frontier_critic
        self.one_cube = e.frontier_critic == 'one_cube'
        if self.one_cube:
            from jax_engine.checks.data_coverage import task_goals
            assert e.frontier_pick == 'explorer'
            assert config.general.dataset_dir, 'one_cube needs dataset_dir'
            self.folder = config.general.dataset_dir
            self.spots = task_goals(config.general.env_name)
            assert self.K == len(self.spots) + 1, (self.K, len(self.spots))
            self._update, self._pick = make_cube_fns(qc_cfg, self.spots)
        rep = 1_000_003 * int(e.frontier_repeat)
        self.rngs = [np.random.default_rng(4_000_000_007 + rep + int(s))
                     for s in seeds]
        self.coin = [np.random.default_rng(5_000_000_029 + rep + int(s))
                     for s in seeds]
        self.rows = np.zeros((self.S, self.K, replay.online_capacity),
                             np.int32)
        self.n = np.zeros((self.S, self.K), np.int64)
        self.since = np.zeros(self.S, int)
        self.best = np.full(self.S, -np.inf)
        self.spell = [None] * self.S       # None, 'explorer' or 'sqc'
        self.ep = [self._blank() for _ in seeds]
        self.total = {k: np.zeros(self.S, int) for k in self._blank()}
        self.use_offline()

    @staticmethod
    def _blank():
        return {'spells_explorer': 0, 'freed_explorer': 0,
                'spells_sqc': 0, 'freed_sqc': 0}

    # ------------------------------------------------------------- data

    def _level(self, r):
        return np.clip(np.round(np.asarray(r) - self.r_min), 0,
                       self.K - 1).astype(int)

    def use_offline(self):
        """ Index the dataset file now in the buffer by progress level. """
        lv = self._level(np.asarray(self.replay.shared['reward']).ravel())
        self.off_counts = np.bincount(lv, minlength=self.K)
        lv = lv[:self.replay.offline_size - self.L + 1]
        self.off_rows = [np.flatnonzero(lv == k).astype(np.int32)
                         for k in range(self.K)]

    def rare(self):
        return np.stack([rarity(self.off_counts + self.n[i])
                         for i in range(self.S)])

    def _draw(self, rng, pools, sizes, m):
        p = np.sqrt(np.asarray(sizes, np.float64))
        k = rng.choice(self.K, size=m, p=p / p.sum())
        u = rng.random(m)
        return np.array([pools[a][int(b * sizes[a])]
                         for a, b in zip(k, u)], np.int32)

    def windows(self):
        rp, m = self.replay, self.batch
        on = m // 2 if rp.n_added >= 1000 else 0
        off = np.stack([self._draw(self.rngs[i], self.off_rows,
                                   [len(x) for x in self.off_rows], m - on)
                        for i in range(self.S)])
        if on == 0:
            return rp.gather_windows(off)
        rows = np.stack([self._draw(self.rngs[i], self.rows[i], self.n[i],
                                    on) for i in range(self.S)])
        return rp.gather_windows_mixed(
            off, np.minimum(rows, rp.n_added - self.L))

    # --------------------------------------------------------- learning

    def start(self, stacked, key_fn, steps, use_file, last_file_step):
        """ Before the first online step: freeze the flow policy, measure d0
            on dataset chunks and train E on the offline data, going through
            the dataset files like the offline phase does. """
        obs_dim = self.replay.shared['obs'].shape[1]
        fr = jax.tree.map(lambda *x: jnp.stack(x), *[
            init(key_fn(21, (int(s),)), obs_dim, self.qc_cfg)
            for s in self.seeds])
        fr['flow'] = jax.tree.map(jnp.array, stacked['qc']['actor_bc_flow'])
        rows = np.stack([r.integers(0, self.replay.offline_size - self.L,
                                    1024) for r in self.rngs])
        w = self.replay.gather_windows(rows)
        fr['d0'] = jax.vmap(lambda wm, o, a: disagreement(
            wm, o, a.reshape(o.shape[0], -1), self.qc_cfg).mean())(
            stacked['wm'], w['obs'][:, :, 0], w['action'])
        assert (np.asarray(fr['d0']) > 0).all()
        stacked = {**stacked, 'frontier': fr}
        import time
        t0 = time.time()
        if self.one_cube:
            return self._start_one_cube(stacked, key_fn, steps)
        for j in range(1, steps + 1):
            if use_file(j):
                self.use_offline()
            keys = jnp.stack([key_fn(22, (int(s), j)) for s in self.seeds])
            stacked, p = self.update(stacked, keys)
            if j % max(steps // 10, 1) == 0:
                print(f'explorer pretraining {j}/{steps}  ' + '  '.join(
                    f'{k} {np.asarray(v).round(4).tolist()}'
                    for k, v in p.items()) + f'  {time.time() - t0:.0f}s',
                    flush=True)
        if use_file(last_file_step):
            self.use_offline()
        print('explorer: rows per progress level in the buffer '
              f'{self.off_counts.tolist()}, rarity '
              f'{self.rare()[0].round(3).tolist()}', flush=True)
        return stacked

    def _start_one_cube(self, stacked, key_fn, steps):
        import time

        from jax_engine.checks import scorer_check as sc
        t0 = time.time()
        obs, act, start, end = sc.read_data(self.folder)
        data = (obs, act, start, None, end)
        print(f'one-cube critic: {len(obs)} dataset steps', flush=True)
        fr = stacked['frontier']
        for j in range(1, steps + 1):
            b = [sc.make_batch_one(r, data, self.spots, self.batch)
                 for r in self.rngs]
            fr, p = self._update(
                fr, stacked['qc'], *[jnp.asarray(np.stack([x[k] for x in b]))
                                     for k in (0, 1, 2, 3, 5)],
                jnp.stack([key_fn(22, (int(s), j)) for s in self.seeds]))
            if j % max(steps // 10, 1) == 0:
                print(f'one-cube critic {j}/{steps}  ' + '  '.join(
                    f'{k} {np.asarray(v).round(4).tolist()}'
                    for k, v in p.items()) + f'  {time.time() - t0:.0f}s',
                    flush=True)
        return {**stacked, 'frontier': fr}

    def update(self, stacked, keys):
        if self.one_cube:       # frozen once training goes online
            return stacked, {}
        fr, parts = self._update(
            stacked['frontier'], stacked['qc'], stacked['wm'],
            self.windows(), jnp.asarray(self.rare()), self.r_min, keys)
        return {**stacked, 'frontier': fr}, parts

    # ------------------------------------------------------- collection

    def active(self):
        return np.array([x == 'explorer' for x in self.spell])

    def pick(self, stacked, obs, keys):
        c, i = self._pick(stacked['frontier'], stacked['qc'],
                          jnp.asarray(obs), keys)
        return (np.asarray(c).reshape(self.S, self.L, -1),
                np.asarray(i) >= N_ACT)

    def _count(self, i, k):
        self.ep[i][k] += 1
        self.total[k][i] += 1

    def observe(self, rewards):
        """ After replay.add_batch, one step per seed. Returns the seeds whose
            picker just changed: their current chunk is dropped. """
        t, changed = self.replay.n_added - 1, []
        for i, r in enumerate(rewards):
            k = self._level(r)
            self.rows[i, k, self.n[i, k]] = t
            self.n[i, k] += 1
            if r > self.best[i]:
                self.best[i], self.since[i] = r, 0
                if self.spell[i]:
                    self._count(i, 'freed_' + self.spell[i])
                    if self.spell[i] == 'explorer':
                        changed.append(i)
                    self.spell[i] = None
                continue
            self.since[i] += 1
            if self.since[i] == self.stuck_steps:
                self.spell[i] = ('sqc' if self.coin[i].random() < self.holdout
                                 else 'explorer')
                self._count(i, 'spells_' + self.spell[i])
                if self.spell[i] == 'explorer':
                    changed.append(i)
        return changed

    def end_episode(self, i):
        out = {**self.ep[i], 'most_progress': int(self._level(self.best[i]))}
        self.ep[i] = self._blank()
        self.since[i], self.best[i], self.spell[i] = 0, -np.inf, None
        return out
