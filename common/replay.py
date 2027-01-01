""" The replay buffer, batched over seeds, with official QC's rules.

    The offline dataset sits on the device once, shared by all seeds; each
    seed has its own online rows. Together they act as one ring per seed:
    capacity = max(configured, dataset + 1), online rows are written after the
    dataset and wrap around to overwrite its oldest rows, and a "slot" is a
    position in that ring. Start positions are drawn uniformly over the whole
    ring on the host, with one numpy generator per seed; the reads run on the
    device. Seeds step together, so cursor and size are shared. """

import jax
import jax.numpy as jnp
import numpy as np


def pool_chunk(rewards, masks, terminals, gamma):
    """ Discounted reward of a chunk, whether the episode goes on after it, and
        whether all its steps lie in one episode. Inputs (..., H). """
    horizon = rewards.shape[-1]
    chunk_reward = rewards[..., 0]
    chunk_mask = masks[..., 0]
    run_term = terminals[..., 0]
    valid = jnp.ones_like(chunk_reward)
    discount = 1.0
    for k in range(1, horizon):
        discount *= gamma
        chunk_reward = chunk_reward + discount * rewards[..., k]
        chunk_mask = jnp.minimum(chunk_mask, masks[..., k])
        valid = 1.0 - run_term
        run_term = jnp.maximum(run_term, terminals[..., k])
    return (chunk_reward[..., None], chunk_mask[..., None],
            valid[..., None])


def step_valid(terminals):
    """ 1 for each step that still belongs to the first step's episode. """
    horizon = terminals.shape[-1]
    cols = [jnp.ones_like(terminals[..., 0])]
    run_term = terminals[..., 0]
    for _ in range(1, horizon):
        cols.append(1.0 - run_term)
        run_term = jnp.maximum(run_term, terminals[..., _])
    return jnp.stack(cols, axis=-1)


def prepare_offline(dataset, clip_actions=True):
    """ The dataset as float32 rows. clip_actions False: the files of
        dataset_dir, which official QC does not clip. """
    obs = np.asarray(dataset['observations'], dtype=np.float32)
    act = np.asarray(dataset['actions'], dtype=np.float32)
    if clip_actions:
        act = np.clip(act, -1.0 + 1e-5, 1.0 - 1e-5)
    rew = np.asarray(dataset['rewards'], dtype=np.float32).reshape(-1, 1)
    nobs = np.asarray(dataset['next_observations'], dtype=np.float32)
    term = np.asarray(dataset['terminals']).reshape(-1).astype(bool)
    if 'masks' in dataset:
        mk = np.asarray(dataset['masks'], dtype=np.float32).reshape(-1, 1)
    else:
        mk = (~term).astype(np.float32).reshape(-1, 1)
    out = {'obs': obs, 'action': act, 'reward': rew, 'next_obs': nobs,
           'mask': mk, 'terminal': term.astype(np.float32).reshape(-1, 1)}
    for k in ('rep', 'next_rep'):       # goal format, if the method uses it
        if k in dataset:
            out[k] = np.asarray(dataset[k], np.float32)
    return out


class SeedBatchedReplay:
    """ One shared offline region + per-seed online buffers. """

    def __init__(self, offline, num_seeds, chunk_len, capacity_cfg,
                 online_capacity):
        n = offline['obs'].shape[0]
        self.capacity = max(int(capacity_cfg), n + 1)
        self.offline_size = n
        self.idx = n % self.capacity
        self.size = n
        self.n_added = 0
        self.num_seeds = int(num_seeds)
        self.chunk_len = int(chunk_len)
        self.online_capacity = int(online_capacity)
        self.shared = {k: jnp.asarray(v) for k, v in offline.items()}
        S, C = self.num_seeds, self.online_capacity
        dims = {k: v.shape[1] for k, v in offline.items()}
        self.online = {k: jnp.zeros((S, C, d), jnp.float32)
                       for k, d in dims.items()}
        # Jitted with the buffers donated, so a write is in place instead of
        # copying the whole buffer.
        self._write = jax.jit(
            lambda online, t, row: {k: online[k].at[:, t].set(row[k])
                                    for k in online},
            donate_argnums=0)
        # Terminal rows, kept on the host too: goal sampling needs to know how
        # far each row is from the end of its episode.
        self.offline_ends = np.flatnonzero(offline['terminal'][:, 0] > 0)
        self.online_ends = [[] for _ in range(S)]
        # Only the reads are jitted; the reward sums run eagerly, which keeps
        # their rounding (jit would fuse the multiply-adds).
        self._gather_chunks_jit = jax.jit(self._gather_chunks_impl)
        self._gather_windows_jit = jax.jit(self._gather_windows_impl)
        self._gather_windows_mixed_jit = jax.jit(
            self._gather_windows_mixed_impl)
        self._gather_goal_jit = jax.jit(self._gather_goal_impl,
                                        static_argnums=(6, 7))

    def __len__(self):
        return self.size

    def add_batch(self, obs, action, reward, next_obs, terminated,
                  truncated, **extra):
        """ One transition per seed. obs/next_obs (S, obs_dim), action (S, A),
            reward/terminated/truncated (S,); extra: rep, next_rep. """
        assert self.n_added < self.online_capacity, 'online buffer full'
        t = self.n_added
        term = np.asarray(terminated, dtype=bool)
        trunc = np.asarray(truncated, dtype=bool)
        row = {'obs': np.asarray(obs, np.float32),
               'action': np.asarray(action, np.float32),
               'reward': np.asarray(reward, np.float32).reshape(-1, 1),
               'next_obs': np.asarray(next_obs, np.float32),
               'mask': (~term).astype(np.float32).reshape(-1, 1),
               'terminal': (term | trunc).astype(np.float32).reshape(-1, 1)}
        row.update({k: np.asarray(v, np.float32) for k, v in extra.items()})
        assert row.keys() == self.online.keys(), row.keys()
        for i in np.flatnonzero(term | trunc):
            self.online_ends[i].append(t)
        self.online = self._write(self.online, jnp.int32(t), row)
        self.n_added += 1
        self.idx = (self.idx + 1) % self.capacity
        self.size = max(self.idx, self.size)

    # ------------------------------------------------------- start indices

    def starts(self, batch_size, span, rngs):
        """ Uniform over [0, size - span], per seed: (S, batch_size). """
        hi = self.size - span + 1
        return np.stack([rng.integers(0, hi, size=batch_size)
                         for rng in rngs])

    def wm_starts(self, batch_size, span, rngs, wm_rngs, online_frac):
        """ Starts of the WORLD MODEL's windows: a share online_frac of the
            batch comes from the seed's own online rows (drawn from wm_rngs),
            the rest uniformly from the whole ring. That way the model keeps
            learning what the agent visits, and the bonus fades there. The
            draw from rngs does not depend on online_frac.

            Returns (ring_starts, online_starts); online_starts is None while
            there is no full online window yet. """
        hi = self.size - span + 1
        uni = np.stack([rng.integers(0, hi, size=batch_size)
                        for rng in rngs])
        assert self.chunk_len <= span, (self.chunk_len, span)
        n_on = round(batch_size * float(online_frac))
        if n_on == 0 or self.n_added < span:
            return uni, None
        max_start = self.n_added - span
        on = np.stack([wrng.integers(0, max_start + 1, size=n_on)
                       for wrng in wm_rngs])
        # Every online window lies inside written rows.
        assert int(on.max()) <= max_start and int(on.min()) >= 0, \
            (int(on.min()), int(on.max()), max_start)
        return uni[:, n_on:], on

    # ------------------------------------------------------------- gathers

    def replace_offline(self, offline):
        """ Swap the dataset part for another file of the SAME size
            (general.dataset_dir). Offline phase only. """
        n = offline['obs'].shape[0]
        assert self.n_added == 0, 'replace_offline after online data'
        assert n == self.offline_size, \
            (f'dataset file has {n} rows, the buffer was built for '
             f'{self.offline_size}; rotation needs equal-size files')
        self.shared = {k: jnp.asarray(v) for k, v in offline.items()}
        self.offline_ends = np.flatnonzero(offline['terminal'][:, 0] > 0)

    def _read_impl(self, shared, online, n_added, key, slots):
        """ slots (S, ...) int32 -> values (S, ..., dim). A slot comes from
            the seed's online buffer iff the write cursor has passed it:
            online step t = (slot - idx0) mod capacity with t < n_added,
            where idx0 = offline_size % capacity. """
        idx0 = self.offline_size % self.capacity
        t = jnp.mod(slots - idx0, self.capacity)
        written = t < n_added
        shared_vals = jnp.take(shared[key],
                               jnp.clip(slots, 0, self.offline_size - 1),
                               axis=0)
        t_safe = jnp.clip(t, 0, self.online_capacity - 1)
        online_vals = jnp.take_along_axis(
            online[key],
            t_safe.reshape(self.num_seeds, -1, 1).astype(jnp.int32),
            axis=1).reshape(*slots.shape, -1)
        return jnp.where(written[..., None], online_vals, shared_vals)

    def _gather_chunks_impl(self, shared, online, n_added, starts):
        """ The reads behind gather_chunks, for (S, B) starts. """
        h = self.chunk_len
        window = starts[..., None] + jnp.arange(h, dtype=jnp.int32)
        read = lambda key, s: self._read_impl(shared, online, n_added, key,
                                              s)
        actions = read('action', window)
        S, B = starts.shape
        return {'obs': read('obs', starts),
                'chunk': actions.reshape(S, B, h * actions.shape[-1]),
                'rewards': read('reward', window)[..., 0],
                'masks': read('mask', window)[..., 0],
                'terminals': read('terminal', window)[..., 0],
                'next_obs': read('next_obs', window[..., -1])}

    def _gather_windows_impl(self, shared, online, n_added, starts):
        """ World-model windows for (S, B) starts. """
        h = self.chunk_len
        window = starts[..., None] + jnp.arange(h, dtype=jnp.int32)
        read = lambda key, s: self._read_impl(shared, online, n_added, key,
                                              s)
        terminals = read('terminal', window)[..., 0]
        return {'obs': read('obs', window),
                'next_obs': read('next_obs', window),
                'action': read('action', window),
                'reward': read('reward', window),
                'mask': read('mask', window),
                'valid': step_valid(terminals)[..., None]}

    def gather_chunks(self, starts, gamma):
        """ obs (S,B,obs), chunk (S,B,H*A), chunk_reward/chunk_mask/valid
            (S,B,1), step_valid (S,B,H), next_obs (S,B,obs). """
        raw = self._gather_chunks_jit(self.shared, self.online,
                                      jnp.int32(self.n_added),
                                      jnp.asarray(starts, jnp.int32))
        chunk_reward, chunk_mask, valid = pool_chunk(
            raw['rewards'], raw['masks'], raw['terminals'], float(gamma))
        return {'obs': raw['obs'], 'chunk': raw['chunk'],
                'chunk_reward': chunk_reward, 'chunk_mask': chunk_mask,
                'valid': valid, 'step_valid': step_valid(raw['terminals']),
                'next_obs': raw['next_obs']}

    def extend_with_next(self, batch, starts, gamma):
        """ --target=real: the batch of gather_chunks(starts), its reward, mask
            and next state moved on by the chunk that was really played next.
            Rows whose next chunk is not fully in the buffer and in the same
            episode stay as they are. """
        h = self.chunk_len
        nxt = self.gather_chunks(starts + h, gamma)
        inside = jnp.asarray(starts + 2 * h <= self.size)[..., None]
        joined = inside & (nxt['valid'] > 0) & (
            nxt['obs'] == batch['next_obs']).all(-1, keepdims=True)
        far = float(gamma) ** h
        mask = batch['chunk_mask']
        return {**batch,
                'chunk_reward': batch['chunk_reward'] + jnp.where(
                    joined, far * mask * nxt['chunk_reward'], 0.0),
                'chunk_mask': jnp.where(
                    joined, far * mask * nxt['chunk_mask'], mask),
                'next_obs': jnp.where(joined, nxt['next_obs'],
                                      batch['next_obs'])
                }, joined

    def gather_windows(self, starts):
        return self._gather_windows_jit(self.shared, self.online,
                                        jnp.int32(self.n_added),
                                        jnp.asarray(starts, jnp.int32))

    def _gather_windows_mixed_impl(self, shared, online, n_added, on_starts,
                                   ring_starts):
        """ wm_starts' mixed batch, online windows first. Those are read by row
            of the online buffer, because a window can wrap around the ring.
            """
        h = self.chunk_len
        S, n_on = on_starts.shape
        window = on_starts[..., None] + jnp.arange(h, dtype=jnp.int32)
        take = lambda key: jnp.take_along_axis(
            online[key], window.reshape(S, -1, 1).astype(jnp.int32),
            axis=1).reshape(S, n_on, h, -1)
        on_terminals = take('terminal')[..., 0]
        on_part = {'obs': take('obs'), 'next_obs': take('next_obs'),
                   'action': take('action'), 'reward': take('reward'),
                   'mask': take('mask'),
                   'valid': step_valid(on_terminals)[..., None]}
        if ring_starts.shape[-1] == 0:
            return on_part
        ring_part = self._gather_windows_impl(shared, online, n_added,
                                              ring_starts)
        return {k: jnp.concatenate([on_part[k], ring_part[k]], axis=1)
                for k in ring_part}

    def gather_windows_mixed(self, ring_starts, online_starts):
        return self._gather_windows_mixed_jit(
            self.shared, self.online, jnp.int32(self.n_added),
            jnp.asarray(online_starts, jnp.int32),
            jnp.asarray(ring_starts, jnp.int32))

    # ---------------------------------------------------- hindsight goals

    def rows(self, seed):
        """ Seed's view for goal sampling: .size and .steps_left(slots). """
        return _Rows(self, seed)

    def _gather_goal_impl(self, shared, online, n_added, slot, other, ahead,
                          h, never):
        """ slot, other, ahead (S, B): start, unrelated goal state, steps from
            start to its own goal (never: use the unrelated one). The state k
            steps after row r is next_obs[r + k - 1], so an episode's last
            state counts too. """
        C = self.capacity
        read = lambda key, s: self._read_impl(shared, online, n_added, key, s)
        S, B = slot.shape
        window = jnp.mod(slot[..., None] + jnp.arange(h, dtype=jnp.int32), C)
        own = read('next_rep', jnp.mod(slot + jnp.maximum(ahead, 1) - 1, C))
        now = read('rep', slot)
        goal = jnp.where((ahead == 0)[..., None], now, jnp.where(
            (ahead == never)[..., None], read('rep', other), own))
        return {'obs': read('obs', slot), 'goal': goal, 'ahead': ahead,
                'chunk': read('action', window).reshape(S, B, -1),
                'next_obs': read('next_obs', window[..., -1])}

    def gather_goal_chunks(self, slot, other, ahead, h, never):
        return self._gather_goal_jit(
            self.shared, self.online, jnp.int32(self.n_added),
            *(jnp.asarray(x, jnp.int32) for x in (slot, other, ahead)),
            h, never)


class _Rows:
    def __init__(self, replay, seed):
        self.r, self.size = replay, replay.size
        self.ends = np.asarray(replay.online_ends[seed], np.int64)

    def steps_left(self, slots):
        """ Real transitions from each slot to the end of its episode, that
            row included. An unfinished episode ends at the last row written.
        """
        r = self.r
        t = np.mod(slots - r.offline_size % r.capacity, r.capacity)
        on = t < r.n_added
        ends = np.append(self.ends, r.n_added - 1)
        end_on = ends[np.minimum(np.searchsorted(self.ends, t),
                                 len(ends) - 1)]
        off = np.minimum(np.searchsorted(r.offline_ends, slots),
                         len(r.offline_ends) - 1)
        return np.where(on, end_on - t, r.offline_ends[off] - slots) + 1

    def steps_before(self, slots):
        """ Rows of the same episode before each slot that are still in the
            buffer. """
        r = self.r
        t = np.mod(slots - r.offline_size % r.capacity, r.capacity)
        first_on = np.append(0, self.ends + 1)[np.searchsorted(self.ends, t)]
        gone = max(r.offline_size + r.n_added - r.capacity, 0)
        first_off = np.maximum(np.append(0, r.offline_ends + 1)[
            np.searchsorted(r.offline_ends, slots)], gone)
        return np.where(t < r.n_added, t - first_on, slots - first_off)
