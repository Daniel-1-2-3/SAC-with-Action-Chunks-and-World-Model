""" Seed-batched replay, ported from sac_chunked/replay.py
    (ChunkTransitionReplay) and sac_chunked/chunk_utils.py
    (pool_chunk_np :3-32, step_valid_np :34-44), with the capacity rule of
    sac_chunked/experiment.py:237 (capacity = max(cfg, dataset + 1)).

    The offline dataset is stored ONCE on the device and shared by every
    seed; each seed owns only an online buffer. The reference's ring
    semantics are reproduced EXACTLY as an overlay: the write cursor starts
    at dataset_size % capacity (replay.py seed_from_offline :111-112), so
    with a dataset of n rows and capacity n+1 the FIRST online transition
    lands at slot n and every later one overwrites offline slots 0, 1, ...
    (replay.py add :80-81, size = max(idx, size)). A slot therefore reads
    from the seed's online buffer iff the cursor has passed it, else from
    the shared dataset. Start indices are UNIFORM over [0, size - span],
    the official QC rule; online transitions are reachable only where
    they overwrote offline slots. (The former online_frac
    balanced-sampling option was removed 2026-12-14: with this capacity
    rule and a dataset at least as large as the configured capacity, the
    online region was always empty and the option already fell back to
    the same uniform draw.)

    Seeds step in lockstep (one env step per seed per loop step), so the
    cursor and sizes are shared host-side integers; only the DATA differs
    per seed.

    Start-index draws stay on the host with one numpy Generator per seed,
    mirroring _starts (:127-145); the gathers and the chunk pooling run on
    device under jit/vmap.
"""

import jax
import jax.numpy as jnp
import numpy as np


def pool_chunk(rewards, masks, terminals, gamma):
    """ pool_chunk_np (chunk_utils.py:3-32), identical op order, any number
        of leading batch axes. rewards/masks/terminals: (..., H). """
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
    """ step_valid_np (chunk_utils.py:34-44). terminals: (..., H). """
    horizon = terminals.shape[-1]
    cols = [jnp.ones_like(terminals[..., 0])]
    run_term = terminals[..., 0]
    for _ in range(1, horizon):
        cols.append(1.0 - run_term)
        run_term = jnp.maximum(run_term, terminals[..., _])
    return jnp.stack(cols, axis=-1)


def prepare_offline(dataset):
    """ seed_from_offline's dataset processing (replay.py:90-103): float32,
        actions clipped to +-(1 - 1e-5), masks defaulting to ~terminals. """
    obs = np.asarray(dataset['observations'], dtype=np.float32)
    act = np.clip(np.asarray(dataset['actions'], dtype=np.float32),
                  -1.0 + 1e-5, 1.0 - 1e-5)
    rew = np.asarray(dataset['rewards'], dtype=np.float32).reshape(-1, 1)
    nobs = np.asarray(dataset['next_observations'], dtype=np.float32)
    term = np.asarray(dataset['terminals']).reshape(-1).astype(bool)
    if 'masks' in dataset:
        mk = np.asarray(dataset['masks'], dtype=np.float32).reshape(-1, 1)
    else:
        mk = (~term).astype(np.float32).reshape(-1, 1)
    return {'obs': obs, 'action': act, 'reward': rew, 'next_obs': nobs,
            'mask': mk, 'terminal': term.astype(np.float32).reshape(-1, 1)}


class SeedBatchedReplay:
    """ One shared offline region + per-seed online buffers. """

    def __init__(self, offline, num_seeds, chunk_len, capacity_cfg,
                 online_capacity):
        n = offline['obs'].shape[0]
        self.capacity = max(int(capacity_cfg), n + 1)   # experiment.py:237
        self.offline_size = n
        self.idx = n % self.capacity                    # replay.py:111
        self.size = n
        self.n_added = 0
        self.num_seeds = int(num_seeds)
        self.chunk_len = int(chunk_len)
        self.online_capacity = int(online_capacity)
        # wm_starts bookkeeping (host-side, log-only).
        self.last_wm_online_frac = np.zeros(self.num_seeds)
        self.wm_online_windows_checked = 0
        self.shared = {k: jnp.asarray(v) for k, v in offline.items()}
        S, C = self.num_seeds, self.online_capacity
        dims = {'obs': offline['obs'].shape[1],
                'action': offline['action'].shape[1],
                'reward': 1, 'next_obs': offline['obs'].shape[1],
                'mask': 1, 'terminal': 1}
        self.online = {k: jnp.zeros((S, C, d), jnp.float32)
                       for k, d in dims.items()}
        # The writer is jitted with the online buffers DONATED, so the
        # write is in place. Eagerly, x.at[:, t].set(v) copies the whole
        # (S, capacity, dim) array on every call: measured (CPU
        # micro-bench, 2026-12-11) 1.88/11.1/105.4 ms per scatter PER KEY
        # at capacities 5k/50k/500k -- linear in capacity, ~630 ms per env
        # step over the six keys at the kill test's 500k. The cause of the
        # pod bench's online-phase slowdown.
        self._write = jax.jit(
            lambda online, t, row: {k: online[k].at[:, t].set(row[k])
                                    for k in online},
            donate_argnums=0)
        # The gathers are jitted too (the eager op chain dispatched ~30
        # small kernels per sample). The chunk POOLING stays eager: under
        # jit XLA fuses its multiply-adds into FMAs, which rounds
        # differently and breaks E7's bitwise match against the numpy
        # reference; eagerly it is a handful of ops on small (S, B, H)
        # arrays with the exact pre-jit op order.
        self._gather_chunks_jit = jax.jit(self._gather_chunks_impl)
        self._gather_windows_jit = jax.jit(self._gather_windows_impl)
        self._gather_windows_mixed_jit = jax.jit(
            self._gather_windows_mixed_impl)

    def __len__(self):
        return self.size

    def add_batch(self, obs, action, reward, next_obs, terminated,
                  truncated):
        """ One lockstep env transition per seed (replay.py add :70-82).
            obs/next_obs (S, obs_dim), action (S, A), reward/terminated/
            truncated (S,). In-place on device via the donated writer. """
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
        self.online = self._write(self.online, jnp.int32(t), row)
        self.n_added += 1
        self.idx = (self.idx + 1) % self.capacity
        self.size = max(self.idx, self.size)

    # ------------------------------------------------------- start indices

    def starts(self, batch_size, span, rngs):
        """ _starts per seed: uniform over [0, size - span], the
            reference's utils/datasets.py rule. rngs: one numpy Generator
            per seed. Returns (S, batch_size) int64. """
        hi = self.size - span + 1
        return np.stack([rng.integers(0, hi, size=batch_size)
                         for rng in rngs])

    def wm_starts(self, batch_size, span, rngs, wm_rngs, online_frac,
                  min_rows=0):
        """ Start indices for the WORLD MODEL's windows
            (wm_explore.wm_online_frac). Always draws the full uniform
            batch from `rngs` with the exact call starts() makes, so the
            shared per-seed generators advance identically whatever
            online_frac is and every later QC draw stays bitwise
            unchanged. With online_frac > 0 and at least one full window
            written, the FIRST n_on = round(batch_size * online_frac)
            positions are replaced by starts into this seed's online
            buffer, drawn from `wm_rngs` (dedicated per-seed generators,
            used for nothing else): uniform over [0, n_added - span], so
            the whole window lies inside written rows. Windows that cross
            an episode boundary are masked by the gather exactly like
            ring windows, never rejected.

            min_rows (wm_explore.wm_online_min_rows): the online share
            only switches on once n_added >= min_rows; below it the batch
            is the plain uniform draw (the shared stream advances
            identically either way). 0 = switch on as soon as one full
            window exists.

            Returns (ring_starts, online_starts):
              online_starts None  -> ring_starts is the full (S, B) batch
                                     (online_frac 0, n_on 0, fewer than
                                     span online rows yet, or n_added <
                                     min_rows: today's exact path);
              otherwise           -> ring_starts (S, B - n_on) uniform ring
                                     addresses, online_starts (S, n_on)
                                     online-buffer row indices, gathered by
                                     gather_windows_mixed.

            Also records (host-side, log-only) last_wm_online_frac: per
            seed, the fraction of this batch's windows whose START row is
            online data -- the forced n_on plus uniform draws that landed
            on overwritten ring slots. """
        hi = self.size - span + 1
        uni = np.stack([rng.integers(0, hi, size=batch_size)
                        for rng in rngs])
        # gather_windows reads chunk_len rows per window (the engine runs
        # with horizon == chunk_len); the online bound must cover what is
        # actually read.
        assert self.chunk_len <= span, (self.chunk_len, span)
        n_on = round(batch_size * float(online_frac))
        idx0 = self.offline_size % self.capacity
        if n_on == 0 or self.n_added < span \
                or self.n_added < int(min_rows):
            t = np.mod(uni - idx0, self.capacity)
            self.last_wm_online_frac = (t < self.n_added).mean(axis=1)
            return uni, None
        max_start = self.n_added - span
        on = np.stack([wrng.integers(0, max_start + 1, size=n_on)
                       for wrng in wm_rngs])
        # Trap-4 debug assert: every online window lies inside written rows.
        assert int(on.max()) <= max_start and int(on.min()) >= 0, \
            (int(on.min()), int(on.max()), max_start)
        self.wm_online_windows_checked += on.size
        ring = uni[:, n_on:]
        t = np.mod(ring - idx0, self.capacity)
        self.last_wm_online_frac = (n_on + (t < self.n_added).sum(axis=1)) \
            / batch_size
        return ring, on

    # ------------------------------------------------------------- gathers

    def replace_offline(self, offline):
        """ Swap the shared offline region for another dataset file of
            the SAME size (general.dataset_dir rotation, the official QC
            dataset_replace_interval). Offline phase only: no online row
            has been written, so the ring cursor and sizes are unchanged.
            The jitted gathers take the shared arrays as arguments, so the
            swap needs no recompilation. """
        n = offline['obs'].shape[0]
        assert self.n_added == 0, 'replace_offline after online data'
        assert n == self.offline_size, \
            (f'dataset file has {n} rows, the buffer was built for '
             f'{self.offline_size}; rotation needs equal-size files')
        self.shared = {k: jnp.asarray(v) for k, v in offline.items()}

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
        """ The jitted READS behind sample_chunks (replay.py:149-170) for
            (S, B) starts; the pooling happens eagerly in gather_chunks
            (see __init__'s comment). """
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
        """ _windows (replay.py:174-185) for (S, B) starts. """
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
        """ sample_chunks' outputs (replay.py:149-170): obs (S,B,obs),
            chunk (S,B,H*A), chunk_reward/chunk_mask/valid (S,B,1),
            step_valid (S,B,H), next_obs (S,B,obs). """
        raw = self._gather_chunks_jit(self.shared, self.online,
                                      jnp.int32(self.n_added),
                                      jnp.asarray(starts, jnp.int32))
        chunk_reward, chunk_mask, valid = pool_chunk(
            raw['rewards'], raw['masks'], raw['terminals'], float(gamma))
        return {'obs': raw['obs'], 'chunk': raw['chunk'],
                'chunk_reward': chunk_reward, 'chunk_mask': chunk_mask,
                'valid': valid, 'step_valid': step_valid(raw['terminals']),
                'next_obs': raw['next_obs']}

    def gather_windows(self, starts):
        return self._gather_windows_jit(self.shared, self.online,
                                        jnp.int32(self.n_added),
                                        jnp.asarray(starts, jnp.int32))

    def _gather_windows_mixed_impl(self, shared, online, n_added, on_starts,
                                   ring_starts):
        """ Windows for wm_starts' split batch: the first n_on windows
            read this seed's online buffer DIRECTLY by row (an online
            window can wrap the ring boundary in slot space, so it has no
            ring-start representation), the rest are the existing ring
            read. Same per-row fields and the same step_valid masking as
            _gather_windows_impl; concatenated along the batch axis with
            the online windows first ('overwrite the first n_on'). Shapes
            are fixed per (n_on, batch) pair, so one compilation. """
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
            # wm_online_frac 1.0: the whole batch is online windows (the
            # shape is static under jit, so this is a compile-time branch;
            # _read_impl's reshape cannot take a zero-size batch).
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


def dataset_sha256_or_die(path, expected):
    """ The loader gate: print path + sha256, refuse a mismatch. """
    import hashlib
    with open(path, 'rb') as f:
        h = hashlib.sha256(f.read()).hexdigest()
    print(f'dataset {path} sha256 {h}')
    if h != expected:
        raise SystemExit(f'dataset hash mismatch: expected {expected}')
    return h
