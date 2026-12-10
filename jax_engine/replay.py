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
    the shared dataset. Note the reference consequence, inherited on
    purpose: when dataset_size + 1 >= capacity the online region
    [offline_size, size - span] is empty forever, so online_frac FALLS BACK
    TO UNIFORM (replay.py _starts :137-142) and online transitions are
    reachable only where they overwrote offline slots.

    Seeds step in lockstep (one env step per seed per loop step), so the
    cursor and sizes are shared host-side integers; only the DATA differs
    per seed.

    Start-index draws stay on the host with one numpy Generator per seed,
    mirroring _starts (:127-145); the gathers and the chunk pooling run on
    device under jit/vmap.
"""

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
                 online_capacity, chunk_online_frac=0.0):
        n = offline['obs'].shape[0]
        self.capacity = max(int(capacity_cfg), n + 1)   # experiment.py:237
        self.offline_size = n
        self.idx = n % self.capacity                    # replay.py:111
        self.size = n
        self.n_added = 0
        self.num_seeds = int(num_seeds)
        self.chunk_len = int(chunk_len)
        self.chunk_online_frac = float(chunk_online_frac)
        self.online_capacity = int(online_capacity)
        self.last_online_frac = 0.0
        self.shared = {k: jnp.asarray(v) for k, v in offline.items()}
        S, C = self.num_seeds, self.online_capacity
        dims = {'obs': offline['obs'].shape[1],
                'action': offline['action'].shape[1],
                'reward': 1, 'next_obs': offline['obs'].shape[1],
                'mask': 1, 'terminal': 1}
        self.online = {k: jnp.zeros((S, C, d), jnp.float32)
                       for k, d in dims.items()}

    def __len__(self):
        return self.size

    def add_batch(self, obs, action, reward, next_obs, terminated,
                  truncated):
        """ One lockstep env transition per seed (replay.py add :70-82).
            obs/next_obs (S, obs_dim), action (S, A), reward/terminated/
            truncated (S,). """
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
        for k in self.online:
            self.online[k] = self.online[k].at[:, t].set(
                jnp.asarray(row[k]))
        self.n_added += 1
        self.idx = (self.idx + 1) % self.capacity
        self.size = max(self.idx, self.size)

    # ------------------------------------------------------- start indices

    def starts(self, batch_size, span, rngs, online_frac=None):
        """ _starts (replay.py:127-145) per seed; rngs: one numpy Generator
            per seed. Returns (S, batch_size) int64. """
        size = self.size
        frac = self.chunk_online_frac if online_frac is None \
            else float(online_frac)
        hi = size - span + 1
        n_on = round(batch_size * frac)
        lo_on = self.offline_size
        out = []
        for rng in rngs:
            if n_on > 0 and lo_on < hi:
                on = rng.integers(lo_on, hi, size=n_on)
                uni = rng.integers(0, hi, size=batch_size - n_on)
                s = np.concatenate([on, uni])
            else:
                s = rng.integers(0, hi, size=batch_size)
            out.append(s)
        starts = np.stack(out)
        self.last_online_frac = float(
            (starts >= self.offline_size).mean()) \
            if self.offline_size < size else 0.0
        return starts

    # ------------------------------------------------------------- gathers

    def _read(self, key, slots):
        """ slots (S, ...) int32 -> values (S, ..., dim). A slot comes from
            the seed's online buffer iff the write cursor has passed it:
            online step t = (slot - idx0) mod capacity with t < n_added,
            where idx0 = offline_size % capacity. """
        idx0 = self.offline_size % self.capacity
        t = jnp.mod(slots - idx0, self.capacity)
        written = t < self.n_added
        shared_vals = jnp.take(self.shared[key],
                               jnp.clip(slots, 0, self.offline_size - 1),
                               axis=0)
        t_safe = jnp.clip(t, 0, self.online_capacity - 1)
        online_vals = jnp.take_along_axis(
            self.online[key],
            t_safe.reshape(self.num_seeds, -1, 1).astype(jnp.int32),
            axis=1).reshape(*slots.shape, -1)
        return jnp.where(written[..., None], online_vals, shared_vals)

    def gather_chunks(self, starts, gamma):
        """ sample_chunks' outputs (replay.py:149-170) for (S, B) starts:
            obs (S,B,obs), chunk (S,B,H*A), chunk_reward/chunk_mask/valid
            (S,B,1), step_valid (S,B,H), next_obs (S,B,obs). """
        h = self.chunk_len
        starts = jnp.asarray(starts, jnp.int32)
        window = starts[..., None] + jnp.arange(h, dtype=jnp.int32)
        rewards = self._read('reward', window)[..., 0]
        masks = self._read('mask', window)[..., 0]
        terminals = self._read('terminal', window)[..., 0]
        chunk_reward, chunk_mask, valid = pool_chunk(rewards, masks,
                                                     terminals, gamma)
        sv = step_valid(terminals)
        actions = self._read('action', window)
        S, B = starts.shape
        chunks = actions.reshape(S, B, h * actions.shape[-1])
        return {'obs': self._read('obs', starts),
                'chunk': chunks, 'chunk_reward': chunk_reward,
                'chunk_mask': chunk_mask, 'valid': valid, 'step_valid': sv,
                'next_obs': self._read('next_obs', window[..., -1])}

    def gather_windows(self, starts):
        """ _windows (replay.py:174-185) for (S, B) starts. """
        h = self.chunk_len
        starts = jnp.asarray(starts, jnp.int32)
        window = starts[..., None] + jnp.arange(h, dtype=jnp.int32)
        terminals = self._read('terminal', window)[..., 0]
        return {'obs': self._read('obs', window),
                'next_obs': self._read('next_obs', window),
                'action': self._read('action', window),
                'reward': self._read('reward', window),
                'mask': self._read('mask', window),
                'valid': step_valid(terminals)[..., None]}


def dataset_sha256_or_die(path, expected):
    """ The loader gate: print path + sha256, refuse a mismatch. """
    import hashlib
    with open(path, 'rb') as f:
        h = hashlib.sha256(f.read()).hexdigest()
    print(f'dataset {path} sha256 {h}')
    if h != expected:
        raise SystemExit(f'dataset hash mismatch: expected {expected}')
    return h
