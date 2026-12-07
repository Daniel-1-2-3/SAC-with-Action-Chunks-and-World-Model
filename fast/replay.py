""" GPU replay for the fast engine: the old ChunkTransitionReplay
    (sac_chunked/replay.py) with identical sampling behaviour, held in GPU
    tensors and batched over seeds.

    Structure, exactly as the old buffer: a flat ring of single-step
    transitions per seed. Chunk transitions and model windows are cut out
    with uniform start indices and boundary MASKING, never rejection, and
    the pooled chunk reward, chunk mask, chunk validity and per-step
    validity follow pool_chunk_np / step_valid_np from
    sac_chunked/chunk_utils.py operation for operation (the discounted sum
    accumulates sequentially in the same order, so values match the old
    buffer bit for bit).

    Seeds share the offline data. The offline region is stored once; each
    seed owns its online region and, if the ring ever wraps past the
    capacity, a per-seed patch that holds the offline slots that seed has
    overwritten. Each seed's index space behaves exactly as if it had its
    own full buffer: offline transitions at [0, offline_size), its online
    transitions after them, and the old size and ring-wrap rules
    (size = max(write index, size), so the final slot of a wrapped ring is
    never counted -- the old buffer's own quirk, reproduced).

    Random start indices come from one torch.Generator per seed on the
    device. This intentionally changes the random stream from the old
    NumPy one; the equivalence tests inject identical indices instead
    (the `starts` argument of the samplers). """

import numpy as np
import torch

FIELDS = ('obs', 'action', 'reward', 'next_obs', 'mask', 'terminal')


class FastChunkReplay:

    def __init__(self, num_seeds, obs_dim, action_dim, chunk_len, device,
                 capacity=1_000_000, success_reward_thresh=-1.0,
                 online_frac=0.0, base_seed=0):
        self.num_seeds = int(num_seeds)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.chunk_len = int(chunk_len)
        self.capacity = int(capacity)
        self.device = device
        self.online_frac = float(online_frac)
        # -1.0 is the sparse "no progress" baseline on the cube tasks; any
        # reward above it means a subtask succeeded at that step (the old
        # buffer's convention).
        self.success_reward_thresh = float(success_reward_thresh)
        self.offline_size = 0
        self.last_online_frac = torch.zeros(self.num_seeds, device=device)
        self._dims = {'obs': obs_dim, 'action': action_dim, 'reward': 1,
                      'next_obs': obs_dim, 'mask': 1, 'terminal': 1}
        self._offline = {}      # field -> (offline_size, dim), shared
        self._online = {}       # field -> (seeds, online_capacity, dim)
        self._patch = {}        # field -> (seeds, offline_size, dim), lazy
        self._online_capacity = self.capacity
        for field, dim in self._dims.items():
            self._online[field] = torch.zeros(
                (self.num_seeds, self._online_capacity, dim), device=device)
        # Old buffer bookkeeping, one value per seed.
        self.idx = torch.zeros(self.num_seeds, dtype=torch.long, device=device)
        self.size = torch.zeros(self.num_seeds, dtype=torch.long, device=device)
        # Python mirrors of the bookkeeping (the seeds add in lockstep, so
        # one write index serves them all); per-step checks read these and
        # never synchronize the GPU.
        self._idx_py = 0
        self._size_floor = 0
        # How far each seed's ring has wrapped into the shared offline
        # region (0 while it never wraps, which is the realistic case).
        self.wrapped = torch.zeros(self.num_seeds, dtype=torch.long, device=device)
        self.generators = [torch.Generator(device=device) for _ in range(self.num_seeds)]
        for s, g in enumerate(self.generators):
            g.manual_seed(int(base_seed) + 1000 * s + 17)
        # Episode bookkeeping per seed (small, kept on the CPU).
        self.offline_episodes = 0
        self.offline_success = 0
        self.online_episodes = np.zeros(self.num_seeds, dtype=np.int64)
        self.online_success = np.zeros(self.num_seeds, dtype=np.int64)
        self._ep_success = np.zeros(self.num_seeds, dtype=bool)

    def __len__(self):
        """ The minimum size across seeds (they step in lockstep, so sizes
            only differ transiently in tests). """
        return self._size_floor

    # ------------------------------------------------------------- loading

    def seed_from_offline(self, dataset):
        """ The old seed_from_offline: fill [0, n), clip dataset actions to
            +-(1 - 1e-5), masks from the dataset or from terminals, episode
            success counters; idx = n % capacity, size = n. The offline
            region is stored once and shared by every seed. """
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

        n = min(len(obs), self.capacity)
        assert n < self.capacity, \
            'capacity must exceed the offline size (the loop sizes it as ' \
            'max(replay_capacity, dataset + 1), as the old engine does)'
        to = lambda x: torch.as_tensor(x[:n], device=self.device).float()
        self._offline = {
            'obs': to(obs), 'action': to(act), 'reward': to(rew),
            'next_obs': to(nobs), 'mask': to(mk),
            'terminal': to(term.astype(np.float32).reshape(-1, 1)),
        }
        self.offline_size = n
        # Online slots live after the offline region inside the ring.
        self._online_capacity = max(self.capacity - n, 0)
        for field, dim in self._dims.items():
            self._online[field] = torch.zeros(
                (self.num_seeds, self._online_capacity, dim), device=self.device)
        self.idx[:] = n % self.capacity
        self.size[:] = n
        self._idx_py = n % self.capacity
        self._size_floor = n

        ep_ok = False
        for t in range(n):
            if rew[t, 0] > self.success_reward_thresh:
                ep_ok = True
            if term[t]:
                self.offline_episodes += 1
                self.offline_success += int(ep_ok)
                ep_ok = False
        return n

    # -------------------------------------------------------------- adding

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        """ One transition per seed, all seeds at once (they step in
            lockstep). Inputs: obs/next_obs (seeds, obs_dim),
            action (seeds, action_dim), reward/terminated/truncated
            (seeds,) arrays or tensors. Reproduces the old add exactly:
            mask 0 if terminated; a truncation ends the window for `valid`
            purposes even though it does not zero the bootstrap mask. """
        device = self.device
        obs = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=device)
        action = torch.as_tensor(np.asarray(action, dtype=np.float32), device=device)
        next_obs = torch.as_tensor(np.asarray(next_obs, dtype=np.float32), device=device)
        reward_np = np.asarray(reward, dtype=np.float32).reshape(-1)
        term_np = np.asarray(terminated, dtype=bool).reshape(-1)
        trunc_np = np.asarray(truncated, dtype=bool).reshape(-1)
        reward = torch.as_tensor(reward_np, device=device).reshape(-1, 1)
        mask = torch.as_tensor((~term_np).astype(np.float32), device=device).reshape(-1, 1)
        terminal = torch.as_tensor((term_np | trunc_np).astype(np.float32),
                                   device=device).reshape(-1, 1)

        pos = self.idx.clone()
        rows = torch.arange(self.num_seeds, device=device)
        in_online = pos >= self.offline_size
        values = {'obs': obs, 'action': action, 'reward': reward,
                  'next_obs': next_obs, 'mask': mask, 'terminal': terminal}
        if bool(in_online.any()):
            r, p = rows[in_online], pos[in_online] - self.offline_size
            for field, value in values.items():
                self._online[field][r, p] = value[in_online]
        if bool((~in_online).any()):
            # The ring wrapped past the capacity: this seed now overwrites
            # the shared offline region, so the write goes to its patch.
            self._ensure_patch()
            r, p = rows[~in_online], pos[~in_online]
            for field, value in values.items():
                self._patch[field][r, p] = value[~in_online]
            self.wrapped[~in_online] = torch.maximum(
                self.wrapped[~in_online], p + 1)

        self.idx = (self.idx + 1) % self.capacity
        self.size = torch.maximum(self.idx, self.size)
        self._idx_py = (self._idx_py + 1) % self.capacity
        self._size_floor = max(self._idx_py, self._size_floor)

        self._ep_success |= reward_np > self.success_reward_thresh
        done = term_np | trunc_np
        self.online_episodes += done
        self.online_success += done & self._ep_success
        self._ep_success &= ~done

    def _ensure_patch(self):
        if not self._patch:
            for field, dim in self._dims.items():
                self._patch[field] = torch.zeros(
                    (self.num_seeds, self.offline_size, dim), device=self.device)

    # ------------------------------------------------------------ indexing

    def _gather(self, field, index):
        """ Virtual index -> stored values. index: (seeds, ...) long tensor
            of per-seed virtual positions. Offline positions read the
            shared store unless that seed's ring has overwritten them
            (then its patch); online positions read that seed's region. """
        seeds_shape = index.shape
        flat = index.reshape(self.num_seeds, -1)
        rows = torch.arange(self.num_seeds, device=self.device)[:, None]
        is_online = flat >= self.offline_size
        online_pos = (flat - self.offline_size).clamp_min(0)
        online_pos = online_pos.clamp_max(max(self._online_capacity - 1, 0))
        out = self._online[field][rows, online_pos]
        if self.offline_size > 0:
            offline_pos = flat.clamp_max(self.offline_size - 1)
            offline_vals = self._offline[field][offline_pos]
            if self._patch:
                patched = flat < self.wrapped[:, None]
                patch_vals = self._patch[field][rows, offline_pos]
                offline_vals = torch.where(patched[..., None], patch_vals, offline_vals)
            out = torch.where(is_online[..., None], out, offline_vals)
        return out.reshape(*seeds_shape, self._dims[field])

    # ------------------------------------------------------------ sampling

    def _starts(self, batch_size, span, online_frac=None, starts=None):
        """ The old _starts, per seed: online_frac of the start indices
            from [offline_size, size - span], the rest uniform over
            [0, size - span], with a uniform fallback while the online
            region has no room. `starts` (seeds, batch) long bypasses the
            random draw -- the equivalence tests inject indices there. """
        if starts is not None:
            starts = torch.as_tensor(starts, dtype=torch.long, device=self.device)
            self._note_online_frac(starts)
            return starts
        frac = self.online_frac if online_frac is None else float(online_frac)
        n_on = int(round(batch_size * frac))
        lo_on = self.offline_size
        per_seed = []
        for s in range(self.num_seeds):
            hi = int(self.size[s]) - span + 1
            g = self.generators[s]
            if n_on > 0 and lo_on < hi:
                on = torch.randint(lo_on, hi, (n_on,), generator=g, device=self.device)
                uni = torch.randint(0, hi, (batch_size - n_on,), generator=g,
                                    device=self.device)
                per_seed.append(torch.cat([on, uni]))
            else:
                per_seed.append(torch.randint(0, hi, (batch_size,), generator=g,
                                              device=self.device))
        starts = torch.stack(per_seed)
        self._note_online_frac(starts)
        return starts

    def _note_online_frac(self, starts):
        # Stays on the device: the logging layer pulls it on logging steps.
        if self.offline_size < self._size_floor:
            self.last_online_frac = (starts >= self.offline_size).float().mean(dim=1)
        else:
            self.last_online_frac = torch.zeros(self.num_seeds, device=self.device)

    def _pool_chunk(self, rewards, masks, terminals, gamma):
        """ pool_chunk_np, same accumulation order so values are
            bit-identical: rewards/masks/terminals (seeds, batch, h). """
        h = rewards.shape[-1]
        chunk_reward = rewards[..., 0].clone()
        chunk_mask = masks[..., 0].clone()
        run_term = terminals[..., 0].clone()
        valid = torch.ones_like(chunk_reward)
        discount = 1.0
        for k in range(1, h):
            discount *= gamma
            chunk_reward = chunk_reward + discount * rewards[..., k]
            chunk_mask = torch.minimum(chunk_mask, masks[..., k])
            valid = 1.0 - run_term
            run_term = torch.maximum(run_term, terminals[..., k])
        return (chunk_reward.unsqueeze(-1), chunk_mask.unsqueeze(-1),
                valid.unsqueeze(-1))

    def _step_valid(self, terminals):
        """ step_valid_np: (seeds, batch, h); position 0 always valid,
            position k valid if the window had not terminated by k - 1. """
        h = terminals.shape[-1]
        valid = torch.ones_like(terminals)
        run_term = terminals[..., 0].clone()
        for k in range(1, h):
            valid[..., k] = 1.0 - run_term
            run_term = torch.maximum(run_term, terminals[..., k])
        return valid

    def sample_chunks(self, batch_size, gamma, starts=None):
        """ The old sample_chunks for every seed at once. Returns
            (obs (S,B,obs), chunks (S,B,h*act), chunk_reward (S,B,1),
             chunk_mask (S,B,1), valid (S,B,1), step_valid (S,B,h),
             next_obs (S,B,obs)), or None while the buffer is too small. """
        h = self.chunk_len
        if self._size_floor <= h:
            return None
        starts = self._starts(batch_size, h, starts=starts)
        window = starts.unsqueeze(-1) + torch.arange(h, device=self.device)

        rewards = self._gather('reward', window)[..., 0]
        masks = self._gather('mask', window)[..., 0]
        terminals = self._gather('terminal', window)[..., 0]
        chunk_reward, chunk_mask, valid = self._pool_chunk(
            rewards, masks, terminals, gamma)
        step_valid = self._step_valid(terminals)
        chunks = self._gather('action', window).reshape(
            self.num_seeds, batch_size, h * self.action_dim)
        return (self._gather('obs', starts), chunks, chunk_reward, chunk_mask,
                valid, step_valid, self._gather('next_obs', window[..., -1]))

    def _windows(self, starts, horizon):
        window = starts.unsqueeze(-1) + torch.arange(horizon, device=self.device)
        terminals = self._gather('terminal', window)[..., 0]
        return {
            'obs': self._gather('obs', window),
            'next_obs': self._gather('next_obs', window),
            'action': self._gather('action', window),
            'reward': self._gather('reward', window),
            'mask': self._gather('mask', window),
            'valid': self._step_valid(terminals).unsqueeze(-1),
        }

    def sample_model_windows(self, batch_size, horizon, online_frac=None,
                             starts=None):
        """ The old sample_model_windows for every seed: dict of
            (S, B, H, ...) tensors, or None while the buffer is too small. """
        if self._size_floor < horizon:
            return None
        starts = self._starts(batch_size, horizon, online_frac=online_frac,
                              starts=starts)
        return self._windows(starts, horizon)

    def sample_reward_windows(self, batch_size, horizon, thresh=None):
        """ DIAGNOSTICS ONLY, as in the old buffer: windows guaranteed to
            contain an above-threshold reward step. Returns None when no
            seed has one (per-seed absence returns None for everyone, since
            the engine logs diagnostics jointly; diagnostics never touch
            training). """
        if self._size_floor < horizon:
            return None
        thr = self.success_reward_thresh if thresh is None else float(thresh)
        per_seed = []
        for s in range(self.num_seeds):
            size = int(self.size[s])
            virtual = torch.arange(size, device=self.device)
            rewards = self._gather('reward', virtual.expand(self.num_seeds, -1))[s, :, 0]
            hits = (rewards > thr).nonzero().squeeze(-1)
            if hits.numel() == 0:
                return None
            g = self.generators[s]
            pick = hits[torch.randint(0, hits.numel(), (batch_size,), generator=g,
                                      device=self.device)]
            lo = (pick - horizon + 1).clamp_min(0)
            hi = torch.minimum(pick, torch.full_like(pick, size - horizon))
            u = torch.rand(batch_size, generator=g, device=self.device)
            starts = (lo + u * (hi - lo + 1).float()).long()
            per_seed.append(starts.clamp(0, size - horizon))
        return self._windows(torch.stack(per_seed), horizon)

    # ------------------------------------------------------------- metrics

    @property
    def success_stats(self):
        """ Per-seed version of the old success_stats: each value is an
            array over seeds. """
        n_off, off = self.offline_episodes, self.offline_success
        n_on, on = self.online_episodes, self.online_success
        return {
            'offline_frac': off / max(n_off, 1),
            'online_frac': on / np.maximum(n_on, 1),
            'total_frac': (off + on) / np.maximum(n_off + n_on, 1),
            'offline_success': off,
            'online_success': on,
        }
