""" Check R1: for identical injected start indices and identical data, the
    fast GPU replay's sample_chunks and sample_model_windows equal the old
    ChunkTransitionReplay's outputs exactly -- in distribution, across
    episode boundaries, near the ring end after wrapping, and under the
    online_frac split. """

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))

import numpy as np
import pytest
import torch

from sac_chunked.replay import ChunkTransitionReplay
from fast.replay import FastChunkReplay

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OBS, ACT, H = 6, 3, 5
GAMMA = 0.99


def synthetic_dataset(n, seed=0, episode_len=25):
    rng = np.random.default_rng(seed)
    terminals = np.zeros(n, dtype=np.float32)
    terminals[episode_len - 1::episode_len] = 1.0
    terminals[-1] = 1.0
    return dict(
        observations=rng.normal(size=(n, OBS)).astype(np.float32),
        actions=rng.uniform(-1.001, 1.001, size=(n, ACT)).astype(np.float32),
        rewards=rng.normal(size=(n,)).astype(np.float32),
        next_observations=rng.normal(size=(n, OBS)).astype(np.float32),
        terminals=terminals,
        masks=(1.0 - terminals).astype(np.float32),
    )


def online_stream(n, seed):
    rng = np.random.default_rng(100 + seed)
    for t in range(n):
        yield (rng.normal(size=OBS).astype(np.float32),
               rng.uniform(-1, 1, size=ACT).astype(np.float32),
               float(rng.normal()),
               rng.normal(size=OBS).astype(np.float32),
               bool(t % 17 == 16),
               bool(t % 29 == 28))


def build_pair(offline_n=200, online_n=150, capacity=1000, num_seeds=2):
    """ An old buffer per seed and one fast buffer holding all seeds, fed
        the same offline data and the same per-seed online streams. """
    dataset = synthetic_dataset(offline_n)
    old = []
    for s in range(num_seeds):
        buf = ChunkTransitionReplay(OBS, ACT, H, capacity=capacity,
                                    online_frac=0.5)
        buf.seed_from_offline(dataset)
        old.append(buf)
    new = FastChunkReplay(num_seeds, OBS, ACT, H, DEVICE, capacity=capacity,
                          online_frac=0.5)
    new.seed_from_offline(dataset)
    streams = [list(online_stream(online_n, s)) for s in range(num_seeds)]
    for t in range(online_n):
        rows = [streams[s][t] for s in range(num_seeds)]
        for s in range(num_seeds):
            old[s].add(*rows[s])
        new.add(np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]),
                np.array([r[2] for r in rows]), np.stack([r[3] for r in rows]),
                np.array([r[4] for r in rows]), np.array([r[5] for r in rows]))
    return old, new


def same(old_tensor, new_tensor, what):
    o = old_tensor.cpu().numpy()
    n = new_tensor.cpu().numpy()
    assert o.shape == n.shape, (what, o.shape, n.shape)
    assert np.array_equal(o, n), \
        f'{what}: max abs difference {np.abs(o - n).max()}'


CHUNK_NAMES = ('obs', 'chunks', 'chunk_reward', 'chunk_mask', 'valid',
               'step_valid', 'next_obs')


def compare_chunks(old, new, starts):
    """ starts: (seeds, batch) numpy. """
    new_out = new.sample_chunks(starts.shape[1], GAMMA, starts=starts)
    for s in range(len(old)):
        rng = np.random.default_rng(0)
        old_out = _old_sample_chunks_with_starts(old[s], starts[s], rng)
        for name, o, n in zip(CHUNK_NAMES, old_out, new_out):
            same(o, n[s], f'seed {s} {name}')


def _old_sample_chunks_with_starts(buf, starts, rng):
    """ The old buffer has no injection path, so replicate its sample_chunks
        body with given starts -- the same lines it runs after _starts. """
    import torch as t
    from sac_chunked.chunk_utils import pool_chunk_np, step_valid_np
    h = buf.chunk_len
    batch_size = len(starts)
    window = starts[:, None] + np.arange(h)
    rewards = buf.reward[window, 0]
    masks = buf.mask[window, 0]
    terminals = buf.terminal[window, 0]
    chunk_reward, chunk_mask, valid = pool_chunk_np(rewards, masks, terminals, GAMMA)
    step_valid = step_valid_np(terminals)
    chunks = buf.action[window].reshape(batch_size, h * buf.action_dim)
    to = lambda x: t.as_tensor(x, device='cpu').float()
    return (to(buf.obs[starts]), to(chunks), to(chunk_reward), to(chunk_mask),
            to(valid), to(step_valid), to(buf.next_obs[window[:, -1]]))


def _old_windows_with_starts(buf, starts, horizon):
    import torch as t
    from sac_chunked.chunk_utils import step_valid_np
    window = starts[:, None] + np.arange(horizon)
    terminals = buf.terminal[window, 0]
    to = lambda x: t.as_tensor(x, device='cpu').float()
    return {
        'obs': to(buf.obs[window]),
        'next_obs': to(buf.next_obs[window]),
        'action': to(buf.action[window]),
        'reward': to(buf.reward[window]),
        'mask': to(buf.mask[window]),
        'valid': to(step_valid_np(terminals))[..., None],
    }


def test_r1_in_distribution_and_boundaries():
    old, new = build_pair()
    size = int(new.size.min())
    rng = np.random.default_rng(1)
    # uniform in-distribution starts, plus starts pinned across episode
    # boundaries (just before each terminal) and at the very edges
    starts = rng.integers(0, size - H + 1, size=(2, 48))
    boundary = np.arange(20, 200, 25)[None, :].repeat(2, axis=0) - 2
    edges = np.array([[0, size - H], [0, size - H]])
    for st in (starts, boundary, edges):
        compare_chunks(old, new, st)
        new_w = new.sample_model_windows(st.shape[1], H, starts=st)
        for s in range(2):
            old_w = _old_windows_with_starts(old[s], st[s], H)
            for key in old_w:
                same(old_w[key], new_w[key][s], f'seed {s} window {key}')


def test_r1_online_region_and_frac_split():
    old, new = build_pair()
    # starts entirely inside the per-seed online region, where the two
    # seeds hold DIFFERENT data -- also proves per-seed separation
    lo, hi = 200, 200 + 150 - H
    rng = np.random.default_rng(2)
    starts = rng.integers(lo, hi + 1, size=(2, 32))
    compare_chunks(old, new, starts)
    # the random online_frac split draws half the starts from the online
    # region in both engines (statistics only; streams differ by design)
    out = new.sample_chunks(64, GAMMA)
    assert out is not None
    frac = new.last_online_frac.cpu().numpy()
    assert (frac > 0.2).all() and (frac < 0.8).all()
    o = old[0].sample_chunks(64, 'cpu', np.random.default_rng(3), GAMMA)
    assert o is not None
    assert 0.2 < old[0].last_online_frac < 0.8


def test_r1_ring_wrap():
    """ A small capacity so each seed's ring wraps into the offline region:
        the fast buffer must serve each seed's own overwrites exactly as an
        old full-size buffer does. """
    offline_n, capacity = 60, 100
    online_n = 80                                    # wraps 40 into offline
    old, new = build_pair(offline_n=offline_n, online_n=online_n,
                          capacity=capacity)
    assert int(new.wrapped.max()) > 0                # the wrap really happened
    for s in range(2):
        assert old[s].size == int(new.size[s])
    size = int(new.size.min())
    rng = np.random.default_rng(4)
    starts = rng.integers(0, size - H + 1, size=(2, 64))
    # include the wrapped-over offline region and the ring end explicitly
    starts[:, :10] = np.arange(10)
    starts[:, 10] = size - H
    compare_chunks(old, new, starts)
    new_w = new.sample_model_windows(64, H, starts=starts)
    for s in range(2):
        old_w = _old_windows_with_starts(old[s], starts[s], H)
        for key in old_w:
            same(old_w[key], new_w[key][s], f'wrap seed {s} window {key}')


def test_r1_reward_windows_and_stats():
    old, new = build_pair()
    w = new.sample_reward_windows(16, H, thresh=-10.0)
    assert w is not None and w['obs'].shape == (2, 16, H, OBS)
    stats = new.success_stats
    for s in range(2):
        o = old[s].success_stats
        assert o['online_success'] == stats['online_success'][s]
        assert o['offline_success'] == stats['offline_success']
