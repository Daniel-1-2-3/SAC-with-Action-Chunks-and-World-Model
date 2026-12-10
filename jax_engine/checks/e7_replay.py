""" E7: identical index draws give identical batches (exact) -- the
    reference ChunkTransitionReplay vs the seed-batched JAX replay, on the
    same synthetic data with the same online transitions appended.

    Two capacity regimes, both exercised:
      wrap:   dataset >= capacity_cfg, so capacity = dataset + 1
              (experiment.py:237), online writes overwrite offline slots
              from 0 and online_frac falls back to uniform (the regime of
              the real 3M dataset);
      roomy:  capacity_cfg > dataset + online, online region active,
              online_frac draws from it.

    Compared bitwise (np.array_equal): sample_chunks' seven outputs and
    sample_model_windows' six, on fixed start arrays covering offline,
    online and write-head-straddling windows; the host-side start DRAWS
    from identical numpy Generators; and seed isolation (seed 1 holds
    different online data, seed 0's batches must not change).

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/e7_replay.py
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from jax_engine import replay as jr
from sac_chunked.replay import ChunkTransitionReplay

OBS, ACT, H, GAMMA = 9, 3, 5, 0.99
N_OFF = 500
N_ONLINE = 120
B = 64


def synthetic_dataset(rng, n):
    term = rng.random(n) < 0.02
    return {'observations': rng.standard_normal((n, OBS)).astype(np.float32),
            'actions': rng.uniform(-1.2, 1.2, (n, ACT)).astype(np.float32),
            'rewards': rng.uniform(-4, 0, n).astype(np.float32),
            'next_observations': rng.standard_normal((n, OBS))
            .astype(np.float32),
            'terminals': term,
            'masks': (~term).astype(np.float32)}


def build_pair(rng, capacity_cfg, online_frac):
    ds = synthetic_dataset(rng, N_OFF)
    capacity = max(capacity_cfg, N_OFF + 1)
    ref = ChunkTransitionReplay(OBS, ACT, H, capacity=capacity,
                                online_frac=online_frac)
    ref.seed_from_offline(ds)
    off = jr.prepare_offline(ds)
    port = jr.SeedBatchedReplay(off, num_seeds=2, chunk_len=H,
                                capacity_cfg=capacity_cfg,
                                online_capacity=N_ONLINE + 8,
                                chunk_online_frac=online_frac)
    assert port.capacity == capacity

    # identical online stream for seed 0 and the reference; a DIFFERENT
    # stream for seed 1 (the isolation check)
    for t in range(N_ONLINE):
        obs = rng.standard_normal((2, OBS)).astype(np.float32)
        act = rng.uniform(-1, 1, (2, ACT)).astype(np.float32)
        rew = rng.uniform(-4, 0, 2).astype(np.float32)
        nxt = rng.standard_normal((2, OBS)).astype(np.float32)
        term = rng.random(2) < 0.05
        trunc = (rng.random(2) < 0.02) & ~term
        ref.add(obs[0], act[0], rew[0], nxt[0], bool(term[0]),
                bool(trunc[0]))
        port.add_batch(obs, act, rew, nxt, term, trunc)
    assert ref.size == port.size and ref.idx == port.idx, \
        (ref.size, port.size, ref.idx, port.idx)
    return ref, port


def compare_batches(name, ref, port, starts0, rows):
    """ starts0: (B,) start indices for seed 0 (and the reference). Seed 1
        gets shifted starts so the vmapped gather is exercised unevenly. """
    starts = np.stack([starts0, (starts0 + 7) % (ref.size - H + 1)])
    tb = ref.sample_chunks(B, 'cpu', _FixedRng(starts0), GAMMA)
    jb = port.gather_chunks(starts, GAMMA)
    t_names = ('obs', 'chunk', 'chunk_reward', 'chunk_mask', 'valid',
               'step_valid', 'next_obs')
    ok = True
    for tv, k in zip(tb, t_names):
        a = tv.numpy()
        b = np.asarray(jb[k][0])
        same = np.array_equal(a, b)
        ok &= same
        if not same:
            rows.append(f'  {name} chunks.{k}: max |diff| '
                        f'{np.abs(a - b).max():.3e}')
    tw = ref.sample_model_windows(B, H, 'cpu', _FixedRng(starts0),
                                  online_frac=0.0)
    jw = port.gather_windows(starts)
    for k in ('obs', 'next_obs', 'action', 'reward', 'mask', 'valid'):
        a = tw[k].numpy()
        b = np.asarray(jw[k][0])
        same = np.array_equal(a, b)
        ok &= same
        if not same:
            rows.append(f'  {name} windows.{k}: max |diff| '
                        f'{np.abs(a - b).max():.3e}')
    return ok


class _FixedRng:
    """ Feeds predetermined start indices through the reference's
        rng.integers call in _starts (uniform branch). """

    def __init__(self, starts):
        self.starts = np.asarray(starts)

    def integers(self, lo, hi, size):
        assert size == len(self.starts)
        assert self.starts.min() >= lo and self.starts.max() < hi
        return self.starts.copy()


def main():
    print('torch cuda available:', torch.cuda.is_available())
    assert not torch.cuda.is_available()
    rows = []
    ok = True

    for name, cap_cfg, frac in (('wrap', 400, 0.5), ('roomy', 5000, 0.5)):
        rng = np.random.default_rng(3)
        ref, port = build_pair(rng, cap_cfg, online_frac=0.0)
        hi = ref.size - H + 1   # the reference's valid start range
        srng = np.random.default_rng(99)
        # starts spanning offline, online and the write head
        starts0 = np.concatenate([
            srng.integers(0, hi, B - 8),
            np.clip(np.asarray([0, 1, N_OFF - H, N_OFF - 2,
                                ref.idx - H + 1, ref.idx - 1,
                                hi - 1, N_OFF % hi]), 0, hi - 1),
        ])[:B]
        ok &= compare_batches(name, ref, port, starts0, rows)

        # isolation: rebuild and mutate seed 1's stream only -> seed 0's
        # batches must be bitwise unchanged
        before = {k: np.asarray(v[0]) for k, v in
                  port.gather_chunks(np.stack([starts0, starts0]),
                                     GAMMA).items()}
        port.online = {k: v.at[1].add(1.0) for k, v in port.online.items()}
        after = {k: np.asarray(v[0]) for k, v in
                 port.gather_chunks(np.stack([starts0, starts0]),
                                    GAMMA).items()}
        iso = all(np.array_equal(before[k], after[k]) for k in before)
        ok &= iso
        if not iso:
            rows.append(f'  {name}: seed 0 changed when seed 1 mutated')

        # the host-side start DRAWS: identical generators, identical draws
        g1, g2 = np.random.default_rng(7), np.random.default_rng(7)
        ref_starts = ref._starts(B, H, g1, online_frac=frac)
        port_starts = port.starts(B, H, [g2, np.random.default_rng(8)],
                                  online_frac=frac)
        draws_ok = np.array_equal(ref_starts, port_starts[0])
        ok &= draws_ok
        online_share = float((ref_starts >= N_OFF).mean())
        print(f'{name}: capacity {ref.capacity}, size {ref.size}, idx '
              f'{ref.idx}; start draws identical: {draws_ok}; share of '
              f'draws in the online region at online_frac {frac}: '
              f'{online_share:.3f}')

    for r in rows:
        print(r)
    if ok:
        print('E7 PASSED: identical batches (bitwise) for identical index '
              'draws, in both capacity regimes; start draws identical; '
              'seed isolation holds')
        return 0
    print('E7 FAILED')
    return 1


if __name__ == '__main__':
    sys.exit(main())
