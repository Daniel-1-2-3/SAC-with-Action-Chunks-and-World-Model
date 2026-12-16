""" Unit check for wm_explore.wm_online_frac (replay.wm_starts +
    gather_windows_mixed):

      1. frac 0.0: wm_starts returns exactly the starts() draw (bitwise,
         same generator state consumed), online part None.
      2. shared-stream invariance: with identical shared generators, the
         shared stream's state after a wm_starts call is identical at
         frac 0.0 and 0.5 (so the following QC draw is bitwise equal).
      3. fallback: while n_added < span the full batch is the uniform
         draw (online part None), and the switch to the mixed path when
         the first full window exists adds exactly ONE compilation of the
         mixed gather; 300 further mixed calls add none (trap 3).
      4. bounds: every online start lies in [0, n_added - span] (the
         trap-4 assert is exercised and counted).
      5. content: the online windows returned by gather_windows_mixed
         equal direct numpy slices of each seed's own online buffer
         (bitwise), including the step_valid masking of a window that
         crosses an episode boundary, and the ring part equals
         gather_windows on the same ring starts (trap 6: per-seed data).
      6. the logged last_wm_online_frac matches a direct recount.

    Run from the repo root (CPU fine):
        python jax_engine/checks/wm_online_frac_check.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from jax_engine import replay as jr

OBS, ACT, H = 6, 3, 5
N_OFF = 800
B = 32


def synthetic(n, seed=0):
    rng = np.random.default_rng(seed)
    term = rng.random(n) < 0.02
    return {'observations': rng.standard_normal((n, OBS)).astype(np.float32),
            'actions': rng.uniform(-1, 1, (n, ACT)).astype(np.float32),
            'rewards': rng.uniform(-4, 0, n).astype(np.float32),
            'next_observations':
                rng.standard_normal((n, OBS)).astype(np.float32),
            'terminals': term, 'masks': (~term).astype(np.float32)}


def build(online_n, capacity_cfg=400, terminate_at=()):
    """ Pod-like geometry (capacity = dataset + 1). Seeds 0/1 get
        DIFFERENT online data; `terminate_at` marks episode ends. """
    off = jr.prepare_offline(synthetic(N_OFF))
    buf = jr.SeedBatchedReplay(off, num_seeds=2, chunk_len=H,
                               capacity_cfg=capacity_cfg,
                               online_capacity=online_n + 8)
    rng = np.random.default_rng(42)
    for t in range(online_n):
        term = np.asarray([t in terminate_at, t in terminate_at])
        buf.add_batch(rng.standard_normal((2, OBS)).astype(np.float32)
                      + np.asarray([[0.0], [100.0]]),   # seed 1 offset
                      rng.uniform(-1, 1, (2, ACT)).astype(np.float32),
                      rng.uniform(-4, 0, 2).astype(np.float32),
                      rng.standard_normal((2, OBS)).astype(np.float32),
                      term, np.zeros(2, bool))
    return buf


def gens():
    return ([np.random.default_rng(s) for s in (0, 1)],
            [np.random.default_rng(1_000_000_007 + s) for s in (0, 1)])


def main():
    ok = True

    # 1 + 2: frac 0.0 identical to starts(); shared stream invariant.
    buf = build(online_n=40)
    g_a, _ = gens()
    g_b, wg_b = gens()
    g_c, wg_c = gens()
    ref = buf.starts(B, H, g_a)
    r0, on0 = buf.wm_starts(B, H, g_b, wg_b, 0.0)
    r5, on5 = buf.wm_starts(B, H, g_c, wg_c, 0.5)
    t1 = on0 is None and np.array_equal(ref, r0)
    t2 = all(ga.bit_generator.state == gc.bit_generator.state
             for ga, gc in zip(g_b, g_c))
    t2 &= np.array_equal(buf.starts(B, H, g_b), buf.starts(B, H, g_c))
    ok &= t1 and t2
    print(f'1. frac 0.0 == starts() bitwise, online part None: {t1}')
    print(f'2. shared stream state identical after frac 0.0 vs 0.5 '
          f'(next QC draw bitwise equal): {t2}')

    # 3: fallback then exactly one mixed compile, none after (trap 3).
    buf = build(online_n=H + 300)
    checked0 = buf.wm_online_windows_checked
    g, wg = gens()
    fb_buf = build(online_n=0)
    r, on = fb_buf.wm_starts(B, H, g, wg, 0.5)   # n_added 0 < span
    t3a = on is None and r.shape == (2, B)
    w = buf.gather_windows(buf.wm_starts(B, H, g, wg, 0.0)[0])  # warm ring
    r, on = buf.wm_starts(B, H, g, wg, 0.5)
    _ = buf.gather_windows_mixed(r, on)
    c_ring0 = buf._gather_windows_jit._cache_size()
    c_mix0 = buf._gather_windows_mixed_jit._cache_size()
    for _ in range(300):
        r, on = buf.wm_starts(B, H, g, wg, 0.5)
        _ = buf.gather_windows_mixed(r, on)
    c_ring1 = buf._gather_windows_jit._cache_size()
    c_mix1 = buf._gather_windows_mixed_jit._cache_size()
    t3b = (c_ring0, c_mix0) == (c_ring1, c_mix1) == (1, 1)
    ok &= t3a and t3b
    print(f'3. fallback uniform at n_added < span: {t3a}; jit caches '
          f'(ring, mixed) after warmup {c_ring0, c_mix0} == after 300 '
          f'more mixed calls {c_ring1, c_mix1} == (1, 1): {t3b}')

    # 3b: frac 1.0 -- the whole batch online, empty ring part.
    r, on = buf.wm_starts(B, H, g, wg, 1.0)
    out = buf.gather_windows_mixed(r, on)
    t3c = (r.shape == (2, 0) and on.shape == (2, B)
           and out['obs'].shape == (2, B, H, OBS))
    ok &= t3c
    print(f'3b. frac 1.0: ring part empty, full online batch gathered '
          f'({out["obs"].shape}): {t3c}')

    # 3c: wm_online_min_rows gates the switch-on; the shared stream
    # advances identically either side of the threshold.
    g1, wg1 = gens()
    g2, wg2 = gens()
    r_lo, on_lo = buf.wm_starts(B, H, g1, wg1, 0.5,
                                min_rows=buf.n_added + 1)   # below thr
    r_hi, on_hi = buf.wm_starts(B, H, g2, wg2, 0.5,
                                min_rows=buf.n_added)       # at thr
    t3d = (on_lo is None and r_lo.shape == (2, B)
           and on_hi is not None
           and np.array_equal(r_lo[:, round(B * 0.5):], r_hi)
           and all(a.bit_generator.state == b.bit_generator.state
                   for a, b in zip(g1, g2)))
    ok &= t3d
    print(f'3c. min_rows gate: uniform below threshold, split at it, '
          f'shared stream identical: {t3d}')

    # 4: bounds + assert counter.
    n_on = round(B * 0.5)
    max_start = buf.n_added - H
    all_on = []
    for _ in range(50):
        _, on = buf.wm_starts(B, H, g, wg, 0.5)
        all_on.append(on)
    all_on = np.concatenate(all_on, axis=1)
    t4 = int(all_on.max()) <= max_start and int(all_on.min()) >= 0
    checked = buf.wm_online_windows_checked - checked0
    ok &= t4
    print(f'4. {all_on.size} online starts in [0, {max_start}]: {t4}; '
          f'bounds assert checked {checked} online windows on this buffer')

    # 5: content vs direct numpy slices, boundary masking, per-seed data.
    buf = build(online_n=30, terminate_at=(12,))
    g, wg = gens()
    r, on = buf.wm_starts(B, H, g, wg, 0.5)
    # force a window across the online episode boundary at t=12
    on[:, 0] = 10
    out = buf.gather_windows_mixed(r, on)
    n_on = on.shape[1]
    online_np = {k: np.asarray(v) for k, v in buf.online.items()}
    t5 = True
    for s in (0, 1):
        for j in (0, 1, n_on - 1):
            rows = slice(int(on[s, j]), int(on[s, j]) + H)
            for k in ('obs', 'next_obs', 'action', 'reward', 'mask'):
                t5 &= np.array_equal(np.asarray(out[k][s, j]),
                                     online_np[k][s, rows])
    # step_valid across the boundary: terminal at row 12 ends validity
    term_rows = online_np['terminal'][0, 10:15, 0]
    want_valid = np.ones(H, np.float32)
    seen = False
    for i in range(1, H):
        seen = seen or term_rows[i - 1] > 0
        want_valid[i] = 0.0 if seen else 1.0
    t5 &= np.array_equal(np.asarray(out['valid'][0, 0, :, 0]), want_valid)
    # seed separation: seed 1's online obs carry the +100 offset
    t5 &= float(np.asarray(out['obs'][1, 0]).mean()) > 50.0
    t5 &= float(np.asarray(out['obs'][0, 0]).mean()) < 50.0
    # ring part equals the plain ring gather on the same starts
    ring_only = buf.gather_windows(r)
    for k in ring_only:
        t5 &= np.array_equal(np.asarray(out[k][:, n_on:]),
                             np.asarray(ring_only[k]))
    ok &= t5
    print(f'5. online windows == direct per-seed buffer slices, boundary '
          f'masked, seeds separate, ring part == plain gather: {t5}')

    # 6: logged fraction matches a recount.
    idx0 = buf.offline_size % buf.capacity
    t = np.mod(r - idx0, buf.capacity)
    want = (n_on + (t < buf.n_added).sum(axis=1)) / B
    t6 = np.allclose(buf.last_wm_online_frac, want)
    ok &= t6
    print(f'6. last_wm_online_frac per seed {buf.last_wm_online_frac} == '
          f'recount {want}: {t6}')

    print()
    print('WM_ONLINE_FRAC CHECK ' + ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
