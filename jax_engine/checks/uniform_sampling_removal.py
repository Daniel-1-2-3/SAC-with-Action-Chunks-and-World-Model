""" Proof that removing the online_frac balanced-sampling option changes
    nothing in the kill test's geometry, and a demonstration of exactly
    where it WOULD have changed draws.

    Loads the PRE-REMOVAL replay modules from git (commit 1653768, the
    last commit before the removal) and compares start-index draws against
    the current modules, with identical numpy Generators, bitwise:

      geometry A ("pod": dataset >= configured capacity, so capacity =
        dataset + 1 and the online region is empty): the old code's
        fallback and the new uniform draw must be BITWISE IDENTICAL for
        every online_frac the engine ever passed (0.0 for chunks, 0.5 for
        model windows), on the torch-reference replay and the JAX replay
        alike.

      geometry B ("roomy": configured capacity > dataset + online, the
        online region exists): frac 0.0 must still be identical;
        frac 0.5 is EXPECTED to differ -- that is where the rule was
        actually active (dataset smaller than the configured capacity).

    Run from the repo root:
        python jax_engine/checks/uniform_sampling_removal.py
"""

import importlib.util
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

PRE_REMOVAL_COMMIT = '1653768'
REPO = pathlib.Path(__file__).resolve().parents[2]


def load_old(rel_path, name):
    src = subprocess.run(['git', 'show', f'{PRE_REMOVAL_COMMIT}:{rel_path}'],
                         cwd=REPO, capture_output=True, text=True,
                         check=True).stdout
    tmp = pathlib.Path(tempfile.mkdtemp()) / f'{name}.py'
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location(name, tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic(n, obs=4, act=2, seed=0):
    rng = np.random.default_rng(seed)
    term = rng.random(n) < 0.02
    return {'observations': rng.standard_normal((n, obs)).astype(np.float32),
            'actions': rng.uniform(-1, 1, (n, act)).astype(np.float32),
            'rewards': rng.uniform(-4, 0, n).astype(np.float32),
            'next_observations':
                rng.standard_normal((n, obs)).astype(np.float32),
            'terminals': term, 'masks': (~term).astype(np.float32)}


def fill_torch(buf, ds, online_n, seed=5):
    buf.seed_from_offline(ds)
    rng = np.random.default_rng(seed)
    for _ in range(online_n):
        buf.add(rng.standard_normal(4).astype(np.float32),
                rng.uniform(-1, 1, 2).astype(np.float32),
                float(rng.uniform(-4, 0)),
                rng.standard_normal(4).astype(np.float32),
                bool(rng.random() < 0.05), False)


def fill_jax(buf, online_n, seed=5):
    rng = np.random.default_rng(seed)
    for _ in range(online_n):
        buf.add_batch(rng.standard_normal((2, 4)).astype(np.float32),
                      rng.uniform(-1, 1, (2, 2)).astype(np.float32),
                      rng.uniform(-4, 0, 2).astype(np.float32),
                      rng.standard_normal((2, 4)).astype(np.float32),
                      rng.random(2) < 0.05, np.zeros(2, bool))


def main():
    old_torch = load_old('sac_chunked/replay.py', 'old_torch_replay')
    old_jax_src_ok = True
    try:
        old_jax = load_old('jax_engine/replay.py', 'old_jax_replay')
    except Exception as e:                      # needs jax installed
        old_jax = None
        old_jax_src_ok = False
        print(f'NOTE: old jax replay not loadable here ({e}); '
              'jax half skipped')
    import sac_chunked.replay as new_torch
    import jax_engine.replay as new_jax

    N_OFF, N_ON, B, SPAN = 1000, 120, 64, 5
    DRAWS = 200
    ds = synthetic(N_OFF)
    ok = True

    for geom, cap_cfg in (('A pod-like (empty online region)', 400),
                          ('B roomy (online region exists)', 5000)):
        capacity = max(cap_cfg, N_OFF + 1)
        print(f'\n== geometry {geom}: capacity_cfg {cap_cfg} -> '
              f'capacity {capacity}, dataset {N_OFF}, online {N_ON} ==')
        for frac in (0.0, 0.5):
            # ---- torch reference replay
            ob = old_torch.ChunkTransitionReplay(4, 2, SPAN,
                                                 capacity=capacity,
                                                 online_frac=frac)
            nb = new_torch.ChunkTransitionReplay(4, 2, SPAN,
                                                 capacity=capacity)
            fill_torch(ob, ds, N_ON)
            fill_torch(nb, ds, N_ON)
            g_old, g_new = (np.random.default_rng(7),
                            np.random.default_rng(7))
            same = all(np.array_equal(ob._starts(B, SPAN, g_old),
                                      nb._starts(B, SPAN, g_new))
                       for _ in range(DRAWS))
            expect_same = (frac == 0.0) or geom.startswith('A')
            ok &= (same == expect_same)
            print(f'  torch _starts, online_frac {frac}: {DRAWS} draws of '
                  f'{B}: {"identical" if same else "DIFFER"} -> '
                  f'{"OK" if same == expect_same else "UNEXPECTED"}'
                  + ('' if same else
                     ' (the removed rule was active here)'))

            # ---- JAX seed-batched replay
            if old_jax is None:
                continue
            off = new_jax.prepare_offline(ds)
            ojb = old_jax.SeedBatchedReplay(off, 2, SPAN,
                                            capacity_cfg=cap_cfg,
                                            online_capacity=N_ON + 8,
                                            chunk_online_frac=0.0)
            njb = new_jax.SeedBatchedReplay(off, 2, SPAN,
                                            capacity_cfg=cap_cfg,
                                            online_capacity=N_ON + 8)
            fill_jax(ojb, N_ON)
            fill_jax(njb, N_ON)
            gs_old = [np.random.default_rng(11), np.random.default_rng(12)]
            gs_new = [np.random.default_rng(11), np.random.default_rng(12)]
            same = all(np.array_equal(
                ojb.starts(B, SPAN, gs_old, online_frac=frac),
                njb.starts(B, SPAN, gs_new)) for _ in range(DRAWS))
            ok &= (same == expect_same)
            print(f'  jax  starts,  online_frac {frac}: {DRAWS} draws of '
                  f'{B} x 2 seeds: {"identical" if same else "DIFFER"} -> '
                  f'{"OK" if same == expect_same else "UNEXPECTED"}'
                  + ('' if same else
                     ' (the removed rule was active here)'))

    print()
    if ok:
        print('UNIFORM-SAMPLING REMOVAL CHECK PASSED: bitwise-identical '
              'draws wherever the online region is empty (the kill-test '
              'geometry) and at online_frac 0.0 everywhere; draws differ '
              'only in the roomy geometry at frac 0.5, where the removed '
              'rule was genuinely active'
              + ('' if old_jax_src_ok else ' (jax half skipped)'))
        return 0
    print('UNIFORM-SAMPLING REMOVAL CHECK FAILED')
    return 1


if __name__ == '__main__':
    sys.exit(main())
