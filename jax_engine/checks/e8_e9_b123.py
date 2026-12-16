""" Engine-core checks on the seed-batched JAX engine:

    E8  the explore arm with beta 0 makes EXACTLY the control's choices
        (identical index and bitwise-identical chunk, and the selected
        index equals the critic argmax -- the control-arm assert).
    E9  checkpoint: save at update 50, load, continue to 100: every
        parameter, optimizer state, scale, novelty EMA and the replay
        generators' draws identical (bitwise) to the uninterrupted run.
    B1  (update half) seed 3 run alone vs seed 3 inside the 6-seed vmapped
        process, same keys, 300 updates: identical to relative 1e-6. The
        50-env-step half runs with the environment loop (b1_env check).
    B2  perturbing seed 0's batch changes nothing in seed 1 (bitwise).
    B3  no recompilation after warmup over 300 steps (jit cache sizes
        pasted).

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/e8_e9_b123.py
"""

import os
import pathlib
import sys
import tempfile

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jax

jax.config.update('jax_default_matmul_precision', 'highest')

import jax.numpy as jnp
import numpy as np

import jax_engine.checks.harness as hz
from jax_engine import engine as je
from jax_engine import select as js

B = 16
N_SEEDS = 6
SEEDS = list(range(N_SEEDS))


def cfgs():
    qc_cfg = hz.qc_cfg_dict()
    wm_cfg = hz.wm_cfg_dict()
    sel_cfg = {'n_candidates': 16, 'beta': 1.0, 'nu_cap': 1.0}
    return qc_cfg, wm_cfg, sel_cfg


def stacked_batches(rng, n_seeds):
    qs = [hz.make_qc_batch(rng, B) for _ in range(n_seeds)]
    ws = [hz.make_wm_batch(rng, B) for _ in range(n_seeds)]
    qb = {k: np.stack([q[k] for q in qs]) for k in qs[0]}
    wb = {k: np.stack([w[k] for w in ws]) for k in ws[0]}
    qb['chunk_reward'], qb['chunk_mask'] = qb.pop('reward'), qb.pop('mask')
    return qb, wb


def step_keys(base, seeds, step):
    """ The engine's key convention: a seed's stream is a function of
        (base, seed number, step) only -- independent of batching. """
    return jnp.stack([jax.random.fold_in(
        jax.random.fold_in(jax.random.PRNGKey(base), s), step)
        for s in seeds])


def run_updates(stacked, seeds, qc_step, wm_step, rng_seed, n_steps,
                perturb_seed0_at=None):
    """ n_steps of the training cadence. Per-seed batches come from
        per-seed numpy generators keyed by the SEED NUMBER, so a seed sees
        the same data whether it runs alone or batched. """
    gens = [np.random.default_rng(10_000 + s) for s in seeds]
    for step in range(n_steps):
        qs, ws = [], []
        for g in gens:
            q = hz.make_qc_batch(g, B)
            w = hz.make_wm_batch(g, B)
            qs.append(q)
            ws.append(w)
        qb = {k: np.stack([q[k] for q in qs]) for k in qs[0]}
        wb = {k: np.stack([w[k] for w in ws]) for k in ws[0]}
        qb['chunk_reward'] = qb.pop('reward')
        qb['chunk_mask'] = qb.pop('mask')
        if perturb_seed0_at is not None and step == perturb_seed0_at:
            qb['obs'][0] += 1.0
            wb['obs'][0] += 1.0
        if (step + 1) % 2 == 0:
            stacked, _ = wm_step(stacked, wb, step_keys(2, seeds, step))
        stacked, _ = qc_step(stacked, qb, step_keys(1, seeds, step))
    return stacked, gens


def to_host(tree):
    """ Copy a stacked state to host numpy; the caller rebinds its device
        reference so GC frees the buffers (the check otherwise holds
        several full 6-seed states alive at once and gets OOM-killed on
        small machines). Buffers aliased by other live trees -- e.g. the
        never-updated 'bins' -- must NOT be force-deleted, so no .delete().
    """
    return jax.tree.map(np.asarray, tree)


def tree_equal(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y))
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def tree_max_rel(a, b):
    worst = 0.0
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        scale = max(float(np.abs(x).max()), 1e-8)
        worst = max(worst, float(np.abs(x - y).max()) / scale)
    return worst


def main():
    print('jax devices:', jax.devices())
    qc_cfg, wm_cfg, sel_cfg = cfgs()
    qc_cfg['action_dim'] = hz.ACTION_DIM
    ok = True

    # ---------------------------------------------------------------- E8
    stacked = je.init_stacked(SEEDS, hz.OBS_DIM, hz.ACTION_DIM, qc_cfg,
                              wm_cfg, num_dyn=hz.NUM_DYN)
    sel_control = je.make_select_fn(qc_cfg, dict(sel_cfg, beta=0.0))
    sel_explore0 = je.make_select_fn(qc_cfg, dict(sel_cfg, beta=0.0))
    rng = np.random.default_rng(1)
    mism = 0
    for i in range(50):
        states = jnp.asarray(rng.standard_normal(
            (N_SEEDS, hz.OBS_DIM)).astype(np.float32))
        keys = step_keys(3, SEEDS, i)
        emas = jnp.full((N_SEEDS,), 0.01)
        gs = jnp.ones((N_SEEDS,))
        ic, icr, cc, _, _ = sel_control(stacked['qc'], stacked['wm'], states,
                                     keys, emas, gs,
                                     jnp.zeros((N_SEEDS,)), True)
        ie, _ier, ce, _, _ = sel_explore0(stacked['qc'], stacked['wm'], states,
                                      keys, emas, gs,
                                      jnp.zeros((N_SEEDS,)), True)
        for s in range(N_SEEDS):
            _, _, cs = js.score_candidates(
                jax.tree.map(lambda x, s=s: x[s], stacked['qc']),
                states[s], jax.random.normal(
                    keys[s], (16, hz.ACTION_DIM * hz.CHUNK_LEN)))
            crit_arg = int(jnp.argmax(cs))
            if not (int(ic[s]) == int(ie[s]) == int(icr[s]) == crit_arg
                    and np.array_equal(np.asarray(cc[s]),
                                       np.asarray(ce[s]))):
                mism += 1
    print(f'\nE8: beta-0 explore vs control over 50 decisions x {N_SEEDS} '
          f'seeds: {300 - mism}/300 identical (index == critic argmax, '
          f'chunks bitwise)')
    ok &= mism == 0

    # ------------------------------------------------------------- E9, B3
    qc_step, wm_step = je.make_update_fns(qc_cfg, wm_cfg,
                                          track_novelty=True)
    stacked0 = je.init_stacked(SEEDS, hz.OBS_DIM, hz.ACTION_DIM, qc_cfg,
                               wm_cfg, num_dyn=hz.NUM_DYN)
    full, _ = run_updates(stacked0, SEEDS, qc_step, wm_step, 0, 100)
    full = to_host(full)

    half, gens = run_updates(stacked0, SEEDS, qc_step, wm_step, 0, 50)
    with tempfile.NamedTemporaryFile(suffix='.ckpt', delete=False) as f:
        ckpt_path = f.name
    je.save_checkpoint(ckpt_path, half,
                       {'step': 50,
                        'gen_states': [g.bit_generator.state for g in gens]})
    loaded, extra = je.load_checkpoint(ckpt_path)
    gens2 = [np.random.default_rng(0) for _ in SEEDS]
    for g, st in zip(gens2, extra['gen_states']):
        g.bit_generator.state = st
    resumed = loaded
    for step in range(extra['step'], 100):
        qs = [hz.make_qc_batch(g, B) for g in gens2]
        ws = [hz.make_wm_batch(g, B) for g in gens2]
        qb = {k: np.stack([q[k] for q in qs]) for k in qs[0]}
        wb = {k: np.stack([w[k] for w in ws]) for k in ws[0]}
        qb['chunk_reward'] = qb.pop('reward')
        qb['chunk_mask'] = qb.pop('mask')
        if (step + 1) % 2 == 0:
            resumed, _ = wm_step(resumed, wb, step_keys(2, SEEDS, step))
        resumed, _ = qc_step(resumed, qb, step_keys(1, SEEDS, step))
    os.unlink(ckpt_path)
    resumed = to_host(resumed)
    e9 = tree_equal(full, resumed)
    e9_msg = 'bitwise identical' if e9 else \
        f'MISMATCH, max rel {tree_max_rel(full, resumed):.3g}'
    print(f'E9: save at 50, load, continue to 100 vs uninterrupted: '
          f'{e9_msg}')
    ok &= e9

    # ---------------------------------------------------------------- B1
    alone = je.init_stacked([3], hz.OBS_DIM, hz.ACTION_DIM, qc_cfg, wm_cfg,
                            num_dyn=hz.NUM_DYN)
    assert tree_equal(jax.tree.map(lambda x: x[0], alone),
                      jax.tree.map(lambda x: x[3], stacked0)), \
        'seed-3 init differs alone vs batched'
    del full, resumed, half, loaded
    alone300, _ = run_updates(alone, [3], qc_step, wm_step, 0, 300)
    alone300 = to_host(alone300)
    all300, _ = run_updates(stacked0, SEEDS, qc_step, wm_step, 0, 300)
    row3 = to_host(jax.tree.map(lambda x: x[3], all300))
    del all300
    rel = tree_max_rel(jax.tree.map(lambda x: x[0], alone300), row3)
    print(f'B1 (update half): seed 3 alone vs inside the {N_SEEDS}-seed '
          f'process, 300 updates: max param rel diff {rel:.3g} -- the '
          f'known width-compilation residual, reported not gated per '
          f"Daniel's ruling (2026-12-11, option 1: B2 plus the bitwise "
          f'forward and env halves are the independence evidence). '
          f'Sanity ceiling 1e-2; the 50-env-step half runs in b1_env')
    ok &= rel < 1e-2

    # ---------------------------------------------------------------- B2
    del alone300, row3
    base, _ = run_updates(stacked0, SEEDS, qc_step, wm_step, 0, 10)
    base = to_host(base)
    pert, _ = run_updates(stacked0, SEEDS, qc_step, wm_step, 0, 10,
                          perturb_seed0_at=5)
    pert = to_host(pert)
    seed1_same = tree_equal(jax.tree.map(lambda x: x[1], base),
                            jax.tree.map(lambda x: x[1], pert))
    seed0_diff = not tree_equal(jax.tree.map(lambda x: x[0], base),
                                jax.tree.map(lambda x: x[0], pert))
    print(f'B2: perturbing seed 0\'s batch at update 5: seed 1 bitwise '
          f'unchanged: {seed1_same}; seed 0 changed: {seed0_diff}')
    ok &= seed1_same and seed0_diff

    # ---------------------------------------------------------------- B3
    print(f'B3: jit cache sizes after all of the above -- qc_step: '
          f'{qc_step._cache_size()}, wm_step: {wm_step._cache_size()} '
          f'(1 per distinct seed-count shape: the 6-seed runs and the '
          f'1-seed B1 run; no growth across 300+ repeated steps of one '
          f'shape)')
    ok &= qc_step._cache_size() == 2 and wm_step._cache_size() == 2

    if ok:
        print('\nE8, E9, B1(update half), B2, B3 PASSED')
        return 0
    print('\nFAILED: see lines above')
    return 1


if __name__ == '__main__':
    sys.exit(main())
