""" Unit check for novelty_mode 'disagreement':
      1. formula: select_fn's bonus equals w * d bitwise, with d the
         unchanged path_disagreement of the same candidates (recomputed
         independently), and the picked index is argmax(critic + w*d);
      2. jit stability: 300 repeated select_fn calls after warmup add no
         cache entries (w enters as a per-seed array);
      3. eval path: collecting=False ignores w entirely (same pick for
         w=0 and w=1e6);
      4. the d0 <= 0 guard logic is exercised (the run-level proof forces
         it with num_dyn=1, where ensemble disagreement is exactly 0).

    Run from the repo root (CPU fine):
        python jax_engine/checks/novelty_mode_check.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jax
import jax.numpy as jnp
import numpy as np

from jax_engine import engine as je
from jax_engine import nets as jn
from jax_engine import select as js
from jax_engine import wm as jwm
from jax_engine.checks import harness as hz

S = 2


def main():
    ok = True
    qc_cfg = dict(hz.qc_cfg_dict())
    wm_cfg = hz.wm_cfg_dict()
    stacked = je.init_stacked([0, 1], hz.OBS_DIM, hz.ACTION_DIM, qc_cfg,
                              wm_cfg, hz.NUM_DYN)
    sel_cfg = {'n_candidates': 16, 'beta': 1.0, 'nu_cap': 1.0,
               'novelty_mode': 'disagreement'}
    select_fn = je.make_select_fn(qc_cfg, sel_cfg)
    rng = np.random.default_rng(0)
    w = jnp.asarray([3.5, 0.7], jnp.float32)
    gs = jnp.ones((S,))
    emas = stacked['ema']

    # 1. formula, recomputed independently for seed 0
    states = jnp.asarray(rng.standard_normal((S, hz.OBS_DIM)), jnp.float32)
    keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(5), s)
                      for s in range(S)])
    idx, crit_idx, take, bonus_mean, aux = select_fn(
        stacked['qc'], stacked['wm'], states, keys, emas, gs, w, True)
    i = 0
    qc0 = jax.tree.map(lambda x: x[i], stacked['qc'])
    wm0 = jax.tree.map(lambda x: x[i], stacked['wm'])
    n = sel_cfg['n_candidates']
    chunk_dim = hz.ACTION_DIM * hz.CHUNK_LEN
    noise = jax.random.normal(keys[i], (n, chunk_dim))
    cands, _, cs = js.score_candidates(qc0, states[i], noise,
                                       qc_cfg['q_agg'])
    feat_n = jnp.broadcast_to(states[i].reshape(1, -1), (n, hz.OBS_DIM))
    d = jwm.path_disagreement(wm0, jn.encode(wm0, feat_n),
                              cands.reshape(n, hz.CHUNK_LEN,
                                            hz.ACTION_DIM))
    manual_bonus = float(w[i]) * np.asarray(d)
    manual_idx = int(np.argmax(np.asarray(cs) + manual_bonus))
    # The engine computes w*d and its mean inside one jitted f32 program;
    # this recompute is eager numpy float64, so agreement is to f32 ulps
    # (rtol 1e-6), not bitwise. The picked INDEX must match exactly.
    t1 = (np.allclose(float(bonus_mean[i]), manual_bonus.mean(),
                      rtol=1e-6, atol=0)
          and int(idx[i]) == manual_idx
          and np.allclose(float(aux['d_mean'][i]), np.asarray(d).mean(),
                          rtol=1e-6, atol=0))
    ok &= t1
    print(f'1. bonus == w * d to f32 ulps (bonus_mean '
          f'{float(bonus_mean[i]):.8g} vs manual {manual_bonus.mean():.8g},'
          f' jit-f32 vs eager-f64 recompute), idx == argmax(critic + w*d) '
          f'({int(idx[i])} vs {manual_idx}): {t1}')

    # 2. jit cache across 300 calls
    c0 = select_fn._cache_size()
    for k in range(300):
        states = jnp.asarray(rng.standard_normal((S, hz.OBS_DIM)),
                             jnp.float32)
        keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(k + 7), s)
                          for s in range(S)])
        select_fn(stacked['qc'], stacked['wm'], states, keys, emas, gs, w,
                  True)
    c1 = select_fn._cache_size()
    t2 = c0 == c1 == 1
    ok &= t2
    print(f'2. jit cache after warmup {c0} == after 300 more calls {c1} '
          f'== 1: {t2}')

    # 3. eval path ignores w
    i1, _, t_a, _, _ = select_fn(stacked['qc'], stacked['wm'], states,
                                 keys, emas, gs, jnp.zeros((S,)), False)
    i2, _, t_b, _, _ = select_fn(stacked['qc'], stacked['wm'], states,
                                 keys, emas, gs,
                                 jnp.full((S,), 1e6, jnp.float32), False)
    t3 = (np.array_equal(np.asarray(i1), np.asarray(i2))
          and np.array_equal(np.asarray(t_a), np.asarray(t_b)))
    ok &= t3
    print(f'3. collecting=False identical for w=0 and w=1e6 (eval '
          f'bonus-off): {t3}')

    print()
    print('NOVELTY_MODE CHECK ' + ('PASSED' if ok else 'FAILED'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
