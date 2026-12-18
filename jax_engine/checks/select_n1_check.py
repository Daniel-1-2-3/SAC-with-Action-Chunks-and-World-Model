""" Q4 (hard2 brief): with --chunk.select_n=1 the executed chunk must BE a
    single one-step-actor sample -- best-of-1 selection degenerates to the
    plain QC-FQL policy. Two comparisons, on REAL trained parameters
    (an engine_offline.ckpt) and the engine's real key schedule:

      1. the engine's select_fn (n_candidates=1, the jitted/vmapped
         decision used in collection and eval) vs
      2. a reference computed outside that jit: noise = normal(key,
         (1, chunk_dim)); chunk = clip(onestep_actor(obs, noise)).

    Bar: BITWISE equality of the executed chunk (same ops, same inputs,
    same dtype). If XLA fusion ever breaks exact equality this check
    prints the max ulp difference instead of silently loosening the bar.

    Usage:
        python -m jax_engine.checks.select_n1_check <engine_offline.ckpt> \
            <dataset.npz> [n_states]
"""

import sys

import numpy as np

import jax
import jax.numpy as jnp

from jax_engine import engine as je
from jax_engine import nets as jn
from jax_engine import run as jrun


def main(ckpt_path, npz_path, n_states=64):
    stacked, extra = je.load_checkpoint(ckpt_path)
    S = len(extra['seeds'])
    data = np.load(npz_path)
    obs = np.asarray(data['observations'][:int(n_states)], np.float32)
    obs_dim = obs.shape[1]
    # chunk_dim from the checkpoint itself: the one-step flow's final
    # linear layer outputs the flat chunk.
    chunk_dim = np.asarray(
        stacked['qc']['actor_onestep_flow']['lin'][-1]['w']).shape[-1]
    qc_cfg = {'q_agg': 'mean', 'action_dim': 1, 'chunk_len': chunk_dim,
              'flow_steps': 10}
    sel_cfg = {'n_candidates': 1, 'beta': 0.0, 'nu_cap': 1.0,
               'novelty_mode': 'disagreement'}
    select_fn = je.make_select_fn(qc_cfg, sel_cfg)

    max_ulp = 0
    checked = 0
    for t, state in enumerate(obs):
        keys = jnp.stack([jrun.collect_decision_key(int(s), t)
                          for s in extra['seeds']])
        states = jnp.broadcast_to(jnp.asarray(state), (S, obs_dim))
        idx, crit_idx, take, bonus, _ = select_fn(
            stacked['qc'], stacked['wm'], states, keys,
            stacked['ema'], jnp.ones((S,)), jnp.zeros((S,)), True)
        assert int(np.asarray(idx).max()) == 0 == int(
            np.asarray(crit_idx).max()), 'n=1 must always pick index 0'
        assert float(np.asarray(bonus).max()) == 0.0

        for i in range(S):
            noise = jax.random.normal(keys[i], (1, chunk_dim))
            ref = jnp.clip(jn.actor_vf_apply(
                jax.tree.map(lambda x: x[i],
                             stacked['qc']['actor_onestep_flow']),
                states[i].reshape(1, -1), noise), -1.0, 1.0)[0]
            got = np.asarray(take)[i]
            ref = np.asarray(ref)
            if not np.array_equal(got, ref):
                ulp = np.abs(got.view(np.int32).astype(np.int64)
                             - ref.view(np.int32).astype(np.int64)).max()
                max_ulp = max(max_ulp, int(ulp))
            checked += 1

    if max_ulp == 0:
        print(f'Q4 PASS: select_n=1 executed chunk is BITWISE equal to the '
              f'single one-step actor sample over {checked} '
              f'(state, seed) decisions')
        return 0
    print(f'Q4 FAIL: max ulp difference {max_ulp} over {checked} decisions')
    return 1


if __name__ == '__main__':
    a = sys.argv[1:]
    sys.exit(main(a[0], a[1], *( [int(a[2])] if len(a) > 2 else [] )))
