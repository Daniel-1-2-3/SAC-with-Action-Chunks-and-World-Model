""" The long-lookahead novelty critic (jax_engine/novelty.py) against a
    problem with a known answer: a ring of 12 states where each chunk moves
    one state on and the disagreement of every state is a fixed table. The
    learned F must match the exact discounted sum of FUTURE disagreements
    for both launch horizons, and must exclude the current chunk's own.

    Usage: python -m jax_engine.checks.novelty_critic_check """

import sys

import jax
import jax.numpy as jnp
import numpy as np

from jax_engine import novelty as jnov

N, H, A = 12, 5, 5


def main():
    cfg = {'chunk_len': H, 'action_dim': A, 'hidden_dim': 64,
           'num_layers': 2, 'ensemble': 2, 'lr': 1e-3,
           'critic_target_tau': 0.05}
    table = np.zeros(N, np.float32)
    table[[3, 4]] = 6.0, 2.0
    d0 = 0.5
    eye = np.eye(N, dtype=np.float32)
    real = jnov.disagreement
    jnov.disagreement = lambda wm, obs, chunk, c: obs @ jnp.asarray(table)
    ok = True
    for horizon in (50, 200):
        g = 1.0 - H / horizon
        exact = np.array([sum(g ** k * table[(s + k) % N] / d0
                              for k in range(1, 4000)) for s in range(N)])
        nov = jnov.init(jax.random.PRNGKey(0), N, cfg)
        step = jax.jit(lambda n, b, nc: jnov.update(n, None, b, nc, d0, g,
                                                    cfg)[0])
        r = np.random.default_rng(0)
        for _ in range(30000 if horizon == 200 else 10000):
            s = r.integers(0, N, 64)
            c = r.uniform(-1, 1, (64, H * A)).astype(np.float32)
            valid = (r.random((64, 1)) > 0.1).astype(np.float32)
            nxt = np.where(valid > 0, eye[(s + 1) % N], 9.0)
            nov = step(nov, {'obs': eye[s], 'chunk': c, 'valid': valid,
                             'next_obs': nxt.astype(np.float32)},
                       r.uniform(-1, 1, (64, H * A)).astype(np.float32))
        c = r.uniform(-1, 1, (N, H * A)).astype(np.float32)
        got = np.asarray(jnov.future(nov['critic'], eye, c))
        err = np.abs(got - exact).max() / exact.mean()
        corr = np.corrcoef(got, exact)[0, 1]
        good = err < 0.05 and corr > 0.99
        ok &= good
        print(f'horizon {horizon}: worst error {100 * err:.2f}% of the mean, '
              f'state ordering correlation {corr:.4f} '
              f'{"PASS" if good else "FAIL"}')
    jnov.disagreement = real
    print('NOVELTY CRITIC CHECK', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
