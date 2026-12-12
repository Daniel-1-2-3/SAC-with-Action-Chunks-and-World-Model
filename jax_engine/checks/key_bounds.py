""" Key-derivation bounds at the LARGEST values the kill test reaches:
    1M offline + 500k online steps (log steps to 1.5M), 6 seeds, 50 eval
    episodes of up to 1000 steps (<= 200 decisions each, 400 asserted for
    headroom), one collection decision per online step. Every derivation is
    the REAL function from jax_engine.run; the test asserts no overflow,
    uint32 keys out, that the old (overflowing) eval formula is indeed out
    of uint32 range at these values, and that the guard raises loudly past
    2**32.

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/key_bounds.py
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jax.numpy as jnp

from jax_engine.run import (
    _UINT32_MAX,
    collect_decision_key,
    eval_decision_key,
    train_step_key,
)

SEEDS = (0, 1, 2, 3, 4, 5)
OFFLINE_STEPS = 1_000_000
ONLINE_STEPS = 500_000
ONLINE_PHASE = 50_000_000          # run.py's online phase_key
MAX_LOG_STEP = OFFLINE_STEPS + ONLINE_STEPS
EVAL_EPISODES = 50
MAX_DECISIONS_PER_EPISODE = 400    # 1000-step episodes / chunk_len 5 = 200


def check(key):
    assert key.dtype == jnp.uint32, key.dtype
    return 1


def main():
    n = 0
    for s in SEEDS:
        for base in (1, 2):
            for step in (1, OFFLINE_STEPS,
                         ONLINE_PHASE + 1, ONLINE_PHASE + ONLINE_STEPS):
                n += check(train_step_key(base, s, step))
        for d in (0, 1, ONLINE_STEPS - 1, ONLINE_STEPS):
            n += check(collect_decision_key(s, d))
        for step in (100_000, 429_497, 500_000, MAX_LOG_STEP):
            for ep in (0, EVAL_EPISODES - 1):
                for dc in (0, MAX_DECISIONS_PER_EPISODE):
                    n += check(eval_decision_key(s, step, ep, dc))
    print(f'{n} keys derived at the kill-test extremes, all uint32, '
          f'no overflow')

    # The 2026-12-12 crash, as a regression statement: the OLD composite
    # eval index exceeds uint32 exactly where the pod died.
    old = 7_000_000 + 500_000 * 10_000
    assert old > _UINT32_MAX, old
    print(f'old composite eval index at step 500k: {old:,} > 2**32-1 = '
          f'{_UINT32_MAX:,} (the crash); new scheme folds components '
          f'separately')

    try:
        train_step_key(0, 0, 2**32)
    except ValueError as e:
        print(f'guard raises past 2**32 as intended: {e}')
    else:
        print('GUARD DID NOT RAISE')
        return 1
    print('KEY BOUNDS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
