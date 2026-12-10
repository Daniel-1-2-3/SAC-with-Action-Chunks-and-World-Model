""" E6: an identical sequence of episode returns gives identical bandit arm
    choices -- the reference ChunkSelector's episode bandit vs the port.
    Pass condition (fixed by the brief): every arm choice matches.

    1000 episodes over four return regimes (flat noise, improving, a
    regression, explore-favoring), covering the untried-arm branch, both
    UCB branches and the window roll-over.

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/e6_bandit.py
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from jax_engine.select import EpisodeBandit

N_EPISODES = 1000


def return_sequence(rng):
    """ Per-episode returns as a function of (episode index, arm), so both
        sides see the same value whenever they pick the same arm -- and the
        check breaks loudly at the first divergence. """
    base = np.concatenate([
        rng.normal(-3.0, 0.3, 250),            # flat
        np.linspace(-3.0, -1.0, 250) + rng.normal(0, 0.2, 250),  # improving
        np.linspace(-1.0, -2.5, 250) + rng.normal(0, 0.2, 250),  # regressing
        rng.normal(-2.0, 0.5, 250),            # noisy
    ])
    arm_edge = rng.normal(0.3, 0.05, N_EPISODES)  # explore arm pays off
    return base, arm_edge


def main():
    print('torch cuda available:', torch.cuda.is_available())
    assert not torch.cuda.is_available()
    from wm.chunk_selector import ChunkSelector
    ref = ChunkSelector(None, None, 5, 5, 16, 0.99, 'cpu', bonus_beta=0.0,
                        controller='bandit', bandit_window=40, bandit_c=1.0)
    port = EpisodeBandit(window=40, c=1.0)

    rng = np.random.default_rng(11)
    base, arm_edge = return_sequence(rng)
    mismatches = []
    for i in range(N_EPISODES):
        ref.begin_episode()
        arm_port = port.begin_episode()
        if arm_port != ref.bandit_arm:
            mismatches.append((i, ref.bandit_arm, arm_port))
            # keep both consistent so one divergence is not counted twice
            port.arm = ref.bandit_arm
        r = float(base[i] + arm_edge[i] * ref.bandit_arm)
        ref.report_episode_return(r)
        port.report_episode_return(r)
    arms = [a for a, _ in ref._pulls]
    print(f'\nE6 bandit equivalence over {N_EPISODES} episodes '
          f'(window 40, c 1.0): {N_EPISODES - len(mismatches)}/{N_EPISODES} '
          f'arm choices match')
    print(f'  reference arm distribution: explore '
          f'{np.mean(arms):.3f}, exploit {1 - np.mean(arms):.3f}; '
          f'switches: {int(np.sum(np.abs(np.diff(arms))))}')
    for i, ra, pa in mismatches[:10]:
        print(f'  mismatch at episode {i}: reference {ra}, port {pa}')
    if not mismatches:
        print('E6 PASSED: identical arm choices on the identical return '
              'sequence')
        return 0
    print(f'E6 FAILED: {len(mismatches)} mismatching episodes')
    return 1


if __name__ == '__main__':
    sys.exit(main())
