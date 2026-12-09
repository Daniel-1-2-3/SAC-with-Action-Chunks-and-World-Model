""" Execution noise: the motors add Gaussian noise to every action they
    execute. The agent (and everything that records actions) only ever sees
    the commanded action, so from its point of view the dynamics are random.

    The wrapper owns its own numpy Generator, seeded from a dedicated seed
    (run seed + noise.seed_offset, plus a per-environment term where several
    environments exist). It never touches the agent's, the replay's or the
    environment's random streams. At execution_sigma 0.0 step() is an exact
    pass-through: the commanded action reaches the environment untouched and
    no random numbers are drawn. """

import gymnasium
import numpy as np


class ExecutionNoiseWrapper(gymnasium.Wrapper):

    def __init__(self, env, execution_sigma, noise_seed):
        super().__init__(env)
        self.execution_sigma = float(execution_sigma)
        self.noise_generator = np.random.default_rng(int(noise_seed))

    def step(self, action):
        executed = action
        if self.execution_sigma > 0.0:
            commanded = np.asarray(action, dtype=np.float64)
            noise = self.noise_generator.normal(
                0.0, self.execution_sigma, size=commanded.shape)
            executed = np.clip(commanded + noise,
                               self.env.action_space.low,
                               self.env.action_space.high)
            executed = executed.astype(np.asarray(action).dtype, copy=False)
        observation, reward, terminated, truncated, info = \
            self.env.step(executed)
        info['executed_action'] = np.array(executed, copy=True)
        return observation, reward, terminated, truncated, info
