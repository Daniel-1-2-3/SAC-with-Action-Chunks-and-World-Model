""" Environment worker processes for the fast engine.

    One OGBench environment per worker process, stepped over pipes. Not
    gymnasium's AsyncVectorEnv: its automatic resets change the old loop's
    protocol (the old loop resets manually after a done and controls
    reset(seed=...) itself), and the fast engine needs the same explicit
    control for training and evaluation alike.

    Each environment is built exactly as sac_chunked/experiment.py
    build_env builds the training environment (ogbench.make_env_and_datasets
    with the cached dataset path and render_mode='rgb_array'), and seeded
    the way the old loop seeds it: action_space.seed(seed) once, the first
    online reset(seed=seed), plain resets afterwards. """

import multiprocessing as mp
import os

import numpy as np


def _worker(connection, env_name, worker_index, execution_sigma, noise_seed,
            dataset_folder):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    from helpers.execution_noise import ExecutionNoiseWrapper
    from helpers.ogbench_methods import OGBenchMethods
    import ogbench
    train_path, _ = OGBenchMethods.ensure_datasets(env_name, dataset_folder)
    env, _, _ = ogbench.make_env_and_datasets(
        env_name, dataset_path=train_path, render_mode='rgb_array')
    env = ExecutionNoiseWrapper(env, execution_sigma, noise_seed)
    try:
        connection.send(('ready', (env.observation_space.shape,
                                   env.action_space.shape)))
        while True:
            command, payload = connection.recv()
            if command == 'reset':
                obs, info = env.reset(**payload)
                connection.send(('ok', (np.asarray(obs, dtype=np.float32), {})))
            elif command == 'step':
                obs, reward, terminated, truncated, info = env.step(payload)
                connection.send(('ok', (np.asarray(obs, dtype=np.float32),
                                        float(reward), bool(terminated),
                                        bool(truncated),
                                        bool(info.get('success', False)))))
            elif command == 'seed_action_space':
                env.action_space.seed(payload)
                connection.send(('ok', None))
            elif command == 'sample_action':
                connection.send(('ok', np.asarray(env.action_space.sample(),
                                                  dtype=np.float32)))
            elif command == 'render':
                connection.send(('ok', np.asarray(env.render())))
            elif command == 'close':
                connection.send(('ok', None))
                break
            else:
                connection.send(('error', f'unknown command {command}'))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        env.close()
        connection.close()


class EnvironmentWorkers:
    """ A pool of environment worker processes with batched commands. """

    def __init__(self, env_name, count, execution_sigma, noise_seeds,
                 dataset_folder):
        """ noise_seeds: one dedicated seed per worker for its
            ExecutionNoiseWrapper generator (length count). """
        self.count = int(count)
        context = mp.get_context('spawn')
        self._connections = []
        self._processes = []
        for index in range(self.count):
            parent, child = context.Pipe()
            process = context.Process(target=_worker,
                                      args=(child, env_name, index,
                                            float(execution_sigma),
                                            int(noise_seeds[index]),
                                            dataset_folder),
                                      daemon=True)
            process.start()
            child.close()
            self._connections.append(parent)
            self._processes.append(process)
        shapes = [self._receive(i) for i in range(self.count)]
        self.observation_shape, self.action_shape = shapes[0]

    def _receive(self, index):
        status, payload = self._connections[index].recv()
        if status != 'ok' and status != 'ready':
            raise RuntimeError(f'environment worker {index}: {payload}')
        return payload

    def _send(self, index, command, payload=None):
        self._connections[index].send((command, payload))

    # Batched commands over a subset of workers. `indices` defaults to all.

    def reset(self, indices=None, seeds=None):
        indices = range(self.count) if indices is None else indices
        for position, index in enumerate(indices):
            kwargs = {}
            if seeds is not None and seeds[position] is not None:
                kwargs['seed'] = int(seeds[position])
            self._send(index, 'reset', kwargs)
        return np.stack([self._receive(index)[0] for index in indices])

    def step(self, indices, actions):
        for position, index in enumerate(indices):
            self._send(index, 'step', np.asarray(actions[position],
                                                 dtype=np.float32))
        observations, rewards, terminateds, truncateds, successes = [], [], [], [], []
        for index in indices:
            obs, reward, terminated, truncated, success = self._receive(index)
            observations.append(obs)
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(truncated)
            successes.append(success)
        return (np.stack(observations), np.asarray(rewards, dtype=np.float32),
                np.asarray(terminateds), np.asarray(truncateds),
                np.asarray(successes))

    def seed_action_spaces(self, seeds):
        for index, seed in enumerate(seeds):
            self._send(index, 'seed_action_space', int(seed))
        for index in range(self.count):
            self._receive(index)

    def sample_actions(self, indices):
        for index in indices:
            self._send(index, 'sample_action')
        return np.stack([self._receive(index) for index in indices])

    def render(self, index):
        self._send(index, 'render')
        return self._receive(index)

    def close(self):
        for index in range(self.count):
            try:
                self._send(index, 'close')
                self._receive(index)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self._processes:
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
