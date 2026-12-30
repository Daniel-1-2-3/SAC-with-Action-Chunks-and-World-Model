""" OGBench environments, one process each, stepped in parallel. """

import multiprocessing as mp
import os

import numpy as np


def _worker(conn, env_name, seed, goals):
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import ogbench
    env = ogbench.make_env_and_datasets(
        env_name, env_only=True, **({'use_oracle_rep': True} if goals else {}))
    env.action_space.seed(seed)
    u = env.unwrapped
    rep = ((getattr(u, 'compute_oracle_observation', None) or
            u.get_oracle_rep) if goals else lambda: None)
    goal = None
    if goals:
        goal = np.asarray(env.reset()[1]['goal'], np.float32)
    conn.send((env.observation_space.shape[0], env.action_space.shape[0],
               goal))
    while True:
        cmd, arg = conn.recv()
        if cmd == 'reset':
            obs, _ = env.reset(seed=arg) if arg is not None else env.reset()
            conn.send((np.asarray(obs, np.float32), rep()))
        elif cmd == 'step':
            obs, reward, term, trunc, info = env.step(arg)
            conn.send((np.asarray(obs, np.float32), float(reward), bool(term),
                       bool(trunc), bool(info.get('success', False)), rep()))
        else:
            env.close()
            return


class ParallelEnvs:
    """ One environment per seed. obs_dim, action_dim, and the task's goal in
        the benchmark's goal format (None unless goals). """

    def __init__(self, env_name, seeds, goals=False):
        ctx = mp.get_context('spawn')
        self.conns, self.procs = [], []
        for s in seeds:
            here, there = ctx.Pipe()
            p = ctx.Process(target=_worker, daemon=True,
                            args=(there, env_name, int(s), goals))
            p.start()
            self.conns.append(here)
            self.procs.append(p)
        first = [c.recv() for c in self.conns][0]
        self.obs_dim, self.action_dim, self.goal = first

    def reset(self, idxs=None, seeds=None):
        """ -> {i: (obs, rep)} for the environments idxs (default all). """
        idxs = range(len(self.conns)) if idxs is None else idxs
        for j, i in enumerate(idxs):
            self.conns[i].send(
                ('reset', None if seeds is None else int(seeds[j])))
        return {i: self.conns[i].recv() for i in idxs}

    def step(self, actions, alive=None):
        """ -> per environment (obs, reward, terminated, truncated, success,
            rep), None for those not alive. """
        live = [i for i in range(len(self.conns)) if alive is None or alive[i]]
        for i in live:
            self.conns[i].send(('step', np.asarray(actions[i], np.float32)))
        out = [None] * len(self.conns)
        for i in live:
            out[i] = self.conns[i].recv()
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(('close', None))
            except OSError:
                pass
        for p in self.procs:
            p.join(timeout=10)
