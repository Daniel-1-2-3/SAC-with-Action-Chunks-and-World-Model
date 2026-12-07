""" The fast engine's arms: what the loop builds per method. The combined
    arm is critic best-of-N over the one-step actor, batched over seeds.

    FastSelector mirrors the old ChunkSelector's observable behaviour per
    seed: the same candidate draw and critic scoring, the same
    score_gap / score_std statistics, and the episode-start value capture
    paired with the realized discounted return. Randomness comes from the
    agent's per-seed generators (a different stream from the old engine's,
    by design). """

import numpy as np
import torch

from fast.agent import FastChunkAgent
from fast.step import FastUpdateStep


class SelectorStatistics:
    """ Per-seed accumulators with the old pop_stats contract: means since
        the last pop, prefixed select/. """

    def __init__(self, num_seeds):
        self.num_seeds = num_seeds
        self._stats = [dict() for _ in range(num_seeds)]

    def accumulate(self, seed_index, key, value):
        total, count = self._stats[seed_index].get(key, (0.0, 0))
        self._stats[seed_index][key] = (total + float(value), count + 1)

    def accumulate_all(self, key, values):
        for seed_index in range(self.num_seeds):
            self.accumulate(seed_index, key, values[seed_index])

    def pop(self, seed_index):
        out = {f'select/{key}': total / count
               for key, (total, count) in self._stats[seed_index].items()
               if count > 0}
        self._stats[seed_index] = {}
        return out


class FastSelector:
    """ Critic best-of-N selection for every seed, with per-seed episode
        bookkeeping. select() takes the deciding seeds' states and returns
        their chunks; seeds not at a chunk boundary are not passed in. """

    def __init__(self, agent, select_n, candidate_source='actor'):
        self.agent = agent
        self.n = int(select_n)
        self.candidate_source = candidate_source
        self.num_seeds = agent.num_seeds
        self.statistics = SelectorStatistics(self.num_seeds)
        self._ep_first_pending = [False] * self.num_seeds
        self._ep_first_vals = [None] * self.num_seeds

    def begin_episode(self, seed_index):
        """ The old begin_episode per seed: arm the episode-start value
            capture. """
        self._ep_first_pending[seed_index] = True
        self._ep_first_vals[seed_index] = None

    def report_episode_discounted(self, seed_index, discounted_return):
        """ The old report_episode_discounted per seed. """
        vals = self._ep_first_vals[seed_index]
        if vals is None:
            return
        self._ep_first_vals[seed_index] = None
        critic_value = vals
        accumulate = self.statistics.accumulate
        accumulate(seed_index, 'critic_value_first', critic_value)
        accumulate(seed_index, 'critic_optimism', critic_value - float(discounted_return))
        accumulate(seed_index, 'realized_disc_return', float(discounted_return))

    @torch.no_grad()
    def select(self, states, seed_indices, eval_mode=False):
        """ states (M, obs_dim) numpy for the deciding seeds seed_indices
            (length M). Returns chunks (M, chunk_len, action_dim) numpy. """
        feat = torch.as_tensor(np.asarray(states, dtype=np.float32),
                               device=self.agent.device)
        cands, qs, critic_score = self.agent.score_candidates(
            feat, self.n, source=self.candidate_source,
            seed_indices=seed_indices)
        pick = torch.argmax(critic_score, dim=1)
        self._after_scoring(feat, cands, qs, critic_score, pick,
                            seed_indices, eval_mode)
        rows = torch.arange(feat.shape[0], device=feat.device)
        chosen = cands[rows, pick]
        return chosen.reshape(len(seed_indices), self.agent.chunk_len,
                              self.agent.action_dim).cpu().numpy()

    def _after_scoring(self, feat, cands, qs, critic_score, pick,
                       seed_indices, eval_mode):
        """ The old selector's per-decision bookkeeping: score_gap and
            score_std accumulation and the value capture. One GPU-to-CPU
            transfer for everything. """
        if eval_mode:
            return
        # One row at a time, each as a (1, n) slice: the batched std/mean
        # kernels round the last bit differently with the row count, and a
        # seed's logged statistics must not depend on how many seeds decide
        # together. A single-row batch executes exactly as before.
        rows = [critic_score[p:p + 1] for p in range(critic_score.shape[0])]
        gap = torch.cat([r.max(dim=1).values - r.mean(dim=1) for r in rows])
        std = torch.cat([r.std(dim=1) for r in rows])
        best = torch.cat([r.max(dim=1).values for r in rows])
        pulled = torch.stack([gap, std, best]).cpu().numpy()
        for position, seed_index in enumerate(seed_indices):
            self.statistics.accumulate(seed_index, 'score_gap', pulled[0, position])
            self.statistics.accumulate(seed_index, 'score_std', pulled[1, position])
            if self._ep_first_pending[seed_index]:
                self._ep_first_pending[seed_index] = False
                self._ep_first_vals[seed_index] = float(pulled[2, position])


class FastCombinedArm:
    """ The combined method on the fast stack. The loop talks to an arm
        through: agent, selector, build_step, model_update, report,
        extra_log, save, describe. """

    name = 'combined'

    def __init__(self, config, obs_dim, action_dim, device, seeds):
        self.config = config
        self.chunk = config.chunk
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        self.seeds = list(seeds)
        self.gamma = self.chunk.gamma
        self.chunk_len = self.chunk.chunk_len
        self.agent = self.build_agent()
        self.selector = self.build_selector()

    def build_agent(self):
        chunk = self.chunk
        return FastChunkAgent(
            self.seeds, repr_dim=self.obs_dim, action_dim=self.action_dim,
            chunk_len=self.chunk_len, device=self.device, lr=chunk.lr,
            hidden_dim=chunk.hidden_dim, num_layers=chunk.num_layers,
            critic_target_tau=chunk.critic_target_tau, ensemble=chunk.ensemble,
            alpha=chunk.alpha, flow_steps=chunk.flow_steps, q_agg=chunk.q_agg)

    def build_selector(self):
        return FastSelector(self.agent, self.chunk.select_n,
                            candidate_source=self.chunk.candidate_source)

    def build_step(self, replay):
        return FastUpdateStep(self.agent, replay, self.chunk.batch_size,
                              self.gamma,
                              compile_mode=self.config.engine.compile_mode)

    def attach_replay(self, replay):
        pass

    def model_update(self, replay, metrics_on):
        return {}

    def report(self, replay):
        return {}

    def extra_log(self, seed_index):
        return self.selector.statistics.pop(seed_index)

    def describe(self):
        n = self.chunk.select_n
        return (f'{self.name}: critic best-of-{n} '
                f'(candidates: {self.chunk.candidate_source}), '
                f'{len(self.seeds)} seeds in one model')

    def save(self, out_dir, tag, seed_index):
        torch.save(self.agent.state_dict_all(seed_index),
                   out_dir / f'chunk_{tag}.pt')
