""" The fast engine's arms: what the loop builds per method. The combined
    arm is critic best-of-N over the one-step actor, batched over seeds;
    the tree arms (fast/tree.py) subclass it.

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


# ---------------------------------------------------------------------------
# the tree arms
# ---------------------------------------------------------------------------

def _masked_corr(a, b, keep):
    a, b = np.asarray(a, np.float64)[keep], np.asarray(b, np.float64)[keep]
    if len(a) < 6 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


@torch.no_grad()
def fast_model_report(model, agent, replay, chunk_len, depth, gamma,
                      generators, num_windows=256):
    """ tdmpc/diagnostics.py model_report per seed: reward correlation,
        latent drift, value correlation against the QC critic, measured on
        replay windows (half reward-biased, half uniform). Returns
        {name: (seeds,) array}, NaN where a seed has fewer than 6 windows
        fully inside one episode. """
    span = chunk_len * depth
    half = max(num_windows // 2, 3)
    w_hit = replay.sample_reward_windows(half, span)
    w_uni = replay.sample_model_windows(half, span, online_frac=0.0)
    if w_uni is None:
        return {}
    w = w_uni if w_hit is None else \
        {k: torch.cat([w_hit[k], w_uni[k]], dim=1) for k in w_uni}
    S, B = w['reward'].shape[:2]
    keep = (w['valid'][:, :, :, 0].min(dim=2).values > 0.5).cpu().numpy()
    obs, next_obs, act = w['obs'], w['next_obs'], w['action']
    real_r = w['reward'][:, :, :, 0].cpu().numpy()
    discounts = gamma ** np.arange(span, dtype=np.float32)
    real_pooled = (real_r * discounts[None, None, :]).sum(axis=2)

    params = model.sliced(None, detach=True)
    z = model.encode(obs[:, :, 0], params=params)
    pred_pooled = torch.zeros(S, B, device=model.device)
    disc = 1.0
    for t in range(span):
        pred_pooled += disc * model.reward_pred(
            z, act[:, :, t], params=params).squeeze(-1)
        z = model.next_all(z, act[:, :, t], params).mean(1)
        disc *= gamma
    pred_pooled = pred_pooled.cpu().numpy()

    z_real_end = model.encode(next_obs[:, :, -1], params=params)
    drift = (z - z_real_end).pow(2).sum(-1).sqrt()
    perm = torch.stack([
        torch.randperm(B, device=model.device, generator=g)
        for g in generators])
    shuffled = torch.gather(
        z_real_end, 1, perm.unsqueeze(-1).expand(-1, -1, z_real_end.shape[-1]))
    spread = (z_real_end - shuffled).pow(2).sum(-1).sqrt().mean(dim=1)

    dis = None
    if model.num_dyn > 1:
        z_dis = model.encode(obs[:, :, 0], params=params)
        pieces = []
        for start in range(0, span, chunk_len):
            z_dis, piece = model.imagine_chunk(
                z_dis, act[:, :, start:start + chunk_len]
                .reshape(S, B, -1, model.action_dim))
            pieces.append(piece)
        dis = torch.stack(pieces, 0).mean(0).cpu().numpy()

    model_v = model.terminal_value(z_real_end).squeeze(-1).cpu().numpy()
    critic_noise = torch.stack([
        torch.randn(B, agent.chunk_dim, device=agent.device, generator=g)
        for g in generators])
    critic_v = agent.chunk_target_values(
        next_obs[:, :, -1], noises=critic_noise).squeeze(-1).cpu().numpy()

    drift_np = drift.cpu().numpy()
    spread_np = spread.cpu().numpy()
    names = ('wm/reward_mae', 'wm/reward_corr', 'wm/reward_pred_std',
             'wm/reward_real_std', 'wm/latent_drift', 'wm/latent_drift_rel',
             'wm/value_critic_corr', 'wm/value_mean', 'wm/windows',
             'wm/unc_err_corr')
    out = {name: np.full(S, np.nan) for name in names}
    for s in range(S):
        k = keep[s]
        if k.sum() < 6:
            continue
        out['wm/reward_mae'][s] = np.abs(pred_pooled[s] - real_pooled[s])[k].mean()
        out['wm/reward_corr'][s] = _masked_corr(pred_pooled[s], real_pooled[s], k)
        out['wm/reward_pred_std'][s] = np.std(pred_pooled[s][k])
        out['wm/reward_real_std'][s] = np.std(real_pooled[s][k])
        out['wm/latent_drift'][s] = drift_np[s][k].mean()
        out['wm/latent_drift_rel'][s] = drift_np[s][k].mean() / (spread_np[s] + 1e-8)
        out['wm/value_critic_corr'][s] = _masked_corr(model_v[s], critic_v[s], k)
        out['wm/value_mean'][s] = model_v[s][k].mean()
        out['wm/windows'][s] = float(k.sum())
        if dis is not None and dis[s][k].std() > 1e-9 \
                and drift_np[s][k].std() > 1e-9:
            out['wm/unc_err_corr'][s] = _masked_corr(dis[s], drift_np[s], k)
    if np.isnan(out['wm/unc_err_corr']).all():
        del out['wm/unc_err_corr']
    return out


class FastTreeExploreArm(FastCombinedArm):
    """ arms/tree_explore.py on the fast stack: combined training plus the
        world-model tree at online collection decisions, every seed in one
        stacked model. """

    name = 'tree_explore'

    def __init__(self, config, obs_dim, action_dim, device, seeds):
        tree = config.tree
        assert tree.num_dyn >= 2 or tree.beta == 0.0, \
            'disagreement needs a dynamics ensemble: set tree.num_dyn >= 2'
        self._model_updates = 0
        self._last_ref_metrics = {}
        self.model_step = None
        super().__init__(config, obs_dim, action_dim, device, seeds)
        self._report_generators = [torch.Generator(device=device)
                                   for _ in self.seeds]
        for generator, seed in zip(self._report_generators, self.seeds):
            generator.manual_seed(int(seed) + 60607)
        if config.general.model_ckpt:
            print(f'Loading latent model checkpoint into every seed: '
                  f'{config.general.model_ckpt}')
            state = torch.load(config.general.model_ckpt, map_location=device)
            for seed_index in range(len(self.seeds)):
                self.model.load_state_dict_all(seed_index, state)
                if 'proposer' in state:
                    self.proposer.load_state_dict(seed_index, state['proposer'])

    def build_selector(self):
        # Runs inside FastCombinedArm.__init__ after build_agent; the model
        # and its companions are built here so the selector holds them.
        from fast.tree import (FastWorldModel, FastProposer, FastVisitMemory,
                               FastTreeSelector)
        from wm.episode_bandit import EpisodeBandit
        config, tree = self.config, self.config.tree
        self.model = FastWorldModel(
            self.seeds, self.obs_dim, self.action_dim, self.device,
            config.tdmpc, self.gamma, num_dyn=tree.num_dyn,
            chunk_len=self.chunk_len)
        self.proposer = FastProposer(
            self.seeds, config.tdmpc.latent_dim,
            self.chunk_len * self.action_dim, self.device,
            hidden=tree.proposer_hidden, lr=tree.proposer_lr)
        self.memory = FastVisitMemory(
            len(self.seeds), self.obs_dim, self.device,
            offline_size=tree.memory_offline, online_size=tree.memory_online,
            k=tree.memory_k)
        self.bandits = [EpisodeBandit(tree.bandit_window, tree.bandit_c)
                        for _ in self.seeds] if tree.bandit else None
        return self._make_selector()

    def _make_selector(self):
        from fast.tree import FastTreeSelector
        return FastTreeSelector(
            self.agent, self.model, self.proposer, self.memory,
            self.chunk.select_n, self.gamma, self.config.tree,
            candidate_source=self.chunk.candidate_source, bandits=self.bandits)

    def attach_replay(self, replay):
        n = self.memory.fill_offline(replay, self.seeds)
        print(f'Visit memory seeded with {n} offline observations per seed')

    def describe(self):
        t = self.config.tree
        return (f'{self.name}: combined best-of-{self.chunk.select_n} + tree '
                f'(beta {t.beta}, depth {t.depth}, beam {t.beam}, '
                f'branch {t.branch}, root_bc {t.root_bc}, '
                f'trust_cap {t.trust_cap}, reach_cap {t.reach_cap}, '
                f'{t.num_dyn} dyn heads, bandit '
                + ('on' if t.bandit else 'off')
                + f', {len(self.seeds)} seeds in one model)')

    def model_update(self, replay, metrics_on):
        from fast.tree import FastModelStep
        t = self.config.tdmpc
        if self.model_step is None:
            self.model_step = FastModelStep(
                self.model, self.proposer, self.agent, replay, t.batch_size,
                t.online_frac, compile_mode=self.config.engine.compile_mode)
        metrics = self.model_step()
        if metrics is None:
            return {}
        self._model_updates += 1
        if self._model_updates % int(self.config.tree.ref_every) == 1:
            ref = self.selector.update_trust_reference(replay, t.online_frac)
            if ref:
                self._last_ref_metrics = ref
        if not metrics_on:
            return {}
        metrics = dict(metrics)
        metrics['visit_memory_size'] = self.memory.sizes().astype(np.float64)
        typical = np.asarray(self.memory.typical_distance, dtype=np.float64)
        if np.isfinite(typical).any():
            metrics['visit_typical_distance'] = typical
        metrics.update(self._last_ref_metrics)
        return metrics

    def report(self, replay):
        t = self.config.tdmpc
        if t.diag_windows <= 0:
            return {}
        return fast_model_report(self.model, self.agent, replay,
                                 self.chunk_len, t.diag_depth, self.gamma,
                                 self._report_generators,
                                 num_windows=t.diag_windows)

    def save(self, out_dir, tag, seed_index):
        torch.save(self.agent.state_dict_all(seed_index),
                   out_dir / f'chunk_{tag}.pt')
        state = self.model.state_dict_all(seed_index)
        state['proposer'] = self.proposer.state_dict(seed_index)
        torch.save(state, out_dir / f'model_{tag}.pt')


class FastTreeSwitchArm(FastTreeExploreArm):
    """ arms/tree_switch.py on the fast stack: the same tree, the amount per
        DECISION from the critic's stuck score. """

    name = 'tree_switch'

    def _make_selector(self):
        from fast.tree import FastTreeSwitchSelector
        return FastTreeSwitchSelector(
            self.agent, self.model, self.proposer, self.memory,
            self.chunk.select_n, self.gamma, self.config.tree,
            candidate_source=self.chunk.candidate_source,
            bandits=self.bandits, switch=self.config.switch)

    def describe(self):
        sw = self.config.switch
        return (f'{super().describe()[:-1]}, switch signal {sw.signal}, '
                f'lookback {sw.lookback_chunks} chunks, '
                f'rank window {sw.rank_window})')
