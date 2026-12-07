""" AQC (Gireesh, Ju and Wang 2026, "Adaptive Q-Chunking for
    Offline-to-Online Reinforcement Learning", arXiv 2605.05544),
    implemented faithfully on the restored QC port's components.

    AQC trains, for a long horizon h and a scale set K (h in K):
      behaviour policy   QC's flow policy over full h-step chunks (eq. 5),
                         the restored port's bc_flow_loss arithmetic.
      long critic Q^h    QC's critic over full h-step chunks, trained with
                         QC's EMAQ h-step TD loss (eq. 12) -- the argmax
                         over num_samples behaviour samples at s_{t+h} is
                         taken under the ONLINE critic and evaluated on the
                         TARGET critic, exactly as QC's code does
                         (aqc.target_argmax exposes the paper's literal
                         reading, a max over the target critic, as
                         'target').
      long value V^h     expectile regression on the TARGET long critic at
                         the dataset chunk (eq. 13). With expectile 0.9,
                         positive residuals weigh 9x, so V^h settles ABOVE
                         the mean: an upper envelope.
      partial critic Q^k one per k in K below h, input (state, first k
                         actions), trained on the k-step TD target with
                         discount^k and the termination mask at k,
                         bootstrapping into the TARGET V^h at the state
                         after k steps (eq. 14). No max over candidates.
      per-scale value V^k expectile regression on the TARGET partial critic
                         (eq. 15). No target copies of V^k exist: nothing
                         bootstraps from them.

    Selection (eq. 10 and 16): draw num_samples chunks from the behaviour
    flow, score each candidate at each scale k as
    (Q^k(state, first k actions) averaged over heads - V^k(state)) divided
    by discount^k, z-score the scores within each scale (population
    standard deviation, epsilon added after the square root), and take the
    argmax over all (scale, candidate) pairs. Ties break by scale in the
    order K is listed, then by candidate index (numpy argmax returns the
    first maximum). The chosen candidate's first k* actions are executed,
    then the policy decides again (AQCStepController).

    Randomness: everything random in AQC -- candidate noise, the TD
    target's candidate noise, the flow-matching loss's noise and times, and
    the replay start indices -- is drawn from the agent's OWN generators
    (self.generator, self.numpy_generator), seeded from --seed. Evaluation
    draws from self.evaluation_generator, re-seeded per evaluation, so an
    evaluation never advances a training stream. The world-model extension
    owns separate generators entirely; with its triggers disabled, AQC's
    training is bit-identical with and without it (check W1).

    All targets use target networks with no gradient through them. Reward
    sums, termination masks and episode-boundary validity follow
    sac_chunked/chunk_utils.py pool_chunk_np at the needed prefix length
    (prefix_pool below; checked against it and a slow loop by T2). """

import numpy as np
import torch
from torch import nn

from sac_chunked.sac_chunk_agent import ActorVectorField, ChunkCritic, build_mlp


def expectile_weight(residual, expectile):
    """ |expectile - 1[residual < 0]|: residual >= 0 weighs expectile,
        residual < 0 weighs (1 - expectile). The asymmetric square
        f(u) = expectile_weight(u) * u^2 is the paper's eq. 4. """
    return torch.where(residual < 0,
                       torch.full_like(residual, 1.0 - float(expectile)),
                       torch.full_like(residual, float(expectile)))


def prefix_pool(rewards, masks, step_valid, gamma, prefix_length):
    """ pool_chunk_np's outputs at a PREFIX of the window, in torch.

        rewards, masks, step_valid: (batch, horizon). Returns
        (pooled_reward, mask_at_k, valid_at_k), each (batch, 1), where
          pooled_reward = sum_{j<k} gamma^j * rewards[j]
          mask_at_k     = min over the first k bootstrap masks
          valid_at_k    = 1 if the window had not terminated before step k,
                          which is exactly step_valid at position k-1.
        Checked against pool_chunk_np and a slow loop by T2. """
    k = int(prefix_length)
    discounts = gamma ** torch.arange(k, device=rewards.device,
                                      dtype=rewards.dtype)
    pooled = (rewards[:, :k] * discounts).sum(dim=1, keepdim=True)
    mask_at_k = masks[:, :k].min(dim=1, keepdim=True).values
    valid_at_k = step_valid[:, k - 1:k]
    return pooled, mask_at_k, valid_at_k


def uncompiled_module(net):
    """ torch.compile wraps a module and prefixes its state_dict keys with
        "_orig_mod."; checkpoints read and write the wrapped module so a
        checkpoint from a compiled agent loads into an uncompiled one and
        the reverse (wm/chunk_proposer.py keeps _raw_net for the same
        reason). """
    return getattr(net, '_orig_mod', net)


def without_compile_prefix(state):
    """ Checkpoints written before uncompiled_module carry "_orig_mod."
        on every key when the net was compiled. """
    prefix = '_orig_mod.'
    return {(key[len(prefix):] if key.startswith(prefix) else key): value
            for key, value in state.items()}


class StateValue(nn.Module):
    """ V(state) -> (batch, 1): one head, the same MLP family as the critic
        (Xavier-uniform init, zero bias, layer norm), per the paper's
        Table 4 architecture. """

    def __init__(self, repr_dim, hidden_dim, num_layers, layer_norm=True):
        super().__init__()
        self.mlp = build_mlp(repr_dim, hidden_dim, num_layers, 1, layer_norm)

    def forward(self, feat):
        return self.mlp(feat)


class AQCAgent:
    """ Networks, losses, update and selection. The variable-length
        execution loop lives in AQCStepController below. """

    def __init__(self, repr_dim, action_dim, horizon, scales, expectile,
                 device, lr, hidden_dim, num_layers, critic_target_tau,
                 ensemble, num_samples, flow_steps, q_agg, optimizer,
                 weight_decay, target_argmax, score_normalization,
                 score_epsilon, seed, compile_nets=False):
        scales = [int(k) for k in scales]
        assert len(scales) >= 1 and len(set(scales)) == len(scales), scales
        assert int(horizon) in scales, \
            f'the long horizon {horizon} must be in the scale set {scales}'
        assert all(1 <= k <= int(horizon) for k in scales), scales
        assert target_argmax in ('online', 'target'), target_argmax
        assert score_normalization in ('standardize', 'none'), \
            score_normalization
        assert q_agg in ('mean', 'min'), q_agg
        assert optimizer in ('adam', 'adamw'), optimizer

        self.device = device
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.chunk_len = self.horizon   # the loop's name for it
        self.chunk_dim = self.action_dim * self.horizon
        self.scales = scales            # K, in its listed order (tie order)
        self.partial_scales = [k for k in scales if k != self.horizon]
        self.expectile = float(expectile)
        self.critic_target_tau = float(critic_target_tau)
        self.num_samples = int(num_samples)
        self.flow_steps = int(flow_steps)
        self.q_agg = q_agg
        self.target_argmax = target_argmax
        self.score_normalization = score_normalization
        self.score_epsilon = float(score_epsilon)
        self.gamma = None   # set by the arm (chunk.gamma); needed for scores

        # --- networks (construction order is fixed: it draws the global
        # RNG, and both training files must build identical weights)
        self.actor_bc_flow = ActorVectorField(
            repr_dim, self.chunk_dim, hidden_dim, num_layers,
            layer_norm=False, with_time=True).to(device)
        self.long_critic = ChunkCritic(
            repr_dim, self.chunk_dim, hidden_dim, num_layers, ensemble,
            layer_norm=True).to(device)
        self.long_critic_target = ChunkCritic(
            repr_dim, self.chunk_dim, hidden_dim, num_layers, ensemble,
            layer_norm=True).to(device)
        self.long_critic_target.load_state_dict(self.long_critic.state_dict())
        self.long_value = StateValue(repr_dim, hidden_dim, num_layers).to(device)
        self.long_value_target = StateValue(repr_dim, hidden_dim, num_layers).to(device)
        self.long_value_target.load_state_dict(self.long_value.state_dict())
        self.partial_critics = nn.ModuleDict()
        self.partial_critic_targets = nn.ModuleDict()
        self.partial_values = nn.ModuleDict()
        for k in self.partial_scales:
            critic = ChunkCritic(repr_dim, self.action_dim * k, hidden_dim,
                                 num_layers, ensemble, layer_norm=True).to(device)
            target = ChunkCritic(repr_dim, self.action_dim * k, hidden_dim,
                                 num_layers, ensemble, layer_norm=True).to(device)
            target.load_state_dict(critic.state_dict())
            self.partial_critics[str(k)] = critic
            self.partial_critic_targets[str(k)] = target
            self.partial_values[str(k)] = StateValue(
                repr_dim, hidden_dim, num_layers).to(device)

        # --- one optimizer per network (brief Part 4.3). AdamW's decay is
        # applied to EVERY parameter, matching optax.adamw's default (the
        # paper's Table 4 says AdamW without a decay value; torch's own
        # default of 1e-2 would be a silent 100x difference, so the value
        # is always passed explicitly).
        def build_optimizer(params):
            if optimizer == 'adamw':
                return torch.optim.AdamW(params, lr=lr,
                                         weight_decay=float(weight_decay))
            return torch.optim.Adam(params, lr=lr)

        self.actor_opt = build_optimizer(self.actor_bc_flow.parameters())
        self.long_critic_opt = build_optimizer(self.long_critic.parameters())
        self.long_value_opt = build_optimizer(self.long_value.parameters())
        self.partial_critic_opts = {
            k: build_optimizer(self.partial_critics[str(k)].parameters())
            for k in self.partial_scales}
        self.partial_value_opts = {
            k: build_optimizer(self.partial_values[str(k)].parameters())
            for k in self.partial_scales}

        # --- the agent's own random streams (brief Part 4.6)
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(int(seed))
        self.numpy_generator = np.random.default_rng(int(seed))
        self.evaluation_generator = torch.Generator(device=device)
        self.evaluation_generator.manual_seed(int(seed))

        if compile_nets:
            try:
                opts = {'mode': 'default', 'fullgraph': False}
                self.actor_bc_flow = torch.compile(self.actor_bc_flow, **opts)
                self.long_critic = torch.compile(self.long_critic, **opts)
                self.long_critic_target = torch.compile(self.long_critic_target, **opts)
                print('[compile] torch.compile(default) enabled on AQC flow/long critic')
            except Exception as e:
                print(f'[compile] FAILED, running uncompiled: {e}')

        self.train()

    def train(self, training=True):
        self.training = training
        self.actor_bc_flow.train(training)
        self.long_critic.train(training)
        self.long_value.train(training)
        self.partial_critics.train(training)
        self.partial_values.train(training)

    # ----------------------------------------------------------- sampling

    def begin_evaluation(self, step, seed):
        """ Re-seed the evaluation generator from (seed, step), so every
            evaluation is reproducible and no training stream advances
            (checks L9 and the brief's Part 4.6). """
        self.evaluation_generator.manual_seed(
            (int(seed) * 1000003 + int(step)) % (2 ** 63))

    def noise(self, count, generator):
        return torch.randn(count, self.chunk_dim, device=self.device,
                           generator=generator)

    @torch.no_grad()
    def compute_flow_actions(self, feat, noises):
        """ The restored port's Euler integration of the behaviour flow:
            flow_steps steps on the grid t = i / flow_steps, velocity
            divided by flow_steps, one clip to [-1, 1] at the end. """
        chunk = noises
        for i in range(self.flow_steps):
            t = torch.full((chunk.shape[0], 1), i / self.flow_steps,
                           device=chunk.device, dtype=chunk.dtype)
            chunk = chunk + self.actor_bc_flow(feat, chunk, t) / self.flow_steps
        return torch.clamp(chunk, -1.0, 1.0)

    @torch.no_grad()
    def sample_candidate_chunks(self, feat, count, generator, noises=None):
        """ feat (batch, repr) -> (batch * count, chunk_dim): count flow
            samples per state, state b's candidates in rows
            b*count .. b*count+count-1, the reference's flat layout. """
        batch = feat.shape[0]
        if noises is None:
            noises = self.noise(batch * count, generator)
        repeated = feat.unsqueeze(1).expand(batch, count, feat.shape[-1])
        return self.compute_flow_actions(
            repeated.reshape(batch * count, -1), noises)

    # ----------------------------------------------------------- scoring

    def _aggregate(self, qs):
        return qs.min(0).values if self.q_agg == 'min' else qs.mean(0)

    def _critic_at_scale(self, k, target=False):
        if k == self.horizon:
            return self.long_critic_target if target else self.long_critic
        return self.partial_critic_targets[str(k)] if target \
            else self.partial_critics[str(k)]

    def _value_at_scale(self, k):
        return self.long_value if k == self.horizon \
            else self.partial_values[str(k)]

    @torch.no_grad()
    def score_scales(self, feat, candidates, scorable=None):
        """ eq. 10 and 16 at ONE state. feat (1, repr); candidates
            (count, chunk_dim); scorable: optional (num_scales, count) bool
            -- rows of K's order; a False entry is excluded from that
            scale's mean and standard deviation and scored -inf (the
            continuation under wm.tail=none, check L6).

            Returns scores (num_scales, count), float32, -inf at excluded
            entries. """
        count = candidates.shape[0]
        feat_rows = feat.expand(count, -1)
        scores = torch.full((len(self.scales), count), -torch.inf,
                            device=feat.device)
        for index, k in enumerate(self.scales):
            include = None if scorable is None else scorable[index]
            prefix = candidates[:, :self.action_dim * k]
            q = self._aggregate(self._critic_at_scale(k)(feat_rows, prefix))
            v = self._value_at_scale(k)(feat[:1])
            raw = ((q - v) / (self.gamma ** k)).squeeze(-1)
            if include is not None:
                raw = raw[include]
            if self.score_normalization == 'standardize':
                mean = raw.mean()
                std = raw.std(unbiased=False)   # population, eq. 16
                raw = (raw - mean) / (std + self.score_epsilon)
            if include is None:
                scores[index] = raw
            else:
                scores[index, include] = raw
        return scores

    @torch.no_grad()
    def select_from_candidates(self, feat, candidates, scorable=None):
        """ The argmax over (scale, candidate) pairs. Ties break by scale
            in K's listed order, then candidate index: the scores array is
            scale-major in that order and numpy's argmax returns the FIRST
            maximum (check T5). Returns (scale_index, candidate_index). """
        scores = self.score_scales(feat, candidates, scorable=scorable)
        flat = np.argmax(scores.detach().cpu().numpy().ravel())
        return int(flat // candidates.shape[0]), int(flat % candidates.shape[0])

    @torch.no_grad()
    def decide(self, state, generator):
        """ One full AQC decision at a raw observation. Returns
            (commitment_length, chunk (horizon, action_dim) numpy,
            scale_index). """
        feat = torch.as_tensor(np.asarray(state, dtype=np.float32),
                               device=self.device).reshape(1, -1)
        candidates = self.sample_candidate_chunks(
            feat, self.num_samples, generator)
        scale_index, candidate_index = self.select_from_candidates(
            feat, candidates)
        chunk = candidates[candidate_index].cpu().numpy().reshape(
            self.horizon, self.action_dim)
        return self.scales[scale_index], chunk, scale_index

    @torch.no_grad()
    def act(self, feat, eval_mode, step=None):
        """ The fixed-h interface evaluation_chunk.py expects when no
            controller is wired (not used by the AQC loop, which commits
            k* steps; kept so nothing breaks if the policy is evaluated
            open-loop at full length). """
        generator = self.evaluation_generator if eval_mode else self.generator
        _, chunk, _ = self.decide(np.asarray(feat), generator)
        return chunk

    # ----------------------------------------------------------- training

    @torch.no_grad()
    def long_critic_bootstrap(self, next_feat, injected_noises=None):
        """ eq. 12's bootstrap at the state after h steps: num_samples
            behaviour chunks; under target_argmax 'online' the argmax runs
            on the ONLINE long critic and the TARGET critic is evaluated
            there (QC's code); under 'target' the max runs on the TARGET
            critic directly (the paper's literal reading). (batch, 1). """
        batch = next_feat.shape[0]
        candidates = self.sample_candidate_chunks(
            next_feat, self.num_samples, self.generator,
            noises=injected_noises)
        repeated = next_feat.unsqueeze(1).expand(
            batch, self.num_samples, next_feat.shape[-1]).reshape(
            batch * self.num_samples, -1)
        target_q = self._aggregate(
            self.long_critic_target(repeated, candidates))
        target_q = target_q.reshape(batch, self.num_samples)
        if self.target_argmax == 'target':
            return target_q.max(dim=1, keepdim=True).values
        online_q = self._aggregate(self.long_critic(repeated, candidates))
        best = online_q.reshape(batch, self.num_samples).argmax(dim=1)
        return target_q[torch.arange(batch, device=next_feat.device), best] \
            .unsqueeze(-1)

    @torch.no_grad()
    def partial_critic_bootstrap(self, k, rewards, masks, step_valid,
                                 next_obs):
        """ eq. 14's regression target at scale k: discounted reward over
            the first k steps + discount^k * mask at k * TARGET V^h at the
            state after k steps. Never discount^h (check T3). Returns
            (target (batch, 1), validity at k (batch, 1)). """
        pooled_k, mask_k, valid_k = prefix_pool(
            rewards, masks, step_valid, self.gamma, k)
        bootstrap = self.long_value_target(next_obs[:, k - 1])
        return pooled_k + (self.gamma ** int(k)) * mask_k * bootstrap, valid_k

    def behaviour_policy_loss(self, feat, chunk, step_valid, injected=None):
        """ eq. 5, the restored port's bc_flow_loss arithmetic, with the
            noise and time drawn from the agent's own generator. Masked per
            position by step validity, then a plain mean over all elements
            including the masked ones -- not a masked mean. """
        if injected is None:
            z0 = torch.randn(chunk.shape, device=chunk.device,
                             dtype=chunk.dtype, generator=self.generator)
            t = torch.rand(chunk.shape[0], 1, device=chunk.device,
                           dtype=chunk.dtype, generator=self.generator)
        else:
            z0, t = injected
        x_t = (1.0 - t) * z0 + t * chunk
        velocity = chunk - z0
        prediction = self.actor_bc_flow(feat, x_t, t)
        squared = (prediction - velocity) ** 2
        squared = squared.reshape(-1, self.horizon, self.action_dim) \
            * step_valid[..., None]
        return squared.mean()

    def update(self, batch, metrics_on=True, injected=None):
        """ One AQC update: every loss from the same pre-update parameters,
            one combined backward, every optimizer stepped, then the polyak
            update of every target network (long critic, V^h, each partial
            critic).

            batch: dict with
              obs        (batch, repr)            window start observations
              actions    (batch, horizon, action) the dataset chunk
              rewards    (batch, horizon)
              masks      (batch, horizon)         bootstrap masks
              step_valid (batch, horizon)         per-position validity
              next_obs   (batch, horizon, repr)   each step's OWN next obs

            injected (tests only): dict with 'target_noises'
            (batch * num_samples, chunk_dim), 'bc_z0', 'bc_t'. """
        injected = injected or {}
        feat = batch['obs']
        rewards = batch['rewards']
        masks = batch['masks']
        step_valid = batch['step_valid']
        next_obs = batch['next_obs']
        chunk = batch['actions'].reshape(feat.shape[0], self.chunk_dim)
        h = self.horizon

        with torch.no_grad():
            pooled_h, mask_h, valid_h = prefix_pool(
                rewards, masks, step_valid, self.gamma, h)
            bootstrap_h = self.long_critic_bootstrap(
                next_obs[:, h - 1], injected.get('target_noises'))
            target_long = pooled_h + (self.gamma ** h) * mask_h * bootstrap_h
            # eq. 13's regression target: the TARGET long critic at the
            # dataset chunk, averaged over heads.
            value_h_target = self._aggregate(
                self.long_critic_target(feat, chunk))
            partial_targets = {}
            value_k_targets = {}
            partial_valid = {}
            for k in self.partial_scales:
                # eq. 14: discount^k and the mask at k, bootstrapping into
                # the TARGET V^h at the state after k steps -- never
                # discount^h here (check T3).
                partial_targets[k], partial_valid[k] = \
                    self.partial_critic_bootstrap(
                        k, rewards, masks, step_valid, next_obs)
                value_k_targets[k] = self._aggregate(
                    self.partial_critic_targets[str(k)](
                        feat, chunk[:, :self.action_dim * k]))

        # --- losses, all from pre-update parameters
        qs_h = self.long_critic(feat, chunk)
        long_critic_loss = (valid_h * (qs_h - target_long.unsqueeze(0)) ** 2).mean()

        residual_h = value_h_target - self.long_value(feat)
        long_value_loss = (valid_h * expectile_weight(
            residual_h, self.expectile) * residual_h ** 2).mean()

        partial_critic_losses = {}
        partial_value_losses = {}
        for k in self.partial_scales:
            prefix = chunk[:, :self.action_dim * k]
            qs_k = self.partial_critics[str(k)](feat, prefix)
            partial_critic_losses[k] = (
                partial_valid[k]
                * (qs_k - partial_targets[k].unsqueeze(0)) ** 2).mean()
            residual_k = value_k_targets[k] - self.partial_values[str(k)](feat)
            partial_value_losses[k] = (
                partial_valid[k] * expectile_weight(
                    residual_k, self.expectile) * residual_k ** 2).mean()

        bc_injected = None
        if 'bc_z0' in injected:
            bc_injected = (injected['bc_z0'], injected['bc_t'])
        behaviour_loss = self.behaviour_policy_loss(
            feat, chunk, step_valid, injected=bc_injected)

        total = long_critic_loss + long_value_loss + behaviour_loss \
            + sum(partial_critic_losses.values()) \
            + sum(partial_value_losses.values())

        optimizers = [self.actor_opt, self.long_critic_opt,
                      self.long_value_opt] \
            + list(self.partial_critic_opts.values()) \
            + list(self.partial_value_opts.values())
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        total.backward()
        for opt in optimizers:
            opt.step()
        self.update_targets()

        if not metrics_on:
            return {}
        metrics = {
            'long_critic_loss': long_critic_loss.item(),
            'long_value_loss': long_value_loss.item(),
            'behaviour_policy_loss': behaviour_loss.item(),
            'long_critic_q': qs_h.mean().item(),
            'long_critic_target_q': target_long.mean().item(),
            'long_value': self.long_value(feat).mean().item(),
            'valid_fraction_h': valid_h.mean().item(),
        }
        for k in self.partial_scales:
            metrics[f'partial_critic_loss_k{k}'] = partial_critic_losses[k].item()
            metrics[f'partial_value_loss_k{k}'] = partial_value_losses[k].item()
        return metrics

    def update_targets(self):
        """ Polyak at rate critic_target_tau on every target network. """
        with torch.no_grad():
            pairs = [(self.long_critic, self.long_critic_target),
                     (self.long_value, self.long_value_target)]
            pairs += [(self.partial_critics[str(k)],
                       self.partial_critic_targets[str(k)])
                      for k in self.partial_scales]
            for online, target in pairs:
                for p, tp in zip(online.parameters(), target.parameters()):
                    tp.data.mul_(1.0 - self.critic_target_tau).add_(
                        self.critic_target_tau * p.data)

    # -------------------------------------------------------- persistence

    def state_dict_all(self):
        state = {
            'aqc_meta': {'horizon': self.horizon, 'scales': self.scales,
                         'expectile': self.expectile,
                         'action_dim': self.action_dim},
            'actor_bc_flow': uncompiled_module(self.actor_bc_flow).state_dict(),
            'long_critic': uncompiled_module(self.long_critic).state_dict(),
            'long_critic_target':
                uncompiled_module(self.long_critic_target).state_dict(),
            'long_value': self.long_value.state_dict(),
            'long_value_target': self.long_value_target.state_dict(),
            'partial_critics': self.partial_critics.state_dict(),
            'partial_critic_targets': self.partial_critic_targets.state_dict(),
            'partial_values': self.partial_values.state_dict(),
            'optimizers': {
                'actor': self.actor_opt.state_dict(),
                'long_critic': self.long_critic_opt.state_dict(),
                'long_value': self.long_value_opt.state_dict(),
                'partial_critics': {str(k): opt.state_dict()
                                    for k, opt in self.partial_critic_opts.items()},
                'partial_values': {str(k): opt.state_dict()
                                   for k, opt in self.partial_value_opts.items()},
            },
        }
        return state

    def load_state_dict_all(self, state):
        uncompiled_module(self.actor_bc_flow).load_state_dict(
            without_compile_prefix(state['actor_bc_flow']))
        uncompiled_module(self.long_critic).load_state_dict(
            without_compile_prefix(state['long_critic']))
        uncompiled_module(self.long_critic_target).load_state_dict(
            without_compile_prefix(state['long_critic_target']))
        self.long_value.load_state_dict(state['long_value'])
        self.long_value_target.load_state_dict(state['long_value_target'])
        self.partial_critics.load_state_dict(state['partial_critics'])
        self.partial_critic_targets.load_state_dict(state['partial_critic_targets'])
        self.partial_values.load_state_dict(state['partial_values'])
        opts = state.get('optimizers')
        if opts:
            self.actor_opt.load_state_dict(opts['actor'])
            self.long_critic_opt.load_state_dict(opts['long_critic'])
            self.long_value_opt.load_state_dict(opts['long_value'])
            for k, opt in self.partial_critic_opts.items():
                opt.load_state_dict(opts['partial_critics'][str(k)])
            for k, opt in self.partial_value_opts.items():
                opt.load_state_dict(opts['partial_values'][str(k)])


class AQCStepController:
    """ Variable-length commitment execution: decide (k*, chunk), execute
        k* actions open-loop, decide again. Plugs into the loop and the
        evaluator through begin_episode / action / observe (the brief's
        Part 4.5 hook). An episode that ends mid-commitment starts the next
        episode with a fresh decision (check T7).

        decide_fn(observation) -> (commitment_length, chunk (h, action_dim)
        numpy, scale_index); the default is the agent's own rule with the
        given generator. Tests script it (T7). """

    def __init__(self, agent, generator=None, decide_fn=None):
        self.agent = agent
        self.generator = generator if generator is not None else agent.generator
        self.decide_fn = decide_fn
        self._chunk = None
        self._commitment = 0
        self._position = 0
        # accumulated between pops: scale shares and realized lengths
        self._scale_counts = {k: 0 for k in agent.scales}
        self._realized_lengths = []

    def begin_episode(self):
        self._finish_commitment()
        self._chunk = None
        self._commitment = 0
        self._position = 0

    def _finish_commitment(self):
        if self._chunk is not None and self._position > 0:
            self._realized_lengths.append(self._position)

    def _decide(self, observation):
        if self.decide_fn is not None:
            return self.decide_fn(observation)
        return self.agent.decide(observation, self.generator)

    def action(self, observation):
        """ The action to execute at this real state. Makes a fresh
            decision whenever no commitment is running. """
        if self._chunk is None or self._position >= self._commitment:
            self._finish_commitment()
            commitment, chunk, scale_index = self._decide(observation)
            self._chunk = np.asarray(chunk)
            self._commitment = int(commitment)
            self._position = 0
            self._scale_counts[self.agent.scales[scale_index]] += 1
        action = self._chunk[self._position]
        return action

    def observe(self, next_observation, reward, done):
        self._position += 1
        if done:
            self._finish_commitment()
            self._chunk = None
            self._commitment = 0
            self._position = 0

    def pop_stats(self):
        """ select/ metrics since the last pop, the selector contract the
            loop's log_extra expects. """
        total = sum(self._scale_counts.values())
        out = {}
        if total > 0:
            for k in self.agent.scales:
                out[f'select/scale_share_k{k}'] = self._scale_counts[k] / total
        if self._realized_lengths:
            out['select/realized_commitment_mean'] = float(
                np.mean(self._realized_lengths))
        self._scale_counts = {k: 0 for k in self.agent.scales}
        self._realized_lengths = []
        return out
