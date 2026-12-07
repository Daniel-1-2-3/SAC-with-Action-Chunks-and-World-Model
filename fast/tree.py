""" The fast engine's world model, batched over seeds (the tree arms that
    once lived alongside it are retired; tests/fast/test_agent.py's S2
    world-model checks still exercise it):

    FastWorldModel    the TD-MPC2 model of tdmpc/model.py with every seed's
                      parameters stacked along a leading seed dimension
                      (torch.func.stack_module_state over per-seed
                      tdmpc/model.py TDMPC2Nets templates, so names and
                      shapes match old checkpoints exactly). Forward passes
                      are written directly against the stacked tensors
                      (einsum per layer) because the module forwards draw
                      their own randomness (policy noise, Q-head dropout)
                      from the global RNG, which would make one seed's
                      stream depend on how many seeds share the batch. All
                      randomness is drawn OUTSIDE from per-seed generators
                      and passed in. """

import torch
import torch.nn.functional as F
from torch.func import stack_module_state

from helpers.sac_wm_utils import set_seed_everywhere
from tdmpc.model import (TDMPC2Nets, NormedLinear, SimNorm, soft_ce,
                         gaussian_logprob, squash, symexp,
                         convert_legacy_state_dict)
from fast.agent import clip_gradients_per_seed


# ---------------------------------------------------------------------------
# functional forwards over stacked parameters (leading seed dimension S)
# ---------------------------------------------------------------------------

def _linear(params, prefix, x):
    """ x (S, ..., in) through the stacked nn.Linear at `prefix`. """
    weight = params[prefix + '.weight']                    # (S, out, in)
    bias = params[prefix + '.bias']                        # (S, out)
    y = torch.einsum('s...i,soi->s...o', x, weight)
    return y + bias.reshape(bias.shape[0], *([1] * (x.dim() - 2)), -1)


def _layer_norm(params, prefix, x):
    mu = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    normalized = (x - mu) * torch.rsqrt(var + 1e-5)
    weight = params[prefix + '.weight']
    bias = params[prefix + '.bias']
    shape = (weight.shape[0], *([1] * (x.dim() - 2)), -1)
    return normalized * weight.reshape(shape) + bias.reshape(shape)


def _simnorm(x, group):
    shape = x.shape
    x = x.view(*shape[:-1], -1, group)
    return F.softmax(x, dim=-1).view(*shape)


def _mlp_spec(sequential):
    """ Layer kinds of a tdmpc/model.py mlp(): ('normed', 'mish'|'simnorm')
        or ('linear', None) per layer, read off the template module. """
    spec = []
    for module in sequential:
        if isinstance(module, NormedLinear):
            spec.append(('normed',
                         'simnorm' if isinstance(module.act, SimNorm) else 'mish'))
        else:
            spec.append(('linear', None))
    return spec


def _mlp_forward(params, prefix, x, spec, simnorm_dim):
    for i, (kind, act) in enumerate(spec):
        if kind == 'normed':
            x = _linear(params, f'{prefix}.{i}.linear', x)
            x = _layer_norm(params, f'{prefix}.{i}.ln', x)
            x = F.mish(x) if act == 'mish' else _simnorm(x, simnorm_dim)
        else:
            x = _linear(params, f'{prefix}.{i}', x)
    return x


def _member_select(tensor, idx):
    """ tensor (S, E, ...) restricted to the per-seed members idx (S, k). """
    rows = torch.arange(tensor.shape[0], device=tensor.device).unsqueeze(1)
    return tensor[rows, idx]


def _ensemble_forward(params, prefix, x, normed, num_layers, simnorm_dim,
                      idx=None, dropout_mask=None):
    """ tdmpc/model.py EnsembleMLP.forward over stacked parameters.
        x: (S, B, in) shared across members, or (S, E, B, in).
        idx (S, k): per-seed member subset. dropout_mask (S, E, B, hidden):
        applied after the first layer's linear, exactly where EnsembleMLP
        puts F.dropout (the mask already carries the 1/(1-p) scale).
        Returns (S, E, B, out). """
    weight0 = params[f'{prefix}.weights.0']
    members = weight0.shape[1] if idx is None else idx.shape[1]
    if x.dim() == 3:
        x = x.unsqueeze(1).expand(x.shape[0], members, *x.shape[1:])
    j = 0
    for i in range(len(normed)):
        weight = params[f'{prefix}.weights.{i}']           # (S, E, in, out)
        bias = params[f'{prefix}.biases.{i}']              # (S, E, 1, out)
        if idx is not None:
            weight, bias = _member_select(weight, idx), _member_select(bias, idx)
        x = torch.einsum('sebi,seio->sebo', x, weight) + bias
        if normed[i]:
            if i == 0 and dropout_mask is not None:
                x = x * dropout_mask
            ln_w = params[f'{prefix}.ln_w.{j}']
            ln_b = params[f'{prefix}.ln_b.{j}']
            if idx is not None:
                ln_w, ln_b = _member_select(ln_w, idx), _member_select(ln_b, idx)
            mu = x.mean(-1, keepdim=True)
            var = x.var(-1, unbiased=False, keepdim=True)
            x = (x - mu) * torch.rsqrt(var + 1e-5) * ln_w + ln_b
            x = F.mish(x) if i < num_layers else _simnorm(x, simnorm_dim)
            j += 1
    return x


def _stack_templates(build_one, seeds):
    """ Build one template module per seed under that seed's global seeding
        and stack the parameters. Returns (first template, {name: tensor});
        every stacked tensor is a fresh leaf requiring grad (callers mark
        target-network slices non-trainable themselves). """
    modules = [build_one(seed) for seed in seeds]
    params, buffers = stack_module_state(modules)
    stacked = {name: torch.nn.Parameter(tensor.detach().clone())
               for name, tensor in params.items()}
    return modules[0], stacked


# ---------------------------------------------------------------------------
# the stacked TD-MPC2 world model
# ---------------------------------------------------------------------------

class RunningScalePerSeed:
    """ tdmpc/agent.py RunningScale with one value per seed. """

    def __init__(self, num_seeds, tau, device):
        self.tau = tau
        self.value = torch.ones(num_seeds, device=device)
        self._pct = torch.tensor([0.05, 0.95], device=device)

    @torch.no_grad()
    def update(self, x):
        """ x (S, N): each seed's batch of values. """
        if x.shape[1] < 2:
            return
        quantiles = torch.quantile(x.detach().float(), self._pct, dim=1)
        span = torch.clamp(quantiles[1] - quantiles[0], min=1.0)
        new = (1 - self.tau) * self.value + self.tau * span
        self.value = torch.where(torch.isfinite(span), new, self.value)

    def __call__(self):
        return self.value


class FastWorldModel:
    """ All seeds' TD-MPC2 models in one object (step q_mode, the mode the
        tree arms run). Scoring: encode, imagine_chunk, reward_pred,
        pi_mean, terminal_value -- deterministic, batched, seed-slicable.
        Training: update() with every random tensor passed in. """

    def __init__(self, seeds, obs_dim, action_dim, device, cfg, gamma,
                 num_dyn=None, chunk_len=None):
        assert str(getattr(cfg, 'q_mode', 'step')) == 'step', \
            'the fast tree engine implements the step q_mode (the tree arms\' mode)'
        self.seeds = list(seeds)
        self.num_seeds = len(self.seeds)
        self.device = device
        self.cfg = cfg
        self.gamma = float(gamma)
        self.action_dim = int(action_dim)
        self.obs_dim = int(obs_dim)
        self.horizon = int(cfg.horizon)
        self.rho = float(cfg.rho)
        self.tau = float(cfg.tau)
        self.num_q = int(cfg.num_q)
        self.num_dyn = int(cfg.num_dyn if num_dyn is None else num_dyn)
        self.chunk_len = int(chunk_len) if chunk_len is not None else self.horizon
        self.latent_dim = int(cfg.latent_dim)
        self.simnorm_dim = int(cfg.simnorm_dim)
        self.num_bins = int(cfg.num_bins)
        self.vmin, self.vmax = float(cfg.vmin), float(cfg.vmax)
        self.dropout = float(cfg.dropout)
        self.log_std_min, self.log_std_max = -10.0, 2.0
        self.q_mode = 'step'

        def build_one(seed):
            set_seed_everywhere(int(seed))
            return TDMPC2Nets(
                obs_dim, action_dim, latent_dim=cfg.latent_dim,
                mlp_dim=cfg.mlp_dim, enc_dim=cfg.enc_dim,
                enc_layers=cfg.enc_layers, simnorm_dim=cfg.simnorm_dim,
                num_q=cfg.num_q, dropout=cfg.dropout, num_bins=cfg.num_bins,
                vmin=cfg.vmin, vmax=cfg.vmax, num_dyn=self.num_dyn,
                q_mode='step', chunk_len=self.chunk_len).to(device)

        template, self.params = _stack_templates(build_one, self.seeds)
        self._encoder_spec = _mlp_spec(template.encoder)
        self._reward_spec = _mlp_spec(template.reward)
        self._pi_spec = _mlp_spec(template.pi_net)
        self._dyn_normed = list(template.dynamics.normed)
        self._q_normed = list(template.Qs.normed)
        self.bins = torch.linspace(self.vmin, self.vmax, self.num_bins,
                                   device=device)

        # The target Q slices follow the online ones by soft update, never
        # by the optimizer.
        for name, tensor in self.params.items():
            if name.startswith('Qs_target.'):
                tensor.requires_grad_(False)

        # tdmpc/agent.py optimizers: encoder at lr * enc_lr_scale, the other
        # trained heads at lr, the policy prior on its OWN Adam (eps 1e-5).
        encoder_params = [t for n, t in self.params.items()
                          if n.startswith('encoder.')]
        pi_params = [t for n, t in self.params.items()
                     if n.startswith('pi_net.')]
        rest = [t for n, t in self.params.items()
                if not n.startswith(('encoder.', 'pi_net.', 'Qs_target.'))]
        self.opt = torch.optim.Adam([
            {'params': encoder_params, 'lr': cfg.lr * cfg.enc_lr_scale},
            {'params': rest, 'lr': cfg.lr}])
        self.pi_opt = torch.optim.Adam(pi_params, lr=cfg.lr, eps=1e-5)
        self._opt_params = encoder_params + rest
        self._pi_params = pi_params
        self._online_q_names = [n for n in self.params if n.startswith('Qs.')]
        self.scale = RunningScalePerSeed(self.num_seeds, self.tau, device)

        # Per-seed generators for the update's randomness (policy-prior
        # noise, random Q-head pairs, dropout masks), drawn outside the
        # compiled step.
        self.generators = [torch.Generator(device=device) for _ in self.seeds]
        for generator, seed in zip(self.generators, self.seeds):
            generator.manual_seed(int(seed) + 4242)

    # -------------------------------------------------------------- slicing

    def sliced(self, seed_indices, detach=False, params=None):
        params = self.params if params is None else params
        if seed_indices is None:
            out = dict(params)
        else:
            index = torch.as_tensor(seed_indices, dtype=torch.long,
                                    device=self.device)
            out = {name: tensor[index] for name, tensor in params.items()}
        if detach:
            out = {name: tensor.detach() for name, tensor in out.items()}
        return out

    # ------------------------------------------------------------- scoring

    def encode(self, obs, seed_indices=None, params=None):
        """ obs (S, B, obs_dim) -> (S, B, latent). """
        p = params if params is not None else self.sliced(seed_indices, detach=True)
        return _mlp_forward(p, 'encoder', obs, self._encoder_spec,
                            self.simnorm_dim)

    def next_all(self, z, action, params):
        return _ensemble_forward(
            params, 'dynamics', torch.cat([z, action], dim=-1),
            self._dyn_normed, len(self._dyn_normed) - 1, self.simnorm_dim)

    def _step(self, z, action, params):
        """ One dynamics step: (mean next latent, disagreement (S, B, 1)). """
        preds = self.next_all(z, action, params)
        if preds.shape[1] == 1:
            return preds[:, 0], torch.zeros(*z.shape[:-1], 1, device=z.device,
                                            dtype=z.dtype)
        return preds.mean(1), preds.var(1, unbiased=False).mean(-1, keepdim=True)

    @torch.no_grad()
    def imagine_chunk(self, z, chunk_actions, seed_indices=None):
        """ z (S, B, latent), chunk_actions (S, B, n, action_dim) ->
            (z_end (S, B, latent), disagreement (S, B)): the old
            imagine_chunk per seed. """
        p = self.sliced(seed_indices, detach=True)
        n = chunk_actions.shape[2]
        dis = torch.zeros(*z.shape[:-1], 1, device=z.device, dtype=z.dtype)
        for k in range(n):
            z, d = self._step(z, chunk_actions[:, :, k], p)
            dis = dis + d / n
        return z, dis.squeeze(-1)

    def reward_logits(self, z, action, params):
        return _mlp_forward(params, 'reward', torch.cat([z, action], dim=-1),
                            self._reward_spec, self.simnorm_dim)

    def reward_pred(self, z, action, seed_indices=None, params=None):
        p = params if params is not None else self.sliced(seed_indices, detach=True)
        logits = self.reward_logits(z, action, p)
        probs = F.softmax(logits, dim=-1)
        return symexp((probs * self.bins).sum(-1, keepdim=True))

    def pi(self, z, eps, params):
        """ tdmpc/model.py TDMPC2Nets.pi with the Gaussian noise passed in:
            z (S, ..., latent), eps (S, ..., action_dim). Returns
            (mu, action, log_prob, scaled_entropy), all tanh-squashed where
            the reference squashes. """
        out = _mlp_forward(params, 'pi_net', z, self._pi_spec, self.simnorm_dim)
        mu, log_std = out.chunk(2, dim=-1)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) \
            * (torch.tanh(log_std) + 1)
        log_prob = gaussian_logprob(eps, log_std)
        scaled_log_prob = log_prob * self.action_dim
        mu, action, log_prob = squash(mu, mu + eps * log_std.exp(), log_prob)
        entropy_scale = scaled_log_prob / (log_prob + 1e-8)
        return mu, action, log_prob, -log_prob * entropy_scale

    def pi_mean(self, z, seed_indices=None, params=None):
        """ The prior's deterministic mean action (scoring; no RNG). """
        p = params if params is not None else self.sliced(seed_indices, detach=True)
        out = _mlp_forward(p, 'pi_net', z, self._pi_spec, self.simnorm_dim)
        mu, _ = out.chunk(2, dim=-1)
        return torch.tanh(mu)

    def q_logits(self, z, action, params, target=False, idx=None,
                 dropout_mask=None):
        prefix = 'Qs_target' if target else 'Qs'
        return _ensemble_forward(
            params, prefix, torch.cat([z, action], dim=-1), self._q_normed,
            len(self._q_normed) - 1, self.simnorm_dim, idx=idx,
            dropout_mask=dropout_mask)

    def q_values(self, z, action, params, target=False, idx=None,
                 dropout_mask=None):
        logits = self.q_logits(z, action, params, target=target, idx=idx,
                               dropout_mask=dropout_mask)
        probs = F.softmax(logits, dim=-1)
        return symexp((probs * self.bins).sum(-1, keepdim=True))

    @torch.no_grad()
    def terminal_value(self, z, seed_indices=None):
        """ The old terminal_value (step mode): Q(z, pi mean), mean over the
            whole ensemble. Deterministic. """
        p = self.sliced(seed_indices, detach=True)
        action = self.pi_mean(z, params=p)
        return self.q_values(z, action, p).mean(1)

    @torch.no_grad()
    def value_estimate(self, z, eps, idx, seed_indices=None):
        """ The old value capture's q_subset(z, pi(z)[1], 'avg'): a SAMPLED
            prior action, averaged over the given head pair. z (S, 1,
            latent), eps (S, 1, action_dim), idx (S, 2). """
        p = self.sliced(seed_indices, detach=True)
        _, action, _, _ = self.pi(z, eps, p)
        return self.q_values(z, action, p, idx=idx).mean(1)

    # ------------------------------------------------------------- training

    def draw_update_randomness(self, batch_size, seed_indices=None):
        """ Everything one update consumes, per seed, in a fixed order from
            each seed's generator: the TD-target policy noise and head pair,
            the value-loss dropout masks, the prior-loss policy noise, head
            pair and dropout mask. """
        generators = self.generators if seed_indices is None else \
            [self.generators[int(i)] for i in seed_indices]
        B, H, A = batch_size, self.horizon, self.action_dim
        mlp_dim = int(self.cfg.mlp_dim)
        keep = 1.0 - self.dropout

        def randn(g, *shape):
            return torch.randn(*shape, device=self.device, generator=g)

        def mask(g, *shape):
            if self.dropout <= 0.0:
                return torch.ones(*shape, device=self.device)
            return (torch.rand(*shape, device=self.device, generator=g)
                    >= self.dropout).float() / keep

        eps_td, idx_td, drop_value, eps_pi, idx_pi, drop_pi = [], [], [], [], [], []
        for g in generators:
            eps_td.append(randn(g, B * H, A))
            idx_td.append(torch.randperm(self.num_q, device=self.device,
                                         generator=g)[:2])
            drop_value.append(mask(g, H, self.num_q, B, mlp_dim))
            eps_pi.append(randn(g, B * (H + 1), A))
            idx_pi.append(torch.randperm(self.num_q, device=self.device,
                                         generator=g)[:2])
            drop_pi.append(mask(g, 2, B * (H + 1), mlp_dim))
        stack = torch.stack
        return (stack(eps_td), stack(idx_td), stack(drop_value), stack(eps_pi),
                stack(idx_pi), stack(drop_pi))

    def update(self, windows, eps_td, idx_td, drop_value, eps_pi, idx_pi,
               drop_pi):
        """ One tdmpc/agent.py update for every seed: the three losses on
            one latent rollout (per-seed reductions exactly as the old
            scalars, summed over seeds), per-seed gradient clipping, the
            policy prior on the detached rollout latents, the target soft
            update. All tensors (S, B, H, ...); returns per-seed metric
            tensors with the old names. """
        cfg = self.cfg
        obs, next_obs = windows['obs'], windows['next_obs']
        action, reward = windows['action'], windows['reward']
        mask, valid = windows['mask'], windows['valid']
        S, B, H = action.shape[:3]
        params = self.params

        # ---- TD target (step mode): reward + gamma * mask * min of two
        # random TARGET heads at a SAMPLED prior action.
        with torch.no_grad():
            next_z_real = self.encode(
                next_obs.reshape(S, B * H, -1),
                params={k: v for k, v in params.items()
                        if k.startswith('encoder.')})
            flat_z = next_z_real
            _, a_boot, _, _ = self.pi(flat_z, eps_td, params)
            q_boot = self.q_values(flat_z, a_boot, params, target=True,
                                   idx=idx_td).min(1).values
            td_targets = reward + self.gamma * mask \
                * q_boot.reshape(S, B, H, 1)
            next_z_real = next_z_real.reshape(S, B, H, -1)

        # ---- the three losses on one rollout (online Q heads with dropout,
        # as the reference trains them).
        z = self.encode(obs[:, :, 0], params=params)
        zs = [z]
        consistency_loss = torch.zeros(S, device=self.device)
        reward_loss = torch.zeros(S, device=self.device)
        value_loss = torch.zeros(S, device=self.device)
        rho = 1.0
        for t in range(H):
            w = valid[:, :, t]                                     # (S, B, 1)
            reward_loss = reward_loss + rho * (w * soft_ce(
                self.reward_logits(z, action[:, :, t], params),
                reward[:, :, t], cfg.vmin, cfg.vmax,
                cfg.num_bins)).mean(dim=(1, 2))
            q_logits = self.q_logits(z, action[:, :, t], params,
                                     dropout_mask=drop_value[:, t])
            value_loss = value_loss + rho * (w.unsqueeze(1) * soft_ce(
                q_logits, td_targets[:, :, t].unsqueeze(1), cfg.vmin,
                cfg.vmax, cfg.num_bins)).mean(dim=(1, 2, 3))
            preds = self.next_all(z, action[:, :, t], params)
            consistency_loss = consistency_loss + rho * (
                w.unsqueeze(1) * (preds - next_z_real[:, :, t].unsqueeze(1))
                .pow(2).mean(-1, keepdim=True)).mean(dim=(1, 2, 3))
            z = preds.mean(1)
            zs.append(z)
            rho *= self.rho
        consistency_loss = consistency_loss / H
        reward_loss = reward_loss / H
        value_loss = value_loss / H
        total = (cfg.consistency_coef * consistency_loss
                 + cfg.reward_coef * reward_loss
                 + cfg.value_coef * value_loss)

        self.opt.zero_grad(set_to_none=True)
        total.sum().backward()
        grad_norms = clip_gradients_per_seed(self._opt_params,
                                             cfg.grad_clip_norm)
        self.opt.step()

        # ---- policy prior on the detached rollout latents.
        zs = torch.stack(zs, dim=2).detach()                 # (S, B, H+1, L)
        valid_z = torch.cat([torch.ones_like(valid[:, :, :1]), valid], dim=2)
        pi_metrics = self._update_pi(zs, valid_z, eps_pi, idx_pi, drop_pi)
        self._soft_update_target()

        metrics = {
            'loss_total': total.detach(),
            'loss_consistency': consistency_loss.detach(),
            'loss_reward': reward_loss.detach(),
            'loss_value': value_loss.detach(),
            'grad_norm': grad_norms,
            'diagnosis/reward_batch_std': reward.std(dim=(1, 2, 3)),
            'diagnosis/td_target_mean': td_targets.mean(dim=(1, 2, 3)),
            'diagnosis/td_target_std': td_targets.std(dim=(1, 2, 3)),
        }
        metrics.update(pi_metrics)
        return metrics

    def _update_pi(self, zs, valid, eps_pi, idx_pi, drop_pi):
        """ tdmpc/agent.py _update_pi: maximum-entropy prior on detached
            latents; the Q average of two random heads with its PARAMETERS
            detached (dropout active, as the reference's online heads are in
            training mode here). """
        cfg = self.cfg
        S, B, T = zs.shape[:3]
        flat = zs.reshape(S, B * T, -1)
        _, action, log_prob, scaled_entropy = self.pi(flat, eps_pi, self.params)
        detached = {name: tensor.detach() for name, tensor in self.params.items()}
        q = self.q_values(flat, action, detached, idx=idx_pi,
                          dropout_mask=drop_pi).mean(1)       # (S, B*T, 1)
        q = q.reshape(S, B, T, 1)
        log_prob = log_prob.reshape(S, B, T, 1)
        scaled_entropy = scaled_entropy.reshape(S, B, T, 1)

        self.scale.update(q[:, :, 0, 0])
        q_scaled = q / self.scale().reshape(S, 1, 1, 1)
        rho = torch.pow(torch.full((T,), self.rho, device=zs.device,
                                   dtype=zs.dtype),
                        torch.arange(T, device=zs.device, dtype=zs.dtype))
        per_step = -(cfg.entropy_coef * scaled_entropy + q_scaled) * valid
        pi_loss = (per_step.mean(dim=(1, 3)) * rho).mean(dim=1)   # (S,)

        self.pi_opt.zero_grad(set_to_none=True)
        pi_loss.sum().backward()
        pi_grad = clip_gradients_per_seed(self._pi_params, cfg.grad_clip_norm)
        self.pi_opt.step()
        return {
            'loss_pi': pi_loss.detach(),
            'diagnosis/pi_grad_norm': pi_grad,
            'diagnosis/pi_entropy': (-log_prob.detach()).mean(dim=(1, 2, 3)),
            'diagnosis/pi_q_scaled': q_scaled.detach().mean(dim=(1, 2, 3)),
            'diagnosis/q_scale': self.scale().clone(),
        }

    @torch.no_grad()
    def _soft_update_target(self):
        for name in self._online_q_names:
            target = self.params['Qs_target' + name[len('Qs'):]]
            target.lerp_(self.params[name], self.tau)

    # ----------------------------------------------------------- checkpoints

    def state_dict_all(self, seed_index):
        """ One seed's model in the OLD format ({'net': state_dict} with the
            old tdmpc/model.py names), loadable by TDMPC2Model. """
        return {'net': {name: tensor[seed_index].detach().cpu().clone()
                        for name, tensor in self.params.items()}}

    def load_state_dict_all(self, seed_index, state):
        """ Load one seed's slice from an old-format checkpoint (legacy
            per-head layouts converted as the old loader does). """
        converted = convert_legacy_state_dict(state['net'], self.num_q,
                                              self.num_dyn)
        with torch.no_grad():
            for name, tensor in self.params.items():
                tensor[seed_index] = converted[name].to(self.device)
