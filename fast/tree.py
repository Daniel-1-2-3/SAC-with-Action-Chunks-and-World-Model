""" The tree arms' machinery on the fast engine, batched over seeds:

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
                      and passed in.
    FastProposer      wm/chunk_proposer.py stacked the same way, trained
                      inside the compiled model step.
    FastVisitMemory   wm/visit_memory.py with per-seed stores
                      (seeds, memory, latent) and batched distance queries.
    FastModelStep     one model update (model losses + policy prior +
                      proposer) as one compiled function, torch.compile
                      ladder as fast/step.py.
    FastTreeSelector  wm/tree_selector.py batched across seeds: the model
    FastTreeSwitch-   calls (imagine, propose, unvisitedness) run batched
    Selector          over the exploring seeds, padded to the widest root
                      set and masked; beam selection, trust cutting, reach
                      backup, bonus, pick and carried chunk follow the old
                      rules exactly, per seed. Non-exploring seeds take the
                      plain path. One Python bandit per seed. """

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import stack_module_state

from helpers.sac_wm_utils import set_seed_everywhere
from tdmpc.model import (TDMPC2Nets, NormedLinear, SimNorm, soft_ce,
                         gaussian_logprob, squash, symexp,
                         convert_legacy_state_dict)
from wm.chunk_proposer import ProposerNet
from fast.agent import clip_gradients_per_seed

CUDA_LADDER = ('reduce-overhead', 'max-autotune-no-cudagraphs', 'default', 'off')
CPU_LADDER = ('default', 'off')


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


# ---------------------------------------------------------------------------
# the stacked proposer
# ---------------------------------------------------------------------------

class FastProposer:
    """ wm/chunk_proposer.py stacked over seeds. Trained inside the compiled
        model step; queried at imagined latents with per-seed noise. """

    def __init__(self, seeds, latent_dim, chunk_dim, device, hidden, lr):
        self.seeds = list(seeds)
        self.chunk_dim = int(chunk_dim)
        self.device = device

        def build_one(seed):
            set_seed_everywhere(int(seed))
            return ProposerNet(latent_dim, self.chunk_dim, int(hidden)).to(device)

        self._template, self.params = _stack_templates(build_one, self.seeds)
        self._linear_layers = [i for i, m in enumerate(self._template.mlp)
                               if isinstance(m, torch.nn.Linear)]
        self.opt = torch.optim.Adam(list(self.params.values()), lr=float(lr))

    def _forward(self, params, latents, noise):
        x = torch.cat([latents, noise], dim=-1)
        last = self._linear_layers[-1]
        for i in self._linear_layers:
            x = _linear(params, f'mlp.{i}', x)
            if i != last:
                x = F.mish(x)
        return torch.tanh(x)

    @torch.no_grad()
    def propose(self, latents, noise, seed_indices=None):
        """ latents (S, B, latent), noise (S, B, chunk_dim) -> chunks in
            [-1, 1]. Noise comes from the caller's per-seed generators. """
        params = self.params
        if seed_indices is not None:
            index = torch.as_tensor(seed_indices, dtype=torch.long,
                                    device=self.device)
            params = {k: v[index] for k, v in params.items()}
        params = {k: v.detach() for k, v in params.items()}
        return self._forward(params, latents, noise)

    def train_step(self, latents, targets, noise):
        """ One distillation step per seed (losses summed): latents already
            detached, targets already no-grad. Returns per-seed losses. """
        pred = self._forward(self.params, latents, noise)
        losses = ((pred - targets) ** 2).mean(dim=(1, 2))
        self.opt.zero_grad(set_to_none=True)
        losses.sum().backward()
        self.opt.step()
        return losses.detach()

    def state_dict(self, seed_index):
        return {name: tensor[seed_index].detach().cpu().clone()
                for name, tensor in self.params.items()}

    def load_state_dict(self, seed_index, state):
        with torch.no_grad():
            for name, tensor in self.params.items():
                tensor[seed_index] = state[name].to(self.device)


# ---------------------------------------------------------------------------
# the compiled model step
# ---------------------------------------------------------------------------

class FastModelStep:
    """ One world-model update (model losses + policy prior + proposer
        distillation) as one function, compiled with the same ladder as
        fast/step.py. Randomness is drawn outside and passed in. """

    def __init__(self, model, proposer, policy, replay, batch_size,
                 online_frac, compile_mode='default'):
        self.model = model
        self.proposer = proposer
        self.policy = policy
        self.replay = replay
        self.batch_size = int(batch_size)
        self.online_frac = online_frac
        ladder = CUDA_LADDER if model.device.type == 'cuda' else CPU_LADDER
        if compile_mode in ladder:
            ladder = ladder[ladder.index(compile_mode):]
        elif compile_mode != 'off':
            ladder = ('default', 'off') if model.device.type != 'cuda' else ladder
        else:
            ladder = ('off',)
        self._ladder = list(ladder)
        self.active_mode = self._ladder[0]
        self._compiled = self._build(self.active_mode)

    def _build(self, mode):
        if mode == 'off':
            return self._raw_step
        return torch.compile(self._raw_step, mode=mode, fullgraph=False)

    def _raw_step(self, starts, eps_td, idx_td, drop_value, eps_pi, idx_pi,
                  drop_pi, proposer_noise):
        windows = self.replay.sample_model_windows(
            self.batch_size, self.model.horizon, online_frac=self.online_frac,
            starts=starts)
        metrics = self.model.update(windows, eps_td, idx_td, drop_value,
                                    eps_pi, idx_pi, drop_pi)
        # Proposer distillation on the windows' first states, after the
        # model step, as the old arm orders it (the proposer's latents come
        # from the just-updated encoder).
        states = windows['obs'][:, :, 0]
        with torch.no_grad():
            targets = self.policy.compute_flow_actions(states, proposer_noise)
            latents = self.model.encode(states)
        metrics['proposer_loss'] = self.proposer.train_step(latents, targets,
                                                            proposer_noise)
        return metrics

    def draw_randomness(self):
        starts = self.replay._starts(self.batch_size, self.model.horizon,
                                     online_frac=self.online_frac)
        randomness = self.model.draw_update_randomness(self.batch_size)
        proposer_noise = self.policy.noise(self.batch_size)
        return (starts, *randomness, proposer_noise)

    def __call__(self):
        if self.replay._size_floor < self.model.horizon:
            return None
        arguments = self.draw_randomness()
        while True:
            try:
                return self._compiled(*arguments)
            except Exception as error:
                position = self._ladder.index(self.active_mode)
                if position + 1 >= len(self._ladder):
                    raise
                fallen = self._ladder[position + 1]
                print(f'[compile] model step mode {self.active_mode!r} failed '
                      f'({type(error).__name__}: {error}); falling back to '
                      f'{fallen!r}')
                self.active_mode = fallen
                self._compiled = self._build(fallen)


# ---------------------------------------------------------------------------
# per-seed visit memory
# ---------------------------------------------------------------------------

class FastVisitMemory:
    """ wm/visit_memory.py with one store per seed: offline and online
        observations (S, n, obs_dim), encoded latents (S, n, latent) on the
        device, per-seed first-in-first-out pointers, per-seed typical
        distance, batched k-nearest queries. """

    def __init__(self, num_seeds, obs_dim, device, offline_size=25000,
                 online_size=25000, k=5, block=8192):
        self.num_seeds = int(num_seeds)
        self.obs_dim = int(obs_dim)
        self.device = device
        self.offline_size = int(offline_size)
        self.online_size = int(online_size)
        self.k = int(k)
        self.block = int(block)
        self.offline_filled = 0
        self.offline_obs = np.zeros((num_seeds, 0, obs_dim), dtype=np.float32)
        self.online_obs = np.zeros((num_seeds, self.online_size, obs_dim),
                                   dtype=np.float32)
        self.online_count = np.zeros(num_seeds, dtype=np.int64)
        self.online_ptr = np.zeros(num_seeds, dtype=np.int64)
        self.latents = None            # (S, offline + online_size, latent)
        self.typical_distance = np.full(num_seeds, np.nan)

    def sizes(self):
        return self.offline_filled + np.minimum(self.online_count,
                                                self.online_size)

    def fill_offline(self, replay, seeds):
        """ Per seed, offline_size observations sampled uniformly from the
            shared offline region with that seed's own NumPy generator (the
            old memory used the run's rng). """
        n_off = int(getattr(replay, 'offline_size', 0))
        if n_off <= 0:
            return 0
        take = min(self.offline_size, n_off)
        offline = replay._offline['obs'].cpu().numpy()
        rows = []
        for seed in seeds:
            rng = np.random.default_rng(int(seed))
            rows.append(offline[rng.integers(0, n_off, size=take)])
        self.offline_obs = np.stack(rows).astype(np.float32)
        self.offline_filled = take
        return take

    def add_online(self, seed_index, obs, latent):
        row = int(self.online_ptr[seed_index])
        self.online_obs[seed_index, row] = np.asarray(
            obs, dtype=np.float32).reshape(-1)
        self.online_ptr[seed_index] = (row + 1) % self.online_size
        self.online_count[seed_index] = min(self.online_count[seed_index] + 1,
                                            self.online_size)
        if self.latents is not None:
            self.latents[seed_index, self.offline_filled + row] = \
                latent.detach().reshape(-1)

    @torch.no_grad()
    def refresh(self, encode, seed_indices, generators):
        """ Re-encode every stored observation of the given seeds with the
            current (per-seed) encoder and re-measure their typical
            distances. encode(obs (M, B, obs), seed_indices) -> latents. """
        total = self.offline_filled + self.online_size
        stored = np.concatenate([self.offline_obs, self.online_obs], axis=1)
        chosen = stored[np.asarray(seed_indices)]
        pieces = []
        for start in range(0, total, 4096):
            batch = torch.as_tensor(chosen[:, start:start + 4096],
                                    device=self.device)
            pieces.append(encode(batch, seed_indices))
        encoded = torch.cat(pieces, dim=1)
        if self.latents is None:
            self.latents = torch.zeros(
                self.num_seeds, total, encoded.shape[-1], device=self.device)
        for position, seed_index in enumerate(seed_indices):
            self.latents[seed_index] = encoded[position]
            self._measure_typical(seed_index, generators[seed_index])

    @torch.no_grad()
    def _measure_typical(self, seed_index, generator):
        n = int(self.sizes()[seed_index])
        if n < 2:
            self.typical_distance[seed_index] = np.nan
            return
        take = min(2048, n)
        idx = torch.randperm(n, device=self.device, generator=generator)[:take]
        q = self.latents[seed_index, idx]
        k_plus = min(self.k + 1, n)
        dists = self._knn_one(seed_index, q, k_plus, n)
        mean_k = dists[:, 1:].mean(dim=1) if k_plus > 1 else dists[:, 0]
        self.typical_distance[seed_index] = float(
            mean_k.median().clamp_min(1e-8))

    @torch.no_grad()
    def _knn_one(self, seed_index, q, k, n):
        best = None
        store = self.latents[seed_index]
        for start in range(0, n, self.block):
            d = torch.cdist(q, store[start:min(start + self.block, n)])
            cat = d if best is None else torch.cat([best, d], dim=1)
            best = cat.topk(min(k, cat.shape[1]), dim=1, largest=False).values
        return best

    @torch.no_grad()
    def unvisitedness(self, latents, seed_indices):
        """ latents (M, B, latent) for the seeds seed_indices -> (M, B):
            mean distance to each seed's k nearest stored latents over that
            seed's typical distance. """
        out = []
        for position, seed_index in enumerate(seed_indices):
            n = int(self.sizes()[seed_index])
            assert self.latents is not None and \
                np.isfinite(self.typical_distance[seed_index]), \
                'visit memory queried before its first refresh'
            k = min(self.k, n)
            dists = self._knn_one(seed_index, latents[position], k, n)
            out.append(dists.mean(dim=1) / self.typical_distance[seed_index])
        return torch.stack(out)


# ---------------------------------------------------------------------------
# the batched tree selectors
# ---------------------------------------------------------------------------

from fast.arms import FastSelector                       # noqa: E402


class FastTreeSelector(FastSelector):
    """ wm/tree_selector.py TreeSelector for every seed at once. The model
        calls (encode, imagine, propose, unvisitedness) run batched over the
        exploring seeds, padded to the widest root set and masked; beam
        selection, trust cutting, reach backup, bonus, pick and carried
        chunk follow the old per-seed rules exactly (stable ties included).
        Seeds not exploring at a decision take the plain path, which is the
        combined selector's and consumes only that path's randomness. """

    def __init__(self, agent, model, proposer, memory, select_n, gamma, tree,
                 candidate_source='actor', bandits=None):
        super().__init__(agent, select_n, candidate_source=candidate_source)
        self.model = model
        self.proposer = proposer
        self.memory = memory
        self.tree = tree
        self.gamma = float(gamma)
        self.bandits = bandits                 # list of EpisodeBandit or None
        self.chunk_len = agent.chunk_len
        self.action_dim = agent.action_dim
        self.chunk_dim = agent.chunk_dim
        device = agent.device
        # The old selector's own generator was seeded run seed + 1; here one
        # per seed, so act-time tree sampling never consumes another seed's
        # stream (or the agent's).
        self.tree_generators = [torch.Generator(device=device)
                                for _ in agent.seeds]
        for generator, seed in zip(self.tree_generators, agent.seeds):
            generator.manual_seed(int(seed) + 1)
        # Dedicated generators for the episode-start world-model value
        # estimate (the old code saved and restored the global RNG instead).
        self.capture_generators = [torch.Generator(device=device)
                                   for _ in agent.seeds]
        for generator, seed in zip(self.capture_generators, agent.seeds):
            generator.manual_seed(int(seed) + 91337)
        depth = int(tree.depth)
        self.reference = torch.full((self.num_seeds, depth), float('nan'),
                                    device=device)
        self.carried = [None] * self.num_seeds
        self._env_steps = np.zeros(self.num_seeds, dtype=np.int64)
        self._ep_reward_sum = np.zeros(self.num_seeds)
        self._last_refresh_step = [None] * self.num_seeds
        self._tree_count = np.zeros(self.num_seeds, dtype=np.int64)

    # --------------------------------------------------------------- hooks

    def begin_episode(self, seed_index):
        super().begin_episode(seed_index)
        self.carried[seed_index] = None
        self._ep_reward_sum[seed_index] = 0.0
        self._reset_episode_state(seed_index)
        if self.bandits is not None:
            accumulate = lambda key, value: self.statistics.accumulate(
                seed_index, key, value)
            self.bandits[seed_index].choose(accumulate)

    def observe_step(self, rewards, dones):
        """ Called by the loop after every real online step, vectors over
            seeds. """
        self._env_steps += 1
        self._ep_reward_sum += np.asarray(rewards, dtype=np.float64)
        self._observe_rewards(rewards)
        for seed_index in np.nonzero(np.asarray(dones))[0]:
            if self.bandits is not None:
                self.bandits[int(seed_index)].report(
                    float(self._ep_reward_sum[seed_index]))
            self._ep_reward_sum[seed_index] = 0.0

    def _reset_episode_state(self, seed_index):
        pass

    def _observe_rewards(self, rewards):
        pass

    def explore_amount(self, seed_index, critic_score_actor):
        arm = 1 if self.bandits is None else self.bandits[seed_index].arm
        return float(self.tree.beta) * float(arm)

    def report_episode_discounted(self, seed_index, discounted_return):
        vals = self._ep_first_vals[seed_index]
        if vals is None:
            return
        self._ep_first_vals[seed_index] = None
        critic_value, wm_value = vals
        accumulate = self.statistics.accumulate
        accumulate(seed_index, 'critic_value_first', critic_value)
        accumulate(seed_index, 'critic_optimism',
                   critic_value - float(discounted_return))
        accumulate(seed_index, 'realized_disc_return', float(discounted_return))
        if wm_value == wm_value:
            accumulate(seed_index, 'wm_value_first', wm_value)
            accumulate(seed_index, 'wm_optimism',
                       wm_value - float(discounted_return))

    # ----------------------------------------------------- trust reference

    @torch.no_grad()
    def update_trust_reference(self, replay, online_frac):
        """ The old per-depth disagreement reference, per seed: measured on
            real action sequences, running average at tree.ref_rate, updated
            only for seeds with at least 32 fully-valid windows. Returns
            per-seed metric arrays (NaN where a seed was not measured). """
        depth = int(self.tree.depth)
        span = depth * self.chunk_len
        w = replay.sample_model_windows(256, span, online_frac=online_frac)
        if w is None:
            return {}
        valid = (w['valid'][:, :, :, 0].min(dim=2).values > 0.5).float()
        counts = valid.sum(dim=1)                              # (S,)
        if not bool((counts >= 32).any()):
            return {}
        enough = counts >= 32
        rate = float(self.tree.ref_rate)
        z = self.model.encode(w['obs'][:, :, 0])
        metrics = {}
        for d in range(1, depth + 1):
            lo = (d - 1) * self.chunk_len
            actions = w['action'][:, :, lo:lo + self.chunk_len]
            z, dis = self.model.imagine_chunk(z, actions)
            z_real = self.model.encode(w['next_obs'][:, :, d * self.chunk_len - 1])
            drift_all = (z - z_real).pow(2).sum(-1).sqrt()
            drift = (drift_all * valid).sum(1) / counts.clamp_min(1)
            disagreement = (dis * valid).sum(1) / counts.clamp_min(1)
            old = self.reference[:, d - 1]
            blended = torch.where(torch.isnan(old), disagreement,
                                  (1.0 - rate) * old + rate * disagreement)
            self.reference[:, d - 1] = torch.where(enough, blended, old)
            metrics[f'tree_reference_d{d}'] = \
                self.reference[:, d - 1].cpu().numpy().copy()
            typical = np.asarray(self.memory.typical_distance, dtype=np.float64)
            drift_np = drift.cpu().numpy()
            ratio = np.where(np.isfinite(typical) & (typical > 0),
                             drift_np / np.where(typical > 0, typical, 1.0),
                             np.nan)
            if np.isfinite(ratio).any():
                metrics[f'tree_drift_ratio_d{d}'] = ratio
            else:
                metrics[f'tree_drift_d{d}'] = drift_np
        return metrics

    # -------------------------------------------------------------- select

    @torch.no_grad()
    def select(self, states, seed_indices, eval_mode=False):
        feat = torch.as_tensor(np.asarray(states, dtype=np.float32),
                               device=self.agent.device)
        cands, qs, critic_score = self.agent.score_candidates(
            feat, self.n, source=self.candidate_source,
            seed_indices=seed_indices)
        self._tree_value_capture(feat, critic_score, seed_indices, eval_mode)

        M = len(seed_indices)
        amounts = np.zeros(M)
        if not eval_mode:
            for position, seed_index in enumerate(seed_indices):
                amounts[position] = self.explore_amount(
                    seed_index, critic_score[position])
                self.statistics.accumulate(seed_index, 'explore_amount',
                                           amounts[position])
            self._maybe_refresh_memory(seed_indices)

        min_amount = float(self.tree.min_amount)
        tree_positions = [] if eval_mode else \
            [p for p in range(M) if amounts[p] >= min_amount]
        plain_positions = [p for p in range(M) if p not in tree_positions]
        output = np.zeros((M, self.chunk_len, self.action_dim),
                          dtype=np.float32)

        if plain_positions:
            plain_seeds = [seed_indices[p] for p in plain_positions]
            sub_score = critic_score[plain_positions]
            picks = torch.argmax(sub_score, dim=1)
            # Per-row (1, n) slices: batched std/mean rounding depends on
            # the row count, and a seed's logged statistics must not depend
            # on how many seeds decide together (see FastSelector).
            srows = [sub_score[r:r + 1] for r in range(sub_score.shape[0])]
            gap = torch.cat([r.max(dim=1).values - r.mean(dim=1)
                             for r in srows])
            std = torch.cat([r.std(dim=1) for r in srows])
            pulled = torch.stack([picks.float(), gap, std]).cpu().numpy()
            if not eval_mode:
                z_plain = self.model.encode(
                    feat[plain_positions].unsqueeze(1),
                    seed_indices=plain_seeds)[:, 0]
            for row, position in enumerate(plain_positions):
                seed_index = seed_indices[position]
                self.carried[seed_index] = None
                if eval_mode:
                    self.statistics.accumulate(seed_index, 'eval_tree_grown', 0.0)
                else:
                    self.statistics.accumulate(seed_index, 'tree_grown_frac', 0.0)
                    self.memory.add_online(
                        seed_index,
                        np.asarray(states[position], dtype=np.float32),
                        z_plain[row])
                    self.statistics.accumulate(seed_index, 'score_gap',
                                               pulled[1, row])
                    self.statistics.accumulate(seed_index, 'score_std',
                                               pulled[2, row])
                pick = int(pulled[0, row])
                output[position] = cands[position, pick].cpu().numpy().reshape(
                    self.chunk_len, self.action_dim)

        if tree_positions:
            chosen = self._select_tree(
                states, feat, cands, critic_score, amounts, tree_positions,
                seed_indices)
            for row, position in enumerate(tree_positions):
                output[position] = chosen[row]
        return output

    def _tree_value_capture(self, feat, critic_score, seed_indices, eval_mode):
        """ The old episode-start value capture with the world model's value
            added: a sampled prior action scored by two random heads, noise
            from dedicated per-seed generators (the old code saved and
            restored the global RNG instead; the estimate's own stream
            differs, its meaning does not). """
        if eval_mode:
            return
        pending = [p for p, s in enumerate(seed_indices)
                   if self._ep_first_pending[s]]
        if not pending:
            return
        pending_seeds = [seed_indices[p] for p in pending]
        best = critic_score.max(dim=1).values
        z = self.model.encode(feat[pending].unsqueeze(1),
                              seed_indices=pending_seeds)
        eps = torch.stack([
            torch.randn(1, self.action_dim, device=self.agent.device,
                        generator=self.capture_generators[s])
            for s in pending_seeds])
        idx = torch.stack([
            torch.randperm(self.model.num_q, device=self.agent.device,
                           generator=self.capture_generators[s])[:2]
            for s in pending_seeds])
        wm_values = self.model.value_estimate(z, eps, idx,
                                              seed_indices=pending_seeds)
        wm_values = wm_values.reshape(len(pending)).cpu().numpy()
        best_np = best.cpu().numpy()
        for row, position in enumerate(pending):
            seed_index = seed_indices[position]
            self._ep_first_pending[seed_index] = False
            self._ep_first_vals[seed_index] = (float(best_np[position]),
                                               float(wm_values[row]))

    def _maybe_refresh_memory(self, seed_indices):
        due = []
        for seed_index in seed_indices:
            last = self._last_refresh_step[seed_index]
            if last is None or self._env_steps[seed_index] - last >= \
                    int(self.tree.memory_refresh_every):
                due.append(seed_index)
        if due:
            encode = lambda obs, idx: self.model.encode(obs, seed_indices=idx)
            self.memory.refresh(encode, due, self.tree_generators)
            for seed_index in due:
                self._last_refresh_step[seed_index] = \
                    int(self._env_steps[seed_index])

    # ------------------------------------------------------------ the tree

    @torch.no_grad()
    def _select_tree(self, states, feat, cands, critic_score, amounts,
                     tree_positions, seed_indices):
        tree = self.tree
        device = self.agent.device
        tree_seeds = [seed_indices[p] for p in tree_positions]
        E = len(tree_positions)
        n = self.n
        timing_rows = []
        for e, seed_index in enumerate(tree_seeds):
            self._tree_count[seed_index] += 1
            if self._tree_count[seed_index] % 50 == 1:
                timing_rows.append(seed_index)
        if timing_rows:
            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()

        feat_e = feat[tree_positions]
        z0 = self.model.encode(feat_e.unsqueeze(1),
                               seed_indices=tree_seeds)[:, 0]   # (E, latent)

        # Step 1: the root set per seed -- actor candidates, flow
        # behaviour-cloning candidates, the carried chunk when present --
        # padded to the widest and masked.
        root_bc = int(tree.root_bc)
        core = n + root_bc
        carried_flags = [self.carried[s] is not None for s in tree_seeds]
        R_max = core + (1 if any(carried_flags) else 0)
        cands_all = torch.zeros(E, R_max, self.chunk_dim, device=device)
        crit_all = torch.full((E, R_max), -torch.inf, device=device)
        cands_all[:, :n] = cands[tree_positions]
        crit_all[:, :n] = critic_score[tree_positions]
        if root_bc > 0:
            bc_cands, _, bc_crit = self.agent.score_candidates(
                feat_e, root_bc, source='bc', seed_indices=tree_seeds)
            cands_all[:, n:core] = bc_cands
            crit_all[:, n:core] = bc_crit
        root_counts = np.full(E, core, dtype=np.int64)
        if any(carried_flags):
            carried_rows = torch.zeros(E, 1, self.chunk_dim, device=device)
            for e, flag in enumerate(carried_flags):
                if flag:
                    carried_rows[e, 0] = self.carried[tree_seeds[e]]
                    root_counts[e] = core + 1
            carried_qs = self.agent._critic_fn(
                self.agent.sliced(self.agent.critic_params, tree_seeds),
                feat_e.unsqueeze(1), carried_rows)
            carried_crit = self.agent._agg(carried_qs).squeeze(-1)   # (E, 1)
            for e, flag in enumerate(carried_flags):
                if flag:
                    cands_all[e, core] = carried_rows[e, 0]
                    crit_all[e, core] = carried_crit[e, 0]
        node_valid0 = torch.zeros(E, R_max, dtype=torch.bool, device=device)
        for e in range(E):
            node_valid0[e, :root_counts[e]] = True

        # Step 2: level 1 -- every root chunk imagined from the real state.
        z1, dis1 = self.model.imagine_chunk(
            z0.unsqueeze(1).expand(E, R_max, -1),
            cands_all.reshape(E, R_max, self.chunk_len, self.action_dim),
            seed_indices=tree_seeds)
        trusted1 = self._trusted(dis1, 1, tree_seeds) & node_valid0
        unv1 = self.memory.unvisitedness(z1, tree_seeds)
        score1 = unv1 * trusted1.float() * node_valid0.float()
        levels = [{'z': z1, 'score': score1, 'trusted': trusted1,
                   'valid': node_valid0,
                   'root': torch.arange(R_max, device=device)
                   .unsqueeze(0).expand(E, -1),
                   'parent': None, 'chunk': None,
                   'active': list(range(E))}]

        # Step 3: levels 2..depth. Per seed, the beam rows come from the old
        # stable ordering; the proposer and imagination run batched over the
        # seeds still active, padded to beam * branch and masked.
        beam, branch = int(tree.beam), int(tree.branch)
        for d in range(2, int(tree.depth) + 1):
            prev = levels[-1]
            chosen_per_seed = {}
            for e in prev['active']:
                a_prev = prev['active'].index(e)
                rows = prev['trusted'][a_prev].nonzero().squeeze(-1)
                if rows.numel() == 0:
                    continue
                scores_np = prev['score'][a_prev][rows].cpu().numpy()
                order = np.argsort(-scores_np, kind='stable')
                chosen_per_seed[e] = rows[torch.as_tensor(
                    order[:beam].copy(), device=device)]
            active = sorted(chosen_per_seed)
            if not active:
                break
            A = len(active)
            parent_latents = torch.zeros(A, beam, z0.shape[-1], device=device)
            parent_rows = torch.zeros(A, beam, dtype=torch.long, device=device)
            level_valid = torch.zeros(A, beam * branch, dtype=torch.bool,
                                      device=device)
            noise = torch.zeros(A, beam * branch, self.chunk_dim,
                                device=device)
            for a, e in enumerate(active):
                rows = chosen_per_seed[e]
                count = rows.numel()
                src = prev['z'][prev['active'].index(e)]
                parent_latents[a, :count] = src[rows]
                parent_latents[a, count:] = src[rows[0]]
                parent_rows[a, :count] = rows
                parent_rows[a, count:] = rows[0]
                level_valid[a, :count * branch] = True
                seed_index = tree_seeds[e]
                noise[a, :count * branch] = torch.randn(
                    count * branch, self.chunk_dim, device=device,
                    generator=self.tree_generators[seed_index])
            active_seeds = [tree_seeds[e] for e in active]
            rep = parent_latents.repeat_interleave(branch, dim=1)
            chunks = self.proposer.propose(rep, noise,
                                           seed_indices=active_seeds)
            zc, disc = self.model.imagine_chunk(
                rep, chunks.reshape(A, beam * branch, self.chunk_len,
                                    self.action_dim),
                seed_indices=active_seeds)
            trusted_c = self._trusted(disc, d, active_seeds) & level_valid
            unv = self.memory.unvisitedness(zc, active_seeds)
            discount = self.gamma ** (self.chunk_len * (d - 1))
            score = discount * unv * trusted_c.float() * level_valid.float()
            prev_root = prev['root']
            roots = torch.zeros(A, beam * branch, dtype=torch.long,
                                device=device)
            parents = parent_rows.repeat_interleave(branch, dim=1)
            for a, e in enumerate(active):
                roots[a] = prev_root[prev['active'].index(e)][parents[a]]
            levels.append({'z': zc, 'score': score, 'trusted': trusted_c,
                           'valid': level_valid, 'root': roots,
                           'parent': parents, 'chunk': chunks,
                           'active': active})

        # Steps 4-7 per seed, exactly the old rules. Valid rows sit at the
        # FRONT of every level's padded row space, so padded indices equal
        # keep-filtered indices and the old parent walk carries over as is.
        output = np.zeros((E, self.chunk_len, self.action_dim),
                          dtype=np.float32)
        for e in range(E):
            seed_index = tree_seeds[e]
            R = int(root_counts[e])
            crit_e = crit_all[e, :R]
            reach = levels[0]['score'][e, :R].clone()
            seed_levels = [{'score': levels[0]['score'][e, :R],
                            'root': levels[0]['root'][e, :R],
                            'parent': None, 'chunk': None,
                            'trusted': levels[0]['trusted'][e, :R]}]
            for lvl in levels[1:]:
                if e not in lvl['active']:
                    break
                a = lvl['active'].index(e)
                keep = lvl['valid'][a]
                seed_levels.append({'score': lvl['score'][a][keep],
                                    'root': lvl['root'][a][keep],
                                    'parent': lvl['parent'][a][keep],
                                    'chunk': lvl['chunk'][a][keep],
                                    'trusted': lvl['trusted'][a][keep]})
                reach.scatter_reduce_(0, seed_levels[-1]['root'],
                                      seed_levels[-1]['score'], reduce='amax')

            sigma = crit_e.std(correction=0)
            amount = amounts[tree_positions[e]]
            bonus = amount * sigma * torch.clamp(reach - 1.0, 0.0,
                                                 float(tree.reach_cap))
            final = crit_e + bonus
            exec_idx = int(torch.argmax(final))

            # Plan carry: the depth-2 chunk on the path to the best node
            # under the executed candidate, when that node is deep enough.
            best_level, best_row = 0, exec_idx
            best_score = float(seed_levels[0]['score'][exec_idx])
            for li in range(1, len(seed_levels)):
                lvl = seed_levels[li]
                mask = lvl['root'] == exec_idx
                if mask.any():
                    sc = torch.where(mask, lvl['score'],
                                     torch.full_like(lvl['score'], -1.0))
                    row = int(torch.argmax(sc))
                    if float(sc[row]) > best_score:
                        best_level, best_row, best_score = li, row, float(sc[row])
            if best_level >= 1:
                li, row = best_level, best_row
                while li > 1:
                    row = int(seed_levels[li]['parent'][row])
                    li -= 1
                self.carried[seed_index] = \
                    seed_levels[1]['chunk'][row].detach().clone()
            else:
                self.carried[seed_index] = None

            self.memory.add_online(
                seed_index,
                np.asarray(states[tree_positions[e]], dtype=np.float32),
                z0[e])

            sources = ['actor'] * n + ['bc'] * root_bc
            if R > core:
                sources.append('carried')
            self._tree_diagnostics(seed_index, seed_levels, reach, bonus,
                                   sigma, crit_e, exec_idx, sources,
                                   unv1[e, :R], best_level)
            output[e] = cands_all[e, exec_idx].cpu().numpy().reshape(
                self.chunk_len, self.action_dim)

        if timing_rows:
            if device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - t0) * 1000.0
            for seed_index in timing_rows:
                self.statistics.accumulate(seed_index, 'tree_milliseconds',
                                           elapsed)
        return output

    def _trusted(self, disagreement, depth, seed_list):
        """ (rows, nodes) disagreement against each seed's reference at this
            depth; an unmeasured reference (NaN) trusts nothing. """
        ref = self.reference[
            torch.as_tensor(seed_list, dtype=torch.long,
                            device=disagreement.device), depth - 1]
        cap = float(self.tree.trust_cap) * ref
        trusted = disagreement <= cap.unsqueeze(1)
        return trusted & torch.isfinite(cap).unsqueeze(1)

    def _tree_diagnostics(self, seed_index, seed_levels, reach, bonus, sigma,
                          crit_e, exec_idx, sources, unv1, best_level):
        accumulate = lambda key, value: self.statistics.accumulate(
            seed_index, key, float(value))
        accumulate('tree_grown_frac', 1.0)
        accumulate('reach_picked', reach[exec_idx])
        accumulate('reach_max', reach.max())
        accumulate('reach_mean', reach.mean())
        accumulate('unvisitedness_level1_mean', unv1.mean())
        accumulate('unvisitedness_deepest_mean',
                   self._deepest_unv(seed_levels))
        for li, lvl in enumerate(seed_levels):
            accumulate(f'trusted_frac_d{li + 1}', lvl['trusted'].float().mean())
        accumulate('best_depth_picked', float(best_level + 1))
        crit_arg = int(torch.argmax(crit_e))
        accumulate('pick_changed', float(exec_idx != crit_arg))
        src = sources[exec_idx]
        for name in ('actor', 'bc', 'carried'):
            accumulate(f'picked_source_{name}', float(src == name))
        accumulate('bonus_over_spread',
                   float(bonus.max()) / (abs(float(sigma)) + 1e-8))

    def _deepest_unv(self, seed_levels):
        lvl = seed_levels[-1]
        depth = len(seed_levels)
        disc = self.gamma ** (self.chunk_len * (depth - 1))
        t = lvl['trusted']
        if t.any():
            return float((lvl['score'][t] / disc).mean())
        return 0.0


class FastTreeSwitchSelector(FastTreeSelector):
    """ wm/tree_selector.py TreeSwitchSelector per seed: the same tree, the
        amount recomputed at every chunk boundary from the critic's stuck
        score, with per-seed reward/decision histories and rank windows. """

    def __init__(self, *args, switch=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert switch is not None
        self.switch = switch
        assert str(switch.signal) in ('both', 'progress', 'promise',
                                      'constant'), switch.signal
        self._progress_window = [[] for _ in range(self.num_seeds)]
        self._promise_window = [[] for _ in range(self.num_seeds)]
        self._last_reward = [None] * self.num_seeds
        self._ep_rewards = [[] for _ in range(self.num_seeds)]
        self._decisions = [[] for _ in range(self.num_seeds)]

    def _reset_episode_state(self, seed_index):
        self._last_reward[seed_index] = None
        self._ep_rewards[seed_index] = []
        self._decisions[seed_index] = []

    def _observe_rewards(self, rewards):
        for seed_index, reward in enumerate(np.asarray(rewards)):
            self._last_reward[seed_index] = float(reward)
            self._ep_rewards[seed_index].append(float(reward))

    def explore_amount(self, seed_index, critic_score_actor):
        sw = self.switch
        current_value = float(critic_score_actor.max())
        arm = 1 if self.bandits is None else self.bandits[seed_index].arm
        decisions = self._decisions[seed_index]
        ep_rewards = self._ep_rewards[seed_index]

        if self._last_reward[seed_index] is None:
            decisions.append((current_value, len(ep_rewards)))
            return 0.0

        no_progress_value = self._last_reward[seed_index] / (1.0 - self.gamma)
        expected_progress = current_value - no_progress_value

        broken_promise = 0.0
        if len(decisions) >= int(sw.lookback_chunks):
            promised, step_idx = decisions[-int(sw.lookback_chunks)]
            since = ep_rewards[step_idx:]
            delivered = sum((self.gamma ** j) * r for j, r in enumerate(since))
            delivered += (self.gamma ** len(since)) * current_value
            broken_promise = max(0.0, promised - delivered)

        progress_window = self._progress_window[seed_index]
        promise_window = self._promise_window[seed_index]
        low_progress_rank = (float(np.mean(
            [v > expected_progress for v in progress_window]))
            if progress_window else 0.0)
        broken_promise_rank = (float(np.mean(
            [v < broken_promise for v in promise_window]))
            if promise_window else 0.0)

        progress_window.append(expected_progress)
        promise_window.append(broken_promise)
        cap = int(sw.rank_window)
        if len(progress_window) > cap:
            del progress_window[:len(progress_window) - cap]
        if len(promise_window) > cap:
            del promise_window[:len(promise_window) - cap]
        decisions.append((current_value, len(ep_rewards)))

        signal = str(sw.signal)
        if signal == 'both':
            stuck = max(low_progress_rank, broken_promise_rank)
        elif signal == 'progress':
            stuck = low_progress_rank
        elif signal == 'promise':
            stuck = broken_promise_rank
        else:
            stuck = float(sw.constant_stuck)

        accumulate = self.statistics.accumulate
        accumulate(seed_index, 'switch_stuck', stuck)
        accumulate(seed_index, 'switch_expected_progress', expected_progress)
        accumulate(seed_index, 'switch_broken_promise', broken_promise)
        accumulate(seed_index, 'switch_low_progress_rank', low_progress_rank)
        accumulate(seed_index, 'switch_broken_promise_rank',
                   broken_promise_rank)
        accumulate(seed_index, 'switch_negative_progress_frac',
                   float(expected_progress < 0))

        if arm == 0:
            return 0.0
        if len(progress_window) < int(sw.min_history):
            return 0.0
        return float(self.tree.beta) * stuck
