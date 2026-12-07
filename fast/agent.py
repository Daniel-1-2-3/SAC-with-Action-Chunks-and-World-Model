""" The QC-FQL chunk agent with all seeds batched into one model.

    Each network of the old ChunkAgent (sac_chunked/sac_chunk_agent.py) --
    the behaviour-cloning flow, the one-step flow, the critic ensemble and
    the target critic -- is built once per seed from the OLD module classes
    (so parameter names match old checkpoints exactly), then stacked along
    a leading seed dimension with torch.func.stack_module_state and run
    with torch.func.functional_call inside torch.func.vmap.

    The losses are the old update()'s, computed per seed with exactly the
    old reductions, then SUMMED over seeds, so each seed's gradient is
    exactly its own. The old critic-freezing trick (requires_grad toggling
    around the actor's Q term) becomes a call with detached copies of the
    critic's parameters: the actor's Q term gradient reaches only the
    one-step actor, and the critic's own loss gradient is unchanged --
    the same flow the old combined backward produced.

    One Adam per optimizer role (critic; both flows together), over the
    stacked parameters. Adam updates each element independently, so this
    equals a separate Adam per seed. All randomness (flow-matching noise
    and time, distillation noise, candidate noise) is drawn OUTSIDE vmap
    from per-seed torch.Generator objects and passed in. """

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

from helpers.sac_wm_utils import set_seed_everywhere
from sac_chunked.sac_chunk_agent import ActorVectorField, ChunkCritic


def clip_gradients_per_seed(stacked_parameters, max_norm):
    """ Per-seed global-norm gradient clipping over stacked parameters.
        A single clip_grad_norm_ over stacked tensors would couple the
        seeds through one shared norm; this computes each seed's own norm
        across all its parameter slices and scales each seed's gradients
        by its own factor (the same max_norm / (norm + 1e-6) rule
        torch.nn.utils.clip_grad_norm_ applies). Returns the per-seed
        norms, shape (seeds,). """
    tensors = [p.grad for p in stacked_parameters if p.grad is not None]
    if not tensors:
        return None
    num_seeds = tensors[0].shape[0]
    total = torch.zeros(num_seeds, device=tensors[0].device)
    for grad in tensors:
        total += grad.reshape(num_seeds, -1).pow(2).sum(dim=1)
    norms = total.sqrt()
    scale = (float(max_norm) / (norms + 1e-6)).clamp(max=1.0)
    for grad in tensors:
        grad.mul_(scale.reshape(num_seeds, *([1] * (grad.dim() - 1))))
    return norms


def stack_seed_modules(build_one, seeds):
    """ Build one module per seed (build_one(seed) -> nn.Module, already on
        the right device), stack their parameters, and return
        (base module, {name: stacked nn.Parameter}). The base is the first
        instance; functional_call never reads its own parameters. """
    modules = [build_one(seed) for seed in seeds]
    params, buffers = stack_module_state(modules)
    assert not buffers, 'these networks are parameter-only'
    stacked = {name: torch.nn.Parameter(tensor.detach().clone())
               for name, tensor in params.items()}
    return modules[0], stacked


class FastChunkAgent:
    """ All seeds' QC-FQL agents in one object. Shapes: feat (S, B, obs),
        chunks (S, B, chunk_len * action_dim), everything returned per
        seed. """

    def __init__(self, seeds, repr_dim, action_dim, chunk_len, device, lr,
                 hidden_dim, num_layers, critic_target_tau, ensemble=2,
                 alpha=300.0, flow_steps=10, q_agg='mean'):
        self.seeds = list(seeds)
        self.num_seeds = len(self.seeds)
        self.device = device
        self.action_dim = action_dim
        self.chunk_len = chunk_len
        self.chunk_dim = action_dim * chunk_len
        self.critic_target_tau = critic_target_tau
        self.alpha = alpha
        self.flow_steps = flow_steps
        self.q_agg = q_agg

        # Each seed's networks are initialised under that seed's own global
        # seeding, mirroring the old loop's set_seed_everywhere(seed) before
        # it builds the agent (the surrounding draws differ, so the initial
        # weights are seed-diverse but not bit-equal to an old run's).
        def builder(cls, *args, **kwargs):
            def build_one(seed):
                set_seed_everywhere(int(seed))
                return cls(*args, **kwargs).to(device)
            return build_one

        self.actor_bc_flow_base, self.actor_bc_flow_params = stack_seed_modules(
            builder(ActorVectorField, repr_dim, self.chunk_dim, hidden_dim,
                    num_layers, False, with_time=True), self.seeds)
        self.actor_onestep_flow_base, self.actor_onestep_flow_params = stack_seed_modules(
            builder(ActorVectorField, repr_dim, self.chunk_dim, hidden_dim,
                    num_layers, False, with_time=False), self.seeds)
        self.critic_base, self.critic_params = stack_seed_modules(
            builder(ChunkCritic, repr_dim, self.chunk_dim, hidden_dim,
                    num_layers, ensemble, True), self.seeds)
        # The target starts as a copy of the online critic, as the old
        # agent's load_state_dict at construction does.
        self.critic_target_params = {
            name: tensor.detach().clone()
            for name, tensor in self.critic_params.items()}

        self.actor_opt = torch.optim.Adam(
            list(self.actor_bc_flow_params.values())
            + list(self.actor_onestep_flow_params.values()), lr=lr,
            fused=device.type == 'cuda')
        self.critic_opt = torch.optim.Adam(
            list(self.critic_params.values()), lr=lr,
            fused=device.type == 'cuda')

        self.generators = [torch.Generator(device=device) for _ in self.seeds]
        for generator, seed in zip(self.generators, self.seeds):
            generator.manual_seed(int(seed) + 7777)

        # vmapped forwards over the seed dimension
        self._critic_fn = vmap(
            lambda p, feat, chunk: functional_call(self.critic_base, p, (feat, chunk)))
        self._onestep_fn = vmap(
            lambda p, feat, noise: functional_call(
                self.actor_onestep_flow_base, p, (feat, noise)))
        self._bc_flow_fn = vmap(
            lambda p, feat, x, t: functional_call(
                self.actor_bc_flow_base, p, (feat, x, t)))

    # ------------------------------------------------------------- helpers

    def noise(self, batch, seed_indices=None):
        """ (seeds, batch, chunk_dim) standard normal, one generator per
            seed, drawn outside vmap. seed_indices restricts the draw (and
            the generator consumption) to those seeds. """
        generators = self.generators if seed_indices is None else \
            [self.generators[int(i)] for i in seed_indices]
        return torch.stack([
            torch.randn(batch, self.chunk_dim, device=self.device, generator=g)
            for g in generators])

    def sliced(self, params, seed_indices):
        """ A view of stacked parameters restricted to some seeds. """
        if seed_indices is None:
            return params
        index = torch.as_tensor(seed_indices, dtype=torch.long,
                                device=self.device)
        return {name: tensor[index] for name, tensor in params.items()}

    def _agg(self, qs):
        """ qs (seeds, ensemble, batch, 1) -> (seeds, batch, 1), the old
            q_agg rule. """
        return qs.min(dim=1).values if self.q_agg == 'min' else qs.mean(dim=1)

    def critic(self, feat, chunk, detach_parameters=False, target=False):
        params = self.critic_target_params if target else self.critic_params
        if detach_parameters:
            params = {k: v.detach() for k, v in params.items()}
        return self._critic_fn(params, feat, chunk)

    def compute_flow_actions(self, feat, noises, seed_indices=None):
        """ The old Euler integration of the behaviour flow, batched over
            seeds: flow_steps steps on the grid t = i / flow_steps, one clip
            at the end. Used detached (the old method is no_grad). """
        params = self.sliced(self.actor_bc_flow_params, seed_indices)
        params = {k: v.detach() for k, v in params.items()}
        chunk = noises
        for i in range(self.flow_steps):
            t = torch.full((*chunk.shape[:-1], 1), i / self.flow_steps,
                           device=chunk.device, dtype=chunk.dtype)
            chunk = chunk + self._bc_flow_fn(params, feat, chunk, t) / self.flow_steps
        return torch.clamp(chunk, -1.0, 1.0)

    def sample_chunk(self, feat, noises=None, seed_indices=None):
        """ One pass through the one-step policy, clipped: (S, B, chunk_dim). """
        if noises is None:
            noises = self.noise(feat.shape[1], seed_indices)
        params = self.sliced(self.actor_onestep_flow_params, seed_indices)
        return torch.clamp(
            self._onestep_fn({k: v.detach() for k, v in params.items()},
                             feat, noises), -1.0, 1.0)

    @torch.no_grad()
    def chunk_target_values(self, next_feats, noises=None):
        """ The old chunk_target_values per seed: the target critic scored
            on the chunk the one-step policy takes, aggregated with q_agg. """
        next_chunk = self.sample_chunk(next_feats, noises)
        return self._agg(self.critic(next_feats, next_chunk, target=True))

    @torch.no_grad()
    def score_candidates(self, feat, n, noises=None, source='actor',
                         seed_indices=None):
        """ The old selector's candidate draw and critic scoring: feat
            (S, obs) one state per seed (S = len(seed_indices) when a subset
            of seeds is deciding). Returns
            (cands (S, n, chunk_dim), qs (S, E, n, 1), critic_score (S, n)).

            Each seed is scored in its own fixed-shape call: the critic's
            batched kernel rounds the last bit differently depending on how
            many seeds share the call, and selection must give seed s the
            same scores whether it decides alone or alongside other seeds
            (a near-tie argmax flipping on that bit would change the chosen
            chunk and fork the whole run). """
        if seed_indices is None:
            seed_indices = list(range(self.num_seeds))
        if noises is None:
            noises = self.noise(n, seed_indices)
        cands, qs, scores = [], [], []
        for position, seed in enumerate(seed_indices):
            feat_n = feat[position:position + 1].unsqueeze(1).expand(-1, n, -1)
            noise = noises[position:position + 1]
            if source == 'bc':
                cand = self.compute_flow_actions(feat_n, noise,
                                                 seed_indices=[seed])
            else:
                cand = self.sample_chunk(feat_n, noise, seed_indices=[seed])
            q = self._critic_fn(self.sliced(self.critic_params, [seed]),
                                feat_n, cand)
            cands.append(cand)
            qs.append(q)
            scores.append(self._agg(q).squeeze(-1))
        return torch.cat(cands), torch.cat(qs), torch.cat(scores)

    @torch.no_grad()
    def act_best_of_n(self, feat, n, noises=None, source='actor',
                      seed_indices=None):
        """ Critic best-of-N over candidates, per seed: feat (S, obs) ->
            chunks (S, chunk_len, action_dim) and the per-seed pick index. """
        cands, _, critic_score = self.score_candidates(feat, n, noises, source,
                                                       seed_indices)
        pick = torch.argmax(critic_score, dim=1)
        rows = torch.arange(feat.shape[0], device=feat.device)
        chosen = cands[rows, pick]
        return chosen.reshape(feat.shape[0], self.chunk_len, self.action_dim), pick

    @torch.no_grad()
    def act_best_of_n_grouped(self, feat, n, seed_indices=None, noises=None):
        """ Best-of-N for MANY states per seed at once (parallel
            evaluation): feat (S, M, obs) -> chunks (S, M, chunk_dim)
            reshaped to (S, M, chunk_len, action_dim). State m's candidates
            sit at rows m*n:(m+1)*n of the (S, M*n, chunk_dim) noise. Pass
            `noises` during evaluation so the training generators are not
            consumed (their consumption would then depend on which other
            seeds share the wave, breaking per-seed reproducibility). """
        S, M, obs_dim = feat.shape
        if noises is None:
            generators = self.generators if seed_indices is None else \
                [self.generators[int(i)] for i in seed_indices]
            noises = torch.stack([
                torch.randn(M * n, self.chunk_dim, device=self.device,
                            generator=g)
                for g in generators])
        feat_n = feat.unsqueeze(2).expand(S, M, n, obs_dim).reshape(S, M * n, obs_dim)
        cands = self.sample_chunk(feat_n, noises, seed_indices=seed_indices)
        qs = self._critic_fn(self.sliced(self.critic_params, seed_indices),
                             feat_n, cands)
        score = self._agg(qs).squeeze(-1).reshape(S, M, n)
        pick = torch.argmax(score, dim=2)                      # (S, M)
        cands = cands.reshape(S, M, n, self.chunk_dim)
        chosen = torch.gather(
            cands, 2, pick[..., None, None].expand(S, M, 1, self.chunk_dim))
        return chosen.squeeze(2).reshape(S, M, self.chunk_len, self.action_dim)

    @torch.no_grad()
    def chunk_diversity(self, feat, n_samples=8):
        """ The old chunk_diversity per seed: spread across noise draws at
            the same states. feat (S, B, obs) -> (S,) tensor. """
        sub = feat[:, :min(256, feat.shape[1])]
        chunks = torch.stack([self.sample_chunk(sub) for _ in range(n_samples)])
        return chunks.std(dim=0).mean(dim=(1, 2))

    # ------------------------------------------------------------- training

    def update(self, feat, chunk, target_Q, valid, bc_feat, bc_chunk,
               bc_valid, flow_noise, flow_time, distill_noise):
        """ The old ChunkAgent.update, per seed and summed. All inputs carry
            a leading seed dimension; the three random tensors are the
            draws the old update makes internally (z0, t, noises), drawn by
            the caller from per-seed generators.

            Returns a dictionary of per-seed GPU tensors with the old
            metric names. No .item() and no .cpu() here -- the logging
            layer pulls metrics on logging steps only. """
        target_Q = target_Q.detach()
        critic_params_detached = {k: v.detach() for k, v in self.critic_params.items()}
        bc_params = self.actor_bc_flow_params
        onestep_params = self.actor_onestep_flow_params

        def per_seed_losses(cparams, cparams_det, bparams, oparams,
                            feat, chunk, target_Q, valid, bc_feat, bc_chunk,
                            bc_valid, z0, t_rand, noises):
            # --- critic loss, the old exact reduction
            qs = functional_call(self.critic_base, cparams, (feat, chunk))
            sq = (qs - target_Q.unsqueeze(0)) ** 2          # (E, B, 1)
            critic_loss = (valid * sq).mean()

            # --- behaviour-cloning flow loss (the old bc_flow_loss)
            x_t = (1.0 - t_rand) * z0 + t_rand * bc_chunk
            vel = bc_chunk - z0
            pred = functional_call(self.actor_bc_flow_base, bparams,
                                   (bc_feat, x_t, t_rand))
            bc_sq = (pred - vel) ** 2
            # Masked per position inside the chunk, then a plain mean over
            # all elements including the masked ones -- the old rule.
            bc_sq = bc_sq.reshape(-1, self.chunk_len, self.action_dim) \
                * bc_valid[..., None]
            bc_flow_loss = bc_sq.mean()

            # --- distillation: the flow target has no graph (old: no_grad)
            flow_chunk = noises
            for i in range(self.flow_steps):
                t_grid = torch.full((flow_chunk.shape[0], 1), i / self.flow_steps,
                                    device=flow_chunk.device, dtype=flow_chunk.dtype)
                vel_i = functional_call(
                    self.actor_bc_flow_base,
                    {k: v.detach() for k, v in bparams.items()},
                    (feat, flow_chunk, t_grid))
                flow_chunk = flow_chunk + vel_i / self.flow_steps
            target_flow_chunk = torch.clamp(flow_chunk, -1.0, 1.0).detach()
            actor_chunk = functional_call(self.actor_onestep_flow_base, oparams,
                                          (feat, noises))
            distill_loss = ((actor_chunk - target_flow_chunk) ** 2).mean()

            # --- Q term on the CLIPPED chunk, critic parameters detached so
            # its gradient reaches the one-step actor only
            clipped = torch.clamp(actor_chunk, -1.0, 1.0)
            q_all = functional_call(self.critic_base, cparams_det, (feat, clipped))
            q = q_all.min(dim=0).values if self.q_agg == 'min' else q_all.mean(dim=0)
            q_loss = -q.mean()
            actor_loss = bc_flow_loss + self.alpha * distill_loss + q_loss

            aux = (qs.detach(), sq.detach(), q.detach(),
                   actor_chunk.detach(), target_flow_chunk, bc_sq.detach())
            return critic_loss, actor_loss, aux

        critic_losses, actor_losses, aux = vmap(per_seed_losses)(
            self.critic_params, critic_params_detached, bc_params,
            onestep_params, feat, chunk, target_Q, valid, bc_feat, bc_chunk,
            bc_valid, flow_noise, flow_time, distill_noise)

        # Sum, don't average: each seed's gradient is exactly its own.
        total = critic_losses.sum() + actor_losses.sum()
        self.critic_opt.zero_grad(set_to_none=True)
        self.actor_opt.zero_grad(set_to_none=True)
        total.backward()
        self.critic_opt.step()
        self.actor_opt.step()

        # Metrics are reduced OUTSIDE the vmapped region, one seed at a
        # time on slices whose shapes do not depend on how many seeds are
        # stacked: a reduction inside vmap runs as one batched kernel whose
        # tiling, and so last-bit rounding, depends on the stack size. That
        # never changes gradients (a sum's or mean's gradient is the same
        # whatever order the forward added in), but it made a seed's LOGGED
        # curves differ at the last float32 bit between 1-seed and 3-seed
        # runs. Reducing each seed's slice separately keeps a seed's logged
        # numbers identical whatever co-seeds run beside it.
        qs_a, sq_a, q_a, actor_chunk_a, target_flow_a, bc_sq_a = aux
        per_seed = [
            self._loss_metrics(qs_a[s], sq_a[s], target_Q[s], valid[s],
                               q_a[s], actor_chunk_a[s], target_flow_a[s],
                               bc_sq_a[s])
            for s in range(qs_a.shape[0])]
        return {key: torch.stack([m[key] for m in per_seed])
                for key in per_seed[0]}

    def _loss_metrics(self, qs, sq, target_Q, valid, q, actor_chunk,
                      target_flow_chunk, bc_sq):
        """ The old update()'s metric dictionary for ONE seed, recomputed
            from that seed's unreduced (already detached) tensors after
            vmap. Same names and same arithmetic as the old engine; the
            scalar losses are re-reduced here so their logged values do
            not depend on the number of stacked seeds. """
        critic_loss = (valid * sq).mean()
        bc_flow_loss = bc_sq.mean()
        distill_loss = ((actor_chunk - target_flow_chunk) ** 2).mean()
        q_loss = -q.mean()
        actor_loss = bc_flow_loss + self.alpha * distill_loss + q_loss
        q_mean = qs.mean(0)
        spread = qs.std(0)
        flow_divisor = bc_flow_loss + self.alpha * distill_loss
        clipped = torch.clamp(actor_chunk, -1.0, 1.0)
        chunk_3d = clipped.reshape(-1, self.chunk_len, self.action_dim)
        return {
            'critic_loss': critic_loss,
            'critic_target_q': target_Q.mean(),
            'critic_q': q_mean.mean(),
            'diagnosis/critic_q_max': q_mean.max(),
            'diagnosis/critic_q_min': q_mean.min(),
            'diagnosis/critic_ensemble_spread': spread.mean(),
            'diagnosis/critic_target_q_range': target_Q.max() - target_Q.min(),
            'diagnosis/critic_mse_real': sq.mean(),
            'diagnosis/critic_spread_real': spread.mean(),
            'diagnosis/critic_calibration':
                spread.mean() / (sq.mean().sqrt() + 1e-8),
            'diagnosis/critic_q_real': q_mean.mean(),
            'diagnosis/critic_target_q_real': target_Q.mean(),
            'actor_loss': actor_loss,
            'bc_flow_loss': bc_flow_loss,
            'distill_loss': distill_loss,
            'actor_q_term': q_loss,
            'diagnosis/actor_bc_share':
                flow_divisor / (q_loss.abs() + flow_divisor).clamp_min(1e-8),
            'diagnosis/actor_chunk_abs_mean': clipped.abs().mean(),
            'diagnosis/actor_chunk_clip_frac':
                (actor_chunk.abs() > 1.0).float().mean(),
            'diagnosis/actor_bc_gap':
                (actor_chunk - target_flow_chunk).abs().mean(),
            'diagnosis/actor_intra_chunk_jerk':
                (chunk_3d[:, 1:] - chunk_3d[:, :-1]).abs().mean(),
        }

    def update_target(self):
        """ The old polyak update, elementwise on the stacked target. """
        with torch.no_grad():
            for name, target in self.critic_target_params.items():
                target.mul_(1.0 - self.critic_target_tau).add_(
                    self.critic_target_tau * self.critic_params[name])

    # ----------------------------------------------------------- checkpoints

    def state_dict_all(self, seed_index):
        """ One seed's checkpoint in the OLD format (the old parameter
            names, no seed dimension), so it loads into the old
            ChunkAgent.load_state_dict_all unchanged. """
        slice_of = lambda params: {name: tensor[seed_index].detach().cpu().clone()
                                   for name, tensor in params.items()}
        return {
            'actor_bc_flow': slice_of(self.actor_bc_flow_params),
            'actor_onestep_flow': slice_of(self.actor_onestep_flow_params),
            'critic': slice_of(self.critic_params),
            'critic_target': slice_of(self.critic_target_params),
        }

    def load_state_dict_all(self, seed_index, state):
        """ Load one seed's slice from an old-format checkpoint. """
        with torch.no_grad():
            pairs = (('actor_bc_flow', self.actor_bc_flow_params),
                     ('actor_onestep_flow', self.actor_onestep_flow_params),
                     ('critic', self.critic_params),
                     ('critic_target', self.critic_target_params))
            for key, params in pairs:
                for name, tensor in params.items():
                    tensor[seed_index] = state[key][name].to(self.device)
