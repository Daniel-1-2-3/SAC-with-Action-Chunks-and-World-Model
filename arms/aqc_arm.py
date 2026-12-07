""" AQC arm: Adaptive Q-Chunking (arXiv 2605.05544) wired into the shared
    loop. The agent, losses and selection live in sac_chunked/aqc_agent.py;
    this arm supplies the loop hooks:

      agent_update                 AQC's own multi-scale update on h-step
                                   replay windows, sampled with the agent's
                                   own numpy generator (the loop's shared
                                   rng is never consumed by AQC).
      step_controller              variable-length commitment execution in
                                   the online loop (the arm's selector IS
                                   the training controller, so the loop's
                                   begin_episode and log_extra hooks work
                                   unchanged).
      build_evaluation_controller  a FRESH controller per evaluation on the
                                   evaluation generator, re-seeded from
                                   (seed, step); training streams are never
                                   consumed by an evaluation.
      final_eval through aqc.final_eval_episodes (the loop's final block).

    The domain table (paper Table 5) is resolved from general.env_name by
    resolve_domain_settings; the entry points call it BEFORE the loop
    builds the replay, because chunk.chunk_len must equal the resolved
    long horizon h. """

import torch

from sac_chunked.aqc_agent import AQCAgent, AQCStepController
from sac_chunked.experiment import Arm


def resolve_domain_settings(config):
    """ (horizon, scales, expectile) for config.general.env_name from the
        aqc: domain rows. A horizon of 0, scales of [0] or expectile of
        0.0 in the aqc: block mean "take the matched row's value"; any
        explicitly set value (a CLI override such as --aqc.scales=5) wins.
        An environment matching no row raises an error naming it. """
    aqc = config.aqc
    env_name = config.general.env_name
    if env_name.startswith('cube-double'):
        row = aqc.domain_cube_double
    elif env_name.startswith('cube-triple'):
        row = aqc.domain_cube_triple
    elif env_name.startswith('cube-quadruple') and '100m' in env_name.lower():
        row = aqc.domain_cube_quadruple_100m
    else:
        raise ValueError(
            f'aqc: no domain row in configs.yaml matches environment '
            f'{env_name!r} (known: cube-double*, cube-triple*, '
            f'cube-quadruple*100m*); add a domain row or pass '
            f'--aqc.horizon/--aqc.scales/--aqc.expectile explicitly')
    horizon = int(aqc.horizon) if int(aqc.horizon) != 0 else int(row.horizon)
    scales = [int(k) for k in aqc.scales]
    if scales == [0]:
        scales = [int(k) for k in row.scales]
    expectile = float(aqc.expectile) if float(aqc.expectile) != 0.0 \
        else float(row.expectile)
    return horizon, scales, expectile


class AQCArm(Arm):
    name = 'aqc'

    def build_policy(self):
        c = self.chunk
        aqc = self.config.aqc
        agent = AQCAgent(
            repr_dim=self.obs_dim, action_dim=self.action_dim,
            horizon=self.chunk_len, scales=list(aqc.scales),
            expectile=float(aqc.expectile), device=self.device, lr=c.lr,
            hidden_dim=c.hidden_dim, num_layers=c.num_layers,
            critic_target_tau=c.critic_target_tau, ensemble=c.ensemble,
            num_samples=aqc.num_samples, flow_steps=c.flow_steps,
            q_agg=c.q_agg, optimizer=aqc.optimizer,
            weight_decay=aqc.weight_decay, target_argmax=aqc.target_argmax,
            score_normalization=aqc.score_normalization,
            score_epsilon=aqc.score_epsilon, seed=self.config.seed,
            compile_nets=c.compile_nets)
        agent.gamma = self.gamma
        return agent

    def build_selector(self):
        # The training controller doubles as the loop's "selector": it has
        # begin_episode and pop_stats, which is all the loop touches.
        return AQCStepController(self.policy, generator=self.policy.generator)

    @property
    def step_controller(self):
        return self.selector

    def build_evaluation_controller(self, step):
        self.policy.begin_evaluation(step, self.config.seed)
        return AQCStepController(self.policy,
                                 generator=self.policy.evaluation_generator)

    def describe(self):
        aqc = self.config.aqc
        return (f'{self.name}: horizon {self.chunk_len}, scales '
                f'{list(aqc.scales)}, expectile {float(aqc.expectile)}, '
                f'best-of-{aqc.num_samples}, {aqc.optimizer}, '
                f'target_argmax {aqc.target_argmax}, '
                f'score_normalization {aqc.score_normalization}')

    def agent_update(self, replay, metrics_on):
        """ The loop's agent_update hook: sample h-step windows with AQC's
            own numpy generator and run the multi-scale update. Returns
            None (no update) while the buffer is too small, matching the
            loop's contract. """
        windows = replay.sample_model_windows(
            self.chunk.batch_size, self.chunk_len, self.device,
            self.policy.numpy_generator)
        if windows is None:
            return None
        batch = {
            'obs': windows['obs'][:, 0],
            'actions': windows['action'],
            'rewards': windows['reward'][..., 0],
            'masks': windows['mask'][..., 0],
            'step_valid': windows['valid'][..., 0],
            'next_obs': windows['next_obs'],
        }
        metrics = self.policy.update(batch, metrics_on=metrics_on)
        return {f'aqc/{key}': value for key, value in metrics.items()}

    def save(self, out_dir, tag):
        path = out_dir / f'aqc_{tag}.pt'
        torch.save(self.policy.state_dict_all(), path)
        general = self.config.general
        if general.wandb_mode != 'disabled' and general.upload_checkpoints:
            try:
                import wandb
                if wandb.run is not None:
                    artifact = wandb.Artifact(
                        f'{(general.run_name or self.name)}-checkpoint',
                        type='checkpoint')
                    artifact.add_file(str(path), name=path.name)
                    wandb.log_artifact(artifact)
            except Exception as e:
                print(f'checkpoint upload failed (training continues): {e}')

    def log_extra(self):
        return self.selector.pop_stats()
