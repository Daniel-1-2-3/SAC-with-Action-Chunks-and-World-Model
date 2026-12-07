""" AQC + world-model reconsideration arm. AQC's TRAINING is exactly the
    AQC arm's (same losses, same generators, bit-identical with the
    triggers disabled -- check W1); only how chunks are EXECUTED changes,
    through the ReconsideringCommitmentController.

    The world model (TDMPC2Model, wm.num_dyn dynamics heads) trains as
    before on replay windows every tdmpc.train_every steps, in the offline
    phase too, so it is calibrated when online starts. The proposer copies
    AQC's behaviour policy from detached latents (same noise, full h-step
    chunk) every model update. Both use their own generators: the world
    model's window sampling, calibration draws and tail noise never touch
    AQC's streams (seed offsets below), and the proposer's training noise
    comes through a facade that draws from the world model's generator
    while the TARGET stays AQC's behaviour policy exactly (check L10).

    Calibration (absolute, offline-only -- the brief's Part 5.5) runs
    every wm.calibrate_every model updates, at update counts
    1, 1 + calibrate_every, ...: the first calibration happens immediately
    so the thresholds exist from the start, self-consistently (an
    untrained model's 99th percentile of its own offline surprise is
    still the right reference for that model). """

import numpy as np
import torch

from arms.aqc_arm import AQCArm
from sac_chunked.aqc_wm_execution import (
    ReconsideringCommitmentController,
    WorldModelMonitor,
)
from tdmpc.agent import TDMPC2Model
from wm.chunk_proposer import ChunkProposer

# Fixed offsets separating the world model's streams from AQC's (which
# are seeded from --seed directly). Spelled out so the separation is
# auditable.
WORLD_MODEL_NUMPY_SEED_OFFSET = 20177
WORLD_MODEL_TORCH_SEED_OFFSET = 30211


class ProposerPolicyFacade:
    """ chunk_proposer.train_step's policy interface (noise(batch) and
        compute_flow_actions), with the noise drawn from the WORLD MODEL's
        generator so AQC's training streams are never consumed, while the
        target remains AQC's behaviour policy exactly. """

    def __init__(self, agent, generator):
        self.agent = agent
        self.generator = generator

    def noise(self, batch):
        return self.agent.noise(batch, self.generator)

    def compute_flow_actions(self, feat, noises):
        return self.agent.compute_flow_actions(feat, noises)


class AQCWorldModelArm(AQCArm):
    name = 'aqc_wm'

    def build_model(self):
        wm = self.config.wm
        seed = int(self.config.seed)
        self.world_model_numpy_generator = np.random.default_rng(
            seed + WORLD_MODEL_NUMPY_SEED_OFFSET)
        self.world_model_generator = torch.Generator(device=self.device)
        self.world_model_generator.manual_seed(
            seed + WORLD_MODEL_TORCH_SEED_OFFSET)
        self.world_model_evaluation_generator = torch.Generator(
            device=self.device)
        self.world_model_evaluation_generator.manual_seed(
            seed + WORLD_MODEL_TORCH_SEED_OFFSET)
        self.model = TDMPC2Model(self.obs_dim, self.action_dim, self.device,
                                 self.config.tdmpc, self.gamma,
                                 chunk_len=self.chunk_len,
                                 num_dyn=wm.num_dyn)
        self.proposer = ChunkProposer(
            self.config.tdmpc.latent_dim, self.chunk_len * self.action_dim,
            self.device, hidden=wm.proposer_hidden, lr=wm.proposer_lr,
            compile_nets=self.config.tdmpc.compile_nets)
        self.monitor = WorldModelMonitor(
            self.model, self.chunk_len,
            planned_checkpoints=wm.planned_checkpoints,
            surprise=wm.surprise,
            calibration_percentile=wm.calibration_percentile,
            calibration_samples=wm.calibration_samples,
            numpy_generator=self.world_model_numpy_generator)
        self._model_updates = 0
        return self.model

    def build_selector(self):
        return ReconsideringCommitmentController(
            self.policy, self.monitor, self.proposer, self.config.wm.tail,
            tail_generator=self.world_model_generator,
            generator=self.policy.generator)

    def build_evaluation_controller(self, step):
        # Evaluation generators for AQC, the world model and the proposer
        # are all re-seeded from (seed, step), so an evaluation consumes
        # no training randomness anywhere (checks L9, W1 fairness).
        seed = int(self.config.seed)
        self.policy.begin_evaluation(step, seed)
        self.world_model_evaluation_generator.manual_seed(
            (seed * 1000003 + int(step)
             + WORLD_MODEL_TORCH_SEED_OFFSET) % (2 ** 63))
        return ReconsideringCommitmentController(
            self.policy, self.monitor, self.proposer, self.config.wm.tail,
            tail_generator=self.world_model_evaluation_generator,
            generator=self.policy.evaluation_generator)

    def extra_evaluations(self, step):
        """ Every wm.eval_plain_every steps (the first evaluation always,
            then whenever that many steps have passed since the last
            plain pass -- evaluation steps need not be multiples of the
            interval), the same networks under PLAIN AQC execution
            (eval_plain/), separating better data collection from better
            execution. Re-seeds the evaluation generator again, so this
            pass is independent of the main one. """
        from sac_chunked.aqc_agent import AQCStepController
        last = getattr(self, '_last_plain_evaluation_step', None)
        if last is not None \
                and int(step) - last < int(self.config.wm.eval_plain_every):
            return []
        self._last_plain_evaluation_step = int(step)
        self.policy.begin_evaluation(step, int(self.config.seed))
        controller = AQCStepController(
            self.policy, generator=self.policy.evaluation_generator)
        return [('eval_plain', controller)]

    def describe(self):
        wm = self.config.wm
        return (f'{super().describe()} + world-model reconsideration '
                f'(planned_checkpoints {bool(wm.planned_checkpoints)}, '
                f'surprise {bool(wm.surprise)}, tail {wm.tail}, '
                f'{wm.num_dyn} dynamics heads, percentile '
                f'{wm.calibration_percentile})')

    def model_update(self, replay, metrics_on):
        t = self.config.tdmpc
        windows = replay.sample_model_windows(
            t.batch_size, t.horizon, self.device,
            self.world_model_numpy_generator, online_frac=t.online_frac)
        if windows is None:
            return {}
        metrics = self.model.update(
            windows['obs'], windows['next_obs'], windows['action'],
            windows['reward'], windows['mask'], windows['valid'],
            metrics_on=metrics_on)
        facade = ProposerPolicyFacade(self.policy, self.world_model_generator)
        proposer_loss = self.proposer.train_step(
            facade, self.model, windows['obs'][:, 0])
        self._model_updates += 1
        if (self._model_updates - 1) \
                % int(self.config.wm.calibrate_every) == 0:
            self.monitor.calibrate(replay)
        if not metrics_on:
            return {}
        metrics = dict(metrics)
        metrics['proposer_loss'] = proposer_loss
        metrics.update(self.monitor.stats())
        return metrics

    def log_extra(self):
        out = self.selector.pop_stats()
        lengths = getattr(self.selector, '_last_popped_lengths', None)
        if lengths:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({'commit/realized_commitment_histogram':
                               wandb.Histogram(lengths)}, commit=False)
            except Exception:
                pass
        return out

    def save(self, out_dir, tag):
        super().save(out_dir, tag)
        state = self.model.state_dict_all()
        state['proposer'] = self.proposer.state_dict()
        state['calibration'] = {
            'surprise_threshold': self.monitor.surprise_threshold,
            'disagreement_thresholds': self.monitor.disagreement_thresholds,
            'surprise_exceed_rate_offline':
                self.monitor.surprise_exceed_rate_offline,
        }
        path = out_dir / f'model_{tag}.pt'
        torch.save(state, path)
        general = self.config.general
        if general.wandb_mode != 'disabled' and general.upload_checkpoints:
            try:
                import wandb
                if wandb.run is not None:
                    artifact = wandb.Artifact(
                        f'{(general.run_name or self.name)}-model-checkpoint',
                        type='checkpoint')
                    artifact.add_file(str(path), name=path.name)
                    wandb.log_artifact(artifact)
            except Exception as e:
                print(f'model checkpoint upload failed (training continues): {e}')

    def load_model_state(self, state):
        """ The quick test's loader: model, proposer and calibration. """
        self.model.load_state_dict_all(state)
        if 'proposer' in state:
            self.proposer.load_state_dict(state['proposer'])
        calibration = state.get('calibration')
        if calibration:
            self.monitor.surprise_threshold = \
                calibration['surprise_threshold']
            self.monitor.disagreement_thresholds = \
                calibration['disagreement_thresholds']
            self.monitor.surprise_exceed_rate_offline = \
                calibration['surprise_exceed_rate_offline']
