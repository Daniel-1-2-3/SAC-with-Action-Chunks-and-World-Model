""" One training step as one compiled function: sample batches for all
    seeds -> compute targets -> compute losses -> backward -> optimizer
    steps -> target-network update.

    Everything that changes per step (start indices, the three noise
    tensors the losses consume, the bootstrap noise) is drawn OUTSIDE the
    compiled region from the per-seed generators and passed in with fixed
    shapes, so the step can be captured. No .item() and no .cpu() inside
    the step: metrics come back as GPU tensors and the logging layer pulls
    them on logging steps only, in one transfer.

    Compile modes, tried in the brief's order on CUDA:
    'reduce-overhead' (CUDA graphs through torch.compile), then
    'max-autotune-no-cudagraphs', then 'default', then eager. A mode that
    raises at its first invocation falls back to the next automatically
    and the chosen mode is recorded in `active_mode`. On a machine without
    CUDA the graph modes do not apply and the ladder starts at 'default'.
    Manual torch.cuda.CUDAGraph capture (the brief's option 2) is NOT
    implemented: it cannot be exercised or validated on a machine without
    a GPU, and shipping an untestable capture path would be worse than
    falling back to the documented torch.compile ladder. """

import torch

CUDA_LADDER = ('reduce-overhead', 'max-autotune-no-cudagraphs', 'default', 'off')
CPU_LADDER = ('default', 'off')


class FastUpdateStep:
    """ The QC-FQL update for every seed, one call per environment step.
        Mirrors the old agent_update in sac_chunked/experiment.py: sample
        chunk transitions, form the critic target
        reward + gamma^h * mask * Q_target(s', one-step chunk), run the
        agent's update, then the polyak target update. """

    def __init__(self, agent, replay, batch_size, gamma, compile_mode='default'):
        self.agent = agent
        self.replay = replay
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.gamma_h = float(gamma) ** agent.chunk_len
        self.requested_mode = compile_mode
        ladder = CUDA_LADDER if agent.device.type == 'cuda' else CPU_LADDER
        if compile_mode in ladder:
            ladder = ladder[ladder.index(compile_mode):]
        elif compile_mode != 'off':
            ladder = ('default', 'off') if agent.device.type != 'cuda' else ladder
        else:
            ladder = ('off',)
        self._ladder = list(ladder)
        self.active_mode = self._ladder[0]
        self._compiled = self._build(self.active_mode)

    def _build(self, mode):
        if mode == 'off':
            return self._raw_step
        return torch.compile(self._raw_step, mode=mode, fullgraph=False)

    def _raw_step(self, starts, flow_noise, flow_time, distill_noise,
                  target_noise):
        batch = self.replay.sample_chunks(self.batch_size, self.gamma,
                                          starts=starts)
        obs, chunks, reward, mask, valid, step_valid, next_obs = batch
        with torch.no_grad():
            targets = reward + self.gamma_h * mask * \
                self.agent.chunk_target_values(next_obs, target_noise)
        metrics = self.agent.update(
            obs, chunks, targets, valid, bc_feat=obs, bc_chunk=chunks,
            bc_valid=step_valid, flow_noise=flow_noise, flow_time=flow_time,
            distill_noise=distill_noise)
        self.agent.update_target()
        # The old agent_update's batch extras, per seed (GPU tensors).
        metrics['mean_chunk_reward'] = reward.mean(dim=(1, 2))
        metrics['mean_chunk_mask'] = mask.mean(dim=(1, 2))
        metrics['valid_frac'] = valid.mean(dim=(1, 2))
        metrics['diagnosis/batch_reward_max'] = reward.amax(dim=(1, 2))
        return metrics

    def draw_randomness(self):
        """ The per-step random tensors, in a fixed order per seed from its
            generator: start indices, flow-matching noise and time,
            distillation noise, bootstrap noise. The tests inject these
            directly into _raw_step instead. """
        agent, B = self.agent, self.batch_size
        starts = self.replay._starts(B, agent.chunk_len)
        flow_noise = agent.noise(B)
        flow_time = torch.stack([
            torch.rand(B, 1, device=agent.device, generator=g)
            for g in agent.generators])
        distill_noise = agent.noise(B)
        target_noise = agent.noise(B)
        return starts, flow_noise, flow_time, distill_noise, target_noise

    def __call__(self):
        if self.replay._size_floor <= self.agent.chunk_len:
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
                print(f'[compile] step mode {self.active_mode!r} failed '
                      f'({type(error).__name__}: {error}); falling back to '
                      f'{fallen!r}')
                self.active_mode = fallen
                self._compiled = self._build(fallen)
