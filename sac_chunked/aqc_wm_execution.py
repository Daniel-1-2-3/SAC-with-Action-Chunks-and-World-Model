""" The world-model extension of AQC's execution (the brief's Part 5).

    Division of labour, and the whole point: the world model decides WHEN
    a commitment should be reconsidered; AQC's own critics decide WHAT to
    do then. The world model never estimates values and never ranks
    candidates (that was measured unreliable in this project -- it cannot
    resolve near-identical chunks); it only predicts short-range dynamics
    from real states, which was measured as honest.

    Two triggers, both compared against ABSOLUTE thresholds calibrated
    only on the fixed offline dataset (replay indices [0, offline_size)),
    never on online data and never on the agent's own recent decisions. An
    earlier switch in this project ranked states against the agent's own
    recent history; a rank always spreads 0 to 1, so it fired at a fixed
    fraction of decisions forever and made success decline late in
    training. Absolute offline thresholds cannot do that: on transitions
    as predictable as typical offline data they fire about
    (100 - percentile)%, on transitions the model predicts perfectly they
    never fire, and nothing renormalizes a rate (check L4 proves the test
    suite catches the old flaw).

      planned checkpoint  right after AQC picks (k*, chunk), imagine the
                          chunk's first k* actions from the encoded real
                          state (ensemble-mean path); the first imagined
                          step i (1 to k*-1) whose ensemble disagreement
                          exceeds the offline threshold FOR DEPTH i is
                          where execution stops to reconsider. One
                          threshold per depth (check L8); no step over its
                          threshold means no checkpoint.
      surprise            after each real step that is not at the end of
                          the commitment, the distance between the
                          ensemble-mean one-step prediction and the
                          encoded real observation; above the offline
                          threshold means reconsider now. The distance is
                          the L2 norm, this project's latent-drift
                          convention.

    At a reconsideration j steps into the chunk (1 <= j < h): 32 fresh
    behaviour-policy chunks (AQC's generator) plus ONE continuation
    candidate -- the not-yet-executed actions of the current chunk
    (positions j to h-1) with a tail of j actions (wm.tail: proposer |
    repeat | none) that makes it scorable at full length. AQC's normal
    rule scores all of them. The tail is NEVER executed (check L7): a
    continuation win at scale k executes min(k, h - j) more REAL actions,
    then a normal AQC decision follows. A fresh win starts a new chunk,
    monitored as usual. Triggers stay active inside commitments that came
    from a reconsideration. The continuation exists only at
    reconsiderations, and reconsideration never happens at step 0 or at
    the end of a commitment. """

import numpy as np
import torch

from sac_chunked.aqc_agent import AQCStepController


class WorldModelMonitor:
    """ Owns the thresholds and the trigger decisions. fit_thresholds is
        separated from the replay sampling so L4 can drive it with
        synthetic distributions. """

    def __init__(self, model, horizon, planned_checkpoints, surprise,
                 calibration_percentile, calibration_samples,
                 numpy_generator):
        self.model = model
        self.horizon = int(horizon)
        self.planned_checkpoints_on = bool(planned_checkpoints)
        self.surprise_on = bool(surprise)
        self.calibration_percentile = float(calibration_percentile)
        self.calibration_samples = int(calibration_samples)
        self.numpy_generator = numpy_generator
        # None until the first calibration: no trigger can fire before
        # the offline thresholds exist.
        self.surprise_threshold = None
        self.disagreement_thresholds = None   # index i-1 holds depth i
        self.surprise_exceed_rate_offline = float('nan')

    @property
    def active(self):
        return self.planned_checkpoints_on or self.surprise_on

    def fit_thresholds(self, surprise_samples, disagreement_samples):
        """ surprise_samples: (n,) one-step surprises on offline data.
            disagreement_samples: (n, horizon), column i-1 the ensemble
            disagreement at imagined depth i on offline windows. Each
            threshold is that column's calibration_percentile. """
        self.surprise_threshold = float(np.percentile(
            np.asarray(surprise_samples), self.calibration_percentile))
        disagreement_samples = np.asarray(disagreement_samples)
        self.disagreement_thresholds = [
            float(np.percentile(disagreement_samples[:, depth - 1],
                                self.calibration_percentile))
            for depth in range(1, self.horizon + 1)]

    def surprise_trigger(self, surprise_value):
        if not self.surprise_on or self.surprise_threshold is None:
            return False
        return float(surprise_value) > self.surprise_threshold

    def planned_checkpoint(self, step_disagreements):
        """ step_disagreements: the imagined disagreement at depths
            1..len(...). Returns the first depth whose value exceeds THAT
            depth's threshold (check L8), or None. """
        if not self.planned_checkpoints_on \
                or self.disagreement_thresholds is None:
            return None
        for depth, value in enumerate(step_disagreements, start=1):
            if float(value) > self.disagreement_thresholds[depth - 1]:
                return depth
        return None

    # ------------------------------------------------------- calibration

    def _inside_episode_indices(self, replay, count):
        """ Offline transition indices whose step is not an episode end,
            drawn with the monitor's own generator. """
        chosen = []
        while len(chosen) < count:
            draw = self.numpy_generator.integers(
                0, replay.offline_size, size=count)
            keep = draw[replay.terminal[draw, 0] == 0.0]
            chosen.extend(keep.tolist())
        return np.asarray(chosen[:count])

    def _window_starts(self, replay, count):
        """ Offline starts of horizon-long windows that do not cross an
            episode boundary (no terminal before the window's last
            position). """
        high = replay.offline_size - self.horizon + 1
        chosen = []
        while len(chosen) < count:
            draw = self.numpy_generator.integers(0, high, size=count)
            spans = replay.terminal[
                draw[:, None] + np.arange(self.horizon - 1)[None, :], 0]
            keep = draw[spans.max(axis=1) == 0.0]
            chosen.extend(keep.tolist())
        return np.asarray(chosen[:count])

    @torch.no_grad()
    def calibrate(self, replay):
        """ Absolute thresholds from the FIXED offline dataset only, with
            the world model in evaluation mode (it is, outside its own
            update; asserted, since calibrating a net with active dropout
            was one of this project's past mistakes). Also measures
            surprise_exceed_rate_offline on a FRESH offline sample --
            about (100 - percentile)% by construction, a sanity value. """
        assert not self.model.net.training, \
            'calibration requires the world model in evaluation mode'
        if replay.offline_size < self.horizon + 2:
            return
        device = self.model.device
        count = self.calibration_samples
        to = lambda x: torch.as_tensor(x, device=device).float()

        def one_step_surprises(indices):
            z = self.model.encode(to(replay.obs[indices]))
            predicted, _ = self.model._step(z, to(replay.action[indices]))
            actual = self.model.encode(to(replay.next_obs[indices]))
            return (predicted - actual).pow(2).sum(-1).sqrt().cpu().numpy()

        surprises = one_step_surprises(
            self._inside_episode_indices(replay, count))

        starts = self._window_starts(replay, count)
        z = self.model.encode(to(replay.obs[starts]))
        disagreements = np.zeros((len(starts), self.horizon))
        for depth in range(1, self.horizon + 1):
            action = to(replay.action[starts + depth - 1])
            z, head_variance = self.model._step(z, action)
            disagreements[:, depth - 1] = \
                head_variance.squeeze(-1).cpu().numpy()

        self.fit_thresholds(surprises, disagreements)
        fresh = one_step_surprises(self._inside_episode_indices(replay, count))
        self.surprise_exceed_rate_offline = float(
            (fresh > self.surprise_threshold).mean())

    def stats(self):
        out = {}
        if self.surprise_threshold is not None:
            out['commit/surprise_threshold'] = self.surprise_threshold
            out['commit/surprise_exceed_rate_offline'] = \
                self.surprise_exceed_rate_offline
        if self.disagreement_thresholds is not None:
            for depth in range(1, self.horizon + 1):
                out[f'commit/disagreement_threshold_d{depth}'] = \
                    self.disagreement_thresholds[depth - 1]
        return out


class ReconsideringCommitmentController(AQCStepController):
    """ AQCStepController plus the monitor's triggers and the
        reconsideration rule. With both triggers off, no model call ever
        happens on the control path and the executed actions and AQC
        generator states are bit-identical to plain AQC's (checks L1 and
        W1). """

    def __init__(self, agent, monitor, proposer, tail, tail_generator,
                 generator=None, decide_fn=None):
        super().__init__(agent, generator=generator, decide_fn=decide_fn)
        assert tail in ('proposer', 'repeat', 'none'), tail
        self.monitor = monitor
        self.proposer = proposer
        self.tail = tail
        self.tail_generator = tail_generator
        self._checkpoint = None        # absolute position of a planned stop
        self._previous_latent = None
        self._previous_action = None
        self._reconsider_now = False
        self._mid_chunk_steps = 0
        self._reconsiderations = 0
        self._planned_fired = 0
        self._surprise_fired = 0
        self._continuation_wins = 0
        self._realized_for_histogram = []

    # ------------------------------------------------------------ acting

    def begin_episode(self):
        super().begin_episode()
        self._checkpoint = None
        self._previous_latent = None
        self._previous_action = None
        self._reconsider_now = False

    def action(self, observation):
        mid_commitment = self._chunk is not None \
            and 0 < self._position < self._commitment
        if mid_commitment and self._reconsider_now:
            self._reconsider_now = False
            self._surprise_fired += 1
            self._reconsiderations += 1
            self._reconsider(observation)
        elif mid_commitment and self._checkpoint is not None \
                and self._position == self._checkpoint:
            self._planned_fired += 1
            self._reconsiderations += 1
            self._reconsider(observation)
        if self._chunk is None or self._position >= self._commitment:
            self._finish_commitment()
            commitment, chunk, scale_index = self._decide(observation)
            self._scale_counts[self.agent.scales[scale_index]] += 1
            self._start_monitored(observation, np.asarray(chunk),
                                  int(commitment), position=0)
        action = self._chunk[self._position]
        self._previous_action = np.asarray(action, dtype=np.float32)
        return action

    def observe(self, next_observation, reward, done):
        self._position += 1
        if done:
            self._finish_commitment()
            self._chunk = None
            self._commitment = 0
            self._position = 0
            self._checkpoint = None
            self._previous_latent = None
            self._reconsider_now = False
            return
        if self._chunk is not None and self._position < self._commitment:
            # a real step that is NOT at the end of the commitment
            self._mid_chunk_steps += 1
            if self.monitor.surprise_on and self._previous_latent is not None:
                with torch.no_grad():
                    model = self.monitor.model
                    action = torch.as_tensor(
                        self._previous_action,
                        device=model.device).reshape(1, -1)
                    predicted, _ = model._step(self._previous_latent, action)
                    actual = model.encode(self._encode_input(next_observation))
                    surprise = (predicted - actual).pow(2).sum(-1).sqrt().item()
                self._previous_latent = actual
                if self.monitor.surprise_trigger(surprise):
                    self._reconsider_now = True

    def _finish_commitment(self):
        if self._chunk is not None and self._position > 0:
            self._realized_for_histogram.append(self._position)
        super()._finish_commitment()

    # ----------------------------------------------------- commitments

    def _encode_input(self, observation):
        model = self.monitor.model
        return torch.as_tensor(np.asarray(observation, dtype=np.float32),
                               device=model.device).reshape(1, -1)

    @torch.no_grad()
    def _start_monitored(self, observation, chunk, commitment, position):
        """ Install a commitment and, when the triggers need it, encode
            the real state once: the planned checkpoint imagines the
            upcoming real actions, and the surprise trigger tracks the
            latent. With both triggers off this touches no model. """
        self._chunk = chunk
        self._commitment = commitment
        self._position = position
        self._checkpoint = None
        if not self.monitor.active:
            return
        model = self.monitor.model
        latent = model.encode(self._encode_input(observation))
        self._previous_latent = latent if self.monitor.surprise_on else None
        steps_ahead = commitment - position
        if self.monitor.planned_checkpoints_on and steps_ahead > 1:
            z = latent
            disagreements = []
            for step in range(steps_ahead - 1):
                action = torch.as_tensor(
                    self._chunk[position + step],
                    device=model.device, dtype=torch.float32).reshape(1, -1)
                z, head_variance = model._step(z, action)
                disagreements.append(float(head_variance.squeeze()))
            depth = self.monitor.planned_checkpoint(disagreements)
            if depth is not None:
                self._checkpoint = position + depth

    @torch.no_grad()
    def _build_continuation(self, observation, steps_executed):
        """ The continuation candidate at j = steps_executed: the chunk's
            real positions j..h-1, then a j-action tail per wm.tail. The
            tail exists only to make the candidate scorable at full
            length; execution never reads it (check L7). Returns
            (flat (1, chunk_dim) tensor, scorable row (num_scales,) bool). """
        agent = self.agent
        h = agent.horizon
        j = int(steps_executed)
        remaining = np.asarray(self._chunk[j:], dtype=np.float32)
        if self.tail == 'repeat':
            tail = np.repeat(remaining[-1:], j, axis=0)
        elif self.tail == 'proposer':
            model = self.monitor.model
            z = model.encode(self._encode_input(observation))
            for step in range(h - j):
                action = torch.as_tensor(
                    remaining[step], device=model.device,
                    dtype=torch.float32).reshape(1, -1)
                z, _ = model._step(z, action)
            proposed = self.proposer.propose(z, self.tail_generator)
            tail = proposed.cpu().numpy().reshape(
                h, agent.action_dim)[:j]
        else:   # 'none': the tail is never scored, so its value is unread
            tail = np.zeros((j, agent.action_dim), dtype=np.float32)
        flat = np.concatenate([remaining, tail], axis=0).reshape(1, -1)
        scorable_row = np.array([k <= h - j for k in agent.scales]) \
            if self.tail == 'none' \
            else np.ones(len(agent.scales), dtype=bool)
        return torch.as_tensor(flat, device=agent.device), scorable_row

    @torch.no_grad()
    def _reconsider(self, observation):
        """ AQC's normal selection at the real current state, with the
            continuation as one extra candidate. """
        agent = self.agent
        h = agent.horizon
        j = self._position
        feat = torch.as_tensor(np.asarray(observation, dtype=np.float32),
                               device=agent.device).reshape(1, -1)
        fresh = agent.sample_candidate_chunks(
            feat, agent.num_samples, self.generator)
        continuation, scorable_row = self._build_continuation(observation, j)
        candidates = torch.cat([fresh, continuation], dim=0)
        scorable = torch.ones(len(agent.scales), candidates.shape[0],
                              dtype=torch.bool, device=agent.device)
        scorable[:, -1] = torch.as_tensor(scorable_row, device=agent.device)
        scale_index, candidate_index = agent.select_from_candidates(
            feat, candidates, scorable=scorable)
        k = agent.scales[scale_index]
        if candidate_index == candidates.shape[0] - 1:
            # the continuation wins: keep going for min(k, h - j) more
            # REAL actions, then a normal AQC decision; the tail is never
            # executed. Triggers stay active over the extension.
            self._continuation_wins += 1
            self._start_monitored(observation, self._chunk,
                                  j + min(k, h - j), position=j)
        else:
            # a fresh candidate wins: a new chunk with its chosen scale,
            # monitored as usual
            self._finish_commitment()
            self._scale_counts[k] += 1
            chunk = fresh[candidate_index].cpu().numpy().reshape(
                h, agent.action_dim)
            self._start_monitored(observation, chunk, k, position=0)

    # ------------------------------------------------------------- stats

    def pop_stats(self):
        out = super().pop_stats()
        mid = self._mid_chunk_steps
        total = self._reconsiderations
        out['commit/reconsider_rate'] = total / mid if mid > 0 else 0.0
        if total > 0:
            out['commit/planned_share'] = self._planned_fired / total
            out['commit/surprise_share'] = self._surprise_fired / total
            out['commit/continuation_win_rate'] = \
                self._continuation_wins / total
        if self._realized_for_histogram:
            out['commit/realized_commitment_mean'] = float(
                np.mean(self._realized_for_histogram))
        self._mid_chunk_steps = 0
        self._reconsiderations = 0
        self._planned_fired = 0
        self._surprise_fired = 0
        self._continuation_wins = 0
        realized = self._realized_for_histogram
        self._realized_for_histogram = []
        self._last_popped_lengths = realized   # the arm's histogram hook
        return out
