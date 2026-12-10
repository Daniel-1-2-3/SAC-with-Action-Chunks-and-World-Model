""" Critic-gated chunk switching: the four evaluation modes of the gate
    kill test. Evaluation only -- nothing here trains or writes to the
    policy.

    Shared by all modes, at every step: 16 candidate chunks drawn from the
    one-step actor with explicit noise from a dedicated generator re-seeded
    with candidate_seed_base + episode_index * 10000 + step_index, so the
    candidates are a function of (episode, step) only and identical across
    modes. The critic value of a chunk is the ensemble mean, the same
    policy._agg the selector uses.

    Modes (chunk length 5, k = actions of the current plan already
    executed):
      full_chunk  switch only when there is no plan or k = 5.
      every_step  switch at every step.
      gated       at k < 5, switch only when the best candidate's critic
                  value beats the best CONTINUATION's value (the plan's
                  remaining actions completed by the candidate's tail) by
                  more than `margin`. margin +inf = full_chunk,
                  margin -inf = every_step.
      distance    every_step, but candidates are scored
                  critic value - weight * mean squared distance to the
                  plan's remaining actions over the overlapping slots.
                  weight 0 = every_step.

    Chunk layout: a flat chunk of chunk_len * action_dim numbers is
    slot-major -- slot 0's action_dim numbers first. Read in
    sac_chunked/replay.py sample_chunks (training chunks are
    action[window].reshape(batch, chunk_len * action_dim)) and
    ChunkAgent.act (reshape(chunk_len, action_dim) of sample_chunk output).
    flat_to_slots / slots_to_flat below is the ONE reshape helper. """

import numpy as np
import torch

NUM_CANDIDATES = 16


def flat_to_slots(flat, chunk_len, action_dim):
    """ (n, chunk_len * action_dim) -> (n, chunk_len, action_dim), the
        slot-major layout above. """
    return flat.reshape(flat.shape[0], chunk_len, action_dim)


def slots_to_flat(slots):
    """ (n, chunk_len, action_dim) -> (n, chunk_len * action_dim). """
    return slots.reshape(slots.shape[0], -1)


def build_continuations(plan_slots, candidate_slots, executed):
    """ plan_slots (chunk_len, action_dim), candidate_slots
        (n, chunk_len, action_dim), executed = k in 1..chunk_len-1.
        Continuation i, slot j: plan[k + j] for j = 0..chunk_len-1-k, then
        candidate i's slots chunk_len-k..chunk_len-1 (its last k actions,
        at the same time offsets). """
    n, chunk_len, action_dim = candidate_slots.shape
    remaining = plan_slots[executed:].unsqueeze(0).expand(
        n, chunk_len - executed, action_dim)
    tail = candidate_slots[:, chunk_len - executed:]
    return torch.cat([remaining, tail], dim=1)


def overlap_distances(plan_slots, candidate_slots, executed):
    """ Mean over the overlapping slots and action numbers of
        (candidate slot j - plan[k + j])^2, j = 0..chunk_len-1-k. """
    overlap = candidate_slots.shape[1] - executed
    difference = candidate_slots[:, :overlap] - \
        plan_slots[executed:].unsqueeze(0)
    return (difference ** 2).mean(dim=(1, 2))


@torch.no_grad()
def run_gated_episodes(env, policy, mode, num_episodes, reset_seeds,
                       candidate_seed_base, margin=0.0, weight=0.0,
                       record_gaps=False):
    """ Runs num_episodes in one mode; episode e resets with
        reset_seeds[e]. Returns a list of per-episode dictionaries. """
    assert mode in ('full_chunk', 'every_step', 'gated', 'distance'), mode
    chunk_len = policy.chunk_len
    action_dim = policy.action_dim
    device = policy.device
    for net in (policy.actor_bc_flow, policy.actor_onestep_flow,
                policy.critic, policy.critic_target):
        net.eval()
    generator = torch.Generator(device=device)

    episodes = []
    for episode_index in range(num_episodes):
        obs, info = env.reset(seed=int(reset_seeds[episode_index]))
        plan = None                      # (chunk_len, action_dim) tensor
        executed = chunk_len             # k; no plan at episode start
        done = False
        step_index = 0
        episode_return = 0.0
        episode_success = False
        forced_switches = 0
        gated_switches = 0
        keep_decisions = 0
        gaps = []
        chosen_distances = []

        while not done:
            feat = torch.as_tensor(
                np.asarray(obs, dtype=np.float32).reshape(-1),
                device=device).unsqueeze(0)
            generator.manual_seed(int(candidate_seed_base
                                      + episode_index * 10000 + step_index))
            noises = torch.randn(NUM_CANDIDATES, chunk_len * action_dim,
                                 generator=generator, device=device)
            feat_n = feat.repeat(NUM_CANDIDATES, 1)
            candidates_flat = policy.sample_chunk(feat_n, noises)
            candidate_values = policy._agg(
                policy.critic(feat_n, candidates_flat)).squeeze(-1)
            candidate_slots = flat_to_slots(candidates_flat, chunk_len,
                                            action_dim)
            plan_present = plan is not None and executed < chunk_len

            def switch_to(index, forced, slots=candidate_slots):
                nonlocal plan, executed, forced_switches, gated_switches
                plan = slots[index]
                executed = 0
                if forced:
                    forced_switches += 1
                else:
                    gated_switches += 1

            if mode == 'full_chunk':
                if not plan_present:
                    switch_to(int(candidate_values.argmax()), forced=True)
                action = plan[executed]
                executed += 1
            elif mode == 'every_step':
                switch_to(int(candidate_values.argmax()),
                          forced=not plan_present)
                action = plan[0]
                executed = 1
            elif mode == 'gated':
                if not plan_present:
                    switch_to(int(candidate_values.argmax()), forced=True)
                    action = plan[0]
                    executed = 1
                else:
                    continuations = build_continuations(
                        plan, candidate_slots, executed)
                    keep_value = policy._agg(policy.critic(
                        feat_n, slots_to_flat(continuations))) \
                        .squeeze(-1).max()
                    switch_value = candidate_values.max()
                    gap = float(switch_value - keep_value)
                    if record_gaps:
                        gaps.append(gap)
                        chosen_distances.append(float(overlap_distances(
                            plan, candidate_slots, executed)[
                                int(candidate_values.argmax())]))
                    if gap > margin:
                        switch_to(int(candidate_values.argmax()),
                                  forced=False)
                        action = plan[0]
                        executed = 1
                    else:
                        keep_decisions += 1
                        action = plan[executed]
                        executed += 1
            else:                        # distance
                if plan_present:
                    scores = candidate_values - weight * overlap_distances(
                        plan, candidate_slots, executed)
                else:
                    scores = candidate_values
                switch_to(int(scores.argmax()), forced=not plan_present)
                action = plan[0]
                executed = 1

            obs, reward, terminated, truncated, info = env.step(
                action.cpu().numpy())
            done = bool(terminated or truncated)
            episode_return += float(reward)
            episode_success = episode_success or bool(
                info.get('success', False))
            step_index += 1

        episode = {
            'success': float(episode_success),
            'return': episode_return,
            'length': step_index,
            'forced_switches': forced_switches,
            'gated_switches': gated_switches,
            'keep_decisions': keep_decisions,
        }
        if record_gaps:
            episode['gaps'] = gaps
            episode['chosen_distances'] = chosen_distances
        episodes.append(episode)
    return episodes
