""" Official-QC equivalence check (the hard2 brief's Q2): run as

        python -m jax_engine.checks.official_qc_equivalence \
            [path to a clone of github.com/ColinQiyangLi/qc]

    Official flax ACFQLAgent (actor_type 'best-of-n')
    vs the JAX engine's qc arm, SAME weights, SAME batch, SAME noise.

    Three comparisons:
      (a) chosen chunk for a fixed state batch + the official's own
          rng-derived candidate noise (sample_actions :161-205 replayed);
      (b) the critic TD target vector and critic loss (critic_loss :22-51);
      (c) the BC flow loss (actor_loss :54-82, best-of-n branch).

    Weights flow OFFICIAL -> ENGINE through a converter (flax kernels are
    (in, out), the engine stores (in, out) too; LayerNorm scale/bias -> g/b).

    Then 30 consecutive full updates for QC and for QC-FQL (SQC's
    training), and every legal chunk of the replay buffer.
"""

import sys

OFFICIAL_REPO = sys.argv[1] if len(sys.argv) > 1 else '/home/user/qc_official/qc'
sys.path.insert(0, OFFICIAL_REPO)

import numpy as np

import jax
import jax.numpy as jnp

from agents.acfql import ACFQLAgent, get_config

from jax_engine import nets as jn
from jax_engine import optim
from jax_engine import qc as jqc
from jax_engine import replay as jr
from jax_engine import select as js

OBS, ACT, H, B, N = 46, 5, 5, 16, 32
D = ACT * H


def convert_mlp(flax_mlp, n_layers):
    """ flax MLP params {'Dense_i': {kernel, bias}, 'LayerNorm_i': ...}
        -> engine {'lin': [{w,b}...], 'ln': [{g,b}...]}. Arrays may carry a
        leading ensemble axis; the caller slices members first. """
    lin = [{'w': jnp.asarray(flax_mlp[f'Dense_{i}']['kernel']),
            'b': jnp.asarray(flax_mlp[f'Dense_{i}']['bias'])}
           for i in range(n_layers + 1)]
    ln = []
    i = 0
    while f'LayerNorm_{i}' in flax_mlp:
        ln.append({'g': jnp.asarray(flax_mlp[f'LayerNorm_{i}']['scale']),
                   'b': jnp.asarray(flax_mlp[f'LayerNorm_{i}']['bias'])})
        i += 1
    return {'lin': lin, 'ln': ln}


def convert(agent):
    p = agent.network.params

    def critic(mod):
        net = p[mod]['value_net']
        members = []
        for e in range(2):
            m = jax.tree.map(lambda x: x[e], dict(net))
            members.append(convert_mlp(m, 4))
        return {'members': members}

    return {
        'actor_bc_flow': convert_mlp(p['modules_actor_bc_flow']['mlp'], 4),
        'actor_onestep_flow': convert_mlp(
            p['modules_actor_onestep_flow']['mlp'], 4),
        'critic': critic('modules_critic'),
        'critic_target': critic('modules_target_critic'),
    }


def report(name, a, b):
    """ max_abs, max elementwise rel, and the SCALED error: max_abs over
        the vector's own scale (max |value|). The scaled error is the
        float32-rounding measure -- elementwise rel explodes wherever
        r + gamma^h * boot passes near zero (catastrophic cancellation),
        which says nothing about agreement of the computation. """
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ad = np.abs(a - b).max()
    denom = np.maximum(np.abs(a), np.abs(b))
    rd = (np.abs(a - b) / np.where(denom == 0, 1, denom)).max()
    scaled = ad / max(1e-30, denom.max())
    print(f'{name}: max_abs={ad:.3e} max_rel={rd:.3e} '
          f'scaled={scaled:.3e} '
          f'(sample a={a.ravel()[0]!r} b={b.ravel()[0]!r})')
    return ad, scaled


def check_updates(actor_type, alpha, steps=30, b=256):
    """ `steps` consecutive FULL updates (losses, Adam, target update) of the
        official agent and the engine from the same weights on the same
        batches and noise. best-of-n is QC; distill-ddpg is QC-FQL, SQC's
        training. Weights are compared through what they compute: the
        critic, target critic and both flow nets on fixed inputs. """
    cfg = get_config()
    cfg.actor_type, cfg.horizon_length, cfg.alpha = actor_type, H, alpha
    agent = ACFQLAgent.create(0, np.zeros(OBS, np.float32),
                              np.zeros(ACT, np.float32), cfg)
    p = convert(agent)
    opt = {'actor': optim.adam_init({k: p[k] for k in (
               'actor_bc_flow', 'actor_onestep_flow')}),
           'critic': optim.adam_init(p['critic'])}
    c = {'alpha': alpha, 'flow_steps': 10, 'q_agg': 'mean', 'chunk_len': H,
         'action_dim': ACT, 'lr': 3e-4, 'critic_target_tau': 0.005}
    qc = actor_type == 'best-of-n'
    fn = jqc.qc_bestofn_update if qc else jqc.qc_update
    step = jax.jit(lambda *a: fn(*a, c))
    r, gamma_h = np.random.default_rng(0), 0.99 ** H
    for s in range(steps):
        ends = np.maximum.accumulate(r.random((b, H)) < 0.05, axis=1)
        valid = np.concatenate([np.ones((b, 1)), 1 - ends[:, :-1]],
                               1).astype(np.float32)
        f32 = lambda x: np.asarray(x, np.float32)
        batch = {'observations': f32(r.standard_normal((b, OBS))),
                 'actions': f32(r.uniform(-1, 1, (b, H, ACT))),
                 'next_observations': f32(r.standard_normal((b, H, OBS))),
                 'rewards': f32(-12 * r.random((b, H))),
                 'masks': f32(r.random((b, H)) > 0.05), 'valid': valid}
        # Replay _update / total_loss / critic_loss / actor_loss's splits.
        _, rng = jax.random.split(agent.rng)
        _, a_rng, c_rng = jax.random.split(rng, 3)
        _, t_rng = jax.random.split(c_rng)
        a_rest, x_rng, u_rng = jax.random.split(a_rng, 3)
        noise = {'bc_z0': jax.random.normal(x_rng, (b, D)),
                 'bc_t': jax.random.uniform(u_rng, (b, 1))}
        nobs, rew, mask = (batch['next_observations'][:, -1],
                           batch['rewards'][:, -1:], batch['masks'][:, -1:])
        if qc:
            target = jqc.bestofn_target_values(
                p, nobs, rew, mask, gamma_h,
                jax.random.normal(t_rng, (b, N, D)), 10, 'mean')
        else:
            _, d_rng = jax.random.split(a_rest)
            noise['distill_noise'] = jax.random.normal(d_rng, (b, D))
            target = jqc.critic_target_values(
                p, nobs, rew, mask, gamma_h,
                jax.random.normal(t_rng, (b, D)), 'mean')
        agent, _ = agent.update(batch)
        obs, act = batch['observations'], batch['actions'].reshape(b, -1)
        p, opt, _ = step(p, opt, obs, act, target, valid[:, -1:], obs, act,
                         valid, noise)
        if s == 0:
            one = max(float(jnp.abs(x - y).max()) for x, y in zip(
                jax.tree.leaves(convert(agent)['critic_target']),
                jax.tree.leaves(p['critic_target'])))
    q = convert(agent)
    x, a = f32(r.standard_normal((b, OBS))), f32(r.uniform(-1, 1, (b, D)))
    t = f32(r.random((b, 1)))
    worst = 0.0
    for name, f in (
            ('critic', lambda w: jn.critic_apply(w['critic'], x, a)),
            ('target', lambda w: jn.critic_apply(w['critic_target'], x, a)),
            ('bc_flow', lambda w: jn.actor_vf_apply(
                w['actor_bc_flow'], x, a, t)),
            ('one_step', lambda w: jn.actor_vf_apply(
                w['actor_onestep_flow'], x, a))):
        u, v = np.asarray(f(q)), np.asarray(f(p))
        worst = max(worst, float(np.abs(u - v).max() / np.abs(u).max()))
    # float32 rounding is ~1e-8 here; a target built from the post-update
    # critic (one step early) reads 1.5e-6 and fails.
    ok = worst < 1e-4 and one < 1e-7
    print(f'{actor_type}: {steps} full updates '
          f'{"PASS" if ok else "FAIL"}: worst relative output difference '
          f'{worst:.1e}; target critic after 1 update differs by {one:.1e}')
    return ok


def check_buffer():
    """ EVERY legal chunk start in the engine's replay against the official
        ReplayBuffer.sample_sequence, before, during and after online data,
        for a dataset larger than the capacity (cube-triple 3M/2M), smaller
        without wrapping (one 1M cube-quadruple file, 1M online) and smaller
        with wrapping. """
    from utils.datasets import ReplayBuffer
    r, g, ok = np.random.default_rng(1), 0.99, True
    f32 = lambda x: np.asarray(x, np.float32)
    for n, cap, steps in ((700, 400, 350), (300, 600, 300), (300, 400, 290)):
        term = np.zeros(n, np.float32)
        term[22::23] = term[-1] = 1
        ds = {'observations': f32(r.standard_normal((n, 7))),
              'actions': f32(r.uniform(-.99, .99, (n, 3))),
              'next_observations': f32(r.standard_normal((n, 7))),
              'rewards': f32(-r.integers(0, 4, n)),
              'masks': f32(r.random(n) > .05), 'terminals': term}
        off = [ReplayBuffer.create_from_initial_dataset(
            dict(ds), size=max(cap, n + 1)) for _ in range(2)]
        eng = jr.SeedBatchedReplay(jr.prepare_offline(ds), 2, H, cap,
                                   steps + 1)
        worst, count = 0.0, 0
        for t in range(steps + 1):
            if t in (0, 1, 2, 5, 50, 120, steps - 1, steps):
                ok &= all(o.size == eng.size for o in off)
                hi = eng.size - H + 1
                e = eng.gather_chunks(np.stack([np.arange(hi)] * 2), g)
                for s, o in enumerate(off):
                    draw = np.random.randint
                    np.random.randint = lambda m, size: np.arange(m)
                    b = o.sample_sequence(hi, H, g)
                    np.random.randint = draw
                    for u, v in ((b['observations'], e['obs']),
                                 (b['actions'].reshape(hi, -1), e['chunk']),
                                 (b['rewards'][:, -1:], e['chunk_reward']),
                                 (b['masks'][:, -1:], e['chunk_mask']),
                                 (b['valid'][:, -1:], e['valid']),
                                 (b['valid'], e['step_valid']),
                                 (b['next_observations'][:, -1],
                                  e['next_obs'])):
                        worst = max(worst, float(np.abs(
                            np.asarray(u) - np.asarray(v[s])).max()))
                    count += hi
            if t == steps:
                break
            ob, no = f32(r.standard_normal((2, 2, 7)))
            ac, rw = f32(r.uniform(-1, 1, (2, 3))), f32(-r.integers(0, 4, 2))
            te = r.random(2) < .03
            tr = (r.random(2) < .03) & ~te
            eng.add_batch(ob, ac, rw, no, te, tr)
            for s, o in enumerate(off):
                o.add_transition({
                    'observations': ob[s], 'actions': ac[s],
                    'rewards': rw[s], 'terminals': float(te[s] | tr[s]),
                    'masks': 1.0 - te[s], 'next_observations': no[s]})
        ok &= worst < 2e-6
        print(f'buffer n={n} capacity={cap}: {count} chunks, worst '
              f'difference {worst:.1e}')
    return ok


def main():
    cfg = get_config()
    cfg.actor_type = 'best-of-n'
    cfg.horizon_length = H
    # main.py:139 samples a single example (batch shape ()): ob_dims must
    # be (OBS,) for sample_actions' batch-shape arithmetic.
    ex_obs = np.zeros((OBS,), np.float32)
    ex_act = np.zeros((ACT,), np.float32)
    agent = ACFQLAgent.create(0, ex_obs, ex_act, cfg)
    eng = convert(agent)

    rng = np.random.default_rng(7)
    obs = jnp.asarray(rng.standard_normal((B, OBS)), jnp.float32)
    actions = jnp.asarray(rng.uniform(-1, 1, (B, H, ACT)), jnp.float32)
    next_obs = jnp.asarray(rng.standard_normal((B, H, OBS)), jnp.float32)
    rewards = jnp.asarray(rng.standard_normal((B, H)), jnp.float32)
    masks = jnp.asarray((rng.random((B, H)) > 0.1).astype(np.float32))
    valid = jnp.asarray((rng.random((B, H)) > 0.2).astype(np.float32))
    batch = {'observations': obs, 'actions': actions,
             'next_observations': next_obs, 'rewards': rewards,
             'masks': masks, 'valid': valid}

    # ---------------------------------------------------- (a) chosen chunk
    akey = jax.random.PRNGKey(1234)
    off_actions = agent.sample_actions(obs, rng=akey)
    # Replay the official's noise draw (sample_actions :183-190).
    cand_noise = jax.random.normal(akey, (B, N, D))
    eng_actions = jqc.bestofn_next_actions(eng, obs, cand_noise,
                                           int(cfg.flow_steps),
                                           str(cfg.q_agg))
    a_ad, a_rd = report('(a) chosen chunk', off_actions, eng_actions)

    # Also the per-state selection through the engine's REAL acting path
    # (select_fn with candidate_source 'bc'), one state at a time.
    sel_diffs = []
    for i in range(B):
        cands, _, score = js.score_candidates_bc(
            eng, obs[i], cand_noise[i], str(cfg.q_agg),
            int(cfg.flow_steps))
        sel_diffs.append(np.abs(np.asarray(cands[jnp.argmax(score)])
                                - np.asarray(off_actions[i])).max())
    print(f'(a2) acting path (score_candidates_bc argmax): '
          f'max_abs={max(sel_diffs):.3e}')

    # ------------------------------------------- (b) TD target + critic loss
    ckey = jax.random.PRNGKey(99)
    off_closs, off_cinfo = agent.critic_loss(batch, agent.network.params,
                                             ckey)
    # Replay critic_loss's internal draw (:30-32): split, then
    # sample_actions at next_observations[..., -1, :] with sample_rng.
    _, sample_rng = jax.random.split(ckey)
    tgt_noise = jax.random.normal(sample_rng, (B, N, D))
    gamma_h = float(cfg.discount) ** H
    eng_target = jqc.bestofn_target_values(
        eng, next_obs[:, -1, :], rewards[:, -1:], masks[:, -1:], gamma_h,
        tgt_noise, int(cfg.flow_steps), str(cfg.q_agg))
    # The official target recomputed for the comparison (:33-41).
    off_next_actions = agent.sample_actions(next_obs[:, -1, :],
                                            rng=sample_rng)
    off_next_qs = agent.network.select('target_critic')(
        next_obs[:, -1, :], actions=off_next_actions)
    off_target = rewards[:, -1] + gamma_h * masks[:, -1] \
        * off_next_qs.mean(axis=0)
    b_ad, b_rd = report('(b) TD target', off_target,
                        eng_target.squeeze(-1))

    # The engine's REAL loss path for the arm: qc_bestofn_losses, with
    # the BC draws replayed from actor_loss (:60-66): split(3) -> x_rng,
    # t_rng.
    bkey = jax.random.PRNGKey(4242)
    off_aloss, off_ainfo = agent.actor_loss(batch, agent.network.params,
                                            bkey)
    _, x_rng, t_rng = jax.random.split(bkey, 3)
    x_0 = jax.random.normal(x_rng, (B, D))
    t = jax.random.uniform(t_rng, (B, 1))
    noise = {'bc_z0': x_0, 'bc_t': t}
    _, parts = jqc.qc_bestofn_losses(
        eng, obs, actions.reshape(B, -1), eng_target, valid[:, -1:], obs,
        actions.reshape(B, -1), valid, noise,
        {'chunk_len': H, 'action_dim': ACT})
    bl_ad, bl_rd = report('(b) critic loss', off_closs,
                          parts['critic_loss'])
    c_ad, c_rd = report('(c) BC flow loss', off_ainfo['bc_flow_loss'],
                        parts['bc_flow_loss'])

    worst = max(a_rd, b_rd, bl_rd, c_rd)
    # float32 rounding bar on the SCALED error: ~1e-7 relative per f32 op,
    # compounded over the deepest chain compared (10 Euler steps x 5-layer
    # MLP + LayerNorm critic, jitted official vs eager engine).
    bar = 5e-6
    ok = worst <= bar
    print(f'one-step losses {"PASS" if ok else "FAIL"}: worst scaled error '
          f'{worst:.3e} vs float32-rounding bar {bar:.0e}')
    for actor_type, alpha in (('best-of-n', 100.0), ('distill-ddpg', 300.0)):
        ok &= check_updates(actor_type, alpha)
    ok &= check_buffer()
    print('\nOFFICIAL QC EQUIVALENCE', 'PASSED' if ok else 'FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
