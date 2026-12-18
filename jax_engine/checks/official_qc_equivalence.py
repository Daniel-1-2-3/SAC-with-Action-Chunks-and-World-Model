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

    Known definitional differences probed separately at the end:
      - flax nn.gelu defaults to the tanh APPROXIMATION; the engine uses
        torch's exact erf GELU.
      - flax nn.LayerNorm eps is 1e-6; the engine uses torch's 1e-5
        (critic only; the actors have no LayerNorm).
"""

import sys

OFFICIAL_REPO = sys.argv[1] if len(sys.argv) > 1 else '/home/user/qc_official/qc'
sys.path.insert(0, OFFICIAL_REPO)

import numpy as np

import jax
import jax.numpy as jnp

from agents.acfql import ACFQLAgent, get_config

from jax_engine import nets as jn
from jax_engine import qc as jqc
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

    # -------------------------------------- definitional-difference probes
    x = jnp.linspace(-4, 4, 1001)
    g_exact = jn.gelu(x)
    g_tanh = jax.nn.gelu(x, approximate=True)
    print(f'[probe] gelu exact-vs-tanh max_abs on [-4,4]: '
          f'{float(jnp.abs(g_exact - g_tanh).max()):.3e}')
    print(f'[probe] engine LN eps 1e-5 vs flax 1e-6')

    worst = max(a_rd, b_rd, bl_rd, c_rd)
    # float32 rounding bar on the SCALED error: ~1e-7 relative per f32 op,
    # compounded over the deepest chain compared (10 Euler steps x 5-layer
    # MLP + LayerNorm critic, jitted official vs eager engine).
    bar = 5e-6
    print(f'\nQ2 {"PASS" if worst <= bar else "FAIL"}: worst scaled error '
          f'{worst:.3e} vs float32-rounding bar {bar:.0e}')
    return 0 if worst <= bar else 1


if __name__ == '__main__':
    sys.exit(main())
