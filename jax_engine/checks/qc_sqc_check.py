""" Checks for --arm=qc_sqc (QC, then SQC from chunk.sqc_switch_step on), on
    random networks and batches:

    1. background actor step == what the real SQC update does to the
       one-step actor from the same parameters and noise, and it changes
       nothing else;
    2. the QC update gives bitwise the same QC state with and without the
       background actor;
    3. switch_to_sqc keeps every network, critic and optimizer value and
       puts the background actor's Adam averages into the shared Adam;
    4. the first update after the switch is the SQC update, written out by
       hand from the switched state.

    Usage: python -m jax_engine.checks.qc_sqc_check """

import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from jax_engine import engine as je
from jax_engine import optim
from jax_engine import qc as jqc
from jax_engine import run as jrun
from jax_engine.config import load_config

OBS, ACT, SEEDS, B = 55, 5, [0, 1, 2], 64


def same(a, b):
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    return ta == tb and all(np.array_equal(x, y) for x, y in zip(la, lb))


def worst(a, b):
    """ Largest difference relative to each array's own largest value. """
    return max(float(np.abs(np.asarray(x) - np.asarray(y)).max()
                     / (np.abs(np.asarray(y)).max() + 1e-12))
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def main():
    root = pathlib.Path(__file__).resolve().parents[2]
    config = load_config(root, [])
    qc_cfg, wm_cfg = jrun.cfgs_from_config(config, ACT)
    D = ACT * qc_cfg['chunk_len']
    st = je.init_stacked(SEEDS, OBS, ACT, qc_cfg, wm_cfg, 2)
    rng = np.random.default_rng(0)

    def batch():
        S = len(SEEDS)
        f = lambda *s: jnp.asarray(rng.normal(size=(S, B) + s), jnp.float32)
        return {'obs': f(OBS), 'next_obs': f(OBS),
                'chunk': jnp.clip(f(D), -1, 1), 'chunk_reward': -abs(f(1)),
                'chunk_mask': jnp.asarray(rng.random((S, B, 1)) > .1,
                                          jnp.float32),
                'valid': jnp.ones((S, B, 1), jnp.float32),
                'step_valid': jnp.ones((S, B, qc_cfg['chunk_len']),
                                       jnp.float32)}

    def keys(base, i):
        return jnp.stack([jrun._folded_key(base, (s, i)) for s in SEEDS])

    sqc_step, _ = je.make_update_fns(qc_cfg, wm_cfg, False)
    qc_step = je.make_qc_bestofn_update_fn(qc_cfg)
    actor_step = je.make_background_actor_fn(qc_cfg)

    # 1
    b0, k0 = batch(), keys(15, 1)
    got, _ = actor_step(je.init_background_actor_opt(st), b0, k0)
    noise = jax.vmap(lambda k: jax.random.normal(k, (B, D)))(k0)
    zero = {'bc_z0': jnp.zeros((B, D)), 'bc_t': jnp.zeros((B, 1))}
    joint = jax.vmap(lambda q, o, b, n: jqc.qc_update(
        q, o, b['obs'], b['chunk'], jnp.zeros((B, 1)), b['valid'], b['obs'],
        b['chunk'], b['step_valid'], {**zero, 'distill_noise': n}, qc_cfg)[1])
    # Adam's averages after one step are 0.1 g and 0.001 g^2: compare the
    # gradients, not the parameter steps, whose size is lr whatever g is.
    ref = joint(st['qc'], st['opt']['qc'], b0, noise)['actor']
    e = max(worst(got['onestep_opt'][m], ref[m]['actor_onestep_flow'])
            for m in ('m', 'v'))
    print(f'1. background actor gradient vs the SQC update: {e:.1e} relative')
    assert e < 1e-4, e
    rest = lambda s: {**s, 'qc': {k: v for k, v in s['qc'].items()
                                  if k != 'actor_onestep_flow'}}
    drop = lambda s: {k: v for k, v in s.items() if k != 'onestep_opt'}
    assert same(rest(drop(got)), rest(st)), 'the actor step changed QC state'

    # 2
    plain, both = st, je.init_background_actor_opt(st)
    for i in range(1, 21):
        b = batch()
        plain, _ = qc_step(plain, b, keys(1, i))
        both, _ = actor_step(both, b, keys(15, i))
        both, _ = qc_step(both, b, keys(1, i))
    for net in ('actor_bc_flow', 'critic', 'critic_target'):
        assert same(plain['qc'][net], both['qc'][net]), net
    assert same(plain['opt']['qc']['critic'], both['opt']['qc']['critic'])
    for m in ('m', 'v'):
        assert same(plain['opt']['qc']['actor'][m]['actor_bc_flow'],
                    both['opt']['qc']['actor'][m]['actor_bc_flow'])
    assert not same(plain['qc']['actor_onestep_flow'],
                    both['qc']['actor_onestep_flow'])
    print('2. QC state after 20 updates: bitwise the same with and without '
          'the background actor')

    # 3
    sw = je.switch_to_sqc(both)
    assert 'onestep_opt' not in sw and 'onestep_opt' in both
    assert jax.tree.structure(sw) == jax.tree.structure(st)
    assert same(sw['qc'], both['qc']) and same(sw['wm'], both['wm'])
    assert same(sw['opt']['wm'], both['opt']['wm'])
    assert same(sw['opt']['qc']['critic'], both['opt']['qc']['critic'])
    a, a0 = sw['opt']['qc']['actor'], both['opt']['qc']['actor']
    for m in ('m', 'v'):
        assert same(a[m]['actor_onestep_flow'], both['onestep_opt'][m])
        assert same(a[m]['actor_bc_flow'], a0[m]['actor_bc_flow'])
    assert same(a['step'], a0['step'])
    print('3. switch: every value carried over')

    # 4
    b, k = batch(), keys(1, 21)
    after, _ = sqc_step(sw, b, k)

    def by_hand(qc, opt, b, key):
        n = je.qc_noise(key, B, D)
        nxt = jnp.clip(jqc.jn.actor_vf_apply(
            qc['actor_onestep_flow'], b['next_obs'], n['target']), -1, 1)
        boot = jqc.jn.critic_apply(qc['critic_target'], b['next_obs'],
                                   nxt).mean(0)
        y = b['chunk_reward'] + qc_cfg['gamma'] ** qc_cfg['chunk_len'] \
            * b['chunk_mask'] * boot
        g = jax.grad(lambda c: ((jqc.jn.critic_apply(
            c, b['obs'], b['chunk']) - y[None]) ** 2).mean())(qc['critic'])
        return optim.adam_step(qc['critic'], g, opt['critic'],
                               qc_cfg['lr'])[1]['m']

    ref = jax.vmap(by_hand)(sw['qc'], sw['opt']['qc'], b, k)
    e = worst(after['opt']['qc']['critic']['m'], ref)
    print(f'4. first critic update after the switch vs SQC by hand: {e:.1e} '
          'relative')
    assert e < 1e-4, e
    print('QC_SQC CHECK PASSED')


if __name__ == '__main__':
    main()
