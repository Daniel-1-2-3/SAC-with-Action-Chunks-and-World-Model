""" Weight conversion between the PyTorch reference and the JAX pytrees of
    jax_engine/nets.py, both directions, so the equivalence checks can start
    from identical weights and the round-trip can be asserted exactly.

    Runs in the JAX venv, whose torch is CPU-only. It takes torch MODULES
    (not state_dicts), walking their real structure, so a key-name guess can
    never silently mis-map a tensor. Handles torch.compile wrappers via
    `_orig_mod` the same way the repo's load_state_dict_all does.
"""

import contextlib

import jax.numpy as jnp
import numpy as np
import torch

_GRAD_MODE = False


@contextlib.contextmanager
def grads_mode():
    """ Inside this context, every from_* reads .grad instead of the value,
        so torch gradients land in the SAME pytree structure the params use
        (for the E2 per-tensor comparison). """
    global _GRAD_MODE
    _GRAD_MODE = True
    try:
        yield
    finally:
        _GRAD_MODE = False


def _np(t):
    if _GRAD_MODE:
        t = torch.zeros_like(t) if t.grad is None else t.grad
    return np.ascontiguousarray(t.detach().cpu().numpy())


def _unwrap(module):
    return getattr(module, '_orig_mod', module)


def from_linear(mod):
    """ nn.Linear (out, in) -> {'w': (in, out), 'b': (out,)}. """
    return {'w': jnp.asarray(_np(mod.weight).T), 'b': jnp.asarray(_np(mod.bias))}


def to_linear(p, mod):
    with torch.no_grad():
        mod.weight.copy_(torch.from_numpy(np.asarray(p['w']).T.copy()))
        mod.bias.copy_(torch.from_numpy(np.asarray(p['b']).copy()))


# ------------------------------------------------------------------ QC side

def from_qc_mlp(seq):
    """ build_mlp's nn.Sequential (sac_chunk_agent.py:30-43). """
    seq = _unwrap(seq)
    lin, ln = [], []
    for m in seq:
        if isinstance(m, torch.nn.Linear):
            lin.append(from_linear(m))
        elif isinstance(m, torch.nn.LayerNorm):
            ln.append({'g': jnp.asarray(_np(m.weight)),
                       'b': jnp.asarray(_np(m.bias))})
        elif not isinstance(m, torch.nn.GELU):
            raise TypeError(f'unexpected layer in QC mlp: {type(m)}')
    return {'lin': lin, 'ln': ln}


def to_qc_mlp(p, seq):
    seq = _unwrap(seq)
    lin = iter(p['lin'])
    ln = iter(p['ln'])
    for m in seq:
        if isinstance(m, torch.nn.Linear):
            to_linear(next(lin), m)
        elif isinstance(m, torch.nn.LayerNorm):
            q = next(ln)
            with torch.no_grad():
                m.weight.copy_(torch.from_numpy(np.asarray(q['g']).copy()))
                m.bias.copy_(torch.from_numpy(np.asarray(q['b']).copy()))


def from_actor_vf(mod):
    return from_qc_mlp(_unwrap(mod).mlp)


def to_actor_vf(p, mod):
    to_qc_mlp(p, _unwrap(mod).mlp)


def from_critic(mod):
    return {'members': [from_qc_mlp(q) for q in _unwrap(mod).qs]}


def to_critic(p, mod):
    for q, member in zip(_unwrap(mod).qs, p['members']):
        to_qc_mlp(member, q)


def from_chunk_agent(agent):
    """ ChunkAgent's four networks -> one pytree. """
    return {'actor_bc_flow': from_actor_vf(agent.actor_bc_flow),
            'actor_onestep_flow': from_actor_vf(agent.actor_onestep_flow),
            'critic': from_critic(agent.critic),
            'critic_target': from_critic(agent.critic_target)}


def to_chunk_agent(p, agent):
    to_actor_vf(p['actor_bc_flow'], agent.actor_bc_flow)
    to_actor_vf(p['actor_onestep_flow'], agent.actor_onestep_flow)
    to_critic(p['critic'], agent.critic)
    to_critic(p['critic_target'], agent.critic_target)


# -------------------------------------------------------------- TD-MPC2 side

def from_tdmpc_mlp(seq):
    """ tdmpc mlp's nn.Sequential of NormedLinear blocks + a plain Linear
        or a NormedLinear output (tdmpc/model.py:140-152). """
    seq = _unwrap(seq)
    mods = list(seq)
    blocks = []
    for m in mods[:-1]:
        blocks.append({'w': jnp.asarray(_np(m.linear.weight).T),
                       'b': jnp.asarray(_np(m.linear.bias)),
                       'g': jnp.asarray(_np(m.ln.weight)),
                       'lb': jnp.asarray(_np(m.ln.bias))})
    last = mods[-1]
    if isinstance(last, torch.nn.Linear):
        out = from_linear(last)
    else:
        out = {'w': jnp.asarray(_np(last.linear.weight).T),
               'b': jnp.asarray(_np(last.linear.bias)),
               'g': jnp.asarray(_np(last.ln.weight)),
               'lb': jnp.asarray(_np(last.ln.bias))}
    return {'blocks': blocks, 'out': out}


def to_tdmpc_mlp(p, seq):
    seq = _unwrap(seq)
    mods = list(seq)
    with torch.no_grad():
        for bp, m in zip(p['blocks'], mods[:-1]):
            m.linear.weight.copy_(torch.from_numpy(np.asarray(bp['w']).T.copy()))
            m.linear.bias.copy_(torch.from_numpy(np.asarray(bp['b']).copy()))
            m.ln.weight.copy_(torch.from_numpy(np.asarray(bp['g']).copy()))
            m.ln.bias.copy_(torch.from_numpy(np.asarray(bp['lb']).copy()))
        last, out = mods[-1], p['out']
        if isinstance(last, torch.nn.Linear):
            to_linear(out, last)
        else:
            last.linear.weight.copy_(torch.from_numpy(np.asarray(out['w']).T.copy()))
            last.linear.bias.copy_(torch.from_numpy(np.asarray(out['b']).copy()))
            last.ln.weight.copy_(torch.from_numpy(np.asarray(out['g']).copy()))
            last.ln.bias.copy_(torch.from_numpy(np.asarray(out['lb']).copy()))


def from_ensemble(mod):
    """ EnsembleMLP (tdmpc/model.py:155-190): weights already (E, in, out),
        biases and LayerNorms (E, 1, out) -- copied as they are. """
    mod = _unwrap(mod)
    return {'weights': [jnp.asarray(_np(w)) for w in mod.weights],
            'biases': [jnp.asarray(_np(b)) for b in mod.biases],
            'ln_w': [jnp.asarray(_np(w)) for w in mod.ln_w],
            'ln_b': [jnp.asarray(_np(b)) for b in mod.ln_b]}


def to_ensemble(p, mod):
    mod = _unwrap(mod)
    with torch.no_grad():
        for src, dst in ((p['weights'], mod.weights),
                         (p['biases'], mod.biases),
                         (p['ln_w'], mod.ln_w),
                         (p['ln_b'], mod.ln_b)):
            for a, t in zip(src, dst):
                t.copy_(torch.from_numpy(np.asarray(a).copy()))


def from_tdmpc_nets(nets):
    nets = _unwrap(nets)
    return {'encoder': from_tdmpc_mlp(nets.encoder),
            'dynamics': from_ensemble(nets.dynamics),
            'reward': from_tdmpc_mlp(nets.reward),
            'pi_net': from_tdmpc_mlp(nets.pi_net),
            'Qs': from_ensemble(nets.Qs),
            'Qs_target': from_ensemble(nets.Qs_target),
            'bins': jnp.asarray(_np(nets.bins))}


def to_tdmpc_nets(p, nets):
    nets = _unwrap(nets)
    to_tdmpc_mlp(p['encoder'], nets.encoder)
    to_ensemble(p['dynamics'], nets.dynamics)
    to_tdmpc_mlp(p['reward'], nets.reward)
    to_tdmpc_mlp(p['pi_net'], nets.pi_net)
    to_ensemble(p['Qs'], nets.Qs)
    to_ensemble(p['Qs_target'], nets.Qs_target)
