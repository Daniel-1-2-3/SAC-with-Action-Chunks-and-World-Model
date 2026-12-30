""" The networks, as pure functions over parameter dictionaries, so that a
    whole set of them can carry a leading seed axis.

    The policy and critic networks follow official QC (flax defaults: GELU in
    its tanh approximation, LayerNorm eps 1e-6). The world model follows
    TD-MPC2 (Mish, LayerNorm eps 1e-5). Dropout is off unless a mask is
    given. """

import math

import jax
import jax.numpy as jnp

LN_EPS = 1e-5  # torch nn.LayerNorm / EnsembleMLP default


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------

def mish(x):
    """ torch F.mish: x * tanh(softplus(x)). """
    return x * jnp.tanh(jax.nn.softplus(x))


def layer_norm(x, g, b):
    """ torch nn.LayerNorm semantics: biased variance, eps inside rsqrt. """
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + LN_EPS) * g + b


def simnorm(x, dim=8):
    """ SimNorm: softmax over groups of `dim`. """
    shape = x.shape
    x = x.reshape(*shape[:-1], -1, dim)
    x = jax.nn.softmax(x, axis=-1)
    return x.reshape(*shape)


def linear(p, x):
    return x @ p['w'] + p['b']


# --------------------------------------------------------------------------
# symlog two-hot values (TD-MPC2)
# --------------------------------------------------------------------------

def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x):
    return jnp.sign(x) * (jnp.exp(jnp.abs(x)) - 1)


def two_hot(x, vmin, vmax, num_bins):
    """ x (..., 1) -> weights over the two nearest bins (..., num_bins). """
    bin_size = (vmax - vmin) / (num_bins - 1)
    x = jnp.clip(symlog(x), vmin, vmax).squeeze(-1)
    frac = (x - vmin) / bin_size
    bin_idx = jnp.clip(jnp.floor(frac).astype(jnp.int32), 0, num_bins - 1)
    bin_offset = (frac - jnp.floor(frac))[..., None]
    lo = jax.nn.one_hot(bin_idx, num_bins, dtype=x.dtype)
    hi = jax.nn.one_hot((bin_idx + 1) % num_bins, num_bins, dtype=x.dtype)
    return lo * (1 - bin_offset) + hi * bin_offset


def from_two_hot(logits, bins):
    probs = jax.nn.softmax(logits, axis=-1)
    return symexp((probs * bins).sum(-1, keepdims=True))


def soft_ce(logits, target, vmin, vmax, num_bins):
    pred = jax.nn.log_softmax(logits, axis=-1)
    tgt = two_hot(target, vmin, vmax, num_bins)
    return -(tgt * pred).sum(-1, keepdims=True)


def gaussian_logprob(eps, log_std):
    residual = (-0.5 * eps**2 - log_std).sum(-1, keepdims=True)
    return residual - 0.5 * eps.shape[-1] * math.log(2 * math.pi)


def squash(mu, pi, log_pi):
    """ tanh squash + log-density correction. """
    mu = jnp.tanh(mu)
    pi = jnp.tanh(pi)
    log_pi = log_pi - jnp.log(jax.nn.relu(1 - pi**2) + 1e-6).sum(
        -1, keepdims=True)
    return mu, pi, log_pi


# --------------------------------------------------------------------------
# policy and critic networks (official QC)
# --------------------------------------------------------------------------
# Per hidden layer Dense -> GELU -> LayerNorm (critics only), then a plain
# Dense. Params: {'lin': [linear...], 'ln': [ln...] or []}.

FLAX_LN_EPS = 1e-6


def gelu_flax(x):
    return jax.nn.gelu(x, approximate=True)


def layer_norm_flax(x, g, b):
    """ flax nn.LayerNorm, operation for operation (its fast variance and
        its order of products), so results match official QC's to rounding.
        """
    mu = x.mean(-1, keepdims=True)
    mu2 = (x * x).mean(-1, keepdims=True)
    var = jnp.maximum(0.0, mu2 - mu * mu)
    mul = jax.lax.rsqrt(var + FLAX_LN_EPS) * g
    return (x - mu) * mul + b


def qc_mlp_apply(p, x):
    lns = p['ln']
    for i, lin_p in enumerate(p['lin'][:-1]):
        x = gelu_flax(linear(lin_p, x))
        if lns:
            x = layer_norm_flax(x, lns[i]['g'], lns[i]['b'])
    return linear(p['lin'][-1], x)


def actor_vf_apply(p, feat, chunk, t=None):
    """ ActorVectorField: concat(feat, chunk[, t]) -> mlp. No output
        squashing; callers clip. """
    parts = [feat, chunk] if t is None else [feat, chunk, t]
    return qc_mlp_apply(p, jnp.concatenate(parts, axis=-1))


def critic_apply(p, feat, chunk):
    """ The critic ensemble, every member's mlp stacked on axis 0:
        (ensemble, B, 1). """
    h = jnp.concatenate([feat, chunk], axis=-1)
    return jnp.stack([qc_mlp_apply(m, h) for m in p['members']],
                     axis=0)


def qc_init_linear(key, in_dim, out_dim, dtype=jnp.float32):
    """ Xavier/Glorot-uniform weight, zero bias,
        on EVERY Dense layer, output layers included. """
    limit = math.sqrt(6.0 / (in_dim + out_dim))
    w = jax.random.uniform(key, (in_dim, out_dim), dtype, -limit, limit)
    return {'w': w, 'b': jnp.zeros((out_dim,), dtype)}


def qc_mlp_init(key, in_dim, hidden_dim, num_layers, out_dim, layer_norm):
    keys = jax.random.split(key, num_layers + 1)
    lin, ln = [], []
    d = in_dim
    for i in range(num_layers):
        lin.append(qc_init_linear(keys[i], d, hidden_dim))
        if layer_norm:
            ln.append({'g': jnp.ones((hidden_dim,)),
                       'b': jnp.zeros((hidden_dim,))})
        d = hidden_dim
    lin.append(qc_init_linear(keys[-1], d, out_dim))
    return {'lin': lin, 'ln': ln}


# --------------------------------------------------------------------------
# world-model networks (TD-MPC2)
# --------------------------------------------------------------------------
# num_layers blocks (Linear -> LayerNorm -> Mish), then a plain Linear, or a
# block whose activation is SimNorm (encoder and dynamics).
# Params: {'blocks': [{'w','b','g','lb'}...], 'out': {'w','b'} or
# {'w','b','g','lb'}}; out_act is static.

def normed_block_apply(bp, x, act, dropout_mask=None):
    x = x @ bp['w'] + bp['b']
    if dropout_mask is not None:
        x = x * dropout_mask
    x = layer_norm(x, bp['g'], bp['lb'])
    return act(x)


def tdmpc_mlp_apply(p, x, out_act=None, simnorm_dim=8):
    for bp in p['blocks']:
        x = normed_block_apply(bp, x, mish)
    if out_act is None:
        return linear(p['out'], x)
    assert out_act == 'simnorm', out_act
    return normed_block_apply(p['out'], x, lambda h: simnorm(h, simnorm_dim))


def ensemble_apply(p, x, out_act=None, simnorm_dim=8, idx=None,
                   dropout_mask=None):
    """ x: (B, in) shared, or (E, B, in). Weights (E, in, out), biases/ln
        (E, 1, out). idx picks a subset of members. dropout_mask multiplies
        the first layer's activations. """
    weights, biases = p['weights'], p['biases']
    ln_w, ln_b = p['ln_w'], p['ln_b']
    # A LayerNorm follows every hidden layer, plus the output layer iff it
    # has an out_act -- so the
    # output is normed exactly when there are as many LayerNorms as layers.
    out_normed = len(ln_w) == len(weights)
    if idx is not None:
        weights = [w[idx] for w in weights]
        biases = [b[idx] for b in biases]
        ln_w = [w[idx] for w in ln_w]
        ln_b = [b[idx] for b in ln_b]
    if x.ndim == 2:
        x = jnp.broadcast_to(x[None], (weights[0].shape[0], *x.shape))
    n_layers = len(weights)
    num_hidden = n_layers - 1
    j = 0
    for i in range(n_layers):
        x = jnp.matmul(x, weights[i]) + biases[i]
        normed = (i < num_hidden) or out_normed
        if normed:
            if i == 0 and dropout_mask is not None:
                x = x * dropout_mask
            x = layer_norm(x, ln_w[j], ln_b[j])
            if i < num_hidden:
                x = mish(x)
            else:
                assert out_act == 'simnorm', out_act
                x = simnorm(x, simnorm_dim)
            j += 1
    return x


def tdmpc_init_linear(key, in_dim, out_dim, dtype=jnp.float32):
    """ Normal(0, 0.02) weights, zero bias. """
    w = 0.02 * jax.random.truncated_normal(
        key, -100.0, 100.0, (in_dim, out_dim), dtype)
    return {'w': w, 'b': jnp.zeros((out_dim,), dtype)}


def tdmpc_mlp_init(key, in_dim, hidden_dim, out_dim, num_layers,
                   out_normed=False):
    keys = jax.random.split(key, num_layers + 1)
    blocks, d = [], in_dim
    for i in range(num_layers):
        lp = tdmpc_init_linear(keys[i], d, hidden_dim)
        blocks.append({'w': lp['w'], 'b': lp['b'],
                       'g': jnp.ones((hidden_dim,)),
                       'lb': jnp.zeros((hidden_dim,))})
        d = hidden_dim
    out = tdmpc_init_linear(keys[-1], d, out_dim)
    if out_normed:
        out = {'w': out['w'], 'b': out['b'],
               'g': jnp.ones((out_dim,)), 'lb': jnp.zeros((out_dim,))}
    return {'blocks': blocks, 'out': out}


def ensemble_init(key, num, in_dim, hidden_dim, out_dim, num_layers,
                  out_normed=False):
    """ A stack of num MLPs. """
    dims = [in_dim] + [hidden_dim] * num_layers + [out_dim]
    weights, biases, ln_w, ln_b = [], [], [], []
    keys = jax.random.split(key, len(dims) - 1)
    for i in range(len(dims) - 1):
        w = 0.02 * jax.random.truncated_normal(
            keys[i], -100.0, 100.0, (num, dims[i], dims[i + 1]))
        weights.append(w)
        biases.append(jnp.zeros((num, 1, dims[i + 1])))
        if (i < num_layers) or out_normed:
            ln_w.append(jnp.ones((num, 1, dims[i + 1])))
            ln_b.append(jnp.zeros((num, 1, dims[i + 1])))
    return {'weights': weights, 'biases': biases, 'ln_w': ln_w, 'ln_b': ln_b}


# --------------------------------------------------------------------------
# world-model heads
# --------------------------------------------------------------------------

LOG_STD_MIN, LOG_STD_MAX = -10.0, 2.0


def encode(p, obs, simnorm_dim=8):
    return tdmpc_mlp_apply(p['encoder'], obs, out_act='simnorm',
                           simnorm_dim=simnorm_dim)


def next_all(p, z, action, simnorm_dim=8):
    """ Every dynamics head, (num_dyn, B, latent). """
    return ensemble_apply(p['dynamics'], jnp.concatenate([z, action], -1),
                          out_act='simnorm', simnorm_dim=simnorm_dim)


def reward_logits(p, z, action):
    return tdmpc_mlp_apply(p['reward'], jnp.concatenate([z, action], -1))


def pi(p, z, eps, action_dim):
    """ The policy prior; eps is its normal draw. Returns (mu, action,
        log_prob, scaled_entropy). """
    out = tdmpc_mlp_apply(p['pi_net'], z)
    mu, log_std = jnp.split(out, 2, axis=-1)
    log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (
        jnp.tanh(log_std) + 1)
    log_prob = gaussian_logprob(eps, log_std)
    scaled_log_prob = log_prob * action_dim
    mu, action, log_prob = squash(mu, mu + eps * jnp.exp(log_std), log_prob)
    entropy_scale = scaled_log_prob / (log_prob + 1e-8)
    return mu, action, log_prob, -log_prob * entropy_scale


def q_logits(p, z, action, target=False, idx=None, dropout_mask=None):
    """ (num_q or len(idx), B, num_bins). """
    heads = p['Qs_target'] if target else p['Qs']
    x = jnp.concatenate([z, action], axis=-1)
    return ensemble_apply(heads, x, idx=idx,
                          dropout_mask=None if target else dropout_mask)


def q_values(p, z, action, target=False, idx=None, dropout_mask=None):
    return from_two_hot(q_logits(p, z, action, target, idx, dropout_mask),
                        p['bins'])


def q_subset(p, z, action, idx2, reduce='min', target=False,
             dropout_mask=None):
    """ Value from the two heads idx2, or from all (reduce mean). """
    if reduce == 'mean':
        return q_values(p, z, action, target,
                        dropout_mask=dropout_mask).mean(0)
    q = q_values(p, z, action, target, idx=idx2, dropout_mask=dropout_mask)
    return q.min(0) if reduce == 'min' else q.mean(0)


def tdmpc_nets_init(key, obs_dim, action_dim, latent_dim=512, mlp_dim=512,
                    enc_dim=256, enc_layers=2, simnorm_dim=8, num_q=5,
                    num_bins=101, vmin=-10.0, vmax=10.0, num_dyn=1,
                    q_action_dim=None):
    """ All world-model networks. Reward and value heads start at zero; the
        target heads start as a copy. """
    if q_action_dim is None:
        q_action_dim = action_dim
    k_enc, k_dyn, k_rew, k_pi, k_q = jax.random.split(key, 5)
    encoder = tdmpc_mlp_init(k_enc, obs_dim, enc_dim, latent_dim,
                             max(enc_layers - 1, 1), out_normed=True)
    dynamics = ensemble_init(k_dyn, num_dyn, latent_dim + action_dim,
                             mlp_dim, latent_dim, 2, out_normed=True)
    reward = tdmpc_mlp_init(k_rew, latent_dim + action_dim, mlp_dim,
                            num_bins, 2)
    reward['out']['w'] = jnp.zeros_like(reward['out']['w'])
    pi_net = tdmpc_mlp_init(k_pi, latent_dim, mlp_dim, 2 * action_dim, 2)
    qs = ensemble_init(k_q, num_q, latent_dim + q_action_dim, mlp_dim,
                       num_bins, 2)
    qs['weights'][-1] = jnp.zeros_like(qs['weights'][-1])
    return {'encoder': encoder, 'dynamics': dynamics, 'reward': reward,
            'pi_net': pi_net, 'Qs': qs,
            'Qs_target': jax.tree.map(lambda x: x, qs),
            'bins': jnp.linspace(vmin, vmax, num_bins)}
