""" The networks, as pure functions over parameter pytrees.

    Every function mirrors one PyTorch reference (file:line in the
    docstring); JAX_PORT_REPORT.md part B records the numeric checks.
    Parameters are plain dicts/lists of jnp arrays so the whole tree can be
    vmapped over a leading seed axis later with no module machinery.

    Conventions:
    - Linear weights are stored (in_dim, out_dim) -- the TRANSPOSE of
      torch's nn.Linear (out, in) -- so application is x @ w + b. The
      converter (convert.py) does the transpose.
    - EnsembleMLP weights are stored (E, in, out), exactly torch's layout
      (its baddbmm is x @ w + b already).
    - LayerNorm epsilon is 1e-5 everywhere (torch's default; flax's would
      be 1e-6 -- a known port trap).
    - GELU is exact (erf), matching torch nn.GELU's default; jax.nn.gelu
      defaults to the tanh approximation, so approximate=False is passed.
    - Dropout is OFF unless an explicit mask is given: the equivalence
      harness replays torch's masks, training passes keys.
"""

import math

import jax
import jax.numpy as jnp

LN_EPS = 1e-5  # torch nn.LayerNorm / EnsembleMLP default


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------

def gelu(x):
    """ torch nn.GELU() default: the exact erf form. """
    return jax.nn.gelu(x, approximate=False)


def mish(x):
    """ torch F.mish: x * tanh(softplus(x)). """
    return x * jnp.tanh(jax.nn.softplus(x))


def layer_norm(x, g, b):
    """ torch nn.LayerNorm semantics: biased variance, eps inside rsqrt. """
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + LN_EPS) * g + b


def simnorm(x, dim=8):
    """ tdmpc/model.py:105-120 SimNorm: softmax over groups of `dim`. """
    shape = x.shape
    x = x.reshape(*shape[:-1], -1, dim)
    x = jax.nn.softmax(x, axis=-1)
    return x.reshape(*shape)


def linear(p, x):
    return x @ p['w'] + p['b']


# --------------------------------------------------------------------------
# symlog two-hot machinery (tdmpc/model.py:37-75)
# --------------------------------------------------------------------------

def symlog(x):
    return jnp.sign(x) * jnp.log1p(jnp.abs(x))


def symexp(x):
    return jnp.sign(x) * (jnp.exp(jnp.abs(x)) - 1)


def two_hot(x, vmin, vmax, num_bins):
    """ tdmpc/model.py:45-60, including the (bin_idx + 1) % num_bins wrap
        at the top edge (where the offset is 0, so the wrap contributes
        nothing). x: (..., 1) -> (..., num_bins). """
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
    """ tdmpc/model.py:78-81. """
    residual = (-0.5 * eps**2 - log_std).sum(-1, keepdims=True)
    return residual - 0.5 * eps.shape[-1] * math.log(2 * math.pi)


def squash(mu, pi, log_pi):
    """ tdmpc/model.py:84-89: tanh squash + log-density correction,
        including the relu(1 - pi^2) + 1e-6 guard. """
    mu = jnp.tanh(mu)
    pi = jnp.tanh(pi)
    log_pi = log_pi - jnp.log(jax.nn.relu(1 - pi**2) + 1e-6).sum(
        -1, keepdims=True)
    return mu, pi, log_pi


# --------------------------------------------------------------------------
# QC-FQL networks (sac_chunked/sac_chunk_agent.py:20-74)
# --------------------------------------------------------------------------
# build_mlp (:30-43): per hidden layer Dense -> GELU -> LayerNorm(optional),
# output a plain Dense. Params: {'lin': [linear...], 'ln': [ln...] or []}.

def qc_mlp_apply(p, x):
    lns = p['ln']
    for i, lin_p in enumerate(p['lin'][:-1]):
        x = gelu(linear(lin_p, x))
        if lns:
            x = layer_norm(x, lns[i]['g'], lns[i]['b'])
    return linear(p['lin'][-1], x)


def actor_vf_apply(p, feat, chunk, t=None):
    """ ActorVectorField (:44-60): concat(feat, chunk[, t]) -> mlp. No
        output squashing; callers clip. """
    parts = [feat, chunk] if t is None else [feat, chunk, t]
    return qc_mlp_apply(p, jnp.concatenate(parts, axis=-1))


def critic_apply(p, feat, chunk):
    """ ChunkCritic (:62-74): stack every member's mlp on axis 0,
        (ensemble, B, 1). """
    h = jnp.concatenate([feat, chunk], axis=-1)
    return jnp.stack([qc_mlp_apply(m, h) for m in p['members']], axis=0)


# -- flax-semantics twins, used ONLY by the official-QC arm (--arm=qc) ----
# The official repo's networks (qc utils/networks.py MLP) run flax
# defaults: nn.gelu is the TANH APPROXIMATION (jax.nn.gelu default
# approximate=True) and nn.LayerNorm's eps is 1e-6. The torch-ported
# engines use exact erf GELU and eps 1e-5. The qc arm is the official
# agent, so its forward passes carry the official numerics; no torch-
# ported path calls these.

FLAX_LN_EPS = 1e-6


def gelu_flax(x):
    return jax.nn.gelu(x, approximate=True)


def layer_norm_flax(x, g, b):
    """ flax nn.LayerNorm defaults, mirrored operation for operation
        (flax/linen/normalization.py _compute_stats/_normalize):
        use_fast_variance's var = max(0, E[x^2] - E[x]^2), eps 1e-6, and
        the scale multiplied into rsqrt BEFORE the elementwise product.
        Each differs from the torch layer_norm above at float32 rounding,
        which is exactly what the official-QC equivalence proof bars. """
    mu = x.mean(-1, keepdims=True)
    mu2 = (x * x).mean(-1, keepdims=True)
    var = jnp.maximum(0.0, mu2 - mu * mu)
    mul = jax.lax.rsqrt(var + FLAX_LN_EPS) * g
    return (x - mu) * mul + b


def qc_mlp_apply_flax(p, x):
    lns = p['ln']
    for i, lin_p in enumerate(p['lin'][:-1]):
        x = gelu_flax(linear(lin_p, x))
        if lns:
            x = layer_norm_flax(x, lns[i]['g'], lns[i]['b'])
    return linear(p['lin'][-1], x)


def actor_vf_apply_flax(p, feat, chunk, t=None):
    parts = [feat, chunk] if t is None else [feat, chunk, t]
    return qc_mlp_apply_flax(p, jnp.concatenate(parts, axis=-1))


def critic_apply_flax(p, feat, chunk):
    h = jnp.concatenate([feat, chunk], axis=-1)
    return jnp.stack([qc_mlp_apply_flax(m, h) for m in p['members']],
                     axis=0)


def qc_init_linear(key, in_dim, out_dim, dtype=jnp.float32):
    """ _reference_init (:20-28): Xavier/Glorot-uniform weight, zero bias,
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
# TD-MPC2 networks (tdmpc/model.py:96-365)
# --------------------------------------------------------------------------
# mlp (:140-152): num_layers NormedLinear blocks (Linear -> LayerNorm ->
# Mish), then a plain Linear, or a NormedLinear whose activation is the
# out_act (the encoder's and dynamics' SimNorm). Dropout sits on the FIRST
# hidden layer only, between Linear and LayerNorm, and is off here (the
# only dropout in the model is the Q ensemble's, handled in ensemble_apply).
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
    """ EnsembleMLP.forward (tdmpc/model.py:195-215). x: (B, in) shared, or
        (E, B, in). Weights (E, in, out), biases/ln (E, 1, out). idx picks a
        subset of members (a fixed-length array -- shapes stay static).
        dropout_mask, if given, multiplies the FIRST layer's pre-norm
        activations (the only dropout site, model.py:205-206); training
        passes a mask of 0/(1/keep) values, eval passes None. """
    weights, biases = p['weights'], p['biases']
    ln_w, ln_b = p['ln_w'], p['ln_b']
    # A LayerNorm follows every hidden layer, plus the output layer iff it
    # has an out_act (torch's `normed` flags, model.py:185-189) -- so the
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
    """ weight_init (tdmpc/model.py:96-102): torch trunc_normal_(std=0.02)
        with its default ABSOLUTE bounds [-2, 2] -- at std 0.02 that is
        +/-100 sigma, i.e. effectively an untruncated normal -- and zero
        bias. jax truncated_normal takes bounds in sigma units. """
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
    """ EnsembleMLP.__init__ (tdmpc/model.py:167-190): trunc-normal 0.02
        per member, zero biases, LayerNorm 1/0; a LayerNorm follows every
        hidden layer, and the output layer iff out_act is set. """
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
# TD-MPC2 heads (tdmpc/model.py:294-365)
# --------------------------------------------------------------------------

LOG_STD_MIN, LOG_STD_MAX = -10.0, 2.0  # model.py:250


def encode(p, obs, simnorm_dim=8):
    return tdmpc_mlp_apply(p['encoder'], obs, out_act='simnorm',
                           simnorm_dim=simnorm_dim)


def next_all(p, z, action, simnorm_dim=8):
    """ model.py:297-299: every dynamics head, (num_dyn, B, latent). """
    return ensemble_apply(p['dynamics'], jnp.concatenate([z, action], -1),
                          out_act='simnorm', simnorm_dim=simnorm_dim)


def next_mean(p, z, action, simnorm_dim=8):
    """ model.py:301-306: the ensemble mean (convex, stays on simplices). """
    preds = next_all(p, z, action, simnorm_dim)
    return preds[0] if preds.shape[0] == 1 else preds.mean(0)


def reward_logits(p, z, action):
    return tdmpc_mlp_apply(p['reward'], jnp.concatenate([z, action], -1))


def pi(p, z, eps, action_dim):
    """ model.py:315-335. eps is the standard-normal draw (explicit, so the
        harness can replay torch's). Returns (mu, action, log_prob,
        scaled_entropy). """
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
    """ model.py:337-344. (num_q or len(idx), B, num_bins). The target
        heads never see dropout (model.py:284-290 train() override). """
    heads = p['Qs_target'] if target else p['Qs']
    x = jnp.concatenate([z, action], axis=-1)
    return ensemble_apply(heads, x, idx=idx,
                          dropout_mask=None if target else dropout_mask)


def q_values(p, z, action, target=False, idx=None, dropout_mask=None):
    return from_two_hot(q_logits(p, z, action, target, idx, dropout_mask),
                        p['bins'])


def q_subset(p, z, action, idx2, reduce='min', target=False,
             dropout_mask=None):
    """ model.py:350-365 with the two random heads passed EXPLICITLY as
        idx2 (the caller draws them; 'mean' ignores idx2 and uses all). """
    if reduce == 'mean':
        return q_values(p, z, action, target,
                        dropout_mask=dropout_mask).mean(0)
    q = q_values(p, z, action, target, idx=idx2, dropout_mask=dropout_mask)
    return q.min(0) if reduce == 'min' else q.mean(0)


def tdmpc_nets_init(key, obs_dim, action_dim, latent_dim=512, mlp_dim=512,
                    enc_dim=256, enc_layers=2, simnorm_dim=8, num_q=5,
                    num_bins=101, vmin=-10.0, vmax=10.0, num_dyn=1,
                    q_action_dim=None):
    """ TDMPC2Nets.__init__ (tdmpc/model.py:230-282): trunc-normal init
        everywhere, then the reward head's and every Q head's OUTPUT layer
        zeroed; the target Q heads are a copy made AFTER the zeroing. """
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
