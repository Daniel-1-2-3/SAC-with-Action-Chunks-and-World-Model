""" torch.optim.Adam semantics, exactly (no weight decay, no amsgrad):

        m <- b1 m + (1-b1) g            v <- b2 v + (1-b2) g^2
        p <- p - (lr / (1-b1^t)) * m / (sqrt(v) / sqrt(1-b2^t) + eps)

    Note where torch puts eps: OUTSIDE the bias correction of sqrt(v) --
    optax.adam instead corrects m and v first and then divides by
    (sqrt(v_hat) + eps). The two differ at eps scale, so Adam is hand-rolled
    here to the torch formula (E3 checks one step to relative 1e-5).

    Gradient clipping mirrors torch.nn.utils.clip_grad_norm_: one global
    L2 norm over every gradient in the tree, scale by max_norm/(norm+1e-6)
    only when norm > max_norm.
"""

import jax
import jax.numpy as jnp


def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return {'m': zeros, 'v': jax.tree.map(jnp.zeros_like, params),
            'step': jnp.zeros((), jnp.int32)}


def adam_step(params, grads, state, lr, b1=0.9, b2=0.999, eps=1e-8):
    step = state['step'] + 1
    # torch computes the bias corrections as PYTHON (double) scalars even
    # for float32 parameters. A traced f32 pow loses ~1e-5 relative through
    # 1 - b2**t (pow error amplified 1000x by the subtraction), so compute
    # 1 - b**t as -expm1(t*log(b)) in the widest dtype available.
    t = step.astype(jnp.result_type(float))
    bc1 = -jnp.expm1(t * jnp.log(jnp.asarray(b1, t.dtype)))
    bc2_sqrt = jnp.sqrt(-jnp.expm1(t * jnp.log(jnp.asarray(b2, t.dtype))))
    m = jax.tree.map(lambda m_, g: b1 * m_ + (1 - b1) * g, state['m'], grads)
    v = jax.tree.map(lambda v_, g: b2 * v_ + (1 - b2) * g * g,
                     state['v'], grads)
    new_params = jax.tree.map(
        lambda p, m_, v_: p - (lr / bc1) * m_ / (jnp.sqrt(v_) / bc2_sqrt + eps),
        params, m, v)
    return new_params, {'m': m, 'v': v, 'step': step}


def global_norm(grads):
    leaves = jax.tree.leaves(grads)
    return jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in leaves))


def clip_by_global_norm(grads, max_norm):
    """ torch clip_grad_norm_: scale by max_norm / (norm + 1e-6) iff
        norm > max_norm. Returns (clipped grads, pre-clip norm). """
    norm = global_norm(grads)
    scale = jnp.where(norm > max_norm, max_norm / (norm + 1e-6), 1.0)
    return jax.tree.map(lambda g: g * scale, grads), norm
