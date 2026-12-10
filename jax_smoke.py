""" Part 3 JAX smoke test, to run in a SEPARATE virtual environment on
    the pod (never in the training environment: installing jax[cuda12]
    next to torch has clobbered torch's CUDA libraries before). It
    creates the task environment, jits a small MLP forward and backward
    on the GPU, and prints jax.devices() and the timings. Exits nonzero
    if JAX sees no GPU (the Blackwell card has failed with a PTX error
    on older JAX; that failure rules JAX out). """

import os

os.environ.setdefault('MUJOCO_GL', 'egl')

import sys
import time


def main():
    import jax
    import jax.numpy as jnp
    print('jax', jax.__version__, '| devices:', jax.devices())
    if not any(d.platform == 'gpu' for d in jax.devices()):
        print('no GPU device visible to JAX; JAX is out')
        return 1

    key = jax.random.PRNGKey(0)
    sizes = [(512, 1024), (1024, 1024), (1024, 25)]
    params = []
    for fan_in, fan_out in sizes:
        key, sub = jax.random.split(key)
        params.append((jax.random.normal(sub, (fan_in, fan_out)) * 0.02,
                       jnp.zeros(fan_out)))

    def forward(params, x):
        for weight, bias in params[:-1]:
            x = jax.nn.gelu(x @ weight + bias)
        weight, bias = params[-1]
        return x @ weight + bias

    def loss(params, x, y):
        return ((forward(params, x) - y) ** 2).mean()

    grad = jax.jit(jax.grad(loss))
    x = jax.random.normal(key, (256, 512))
    y = jax.random.normal(key, (256, 25))

    start = time.perf_counter()
    jax.block_until_ready(grad(params, x, y))
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(100):
        out = grad(params, x, y)
    jax.block_until_ready(out)
    step_seconds = (time.perf_counter() - start) / 100
    print(f'jit compile: {compile_seconds:.2f} s | '
          f'per forward+backward after compile: {step_seconds * 1000:.3f} ms')

    import ogbench
    environment = ogbench.make_env_and_datasets(
        'cube-triple-play-singletask-task4-v0', env_only=True)
    _observation, _info = environment.reset(seed=0)
    print('environment ok:', environment.observation_space.shape,
          environment.action_space.shape)
    environment.close()
    print('JAX SMOKE PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
