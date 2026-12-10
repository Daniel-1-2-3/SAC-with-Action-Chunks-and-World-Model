""" Shared harness for the equivalence checks E2-E9.

    The reference draws its randomness inside the update (noise, dropout
    masks, random head picks). ScriptedRNG generates every draw in numpy
    and (a) feeds it to torch through monkeypatches, (b) logs it in order
    so the JAX side replays the IDENTICAL arrays. The patches cover exactly
    the reference's draw sites:
        torch.randn_like   pi's eps (model.py:330), bc_z0 (:361 via
                           randn_like)
        torch.rand         the BC flow time (:362)
        torch.randn        ChunkAgent.noise (:153-154)
        torch.randperm     q_subset's two random heads (model.py:363)
        F.dropout          the Q ensemble's first-layer dropout
                           (model.py:205-206)
"""

import contextlib
import pathlib
import sys
import types

import numpy as np
import torch
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

REPO = pathlib.Path(__file__).resolve().parents[2]

OBS_DIM = 97
ACTION_DIM = 5
CHUNK_LEN = 5
NUM_DYN = 4
GAMMA = 0.99


def load_yaml_defaults():
    with open(REPO / 'configs.yaml') as f:
        return yaml.safe_load(f)['defaults']


def torch_tdmpc_cfg():
    d = dict(load_yaml_defaults()['tdmpc'])
    d['compile_nets'] = False
    for k, v in d.items():
        if isinstance(v, str):
            try:
                d[k] = float(v)   # yaml reads '3e-4' as a string
            except ValueError:
                pass
    return types.SimpleNamespace(**d)


def wm_cfg_dict():
    """ The static config dict jax_engine.wm consumes. """
    d = load_yaml_defaults()['tdmpc']
    return {'gamma': GAMMA, 'chunk_len': CHUNK_LEN, 'q_mode': d['q_mode'],
            'rho': float(d['rho']), 'tau': float(d['tau']),
            'lr': float(d['lr']), 'enc_lr_scale': float(d['enc_lr_scale']),
            'grad_clip_norm': float(d['grad_clip_norm']),
            'consistency_coef': float(d['consistency_coef']),
            'reward_coef': float(d['reward_coef']),
            'value_coef': float(d['value_coef']),
            'entropy_coef': float(d['entropy_coef']),
            'vmin': float(d['vmin']), 'vmax': float(d['vmax']),
            'num_bins': int(d['num_bins']), 'mlp_dim': int(d['mlp_dim']),
            'num_q': int(d['num_q']), 'dropout': float(d['dropout'])}


def qc_cfg_dict():
    c = load_yaml_defaults()['chunk']
    return {'alpha': float(c['alpha']), 'flow_steps': int(c['flow_steps']),
            'q_agg': str(c['q_agg']), 'chunk_len': int(c['chunk_len']),
            'action_dim': ACTION_DIM, 'lr': float(c['lr']),
            'critic_target_tau': float(c['critic_target_tau']),
            'hidden_dim': int(c['hidden_dim']),
            'num_layers': int(c['num_layers']),
            'ensemble': int(c['ensemble']), 'gamma': float(c['gamma'])}


def build_torch_chunk_agent(seed=0):
    from sac_chunked.sac_chunk_agent import ChunkAgent
    c = qc_cfg_dict()
    torch.manual_seed(seed)
    agent = ChunkAgent(OBS_DIM, ACTION_DIM, CHUNK_LEN, 'cpu', lr=c['lr'],
                       hidden_dim=c['hidden_dim'],
                       num_layers=c['num_layers'],
                       critic_target_tau=c['critic_target_tau'],
                       ensemble=c['ensemble'], alpha=c['alpha'],
                       flow_steps=c['flow_steps'], q_agg=c['q_agg'],
                       actor_layer_norm=False, critic_layer_norm=True,
                       compile_nets=False)
    return agent


def build_torch_tdmpc(seed=0, track_novelty=True):
    from tdmpc.agent import TDMPC2Model
    torch.manual_seed(seed)
    model = TDMPC2Model(OBS_DIM, ACTION_DIM, 'cpu', torch_tdmpc_cfg(),
                        GAMMA, num_dyn=NUM_DYN, chunk_len=CHUNK_LEN)
    model.track_novelty_reference = track_novelty
    # Nonzero reward/Q outputs so the value/reward paths are exercised
    # (their output layers are zero-initialized).
    with torch.no_grad():
        model.net.reward[-1].weight.normal_(0, 0.02)
        model.net.Qs.weights[-1].normal_(0, 0.02)
        model.net.Qs_target.weights[-1].normal_(0, 0.02)
    return model


class ScriptedRNG:
    """ numpy-driven draws, logged in order. kinds: normal, uniform, perm,
        dropout. dtype float64 serves the E3 float64 evidence mode. """

    def __init__(self, seed, dtype=np.float32):
        self.rng = np.random.default_rng(seed)
        self.dtype = dtype
        self.log = []

    def normal(self, shape):
        a = self.rng.standard_normal(shape).astype(self.dtype)
        self.log.append(('normal', a))
        return a

    def uniform(self, shape):
        a = self.rng.random(shape).astype(self.dtype)
        self.log.append(('uniform', a))
        return a

    def perm(self, n):
        a = self.rng.permutation(n).astype(np.int64)
        self.log.append(('perm', a))
        return a

    def dropout_mask(self, shape, p):
        keep = (self.rng.random(shape) >= p).astype(self.dtype) / (1.0 - p)
        self.log.append(('dropout', keep))
        return keep

    def take(self, kind, shape=None):
        """ Pop the next logged draw, asserting its kind (and shape). """
        k, a = self.log.pop(0)
        assert k == kind, (k, kind)
        if shape is not None:
            assert tuple(a.shape) == tuple(shape), (a.shape, shape)
        return a


@contextlib.contextmanager
def scripted_torch_rng(script):
    """ Route every torch draw the reference makes through `script`. """
    import torch.nn.functional as F
    saved = (torch.randn_like, torch.rand, torch.randn, torch.randperm,
             F.dropout)

    def randn_like(t, **kw):
        return torch.from_numpy(script.normal(tuple(t.shape))).to(t.dtype)

    def rand(*shape, **kw):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return torch.from_numpy(script.uniform(tuple(shape)))

    def randn(*shape, **kw):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return torch.from_numpy(script.normal(tuple(shape)))

    def randperm(n, **kw):
        return torch.from_numpy(script.perm(n))

    def dropout(x, p=0.5, training=True, inplace=False):
        assert not inplace
        if not training or p == 0.0:
            return x
        mask = torch.from_numpy(script.dropout_mask(tuple(x.shape), p))
        return x * mask

    torch.randn_like = randn_like
    torch.rand = rand
    torch.randn = randn
    torch.randperm = randperm
    F.dropout = dropout
    try:
        yield script
    finally:
        (torch.randn_like, torch.rand, torch.randn, torch.randperm,
         F.dropout) = saved


def make_qc_batch(rng, batch_size, dtype=np.float32):
    """ A synthetic sample_chunks batch (replay.py:149-170 shapes), with
        some invalid rows/positions so the masking terms are exercised. """
    b = batch_size
    feat = rng.standard_normal((b, OBS_DIM)).astype(dtype)
    chunk = np.clip(rng.standard_normal((b, CHUNK_LEN * ACTION_DIM)), -1,
                    1).astype(dtype)
    reward = rng.uniform(-4, 0, (b, 1)).astype(dtype)
    mask = (rng.random((b, 1)) > 0.1).astype(dtype)
    valid = (rng.random((b, 1)) > 0.15).astype(dtype)
    step_valid = (rng.random((b, CHUNK_LEN)) > 0.1).astype(dtype)
    next_feat = rng.standard_normal((b, OBS_DIM)).astype(dtype)
    return {'obs': feat, 'chunk': chunk, 'reward': reward, 'mask': mask,
            'valid': valid, 'step_valid': step_valid, 'next_obs': next_feat}


def make_wm_batch(rng, batch_size, horizon=CHUNK_LEN,
                  dtype=np.float32):
    b, h = batch_size, horizon
    valid = (rng.random((b, h, 1)) > 0.15).astype(dtype)
    # valid is cumulative in real windows (once past the episode end it
    # stays 0); enforce that so the novelty keep-mask is realistic
    valid = np.cumprod(valid, axis=1).astype(dtype)
    return {'obs': rng.standard_normal((b, h, OBS_DIM)).astype(dtype),
            'next_obs': rng.standard_normal((b, h, OBS_DIM))
            .astype(dtype),
            'action': np.clip(rng.standard_normal((b, h, ACTION_DIM)), -1, 1)
            .astype(dtype),
            'reward': rng.uniform(-4, 0, (b, h, 1)).astype(dtype),
            'mask': (rng.random((b, h, 1)) > 0.1).astype(dtype),
            'valid': valid}


def rel_diff(name, a, b, rows):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, (name, a.shape, b.shape)
    scale = max(float(np.abs(a).max()), 1e-8)
    diff = float(np.abs(a - b).max())
    rows.append((name, scale, diff, diff / scale))
    return diff / scale


def print_rows(title, rows, tol):
    print(f'\n{title}')
    print(f'  {"tensor":<52} {"scale":>10} {"max |diff|":>12} '
          f'{"rel diff":>12}')
    for name, scale, diff, rel in rows:
        print(f'  {name:<52} {scale:10.4g} {diff:12.4g} {rel:12.4g}')
    worst = max(rows, key=lambda r: r[3])
    print(f'worst: {worst[0]} (rel diff {worst[3]:.4g}); bound {tol}')
    return worst
