""" Convert one seed of a JAX-engine checkpoint (engine_offline.ckpt /
    engine_latest.ckpt: the pickle save_checkpoint writes, stacked over
    seeds) into the Sep-16 PyTorch checkpoint format, so the 8722bfc
    worktree code can branch from the SAME offline state the kill test's
    branches use.

    Outputs, loadable by the 8722bfc (and current) torch classes:
      <out>/chunk_offline_seed<K>.pt   ChunkAgent.state_dict_all() format:
                                       {actor_bc_flow, actor_onestep_flow,
                                        critic, critic_target}
      <out>/model_offline_seed<K>.pt   TDMPC2Model.state_dict_all() format
                                       at 8722bfc (tdmpc/agent.py:628-629):
                                       {'net': net.state_dict()}

    NOT portable (the Sep format has no slot for them; printed loudly):
      - Adam moments (both sides' optimizers restart; the JAX branch run
        restores them, the Sep probe cannot)
      - RunningScale.value (Sep probe restarts at 1.0; affects only the
        wm policy-prior loss scaling)
      - the novelty EMA data_disagreement (Sep load starts it at 1e-8;
        the control-arm offline checkpoint holds exactly 1e-8 because
        track_novelty was off, so nothing is lost -- asserted below, and
        the script refuses a checkpoint whose ema differs unless
        --allow-ema-loss is passed).

    Weights round-trip is asserted bitwise: from_chunk_agent /
    from_tdmpc_nets of the written torch modules must equal the
    checkpoint's params exactly.

    Run in the JAX venv (CPU torch). Local proof run (tiny ckpt):
      python jax_engine/checks/ckpt_to_sep_torch.py \
          --ckpt /tmp/.../engine_offline.ckpt --seed 0 --out /tmp/out
"""

import argparse
import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import torch

from jax_engine import convert as cv
from jax_engine.checks import harness as hz


def tree_slice(tree, i):
    if isinstance(tree, dict):
        return {k: tree_slice(v, i) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(tree_slice(v, i) for v in tree)
    return np.asarray(tree)[i]


def tree_equal_bitwise(a, b, path=''):
    bad = []
    if isinstance(a, dict):
        for k in a:
            bad += tree_equal_bitwise(a[k], b[k], f'{path}/{k}')
        return bad
    if isinstance(a, (list, tuple)):
        for j, (x, y) in enumerate(zip(a, b)):
            bad += tree_equal_bitwise(x, y, f'{path}[{j}]')
        return bad
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.array_equal(a, b):
        bad.append(path)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--seed', type=int, required=True,
                    help='which seed of the stacked checkpoint to convert')
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunk-len', type=int, default=5)
    ap.add_argument('--allow-ema-loss', action='store_true',
                    help='convert even when the checkpoint ema != 1e-8 '
                         '(the Sep format cannot carry it)')
    args = ap.parse_args()

    with open(args.ckpt, 'rb') as f:
        blob = pickle.load(f)
    stacked, extra = blob['stacked'], blob['extra']
    seeds = [int(s) for s in extra['seeds']]
    assert args.seed in seeds, f'seed {args.seed} not in checkpoint {seeds}'
    i = seeds.index(args.seed)
    state = tree_slice(stacked, i)

    ema = float(state['ema'])
    scale = float(state['scale'])
    print(f'checkpoint seeds {seeds}; converting seed {args.seed} '
          f'(index {i})')
    print(f'NOT ported (no slot in the Sep checkpoint format): '
          f'Adam moments; RunningScale.value={scale!r}; '
          f'novelty ema={ema!r} (Sep load restarts it at 1e-8)')
    if ema != float(np.float32(1e-8)):   # the stored dtype is float32
        msg = (f'checkpoint ema {ema!r} != 1e-8: converting would LOSE a '
               f'trained novelty reference')
        if not args.allow_ema_loss:
            raise SystemExit('REFUSED: ' + msg +
                             ' (pass --allow-ema-loss to override)')
        print('WARNING: ' + msg)

    # Dims from the params themselves.
    obs_dim = int(np.asarray(state['wm']['encoder']['blocks'][0]['w'])
                  .shape[0])
    chunk_dim = int(np.asarray(
        state['qc']['actor_onestep_flow']['lin'][-1]['w']).shape[1])
    chunk_len = args.chunk_len
    assert chunk_dim % chunk_len == 0, (chunk_dim, chunk_len)
    action_dim = chunk_dim // chunk_len
    num_dyn = len(state['wm']['dynamics']['weights'][0])
    print(f'dims: obs {obs_dim}, action {action_dim}, chunk_len '
          f'{chunk_len}, dyn heads {num_dyn}')

    # Torch modules with the same architecture (state_dict keys identical
    # at 8722bfc and HEAD: tdmpc/model.py unchanged between them; the
    # sac_chunked nets changed only their init function).
    from sac_chunked.sac_chunk_agent import ChunkAgent
    from tdmpc.agent import TDMPC2Model
    qc = hz.qc_cfg_dict()
    agent = ChunkAgent(obs_dim, action_dim, chunk_len, 'cpu', lr=qc['lr'],
                       hidden_dim=qc['hidden_dim'],
                       num_layers=qc['num_layers'],
                       critic_target_tau=qc['critic_target_tau'],
                       ensemble=qc['ensemble'], alpha=qc['alpha'],
                       flow_steps=qc['flow_steps'], q_agg=qc['q_agg'],
                       actor_layer_norm=False, critic_layer_norm=True,
                       compile_nets=False)
    model = TDMPC2Model(obs_dim, action_dim, 'cpu', hz.torch_tdmpc_cfg(),
                        hz.GAMMA, num_dyn=num_dyn, chunk_len=chunk_len)

    cv.to_chunk_agent(state['qc'], agent)
    cv.to_tdmpc_nets(state['wm'], model.net)

    # 'bins' is a CONSTANT (linspace vmin..vmax), not a weight: torch and
    # jax compute it independently with ~1-ulp endpoint differences, and
    # the torch module keeps its own, exactly as the Sep runs had. Every
    # trained parameter must round-trip bitwise.
    bad = tree_equal_bitwise(state['qc'], cv.from_chunk_agent(agent))
    back = cv.from_tdmpc_nets(model.net)
    bad += tree_equal_bitwise(
        {k: v for k, v in state['wm'].items() if k != 'bins'},
        {k: v for k, v in back.items() if k != 'bins'})
    assert not bad, f'round trip not bitwise at: {bad[:10]}'
    print('round trip: bitwise OK (qc + wm params; bins is a constant '
          'rebuilt by the torch constructor)')

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chunk_path = out / f'chunk_offline_seed{args.seed}.pt'
    model_path = out / f'model_offline_seed{args.seed}.pt'
    torch.save(agent.state_dict_all(), chunk_path)
    torch.save({'net': model.net.state_dict()}, model_path)
    print(f'wrote {chunk_path}')
    print(f'wrote {model_path}')


if __name__ == '__main__':
    main()
