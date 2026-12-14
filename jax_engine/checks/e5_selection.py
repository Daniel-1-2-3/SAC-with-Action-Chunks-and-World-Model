""" E5: 200 collection decisions with identical candidates, reference vs
    JAX port. Pass condition (fixed by the brief): the chosen index matches
    in at least 198 of 200 (ties are the only allowed mismatch; the score
    margins of any mismatch are reported) -- checked separately for the
    control path (beta 0: pure critic argmax, also the eval path) and the
    explore path (beta 1), and the explore bonus values are compared.

    The torch side runs the REAL ChunkSelector.select; its chosen index is
    recovered by matching the returned chunk against the candidates
    reconstructed from the recorded noise, and the torch bonus vector is
    recomputed from the reference's own sub-functions on those candidates
    (asserted to reproduce the real pick on every decision).

    Run inside the JAX venv:
        /workspace/jax_venv/bin/python jax_engine/checks/e5_selection.py
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import jax

jax.config.update('jax_default_matmul_precision', 'highest')

import jax.numpy as jnp
import numpy as np
import torch

import jax_engine.checks.harness as hz
from jax_engine import convert as cv
from jax_engine import select as js

torch.set_float32_matmul_precision('highest')

N_DECISIONS = 200
N_CAND = 16
MIN_MATCH = 198


def build():
    from wm.chunk_selector import ChunkSelector
    agent = hz.build_torch_chunk_agent(seed=0)
    agent.train(False)
    model = hz.build_torch_tdmpc(seed=0, track_novelty=True)
    model.net.eval()
    selectors = {}
    for beta in (0.0, 1.0):
        selectors[beta] = ChunkSelector(
            model, agent, hz.ACTION_DIM, hz.CHUNK_LEN, N_CAND, hz.GAMMA,
            'cpu', rollout_chunks=1, bonus_beta=beta, novelty='model',
            novelty_at='path', nu_cap=1.0, bonus_scale='spread',
            progress_gate=True, progress_window=20, progress_tau=0.2,
            use_rel_unc=False, controller='bandit', bandit_window=40,
            bandit_c=1.0, candidate_source='actor')
        selectors[beta].bandit_arm = 1          # g = 1: full bonus
    return agent, model, selectors


def main():
    print('jax devices:', jax.devices())
    print('torch cuda available:', torch.cuda.is_available())
    assert not torch.cuda.is_available()

    agent, model, selectors = build()
    qc_p = cv.from_chunk_agent(agent)
    wm_p = cv.from_tdmpc_nets(model.net)
    rng = np.random.default_rng(5)

    # Set the novelty EMA so nu is ACTIVE for a sizable share of real
    # decisions (the discriminative regime): probe with ACTOR-sampled
    # candidates at random states and take the 10th percentile of their
    # path disagreements. Identical value on both sides.
    ds = []
    with torch.no_grad():
        for _ in range(8):
            ps = torch.from_numpy(
                rng.standard_normal(hz.OBS_DIM).astype(np.float32))
            feat_n = ps.reshape(1, -1).repeat(N_CAND, 1)
            pn = torch.from_numpy(rng.standard_normal(
                (N_CAND, hz.CHUNK_LEN * hz.ACTION_DIM)).astype(np.float32))
            pc = agent.sample_chunk(feat_n, noises=pn)
            ds.append(model.path_disagreement(
                model.encode(feat_n),
                pc.reshape(N_CAND, hz.CHUNK_LEN, hz.ACTION_DIM)).numpy())
    ema = float(np.quantile(np.concatenate(ds), 0.10))
    model.data_disagreement = ema
    print(f'novelty EMA set to probe 10th percentile: {ema:.6e}')

    cfg = {'q_agg': 'mean', 'beta': 1.0, 'nu_cap': 1.0,
           'chunk_len': hz.CHUNK_LEN, 'action_dim': hz.ACTION_DIM}

    results = {}
    bonus_worst = 0.0
    for beta in (0.0, 1.0):
        sel = selectors[beta]
        matches, margins, nu_active = 0, [], []
        for i in range(N_DECISIONS):
            state = rng.standard_normal(hz.OBS_DIM).astype(np.float32)
            script = hz.ScriptedRNG(1000 + i)
            with hz.scripted_torch_rng(script):
                chunk = sel.select(state, eval_mode=False)
            noise = script.take('normal',
                                (N_CAND, hz.CHUNK_LEN * hz.ACTION_DIM))
            assert not script.log

            # reconstruct torch candidates from the recorded noise and
            # recover the real pick's index
            with torch.no_grad():
                feat_n = torch.from_numpy(state).reshape(1, -1).repeat(
                    N_CAND, 1)
                t_cands = agent.sample_chunk(feat_n,
                                             noises=torch.from_numpy(noise))
                flat = torch.from_numpy(
                    chunk.reshape(-1).astype(np.float32))
                row = (t_cands - flat[None]).abs().max(dim=1).values
                t_idx = int(torch.argmin(row))
                assert float(row[t_idx]) == 0.0, 'returned chunk not found'
                # the reference's own scoring pieces, for the score margins
                # and the bonus comparison
                t_qs = agent.critic(feat_n, t_cands)
                t_critic = agent._agg(t_qs).squeeze(-1)
                if beta > 0:
                    d = sel._candidate_disagreement(feat_n, t_cands)
                    ratio = d / max(model.data_disagreement, 1e-10)
                    nu = torch.clamp(ratio - 1.0, 0.0, sel.nu_cap)
                    t_bonus = (sel.bonus_beta * sel.gate
                               * t_critic.std(correction=0) * nu)
                    t_score = t_critic + t_bonus
                else:
                    t_score = t_critic
                assert int(torch.argmax(t_score)) == t_idx, \
                    'recomputed scoring disagrees with the real pick'

            cfg_b = dict(cfg, beta=beta)
            j_idx, j_cands = js.select_index(qc_p, wm_p, jnp.asarray(state),
                                             noise, ema, 1.0, cfg_b)
            j_idx = int(j_idx)
            if beta > 0:
                feat_j = jnp.broadcast_to(jnp.asarray(state)[None],
                                          (N_CAND, hz.OBS_DIM))
                _, j_cqs, j_cs = js.score_candidates(qc_p, jnp.asarray(state),
                                                     noise)
                _, j_bonus, j_nu, _ = js.explore_bonus(
                    wm_p, feat_j, j_cands, j_cqs, j_cs, ema, 1.0, beta, 1.0,
                    hz.CHUNK_LEN, hz.ACTION_DIM)
                scale = max(float(t_bonus.abs().max()), 1e-10)
                bonus_worst = max(bonus_worst, float(np.abs(
                    t_bonus.numpy() - np.asarray(j_bonus)).max()) / scale)
                nu_active.append(float((np.asarray(j_nu) > 0).mean()))

            if j_idx == t_idx:
                matches += 1
            else:
                m = float(t_score[t_idx] - t_score[j_idx])
                margins.append((i, t_idx, j_idx, m))
        results[beta] = (matches, margins, nu_active)

    print(f'\nE5 selection equivalence, {N_DECISIONS} decisions, '
          f'{N_CAND} candidates each, identical noise:')
    ok = True
    for beta in (0.0, 1.0):
        matches, margins, nu_active = results[beta]
        label = 'control/eval path (beta 0)' if beta == 0 else \
            'explore path (beta 1, g 1)'
        print(f'  {label}: {matches}/{N_DECISIONS} indices match')
        for i, ti, ji, m in margins:
            print(f'    mismatch at decision {i}: torch idx {ti}, jax idx '
                  f'{ji}, torch score margin {m:.3e}')
        if beta == 1.0:
            print(f'  explore bonus values: worst rel diff {bonus_worst:.4g}'
                  f' (vs the decision\'s max |bonus|)')
            print(f'  mean fraction of candidates with active nu: '
                  f'{np.mean(nu_active):.3f}')
        ok = ok and matches >= MIN_MATCH
    if ok:
        print(f'E5 PASSED: both paths at >= {MIN_MATCH}/{N_DECISIONS}')
        return 0
    print(f'E5 FAILED: a path fell below {MIN_MATCH}/{N_DECISIONS}')
    return 1


if __name__ == '__main__':
    sys.exit(main())
