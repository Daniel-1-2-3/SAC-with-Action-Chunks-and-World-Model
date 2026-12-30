""" Finds the separate parts of a task and what each has to become, from
    observations and rewards alone, for the takeover critic. Nothing here
    knows about cubes, how many there are, or where they go.

    1. Observation entries that change in the same L-step windows are one
       part. Parts that no reward step belongs to (the robot) are context.
    2. A part's target: its values right after windows in which the reward
       rose and no other candidate part moved. Entries that vary there as much as
       they always do (a cube's yaw) are not part of the target.
    3. How close counts as done: the radius with which "parts done" best
       matches the reward over the dataset.

    Assumes that the reward rises by one for each part that is done, and that
    parts are done one at a time. """

import numpy as np

CHANGED, TOGETHER, FIXED = 0.02, 0.3, 0.5


def windows(obs, ends, L, rng, most=400_000):
    """ start rows of L-step windows inside one episode """
    t = np.arange(0, len(obs) - L, L)
    t = t[ends[t] >= t + L]
    return np.sort(rng.choice(t, most, replace=False)) if len(t) > most else t


def groups(moved):
    """ moved (n, D) bool -> lists of entries that change together """
    x = moved.astype(np.float32)
    both, n = x.T @ x, x.sum(0)
    near = both / np.maximum(n[:, None] + n[None] - both, 1) > TOGETHER
    left, out = list(range(moved.shape[1])), []
    while left:
        g, todo = [], [left.pop(0)]
        while todo:
            a = todo.pop()
            g.append(a)
            new = [b for b in left if near[a, b]]
            left = [b for b in left if b not in new]
            todo += new
        out.append(np.array(sorted(g)))
    return out


def distance(x, goal, use, scale):
    return np.sqrt((use * ((x - goal) / scale) ** 2).sum(-1))


def fit(x, y, goal, use, scale, kind, sizes):
    """ x (n, P, w) values of the parts, y (n,) parts done by the reward """
    # move each target, and how much each entry counts, to where they explain
    # the reward best; the radius is 1 in these units
    miss = lambda G, U, S: np.abs((distance(x, G[None], U[None], S[None])
                                   <= 1.0).sum(1) - y).mean()
    k = np.argmin([miss(goal, use, a * scale) for a in sizes])
    scale = scale * sizes[k]
    err = miss(goal, use, scale)
    for size in (0.4, 0.2, 0.1, 0.1, 0.05):
        for q in np.unique(kind):
            k = np.flatnonzero(kind == q)
            for a in np.flatnonzero(use[k[0]]):
                if use[k[0]].sum() > 1:         # an entry that adds nothing
                    U = use.copy()
                    U[k, a] = 0
                    if (e := miss(goal, U, scale)) <= err:
                        use, err = U, e
                        continue
                for s in (1 - size, 1 / (1 - size)):
                    while True:
                        S = scale.copy()
                        S[k, a] *= s
                        if (e := miss(goal, use, S)) >= err:
                            break
                        scale, err = S, e
        for p in range(len(goal)):
            for a in np.flatnonzero(use[p]):
                for s in (-size, size):
                    while True:
                        G = goal.copy()
                        G[p, a] += s * scale[p, a]
                        if (e := miss(G, use, scale)) >= err:
                            break
                        goal, err = G, e
    return goal, use, scale, err


def find(obs, reward, ends, L, seed=0):
    """ ends: last row of each row's episode. Returns padded arrays, one row
        per part: idx (P, w), use, goal, scale (P, w), kind (P,), and
        context (entries). A part is done when distance() <= 1. """
    rng = np.random.default_rng(seed)
    std = obs[rng.integers(0, len(obs), 100_000)].std(0) + 1e-8
    # reward steps are rare: use all of those, and a sample of the others
    t = windows(obs, ends, L, rng)
    moved = np.abs(obs[t + L] - obs[t]) / std > CHANGED
    gr = groups(moved)
    every = np.arange(0, len(obs) - L, L)
    every = every[ends[every] >= every + L]
    up = every[reward[every + L] > reward[every]]
    up_moved = np.abs(obs[up + L] - obs[up]) / std > CHANGED
    did = np.stack([up_moved[:, g].any(1) for g in gr], 1)
    often = np.array([moved[:, g].any(1).mean() for g in gr])
    # the robot moves nearly always; a part only while it is handled
    cand = [k for k in range(len(gr)) if often[k] < 0.5 and len(gr[k]) > 1]
    parts = []
    for k in cand:
        only = did[:, k] & (did[:, cand].sum(1) == 1)
        if only.sum() >= 10:
            parts.append((gr[k], obs[up[only] + L][:, gr[k]]))
    assert parts, 'no part of the state goes with the reward steps'
    P, w = len(parts), max(len(g) for g, _ in parts)
    idx, use = np.zeros((P, w), int), np.zeros((P, w), np.float32)
    goal, scale = np.zeros((P, w), np.float32), np.ones((P, w), np.float32)
    valid = np.zeros((P, w), np.float32)
    kind, seen = np.zeros(P, int), []
    for p, (g, v) in enumerate(parts):
        m = len(g)
        idx[p, :m], valid[p, :m] = g, 1
        mid = np.median(v, 0)
        dev = 1.4826 * np.median(np.abs(v - mid), 0)
        use[p, :m] = dev < FIXED * std[g]
        goal[p, :m] = mid
        # same size, same spread: the same kind of thing, one critic for all
        for q, s in enumerate(seen):
            if len(s) == m and (np.abs(np.log(s / std[g])) < 0.7).all():
                kind[p] = q
                break
        else:
            kind[p] = len(seen)
            seen.append(std[g])
    for q in range(len(seen)):      # entries every part of a kind agrees on
        k = kind == q
        use[k] = use[k].mean(0) > 0.5
        m = int(valid[k][0].sum())
        dev = np.median([1.4826 * np.median(np.abs(v - np.median(v, 0)), 0)
                         for (g, v), kk in zip(parts, k) if kk], 0)
        scale[k, :m] = np.maximum(dev, 1e-3)
    count = reward - reward.min()
    some = np.flatnonzero(count > 0)
    r = np.concatenate([rng.choice(some, min(len(some), 40_000), False),
                        rng.integers(0, len(obs), 40_000)])
    goal, use, scale, _ = fit(obs[r][:, idx], count[r], goal, use, scale,
                              kind, np.arange(1.0, 8.01, 0.25))
    # again with the near misses, which decide where "done" ends
    r = rng.choice(len(obs), min(len(obs), 1_000_000), False)
    d = distance(obs[r][:, idx], goal[None], use[None], scale[None])
    r = r[((d > 0.5) & (d < 1.6)).any(1)][:80_000]
    goal, use, scale, err = fit(obs[r][:, idx], count[r], goal, use, scale,
                                kind, np.arange(0.6, 1.21, 0.05))
    used = np.unique(np.concatenate([g for g, _ in parts]))
    return dict(idx=idx, valid=valid, use=use, goal=goal, scale=scale,
                kind=kind, std=std,
                context=np.setdiff1d(np.arange(obs.shape[1]), used),
                explained=1 - float(err), reward_steps=len(up))


# ------------------------------------------- what the critic sees and learns

def view_dim(f):
    return len(f['context']) + 2 * f['idx'].shape[1] + int(f['kind'].max()) + 1


def view(f, obs, j, goal, xp=np):
    """ One part and one target: the context, part j, how far each target
        entry is from its goal, and the kind of part. obs (B, D), j (B,),
        goal (B, w) -> (B, view_dim). """
    x = xp.take_along_axis(obs, xp.asarray(f['idx'])[j], 1) \
        * xp.asarray(f['valid'])[j]
    off = xp.asarray(f['use'])[j] * (goal - x)
    kinds = xp.eye(int(f['kind'].max()) + 1, dtype=xp.float32)
    return xp.concatenate([obs[:, f['context']], x, off,
                           kinds[xp.asarray(f['kind'])[j]]], 1)


def done(f, obs, xp=np):
    """ (B, P) bool: which parts are at their target """
    x = obs[:, f['idx']]
    d = (xp.asarray(f['use']) * ((x - xp.asarray(f['goal']))
                                 / xp.asarray(f['scale'])) ** 2).sum(-1)
    return d <= 1.0


def moves(f, obs, ends):
    """ (n + 1, P) running count of steps in which each part moves """
    out = np.zeros((len(obs) + 1, len(f['idx'])), np.int32)
    for p, (g, v) in enumerate(zip(f['idx'], f['valid'])):
        g = g[v > 0]
        m = (np.abs(np.diff(obs[:, g], axis=0)) / f['std'][g]
             > CHANGED / 5).any(1)
        m &= ends[:-1] > np.arange(len(obs) - 1)
        out[1:-1, p] = np.cumsum(m)
        out[-1, p] = out[-2, p]
    return out


def batch(f, rng, obs, act, start, ends, moved, m, L=5, ahead=100):
    """ One part and one target per row, like make_batch_one() in
        checks/scorer_check.py. The part: mostly one that moves within the
        next steps. The target: where it rests later in the episode (half the
        rows), where a part of its kind rests anywhere in the data, or a target
        of the task. sign: 1 arrives, 0 not, -1 leaves, 2 stays (skipped). """
    P, r = len(f['idx']), np.arange(m)
    t = start[rng.integers(0, len(start), m)]
    s, s2 = obs[t], obs[t + L]
    chunk = act[t[:, None] + np.arange(L)].reshape(m, -1)
    soon = moved[np.minimum(t + ahead, ends[t])] - moved[t] > 0
    pick = np.where(soon, rng.random((m, P)), -1.0).argmax(1)
    j = np.where(soon.any(1) & (rng.random(m) < 0.75), pick,
                 rng.integers(0, P, m))
    at = lambda row, p: np.take_along_axis(obs[row], f['idx'][p], 1)
    rests = lambda row, p: moved[np.minimum(row + L, ends[row]), p] \
        == moved[np.maximum(row - 1, 0), p]
    same = np.where(f['kind'][None] == f['kind'][j][:, None],
                    rng.random((m, P)), -1.0).argmax(1)
    u = rng.random(m)
    later = np.minimum(t + rng.integers(L, 200, m), ends[t])
    other = rng.integers(0, len(obs), m)
    goal = at(later, j)
    other_goal, task = at(other, same), f['goal'][same]
    use_other = (u >= 0.5) & (u < 0.75) | (u < 0.5) & ~rests(later, j)
    goal = np.where(use_other[:, None], other_goal, goal)
    goal = np.where((u >= 0.75)[:, None] | (use_other & ~rests(other, same)
                                           )[:, None], task, goal)
    near = (u < 0.75)[:, None] * f['use'][j] * f['scale'][j]
    goal = (goal + near * rng.uniform(-0.5, 0.5, goal.shape)
            ).astype(np.float32)
    a, b = [(((f['use'][j] * (np.take_along_axis(x, f['idx'][j], 1) - goal)
               / f['scale'][j]) ** 2).sum(1) <= 1.0) for x in (s, s2)]
    sign = np.where(a, np.where(b, 2.0, -1.0), b).astype(np.float32)
    return view(f, s, j, goal), chunk, view(f, s2, j, goal), sign, s2
