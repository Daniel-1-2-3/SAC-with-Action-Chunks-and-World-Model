""" Made-up practice chunks for cube tasks (CoDA, Pitis et al. 2020).

    A real window of L steps in which the arm handles one cube is copied with
    the other cubes put into their goal spots, so that chunks which place a
    first cube also show what placing the last one looks like. Uses which
    observation entries belong to which cube, and the goal spots.

    A cube is moved only if it did not move during the window and the gripper
    never came near it, and its spot is clear of the gripper and of every cube
    that stays. """

import numpy as np

CENTER = np.array([0.425, 0.0, 0.0])
STILL, REACH, APART = 0.005, 0.08, 0.055     # metres


def cubes(obs, n):
    """ (..., obs) -> (..., n, 3) positions in metres. """
    c = obs[..., 19:19 + 9 * n].reshape(obs.shape[:-1] + (n, 9))
    return c[..., :3] / 10.0 + CENTER


def gripper(obs):
    return obs[..., 12:15] / 10.0 + CENTER


def count(obs, goals):
    return (np.linalg.norm(cubes(obs, len(goals)) - goals, axis=-1)
            <= 0.04).sum(-1)


def one_cube(obs, i, spot):
    """ What a critic that judges one cube and one spot sees: the arm, cube
        i, where the spot and the gripper are from it, zeros for the other
        cubes. obs (B, obs), i (B,), spot (B, 3). """
    r = np.arange(len(obs))
    c = obs[r[:, None], 19 + 9 * i[:, None] + np.arange(9)]
    p = c[:, :3] / 10.0 + CENTER
    out = np.zeros_like(obs)
    out[:, :19] = obs[:, :19]
    out[:, 19:28] = c
    out[:, 28:31] = (spot - p) * 10.0
    out[:, 31:34] = (gripper(obs) - p) * 10.0
    return out


def swap_names(rng, win, n):
    """ Renumber the cubes at random, per row: they are identical objects, so
        a placement onto any spot becomes one for every cube. """
    B = len(win)
    order = rng.random((B, n)).argsort(1)
    c = win[..., 19:19 + 9 * n].reshape(B, -1, n, 9)
    out = win.copy()
    out[..., 19:19 + 9 * n] = np.take_along_axis(
        c, order[:, None, :, None], 2).reshape(B, -1, 9 * n)
    return out


def handled(obs, goals):
    """ The cube closest to the gripper, how far that is, the spot closest to
        that cube, and how far that is. obs (B, obs). """
    c = cubes(obs, len(goals))
    d = np.linalg.norm(c - gripper(obs)[:, None], axis=-1)
    i, r = d.argmin(1), np.arange(len(obs))
    g = np.linalg.norm(c[r, i][:, None] - goals, axis=-1)
    return i, d[r, i], g.argmin(1), g.min(1)


def name_nearest(win, goals):
    """ Renumber so that the handled cube belongs to the spot it is closest
        to at the START of the window. """
    i, _, g, _ = handled(win[:, 0], goals)
    n, r = len(goals), np.arange(len(win))
    c = win[..., 19:19 + 9 * n].reshape(len(win), -1, n, 9)
    new = c.copy()
    new[r, :, i], new[r, :, g] = c[r, :, g], c[r, :, i]
    out = win.copy()
    out[..., 19:19 + 9 * n] = new.reshape(len(win), -1, 9 * n)
    return out


def mix(rng, win, goals, p_move=0.85):
    """ win (B, L+1, obs): observations before each step and after the last.
        p_move: chance to move each cube that may be moved, a number or one
        per row. Returns the first and last observation with the other cubes
        moved, and which rows were changed. """
    B, n = len(win), len(goals)
    c, g = cubes(win, n), gripper(win)
    near = np.linalg.norm(c - g[:, :, None], axis=-1).min(1)
    still = np.linalg.norm(c - c[:, :1], axis=-1).max(1) < STILL
    flat = np.abs(c[:, 0, :, 2] - 0.02) < 0.01
    move = still & flat & (near > REACH) & (
        rng.random((B, n)) < np.reshape(p_move, (-1, 1)))
    # the cube the gripper is closest to is the one being handled
    move[np.arange(B), near.argmin(1)] = False
    placed = np.linalg.norm(c[:, 0] - goals, axis=-1) <= 0.04
    move &= ~placed
    # spot clear of the gripper's path
    move &= np.linalg.norm(g[:, :, None] - goals, axis=-1).min(1) > REACH
    spot = goals + np.concatenate([np.clip(rng.normal(
        size=(B, n, 2)) * 0.007, -0.02, 0.02), np.zeros((B, n, 1))], -1)
    new = np.where(move[:, None, :, None],
                   spot[:, None] * [1, 1, 0] + c * [0, 0, 1], c)
    # no two cubes too close at any step, unless they already were
    d = np.linalg.norm(new[:, :, :, None] - new[:, :, None], axis=-1)
    changed = move[:, :, None] | move[:, None]
    bad = ((d < APART) & changed[:, None]
           & ~np.eye(n, dtype=bool)).any((1, 2, 3))
    done = (np.linalg.norm(new[:, 0] - goals, axis=-1) <= 0.04).all(1)
    ok = move.any(1) & ~bad & ~done
    out = win[:, [0, -1]].copy()
    for i in range(n):
        out[:, :, 19 + 9 * i:22 + 9 * i] = np.where(
            ok[:, None, None], (new[:, [0, -1], i] - CENTER) * 10.0,
            out[:, :, 19 + 9 * i:22 + 9 * i])
    return out[:, 0], out[:, 1], ok
