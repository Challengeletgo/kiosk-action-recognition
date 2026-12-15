"""Data augmentation on 3D pose windows (applied to raw positions before feature extraction).

Why: YouTube clips differ a lot in camera angle, mirroring and speed, and we have few clips per class.
Each transform imitates one of those nuisance factors without changing the action label.
"""
import numpy as np
from .features import MIRROR


def mirror(pos):
    """Left-right flip: negate x and swap left/right joints (a person filmed from the other side)."""
    p = pos[:, MIRROR].copy()
    p[..., 0] *= -1
    return p


def rotate_y(pos, deg):
    """Rotate around the vertical axis (camera placed at a different horizontal angle)."""
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    return pos @ R.T


def time_warp(pos, factor):
    """Play the clip faster/slower by resampling, then crop/pad back to the same length."""
    T = len(pos)
    n = max(2, int(round(T * factor)))
    src = np.linspace(0, T - 1, n)
    i0 = np.floor(src).astype(int); i1 = np.minimum(i0 + 1, T - 1); w = (src - i0)[:, None, None]
    out = pos[i0] * (1 - w) + pos[i1] * w
    if n >= T:
        s = (n - T) // 2
        return out[s:s + T]
    pad = np.repeat(out[-1:], T - n, axis=0)
    return np.concatenate([out, pad], axis=0)


def random_augment(pos, rng):
    if rng.random() < 0.5:
        pos = mirror(pos)
    pos = rotate_y(pos, rng.uniform(-20, 20))
    pos = pos * rng.uniform(0.9, 1.1)
    if rng.random() < 0.5:
        pos = time_warp(pos, rng.uniform(0.8, 1.2))
    pos = pos + rng.normal(0, 0.005, size=pos.shape)
    return pos
