"""Loading keypoints and turning them into model inputs.

Feature sets (compared in the experiments):
    raw   : course baseline. World landmarks of all 33 joints, flattened -> 99 dims per frame.
    norm  : upper body only (joints 0-24), centred on the shoulder midpoint and divided by shoulder width,
            so the person's size / distance to the camera no longer matters -> 75 dims.
    normv : norm + frame-to-frame velocity of the same joints -> 150 dims.
    full  : normv + 8 hand-made cues (wrist height vs shoulder, wrist speed, head yaw, body yaw) -> 158 dims.
    inv   : view-invariant motion features (added after the v2 test failure): per-joint SPEED of all 33 joints
            (legs included: world landmarks are hip-centred, so walking away is only visible as leg motion),
            joint HEIGHTS (y), 5 hand-object distances and the absolute turning speed of the shoulders.
            None of these change when the camera looks from the front, the side or the back -> 64 dims.
    canon : normv after rotating the whole window around the vertical axis so that the person faces the same way
            in the FIRST frames (shoulder line -> x axis). Removes the camera's horizontal angle (front/side/back
            view) while keeping turning that happens inside the window (needed for help seeking) -> 150 dims.
"""
import numpy as np
import pandas as pd

UPPER = list(range(25))
L_SH, R_SH, L_HIP, R_HIP, NOSE, L_EAR, R_EAR, L_WR, R_WR = 11, 12, 23, 24, 0, 7, 8, 15, 16
# left/right pairs for mirror augmentation (MediaPipe indices)
MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23,
          26, 25, 28, 27, 30, 29, 32, 31]
FEATURE_SETS = ["raw", "norm", "normv", "full", "canon", "inv"]


def load_keypoints(path):
    """npz (rows: frame, landmark, x, y, z, visibility) -> pos (T,33,3), vis (T,33). Missing frames = NaN."""
    d = np.load(path, allow_pickle=True)["data"].astype(np.float64)
    T = int(d[:, 0].max()) + 1
    pos = np.full((T, 33, 3), np.nan)
    vis = np.zeros((T, 33))
    f, j = d[:, 0].astype(int), d[:, 1].astype(int)
    pos[f, j] = d[:, 2:5]
    vis[f, j] = d[:, 5]
    return pos, vis


def fill_missing(pos):
    """Linear interpolation over frames where the person was not detected (edges: nearest value)."""
    pos = pos.copy()
    T = len(pos)
    ok = ~np.isnan(pos[:, 0, 0])
    if ok.sum() == 0:
        return None
    idx = np.arange(T)
    flat = pos.reshape(T, -1)
    for c in range(flat.shape[1]):
        flat[:, c] = np.interp(idx, idx[ok], flat[ok, c])
    return flat.reshape(T, 33, 3)


def _normalize(pos):
    mid = (pos[:, L_SH] + pos[:, R_SH]) / 2
    width = np.linalg.norm(pos[:, L_SH] - pos[:, R_SH], axis=-1)
    width = np.maximum(np.median(width), 1e-3)          # one scale per clip, robust to noisy frames
    return (pos - mid[:, None]) / width


def _cues(pos_n):
    """8 interpretable cues per frame (computed on normalized coordinates)."""
    sh_y = (pos_n[:, L_SH, 1] + pos_n[:, R_SH, 1]) / 2
    lw_h = pos_n[:, L_WR, 1] - sh_y                      # wrist height relative to shoulders
    rw_h = pos_n[:, R_WR, 1] - sh_y
    lw_v = np.r_[0, np.linalg.norm(np.diff(pos_n[:, L_WR], axis=0), axis=-1)]
    rw_v = np.r_[0, np.linalg.norm(np.diff(pos_n[:, R_WR], axis=0), axis=-1)]
    sh_vec = pos_n[:, L_SH] - pos_n[:, R_SH]
    body_yaw = np.arctan2(sh_vec[:, 2], sh_vec[:, 0])     # shoulders rotating toward/away from camera
    head_dx = pos_n[:, NOSE, 0]                           # nose offset from shoulder midpoint (head turn)
    ear_dz = pos_n[:, L_EAR, 2] - pos_n[:, R_EAR, 2]
    reach = np.maximum(-pos_n[:, L_WR, 2], -pos_n[:, R_WR, 2])  # how far a hand is pushed forward
    return np.stack([lw_h, rw_h, lw_v, rw_v, body_yaw, head_dx, ear_dz, reach], axis=1)


def _canonical_yaw(pn, k=5):
    """Rotate around y so that the mean shoulder vector of the first k frames points along +x."""
    v = (pn[:k, L_SH] - pn[:k, R_SH]).mean(0)
    a = np.arctan2(v[2], v[0])
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return pn @ R.T


def _invariant(pn):
    """(T,33,3) normalized -> (T,64) features that do not depend on the camera's horizontal angle."""
    vel = np.diff(pn, axis=0, prepend=pn[:1])
    speed = np.linalg.norm(vel, axis=-1)                                  # 33 joint speeds
    height = pn[:, UPPER, 1]                                              # 25 heights (y is the vertical axis)
    d = lambda a, b: np.linalg.norm(pn[:, a] - pn[:, b], axis=-1)
    dist = np.stack([d(L_WR, NOSE), d(R_WR, NOSE), d(L_WR, L_SH), d(R_WR, R_SH), d(L_WR, R_WR)], 1)
    sh = pn[:, L_SH] - pn[:, R_SH]
    yaw = np.unwrap(np.arctan2(sh[:, 2], sh[:, 0]))
    turn = np.abs(np.r_[0, np.diff(yaw)])[:, None]                        # turning speed, not the angle itself
    return np.concatenate([speed, height, dist, turn], axis=1)


def make_features(pos, kind):
    """pos (T,33,3) without NaN -> (T, D)."""
    T = len(pos)
    if kind == "inv":
        return _invariant(_normalize(pos))
    if kind == "raw":
        return pos.reshape(T, -1)
    pn = _normalize(pos)
    if kind == "canon":
        pn = _canonical_yaw(pn)
    up = pn[:, UPPER]
    f = [up.reshape(T, -1)]
    if kind in ("normv", "full", "canon"):
        vel = np.diff(up, axis=0, prepend=up[:1])
        f.append(vel.reshape(T, -1))
    if kind == "full":
        f.append(_cues(pn))
    return np.concatenate(f, axis=1)


def feature_dim(kind):
    return {"raw": 99, "norm": 75, "normv": 150, "full": 158, "canon": 150, "inv": 64}[kind]


def windows(pos, seq_len=30, stride=15, max_missing=0.3, valid=None):
    """Cut a clip into fixed windows. Windows with too many undetected frames are dropped."""
    out = []
    T = len(pos)
    for s in range(0, T - seq_len + 1, stride):
        if valid is not None and 1 - valid[s:s + seq_len].mean() > max_missing:
            continue
        out.append(pos[s:s + seq_len])
    return out
