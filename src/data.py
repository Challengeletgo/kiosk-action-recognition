"""Clip loading, windowing and batching."""
from pathlib import Path
import csv
import json
import numpy as np
import torch

from .features import load_keypoints, fill_missing, make_features, windows
from .augment import random_augment

ROOT = Path(__file__).resolve().parent.parent
KP_DIR = ROOT / "data" / "keypoints"
CLASSES = ["normal", "hesitation", "help_seeking", "give_up"]
SEQ_LEN, STRIDE, TRAIN_STRIDE = 30, 15, 5   # dense windows for training, sparse for evaluation


def active_segments():
    """Names of segments marked use=1 in data/segments.csv (disabled segments are ignored even if a file exists)."""
    path = ROOT / "data" / "segments.csv"
    if not path.exists():
        return None
    return {f"{r['group']}__{r['vid']}_{r['seg_id']}" for r in csv.DictReader(open(path, encoding="utf-8"))
            if r.get("use", "1").strip() != "0"}


def load_clips(split):
    """Every .npz under data/keypoints/<split>/<class>/ -> list of clip dicts.
    group = source footage id (file name before '__'); used so one video never ends up on both sides of a split."""
    clips = []
    active = active_segments()
    for ci, c in enumerate(CLASSES):
        for p in sorted((KP_DIR / split / c).glob("*.npz")):
            if active is not None and p.stem not in active:
                continue
            pos, vis = load_keypoints(p)
            valid = ~np.isnan(pos[:, 0, 0])
            filled = fill_missing(pos)
            if filled is None:
                continue
            ws = windows(filled, SEQ_LEN, STRIDE, valid=valid.astype(float))
            if not ws:
                continue
            dense = windows(filled, SEQ_LEN, TRAIN_STRIDE, valid=valid.astype(float))
            clips.append(dict(name=p.stem, path=str(p), label=ci, cls=c, group=p.stem.split("__")[0],
                              pos=filled, valid=valid, windows=np.stack(ws), windows_dense=np.stack(dense)))
    return clips


def stack_windows(clips):
    X = np.concatenate([c["windows"] for c in clips])
    y = np.concatenate([[c["label"]] * len(c["windows"]) for c in clips])
    owner = np.concatenate([[i] * len(c["windows"]) for i, c in enumerate(clips)])
    return X, y, owner


class Standardizer:
    """z-score each feature using statistics of the TRAINING windows only (no leakage from val/test)."""
    def fit(self, F):
        flat = F.reshape(-1, F.shape[-1])
        self.mu, self.sd = flat.mean(0), flat.std(0) + 1e-6
        return self

    def __call__(self, F):
        return (F - self.mu) / self.sd

    def to_json(self):
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist()}

    @classmethod
    def from_json(cls, d):
        s = cls(); s.mu = np.array(d["mu"]); s.sd = np.array(d["sd"]); return s


def featurize(W, kind):
    return np.stack([make_features(w, kind) for w in W]).astype(np.float32)


def batches(W, y, kind, std, batch_size, rng, augment):
    idx = rng.permutation(len(W))
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        ws = [random_augment(W[i], rng) if augment else W[i] for i in b]
        F = std(featurize(ws, kind))
        yield torch.from_numpy(F.astype(np.float32)), torch.from_numpy(y[b].astype(np.int64))
