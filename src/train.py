"""Training / evaluation loop shared by all experiments."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score

from .data import Standardizer, featurize, batches, CLASSES
from .features import feature_dim
from .models import build_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SklearnWindowModel:
    """Classic small-data baseline: summary statistics of each feature over the 30 frames
    (mean, std, min, max, last-first) -> Random Forest. No notion of order beyond those statistics."""
    def __init__(self, seed, cw):
        from sklearn.ensemble import RandomForestClassifier
        self.clf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=seed,
                                          class_weight="balanced" if cw else None, n_jobs=-1)

    @staticmethod
    def stats(F):
        return np.concatenate([F.mean(1), F.std(1), F.min(1), F.max(1), F[:, -1] - F[:, 0]], axis=1)

    def fit(self, F, y):
        self.clf.fit(self.stats(F), y); return self

    def predict_proba(self, F):
        P = np.zeros((len(F), len(CLASSES)))
        P[:, self.clf.classes_] = self.clf.predict_proba(self.stats(F))
        return P


def train_model(W, y, cfg, seed, log=None):
    """W: (N,30,33,3) raw windows, y: (N,). cfg keys: model, feat, aug, cw, epochs, lr."""
    set_seed(seed)
    if cfg["model"] == "rf":
        rng = np.random.default_rng(seed)
        if cfg.get("aug", False):     # one augmented copy of every window
            from .augment import random_augment
            W = np.concatenate([W, np.stack([random_augment(w, rng) for w in W])]); y = np.concatenate([y, y])
        F = featurize(W, cfg["feat"])
        std = Standardizer().fit(F)
        return SklearnWindowModel(seed, cfg.get("cw", False)).fit(std(F), y), std, []
    rng = np.random.default_rng(seed)
    std = Standardizer().fit(featurize(W, cfg["feat"]))
    model = build_model(cfg["model"], feature_dim(cfg["feat"]), len(CLASSES)).to(DEVICE)
    if cfg.get("cw", False):
        counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
        w = counts.sum() / np.maximum(counts, 1) / len(CLASSES)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    else:
        crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-4))
    hist = []
    for ep in range(cfg.get("epochs", 40)):
        model.train(); tot, n = 0.0, 0
        for xb, yb in batches(W, y, cfg["feat"], std, 32, rng, cfg.get("aug", False)):
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
            tot += loss.item() * len(yb); n += len(yb)
        hist.append(tot / n)
        if log: log(ep, tot / n)
    return model, std, hist


@torch.no_grad()
def predict_proba(model, std, W, feat):
    if isinstance(model, SklearnWindowModel):
        return model.predict_proba(std(featurize(W, feat)))
    model.eval()
    F = std(featurize(W, feat)).astype(np.float32)
    out = []
    for s in range(0, len(F), 256):
        out.append(torch.softmax(model(torch.from_numpy(F[s:s + 256]).to(DEVICE)), 1).cpu().numpy())
    return np.concatenate(out)


def clip_predict(prob, owner, n_clips):
    """Average window probabilities per clip (= one decision per video segment)."""
    P = np.zeros((n_clips, prob.shape[1]))
    for i in range(n_clips):
        P[i] = prob[owner == i].mean(0)
    return P


def scores(y_true, y_pred):
    return dict(acc=accuracy_score(y_true, y_pred),
                f1=f1_score(y_true, y_pred, average="macro", labels=list(range(len(CLASSES))), zero_division=0))
