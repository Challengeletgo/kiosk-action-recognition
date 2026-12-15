"""Why does the model fail on the test video? Separating 'the classes are hard' from 'the video is different'.

1) Leave-one-clip-out INSIDE one video vs. train-on-other-video: a Random Forest on per-window statistics
   (mean, std, last-first) is trained in three settings, for two feature sets (normv, inv):
     within-train : leave one training clip out, train on the other training clips
     within-test  : leave one test clip out, train on the other TEST clips   (oracle: same person/camera)
     cross        : train on all training clips, test on the test video     (the real setting)
   If within-test is clearly above cross, the labels are learnable and the gap is domain shift.
2) PCA of window features coloured by source (train vs. test): how far apart the two domains lie.

Output: results/domain_analysis.csv, results/fig_domain.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_clips, CLASSES          # noqa: E402
from src.features import make_features            # noqa: E402

RES = ROOT / "results"


def table(clips, kind, dense):
    X, y, g = [], [], []
    for i, c in enumerate(clips):
        for w in (c["windows_dense"] if dense else c["windows"]):
            F = make_features(w, kind)
            X.append(np.concatenate([F.mean(0), F.std(0), F[-1] - F[0]])); y.append(c["label"]); g.append(i)
    return np.array(X), np.array(y), np.array(g)


def rf():
    return RandomForestClassifier(300, class_weight="balanced", random_state=0, n_jobs=-1)


def clip_f1(P, g, y):
    gs = np.unique(g)
    return f1_score([y[g == k][0] for k in gs], [P[g == k].mean(0).argmax() for k in gs], average="macro")


def loco(X, y, g):
    pred, true = [], []
    for a, b in LeaveOneGroupOut().split(X, y, g):
        m = rf().fit(X[a], y[a])
        P = np.zeros((len(b), len(CLASSES))); P[:, m.classes_] = m.predict_proba(X[b])
        pred.append(P.mean(0).argmax()); true.append(y[b][0])
    return f1_score(true, pred, average="macro")


def main():
    tr, te = load_clips("train"), load_clips("test")
    rows = []
    for kind in ["normv", "inv"]:
        Xa, ya, ga = table(tr, kind, True)
        Xb, yb, gb = table(te, kind, True)
        m = rf().fit(Xa, ya)
        P = np.zeros((len(Xb), len(CLASSES))); P[:, m.classes_] = m.predict_proba(Xb)
        r = dict(features=kind, within_train=loco(Xa, ya, ga), within_test=loco(Xb, yb, gb), cross=clip_f1(P, gb, yb))
        rows.append(r); print(r, flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / "domain_analysis.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(3); wdt = 0.35
    for i, r in df.iterrows():
        v = [r.within_train, r.within_test, r.cross]
        b = axes[0].bar(x + (i - 0.5) * wdt, v, wdt, label=r.features)
        for xi, vi in zip(x + (i - 0.5) * wdt, v):
            axes[0].text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(["within train\n(LOCO)", "within test video\n(LOCO, oracle)", "train -> test\n(real setting)"])
    axes[0].axhline(0.25, ls=":", color="gray"); axes[0].set_ylim(0, 0.8); axes[0].set_ylabel("clip macro-F1 (RF)")
    axes[0].legend(fontsize=8); axes[0].set_title("Same video vs. new video", fontsize=10)
    for ax, kind in zip(axes[1:], ["normv", "inv"]):
        Xa, ya, _ = table(tr, kind, False); Xb, yb, _ = table(te, kind, False)
        Z = np.vstack([Xa, Xb]); Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
        Z2 = PCA(2, random_state=0).fit_transform(Z)
        n = len(Xa)
        ax.scatter(Z2[:n, 0], Z2[:n, 1], s=10, alpha=0.5, label="train videos", color="#1f77b4")
        ax.scatter(Z2[n:, 0], Z2[n:, 1], s=14, alpha=0.8, label="test video", color="#d62728", marker="x")
        ax.set_title(f"PCA of window features: {kind}", fontsize=10); ax.legend(fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(RES / "fig_domain.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
