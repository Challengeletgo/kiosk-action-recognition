"""Before/after comparison of two configs that differ in ONE thing (default: E6 vs E11 = only the input features).

Both are trained on all training clips with the same 3 seeds and scored on the test video.
Draws the two confusion matrices side by side + their difference, and per-class recall/precision,
so we can see what got better AND what got worse.

Output: results/pair_<A>_vs_<B>.png, results/pair_<A>_vs_<B>.csv
Usage:  python scripts/compare_pair.py --a E6 --b E11
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_clips, stack_windows, CLASSES                   # noqa: E402
from src.train import train_model, predict_proba, clip_predict           # noqa: E402
from scripts.final_eval import resolve                                     # noqa: E402

RES = ROOT / "results"
SHORT = ["normal", "hesit.", "help", "give_up"]


def run(exp, W, y, Wt, ot, n, epochs, seeds):
    cfg = dict(resolve(exp), epochs=epochs); cfg.pop("exp")
    Ps = [predict_proba(*train_model(W, y, cfg, 1000 + s)[:2], Wt, cfg["feat"]) for s in range(seeds)]
    P = np.mean(Ps, 0)
    return cfg, P, clip_predict(P, ot, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="E6"); ap.add_argument("--b", default="E11")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    tr, te = load_clips("train"), load_clips("test")
    W = np.concatenate([c["windows_dense"] for c in tr])
    y = np.concatenate([[c["label"]] * len(c["windows_dense"]) for c in tr])
    Wt, yt, ot = stack_windows(te); yc = np.array([c["label"] for c in te])
    out, rows = {}, []
    for exp in (a.a, a.b):
        cfg, P, Pc = run(exp, W, y, Wt, ot, len(te), a.epochs, a.seeds)
        out[exp] = dict(cfg=cfg, cm_w=confusion_matrix(yt, P.argmax(1), labels=range(4)),
                        cm_c=confusion_matrix(yc, Pc.argmax(1), labels=range(4)))
        for level, yy, pp in (("window", yt, P.argmax(1)), ("clip", yc, Pc.argmax(1))):
            p, r, f, _ = precision_recall_fscore_support(yy, pp, labels=range(4), zero_division=0)
            for k in range(4):
                rows.append(dict(exp=exp, feat=cfg["feat"], level=level, cls=CLASSES[k], precision=p[k], recall=r[k], f1=f[k]))
        print(exp, cfg["feat"], "clip macro-F1", round(f1m := float(np.mean([x["f1"] for x in rows if x["exp"] == exp and x["level"] == "clip"])), 3), flush=True)
    df = pd.DataFrame(rows); tag = f"{a.a}_vs_{a.b}"
    df.to_csv(RES / f"pair_{tag}.csv", index=False)

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
    for i, exp in enumerate((a.a, a.b)):
        cm = out[exp]["cm_w"]; cfg = out[exp]["cfg"]
        ax[i].imshow(cm, cmap="Blues")
        for r in range(4):
            for c in range(4):
                ax[i].text(c, r, cm[r, c], ha="center", va="center", color="white" if cm[r, c] > cm.max() / 2 else "black")
        ax[i].set_title(f"{exp}: {cfg['feat']}+{cfg['model']} (test windows)", fontsize=10)
    d = out[a.b]["cm_w"] - out[a.a]["cm_w"]; m = np.abs(d).max() or 1
    ax[2].imshow(d, cmap="RdBu", vmin=-m, vmax=m)
    for r in range(4):
        for c in range(4):
            ax[2].text(c, r, f"{d[r, c]:+d}", ha="center", va="center")
    ax[2].set_title(f"difference {a.b} - {a.a}\n(diagonal + = better, off-diagonal + = new confusion)", fontsize=9)
    for k in range(3):
        ax[k].set_xticks(range(4)); ax[k].set_xticklabels(SHORT, fontsize=8); ax[k].set_yticks(range(4)); ax[k].set_yticklabels(SHORT, fontsize=8)
        ax[k].set_xlabel("predicted"); ax[k].set_ylabel("true")
    w = df[df.level == "window"]; x = np.arange(4); bw = 0.2
    for j, (exp, met, col) in enumerate([(a.a, "recall", "#9ecae1"), (a.b, "recall", "#2171b5"), (a.a, "precision", "#fdae6b"), (a.b, "precision", "#d94801")]):
        v = w[w.exp == exp][met].values
        ax[3].bar(x + (j - 1.5) * bw, v, bw, label=f"{exp} {met}", color=col)
    ax[3].set_xticks(x); ax[3].set_xticklabels(SHORT); ax[3].set_ylim(0, 1); ax[3].legend(fontsize=8); ax[3].set_title("per-class recall / precision (windows)", fontsize=10)
    fig.tight_layout(); fig.savefig(RES / f"pair_{tag}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
