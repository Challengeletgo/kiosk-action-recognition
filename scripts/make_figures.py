"""Figures for the report (all read from files produced by the other scripts).

    results/fig_dataset.png        clips / windows per class, train vs test
    results/fig_experiments.png    CV macro-F1 of every experiment (mean ± std over seeds x folds)
    results/fig_per_class.png      test F1 per class: baseline vs final
    results/fig_failures.png       test clips the final model got wrong (mid-frame with skeleton)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_clips, CLASSES   # noqa: E402

RES = ROOT / "results"
C_BASE, C_FINAL = "#9aa5b1", "#1f6feb"


def fig_dataset():
    rows = []
    for split in ["train", "test"]:
        for c in load_clips(split):
            rows.append(dict(split=split, cls=c["cls"], windows=len(c["windows"]), group=c["group"],
                             sec=len(c["pos"]) / 30))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "dataset_stats.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (col, title) in zip(axes, [("clips", "clips (segments)"), ("windows", "30-frame windows")]):
        g = df.groupby(["cls", "split"]).windows.agg("count" if col == "clips" else "sum").unstack(fill_value=0)
        g = g.reindex(CLASSES)
        x = np.arange(len(CLASSES))
        for i, sp in enumerate(["train", "test"]):
            v = g.get(sp, pd.Series(0, index=CLASSES)).values
            ax.bar(x + (i - 0.5) * 0.38, v, 0.36, label=sp, color=[C_FINAL, "#f0883e"][i])
            for xi, vi in zip(x, v):
                ax.text(xi + (i - 0.5) * 0.38, vi, str(int(vi)), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(CLASSES, fontsize=9); ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(RES / "fig_dataset.png", dpi=170); plt.close(fig)


def fig_experiments():
    s = pd.read_csv(RES / "experiments_summary.csv")
    s = s.assign(n=s.exp.str[1:].astype(int)).sort_values("n").reset_index(drop=True)
    lab = [f"{r.exp}\n{r.feat}+{r.model}" + ("\n+cw" if r.cw else "") + ("+aug" if r.aug else "") for r in s.itertuples()]
    fig, ax = plt.subplots(figsize=(13, 3.9))
    x = np.arange(len(s))
    best = s.win_f1.idxmax()
    cols = [C_BASE if i == 0 else (C_FINAL if i == best else "#79b8ff") for i in range(len(s))]
    ax.bar(x, s.win_f1, yerr=s.win_f1_std, color=cols, capsize=3)
    for xi, v in zip(x, s.win_f1):
        ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(0.25, ls=":", c="grey", lw=1); ax.text(len(s) - 0.5, 0.26, "chance (4 classes)", fontsize=7, ha="right", color="grey")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=7.5); ax.set_ylabel("CV macro-F1 (windows)")
    ax.set_ylim(0, 1); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Experiment ladder: one change per step (mean ± std over 3 seeds x 5 folds)", fontsize=10)
    fig.tight_layout(); fig.savefig(RES / "fig_experiments.png", dpi=170); plt.close(fig)


def fig_per_class():
    p = pd.read_csv(RES / "test_predictions.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(CLASSES))
    for i, (tag, col) in enumerate([("baseline", C_BASE), ("final", C_FINAL)]):
        d = p[p.model == tag]
        f = f1_score(d.true, d.pred, labels=CLASSES, average=None, zero_division=0)
        ax.bar(x + (i - 0.5) * 0.38, f, 0.36, label=tag, color=col)
        for xi, v in zip(x, f):
            ax.text(xi + (i - 0.5) * 0.38, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(CLASSES); ax.set_ylim(0, 1.1); ax.set_ylabel("test F1 (clip level)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(RES / "fig_per_class.png", dpi=170); plt.close(fig)


def fig_failures(max_n=8):
    p = pd.read_csv(RES / "test_predictions.csv")
    wrong = p[(p.model == "final") & (p.true != p.pred)].sort_values("conf", ascending=False).head(max_n)
    if wrong.empty:
        return
    n = len(wrong); cols = min(4, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.9 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, wrong.itertuples()):
        img = ROOT / "work" / "seg_preview" / f"{r.clip}.jpg"
        if img.exists():
            ax.imshow(plt.imread(img))
        ax.set_title(f"{r.clip.split('__')[-1]}\ntrue {r.true} -> pred {r.pred} ({r.conf:.2f})", fontsize=7.5)
    fig.tight_layout(); fig.savefig(RES / "fig_failures.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    fig_dataset()
    if (RES / "experiments_summary.csv").exists():
        fig_experiments()
    if (RES / "test_predictions.csv").exists():
        fig_per_class(); fig_failures()
    print("figures saved to", RES)
