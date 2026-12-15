"""Post-hoc check (NOT used to choose the final model): how does every ladder config do on the held-out test video?

The final model is still chosen by cross-validation only (scripts/final_eval.py --final BEST_CV).
This script answers a different question for the analysis: does the in-video CV score predict cross-video
performance? Each config is trained on all training clips (3 seeds) and scored on the test clips.

Output: results/test_all_configs.csv, results/fig_cv_vs_test.png
Usage:  python scripts/test_all.py [--epochs 40] [--seeds 3]
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_clips, stack_windows, CLASSES                   # noqa: E402
from src.train import train_model, predict_proba, clip_predict, scores    # noqa: E402
from scripts.final_eval import resolve                                     # noqa: E402

RES = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    tr, te = load_clips("train"), load_clips("test")
    W = np.concatenate([c["windows_dense"] for c in tr])
    y = np.concatenate([[c["label"]] * len(c["windows_dense"]) for c in tr])
    Wt, yt, ot = stack_windows(te)
    yc = np.array([c["label"] for c in te])
    summ = pd.read_csv(RES / "experiments_summary.csv").set_index("exp")
    rows = []
    for exp in summ.index:
        cfg = dict(resolve(exp), epochs=a.epochs); cfg.pop("exp")
        Ps = []
        for seed in range(a.seeds):
            model, std, _ = train_model(W, y, cfg, 2000 + seed)
            Ps.append(predict_proba(model, std, Wt, cfg["feat"]))
        P = np.mean(Ps, 0); Pc = clip_predict(P, ot, len(te))
        w, c = scores(yt, P.argmax(1)), scores(yc, Pc.argmax(1))
        per = [float(np.mean(P.argmax(1)[yt == k] == k)) for k in range(len(CLASSES))]
        rows.append(dict(exp=exp, feat=cfg["feat"], model=cfg["model"], cv_win_f1=summ.loc[exp, "win_f1"],
                         cv_clip_f1=summ.loc[exp, "clip_f1"], test_win_f1=w["f1"], test_win_acc=w["acc"],
                         test_clip_f1=c["f1"], test_clip_acc=c["acc"],
                         **{f"recall_{k}": r for k, r in zip(CLASSES, per)}))
        print(f"{exp:4s} {cfg['feat']:6s} {cfg['model']:4s} CV win_f1 {summ.loc[exp,'win_f1']:.3f} | "
              f"TEST win_f1 {w['f1']:.3f} clip_f1 {c['f1']:.3f} | recall " + " ".join(f"{r:.2f}" for r in per), flush=True)
    df = pd.DataFrame(rows); df.to_csv(RES / "test_all_configs.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for _, r in df.iterrows():
        col = "#d62728" if r.feat == "inv" else ("#7f7f7f" if r.exp == "E0" else "#1f77b4")
        ax.scatter(r.cv_win_f1, r.test_win_f1, s=60, color=col)
        ax.annotate(f"{r.exp}\n{r.feat}+{r.model}", (r.cv_win_f1, r.test_win_f1), fontsize=7,
                    xytext=(4, 2), textcoords="offset points")
    ax.axhline(0.25, ls=":", color="gray"); ax.text(ax.get_xlim()[0], 0.255, " chance", fontsize=7, color="gray")
    ax.set_xlabel("CV macro-F1 (windows, same videos)"); ax.set_ylabel("TEST macro-F1 (windows, unseen video)")
    ax.set_title("In-video CV vs. cross-video test (red = view-invariant features)", fontsize=10)
    fig.tight_layout(); fig.savefig(RES / "fig_cv_vs_test.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
