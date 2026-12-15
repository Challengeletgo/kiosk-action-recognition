"""Train the chosen configs on ALL training clips and evaluate ONCE on the held-out test videos.

Compares the course baseline (raw + MLP) against our final model on the same test set and saves:
    results/test_confusion_baseline.png, results/test_confusion_final.png  (clip level)
    results/test_confusion_windows_final.png                               (window level)
    results/test_report.txt, results/test_predictions.csv, results/training_loss.png
    checkpoints/final_model.pth (+ final_model.json with config and standardizer)

Usage: python scripts/final_eval.py --final BEST_CV [--epochs 40] [--seeds 3]
       (--final E6 etc. to force a specific experiment)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_clips, stack_windows, CLASSES          # noqa: E402
from src.train import train_model, predict_proba, clip_predict, scores   # noqa: E402
from scripts.run_experiments import LADDER                       # noqa: E402

RES = ROOT / "results"; RES.mkdir(exist_ok=True)
CKPT = ROOT / "checkpoints"; CKPT.mkdir(exist_ok=True)


def resolve(name):
    if name == "BEST_CV":   # experiment with the best mean window macro-F1 in cross-validation (never the test set)
        s = pd.read_csv(RES / "experiments_summary.csv")
        s = s[s.exp != "E0"].sort_values("win_f1", ascending=False)
        name = s.iloc[0].exp
        print("final model chosen by CV:", name)
    cfg = dict(LADDER[name])
    cfg["exp"] = name
    if cfg["model"] == "BEST":
        s = pd.read_csv(RES / "experiments_summary.csv").set_index("exp")
        cfg["model"] = "cnn" if s.loc["E3", "win_f1"] >= s.loc["E4", "win_f1"] else "gru"
    return cfg


def plot_cm(y, p, title, path):
    cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="BEST_CV")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()

    tr, te = load_clips("train"), load_clips("test")
    W = np.concatenate([c["windows_dense"] for c in tr])                 # stride-5 windows for training
    y = np.concatenate([[c["label"]] * len(c["windows_dense"]) for c in tr])
    Wt, yt, ot = stack_windows(te)
    yt_clip = np.array([c["label"] for c in te])
    print(f"train windows {len(W)} | test clips {len(te)} windows {len(Wt)}")

    report, rows, losses = [], [], {}
    for tag, name in [("baseline", "E0"), ("final", a.final)]:
        cfg = dict(resolve(name), epochs=a.epochs)
        name = cfg.pop("exp")
        Ps, accs = [], []
        for seed in range(a.seeds):
            model, std, hist = train_model(W, y, cfg, 1000 + seed)
            P = predict_proba(model, std, Wt, cfg["feat"])
            Ps.append(P)
            Pc = clip_predict(P, ot, len(te))
            accs.append(dict(seed=seed, **{f"win_{k}": v for k, v in scores(yt, P.argmax(1)).items()},
                             **{f"clip_{k}": v for k, v in scores(yt_clip, Pc.argmax(1)).items()}))
            losses.setdefault(tag, []).append(hist)
            if tag == "final" and seed == 0:
                if hasattr(model, "state_dict"):
                    torch.save(model.state_dict(), CKPT / "final_model.pth")
                else:                      # Random Forest: pickle the fitted model
                    import pickle
                    pickle.dump(model, open(CKPT / "final_model.pkl", "wb"))
                json.dump(dict(cfg=cfg, classes=CLASSES, std=std.to_json()), open(CKPT / "final_model.json", "w"))
        df = pd.DataFrame(accs)
        df.to_csv(RES / f"test_seeds_{tag}.csv", index=False)
        P = np.mean(Ps, 0)                       # average of the seeds' probabilities
        Pc = clip_predict(P, ot, len(te))
        pw, pc = P.argmax(1), Pc.argmax(1)
        plot_cm(yt_clip, pc, f"{tag} ({name}: {cfg['feat']}+{cfg['model']}) test clips\n"
                f"acc {scores(yt_clip, pc)['acc']:.2f}  macro-F1 {scores(yt_clip, pc)['f1']:.2f}",
                RES / f"test_confusion_{tag}.png")
        plot_cm(yt, pw, f"{tag} test windows  acc {scores(yt, pw)['acc']:.2f}  macro-F1 {scores(yt, pw)['f1']:.2f}",
                RES / f"test_confusion_windows_{tag}.png")
        report.append(f"=== {tag}: {name} {cfg}\n"
                      f"per-seed (mean±std): win_f1 {df.win_f1.mean():.3f}±{df.win_f1.std():.3f}  "
                      f"clip_f1 {df.clip_f1.mean():.3f}±{df.clip_f1.std():.3f}  "
                      f"win_acc {df.win_acc.mean():.3f}  clip_acc {df.clip_acc.mean():.3f}\n"
                      "window level (seed-averaged probabilities):\n"
                      + classification_report(yt, pw, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0)
                      + "clip level:\n"
                      + classification_report(yt_clip, pc, labels=range(len(CLASSES)), target_names=CLASSES, zero_division=0))
        for i, c in enumerate(te):
            rows.append(dict(model=tag, clip=c["name"], true=c["cls"], pred=CLASSES[pc[i]],
                             conf=round(float(Pc[i].max()), 3), **{f"p_{k}": round(float(Pc[i, j]), 3) for j, k in enumerate(CLASSES)}))
    (RES / "test_report.txt").write_text("\n".join(report), encoding="utf-8")
    pd.DataFrame(rows).to_csv(RES / "test_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for tag, hs in losses.items():
        m = np.mean(hs, 0); ax.plot(m, label=tag)
    ax.set_xlabel("epoch"); ax.set_ylabel("train loss"); ax.legend(); ax.set_title("Training loss (all train clips, mean of seeds)")
    fig.tight_layout(); fig.savefig(RES / "training_loss.png", dpi=160); plt.close(fig)
    print("\n".join(report))


if __name__ == "__main__":
    main()
