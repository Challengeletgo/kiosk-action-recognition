"""Experiment ladder with grouped cross-validation on the TRAIN split only.

Each step changes ONE thing compared to the previous one, so the effect of every decision can be measured:
    E0  raw   + MLP                (course baseline)
    E1  norm  + MLP                (body-size / position normalization, upper body only)
    E2  normv + MLP                (+ velocity)
    E3  normv + 1D-CNN             (temporal model)
    E4  normv + GRU                (recurrent model)
    E5  best of E3/E4 + class weights
    E6  E5 + augmentation (mirror, rotation, scale, time warp, noise)
    E7  E6 with 'full' features (+ 8 hand-made cues)
    E8  same features/augmentation, but a Random Forest on per-window statistics (classic ML comparison)
    E9  E6 with 'canon' features: each window rotated to the person's own facing direction
    E10 E9 features with the Random Forest
    E11 E6 with 'inv' features: view-invariant motion (joint speeds incl. legs, heights, distances, turning speed)
    E12 E11 features with the Random Forest

Folds are split by SEGMENT (StratifiedGroupKFold, --cv_group segment): overlapping 30-frame windows cut from one
segment never appear on both sides of a fold. Splitting by whole source video (--cv_group video) is stricter, but
some classes come from only one or two training videos, so a video-level fold would often have a class missing.
The strict person/place/video independence check is the held-out TEST video, which is never touched here.

Usage:  python scripts/run_experiments.py [--seeds 3] [--epochs 40] [--only E0,E6]
Output: results/experiments.csv (one row per config x seed x fold), results/experiments_summary.csv
"""
import argparse, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_clips, CLASSES                      # noqa: E402
from src.train import train_model, predict_proba, clip_predict, scores   # noqa: E402

LADDER = {
    "E0": dict(feat="raw", model="mlp"),
    "E1": dict(feat="norm", model="mlp"),
    "E2": dict(feat="normv", model="mlp"),
    "E3": dict(feat="normv", model="cnn"),
    "E4": dict(feat="normv", model="gru"),
    "E5": dict(feat="normv", model="BEST", cw=True),
    "E6": dict(feat="normv", model="BEST", cw=True, aug=True),
    "E7": dict(feat="full", model="BEST", cw=True, aug=True),
    "E8": dict(feat="full", model="rf", cw=True, aug=True),    # classic ML comparison (Random Forest)
    "E9": dict(feat="canon", model="BEST", cw=True, aug=True), # camera-angle invariant (after test failure analysis)
    "E10": dict(feat="canon", model="rf", cw=True, aug=True),
    "E11": dict(feat="inv", model="BEST", cw=True, aug=True),  # view-invariant motion features (after v2 analysis)
    "E12": dict(feat="inv", model="rf", cw=True, aug=True),
}


def run_cv(clips, cfg, seeds, k, cv_group="segment"):
    y_clip = np.array([c["label"] for c in clips])
    g_clip = np.array([c["group"] if cv_group == "video" else c["name"] for c in clips])
    rows = []
    for seed in seeds:
        skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(skf.split(np.zeros(len(clips)), y_clip, g_clip)):
            W = np.concatenate([clips[i]["windows_dense"] for i in tr])      # stride-5 windows for training
            y = np.concatenate([[clips[i]["label"]] * len(clips[i]["windows_dense"]) for i in tr])
            t0 = time.time()
            model, std, _ = train_model(W, y, cfg, seed * 100 + fold)
            va_clips = [clips[i] for i in va]
            Wv = np.concatenate([c["windows"] for c in va_clips])
            yv = np.concatenate([[c["label"]] * len(c["windows"]) for c in va_clips])
            ov = np.concatenate([[j] * len(c["windows"]) for j, c in enumerate(va_clips)])
            P = predict_proba(model, std, Wv, cfg["feat"])
            win = scores(yv, P.argmax(1))
            Pc = clip_predict(P, ov, len(va_clips))
            clip = scores(y_clip[va], Pc.argmax(1))
            rows.append(dict(seed=seed, fold=fold, win_acc=win["acc"], win_f1=win["f1"],
                             clip_acc=clip["acc"], clip_f1=clip["f1"], n_val_clips=len(va),
                             sec=time.time() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--only", default="")
    ap.add_argument("--cv_group", default="segment", choices=["segment", "video"])
    a = ap.parse_args()
    clips = load_clips("train")
    print(f"train clips: {len(clips)}  windows: {sum(len(c['windows']) for c in clips)}")
    for ci, c in enumerate(CLASSES):
        cc = [x for x in clips if x["label"] == ci]
        print(f"  {c:13s} clips={len(cc):3d} videos={len(set(x['group'] for x in cc)):2d} "
              f"windows={sum(len(x['windows']) for x in cc)}")
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    all_rows, best_model = [], None
    only = set(a.only.split(",")) if a.only else None
    prev = out / "experiments.csv"
    if only and prev.exists():                      # keep earlier results when re-running a subset
        old = pd.read_csv(prev); all_rows = old[~old.exp.isin(only)].to_dict("records")
        s = old.groupby("exp").win_f1.mean()
        if "E3" in s and "E4" in s: best_model = "cnn" if s["E3"] >= s["E4"] else "gru"
    for name, base in LADDER.items():
        if only and name not in only:
            continue
        cfg = dict(base, epochs=a.epochs)
        if cfg["model"] == "BEST":
            cfg["model"] = best_model or "cnn"
        rows = run_cv(clips, cfg, range(a.seeds), a.k, a.cv_group)
        for r in rows:
            r.update(exp=name, feat=cfg["feat"], model=cfg["model"], cw=cfg.get("cw", False), aug=cfg.get("aug", False))
        all_rows += rows
        df = pd.DataFrame(rows)
        print(f"{name} {cfg['feat']:6s} {cfg['model']:4s} cw={cfg.get('cw', False)!s:5s} aug={cfg.get('aug', False)!s:5s} "
              f"win_f1={df.win_f1.mean():.3f}±{df.win_f1.std():.3f} clip_f1={df.clip_f1.mean():.3f}±{df.clip_f1.std():.3f} "
              f"win_acc={df.win_acc.mean():.3f}", flush=True)
        if name == "E4":
            s = pd.DataFrame([r for r in all_rows if r["exp"] in ("E3", "E4")]).groupby("exp").win_f1.mean()
            best_model = "cnn" if s.get("E3", 0) >= s.get("E4", 0) else "gru"
            print("  -> temporal model kept for next steps:", best_model)
        pd.DataFrame(all_rows).to_csv(out / "experiments.csv", index=False)
    df = pd.DataFrame(all_rows)
    summ = df.groupby(["exp", "feat", "model", "cw", "aug"]).agg(
        win_f1=("win_f1", "mean"), win_f1_std=("win_f1", "std"), clip_f1=("clip_f1", "mean"),
        clip_f1_std=("clip_f1", "std"), win_acc=("win_acc", "mean"), clip_acc=("clip_acc", "mean")).reset_index()
    summ.to_csv(out / "experiments_summary.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
