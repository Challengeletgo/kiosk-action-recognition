"""Demo video: test clips with the pose skeleton and the model's prediction drawn on every frame.

For each TEST segment in data/segments.csv:
  - the stored 3D keypoints are cut into 30-frame windows (stride 5) and classified by the final model;
  - each frame shows the probability bars of the window that ends at that frame, the true label and the prediction.
Output: demo/demo.mp4 (the demo goes to E-class, it is NOT committed to GitHub).

Usage: python scripts/make_demo.py [--max_clips 99]
"""
import argparse, csv, json, os, sys
from pathlib import Path
import cv2
import numpy as np
import torch
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features import load_keypoints, fill_missing, feature_dim     # noqa: E402
from src.data import Standardizer, featurize, CLASSES                 # noqa: E402
from src.models import build_model                                     # noqa: E402
from tools.t3_extract_keypoints import parse_t                         # noqa: E402

VIDEO_DIR = Path(os.environ.get("KIOSK_VIDEO_DIR", ROOT / "videos"))  # repo-relative default; override with env var
OUT = ROOT / "demo"; OUT.mkdir(exist_ok=True)
W_OUT, H_OUT = 1280, 720
COLORS = [(80, 175, 76), (0, 165, 255), (60, 60, 230), (180, 105, 255)]   # BGR per class


def load_model():
    meta = json.load(open(ROOT / "checkpoints" / "final_model.json"))
    cfg = meta["cfg"]
    std = Standardizer.from_json(meta["std"])
    if cfg["model"] == "rf":
        import pickle
        return pickle.load(open(ROOT / "checkpoints" / "final_model.pkl", "rb")), std, cfg
    m = build_model(cfg["model"], feature_dim(cfg["feat"]), len(CLASSES))
    m.load_state_dict(torch.load(ROOT / "checkpoints" / "final_model.pth", map_location="cpu", weights_only=True))
    m.eval()
    return m, std, cfg


def frame_probs(model, std, feat, pos, stride=5, L=30):
    T = len(pos)
    probs = np.full((T, len(CLASSES)), np.nan)
    starts = list(range(0, max(1, T - L + 1), stride))
    W = np.stack([pos[s:s + L] for s in starts if s + L <= T])
    if hasattr(model, "clf"):
        P = model.predict_proba(std(featurize(W, feat)))
    else:
        with torch.no_grad():
            P = torch.softmax(model(torch.from_numpy(std(featurize(W, feat)).astype(np.float32))), 1).numpy()
    for s, p in zip([s for s in starts if s + L <= T], P):
        probs[s + L - 1:min(T, s + L - 1 + stride)] = p
    # before the first full window: show the first prediction greyed out
    first = np.argmax(~np.isnan(probs[:, 0]))
    probs[:first] = probs[first]
    return probs, first


def panel(frame, probs_t, true_c, pred_c, warm, title):
    h, w = frame.shape[:2]
    s = min(W_OUT * 0.68 / w, H_OUT / h)
    fr = cv2.resize(frame, (int(w * s), int(h * s)))
    canvas = np.full((H_OUT, W_OUT, 3), 24, np.uint8)
    y0 = (H_OUT - fr.shape[0]) // 2
    canvas[y0:y0 + fr.shape[0], :fr.shape[1]] = fr
    x0 = int(W_OUT * 0.70)
    cv2.putText(canvas, title, (x0, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"true: {CLASSES[true_c]}", (x0, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    ok = pred_c == true_c
    cv2.putText(canvas, f"pred: {CLASSES[pred_c]}", (x0, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (90, 220, 90) if ok else (80, 80, 255), 2, cv2.LINE_AA)
    for k, c in enumerate(CLASSES):
        y = 170 + k * 60
        cv2.putText(canvas, c, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        bw = int((W_OUT - x0 - 30) * probs_t[k])
        cv2.rectangle(canvas, (x0, y + 8), (x0 + bw, y + 30), COLORS[k] if not warm else (90, 90, 90), -1)
        cv2.putText(canvas, f"{probs_t[k]:.2f}", (x0 + bw + 6, y + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    if warm:
        cv2.putText(canvas, "(waiting for first 30 frames)", (x0, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    return canvas


def title_card(text, sub, n):
    c = np.full((H_OUT, W_OUT, 3), 24, np.uint8)
    cv2.putText(c, text, (80, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(c, sub, (80, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1, cv2.LINE_AA)
    return [c] * n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--max_clips", type=int, default=99)
    a = ap.parse_args()
    model, std, cfg = load_model()
    segs = [s for s in csv.DictReader(open(ROOT / "data" / "segments.csv", encoding="utf-8"))
            if s["split"] == "test" and s.get("use", "1") != "0"]
    segs = segs[:a.max_clips]
    writer = cv2.VideoWriter(str(OUT / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W_OUT, H_OUT))
    for f in title_card("Kiosk Difficulty Recognition - demo",
                        f"test videos only (never used for training) | model: {cfg['feat']} + {cfg['model']}", 75):
        writer.write(f)
    drawer, pose_mod = mp.solutions.drawing_utils, mp.solutions.pose
    for s in segs:
        name = f"{s['group']}__{s['vid']}_{s['seg_id']}"
        kp = ROOT / "data" / "keypoints" / "test" / s["label"] / f"{name}.npz"
        if not kp.exists():
            continue
        pos, _ = load_keypoints(kp)
        pos = fill_missing(pos)
        if pos is None or len(pos) < 30:
            continue
        probs, first = frame_probs(model, std, cfg["feat"], pos)
        clip_pred = int(np.nanmean(probs[first:], 0).argmax())
        true_c = CLASSES.index(s["label"])
        cap = cv2.VideoCapture(str(VIDEO_DIR / f"{s['vid']}.mp4"))
        cap.set(cv2.CAP_PROP_POS_MSEC, parse_t(s["start"]) * 1000)
        pose = pose_mod.Pose(model_complexity=1)
        crop = [float(v) for v in s["crop"].split()] if s.get("crop", "").strip() else None
        for t in range(len(pos)):
            ok, fr = cap.read()
            if not ok:
                break
            if crop:
                h, w = fr.shape[:2]
                fr = fr[int(crop[1]*h):int(crop[3]*h), int(crop[0]*w):int(crop[2]*w)]
            res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                drawer.draw_landmarks(fr, res.pose_landmarks, pose_mod.POSE_CONNECTIONS)
            p = probs[t]
            writer.write(panel(fr, p, true_c, int(p.argmax()), t < first,
                               f"{s['vid']} {s['start']}-{s['end']} | clip pred: {CLASSES[clip_pred]}"))
        cap.release(); pose.close()
    writer.release()
    print("saved", OUT / "demo.mp4")


if __name__ == "__main__":
    main()
