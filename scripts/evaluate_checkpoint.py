"""Quick check after cloning / Download ZIP: score the saved final model on the test keypoints.
No training and no video needed (keypoints are in the repo). Runs on CPU in a few seconds.

Usage: python scripts/evaluate_checkpoint.py
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_clips, stack_windows, Standardizer, CLASSES   # noqa: E402
from src.features import feature_dim                                     # noqa: E402
from src.models import build_model                                        # noqa: E402
from src.train import predict_proba, clip_predict, scores, DEVICE         # noqa: E402

CK = ROOT / "checkpoints"


def main():
    meta = json.load(open(CK / "final_model.json"))
    cfg, std = meta["cfg"], Standardizer.from_json(meta["std"])
    if cfg["model"] == "rf":
        model = pickle.load(open(CK / "final_model.pkl", "rb"))
    else:
        model = build_model(cfg["model"], feature_dim(cfg["feat"]), len(CLASSES))
        model.load_state_dict(torch.load(CK / "final_model.pth", map_location="cpu", weights_only=True))
        model.to(DEVICE).eval()
    te = load_clips("test")
    W, y, owner = stack_windows(te)
    P = predict_proba(model, std, W, cfg["feat"])
    Pc = clip_predict(P, owner, len(te)); yc = np.array([c["label"] for c in te])
    w, c = scores(y, P.argmax(1)), scores(yc, Pc.argmax(1))
    print(f"model: {cfg['feat']} + {cfg['model']}  (single saved checkpoint, seed 0)")
    print(f"test windows: {len(y)}  acc {w['acc']:.3f}  macro-F1 {w['f1']:.3f}")
    print(f"test clips  : {len(yc)}  acc {c['acc']:.3f}  macro-F1 {c['f1']:.3f}")
    print("clip confusion (rows = true, cols = pred):", CLASSES)
    print(confusion_matrix(yc, Pc.argmax(1), labels=range(len(CLASSES))))


if __name__ == "__main__":
    main()
