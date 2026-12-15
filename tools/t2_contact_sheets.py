"""Make labeled preview sheets (1 frame/sec, pose skeleton overlay) for manual segment labeling."""
import os, sys, csv
from pathlib import Path
import cv2, numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = Path(os.environ.get("KIOSK_VIDEO_DIR", ROOT / "videos"))  # repo-relative default; override with env var
OUT = ROOT / "work" / "sheets"; OUT.mkdir(parents=True, exist_ok=True)
STEP = float(os.environ.get("SHEET_STEP", "1.0"))
TW, COLS, ROWS = 300, 6, 6
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, model_complexity=0)
draw = mp.solutions.drawing_utils

def sheets_for(path):
    """Sequential decoding (grab/retrieve) is much faster than seeking; pose runs on a 480px copy."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    every = max(1, int(round(fps * STEP)))
    tiles, stats = [], []
    i = 0
    while True:
        if not cap.grab(): break
        if i % every:
            i += 1; continue
        ok, fr = cap.retrieve()
        t = i / fps; i += 1
        if not ok: continue
        h, w = fr.shape[:2]
        small = cv2.resize(fr, (480, int(h * 480 / w)))
        res = pose.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        vis = 0.0
        tile = cv2.resize(fr, (TW, int(h * TW / w)))
        if res.pose_landmarks:
            draw.draw_landmarks(tile, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            vis = float(np.mean([l.visibility for l in res.pose_landmarks.landmark[11:25]]))
        label = f"{int(t//60):02d}:{t%60:04.1f}  v={vis:.2f}"
        cv2.rectangle(tile, (0, 0), (TW, 22), (0, 0, 0), -1)
        cv2.putText(tile, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(tile); stats.append((round(t, 1), round(vis, 3)))
    cap.release()
    per = COLS * ROWS
    th = tiles[0].shape[0] if tiles else 0
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        while len(chunk) < per: chunk.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(chunk[r * COLS:(r + 1) * COLS]) for r in range(ROWS)]
        cv2.imwrite(str(OUT / f"{path.stem}__{k // per:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 70])
    return dur, fps, stats

def main():
    only = sys.argv[1:]
    with open(ROOT / "work" / "video_info.csv", "a", encoding="utf-8") as f:
        for p in sorted(VIDEO_DIR.glob("*.mp4")):
            if only and p.stem not in only: continue
            if not only and (OUT / f"{p.stem}__00.jpg").exists(): continue
            dur, fps, stats = sheets_for(p)
            if not stats: continue
            det = sum(1 for _, v in stats if v > 0.5)
            f.write(f"{p.stem},{dur:.1f},{fps:.2f},{len(stats)},{det}\n")
            print(p.stem, f"{dur:.0f}s", f"good-pose-frames {det}/{len(stats)}")

if __name__ == "__main__":
    main()
