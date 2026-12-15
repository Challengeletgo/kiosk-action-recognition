"""Cut labeled segments (data/segments.csv) from the source videos and extract MediaPipe 3D keypoints.

Output (same format as the course p1 script, one row per landmark):
    data/keypoints/<split>/<label>/<vid>__<seg_id>.npz   with data = [frame, landmark, x, y, z, visibility]
Frames where no person is detected are stored as NaN rows so the time axis stays intact.
"""
import csv, os, sys
from pathlib import Path
import cv2, numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = Path(os.environ.get("KIOSK_VIDEO_DIR", ROOT / "videos"))  # repo-relative default; override with env var
OUT = ROOT / "data" / "keypoints"
PREVIEW = ROOT / "work" / "seg_preview"; PREVIEW.mkdir(parents=True, exist_ok=True)

def parse_t(s):
    s = s.strip()
    if ":" in s:
        m, sec = s.split(":"); return int(m) * 60 + float(sec)
    return float(s)

def extract(video, t0, t1, crop=None):
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    rows, f, mid = [], 0, None
    while True:
        ok, fr = cap.read()
        if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 > t1: break
        if crop:  # x0,y0,x1,y1 as fractions of the frame
            h, w = fr.shape[:2]
            fr = fr[int(crop[1]*h):int(crop[3]*h), int(crop[0]*w):int(crop[2]*w)]
        res = pose.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([f, i, lm.x, -lm.y, lm.z, lm.visibility])
        else:
            for i in range(33):
                rows.append([f, i, np.nan, np.nan, np.nan, 0.0])
        if mid is None and f >= int((t1 - t0) * fps / 2):
            if res.pose_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(fr, res.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
            mid = fr.copy()
        f += 1
    cap.release(); pose.close()
    return np.array(rows, dtype=np.float64), fps, mid

def main():
    segs = list(csv.DictReader(open(ROOT / "data" / "segments.csv", encoding="utf-8")))
    log = open(ROOT / "work" / "extract_log.csv", "w", encoding="utf-8")
    log.write("seg,label,split,frames,detected_ratio\n")
    for s in segs:
        if s.get("use", "1").strip() == "0": continue
        # file name starts with the footage group: clips cut from the same original footage
        # (e.g. one CCTV clip re-broadcast by three news channels) share a group and are never split apart
        name = f"{s['group']}__{s['vid']}_{s['seg_id']}"
        out = OUT / s["split"] / s["label"] / f"{name}.npz"
        if out.exists(): continue
        crop = [float(v) for v in s["crop"].split()] if s.get("crop", "").strip() else None
        data, fps, mid = extract(VIDEO_DIR / f"{s['vid']}.mp4", parse_t(s["start"]), parse_t(s["end"]), crop)
        if len(data) == 0:
            print("EMPTY", name); continue
        T = int(data[:, 0].max()) + 1
        det = np.mean(~np.isnan(data[data[:, 1] == 0, 2]))
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, data=data, fps=fps)
        if mid is not None:
            cv2.imwrite(str(PREVIEW / f"{name}.jpg"), cv2.resize(mid, (480, int(mid.shape[0] * 480 / mid.shape[1]))))
        log.write(f"{name},{s['label']},{s['split']},{T},{det:.3f}\n"); log.flush()
        print(f"{name:40s} {s['label']:14s} {s['split']:5s} T={T:4d} det={det:.2f}")

if __name__ == "__main__":
    main()
