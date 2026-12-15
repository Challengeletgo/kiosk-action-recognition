# scripts/p1_create_raw_keypoints.py
# 내가 촬영한 영상 -> MediaPipe 3D 키포인트(.npz)
#
# 영상 폴더 구조 (원본 영상은 GitHub에 올리지 않음):
#   data/raw_videos/<class>/*.mp4    -> data/raw_keypoints/<class>/*.npz   (학습/검증용)
#   data/test_videos/<class>/*.mp4   -> data/test_keypoints/<class>/*.npz  (테스트용, 학습에 쓰지 않음)
#
# 실행: python scripts/p1_create_raw_keypoints.py

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

JOBS = [
    (os.path.join(ROOT, "data", "raw_videos"), os.path.join(ROOT, "data", "raw_keypoints")),
    (os.path.join(ROOT, "data", "test_videos"), os.path.join(ROOT, "data", "test_keypoints")),
]
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".MP4", ".MOV")

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)


def extract_3d_keypoints(video_path, out_path):
    cap = cv2.VideoCapture(video_path)
    pose_rows = []
    frame_idx = 0
    detected = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            detected += 1
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
        frame_idx += 1

    cap.release()

    if detected == 0:
        print(f"  [skip] 사람을 찾지 못함: {video_path}")
        return

    df = pd.DataFrame(pose_rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, data=df.to_numpy())
    print(f"  saved {out_path}  (detected {detected}/{frame_idx} frames)")
    if detected < frame_idx * 0.8:
        print("  [warning] 사람이 안 잡힌 프레임이 많음 -> 전신이 보이게 다시 촬영 권장")


def main():
    for video_root, kp_root in JOBS:
        if not os.path.isdir(video_root):
            print(f"(없음, 건너뜀) {video_root}")
            continue
        for class_dir in sorted(os.listdir(video_root)):
            class_path = os.path.join(video_root, class_dir)
            if not os.path.isdir(class_path):
                continue
            videos = [p for p in glob(os.path.join(class_path, "*")) if p.endswith(VIDEO_EXTS)]
            print(f"\n[{os.path.basename(video_root)}] {class_dir}: {len(videos)} videos")
            for v in sorted(videos):
                name = os.path.splitext(os.path.basename(v))[0]
                out_path = os.path.join(kp_root, class_dir, f"{name}.npz")
                if os.path.exists(out_path):
                    print(f"  (이미 있음) {out_path}")
                    continue
                extract_3d_keypoints(v, out_path)


if __name__ == "__main__":
    main()
