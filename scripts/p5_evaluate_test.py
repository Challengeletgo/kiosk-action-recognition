# scripts/p5_evaluate_test.py
# 학습에 쓰지 않은 테스트 영상(data/test_keypoints/<class>/*.npz) 전체를 평가
#   - 영상 1개 = 예측 1개 (윈도우별 확률 평균)
#   - results/test_confusion_matrix.png, test_report.txt, test_predictions.csv 저장
# 실행: python scripts/p5_evaluate_test.py

from pathlib import Path
import sys
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP                                   # noqa: E402
from p4_predict import load_raw_keypoints, create_sequences          # noqa: E402

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
TEST_DIR = ROOT / "data" / "test_keypoints"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]

    model = ActionMLP(num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    y_true, y_pred, rows = [], [], []
    for class_name in class_names:
        for path in sorted((TEST_DIR / class_name).glob("*.np[yz]")):
            try:
                seqs = create_sequences(load_raw_keypoints(path))
            except ValueError as e:
                print(f"[skip] {path.name}: {e}")
                continue
            with torch.no_grad():
                prob = torch.softmax(model(torch.from_numpy(seqs).to(device)), dim=1).mean(dim=0).cpu().numpy()
            pred = int(prob.argmax())
            y_true.append(labels[class_name])
            y_pred.append(pred)
            rows.append(f"{path.name},{class_name},{class_names[pred]},{prob[pred]:.3f}")
            mark = "O" if pred == labels[class_name] else "X"
            print(f"[{mark}] {path.name:45s} true={class_name:15s} pred={class_names[pred]:15s} conf={prob[pred]:.2f}")

    if not y_true:
        sys.exit(f"테스트 키포인트가 없습니다: {TEST_DIR}/<class>/*.npz")

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    acc = (y_true == y_pred).mean()

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Test (unseen videos)  acc = {acc:.3f}  (n={len(y_true)})")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "test_confusion_matrix.png", dpi=150)
    plt.close(fig)

    report = classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                   target_names=class_names, zero_division=0)
    (RESULT_DIR / "test_report.txt").write_text(f"Test accuracy: {acc:.3f}\n\n{report}", encoding="utf-8")
    (RESULT_DIR / "test_predictions.csv").write_text(
        "file,true,pred,confidence\n" + "\n".join(rows) + "\n", encoding="utf-8")

    print(f"\nTest accuracy (video-level): {acc:.3f}")
    print(report)
    print(f"Saved results -> {RESULT_DIR}")


if __name__ == "__main__":
    main()
