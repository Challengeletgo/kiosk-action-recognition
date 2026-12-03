# 키오스크 앞 디지털 소외 행동 인식 (Kiosk Difficulty Recognition)

AI·머신러닝 Final Project · Video-based Human Action Recognition

키오스크 앞 사용자의 몸 동작을 **MediaPipe 3D 키포인트 (T, 33, 3)** 로 바꾸고, PyTorch 분류기로 도움이 필요한 순간(망설임, 도움 요청, 포기)을 감지합니다. 성능은 수업에서 제공한 baseline MLP와 비교합니다.

## 행동 클래스

| 폴더 이름 | 클래스 | 정의 |
|---|---|---|
| `0_normal` | 정상 조작 (Normal) | 화면을 보며 손으로 연속해서 터치 |
| `1_hesitation` | 망설임 (Hesitation) | 손이 화면 앞에서 2초 이상 멈추거나, 고개만 좌우로 움직임 |
| `2_help_seeking` | 도움 요청 (Help Seeking) | 몸·고개를 뒤로 돌려 주변을 보거나 손짓 |
| `3_give_up` | 포기 (Give Up) | 키오스크에서 뒤로 물러나 떠남 |

라벨 번호는 폴더 이름 순서대로 정해집니다 (`data/dataset/labels.json`).

## 데이터

- 학습/검증: 본인 + 친구 3명, 집 모의 키오스크와 학교 식당 키오스크, 45° 측면 / 뒤쪽 위 각도
- 테스트: 학습에 나오지 않은 사람이 학습에 없는 키오스크에서 다른 날 촬영
- 학습과 검증은 **영상 단위로 분할**합니다. 같은 영상의 윈도우가 양쪽에 동시에 들어가지 않습니다 (`p2_create_dataset.py`).
- 개인정보 보호를 위해 **원본 영상은 올리지 않고 키포인트 파일(.npz)만** 올립니다.

```
data/
├─ raw_keypoints/<class>/*.npz    # 학습/검증용 키포인트
└─ test_keypoints/<class>/*.npz   # 테스트용 키포인트 (학습에 사용하지 않음)
```

## 설치

Python 3.10

```bash
conda create -n ai_ml_final python=3.10
conda activate ai_ml_final
pip install -r requirements.txt
```

## 실행 순서

저장소에는 영상이 없으므로 **2단계부터** 실행하면 결과를 재현할 수 있습니다.

```bash
# 1) (영상이 있을 때만) 영상 -> 키포인트
#    data/raw_videos/<class>/*.mp4, data/test_videos/<class>/*.mp4 를 넣고 실행
python scripts/p1_create_raw_keypoints.py

# 2) 후처리 (바닥 높이 보정, Unity용 CSV). --show 를 붙이면 3D 뷰어로 확인
python scripts/p1_2_post_processing.py

# 3) 데이터셋 생성: 30프레임 윈도우 (N, 30, 99), 영상 단위 train/val 분할
python scripts/p2_create_dataset.py

# 4) baseline MLP 학습 -> checkpoints/best_mlp.pth, results/training_curve.png, results/val_confusion_matrix.png
python scripts/p3_train_mlp.py

# 5) 테스트 영상 전체 평가 (영상 1개 = 예측 1개) -> results/test_confusion_matrix.png, test_report.txt
python scripts/p5_evaluate_test.py

# 6) 데모: 키포인트 파일 1개를 예측하고 3D 뷰어로 재생 (터미널에 나오는 주소를 브라우저로 열기)
python scripts/p4_predict.py data/test_keypoints/1_hesitation/<파일이름>.npz
```

## 결과

| 모델 | Validation 정확도 | Test 정확도 (영상 단위) |
|---|---|---|
| Baseline MLP | (학습 후 기입) | (학습 후 기입) |
| 내 모델 | (학습 후 기입) | (학습 후 기입) |

- 혼동 행렬: `results/val_confusion_matrix.png`, `results/test_confusion_matrix.png`
- 예상 난점: 정상 ↔ 망설임 (메뉴를 읽느라 멈춘 것과 비슷함), 연기한 망설임은 실제와 다를 수 있음

## 폴더 구조

```
├─ README.md
├─ requirements.txt
├─ scripts/        # p1 ~ p5
├─ utils/          # 3D 뷰어 (viser)
├─ data/           # 키포인트만 (영상 없음)
├─ checkpoints/    # best_mlp.pth
└─ results/        # 학습 곡선, 혼동 행렬, 리포트
```
