# LiTag Experiment Scaffold

LiTag 발표 자료를 기준으로 QR/LiTag 인식 실험을 재현하기 위한 최소 코드 골격이다.

실험 목표:
- GPS 음영 구간에서 LiTag 비콘을 절대 위치 기준점으로 사용
- 전처리 파이프라인 A/B/C/D 비교
- 거리, 각도, 조명, 모션 블러에 따른 인식률과 처리 속도 측정

## 제안한 흐름

1. `data/raw/`에 실험 이미지를 저장한다.
2. `data/manifest.example.csv` 형식으로 메타데이터를 작성한다.
3. `scripts/run_experiment.py`로 각 파이프라인을 순회 실행한다.
4. `runs/<run_name>/metrics.csv`와 `summary.json`으로 결과를 비교한다.
5. `summary.json`에는 전체 결과와 함께 거리/각도/조명/블러 조건별 집계가 포함된다.

## 디렉터리 구조

```text
.
|-- data/
|   |-- manifest.example.csv
|   `-- raw/
|-- scripts/
|   `-- run_experiment.py
`-- src/
    `-- litag/
        |-- __init__.py
        |-- config.py
        |-- detector.py
        |-- experiment.py
        |-- pipelines.py
        `-- types.py
```

## 파이프라인 정의

- `baseline`: 전처리 없이 바로 QR 검출
- `classical`: `CLAHE -> Bilateral -> Otsu`
- `classical_geo`: `classical + perspective warp`
- `sr_augmented`: `classical_geo + super-resolution hook`

`sr_augmented`는 현재 훅만 연결되어 있고, Real-ESRGAN 같은 모델은 추후 붙이면 된다.

## 실행 예시

```bash
python scripts/run_experiment.py ^
  --manifest data/manifest.example.csv ^
  --output-dir runs/demo ^
  --pipeline baseline ^
  --pipeline classical ^
  --pipeline classical_geo ^
  --pipeline sr_augmented
```

## Video Processing

Single video inference uses the same preprocessing stack, but reads frames from
`cv2.VideoCapture` instead of a manifest.

```bash
python scripts/run_video.py ^
  --video data/videos/demo.mp4 ^
  --output-dir runs/video_demo ^
  --pipeline classical_geo ^
  --frame-step 2
```

Outputs:
- `runs/video_demo/detections.csv`: per-frame QR results
- `runs/video_demo/summary.json`: decode rate, latency, timing summary
- `runs/video_demo/annotated.mp4` or `.avi`: processed frames with overlays

Notes:
- `--frame-step 1` processes every frame.
- `--frame-step 2` processes every other frame.
- `--no-annotated-video` skips video writing if only CSV/JSON is needed.

## Webcam Processing

Real-time webcam inference uses the same preprocessing and QR detection stack,
but runs in an interactive capture loop.

```bash
python scripts/run_webcam.py ^
  --camera-index 0 ^
  --pipeline classical_geo ^
  --output-dir runs/webcam_demo
```

Controls:
- Press `q` or `Esc` to stop the preview loop.

Options:
- `--no-preview`: run without opening a live window
- `--no-recording`: skip saving the annotated webcam recording
- `--width` and `--height`: request a specific capture resolution

If `--output-dir` is set, these files are written:
- `detections.csv`
- `summary.json`
- `webcam_recording.mp4` or `.avi`

## 다음 구현 우선순위

1. 카메라 내부 파라미터 보정값을 넣어서 `solvePnP` 정확도를 높이기
2. `classical_geo`용 QR 사각형 후보 탐색 로직 보강하기
3. `sr_augmented`에 실제 SR 모델 연결하기
4. 거리/각도/조명별 통계 시각화 노트북 추가하기
