# 루미 2.0

내장 엔진 버전은 1.2.2입니다. 정적·동적 공간 패턴을 검출하면 해당 프레임 앞뒤 0.5초의 마스크 영역에 GPU 가우시안 흐림을 적용한 뒤 감광합니다. 흐림은 640픽셀 폭 기준 σ 0.8, 1.2, 1.8 순으로 시도합니다. 위험 위치를 따라가는 감광 마스크와 포화 적색 채도 보정을 사용합니다.

웹플레이어 모델 목록에서 **루미 2.0**를 선택합니다. 원본 위험 구간 검사와 보정본 재검사를 지원하며, 검사할 위험 유형을 8개 중에서 선택할 수 있습니다.

- `engine.py`는 제공된 격자 판별기와 부분 감광을 웹플레이어에 연결합니다.
- `lumi_judge/`는 판별기와 CUDA 커널이고, `lumi_synth/`에는 연장 플래시 측정 코드가 있습니다.
- 원본 검사 결과는 재생바의 위험 구간과 건너뛰기 기능에 전달됩니다. 보정본으로 제공할 영상은 인코딩 후 전체 프레임을 재검사합니다.

## 실행 환경

루미 2.0에는 NVIDIA CUDA GPU, CUDA 지원 PyTorch와 CuPy가 필요합니다. 로컬에서는 `LUMI_B2_PYTHON`에 지정된 Python을, Colab에서는 워커를 시작할 Python을 기준으로 설치합니다. CUDA 버전은 해당 Python에서 `import torch; print(torch.version.cuda)`로 확인합니다.

- CUDA 12.x 환경은 `python -m pip install "cupy-cuda12x[ctk]"`를 사용합니다.
- CUDA 13.x 환경은 `python -m pip install "cupy-cuda13x[ctk]"`를 사용합니다.

호환되는 CuPy와 CUDA 도구가 이미 설치되어 있다면 기존 환경을 사용합니다. Windows 로컬에서는 웹플레이어의 `.venv/lumi12-deps/`에 따로 설치한 의존성도 루미 2.0를 실행할 때 읽습니다. [CuPy 설치 안내](https://docs.cupy.dev/en/stable/install.html)

Colab에서는 CUDA용 CuPy 설치를 마친 뒤 `LUMI-GPU.ipynb`에서 워커를 시작합니다. 웹 서버에서 루미 모델에 원격 워커를 사용하려면 `LUMI_B2_REMOTE=1`을 설정합니다.
