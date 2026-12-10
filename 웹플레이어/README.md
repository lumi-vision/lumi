# 웹플레이어 실행

## 로컬 서버

Windows와 Python 3.12 이상에서 이 폴더의 `start.cmd`를 실행합니다.
가상환경 생성과 웹 서버 패키지 설치 후 http://127.0.0.1:8765 에서 열립니다.
종료는 실행 창에서 Ctrl+C를 누르면 됩니다.

## 모델 분석 준비

`.env.example`을 `.env`로 복사해 필요한 값을 설정합니다. 기존 `.env`가 있으면 그대로 사용하세요.

| 실행 방식 | 설정 |
|---|---|
| 로컬 모델 | PyTorch 등 모델 의존성을 갖춘 Python의 절대 경로를 `LUMI_B2_PYTHON`에 지정 |
| 원격 모델 | `LUMI_B2_REMOTE=1`, `COLAB_API_URL`, `COLAB_API_TOKEN` 설정 |

웹 서버의 패키지만 설치한 상태에서는 모델 준비가 끝난 것이 아닙니다.
모델 환경은 [GPU 노트북](colab/LUMI-GPU.ipynb)과 [의존성 목록](colab/requirements.txt)을 참고하세요.
루미 1.2는 PyTorch·CuPy의 CUDA 실행 환경이 필요합니다.

FFmpeg 경로를 따로 지정할 때는 `LUMI_B2_FFMPEG_DIR`를 사용합니다.
장면 설명·챗봇은 [자막](../자동%20자막/README.md), [MCP](../MCP/README.md), [RAG](../RAG/README.md)의 설정을 따릅니다.
외부 API를 연결하면 해당 서비스의 사용량이 발생할 수 있습니다.

## 사용

영상을 업로드하고 모델을 선택해 분석합니다.
작업이 끝나면 재생바의 검출 구간을 확인하고, 원본과 보정본을 비교합니다.
화면만 확인하려면 `LUMI-preview.html`을 브라우저에서 열 수 있습니다. 분석 서버를 대신하는 파일은 아닙니다.

[기능·구조 설명](IMPLEMENTATION.md) · [검증 범위](VERIFICATION.md) ·
[배포](deploy/AWS.md) · [루미 1.2 보정 기준](colab/lumi12/README.md)
