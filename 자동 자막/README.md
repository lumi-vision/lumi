# 루미 자동 자막

speech에는 다국어 Faster Whisper 음성 인식 모델을, scene에는 Qwen3-VL 장면 설명 모델을, runtime에는 Windows용 llama.cpp 실행 파일을 저장합니다.

웹플레이어의 **자막 → 자동 생성**은 음성을 로컬에서 전사해 WebVTT로 저장합니다. 위험 구간에서 **건너뛰기**를 누르면 위험 유형이 즉시 표시됩니다. 분석에 장면 설명이 없으면 로컬 모델이 해당 구간 프레임을 바탕으로 설명하며, 완성된 설명은 해당 분석 결과와 함께 저장됩니다.

모델과 실행 파일 출처는 [Faster Whisper Small](https://huggingface.co/Systran/faster-whisper-small), [Qwen3-VL-2B](https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF), [llama.cpp b12845](https://github.com/ggml-org/llama.cpp/releases/tag/b12845)입니다.

## 음성 자막 설정

웹플레이어의 `.env`에 다음 값을 추가합니다. CPU 설정은 초기 설치에서 사용할 수 있는 예시입니다. 모델 이름으로 설정하면 처음 전사할 때 Faster Whisper가 가중치를 받습니다.

```dotenv
SUBTITLE_HANDLER=subtitle_mcp.lecture_stt:transcribe
LUMI_STT_MODEL=small
LUMI_STT_DEVICE=cpu
```

## 장면 설명 자막 설정

1. Windows Vulkan 배포본 `llama-b12845-bin-win-vulkan-x64.zip`의 실행 파일과 DLL을 같은 `runtime` 폴더에 풉니다. [llama.cpp 배포 파일](https://github.com/ggml-org/llama.cpp/releases/tag/b12845)
2. `Qwen3-VL-2B-Instruct-Q8_0.gguf`와 `mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf`를 `scene` 폴더에 저장합니다. [Qwen 모델과 프로젝터](https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/tree/main)
3. 웹플레이어의 `.env`에 파일 경로를 입력하고 서버를 다시 시작합니다.

```dotenv
LUMI_SCENE_SERVER="../자동 자막/runtime/llama-server.exe"
LUMI_SCENE_MODEL="../자동 자막/scene/Qwen3-VL-2B-Instruct-Q8_0.gguf"
LUMI_SCENE_PROJECTOR="../자동 자막/scene/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf"
```
