# 루미 자동 자막

영상 속 대사를 자막으로 옮기고, 위험 구간을 건너뛴 뒤에는 놓친 장면을 자막으로 설명합니다.

speech에는 다국어 Faster Whisper 음성 인식 모델을, scene에는 Qwen3-VL 장면 설명 모델을, runtime에는 Windows용 llama.cpp 실행 파일을 저장합니다.

웹플레이어의 **자막 → 자동 생성**은 음성을 로컬에서 전사해 WebVTT로 저장합니다. 위험 구간에서 **건너뛰기**를 누르면 위험 유형이 즉시 표시됩니다. 분석에 장면 설명이 없으면 로컬 모델이 해당 구간 프레임을 바탕으로 설명하며, 완성된 설명은 해당 분석 결과와 함께 저장됩니다.

모델과 실행 파일 출처는 [Faster Whisper Small](https://huggingface.co/Systran/faster-whisper-small), [Qwen3-VL-2B](https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF), [llama.cpp b12845](https://github.com/ggml-org/llama.cpp/releases/tag/b12845)입니다.
