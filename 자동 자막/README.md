# 루미 자동 자막

영상 속 대사를 자막으로 옮기고, 위험 구간을 건너뛴 뒤에는 놓친 장면을 자막으로 설명합니다.

음성은 Faster Whisper로 전사해 WebVTT로 저장합니다. 장면 설명은 Qwen3-VL이 위험 구간의 대표 프레임을 바탕으로 생성하며, 완성된 자막은 해당 영상의 분석 결과와 함께 보관합니다.

모델과 실행 파일 출처는 [Faster Whisper Small](https://huggingface.co/Systran/faster-whisper-small), [Qwen3-VL-2B](https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF), [llama.cpp b12845](https://github.com/ggml-org/llama.cpp/releases/tag/b12845)입니다.
