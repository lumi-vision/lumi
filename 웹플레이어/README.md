# LUMI Web Player

영상·모델 업로드, 모델 선택, 원본/처리 결과/비교 재생, 위험 구간 자막을 지원하는 웹플레이어입니다. 웹 화면과 API를 같은 서버에서 제공하므로 AWS에서 하나의 컨테이너로 실행할 수 있습니다.

## 폴더 배치

저장소를 클론하면 `웹플레이어`, `MCP`, `RAG`, `자동 자막`이 같은 상위 경로에 있습니다. 각 기능이 이 배치를 기준으로 연결됩니다. 자막 모델과 PDF 색인은 각 기능 폴더의 안내에 따라 준비할 수 있습니다.

## 바로 화면 보기

LUMI-preview.html을 브라우저에서 여세요. 별도 설치 없이 영상·모델 파일 선택과 재생을 사용할 수 있습니다. 이 화면에서 파일은 서버로 전송되지 않습니다. 새로고침하면 선택한 파일과 기록이 초기화됩니다. 위험 구간 표시는 서버에서 영상 분석을 완료하면 사용할 수 있습니다.

## 서버 실행

Python 3.12 이상이 필요합니다. Windows에서는 프로젝트 폴더의 start.cmd를 실행하세요. PowerShell을 사용한다면 start.ps1을 실행해도 됩니다. 최초 실행 때 전용 가상환경과 패키지를 준비합니다. 브라우저에서 http://127.0.0.1:8765 에 접속합니다.

직접 실행할 때:
1. python -m venv .venv
2. 가상환경 활성화
3. python -m pip install -r requirements.txt
4. .env.example을 .env로 복사하고 필요한 값을 설정
5. python -m uvicorn server.main:app --host 127.0.0.1 --port 8765 --workers 1

업로드한 영상, 모델, 자막, 결과와 작업 기록은 data 폴더에 저장됩니다. 최근 영상이나 영상 보관함에서 영상을 삭제하면 연결된 분석·자막 결과도 삭제됩니다. data 폴더를 지우면 기록도 지워집니다. 서버 재시작 시 미완료 작업은 중단된 상태로 표시합니다. 작업은 한 번에 하나씩 처리합니다.

## 구현된 기능

- 넓게 보기, 모바일 하단 메뉴, 밝은 반응형 화면
- 영상 드래그 앤 드롭, 최근 영상 보관함
- 재생/일시정지, 탐색, 음량, 배속, 전체 화면, 키보드 조작
- 모델 파일 업로드, 이름 지정, 모델별 선택 및 결과 구분
- 원본/처리 결과/비교 보기, 시간에 따른 영역 감광
- 위험 구간 자막 크기 조절과 API의 SRT·WebVTT 지원
- 검사 유형 선택, 원본 1회 검사, 보정본 재검사
- 실제 진행률, 처리 경과 시간, 예상 남은 시간, 작업 취소
- 코랩 HTTP 추론 서버 연동, 자막 MCP 클라이언트·서버
- 만료·서명이 있는 작업용 파일 주소, 업로드 크기 제한
- 공개 배포 시 암호 필수, 서버에 보관하는 외부 인증 키

분석 기능에 가짜 결과나 임의의 위험 점수는 넣지 않았습니다. 업로드만으로 모델 형식과 호환성이 검증되지는 않습니다.

## 모델 연결

코랩을 GPU 런타임으로 열고 colab/LUMI-GPU.ipynb의 셀을 실행합니다. 코랩의 이용 정책과 런타임 제한은 별도로 적용됩니다.

AWS 또는 외부에서 접근 가능한 서버에서 다음 환경변수를 설정합니다.

- LUMI_PUBLIC_URL: 웹플레이어의 HTTPS 주소
- COLAB_API_URL: 코랩 워커의 외부 HTTPS 주소
- COLAB_API_TOKEN: 코랩 워커와 동일한 비밀 키

브라우저에는 외부 API 주소나 비밀 키를 전달하지 않습니다. 코랩에는 LUMI_MEDIA_HOSTS로 웹플레이어의 정확한 호스트 이름을 허용해야 합니다.

기본 ONNX 실행기는 다음 조건만 지원합니다.

- 입력 1개와 출력 1개인 프레임별 이미지 변환 모델
- 입력/출력 NCHW RGB: [1, 3, H, W]
- float32 또는 float16 입력, float 이미지 출력
- 입력/출력 픽셀 범위가 둘 다 0~1 또는 둘 다 -1~1
- CUDAExecutionProvider 사용
- 일정한 프레임 속도(CFR)의 영상

입력 크기가 고정된 모델은 프레임을 해당 크기로 변환한 뒤 결과를 원래 해상도로 되돌립니다. 이 변환이 모델의 품질에 미치는 영향은 평가해야 합니다. 시간 축 입력, 여러 입력/출력, 탐지·분할 모델, 다른 정규화는 기존 추론 함수를 연결하세요. 가변 프레임 속도 영상은 먼저 CFR로 변환해야 합니다.

PT/PTH/KERAS/H5 파일도 업로드·보관·선택할 수 있지만 자동 실행하지 않습니다. 가중치만으로 모델 구조와 전처리를 알 수 없으므로 실행 코드가 필요합니다. 신뢰하지 않는 pickle 모델은 로드하지 않습니다.

## 기존 추론 코드 연결

코랩에 기존 코드를 둔 뒤 LUMI_CUSTOM_PREDICT=your_module:predict를 설정합니다. AWS에는 COLAB_CUSTOM_READY=1을 설정합니다. 서버를 다시 시작해야 환경변수가 반영됩니다.

함수는 input_path, weights_path, output_dir, model_id 키워드 인자를 받습니다. 반환 값은 아래 둘 중 하나입니다.

영상 반환:
{"kind":"video","output_path":"/.../output_dir/result.mp4"}

영역 반환:
{"kind":"regions","regions":[{"start":0.5,"end":1.5,"x":0.1,"y":0.1,"width":0.4,"height":0.4,"opacity":0.45}]}

위험 구간을 판정하는 모델은 같은 결과에 선택적으로 `danger_segments`를 포함할 수 있습니다. 예시:

```json
{"kind":"regions","regions":[],"danger_segments":[{"start":12.4,"end":15.1,"risk":"휘도 플래시","scene":"인물이 문을 열고 밖으로 나가는 장면"}]}
```

`start`와 `end`는 원본 영상 시작 기준 초이며, 종료 시각은 구간에 포함하지 않습니다. `risk`는 모델이 판정한 위험 유형이고 `scene`은 제공할 수 있을 때만 넣는 장면 설명입니다. 선택한 모델이 명시적으로 구간을 반환하면 위험 구간 시작 3초 전부터 구간이 끝날 때까지 영상 오른쪽에 건너뛰기 버튼이 표시됩니다. 버튼에는 위험 유형과 구간까지 남은 초가 표시됩니다. 버튼을 누르면 구간 끝으로 이동하고 분석 중에 준비된 장면 설명과 위험 유형을 영상 자막으로 보여줍니다. 구간 필드가 없거나 비어 있으면 평소대로 재생합니다. 감광 영역 `regions`는 이 기능의 판정 입력으로 사용하지 않습니다.

시간 단위는 초, 좌표와 크기는 원본 영상 대비 0~1 비율입니다. 출력 영상은 output_dir 안에 저장하고 원본과 같은 시간축을 유지해야 합니다. MP4는 브라우저에서 지원되는 코덱으로 인코딩해야 합니다. 기본 ONNX 실행기는 H.264와 AAC를 사용해 원본 오디오를 유지합니다.

## 기존 자막 기능 연결

SUBTITLE_HANDLER=your_subtitles:generate를 설정하고 해당 모듈을 서버에 설치하거나 복사합니다. 함수는 input_path, language, output_dir 키워드 인자를 받습니다.

허용하는 반환 형식:
- output_dir 안에 저장한 SRT 또는 VTT 파일의 경로
- {"vtt":"WEBVTT..."}
- [{"start":0.0,"end":1.2,"text":"안녕하세요"}]

MCP 서버는 이 함수를 generate_subtitles 도구로 감쌉니다. 웹 백엔드가 MCP 클라이언트로 호출합니다. 단순 SRT/VTT 변환 도구 convert_subtitles도 포함되어 있습니다.

동일 AWS 서버에서 기본 stdio 연결을 사용합니다. 외부 MCP 서버를 이미 운영하면 SUBTITLE_MCP_URL과 선택적으로 SUBTITLE_MCP_TOKEN을 설정하세요. 외부 서버도 generate_subtitles(source_url, language) 호출에 vtt 문자열을 반환해야 합니다. 외부 서버의 독립 배포·인증 구성은 이 기본 stdio 서버와 별도로 설정해야 합니다.

SUBTITLE_MEDIA_HOSTS에는 영상을 내려받을 서버 호스트를 설정합니다. 운영에서는 HTTPS를 사용하고 SUBTITLE_ALLOW_HTTP=0으로 설정하세요. 같은 컨테이너 내부에서만 접근하는 개발 설정은 127.0.0.1과 SUBTITLE_ALLOW_HTTP=1입니다.

## 검증

python -m pytest -q

파일 업로드·잘못된 형식 거부, 서명된 URL 검증, 모델별 결과 구분, 자막 시간 보존, 작업 취소와 실패, 인증, 실제 MCP subprocess 연결을 검사합니다. 테스트의 추론 대역은 서버 연결 계약만 검사하며 실제 딥러닝 추론 성능의 증거가 아닙니다.

이 작업 환경에서는 브라우저 자동화와 로컬 포트 접근이 막혀 화면 렌더링/실제 클릭 검증을 수행하지 못했습니다. ONNX GPU와 사용자 모델을 실제로 실행한 상태도 아닙니다. AWS 배포 전에는 실제 영상·모델로 재생, 결과 시간 동기화, 추론 지연, GPU 메모리를 검증하세요.

## 파일

- web/: 웹플레이어
- server/: API, 업로드, 작업 관리, 모델·자막 연결
- colab/: GPU 워커와 실행 노트북
- subtitle_mcp/: 기존 자막 함수를 연결하는 MCP 서버
- deploy/: AWS 실행 안내
- tests/: 서버·MCP 검증
- Dockerfile, compose.yaml: AWS 단일 인스턴스용 컨테이너 구성

## 소스 수정 후 미리보기 갱신

python tools/build_preview.py

소스 ZIP 다시 만들기: python tools/package_project.py

화면 코드는 web/index.html, web/styles.css, web/app.js에 있습니다. web/local.js는 서버 없이 여는 미리보기에서만 사용합니다.

## 첫 번째 모델 · 루미 1.0

로컬 서버의 모델 목록 첫 항목에서 루미 1.0을 선택합니다. B2는 가중치 업로드 없이 실행되는 내장 모델입니다. 검사 엔진은 GitHub의 Partial/B2 커밋 `8f70d413b7cece00bf310158c836dff6dc46359f`입니다.

로컬 엔진 용도로 파이썬 환경을 별도로 만들 수 있습니다. `웹플레이어` 폴더에서 실행합니다.

```powershell
python -m venv .venv-lumi
& '.\.venv-lumi\Scripts\python.exe' -m pip install torch "numpy>=1.26,<3" "opencv-python-headless>=4.10,<5" "pandas>=2.3,<3" "Pillow>=10,<13"
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

`.env`의 `LUMI_B2_PYTHON`에 방금 만든 `.venv-lumi\Scripts\python.exe`의 전체 경로를 입력합니다. FFmpeg와 ffprobe를 PATH에 두거나 설치 폴더를 `LUMI_B2_FFMPEG_DIR`에 지정합니다. CUDA를 사용하려면 장치에 맞는 Torch 설치 안내를 확인합니다. [PyTorch 설치](https://pytorch.org/get-started/locally/)

로컬에서는 웹 서버의 `LUMI_B2_PYTHON`에 Torch, OpenCV, NumPy, pandas, Pillow가 설치된 파이썬 경로를 지정합니다. 기존 별도 의존성 폴더는 `LUMI_B2_DEPS`에, FFmpeg와 ffprobe 폴더가 PATH에 없으면 `LUMI_B2_FFMPEG_DIR`에 지정합니다. 장치는 `LUMI_B2_DEVICE`로 지정하며 기본값은 자동입니다. Colab 쪽에서 실행하려면 B2를 포함한 소스 ZIP으로 워커를 띄운 뒤 웹 서버에서 `LUMI_B2_REMOTE=1`을 지정합니다.

원본은 SDR 고정 프레임률 영상이어야 합니다. B2의 프레임별 핵심 마스크 안에 선형 RGB 감광을 적용해 실제 감광률 0·10·20·30·40·50·60·70·80·90% 후보를 만듭니다. 마스크가 비어 있으면 같은 결과를 중복 생성하지 않고 0% 후보 한 개를 검사합니다. 각 H.264 후보를 같은 B2 설정으로 다시 검사합니다. 선택한 유형 전체가 미검출인 인코딩 파일을 보관합니다. 전체 후보를 인코딩하고 검사하므로 긴 영상은 처리 시간이 늘어납니다.

시청 설정에서 **검사할 위험 유형**을 선택합니다. 전체 선택이 기본입니다. 체크한 유형이 원본의 위험 구간과 보정본 재검사에 함께 적용됩니다. 여러 후보가 통과하면 검증을 통과한 최소 감광 후보가 보정본 탭에서 재생됩니다. 보정 영상의 오디오는 끝부분까지 유지하며, AAC는 원본 패킷을 그대로 복사합니다.

## 두 번째 모델 · 루미 1.1

모델 목록에서 루미 1.1을 선택합니다. `colab/lumi11/vdcoreps`에 동봉된 루미 1.1 기준 코드와 기본 설정으로 원본을 검사합니다. 1.1의 핵심 마스크 내부에서 기준 코드의 프레임별 가중치를 사용해 감광하고, 각 영상 후보도 같은 1.1 기준으로 재검사합니다. 분석 작업에 `lumi11-masks/masks.npz`, `intervals.csv`, `report.json`이 저장됩니다.

루미 1.1은 분석 작업 폴더의 `lumi11-masks`에 프레임별 마스크와 검출 구간을 저장합니다. 서버 안에서는 각 루미 버전을 별도 프로세스로 실행합니다.

## 부분 감광 시연

동봉된 버전의 워커를 시작하고 AWS에 연결하면 처리 모델 목록에 **루미 부분 감광 · ROI 1.2**가 나타납니다. 영상을 선택하고 분석을 시작한 뒤 비교 보기를 누르세요. 기존 프로젝트의 시간·공간 주파수 ROI 분석과 영역별 프레임 보정을 사용하며, 별도 가중치 없이 워커의 CPU에서 실행합니다. 업로드한 이미지 변환 ONNX는 기존 CUDA 실행기를 사용합니다. 위험 점수 8개를 출력하는 분류 체크포인트는 이미지 변환 ONNX 입력으로 사용할 수 없습니다.

Windows에서 기본 8765 포트를 다른 프로그램이 사용하면 명령 프롬프트에서 UVICORN_PORT를 빈 포트로 지정한 뒤 start.cmd를 시작하세요.

## 자막 API에서 기존 강의 STT 사용

자막을 실행할 MCP 환경에 faster-whisper==1.2.1을 설치하고 SUBTITLE_HANDLER=subtitle_mcp.lecture_stt:transcribe 를 지정하세요. 웹 서버에서 stdio MCP를 실행하면 웹 서버의 파이썬에 설치합니다. 별도 MCP 서비스를 쓰면 해당 서비스에 설치합니다. 기존 lecture_stt_enhanced.py의 기본 전사 설정(large-v3-turbo, beam size 5, VAD, 이전 문맥 사용)을 사용하고 각 구간의 start/end/text를 VTT로 변환합니다. LUMI_STT_MODEL에는 faster-whisper 모델 이름 또는 CTranslate2 모델 폴더를 지정할 수 있습니다. 기본 장치는 CUDA이며 CPU에서는 LUMI_STT_DEVICE=cpu로 설정합니다. 모델 이름을 쓰는 경우 첫 실행에 가중치를 내려받을 수 있어야 합니다.

기존 강의 STT가 별도 파이썬에 설치되어 있으면 LUMI_STT_PYTHON에 해당 인터프리터의 절대 경로를 지정하세요. MCP가 영상과 언어를 이 환경에 전달합니다.


## 위험 구간 챗봇

웹플레이어 오른쪽 챗봇에서 위험 유형을 질문하면 로컬 MCP의 `ask_hazard_question` 도구가 한성도 저장소의 위험 유형 지식그래프와 근거 카드를 검색합니다. 같은 MCP에서 `get_hazard_type_explanations` 도구도 사용할 수 있습니다. 상위 폴더의 MCP는 도구 서버를, RAG는 검색 코드와 근거 데이터를 담고 있습니다. 독립 실행 방법은 MCP 폴더의 README에서 확인할 수 있습니다.

‘이 장면은 왜 위험해요?’는 현재 재생 시각과 선택한 모델에서 저장한 검출 유형을 확인합니다. 비교 보기에서는 왼쪽 원본에 해당합니다. 근거 카드의 구현 기준은 한성도 저장소의 설명이며, 웹플레이어가 저장하는 판정 기록은 유형과 시작·종료 시각을 포함합니다.

근거 카드와 PDF 원문 검색은 API 키 없이 작동합니다. 같은 상위 폴더의 `RAG/pdf_rag`에 색인이 있으면 웹플레이어가 자동으로 사용합니다. 다른 위치의 색인은 `LUMI_PDF_RAG_DIR`로 지정합니다. 답변에 사용한 PDF는 ‘참고 자료’에서 문서명과 실제 PDF 쪽을 볼 수 있고, 인쇄 쪽 번호가 다르면 함께 표시합니다. 새 색인을 만들 때는 RAG 폴더 README의 명령을 사용합니다.

답변 생성에는 OpenAI Responses API를 사용합니다. 서버 환경에 `OPENAI_API_KEY`를 지정하거나 `LUMI_OPENAI_ENV_FILE`에 해당 키가 들어 있는 로컬 .env 파일의 경로를 지정합니다. 기본 모델은 `gpt-4.1-mini`이며 `LUMI_OPENAI_MODEL`로 설정할 수 있습니다. OpenAI에는 질문과 검색한 근거, 관련 위험 유형을 전달합니다. 영상과 프레임은 전송하지 않습니다. 기존 일일 한도는 `LUMI_HAZARD_CHAT_DAILY_REQUESTS`로 설정하며 기본값은 30회입니다. 키가 없거나 생성에 실패하면 근거 카드 답변을 표시합니다.

원본 코드는 [lumi-lab-hamsungdo 리비전 3e41168](https://github.com/lumi-vision/lumi-lab-hamsungdo/tree/3e411686c7ae44f06cbfa6a7576d9a8349f35775)을 사용했습니다.

## 건너뛰기 장면 자막

건너뛰기 버튼에는 위험 유형과 남은 시간을 표시합니다. LUMI_SCENE_SERVER, LUMI_SCENE_MODEL, LUMI_SCENE_PROJECTOR로 연결된 로컬 모델은 원본 위험 구간이 검출된 뒤 감광 후보를 재검사하는 동안 대표 프레임의 장면 설명을 생성해 분석 결과에 저장합니다. 구간을 건너뛴 뒤 저장된 장면 설명과 위험 유형이 자막으로 표시됩니다.
