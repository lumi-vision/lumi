<picture>
  <source media="(prefers-color-scheme: dark)" srcset="웹플레이어/resources/apps/web_player/web/logo-dark.png">
  <img src="웹플레이어/resources/apps/web_player/web/logo-light.png" alt="LUMI" width="88">
</picture>

# LUMI

루미는 영상에서 빠른 깜박임과 반복 무늬를 찾아 해당 영역의 밝기와 색을 조절하는 영상 플레이어입니다. 원본과 보정본을 같은 시점에서 비교하거나, 위험 구간을 건너뛴 뒤 장면 설명을 자막으로 읽을 수 있습니다.

| Windows 64비트 | Mac · Apple Silicon | Mac · Intel |
| :---: | :---: | :---: |
| **[Windows 다운로드](https://github.com/lumi-vision/lumi/releases/latest/download/LUMI.zip)** | **[Apple Silicon 다운로드](https://github.com/lumi-vision/lumi/releases/latest/download/LUMI-macOS-arm64.zip)** | **[Intel 다운로드](https://github.com/lumi-vision/lumi/releases/latest/download/LUMI-macOS-x86_64.zip)** |

ZIP을 모두 풀고 Windows에서는 `LUMI.exe`, macOS 15 이상에서는 `LUMI.app`을 엽니다. Python과 FFmpeg는 앱에 포함되어 있습니다. [첫 실행 안내와 릴리스 기록](https://github.com/lumi-vision/lumi/releases)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/player.png">
  <img src="docs/player.gif" alt="루미에서 해와 초승달이 호수 너머로 차례로 떠올랐다 지는 모습을 재생하는 화면" width="100%">
</picture>

[보정 예시](#원본과-보정본) · [탐지 모델](#파일-분석과-보정-아키텍처) · [장면 설명](#장면-건너뛰기와-질문) · [코드 안내](#코드-안내)

영상 분석과 보정은 PC에서 실행됩니다. 챗봇과 자동 장면 설명은 한국 시간 **2027년 1월 31일 23시 59분**까지 공용 한도 내에서 로그인이나 API 키 입력 없이 제공됩니다. 이 기능은 요청에 따라 질문, 검출 정보, 검색 근거와 장면 설명용 축소 이미지를 AWS 중계를 거쳐 외부 AI 서비스로 전송합니다. 체험 종료 후에도 PC에서 분석과 보정을 사용할 수 있습니다.

## 원본과 보정본

| 원본 · 1.00초 | 규칙 기반 모델로 보정한 영상 · 1.00초 |
| :---: | :---: |
| ![하늘이 일시적으로 밝아진 프레임](docs/luminance-original.png) | ![같은 프레임에서 하늘의 밝기 변화를 줄인 결과](docs/luminance-corrected.png) |

호수 풍경의 하늘이 주기적으로 밝아지도록 만든 2초짜리 합성 영상입니다. 규칙 기반 모델은 원본의 0.08초부터 1.92초까지의 구간에서 휘도 플래시를 검출했습니다. 인코딩한 보정본을 같은 조건으로 다시 검사했을 때는 검출된 구간이 없었습니다.

## 광과민성과 영상

빛이 빠르게 깜박이거나 대비가 강한 무늬가 반복될 때, 일부 사람에게는 이런 시각 자극이 발작을 유발할 수 있습니다. 이를 [광과민성 뇌전증](https://www.epilepsy.com/what-is-epilepsy/seizure-triggers/photosensitivity)이라고 합니다.

공연 영상에서 조명이 빠르게 켜졌다 꺼지면 **휘도 플래시**를 검사합니다. 강한 빨간색이 반복해서 나타났다 사라지는 경우에는 **적색 플래시**를 살핍니다. 조명이 그대로여도 무대 뒤 전광판의 흑백 줄무늬처럼 한 화면 안에 밝고 어두운 부분이 반복되면 **공간 패턴**을 검사합니다.

무대 뒤의 줄무늬를 줄이려고 화면 전체를 어둡게 하면 앞에 선 사람의 얼굴과 옷도 함께 어두워집니다. 루미는 무늬가 나타나는 시점과 위치를 찾고, 해당 영역을 중심으로 밝기와 대비를 조절합니다.

## 파일 분석과 보정 아키텍처

[![원본 검사, 보정, 재검사와 장면 설명의 처리 흐름](docs/architecture.svg)](docs/architecture.svg)

두 모델은 [휘도·적색 플래시 검사](웹플레이어/models/lumi_common/temporal.py)를 공유합니다. 공간 패턴을 찾고 보정할 영역을 정하는 단계에서 방식이 달라집니다.

| 모델 | 공간 패턴 탐지 | 영역별 보정 |
| --- | --- | --- |
| [규칙 기반 탐지 모델](웹플레이어/models/R2/) | [주파수 분석](웹플레이어/models/R2/vdcoreps/spatial_stft.py)으로 여러 크기의 영상 조각에서 반복 주기, 방향, 밝기 대비와 면적을 구합니다. | [격자별 목표 밝기](웹플레이어/models/R2/adaptive_dimming.py)를 계산합니다. 위험이 남으면 유형에 따라 적색 채도를 낮추거나 가는 무늬의 대비를 완화합니다. |
| [딥러닝 기반 탐지 모델](웹플레이어/models/DL/) | [RegNetY 분류기](웹플레이어/models/DL/vdcoreps/neural_pattern.py)가 프레임마다 패턴 점수를 계산합니다. 임계값 이상인 프레임을 찾아 구간으로 묶습니다. | [경량 분할 모델](웹플레이어/models/DL/partial/student.py)이 픽셀별 무늬 확률을 구합니다. [인물](웹플레이어/models/DL/partial/person.py)과 [글자](웹플레이어/models/DL/partial/stripes.py)로 추정한 곳은 보정 강도를 줄입니다. |

### 보정본을 표시하는 조건

딥러닝 모델은 부분 감광 후에도 줄무늬가 검출되면 [재시도 조건](웹플레이어/models/DL/partial/natural.py)에 따라 밝은 줄과 어두운 줄의 대비를 더 줄입니다. 저채도 무늬가 화면 대부분을 차지하는 등 [복원 조건](웹플레이어/models/DL/partial/recovery.py)을 만족하면 밝기와 대비를 일부 되살려 다시 검사합니다. 복원본에서 위험이 재검출되면 앞서 통과한 파일을 유지합니다.

보정본 검증을 선택하면 [분석 엔진](웹플레이어/resources/core/engine/run.py)이 인코딩을 마친 영상 전체를 [다시 검사합니다](웹플레이어/models/b2_video.py). 이때 원본과 같은 모델과 검사 항목을 사용합니다. 전체 위험 판정이 해제되고 검출 구간과 항목별 검출 프레임이 모두 없어야 보정본을 표시합니다.

재검사 통과는 선택한 항목에서 추가 검출이 없었다는 뜻입니다. 개인별 시청 안전을 보장하지 않습니다. [실시간 화면 공유](웹플레이어/resources/apps/web_player/web/player/live.js)는 수신한 프레임을 처리하며 파일 전체를 재검사하지 않습니다.

## 장면 건너뛰기와 질문

재생 막대에는 위험도 곡선과 검출 구간이 표시됩니다. 구간을 선택하면 그 장면에 대한 질문이 입력창에 채워집니다.

[플레이어](웹플레이어/resources/apps/web_player/backend/pipeline_adapter.py)는 원본 검사 결과를 [MCP 서버](웹플레이어/resources/apps/mcp_server/main.py)에 보내 장면 설명을 미리 준비합니다. 건너뛰기 전에는 위험 유형과 남은 시간을 알리고, 이동한 뒤에 준비된 [설명 자막](웹플레이어/resources/core/explanation/subtitles.py)을 표시합니다.

[챗봇](웹플레이어/resources/apps/web_player/backend/hazard_chat.py)은 질문이 어느 영상과 모델, 구간에 관한 것인지 확인합니다. 판정 이유는 [검출 출처](웹플레이어/resources/core/explanation/decision.py)에 따라 구분하며, [지식 그래프](웹플레이어/resources/knowledge/graph/)와 [논문 검색](웹플레이어/resources/knowledge/rag/pdf_rag.py)에서 관련 근거를 찾습니다. 논문 검색은 AWS 지식 서버에서만 처리하며 Windows와 Mac 앱에는 검색 DB를 포함하지 않습니다. 분석 모델이 정해지지 않았다면 먼저 선택을 요청합니다. 문헌을 인용한 답변에서는 제목과 쪽수를 확인할 수 있습니다.

## 운영체제별 실행 코드

Windows는 WebView2를 초기화하지 못하면 기본 브라우저로 전환합니다. Mac은 Apple 공증을 받지 않아 첫 실행이 차단될 수 있습니다. 출처를 확인한 뒤 [Apple의 앱 열기 안내](https://support.apple.com/ko-kr/102445)를 참고하세요.

| 환경 | 시작 지점 | 화면과 서버 |
| --- | --- | --- |
| Windows x64 | [Lumi.cs](웹플레이어/desktop/Lumi.cs) · [Build.ps1](웹플레이어/desktop/Build.ps1) | [serve.py](웹플레이어/desktop/serve.py)가 로컬 서버를 시작하고 앱의 WebView2 창에서 플레이어를 엽니다. |
| macOS 15 이상 · Apple Silicon 및 Intel | [Launcher.swift](웹플레이어/desktop/mac/Launcher.swift) · [Info.plist](웹플레이어/desktop/mac/Info.plist) | [launch.py](웹플레이어/desktop/mac/launch.py)가 로컬 서버를 시작하고 실행기가 기본 브라우저로 플레이어를 엽니다. |

[Mac 빌드 설정](.github/workflows/macos.yml)은 Apple Silicon(`arm64`)과 Intel(`x86_64`)을 나눠 처리합니다. [runtime.sh](웹플레이어/desktop/mac/runtime.sh)가 실행 환경을 준비하고 [package.sh](웹플레이어/desktop/mac/package.sh)가 앱을 만듭니다. [smoke.py](웹플레이어/desktop/mac/smoke.py)는 테스트 영상으로 서버 기동과 두 모델의 분석·보정 결과를 확인합니다.

## 코드 안내

실행 코드는 [웹플레이어](웹플레이어/) 폴더에 있습니다. [전체 폴더 구조와 코드 출처](웹플레이어/README.md)

영상 한 편이 처리되는 순서대로 코드를 읽으려면 [분석 요청](웹플레이어/resources/core/engine/run.py) → [모델 선택과 보정본 재검사](웹플레이어/models/b2_video.py) → [검출 구간 전달](웹플레이어/resources/apps/web_player/backend/pipeline_adapter.py) → [경고와 장면 설명 조립](웹플레이어/resources/core/explanation/subtitles.py) 순으로 확인하세요.

| 경로 | 역할 |
| --- | --- |
| [desktop](웹플레이어/desktop/) · [웹 화면](웹플레이어/resources/apps/web_player/web/) · [서버](웹플레이어/resources/apps/web_player/backend/) | Windows·macOS 실행기, 영상 보관함, 재생 및 분석 요청 |
| [models](웹플레이어/models/) · [core/engine](웹플레이어/resources/core/engine/) | 공통 판정, 두 탐지 모델, 보정과 결과 관리 |
| [core/explanation](웹플레이어/resources/core/explanation/) · [knowledge](웹플레이어/resources/knowledge/) | 장면 설명, 판정 근거, 지식 그래프와 문헌 검색 |
| [relay](웹플레이어/relay/) | 온라인 요청 중계와 사용량 관리 |

최상위 [자동 자막](https://github.com/lumi-vision/lumi/tree/7eb6d3b037c0609ab1852ca51880e150a608ab80/%EC%9E%90%EB%8F%99%20%EC%9E%90%EB%A7%89), [MCP](https://github.com/lumi-vision/lumi/tree/7eb6d3b037c0609ab1852ca51880e150a608ab80/MCP), [RAG](https://github.com/lumi-vision/lumi/tree/7eb6d3b037c0609ab1852ca51880e150a608ab80/RAG) 폴더는 기능별 개발 기록입니다.
