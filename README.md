<picture>
  <source media="(prefers-color-scheme: dark)" srcset="웹플레이어/resources/apps/web_player/web/logo-dark.png">
  <img src="웹플레이어/resources/apps/web_player/web/logo-light.png" alt="LUMI" width="88">
</picture>

# LUMI 웹플레이어

영상에서 빠른 점멸과 반복 무늬를 찾아 표시합니다. 원본과 보정본을 같은 시점에서 비교하거나, 검출 구간을 건너뛰고 자막으로 놓친 장면을 확인할 수 있습니다.

**[Windows x64](https://github.com/lumi-vision/lumi/releases/latest/download/LUMI.zip)**　·　**[Mac Apple Silicon](https://github.com/lumi-vision/lumi/releases/latest/download/LUMI-macOS-arm64.zip)**　·　**[Mac Intel](https://github.com/lumi-vision/lumi/releases/latest/download/LUMI-macOS-x86_64.zip)**　·　[릴리스 기록](https://github.com/lumi-vision/lumi/releases)

압축을 풀고 Windows에서는 `LUMI.exe`, macOS 15 이상에서는 `LUMI.app`을 엽니다. 맥에서는 기본 브라우저로 플레이어가 열립니다. Apple 공증을 받지 않아 처음 열 때 차단될 수 있습니다. 출처를 확인한 뒤 [Apple의 앱 열기 안내](https://support.apple.com/ko-kr/102445)를 참고하세요.

![예시 영상이 재생 중인 LUMI 화면. 영상 아래에 원본·보정본·비교 보기 탭이 있고 오른쪽에 장면 질문 창이 있다.](docs/player.png)

> **공개 체험** · 챗봇과 자동 장면 설명은 한국 시간 2026년 12월 22일 23시 59분까지 공용 한도 내에서 로그인이나 API 키 입력 없이 제공됩니다. 온라인 기능은 질문, 검출 정보, 검색한 근거와 장면 설명에 필요한 축소 이미지를 요청에 따라 AWS 중계를 통해 외부 AI 서비스로 전송합니다. 영상 분석과 보정은 PC에서 실행되며 체험 종료 후에도 사용할 수 있습니다.

## 광과민성과 영상

빛이 빠르게 깜박이거나 대비가 강한 무늬가 반복될 때, 일부 사람에게는 이런 시각 자극이 발작을 유발할 수 있습니다. 이를 [광과민성 뇌전증](https://www.epilepsy.com/what-is-epilepsy/seizure-triggers/photosensitivity)이라고 합니다.

공연 영상을 예로 들면, 무대 조명이 켜졌다 꺼지는 장면과 뒤편 전광판에 흑백 줄무늬가 떠 있는 장면은 서로 다른 방식으로 살펴봐야 합니다.

- **시간에 따른 변화** · 여러 프레임을 비교해 밝기가 오르내리는 **휘도 플래시**와 강한 빨간색이 나타났다 사라지는 **적색 플래시**를 찾습니다. 변화의 크기와 빈도, 화면에서 차지하는 면적을 함께 봅니다.
- **화면 안의 반복** · 조명이 그대로여도 밝고 어두운 줄이 촘촘히 번갈아 나타날 수 있습니다. 이런 **공간 패턴**은 한 프레임 안에서도 찾을 수 있습니다.

보정한 영상은 인코딩을 마친 뒤 같은 기준으로 다시 검사합니다. **재검사 통과**는 선택한 항목에서 더 이상 검출되지 않았다는 뜻입니다. 개인별 시청 안전을 보장하지 않습니다.

## 왜 부분 보정인가

무대 뒤의 줄무늬를 줄이려고 화면 전체를 어둡게 하면 앞에 선 사람의 얼굴과 옷도 함께 어두워집니다. 루미는 먼저 **무늬가 나타나는 시점**을 찾고, 해당 프레임에서 **보정할 영역**을 정합니다. 검출 구간이 가까워지면 위험 유형과 남은 시간을 알려 시청자가 건너뛸 수 있게 합니다.

- **재생과 비교** · 재생 막대에 위험도 곡선과 검출 구간을 표시합니다. 구간을 선택하면 해당 장면에 대한 질문이 입력창에 작성됩니다.
- **건너뛰기** · 건너뛰기 전에는 위험 유형을 알립니다. 이동 후에는 건너뛴 이유를 먼저 표시하고 준비된 장면 설명을 덧붙입니다.
- **실시간 공유** · [공유 화면 처리](웹플레이어/resources/apps/web_player/web/player/live.js)는 전달받은 프레임에서 점멸과 반복 무늬를 분석하고 감광과 적색 보정을 적용합니다. 실시간 미리보기는 파일 전체를 재검사하지 않습니다.

## 파일 분석과 보정 아키텍처

원본에서 검출한 구간을 두 경로에서 사용합니다. 보정 경로는 영상의 어느 부분을 얼마나 바꿀지 정하고, 설명 경로는 원본의 어떤 특징이 판정에 영향을 주었는지 살펴봅니다.

[![원본 검사부터 보정본 재검사, 판정 출처별 근거 검색과 장면 설명까지의 처리 흐름](docs/architecture.svg)](docs/architecture.svg)

### 두 모델의 차이

두 모델 모두 [시간에 따른 변화](웹플레이어/models/lumi_common/temporal.py)를 바탕으로 휘도와 적색 플래시를 검사합니다. 공간 패턴을 찾는 방식과 보정 영역을 정하는 방식이 다릅니다.

| 모델 | 공간 패턴 탐지 | 보정 |
| --- | --- | --- |
| [규칙 기반 탐지 모델](웹플레이어/models/R2/) | [주파수 분석](웹플레이어/models/R2/vdcoreps/spatial_stft.py)으로 여러 크기의 영상 조각에서 반복 주기, 방향, 밝기 대비와 면적을 구합니다. | [격자별 목표 밝기](웹플레이어/models/R2/adaptive_dimming.py)를 계산합니다. 위험이 남으면 유형에 따라 적색 채도를 낮추거나 가는 무늬의 대비를 완화합니다. |
| [딥러닝 기반 탐지 모델](웹플레이어/models/DL/) | [RegNetY 분류기](웹플레이어/models/DL/vdcoreps/neural_pattern.py)가 프레임마다 패턴 점수를 계산합니다. 임계값 이상인 프레임을 찾아 구간으로 묶습니다. | [경량 분할 모델](웹플레이어/models/DL/partial/student.py)이 픽셀별 무늬 확률을 구합니다. [인물](웹플레이어/models/DL/partial/person.py)과 [글자](웹플레이어/models/DL/partial/stripes.py)로 추정한 곳은 보정 강도를 줄입니다. |

### 보정본을 보여 주는 조건

딥러닝 모델은 부분 감광 후에도 줄무늬가 검출되면 [재시도 조건](웹플레이어/models/DL/partial/natural.py)에 따라 밝은 줄과 어두운 줄의 대비를 더 줄입니다. 저채도 무늬가 화면 대부분을 차지하는 등 [복원 조건](웹플레이어/models/DL/partial/recovery.py)을 만족하면 밝기와 대비를 일부 되살려 다시 검사합니다. 복원본에서 위험이 재검출되면 앞서 통과한 파일을 유지합니다.

[최종 재검사](웹플레이어/models/b2_video.py)는 원본과 같은 모델과 검사 항목을 사용합니다. 전체 위험 판정이 해제되고, 검출 구간이 비어 있고, 검사한 모든 유형에 검출 프레임이 없어야 통과합니다.

## 장면 설명과 질문

[플레이어](웹플레이어/resources/apps/web_player/backend/pipeline_adapter.py)는 원본 검사 기록을 [MCP 서버](웹플레이어/resources/apps/mcp_server/)에 넘겨 건너뛰기 전에 설명을 준비합니다. [설명 모듈](웹플레이어/resources/core/explanation/)은 검출 출처를 구분하고, 장면을 충분히 확인할 수 없으면 정보가 부족하다고 알립니다.

- **“왜 이 장면을 검출했나요?”** · [질문 처리](웹플레이어/resources/apps/web_player/backend/hazard_chat.py)는 영상과 분석 모델, 구간을 대조합니다. 모델을 정하지 않았다면 먼저 선택을 요청합니다.
- **“어떤 기준을 쓰나요?”** · [지식 그래프](웹플레이어/resources/knowledge/graph/)에서 해당 모델의 기준과 연구 근거를 찾고, [PDF 검색](웹플레이어/resources/knowledge/rag/pdf_rag.py)으로 관련 문헌 구절을 찾습니다. 인용한 문헌의 제목과 쪽수를 확인할 수 있습니다.

## 저장소 안내

현재 플레이어의 [폴더 구조와 코드 출처](웹플레이어/README.md)는 웹플레이어 폴더에 정리했습니다.

| 경로 | 역할 |
| --- | --- |
| [desktop](웹플레이어/desktop/) · [웹 화면](웹플레이어/resources/apps/web_player/web/) · [서버](웹플레이어/resources/apps/web_player/backend/) | Windows·macOS 실행기, 영상 보관함, 재생 및 분석 요청 |
| [models](웹플레이어/models/) · [core/engine](웹플레이어/resources/core/engine/) | 공통 판정, 두 탐지 모델, 보정과 결과 관리 |
| [core/explanation](웹플레이어/resources/core/explanation/) · [knowledge](웹플레이어/resources/knowledge/) | 장면 설명, 판정 근거, 지식 그래프와 문헌 검색 |
| [relay](웹플레이어/relay/) | 온라인 요청 중계와 사용량 관리 |

최상위 [자동 자막](자동%20자막/), [MCP](MCP/), [RAG](RAG/) 폴더는 기능별 개발 기록입니다. 현재 배포본의 구현은 위 표의 웹플레이어 경로에서 확인할 수 있습니다.
