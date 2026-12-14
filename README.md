# LUMI 웹플레이어 · Docker

영상에서 섬광과 반복 무늬를 찾고, 보정본을 같은 모델로 다시 검사합니다. 플레이어는 재검사를 통과한 보정본만 표시합니다.

**2026.12.15** · [Windows 포터블 패키지](https://github.com/lumi-vision/lumi-lab-kim-gwanuk/releases/tag/portable-2026-12-15) · [Docker 이미지와 체크섬](https://github.com/lumi-vision/lumi-lab-kim-gwanuk/releases/tag/docker-2026-12-15) · [공통 소스](https://github.com/lumi-vision/lumi-lab-kim-gwanuk/tree/code-review) · [이전 기록](https://github.com/lumi-vision/lumi-lab-kim-gwanuk/tree/e0d89d1f051363cb9764d75df8883c57ee7e0e3f)

## 컨테이너 구성

하나의 Linux 컨테이너에서 웹플레이어와 설명 서버를 실행합니다. 웹플레이어는 MCP 1.x를, 설명 서버는 별도 Python 환경에서 MCP 2.x를 사용합니다. 영상 분석은 CPU 기반 자식 프로세스가 담당합니다.

Compose는 웹 포트만 이 PC의 `127.0.0.1:8765`에 연결합니다. 설명 서버는 컨테이너 내부에서만 통신합니다. 업로드한 영상과 분석 결과는 `library` 볼륨에 보관합니다. [AWS 연동 구성](compose.aws.yaml)은 Windows 포터블과 같은 `resources/relay.json`을 읽기 전용으로 연결합니다. 이 파일은 비공개 배포본에만 들어 있습니다.

## AWS 장면 설명과 챗봇

분석과 감광은 PC에서 처리합니다. 온라인 장면 설명에는 구간별로 축소한 키프레임을 AWS 중계를 거쳐 OpenAI에 전송합니다. 지식 서버에는 질문과 해당 구간의 판정, 측정값, 관찰 내용을 전송합니다. 영상 파일 전체와 사용자 PC의 경로는 보내지 않습니다.

유효한 중계 설정이 있으면 사용자가 AWS에 로그인하거나 개인 API 키를 입력할 필요가 없습니다. 공개 이미지에는 중계 이용권과 로컬 논문 검색 색인이 포함되지 않습니다. 지식 서버의 색인에 없는 문헌은 원문 근거가 제한됩니다.

## 코드 구성

| 위치 | 역할 |
| --- | --- |
| [Dockerfile](Dockerfile) · [compose.yaml](compose.yaml) | Linux x86-64 CPU 이미지, 로컬 포트와 영상 저장 볼륨 |
| [docker](docker) | 웹·설명 서버 시작, 상태 검사와 라이브러리 구성 |
| [desktop](desktop) | Windows 전용 실행기 소스. Docker 이미지에서 제외 |
| [resources/apps/web_player](resources/apps/web_player) | 영상 보관함, 분석 요청, 재생 화면과 위험 구간 건너뛰기 |
| [resources/core/engine](resources/core/engine) | 모델 선택, 실행과 분석 결과 재사용 |
| [models](models) | R1 규칙 판정, R2 주파수 분석, DL 공간 패턴 검출과 감광 |
| [resources/core/explanation](resources/core/explanation) | 구간 판정의 출처 구분, 장면 설명, 자막과 답변 생성 |
| [resources/apps/mcp_server](resources/apps/mcp_server) · [resources/knowledge](resources/knowledge) | MCP 도구, 지식 그래프와 문헌 검색 |
| [resources/shared](resources/shared) · [resources/config](resources/config) · [resources/vendor](resources/vendor) | 공통 처리, 설정과 검출 기반 코드 |
| [relay](relay) | 온라인 설명 요청의 중계와 사용량 관리 |
| [tests](tests) | 마스크 적용 범위, 인물 보호, 재검사 실패 처리 검증 |

## 공간 패턴 감광

[영상 처리](models/b2_video.py)에서 [RegNetY](models/lumi11/vdcoreps/neural_pattern.py)가 반복 무늬를 검출하면 [영역 분할 모델](models/lumi11/partial/student.py)이 무늬의 위치를 추정합니다. [경계 보정](models/lumi11/partial/boundary.py)과 [인물 보호](models/lumi11/partial/person.py)를 거친 마스크에 따라 [픽셀별 밝기](models/lumi11/partial/natural.py)를 낮춥니다. [재검사](models/lumi11/partial/__init__.py)에서 무늬가 남으면 원본에서 보정 후보를 다시 만듭니다.

[판정 출처](resources/core/explanation/decision.py)는 규칙 기반 결과와 학습 모델 결과를 구분합니다. 장면 관찰과 별도 측정은 설명 자료로 쓰며 RegNetY의 내부 판정 근거로 단정하지 않습니다.

## 모델 검증 기록

CPU에서 영상 5편의 감광본을 생성하고 인코딩 후 7개 유형을 다시 검사했습니다. 아래 수치는 각 영상에서 공간 패턴으로 검출된 프레임 수와 원본 대비 평균 밝기입니다.

| 영상 | 원본 → 감광 후 | 밝기 유지율 | 재검사 |
| --- | ---: | ---: | --- |
| 1.mp4 | 518 → 0 | 5.3% | 통과 |
| 2.mp4 | 11 → 0 | 94.4% | 통과 |
| 6.mp4 | 598 → 125 | 64.3% | 미통과 |
| 9.mp4 | 2 → 0 | 85.3% | 통과 |
| 인크레더블 2 발췌 | 1 → 0 | 84.1% | 통과 |

1.mp4는 통과했지만 화면이 지나치게 어두워졌습니다. 6.mp4는 잔여 검출이 가장 적었던 후보의 수치이며 플레이어에서 보정본으로 제공되지 않습니다. 검출기 통과는 시청 안전을 보장하지 않습니다.

## 출처

- [기존 웹플레이어](https://github.com/lumi-vision/lumi/tree/260f170d66b916633f1df1e352bdd1b66d8964f6/웹플레이어) · [R1 및 공통 검출 코드](https://github.com/lumi-vision/lumi-lab-rockrovks/tree/8f70d413b7cece00bf310158c836dff6dc46359f) · [R2 기반 코드](https://github.com/lumi-vision/lumi-lab-hamsungdo/tree/885b3ea/core/engine/runner/lumi11) · [지식·설명 계층](https://github.com/lumi-vision/lumi-lab-hamsungdo/tree/feat/v3-knowledge-grounding)
- 무늬 분할 학습에는 [TextureSAM](https://github.com/Scientific-Computing-Lab/TextureSAM)이 생성한 의사 라벨과 합성 무늬를 사용했습니다. 인물 보호에는 [Torchvision](https://github.com/pytorch/vision)의 사전학습 LR-ASPP MobileNetV3를 고정하고 보정 모듈을 별도로 학습했습니다.
- [연구 근거](resources/knowledge/sources/hazard_research.json) · [문헌별 페이지 정보](resources/knowledge/sources/pdf_evidence.json). 논문 원문, 로컬 검색 색인, 인증 정보와 사용자 영상은 공개본에 포함하지 않았습니다.
