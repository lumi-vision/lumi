# LUMI

루미는 영상에서 섬광과 반복 무늬를 찾아 밝기와 색을 조정합니다. 선택한 모델로 보정본을 다시 검사하고, 검출이 남은 보정본은 플레이어에서 제외합니다.

## 폴더 구조

```text
LUMI/
├── desktop/                 Windows·macOS 실행기와 로컬 서버
├── models/                  영상 분석과 보정
│   ├── R2/                  규칙 기반 탐지 모델 · 주파수 분석과 적응형 감광
│   └── DL/                  딥러닝 기반 탐지 모델 · RegNet 기반 공간 패턴 탐지
├── resources/
│   ├── apps/
│   │   ├── web_player/      재생 화면, 영상 보관함, 분석 요청
│   │   └── mcp_server/      장면 설명과 질의응답 도구
│   ├── core/
│   │   ├── engine/          모델 실행과 결과 관리
│   │   └── explanation/     장면 분석, 건너뛰기 자막, 답변 생성
│   ├── knowledge/           지식 그래프와 논문 검색
│   ├── config/              판정·설명 설정과 위험 유형 명칭
│   ├── shared/              공통 데이터 형식과 영상 처리 도구
│   └── vendor/              공통 위험 검출 코드
├── tools/                   GPU 검증과 CPU 사용량 제한
├── relay/                   AWS 중계와 API 사용량 관리
└── dependencies/            실행 환경별 의존성과 Python 경로
```

<details>
<summary>출처와 실행 환경</summary>

- 웹플레이어와 딥러닝 기반 탐지 모델의 기반 코드는 [lumi](https://github.com/lumi-vision/lumi/tree/260f170d66b916633f1df1e352bdd1b66d8964f6/웹플레이어), 이전 웹플레이어는 [lumi-lab-kim-gwanuk](https://github.com/lumi-vision/lumi-lab-kim-gwanuk/tree/d7b1e8783e96f77acc97c384ec9035110a48a298/웹플레이어)에서 가져왔습니다.
- 공통 검출 코드는 [lumi-lab-rockrovks](https://github.com/lumi-vision/lumi-lab-rockrovks/tree/8f70d413b7cece00bf310158c836dff6dc46359f), 규칙 기반 탐지 모델은 [lumi-lab-hamsungdo](https://github.com/lumi-vision/lumi-lab-hamsungdo/tree/885b3ea/core/engine/runner/lumi11)를 기반으로 합니다.
- [연구 근거](resources/knowledge/sources/hazard_research.json)와 [논문별 원문 위치](resources/knowledge/sources/pdf_evidence.json)를 기록했습니다. 논문 검색은 AWS 지식 서버에서 처리합니다. 저장소와 실행 파일에는 논문 원문이나 검색 색인을 포함하지 않습니다. 원문 재배포 조건은 문서별로 확인이 필요합니다.
- Windows x64 기준으로 CPython 3.13.18, WebView2 SDK 1.0.4370.26, Node.js 22.18.0, FFmpeg·FFprobe 9.0.2 Essentials, Visual C++ 런타임 14.51.36231을 사용했습니다.

</details>

## 딥러닝 기반 탐지 모델 보정

[부분 감광](models/DL/partial/natural.py) 후에도 검출된 줄무늬는 [대비 보정](models/DL/partial/stripes.py)으로 밝은 줄과 어두운 줄의 차이를 줄입니다. 인물과 글자로 추정한 영역은 보정 대상에서 최대한 제외합니다. 새 후보는 원본에서 생성한 뒤 인코딩한 파일 전체를 재검사합니다.

[GPU 검증 도구](tools/verify_gpu.py)는 한 번에 한 편씩 처리합니다. CUDA로 판별과 감광 연산을 수행하고, Windows 작업 개체를 통해 하위 인코더를 포함한 CPU 할당량을 5%로 제한합니다. 이 설정은 별도 검증 작업에만 적용됩니다.

온라인 설명에는 질문과 구간 정보, 장면 관찰에 필요한 축소 이미지가 사용됩니다. API 키는 중계 서버에서 관리하며 운영 접속 설정과 발급된 티켓은 저장소에 포함하지 않습니다.

공개 실행본은 `relay/public.json`을 `resources/relay.json`으로 패키징합니다. 공개 체험용 주소와 서버 공개키, 만료 시각만 담고 있으며 심사용 티켓과 구분됩니다. 두 중계의 사용량은 같은 한도에 합산됩니다.
