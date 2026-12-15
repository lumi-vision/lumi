# LUMI V3 AWS 배포 인수인계서 (`AWS_DEPLOYMENT_HANDOFF`)

- **작성일:** 2026-12-15
- **기준 브랜치:** `feat/v3-model-integration` (`lumi-lab-kim-gwanuk@f723815` 기반)
- **대상:** AWS Lambda 중계 및 Sydney 원격 지식 서버(`op="knowledge"`) 운영·배포 담당자
- **AuraDB 상태 (2026-12-15 실이관·검증 완료):**
  - 실 AuraDB 3엔진·9유형 이관 완료: **400노드 · 717관계 · 18제약** (비표시/교차 `0/0/0`)
  - 최종 `state_hash`: `b524db73cd32e8ca7fa72bb2d78c7ff489b79a1ea0a0ccd2147c5c1ca3e8f591`
  - `KnowledgeSet.source_digest`: `6fb7454c4d6b39bdea39cece737bce74c83670bf3f72ab6609fec477791e64a8`
  - 2회차 멱등성(쓰기 0건), 학술 문헌(34 Claim · 43 Passage · 9 Document · 6 RiskReason · 112 관계) 0건 변경, R1/R2/DL·O07/O08/O09·특징 기반 연구 근거 및 45청크 `evidence.sqlite3` 실조회 검증 완료.
  - 이제 AWS 담당자가 아래 절차에 따라 Lambda 중계 및 원격 지식 서버를 배포할 수 있는 상태다.

---

## 1. AWS 측 수정·반영 대상 파일

### 1.1 AWS Lambda OpenAI 중계 (`relay/`)
| 파일 | 반영 내용 |
|---|---|
| `relay/prompts.py` | `SCENE_SYSTEM_PROMPT`를 V3 `vlm/base.py`(단색 밝기 환각 방지·반복 무늬 미식별 지침)와 동기화. `VISUAL_FEATURE_IDS`, `OBSERVATION_SYSTEM_PROMPT`, strict `OBSERVATION_SCHEMA`(`text`, `low_info`, `confirmed_feature_ids`) 추가. |
| `relay/handler.py` | `scope()`에 `op == 'pattern_observation'` 분기 추가(`1 <= len(pics) <= 3`, `strict: True` JSON 스키마). 기존 `scene_description`, `skip_subtitle`, `caption`, `chat_answer` 호환 유지. |

> **호환성 주의:** 클라이언트(`resources/core/explanation/vlm/openai_backend.py`)가 정적/딥러닝 공간 패턴 관찰 시 `op="pattern_observation"`을 전송한다. Lambda에 수정된 `relay/handler.py`·`relay/prompts.py`가 배포되지 않으면 중계 서버가 HTTP 422를 반환한다.

### 1.2 AWS 원격 지식 서버 (`op="knowledge"`, `aws_knowledge.py` 호출 대상)
> 원격 지식 서버 핸들러 소스는 공개 GitHub 저장소에 포함되어 있지 않으므로, AWS 운영 코드에 아래 런타임 계층 변경을 동일하게 반영해야 한다.

| 파일 | 반영 내용 |
|---|---|
| `resources/knowledge/graph/graph.py` | `_load()`에서 `config/knowledge.seed.json` 자동 우선 로드 제거 → 운영 런타임은 **Neo4j 단일 지식 원본(`Neo4jKnowledgeGraph`)**만 사용. |
| `resources/knowledge/graph/neo4j_backend.py` | 접속 설정 우선순위를 **1) 프로세스/컨테이너 환경변수(`os.environ`) → 2) `APP_ROOT/.env`**로 정비하고, 구형 `LUMI_KG_BACKEND=json` 거부 유지. |
| `resources/core/explanation/vlm/openai_backend.py` | 서버가 VLM 호출을 공유하는 경우 `observe_pattern`의 `schema_name="pattern_observation"` 동기화. |
| `resources/knowledge/sources/{kg_mapping.yaml,kg_snapshot.json}`, `resources/config/knowledge.seed.json` | 오프라인 검증 기준선 동기화(`metric:pattern_drift_hz.text` = `무늬 위상 이동 속도(루미 R2만 기록)`, `source_digest` = `6fb7454c4d6b39bdea39cece737bce74c83670bf3f72ab6609fec477791e64a8`). 런타임 로드는 비활성화됨. |

---

## 2. 환경변수 및 비밀 보관 원칙

### 2.1 AWS 원격 지식 서버 필수·선택 환경변수
| 변수명 | 필수 | 설명 / 기본값 |
|---|---|---|
| `NEO4J_URI` | 필수 | `neo4j+s://<인스턴스>.databases.neo4j.io` (AuraDB 접속 주소) |
| `NEO4J_USERNAME` | 필수 | Neo4j 계정명 (`NEO4J_USER`도 지원, 같은 출처에서 `NEO4J_USERNAME` 우선) |
| `NEO4J_PASSWORD` | 필수 | Neo4j 비밀번호 (AWS Secrets Manager / SSM Parameter Store `SecureString`으로만 주입) |
| `NEO4J_DATABASE` | 선택 | 미지정 시 `neo4j` |
| `LUMI_PDF_RAG_DIR` | 권장 | 서버 내 PDF 색인 디렉터리 절대 경로 (미지정 시 `<APP_ROOT>/data/hazard_subtitles/pdf_rag`) |
| `LUMI_KG_BACKEND` | 금지(`json`) | 미설정 또는 `neo4j`만 허용 (`json` 설정 시 `KGBackendError`로 즉시 중단) |

### 2.2 우선순위 및 보안 경계
1. **환경변수 우선순위 (`neo4j_backend.py`):** `1) 프로세스/컨테이너 환경변수(os.environ)` > `2) APP_ROOT/.env`.
2. **읽기 전용 세션 vs DB 계정 권한 구분:**
   - 애플리케이션(`neo4j_backend.py`)은 `default_access_mode="READ"` 읽기 전용 세션과 고정 조회 Cypher 5종만 실행한다.
   - 그러나 **Neo4j AuraDB Free 티어는 DB 수준의 별도 읽기 전용 계정(RBAC / `CREATE USER`)을 지원하지 않으며**, 위 자격 증명은 DB 관리자 권한을 가진다.
   - 따라서 `NEO4J_*` 자격 증명은 **AWS 서버 측 비밀 저장소(SSM Parameter Store / Secrets Manager)에만 보관**하고, 클라이언트 배포본·`resources/relay.json`·공개 GitHub·공개 Docker 이미지에는 절대 포함하지 않는다.
3. **AuraDB Free 일시 정지 유의:** 3일 이상 유휴 시 AuraDB Free 인스턴스가 일시 정지되므로, 운영/심사 기간 중 주기적 읽기 헬스체크 또는 콘솔 상태 확인이 필요하다.

---

## 3. PDF 색인 및 ONNX 임베딩 에셋 배치 경로

- **전달 묶음 위치(팀 내부 전용, Git/공개 이미지 제외):**
  `pdf_rag_delivery/pdf_rag/`
  - `evidence.sqlite3` — 45청크 · 8문서 · `PDF-W79-14-1` 포함(`cards: ["W79-10"]`, `rules: []`), SHA-256 `eb7bf567ee1f6596050c79694923640a5b319714e852b8268771f3d3e051bcc9`
  - `assets/model_quantized.onnx` — SHA-256 `f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193`
  - `assets/tokenizer.json` — SHA-256 `0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39`
- **배치 경로:**
  | 환경 | 배치 경로 | 비고 |
  |---|---|---|
  | AWS 원격 지식 서버 | `$LUMI_PDF_RAG_DIR/` (또는 `<APP_ROOT>/data/hazard_subtitles/pdf_rag/`) | `evidence.sqlite3`와 같은 폴더에 `assets/` 필수 동반 배치 (읽기 전용 볼륨/레이어 권장) |
  | Docker 컨테이너 (로컬) | `/opt/lumi/data/hazard_subtitles/pdf_rag/` | `library` 볼륨 또는 `LUMI_PDF_RAG_DIR` 읽기 전용 바인드 마운트 |
  | Windows 포터블 / 로컬 | `<APP_ROOT>/data/hazard_subtitles/pdf_rag/` | `APP_ROOT`는 `resources/` 상위 폴더 |
- **의존성 확인:** AWS 지식 서버 Python 런타임에 `neo4j==6.4.1`, `onnxruntime`, `tokenizers`, `numpy`가 설치되어 있어야 `retrieve_feature_passages()` 및 `encode_query()`가 정상 동작한다.

---

## 4. 권장 배포 순서

1. **선행 조건 확인 (Neo4j AuraDB — 2026-12-15 완료):**
   - AuraDB가 최신 3엔진·9유형 스키마(**400노드 · 717관계**, 최종 `state_hash` `b524db73cd32e8ca7fa72bb2d78c7ff489b79a1ea0a0ccd2147c5c1ca3e8f591`, `source_digest` `6fb7454c4d6b39bdea39cece737bce74c83670bf3f72ab6609fec477791e64a8`)로 이관 및 2회차 쓰기 0건 검증을 마쳤다. 배포 전 AuraDB Free 인스턴스가 일시 정지 상태가 아닌지만 확인한다.
2. **AWS 비밀 저장소 설정:**
   - SSM Parameter Store / Secrets Manager에 `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` 등록(로그·응답 출력 금지) 및 `LUMI_KG_BACKEND=json` 제거 확인.
3. **AWS 원격 지식 서버 배포 (`op="knowledge"`):**
   - `pdf_rag/`(`evidence.sqlite3` + `assets/`)를 비공개 서버 볼륨에 배치하고 SHA-256 검증.
   - `graph.py`·`neo4j_backend.py` 반영 코드 배포 및 `LUMI_PDF_RAG_DIR` 설정.
4. **AWS Lambda OpenAI 중계 배포 (`relay/`):**
   - 수정된 `relay/handler.py`·`relay/prompts.py`를 Lambda 함수에 배포(기존 `TABLE`, `PARAM`, X25519 키·예산 설정 유지).
5. **클라이언트/Docker 배포:**
   - 위 3·4단계 검증 통과 후 `feat/v3-model-integration` 기반 클라이언트/Docker 배포본 반영.

---

## 5. 배포 후 검증 방법

1. **Lambda 중계 헬스 및 `pattern_observation` 검증:**
   - `GET /health` → HTTP 200 (`lumi-relay-v1`).
   - 암호화 중계 요청으로 `op="scene_description"`(기존 호환)과 `op="pattern_observation"`(반복 무늬 샘플 프레임 1장) 각 1회 호출 → HTTP 200 및 응답 JSON에 `text`, `low_info`, `confirmed_feature_ids` 포함 확인.
2. **AWS 지식 서버 Neo4j 단일 연결 검증:**
   - 서버 내 `resources/config/knowledge.seed.json`이 있더라도(또는 제거 상태에서) `load_knowledge_graph()`가 `Neo4jKnowledgeGraph`를 반환하는지 확인.
   - `engines()` 결과에 `lumi-1.0`(루미 R1)·`lumi-r2`(루미 R2)·`lumi-1.1`(루미 DL) 3개 엔진 확인.
   - `kg_trace("정적 공간 패턴", "lumi-1.0")`, `kg_trace("동적 공간 패턴", "lumi-r2")`, `kg_trace("공간 패턴", "lumi-1.1")`, `feature_evidence("정적 공간 패턴", ["repetition", "pattern_area", "luminance_contrast"])` 정상 반환 확인.
3. **AWS 지식 서버 45청크 PDF RAG 검증:**
   - `Decision.LEARNED` 모의 구간(`confirmed_feature_ids=["repetition", "pattern_area"]`)으로 `op="knowledge"` 질의 시 `PDF-W79-14-1`이 특징 경로로 인용되고 일반 검색 `rules: []` 격리가 유지되는지 확인.
   - `retrieve(..., ["공간 패턴"])` (`O09`)에서 `missing == []` 확인.
4. **장애 격리 및 비-JSON 폴백 검증:**
   - 원격 지식 서버 미도달 시 클라이언트가 로컬 파이프라인으로 폴백하되 `knowledge.seed.json`을 암묵 로드하지 않고 Neo4j 미설정 오류(`KGBackendError`)를 정상 구분 표시하는지 확인.
