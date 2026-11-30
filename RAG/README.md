# 루미 위험 구간 RAG

`hazard_rag/chat.py`는 질문에 맞는 위험 유형과 근거 카드를 검색합니다. `hazard_rag/config`에 한성도 저장소의 유형 정의, 연구 자료와 PDF 판본 목록이 있습니다. PDF 원문 색인 없이도 로컬 근거 카드로 답합니다.

웹플레이어는 이 폴더의 `pdf_rag` 색인을 자동으로 읽습니다. 별도 위치는 서버 환경의 `LUMI_PDF_RAG_DIR`로 지정합니다. 원문과 임베딩 모델은 색인 폴더에 저장됩니다.

기본 색인은 ITU-R BT.1702-3의 등록 판본과 Wilkins·Emmett·Harding 논문의 저자 공개 원고를 사용합니다. Wilkins 저널 출판본을 추가하면 해당 판본의 페이지를 사용합니다. Jordan·Vanderheiden과 Fisher 연구의 원문은 한성도 목록과 해시가 일치하는 PDF를 확보한 뒤 추가할 수 있습니다.

색인을 만들려면 웹플레이어 가상 환경을 설치한 뒤 이 폴더에서 다음 명령을 실행합니다. 등록된 기본 PDF와 임베딩 모델을 원본 배포처에서 받아 해시를 검증한 뒤 `pdf_rag`에 색인을 저장합니다. 별도 등록 원문을 추가할 때는 두 번째 명령에 `--pdf <파일 경로>`를 추가합니다.

```powershell
& '..\웹플레이어\.venv\Scripts\python.exe' -m pip install PyMuPDF
& '..\웹플레이어\.venv\Scripts\python.exe' -m hazard_rag.index_pdfs
```

코드와 근거 자료의 출처는 [lumi-lab-hamsungdo 리비전 3e41168](https://github.com/lumi-vision/lumi-lab-hamsungdo/tree/3e411686c7ae44f06cbfa6a7576d9a8349f35775)입니다.
