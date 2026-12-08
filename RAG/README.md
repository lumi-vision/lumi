# 루미 위험 구간 RAG

영상의 점멸과 공간 패턴에 관한 질문에 답할 때 참고할 연구 자료와 논문 페이지를 찾습니다.

`hazard_rag/chat.py`는 질문에 맞는 위험 유형과 근거 카드를 검색합니다. `hazard_rag/config`에 한성도 저장소의 유형 정의, 연구 자료와 PDF 판본 목록이 있습니다. PDF 원문 색인 없이도 로컬 근거 카드로 답합니다.

기본 색인은 ITU-R BT.1702-3의 등록 판본과 Wilkins·Emmett·Harding 논문의 저자 공개 원고를 사용합니다. 검색 결과에 PDF의 실제 쪽을 기록하고, 인쇄 쪽 번호가 다르면 두 번호를 함께 표시합니다.

Jordan·Vanderheiden과 Fisher 연구는 원문 PDF의 해시로 목록에 등록된 판본과의 일치 여부를 구분합니다.

코드와 근거 자료의 출처는 [lumi-lab-hamsungdo 리비전 3e41168](https://github.com/lumi-vision/lumi-lab-hamsungdo/tree/3e411686c7ae44f06cbfa6a7576d9a8349f35775)입니다.
