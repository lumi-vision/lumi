from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from server.main import create_app


@pytest.fixture(scope="module")
def player(tmp_path_factory):
    with TestClient(create_app(tmp_path_factory.mktemp("papers"))) as client:
        yield client


@pytest.mark.parametrize(("model", "question", "page", "phrase"), [
    ("reference-apple", "전체 화면이 왜 어두워져요?", 11, "프레임 전체"),
    ("reference-dc", "적색 점멸은 어떻게 보정해요?", 4, "빨강 채널"),
])
def test_reference_answer_and_readable_pdf(player, monkeypatch, model, question, page, phrase):
    monkeypatch.setenv("LUMI_HAZARD_CHAT_DAILY_REQUESTS", "0")
    answer = player.post("/api/hazard-chat", json={"model_id": model, "question": question})
    assert answer.status_code == 200
    data = answer.json()
    assert phrase in data["text"]
    source, = data["sources"]
    url = urlsplit(source["url"])
    assert source["page"] == page and url.fragment == f"page={page}"
    assert url.path == f"/api/reference-papers/{model}.pdf"
    pdf = player.get(url.path, headers={"Range": "bytes=0-7"})
    assert pdf.status_code == 206 and pdf.content.startswith(b"%PDF-")


def test_reference_event_and_unrelated_question(player, monkeypatch):
    monkeypatch.setenv("LUMI_HAZARD_CHAT_DAILY_REQUESTS", "0")
    item = player.post("/api/videos", files={"file": ("clip.mp4", b"video", "video/mp4")}).json()
    player.app.state.store.put("jobs", {
        "id": "paper-event", "video_id": item["id"], "model_id": "reference-dc",
        "kind": "analysis", "status": "completed",
        "result": {"danger_segments": [{"start": 2, "end": 3, "risk": "일반·적색 혼합 점멸"}]},
    })
    event = player.post("/api/hazard-chat", json={
        "model_id": "reference-dc", "video_id": item["id"], "at_seconds": 2.4,
        "question": "이 장면은 왜 위험해요?",
    }).json()
    assert "원본 2–3초" in event["text"] and "혼합" in event["text"]
    assert event["sources"] and all("reference-dc.pdf" in source["url"] for source in event["sources"])
    off_topic = player.post("/api/hazard-chat", json={
        "model_id": "reference-apple", "previous_topic": event["topic"], "question": "내일 서울 날씨는?",
    }).json()
    assert off_topic["mode"] == "not_found" and off_topic["sources"] == []
    assert player.get("/api/reference-papers/unknown.pdf").status_code == 404
