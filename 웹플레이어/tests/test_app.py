import asyncio
import time
from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from server import integrations
from server.main import create_app
from server.subtitles import normalize


@pytest.fixture()
def client(tmp_path, monkeypatch):
    for name in ("LUMI_PASSWORD", "LUMI_PUBLIC", "LUMI_B2_PYTHON", "LUMI_B2_REMOTE", "COLAB_API_URL", "COLAB_CUSTOM_READY", "SUBTITLE_HANDLER", "SUBTITLE_MCP_URL"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(create_app(tmp_path)) as test:
        yield test


def video(client, name="clip.mp4"):
    response = client.post("/api/videos", files={"file": (name, b"test-video", "video/mp4")})
    assert response.status_code == 201
    return response.json()


def model(client, name="first.onnx"):
    # Simulate an existing model provisioned on the server.
    return client.app.state.store.put("models", {
        "id": name.split(".")[0], "name": name, "filename": name, "extension": ".onnx",
        "format": "onnx", "input_range": "0_1", "created_at": "2026-01-01T00:00:00Z",
    })


def wait_for(client, job_id, states=("completed", "failed")):
    for _ in range(100):
        job = next(j for j in client.get("/api/jobs").json() if j["id"] == job_id)
        if job["status"] in states:
            return job
        time.sleep(0.01)
    raise AssertionError("job did not finish")


def test_upload_media_and_reject_bad_files(client):
    item = video(client, "../../clip.mp4")
    assert client.get(item["url"]).content == b"test-video"
    assert item["name"] == "clip.mp4"
    assert client.post("/api/videos", files={"file": ("payload.exe", b"x")}).status_code == 415
    assert client.post("/api/videos", files={"file": ("empty.mp4", b"")}).status_code == 400
    assert client.get("/api/videos/missing/media").status_code == 404


def test_clear_history_deletes_only_selected_finished_results(client, tmp_path):
    original, other = video(client), video(client, "other.mp4")

    def add_caption(item):
        response = client.post(f"/api/videos/{item['id']}/subtitles", files={
            "file": ("clip.srt", b"1\n00:00:00,100 --> 00:00:01,000\nHello\n"),
        })
        assert response.status_code == 201
        return response.json()

    gone, kept, unrelated = add_caption(original), add_caption(original), add_caption(other)
    client.app.state.store.put("jobs", {"id": "active-test", "video_id": original["id"], "status": "running"})
    path = f"/api/videos/{original['id']}/history/clear"
    ids = [gone["id"], unrelated["id"], "active-test"]
    assert client.post(path, json=ids).json() == {"removed": 1}
    assert client.post(path, json=ids).json() == {"removed": 0}
    assert client.get(gone["result"]["url"]).status_code == 404
    assert not (tmp_path / "results" / gone["id"]).exists()
    assert gone["id"] not in {job["id"] for job in client.get("/api/jobs").json()}
    assert client.get(original["url"]).status_code == 200
    assert all(client.get(job["result"]["url"]).status_code == 200 for job in (kept, unrelated))
    assert client.app.state.store.get("jobs", "active-test")["status"] == "running"


def test_delete_video_removes_only_its_saved_files_and_jobs(client, tmp_path):
    gone, kept = video(client, "delete.mp4"), video(client, "keep.mp4")
    source = b"1\n00:00:01,200 --> 00:00:02,400\nHello\n"
    job = client.post(
        "/api/videos/" + gone["id"] + "/subtitles", files={"file": ("clip.srt", source)},
    ).json()
    gone_file = tmp_path / "videos" / (gone["id"] + ".mp4")
    results = tmp_path / "results" / job["id"]
    assert gone_file.is_file() and (results / "subtitles.vtt").is_file()

    url = "/api/videos/" + gone["id"]
    assert client.delete(url).json() == {"deleted": True}
    assert client.delete(url).json() == {"deleted": True}
    assert client.get(gone["url"]).status_code == 404
    assert client.get(job["result"]["url"]).status_code == 404
    assert client.get("/api/jobs", params={"video_id": gone["id"]}).json() == []
    assert not gone_file.exists() and not results.exists()
    assert [item["id"] for item in client.get("/api/videos").json()] == [kept["id"]]
    assert client.get(kept["url"]).content == b"test-video"


def test_video_deletion_restores_data_if_moving_an_output_fails(client, tmp_path, monkeypatch):
    item = video(client)
    source = b"1\n00:00:01,200 --> 00:00:02,400\nHello\n"
    captions = client.post(
        "/api/videos/" + item["id"] + "/subtitles", files={"file": ("clip.srt", source)},
    ).json()
    results = tmp_path / "results" / captions["id"]
    from pathlib import Path

    original_rename = Path.rename

    def rename(path, destination):
        if path == results:
            raise PermissionError("file in use")
        return original_rename(path, destination)

    monkeypatch.setattr(Path, "rename", rename)
    assert client.delete("/api/videos/" + item["id"]).status_code == 409
    assert client.get(item["url"]).content == b"test-video"
    assert client.get(captions["result"]["url"]).status_code == 200


def test_unconnected_models_never_report_success(client):
    v, m = video(client), model(client)
    models = client.get("/api/models").json()
    assert models[0]["format"] == "b2" and models[0]["name"] == "루미 1.0"
    assert next(item for item in models if item["id"] == m["id"])["runnable"] is False
    response = client.post("/api/jobs", json={"video_id": v["id"], "model_id": m["id"], "kind": "analysis"})
    assert response.status_code == 503
    assert client.get("/api/jobs").json() == []


def test_model_results_stay_separate_and_media_links_are_scoped(client, monkeypatch):
    monkeypatch.setenv("COLAB_API_URL", "https://example.invalid")
    captured = []

    async def fake_infer(payload, output):
        captured.append(payload)
        return {"kind": "regions", "regions": [{"start": 0, "end": 1, "x": 0, "y": 0, "width": 0.5, "height": 1, "opacity": 0.4}]}

    monkeypatch.setattr(integrations, "infer", fake_infer)
    v = video(client)
    a, b = model(client, "a.onnx"), model(client, "b.onnx")
    for m in (a, b):
        response = client.post("/api/jobs", json={"video_id": v["id"], "model_id": m["id"], "kind": "analysis"})
        assert response.status_code == 202
        done = wait_for(client, response.json()["id"])
        assert done["status"] == "completed"
        assert done["model_id"] == m["id"]
    jobs = client.get("/api/jobs", params={"video_id": v["id"]}).json()
    assert {j["model_id"] for j in jobs} == {a["id"], b["id"]}
    signed = urlsplit(captured[0]["source_url"])
    assert client.get(signed.path + "?" + signed.query).content == b"test-video"
    assert client.get(signed.path + "?" + signed.query.replace("sig=", "sig=bad")).status_code == 403
    assert client.get("/worker-media/videos/" + v["id"], params={"expires": 1, "sig": "fake"}).status_code == 403


def test_lumi_candidate_preserves_aac_tail(tmp_path):
    import shutil
    import subprocess

    from colab import b2_video

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg media tools are unavailable")
    source = tmp_path / "source.mp4"
    target = tmp_path / "candidate.mp4"
    subprocess.run([
        ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=30:d=0.5",
        "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=0.75",
        "-c:v", "libx264", "-c:a", "aac", str(source),
    ], check=True)

    class Frame:
        def tobytes(self):
            return bytes(64 * 64 * 3)

    count, fps = b2_video.probe(source)
    timing = b2_video.source_timing(source)
    with b2_video.candidate_encoder(source, target, 64, 64, fps, ffmpeg, timing) as write:
        for _ in range(count):
            write(Frame())

    def audio_packets(path):
        return subprocess.check_output([
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_packets", "-show_data_hash", "sha256", "-show_entries",
            "packet=pts,dts,duration,data_hash", "-of", "compact=p=0", str(path),
        ])

    assert b2_video.probe(target) == (count, fps)
    assert audio_packets(target) == audio_packets(source)


def test_vfr_preserves_midstream_changes_and_last_duration(monkeypatch):
    import json
    from types import SimpleNamespace
    from colab import b2_video

    pts = [0, .033, .066, .071, .121, .18]
    stream = {"avg_frame_rate": "30", "duration": ".201"}
    frames = [{"best_effort_timestamp_time": t} for t in pts]
    monkeypatch.setattr(b2_video.shutil, "which", lambda name: name)
    monkeypatch.setattr(b2_video.subprocess, "run", lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout=json.dumps({"streams": [stream], "frames": frames})))
    count, fps, bounds = b2_video.probe_timeline("vfr.mp4", allow_vfr=True)
    assert count == len(pts) and bounds == [*pts, .201]
    assert fps == pytest.approx(count / .201)
    with pytest.raises(ValueError):
        b2_video.probe("vfr.mp4")

    # The candidate must match every timestamp even when count, duration and mean FPS match.
    frames[2]["best_effort_timestamp_time"] += .004
    with pytest.raises(ValueError, match="표시 시각"):
        b2_video.recheck("output.mp4", None, {"frame_boundaries": bounds}, count, fps)


@pytest.mark.parametrize("short_lead", [False, True])
def test_lumi_original_only_runs_one_detection_pass(monkeypatch, tmp_path, short_lead):
    from pathlib import Path
    from types import SimpleNamespace

    from colab import b2_video

    monkeypatch.syspath_prepend(str(Path(b2_video.__file__).parent))
    from lumi11 import lumi11_masks

    calls = []

    def analyze(source, **options):
        calls.append((source, options))
        return SimpleNamespace(total_frames=30, fps=30, frame_metrics_df={"timestamp_ms": [0, 100], "risk_calibrated": [0, 75]}, intervals=[
            SimpleNamespace(start_frame=3, end_frame=8, label="적색 플래시"),
        ])

    def reject_render(*args, **kwargs):
        pytest.fail("Original-only mode reached the candidate renderer")

    monkeypatch.setattr(lumi11_masks, "load_engine", lambda device: (analyze, {}, ("적색 플래시", "휘도 플래시")))
    boundaries = [0.0] + [.002 + i / 30 for i in range(30)] if short_lead else None

    monkeypatch.setattr(b2_video, "source_timing", lambda source: SimpleNamespace(video_delay=0))

    def probe(source, *, allow_vfr):
        assert allow_vfr
        return 30, 30, boundaries

    monkeypatch.setattr(b2_video, "probe_timeline", probe)
    monkeypatch.setattr(b2_video, "render_candidate", reject_render)
    source = tmp_path / "input.mp4"
    destination = tmp_path / "processed.mp4"
    result = b2_video.process_b2(source, destination, "1.1", "detect", ["적색 플래시"])
    expected_options = {"collect_physical_stats": False, "collect_masks": False, "hazard_types": ("적색 플래시",)}
    if short_lead:
        expected_options["frame_boundaries"] = boundaries
    assert calls == [(source, expected_options)]
    assert result == {
        "kind": "detection", "verified_strengths": [], "hazard_types": ["적색 플래시"],
        "risk_curve": [(0., 0.), (.1, 75.)],
        "danger_segments": [{"start": boundaries[3] if short_lead else 0.1,
                             "end": boundaries[9] if short_lead else 0.3, "risk": "적색 플래시"}],
    }
    assert not destination.exists()


def test_lumi_original_only_job_reports_risk_segments(client, monkeypatch):
    from server import b2_runtime
    from server.skip_captions import LocalSceneModel

    async def infer(source, destination, model_id, *, analysis_mode, hazard_types, on_progress):
        assert analysis_mode == "detect" and model_id == "lumi-partial-1-1"
        assert hazard_types == ["휘도 플래시"]
        return {"kind": "detection", "verified_strengths": [],
                "danger_segments": [{"start": 1, "end": 2, "risk": "휘도 플래시"}]}

    monkeypatch.setattr(LocalSceneModel, "paths", lambda self: None)
    monkeypatch.setattr(b2_runtime, "local_python", lambda: "test-python")
    monkeypatch.setattr(b2_runtime, "infer", infer)
    item = video(client)
    body = {"kind": "analysis", "video_id": item["id"], "model_id": "lumi-partial-1-1",
            "analysis_mode": "detect", "hazard_types": ["휘도 플래시", "휘도 플래시"]}
    response = client.post("/api/jobs", json=body)
    assert response.status_code == 202
    job = wait_for(client, response.json()["id"])
    assert (job["status"], job["stage"], job["analysis_mode"]) == ("completed", "원본 검사 완료 · 위험 구간 1개 · 선택 1유형", "detect")
    assert job["hazard_types"] == ["휘도 플래시"]
    assert client.post("/api/jobs", json={**body, "hazard_types": []}).status_code == 422
    assert client.post("/api/jobs", json={**body, "model_id": "lumi-partial-b2",
                                         "hazard_types": ["동적 공간 패턴"]}).status_code == 422
    types = client.get("/api/config").json()["lumi_hazard_types"]
    assert len(types["lumi-partial-b2"]) == 7
    assert len(types["lumi-partial-1-1"]) == 8
    assert types["lumi-grid-1-2"] == types["lumi-partial-1-1"]
    assert job["result"]["kind"] == "detection"
    assert "url" not in job["result"] and not job["result"]["verified_strengths"]
    assert client.post("/api/jobs", json={**body, "model_id": model(client)["id"]}).status_code == 422


@pytest.mark.parametrize("cancel", [False, True])
def test_lumi_jobs_publish_live_progress(client, monkeypatch, cancel):
    from datetime import datetime
    from threading import Event

    from server import b2_runtime, main
    from server.skip_captions import LocalSceneModel

    reported = Event()
    finish = Event()
    clock = [100]
    monkeypatch.setattr(main, "monotonic", lambda: clock[0])

    async def infer(source, destination, model_id, *, on_progress, **kwargs):
        clock[0] = 126
        on_progress(52, "감광 후보 재검사 중")
        on_progress(20, "이전 단계")
        reported.set()
        if not await asyncio.to_thread(finish.wait, 5):
            raise RuntimeError("Test did not release analysis")
        return {"kind": "detection", "danger_segments": [], "verified_strengths": []}

    monkeypatch.setattr(LocalSceneModel, "paths", lambda self: None)
    monkeypatch.setattr(b2_runtime, "local_python", lambda: "test-python")
    monkeypatch.setattr(b2_runtime, "infer", infer)
    item = video(client)
    response = client.post("/api/jobs", json={
        "kind": "analysis", "video_id": item["id"], "model_id": "lumi-partial-1-1",
    })
    assert response.status_code == 202
    queued = response.json()
    assert queued["progress"] == 0
    try:
        assert reported.wait(3)
        job = next(job for job in client.get("/api/jobs").json() if job["id"] == queued["id"])
        assert (job["status"], job["progress"]) == ("running", 52)
        assert "재검사 중" in job["stage"]
        assert job["started_at"] == job["updated_at"]
        expected = datetime.fromisoformat(job["estimated_finish_at"])
        started = datetime.fromisoformat(job["started_at"])
        assert 24 <= (expected - started).total_seconds() < 26
        if cancel:
            stopped = client.post(f'/api/jobs/{job["id"]}/cancel').json()
            assert stopped["status"] == "cancelled" and stopped["progress"] == 52
            assert stopped["estimated_finish_at"] is None
    finally:
        finish.set()
    if not cancel:
        done = wait_for(client, queued["id"])
        assert done["status"] == "completed" and done["progress"] == 100
        assert done["estimated_finish_at"] is None
        assert done["started_at"] == job["started_at"]


def test_lumi11_keeps_time_for_residuals_when_masked_candidates_slow_down(monkeypatch):
    from colab import b2_video

    timings = iter([55, 115, 115, 205, 205, 345])
    monkeypatch.setattr(b2_video, "monotonic", lambda: next(timings))
    assert list(b2_video.dimming_schedule(True, "1.1", 1800)) == [0, 10, 20, 60, 90]


@pytest.mark.parametrize(("model_index", "model_id"), [
    (0, "lumi-partial-b2"), (1, "lumi-partial-1-1"), (2, "lumi-grid-1-2"),
])
def test_b2_exposes_only_verified_strength_files(client, monkeypatch, model_index, model_id):
    from server import b2_runtime

    monkeypatch.setattr(b2_runtime, "local_python", lambda: "test-python")
    segments = [{"start": 0.25, "end": 0.5, "risk": "휘도 플래시", "scene": ""}]

    corrections = {"corrections": ["red_chroma"]} if model_index == 1 else {}

    async def fake_b2(source, destination, selected_model_id, *, analysis_mode, hazard_types, on_progress):
        assert selected_model_id == model_id and analysis_mode == "verify" and hazard_types is None
        assert source.read_bytes() == b"test-video"
        destination.write_bytes(b"minimum")
        destination.with_name("strength-90.mp4").write_bytes(b"higher")
        destination.with_name("strength-70.mp4").write_bytes(b"unverified")
        return {
            "kind": "video", "filename": destination.name, "danger_segments": segments,
            "processed_danger_segments": [],
            "verified_strengths": [
                {"reduction_percent": 80, "filename": destination.name, **corrections},
                {"reduction_percent": 90, "filename": "strength-90.mp4"},
            ],
        }

    monkeypatch.setattr(b2_runtime, "infer", fake_b2)
    first = client.get("/api/models").json()[model_index]
    assert first["id"] == model_id and first["format"] == "b2" and first["runnable"]
    job = client.post("/api/jobs", json={
        "video_id": video(client)["id"], "model_id": first["id"], "kind": "analysis",
    })
    assert job.status_code == 202
    result = wait_for(client, job.json()["id"])["result"]
    assert result["danger_segments"] == segments
    assert result["processed_danger_segments"] == []
    assert [item["reduction_percent"] for item in result["verified_strengths"]] == [80, 90]
    assert result["verified_strengths"][0].get("corrections", []) == corrections.get("corrections", [])
    assert client.get(result["url"]).content == b"minimum"
    assert client.get(result["verified_strengths"][1]["url"]).content == b"higher"
    denied = result["url"].replace("processed.mp4", "strength-70.mp4")
    assert client.get(denied).status_code == 404


def test_subtitles_keep_timing_and_do_not_require_model(client):
    v = video(client)
    source = "1\n00:00:01,200 --> 00:00:02,400\n안녕하세요\n"
    response = client.post("/api/videos/" + v["id"] + "/subtitles", files={"file": ("caption.srt", source.encode())})
    assert response.status_code == 201
    result = client.get(response.json()["result"]["url"])
    assert result.status_code == 200
    assert result.text == "WEBVTT\n\n00:00:01.200 --> 00:00:02.400\n안녕하세요\n"
    assert result.headers["content-type"].startswith("text/vtt")
    assert client.post("/api/jobs", json={"video_id": v["id"], "kind": "subtitles"}).status_code == 503


def test_cancel_running_job(client, monkeypatch):
    monkeypatch.setenv("COLAB_API_URL", "https://example.invalid")
    async def slow(payload, output):
        await asyncio.sleep(30)
        return {"kind": "regions", "regions": []}
    monkeypatch.setattr(integrations, "infer", slow)
    v, m = video(client), model(client)
    job = client.post("/api/jobs", json={"video_id": v["id"], "model_id": m["id"], "kind": "analysis"}).json()
    wait_for(client, job["id"], ("running",))
    assert client.delete("/api/videos/" + v["id"]).status_code == 409
    assert client.get(v["url"]).status_code == 200
    assert client.post("/api/jobs/" + job["id"] + "/cancel").status_code == 200
    assert wait_for(client, job["id"], ("cancelled",))["status"] == "cancelled"


def test_failure_is_not_a_completed_result(client, monkeypatch):
    monkeypatch.setenv("COLAB_API_URL", "https://example.invalid")
    async def fail(payload, output):
        raise RuntimeError("model disconnected")
    monkeypatch.setattr(integrations, "infer", fail)
    v, m = video(client), model(client)
    job = client.post("/api/jobs", json={"video_id": v["id"], "model_id": m["id"], "kind": "analysis"}).json()
    done = wait_for(client, job["id"])
    assert done["status"] == "failed"
    assert "result" not in done
    assert client.get("/api/results/" + job["id"] + "/processed.mp4").status_code == 404


def test_auth_and_cross_origin_requests(client, monkeypatch):
    monkeypatch.setenv("LUMI_PASSWORD", "private-test-password")
    assert client.get("/api/videos").status_code == 401
    assert client.get("/health").status_code == 200
    assert client.get("/api/videos", auth=("lumi", "private-test-password")).status_code == 200
    response = client.post("/api/videos", auth=("lumi", "private-test-password"), headers={"Origin": "https://other.example"}, files={"file": ("clip.mp4", b"x")})
    assert response.status_code == 403


def test_upload_limits_and_subtitle_validation(client, monkeypatch):
    monkeypatch.setenv("LUMI_VIDEO_LIMIT_MB", "0")
    assert client.post("/api/videos", files={"file": ("clip.mp4", b"x")}).status_code == 413
    with pytest.raises(ValueError):
        normalize("1\n00:00:02,000 --> 00:00:01,000\ninvalid")
    with pytest.raises(ValueError):
        normalize("plain text without times")


def test_unfinished_jobs_are_marked_interrupted(tmp_path, monkeypatch):
    monkeypatch.delenv("LUMI_PASSWORD", raising=False)
    monkeypatch.delenv("LUMI_PUBLIC", raising=False)
    app = create_app(tmp_path)
    app.state.store.put("jobs", {"id": "pending", "status": "running"})
    with TestClient(app) as client:
        assert client.get("/api/jobs").json()[0]["status"] == "failed"


def test_frontend_loads_without_embedded_fake_data(client):
    response = client.get("/")
    assert response.status_code == 200
    assert 'id="model-dialog"' not in response.text
    assert 'id="result-status"' not in response.text
    assert client.post("/api/models").status_code == 405
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/assets/styles.css").status_code == 200
    models = client.get("/api/models").json()
    assert [(model["name"], model["runnable"]) for model in models] == [
        ("루미 1.0", False), ("루미 1.1", False), ("루미 1.2", False),
        ("선행모델(APPLE)", False), ("선행모델(D&C)", False),
    ]


def test_hazard_chat_uses_current_model_and_view_with_real_mcp(client, monkeypatch, tmp_path):
    monkeypatch.delenv("LUMI_OPENAI_ENV_FILE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LUMI_PDF_RAG_DIR", str(tmp_path / "no-pdf-index"))
    item = video(client)
    store = client.app.state.store
    for model_id, label in (("lumi-partial-b2", "적색 플래시"), ("lumi-partial-1-1", "동적 공간 패턴")):
        store.put("jobs", {
            "id": model_id, "video_id": item["id"], "model_id": model_id,
            "kind": "analysis", "status": "completed",
            "result": {
                "danger_segments": [{"start": 2, "end": 3, "risk": label}],
                "processed_danger_segments": [],
            },
        })
    url = "/api/hazard-chat"
    general = client.post(url, json={"question": "적색 플래시 기준이 뭐야?"})
    assert general.status_code == 200
    assert general.json()["topic"] == "적색 플래시"
    assert any(source["url"].startswith("https://www.itu.int/") for source in general.json()["sources"])
    payload = {"video_id": item["id"], "model_id": "lumi-partial-b2", "at_seconds": 2.5,
               "question": "이 장면은 왜 위험해요?"}
    original = client.post(url, json={**payload, "view": "compare"})
    assert original.status_code == 200
    assert "원본 2–3초 · 적색 플래시" in original.json()["text"]
    assert original.json()["sources"]
    for patch in ({"view": "result"}, {"at_seconds": 3}):
        no_event = client.post(url, json={**payload, **patch}).json()
        assert no_event["mode"] == "no_event" and not no_event["sources"]
    dynamic = client.post(url, json={**payload, "model_id": "lumi-partial-1-1"}).json()
    assert "동적 공간 패턴" in dynamic["text"] and not dynamic["sources"]
    assert "정적 공간 패턴" not in dynamic["text"]

    other = video(client, "other.mp4")
    unrelated = client.post(url, json={**payload, "video_id": other["id"]}).json()
    assert unrelated["mode"] == "no_event" and not unrelated["sources"]
    store.put("jobs", {
        "id": "detect-only", "video_id": item["id"], "model_id": "lumi-partial-b2",
        "kind": "analysis", "status": "completed", "analysis_mode": "detect",
        "result": {"danger_segments": [{"start": 2, "end": 3, "risk": "휘도 플래시"}]},
    })
    attached = client.post(url, json={**payload, "analysis_job_id": "lumi-partial-b2"}).json()
    assert "원본 2–3초 · 적색 플래시" in attached["text"]
    wrong_job = client.post(url, json={**payload, "analysis_job_id": "lumi-partial-1-1"}).json()
    assert wrong_job["mode"] == "no_event"


def test_skip_scene_validates_saved_range_and_caches_selected_media(client, monkeypatch, tmp_path):
    from server.skip_captions import LocalSceneModel

    item = video(client)
    folder = tmp_path / "results" / "scene-analysis"
    folder.mkdir()
    client.app.state.store.put("jobs", {
        "id": "scene-analysis", "kind": "analysis", "status": "completed", "video_id": item["id"],
        "result": {"kind": "video",
                   "danger_segments": [{"start": 1, "end": 3, "risk": "휘도 플래시"},
                                       {"start": 2, "end": 4, "risk": "적색 플래시"}],
                   "processed_danger_segments": [{"start": 2, "end": 3, "risk": "적색 플래시"}]},
    })
    calls = []

    async def describe(self, source, start, end):
        calls.append((source, start, end))
        return "상자가 놓인 장면"

    monkeypatch.setattr(LocalSceneModel, "describe", describe)
    url = "/api/jobs/scene-analysis/skip-scene"
    original = {"start": 1, "end": 4, "view": "original"}
    assert client.post(url, json=original).json() == {"scene": "상자가 놓인 장면"}
    assert client.post(url, json=original).json() == {"scene": "상자가 놓인 장면"}
    assert client.post(url, json={**original, "view": "result"}).status_code == 404
    assert client.post(url, json={"start": 2, "end": 3, "view": "result"}).status_code == 200
    assert calls == [
        (tmp_path / "videos" / (item["id"] + ".mp4"), 1, 4),
        (folder / "processed.mp4", 2, 3),
    ]


def test_skip_scene_is_prepared_while_local_analysis_is_still_running(client, monkeypatch):
    import json
    from server import b2_runtime
    from server.skip_captions import LocalSceneModel

    item = video(client)
    ranges = [
        {"start": 1, "end": 3, "risk": "휘도 플래시", "scene": ""},
        {"start": 2, "end": 4, "risk": "적색 플래시", "scene": ""},
    ]
    described = asyncio.Event()
    calls = []

    async def infer(source, destination, model_id, *, analysis_mode, hazard_types, on_progress):
        assert analysis_mode == "verify" and hazard_types is None
        preview = destination.parent / "original-intervals.json"
        preview.write_text(json.dumps(ranges), encoding="utf-8")
        # The analysis cannot finish until the parallel caption operation starts.
        await asyncio.wait_for(described.wait(), timeout=2)
        return {"kind": "detection", "danger_segments": ranges, "verified_strengths": []}

    async def describe(self, source, start, end):
        calls.append((source.name, start, end))
        described.set()
        return "빛나는 화면 앞에 인물이 있는 장면"

    monkeypatch.setattr(b2_runtime, "local_python", lambda: "test-python")
    monkeypatch.setattr(b2_runtime, "infer", infer)
    monkeypatch.setattr(LocalSceneModel, "paths", lambda self: True)
    monkeypatch.setattr(LocalSceneModel, "describe", describe)
    response = client.post("/api/jobs", json={
        "video_id": item["id"], "model_id": "lumi-partial-1-1", "kind": "analysis",
    })
    assert response.status_code == 202
    job = wait_for(client, response.json()["id"])
    assert job["status"] == "completed", job
    segments = job["result"]["danger_segments"]
    assert [segment["scene"] for segment in segments] == ["빛나는 화면 앞에 인물이 있는 장면"] * 2
    assert calls == [(item["id"] + ".mp4", 1, 4)]
