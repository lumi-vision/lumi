"""Exercise the extracted app without connecting to the public explanation service."""
from pathlib import Path
import subprocess
import time

import httpx


def verify(client, video, model):
    task = client.post("jobs", json=dict(kind="analysis", model_id=model, video_id=video,
                                          analysis_mode="verify", hazard_types=None)).raise_for_status().json()
    end = time.monotonic() + 1200
    while time.monotonic() < end:
        time.sleep(1)
        job = next(j for j in client.get("jobs").json() if j["id"] == task["id"])
        if job["status"] not in ("queued", "running"):
            break
    print(model, job["status"], job.get("error"))
    assert job["status"] == "completed"
    result = job["result"]
    print(result["kind"], len(result["danger_segments"]), result.get("processed_danger_segments"))
    assert result["kind"] == "video"
    assert result["processed_danger_segments"] == []
    media = client.get(f"results/{task['id']}/processed.mp4").raise_for_status()
    path = Path(model + ".mp4")
    path.write_bytes(media.content)
    subprocess.run(["LUMI.app/Contents/Resources/bin/ffmpeg", "-v", "error", "-xerror", "-i",
                    str(path), "-map", "0:v", "-map", "0:a", "-f", "null", "-"], check=True)
    return result["danger_segments"]


app = subprocess.Popen(["LUMI.app/Contents/MacOS/LUMI", "--check-launch"],
                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
try:
    url = app.stdout.readline().strip()
    assert url.startswith("http://127.0.0.1:"), url
    with httpx.Client(base_url=url + "/api/", trust_env=False, timeout=60) as client:
        assert client.get(url + "/").status_code == 200
        models = client.get("models").raise_for_status().json()
        assert len(models) == 2 and all(m["runnable"] for m in models), models
        videos = {}
        for name in ("stripes.mp4", "pulse.mp4"):
            with open(name, "rb") as f:
                video = client.post("videos", files={"file": (name, f, "video/mp4")}).raise_for_status()
            videos[name] = video.json()["id"]
        for model in models:
            found = {}
            for name, video_id in videos.items():
                print(name, model["id"])
                found[name] = verify(client, video_id, model["id"])
            assert any(seg["risk"] == "휘도 플래시" for seg in found["pulse.mp4"]), found
            if model["id"] == "lumi-partial-1-1":
                assert any("공간 패턴" in seg["risk"] for seg in found["stripes.mp4"]), found
finally:
    app.stdin.close()
    app.wait(timeout=30)
assert app.returncode == 0
