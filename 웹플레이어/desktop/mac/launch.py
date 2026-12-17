"""Run isolated loopback services while the Finder application is alive."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
HOME = Path.home() / "Library/Application Support/LUMI"
HOST = "127.0.0.1"
stopping = False


def stop(*_):
    global stopping
    stopping = True


def start():
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock = (HOME / "instance.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    owner = os.getppid()
    index = HOME / "data/hazard_subtitles/pdf_rag"
    if not index.exists():
        index.parent.mkdir(parents=True, exist_ok=True)
        temp = index.with_suffix(".new")
        shutil.copytree(ROOT / "pdf_rag", temp, dirs_exist_ok=True)
        temp.rename(index)
    with socket.socket() as a, socket.socket() as b:
        a.bind((HOST, 0))
        b.bind((HOST, 0))
        web, mcp = a.getsockname()[1], b.getsockname()[1]
    endpoint = f"http://{HOST}:{mcp}/mcp"
    url = f"http://{HOST}:{web}"
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "USER", "LOGNAME", "LANG") if k in os.environ}
    env.update(
        PATH=f"{ROOT}/bin:{ROOT}/python/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
        LUMI_MAC_HOME=str(HOME), LUMI_B2_PYTHON=sys.executable, LUMI_B2_DEVICE="cpu",
        LUMI_B2_FFMPEG_DIR=str(ROOT / "bin"), LUMI_FFMPEG=str(ROOT / "bin/ffmpeg"),
        IMAGEIO_FFMPEG_EXE=str(ROOT / "bin/ffmpeg"), LUMI_FFPROBE=str(ROOT / "bin/ffprobe"),
        LUMI_PUBLIC="0", LUMI_HOST=HOST, LUMI_PORT=str(mcp), UVICORN_PORT=str(web),
        LUMI_MCP_URL=endpoint, LUMI_PIPELINE_MCP_URL=endpoint, LUMI_PUBLIC_URL=url,
        LUMI_ENGINE_CACHE_DIR=str(HOME / "data/web_player/engine-cache"), NO_PROXY="localhost,127.0.0.1",
    )
    children = {}
    try:
        for name, args in (
            ("web", ["uvicorn", "apps.web_player.backend.main:app", "--host", HOST,
                     "--port", str(web), "--workers", "1"]),
            ("mcp", ["apps.mcp_server.main"]),
        ):
            env["PYTHONPATH"] = os.pathsep.join(str(ROOT / p) for p in (name, "common", "resources", "."))
            with (HOME / f"{name}.log").open("wb") as log:
                children[name] = subprocess.Popen(
                    [sys.executable, "-s", "-B", "-u", "-m", *args], cwd=ROOT / "resources",
                    env=env, stdout=log, stderr=log, start_new_session=True)
        http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + 180
        ready = False
        while not stopping and owner == os.getppid():
            for name, child in children.items():
                if child.poll() is not None:
                    raise RuntimeError(f"Check {name}.log")
            if not ready:
                if time.monotonic() > deadline:
                    raise TimeoutError("LUMI startup")
                try:
                    with http.open(url + "/health", timeout=1) as response:
                        ok = json.load(response).get("status") == "ok"
                    with socket.create_connection((HOST, mcp), timeout=.5):
                        if ok:
                            print(url, flush=True)
                            ready = True
                except OSError:
                    pass
            time.sleep(.5)
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
        for child in children.values():
            try:
                child.wait(timeout=6)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    start()
