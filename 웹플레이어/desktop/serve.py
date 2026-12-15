"""Start the two isolated services under the desktop process's Windows job."""
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
STATE = ROOT / "data" / "launcher"
HOST = "127.0.0.1"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# Claim a port across editions before the Python servers have finished importing.
import ctypes
from ctypes import wintypes
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
kernel.CreateMutexW.restype = wintypes.HANDLE
kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
reserved = []

def port(first):
    for value in range(first, first + 100):
        with socket.socket() as s:
            try:
                s.bind((HOST, value))
            except OSError:
                continue
            ctypes.set_last_error(0)
            handle = kernel.CreateMutexW(None, False, f"Local\\LumiServerPort_{value}")
            if not handle:
                continue
            if ctypes.get_last_error() == 183:
                kernel.CloseHandle(handle)
                continue
            reserved.append(handle)
            return value
    raise RuntimeError("사용할 수 있는 로컬 포트가 없습니다.")


def publish(name, text):
    path = STATE / name
    tmp = path.with_suffix(".new")
    tmp.write_text(text, encoding="utf8")
    os.replace(tmp, path)


def probe_gpu(env):
    candidate = RUNTIME / "cuda" / "python.exe"
    if not candidate.is_file() or env.get("CUDA_VISIBLE_DEVICES") == "-1":
        return None
    import ctypes
    try:
        ctypes.WinDLL("nvcuda.dll")
    except OSError:
        return None
    test = ("import torch, torchvision; "
            "x=torch.ones((4,4), device='cuda'); "
            "torch.nn.functional.conv2d(x[None,None], x[None,None]); "
            "torch.cuda.synchronize(); print(torch.cuda.get_device_name(0))")
    with (STATE / "gpu.log").open("wb") as log:
        return subprocess.Popen([candidate, "-I", "-B", "-X", "utf8", "-c", test],
                                cwd=ROOT, env=env, stdout=log, stderr=log,
                                creationflags=subprocess.CREATE_NO_WINDOW)


def main():
    web, mcp = port(8765), port(8000)
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("LUMI_", "PYTHON", "COLAB_", "SUBTITLE_", "UVICORN_", "OPENAI_"))}
    env.setdefault("USERNAME", "LumiUser")
    ff = RUNTIME / "ffmpeg" / "bin"
    endpoint = f"http://{HOST}:{mcp}/mcp"
    url = f"http://{HOST}:{web}"
    env.update(
        PATH=os.pathsep.join(map(str, (ff, RUNTIME/"node", Path(os.environ["SystemRoot"])/"System32"))),
        LUMI_B2_PYTHON=str(RUNTIME / "engine/python.exe"), LUMI_B2_FFMPEG_DIR=str(ff),
        IMAGEIO_FFMPEG_EXE=str(ff/"ffmpeg.exe"), LUMI_FFMPEG=str(ff/"ffmpeg.exe"),
        LUMI_FFPROBE=str(ff/"ffprobe.exe"), LUMI_PUBLIC="0", LUMI_HOST=HOST,
        LUMI_MCP_URL=endpoint, LUMI_PIPELINE_MCP_URL=endpoint, LUMI_PORT=str(mcp),
        UVICORN_PORT=str(web), LUMI_PUBLIC_URL=url, NO_PROXY="localhost,127.0.0.1",
        LUMI_B2_DEVICE="cpu" if env.get("CUDA_VISIBLE_DEVICES") == "-1" else "auto",
        LUMI_ENGINE_CACHE_DIR=str(ROOT/"data/web_player/engine-cache"),
    )
    children = {}
    gpu = probe_gpu(env)
    publish("device", "checking" if gpu else "cpu")
    if gpu:
        env["LUMI_CUDA_PYTHON"] = str(RUNTIME/"cuda/python.exe")
        env["LUMI_DEVICE_STATUS"] = str(STATE/"device")
    deadline = time.monotonic() + 180
    online = False
    try:
        for name, args in (
            ("web", ["uvicorn", "apps.web_player.backend.main:app", "--host", HOST,
                     "--port", str(web), "--workers", "1"]),
            ("mcp", ["apps.mcp_server.main"]),
        ):
            with (STATE / (name+".log")).open("wb") as log:
                children[name] = subprocess.Popen(
                    [RUNTIME/name/"python.exe", "-I","-B","-X","utf8","-u","-m",*args],
                    cwd=ROOT/"resources", env=env, stdout=log,stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW)
        while not (STATE/"stop").exists():
            for name, child in children.items():
                if child.poll() is not None:
                    label = "플레이어" if name == "web" else "설명"
                    raise RuntimeError(f"{label} 서버를 시작할 수 없습니다.\n자세한 내용은 data\\launcher\\{name}.log에서 확인해 주세요.")
            if gpu:
                if gpu.poll() is not None:
                    publish("device", "cuda" if gpu.returncode == 0 else "cpu")
                    gpu = None
                elif deadline-time.monotonic() < 120:
                    gpu.terminate()
                    publish("device","cpu")
                    gpu = None
            if not online:
                if time.monotonic() >= deadline:
                    raise RuntimeError("시작 시간이 초과됐습니다. 압축을 모두 풀었는지 확인해 주세요.")
                try:
                    with http.open(url+"/health",timeout=1) as response:
                        ok = json.load(response).get("status") == "ok"
                    with socket.create_connection((HOST,mcp),timeout=.35):
                        pass
                    if ok:
                        publish("port", str(web))
                        online = True
                except OSError:
                    pass
            time.sleep(.2 if not online or gpu else .5)
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
        if gpu and gpu.poll() is None:
            gpu.terminate()


if __name__ == "__main__":
    try:
        for _ in range(200):
            if (STATE/'go').is_file():
                break
            time.sleep(.05)
        else:
            sys.exit(1)
        main()
    except Exception as exc:
        import traceback
        (STATE/"launcher.log").write_text(traceback.format_exc(), encoding="utf8")
        publish("error", str(exc))
        sys.exit(1)
