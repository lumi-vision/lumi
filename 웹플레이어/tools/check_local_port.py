"""Check a LUMI launch port without starting a second app."""
import argparse
from http.client import HTTPConnection, HTTPException
import json
import socket
import webbrowser


FREE, RUNNING, BUSY = 0, 10, 11


def get(port, path):
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.getheader("WWW-Authenticate", ""), response.read(32768)
    finally:
        connection.close()


def is_lumi(port):
    try:
        status, _, body = get(port, "/health")
        if status != 200 or json.loads(body) != {"status": "ok"}:
            return False
        status, auth, body = get(port, "/api/config")
        if status == 401:
            return auth.startswith('Basic realm="LUMI"')
        if status != 200:
            return False
        config = json.loads(body)
        return isinstance(config, dict) and {
            "inference_configured", "subtitles_configured", "hazard_chat_configured",
            "video_limit_mb", "model_limit_mb",
        } <= config.keys()
    except (HTTPException, OSError, ValueError):
        return False


def check(port, *, open_browser=True):
    try:
        with socket.socket() as probe:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind(("127.0.0.1", port))
        return FREE
    except OSError:
        pass

    url = f"http://127.0.0.1:{port}/"
    if is_lumi(port):
        print(f"LUMI is already running at {url}")
        if open_browser:
            try:
                webbrowser.open(url)
            except (OSError, webbrowser.Error):
                pass  # The printed URL remains available.
        return RUNNING
    print(f"Port {port} is unavailable or used by another service. Set UVICORN_PORT to a free port and try again.")
    return BUSY


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int, metavar="PORT")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("PORT must be between 1 and 65535.")
    raise SystemExit(check(args.port))
