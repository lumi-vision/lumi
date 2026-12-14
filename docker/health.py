"""Check the web server and the internal MCP listener."""
import socket
import urllib.request

with socket.create_connection(("127.0.0.1", 8000), timeout=2):
    pass
with urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=3) as response:
    if response.status != 200:
        raise SystemExit(1)
