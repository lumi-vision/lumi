import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Package the player, MCP and RAG sources.")
parser.add_argument("--output", type=Path, default=root / "LUMI-webplayer.zip")
destination = parser.parse_args().output
folders = {"web", "server", "subtitle_mcp", "colab", "tests", "tools", "deploy"}
top = {"README.md", "LUMI-preview.html", "requirements.txt", "requirements-dev.txt", ".env.example", ".gitignore", ".dockerignore", "Dockerfile", "compose.yaml", "start.ps1", "start.cmd"}
files = []
for path in sorted(root.rglob("*")):
    if not path.is_file():
        continue
    relative = path.relative_to(root)
    if any(part in {"__pycache__", ".pytest_cache", ".venv", "node_modules", ".git"} for part in relative.parts):
        continue
    if (len(relative.parts) == 1 and path.name in top) or relative.parts[0] in folders:
        files.append((path, "웹플레이어/" + relative.as_posix()))
for feature, package in (("MCP", "hazard_mcp"), ("RAG", "hazard_rag")):
    directory = root.parent / feature
    if not (directory / package / "__init__.py").is_file():
        raise FileNotFoundError(f"{directory / package} is required")
    files.append((directory / "README.md", f"{feature}/README.md"))
    for path in sorted((directory / package).rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json"} and "__pycache__" not in path.parts:
            files.append((path, path.relative_to(root.parent).as_posix()))
subtitle_docs = root.parent / "자동 자막" / "README.md"
if subtitle_docs.is_file():
    files.append((subtitle_docs, "자동 자막/README.md"))
with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
    for path, name in files:
        archive.write(path, name)
with ZipFile(destination) as archive:
    assert archive.testzip() is None
    assert not any("/data/" in name or name.endswith("/.env") for name in archive.namelist())
print(f"Packaged {len(files)} files ({destination.stat().st_size:,} bytes)")
