from pathlib import Path

root = Path(__file__).resolve().parents[1]
html = (root / "web" / "index.html").read_text(encoding="utf-8")
css = (root / "web" / "styles.css").read_text(encoding="utf-8")
script = "\n".join(
    (root / "web" / name).read_text(encoding="utf-8")
    for name in ("local.js", "danger-skip.js", "app.js")
)
html = html.replace('<link rel="icon" href="/assets/favicon.svg" type="image/svg+xml">', "")
html = html.replace('<link rel="stylesheet" href="/assets/styles.css">', "<style>" + css + "</style>")
for name in ("danger-skip.js", "app.js"):
    html = html.replace(f'<script defer src="/assets/{name}"></script>', "")
html = html.replace("</body>", "<script>" + script.replace("</script", "<\\/script") + "</script></body>")
(root / "LUMI-preview.html").write_text(html, encoding="utf-8", newline="\n")
