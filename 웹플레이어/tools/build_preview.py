from base64 import b64encode
from pathlib import Path

root = Path(__file__).resolve().parents[1]
web = root / "web"
html = (web / "index.html").read_text(encoding="utf-8")
for name in ("logo-light.png", "logo-dark.png", "icon-light.png", "icon-dark.png", "touch-icon.png"):
    encoded = b64encode((web / name).read_bytes()).decode("ascii")
    html = html.replace("/assets/" + name, "data:image/png;base64," + encoded)

theme = (web / "theme.js").read_text(encoding="utf-8")
html = html.replace('<script src="/assets/theme.js"></script>', "<script>" + theme + "</script>")
css = (root / "web" / "styles.css").read_text(encoding="utf-8")
script = "\n".join(
    (root / "web" / name).read_text(encoding="utf-8")
    for name in ("local.js", "danger-skip.js", "app.js")
)
html = html.replace('<link rel="stylesheet" href="/assets/styles.css">', "<style>" + css + "</style>")
for name in ("danger-skip.js", "app.js"):
    html = html.replace(f'<script defer src="/assets/{name}"></script>', "")
html = html.replace("</body>", "<script>" + script.replace("</script", "<\\/script") + "</script></body>")
(root / "LUMI-preview.html").write_text(html, encoding="utf-8", newline="\n")
