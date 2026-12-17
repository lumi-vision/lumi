#!/bin/bash
set -euo pipefail
test "$(uname -m)" = "$ARCH"
R="$PWD/LUMI.app/Contents/Resources"
mkdir -p "$R/bin"
export UV_PYTHON_INSTALL_DIR="$RUNNER_TEMP/lumi-python"
uv python install 3.12
runtime=$(uv python find --managed-python 3.12 | sed 's|/bin/python[^/]*$||')
cp -Rp "$(cd "$runtime" && pwd -P)" "$R/python"
test ! -L "$R/python"
py="$R/python/bin/python3.12"
"$py" -I -c 'import sys; print(sys.version,sys.prefix)'
install_packages() {
  local folder="$1"; shift
  uv pip install --only-binary=:all: --python "$py" --target "$R/$folder" "$@"
}
install_packages common numpy==1.26.4 av==16.1.0 opencv-python-headless==4.11.0.86 \
  pandas==2.2.3 torch==2.2.2 torchvision==0.17.2 pillow imageio-ffmpeg \
  onnxruntime==1.22.0 'tokenizers>=0.21,<1' pyyaml cryptography certifi truststore python-dotenv
cpu=arm64
if [ "$ARCH" = x86_64 ]; then cpu=x64; fi
cp "$(command -v node)" "$R/bin/node"
lipo "$R/bin/node" -verify_arch "$ARCH"
for name in ffmpeg ffprobe; do
  module="@$name-installer/darwin-$cpu"
  binary=$name
  archive=$(npm pack "$module" --ignore-scripts --loglevel=error)
  tar -xOf "$archive" "package/$binary" > "$R/bin/$name"
  chmod +x "$R/bin/$name"
  lipo "$R/bin/$name" -verify_arch "$ARCH"
  codesign --force --sign - --timestamp=none "$R/bin/$name"
done
"$R/bin/ffmpeg" -version
"$R/bin/ffprobe" -version
"$R/bin/node" --version
install_packages web 'mcp==1.30.0' 'httpx==0.28.1' fastapi python-multipart uvicorn websockets \
  'yt-dlp[default]' 'faster-whisper==1.2.1' 'ctranslate2==4.6.0' av==16.1.0 numpy==1.26.4 onnxruntime==1.22.0
install_packages mcp 'mcp==2.3.0' 'httpx==0.29.0' langchain-core neo4j networkx uvicorn psutil
