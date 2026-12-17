#!/bin/bash
set -euo pipefail
src="$PWD/웹플레이어"
mac="$src/desktop/mac"
app="$PWD/LUMI.app"
R="$app/Contents/Resources"
cp -R "$src/resources" "$src/models" "$R/"
cp "$src/relay/public.json" "$R/resources/relay.json"
cp "$mac/launch.py" "$R/"
if find "$R" \( -name evidence.sqlite3 -o -name pdf_rag \) -print -quit | grep -q .; then
    echo "Unexpected paper index in app bundle" >&2
    exit 1
fi
mkdir -p "$app/Contents/MacOS"
cp "$mac/Info.plist" "$app/Contents/"
plutil -lint "$app/Contents/Info.plist"
swiftc -O -target "$ARCH-apple-macosx15.0" "$mac/Launcher.swift" -o "$app/Contents/MacOS/LUMI"
icons="$RUNNER_TEMP/LUMI.iconset"
mkdir -p "$icons"
for size in 16 32 128 256 512; do
    base="$icons/icon_${size}x$size"
    sips -z "$size" "$size" "$R/resources/apps/web_player/web/touch-icon.png" --out "$base.png" >/dev/null
    sips -z "$((size*2))" "$((size*2))" "$R/resources/apps/web_player/web/touch-icon.png" --out "$base@2x.png" >/dev/null
done
iconutil -c icns "$icons" -o "$R/LUMI.icns"
PYTHONPATH="$R/web:$R/common:$R/resources:$R" "$R/python/bin/python3.12" -s -c 'import cv2, numpy, torch, torchvision, av, onnxruntime, httpx, fastapi; print(torch.__version__)'
PYTHONPATH="$R/mcp:$R/common:$R/resources:$R" "$R/python/bin/python3.12" -s -c 'import mcp, neo4j, langchain_core'
find "$R" -type l -exec "$R/python/bin/python3.12" -I -c '
import os,sys
from pathlib import Path
for p in map(Path,sys.argv[2:]):
    if os.path.isabs(os.readlink(p)) or not p.resolve().is_relative_to(sys.argv[1]):
        raise RuntimeError(str(p))
' "$R" {} +
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict --verbose=2 "$app"
PYTHONPATH="$R/web:$R/common:$R/resources:$R" "$R/python/bin/python3.12" -B -s "$src/tools/check_player.py"
archive="$PWD/LUMI-macOS-$ARCH.zip"
ditto -c -k --norsrc --keepParent "$app" "$archive"
shasum -a 256 "$archive"
testdir="$RUNNER_TEMP/루미 실행 테스트"
ditto -x -k "$archive" "$testdir"
cd "$testdir"
codesign --verify --deep --strict LUMI.app
R="$PWD/LUMI.app/Contents/Resources"
# Disable the public relay in the test copy only. No remote requests during verification.
mv "$R/resources/relay.json" "$RUNNER_TEMP/test-relay.json"
export HOME="$testdir/profile"
mkdir -p "$HOME"
trap 'tail -n 50 "$HOME/Library/Application Support/LUMI/"*.log || true' ERR
"$R/bin/ffmpeg" -loglevel error -f lavfi -i "nullsrc=s=480x270:r=24:d=2,geq=lum='if(lt(mod(X,20),10),220,30)':cb=128:cr=128" \
    -f lavfi -i "sine=frequency=440:duration=2" -pix_fmt yuv420p -c:v libx264 -c:a aac stripes.mp4
"$R/bin/ffmpeg" -loglevel error -f lavfi -i "color=0x303030:s=480x270:r=24:d=2,drawbox=w=300:h=270:t=fill:color=white:enable='lt(mod(n,6),3)'" \
    -f lavfi -i "sine=frequency=440:duration=2" -pix_fmt yuv420p -c:v libx264 -c:a aac pulse.mp4
"$R/bin/ffprobe" -v error -show_entries stream=codec_name stripes.mp4
PYTHONPATH="$R/web:$R/common" "$R/python/bin/python3.12" -s -u "$mac/smoke.py"
