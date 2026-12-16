#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_ROOT="${BUILD_ROOT:-/private/tmp/exostudio-build}"
OUT_DIR="${OUT_DIR:-$ROOT/dist}"
VENV="$BUILD_ROOT/venv"
LIBREDWG_ROOT="${LIBREDWG_ROOT:-}"
LIBREDWG_COPYING="${LIBREDWG_COPYING:-}"
LIBREDWG_SOURCE_ARCHIVE="${LIBREDWG_SOURCE_ARCHIVE:-}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Build this application on macOS." >&2
  exit 2
fi
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "This build script targets Apple silicon (arm64)." >&2
  exit 2
fi

mkdir -p "$BUILD_ROOT" "$OUT_DIR"
export PYINSTALLER_CONFIG_DIR="$BUILD_ROOT/pyinstaller-config"
if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install "$ROOT[macos-build]"

cd "$ROOT"
"$VENV/bin/python" "$ROOT/scripts/make_macos_icon.py" "$BUILD_ROOT/exostudio-icon.icns"
PYTHONPATH="$ROOT/src" "$VENV/bin/pyinstaller" \
  --noconfirm \
  --clean \
  --windowed \
  --target-architecture arm64 \
  --name "ExoStudio" \
  --icon "$BUILD_ROOT/exostudio-icon.icns" \
  --osx-bundle-identifier "org.ejepa.exostudio" \
  --paths "$ROOT/src" \
  --collect-all ezdxf \
  --collect-data e_jepa \
  --add-data "$ROOT/docs/product/THIRD_PARTY_NOTICES.txt:licenses" \
  --hidden-import e_jepa.desktop \
  --hidden-import e_jepa.desktop.app \
  --add-data "$ROOT/src/e_jepa/assets/default_hexapod.xml:e_jepa/assets" \
  --distpath "$BUILD_ROOT/dist" \
  --workpath "$BUILD_ROOT/work" \
  --specpath "$BUILD_ROOT/spec" \
  "$ROOT/src/e_jepa/desktop/__main__.py"

APP="$BUILD_ROOT/dist/ExoStudio.app"
if [[ ! -d "$APP" ]]; then
  echo "PyInstaller did not produce the expected .app bundle." >&2
  exit 3
fi

# Optional GPL-3.0-or-later DWG converter bundle. Include the matching license
# text and source archive beside the separate executable and runtime library.
if [[ -n "$LIBREDWG_ROOT" ]]; then
  if [[ ! -x "$LIBREDWG_ROOT/bin/dwgread" || ! -f "$LIBREDWG_ROOT/lib/libredwg.0.dylib" ]]; then
    echo "LIBREDWG_ROOT must contain bin/dwgread and lib/libredwg.0.dylib." >&2
    exit 4
  fi
  if [[ ! -f "$LIBREDWG_COPYING" || ! -f "$LIBREDWG_SOURCE_ARCHIVE" ]]; then
    echo "Set LIBREDWG_COPYING and LIBREDWG_SOURCE_ARCHIVE when bundling LibreDWG." >&2
    exit 4
  fi
  LIBREDWG_RESOURCES="$APP/Contents/Resources/libredwg"
  mkdir -p "$LIBREDWG_RESOURCES/bin" "$LIBREDWG_RESOURCES/lib"
  cp "$LIBREDWG_ROOT/bin/dwgread" "$LIBREDWG_RESOURCES/bin/dwgread"
  cp "$LIBREDWG_ROOT/lib/libredwg.0.dylib" "$LIBREDWG_RESOURCES/lib/libredwg.0.dylib"
  cp "$LIBREDWG_COPYING" "$LIBREDWG_RESOURCES/COPYING"
  cp "$LIBREDWG_SOURCE_ARCHIVE" "$LIBREDWG_RESOURCES/libredwg-source.tar.gz"
fi

mkdir -p "$OUT_DIR"
rm -f "$OUT_DIR/ExoStudio-macOS-arm64.zip"
INFO_PLIST="$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c 'Add :CFBundleVersion string 0.2.0' "$INFO_PLIST"
/usr/libexec/PlistBuddy -c 'Add :LSMinimumSystemVersion string 13.0' "$INFO_PLIST"
# Sign and archive in the local build folder. The managed Documents/Codex
# output folder adds Finder metadata to loose .app directories, which breaks
# their signatures; the archive keeps the signed bundle intact.
chmod -R u+w "$APP"
xattr -cr "$APP"
while IFS= read -r -d '' bundle_dir; do
  xattr -d com.apple.FinderInfo "$bundle_dir" 2>/dev/null || true
done < <(find "$APP" -type d -print0)
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"
ditto -c -k --sequesterRsrc --keepParent \
  "$APP" \
  "$OUT_DIR/ExoStudio-macOS-arm64.zip"
if command -v hdiutil >/dev/null 2>&1; then
  STAGE="$BUILD_ROOT/dmg-stage"
  rm -rf "$STAGE"
  mkdir -p "$STAGE"
  ditto "$APP" "$STAGE/ExoStudio.app"
  ln -s /Applications "$STAGE/Applications"
  if hdiutil create -volname "ExoStudio" \
    -srcfolder "$STAGE" \
    -ov -format UDZO "$OUT_DIR/ExoStudio-macOS-arm64.dmg"; then
    echo "Built DMG: $OUT_DIR/ExoStudio-macOS-arm64.dmg"
  else
    echo "DMG creation is unavailable on this host; the .app and ZIP were built." >&2
  fi
fi
echo "Built app bundle: $APP"
echo "Built zip archive: $OUT_DIR/ExoStudio-macOS-arm64.zip"
