#!/bin/bash
set -euo pipefail

project_dir=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$project_dir"

dotenv_path=""
case $# in
    0)
        if [[ -f .env ]]; then dotenv_path="$project_dir/.env"; fi
        ;;
    2)
        if [[ $1 != --env-file || ! -f $2 || ! -r $2 ]]; then
            printf 'Pass a readable file with --env-file PATH.\n' >&2
            exit 1
        fi
        dotenv_path=$(cd "$(dirname "$2")" && printf '%s/%s' "$PWD" "$(basename "$2")")
        ;;
    *)
        printf 'Usage: %s [--env-file PATH]\n' "$0" >&2
        exit 1
        ;;
esac

xcrun --find swiftc >/dev/null
python_path="$project_dir/.venv/bin/python"
if ! "$python_path" -c 'import dotenv, fastapi, uvicorn, xgboost' 2>/dev/null; then
    uv sync --locked --python 3.12
fi

applications="$HOME/Applications"
destination="$applications/UKAB.app"
mkdir -p "$applications"
if [[ -e $destination || -L $destination ]]; then
    existing_id=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' \
        "$destination/Contents/Info.plist" 2>/dev/null || true)
    if [[ -L $destination || $existing_id != com.ukab.FightDashboard ]]; then
        printf 'Another app already occupies %s.\n' "$destination" >&2
        exit 1
    fi
fi

staging=$(mktemp -d "$applications/.ukab-install.XXXXXXXX")
bundle="$staging/UKAB.app"
backup="$staging/Previous UKAB.app"

cleanup() {
    if [[ -e $backup && ! -e $destination ]]; then
        if ! mv "$backup" "$destination"; then
            printf 'The previous app is saved at %s.\n' "$backup" >&2
            return 1
        fi
    fi
    rm -rf "$staging"
}
trap cleanup EXIT

resources="$bundle/Contents/Resources"
mkdir -p "$bundle/Contents/MacOS" "$resources"
cp macos/Info.plist "$bundle/Contents/Info.plist"
"$python_path" - "$resources/UKABConfiguration.plist" "$project_dir" "$python_path" "$dotenv_path" <<'PY'
import plistlib
import sys

output, project_path, python_path, dotenv_path = sys.argv[1:]
configuration = {"projectPath": project_path, "pythonPath": python_path}
if dotenv_path:
    configuration["dotenvPath"] = dotenv_path
with open(output, "wb") as file:
    plistlib.dump(configuration, file)
PY

MACOSX_DEPLOYMENT_TARGET=13.0 xcrun swiftc -O -parse-as-library \
    macos/UKAB.swift -o "$bundle/Contents/MacOS/UKAB"

iconset="$staging/UKAB.iconset"
mkdir "$iconset"
xcrun swift macos/MakeIcon.swift "$staging/UKAB.png"
for size in 16 32 128 256 512; do
    retina=$((size * 2))
    sips -z "$size" "$size" "$staging/UKAB.png" \
        --out "$iconset/icon_${size}x${size}.png" >/dev/null
    sips -z "$retina" "$retina" "$staging/UKAB.png" \
        --out "$iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$resources/UKAB.icns"

codesign --force --sign - "$bundle"
codesign --verify --strict "$bundle"
if [[ -e $destination ]]; then mv "$destination" "$backup"; fi
mv "$bundle" "$destination"
printf 'Installed %s\n' "$destination"
