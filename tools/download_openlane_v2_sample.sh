#!/usr/bin/env bash
# Download the ~300 MB OpenLane-V2 sample split and extract it into data/.
#
# The file is a Google Drive link:
#   https://drive.google.com/file/d/1Ni-L6u1MGKJRAfUXm39PdBIxdk_ntdc6
# md5 21c607fa5a1930275b7f1409b25042a0
#
# The sandbox proxy rejects drive.google.com ("403 host is not on the allow
# list"). Run this on the Mac, or add drive.google.com and
# *.googleusercontent.com to the allowlist. If gdown is missing:
#   python3 -m pip install gdown
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/data"
ZIP="$DEST/openlane_v2_sample.zip"
MD5="21c607fa5a1930275b7f1409b25042a0"

mkdir -p "$DEST"

if [[ ! -f "$ZIP" ]]; then
  echo "== downloading sample (~300 MB) =="
  if command -v gdown >/dev/null 2>&1; then
    gdown 1Ni-L6u1MGKJRAfUXm39PdBIxdk_ntdc6 -O "$ZIP"
  else
    python3 -m gdown 1Ni-L6u1MGKJRAfUXm39PdBIxdk_ntdc6 -O "$ZIP"
  fi
else
  echo "== using existing $ZIP =="
fi

echo "== md5 =="
if command -v md5sum >/dev/null 2>&1; then
  ACTUAL="$(md5sum "$ZIP" | awk '{print $1}')"
else
  ACTUAL="$(md5 -q "$ZIP")"
fi
echo "$ACTUAL  $ZIP"
if [[ "$ACTUAL" != "$MD5" ]]; then
  echo "md5 mismatch (expected $MD5); re-download before extracting" >&2
  exit 1
fi

echo "== extract =="
unzip -q -o "$ZIP" -d "$DEST"
find "$DEST/OpenLane-V2" -maxdepth 2 -type d | head -20

echo
DICT="data_dict_sample.json"
[[ -f "$DEST/OpenLane-V2/$DICT" ]] || DICT="data_dict_example.json"
echo "Next:"
echo "  python tools/data_process.py --data-dict $DICT --subset sample"
