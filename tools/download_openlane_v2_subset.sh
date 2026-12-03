#!/usr/bin/env bash
# Download the first OpenLane-V2 subset_A image shard plus the annotations this
# repo actually reads, then extract both into data/OpenLane-V2/.
#
# Why these two files are enough for LaneSegNet
# ---------------------------------------------
#   OpenLane-V2_subset_A_image_0.tar      ~14.0 GB   train images, shard 0/7
#   OpenLane-V2_subset_A_info-ls.tar      ~252 MB    Map Element Bucket
#                                                    (*-ls.json for all splits)
#
# The 8.8 GB `info.tar` is the OpenLane Topology annotation set (`.json`) and
# is not read by this repo; `sample` is the 300 MB smoke-test archive. Use
# --with-full-info / --with-sample (or --suggested) if you want them anyway.
# image_7/image_8 hold the official val/test images; --shard 7/8 fetches them.
#
#   --suggested = sample + full info + info-ls + image_0 (the four files
#                 recommended in the project notes).
#
# Official table: https://github.com/OpenDriveLab/OpenLane-V2/tree/v2.1.0/data
# Mirrors (manual, login required): Baidu Yun links are listed in that table.
#
# Usage:
#   bash tools/download_openlane_v2_subset.sh                 # image_0 + info-ls
#   bash tools/download_openlane_v2_subset.sh --suggested
#   bash tools/download_openlane_v2_subset.sh --shard 1       # another image shard
#   bash tools/download_openlane_v2_subset.sh --no-extract
#   bash tools/download_openlane_v2_subset.sh --proxy http://host:port
#   bash tools/download_openlane_v2_subset.sh --socks5 socks5://host:port
#
# Then:
#   python tools/prepare_openlane_v2_subset_2to8.py
#   # config: projects/configs/lanesegnet_r18_olv2_local_2to8.py
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/data/OpenLane-V2"
CACHE="$ROOT/data/_downloads"
PYTHON="${PYTHON:-python3}"
SHARD=0
EXTRACT=1
WITH_FULL_INFO=0
WITH_SAMPLE=0
FORCE=0
DELETE_ARCHIVES=0
PROXY=""
SOCKS5=""

# Google Drive IDs / md5 / approximate size, from the v2.1.0 data README and
# data/OpenLane-V2/openlanev2.md5.
declare -A IMAGE_ID=(
  [0]=1jio4Gj3dNlXmSzebO6D7Uy5oz4EaTNTq
  [1]=1IgnvZ2UljL49AzNV6CGNGFLQo6tjNFJq
  [2]=1ViEsK5hukjMGfOm_HrCiQPkGArWrT91o
  [3]=1r3NYauV0JIghSmEihTxto0MMoyoh4waK
  [4]=1aBe5yxNBew11YRRu-srQNwc5OloyKP4r
  [5]=1Or-Nmsq4SU24KNe-cn9twVYVprYPUd_y
  [6]=1mSWU-2nMzCO5PGF7yF9scoPntWl7ItfZ
  [7]=19N5q-zbjE2QWngAT9xfqgOR3DROTAln0
  [8]=1CvT9w0q8vPldfaajI5YsAqM0ZINT1vJv
)
declare -A IMAGE_MD5=(
  [0]=8ade7daeec1b64f8ab91a50c81d812f6
  [1]=c78e776f79e2394d2d5d95b7b5985e0f
  [2]=4bf09079144aa54cb4dcd5ff6e00cf79
  [3]=fd9e64345445975f462213b209632aee
  [4]=ae07e48c88ea2c3f6afbdf5ff71e9821
  [5]=df62c1f6e6b3fb2a2a0868c78ab19c92
  [6]=7bff1ce30329235f8e0f25f6f6653b8f
  [7]=c73af4a7aef2692b96e4e00795120504
  [8]=fb2f61e7309e0b48e2697e085a66a259
)
declare -A IMAGE_SIZE=(
  [0]=14.0G [1]=14.3G [2]=14.2G [3]=14.4G [4]=14.5G
  [5]=14.2G [6]=14.4G [7]=21.0G [8]=21.2G
)
INFO_LS_ID=14Wr2Gv2kyogY7_ZLEClqY0-Uhz4S109f
INFO_LS_MD5=1c1f9d49ecd47d6bc5bf093f38fb68c9
INFO_LS_NAME=OpenLane-V2_subset_A_info-ls.tar
FULL_INFO_ID=1t47lNF4H3WhSsAqgsl9lSLIeO0p6n8p4
FULL_INFO_MD5=95bf28ccf22583d20434d75800be065d
FULL_INFO_NAME=OpenLane-V2_subset_A_info.tar
SAMPLE_ID=1Ni-L6u1MGKJRAfUXm39PdBIxdk_ntdc6
SAMPLE_MD5=21c607fa5a1930275b7f1409b25042a0
SAMPLE_NAME=OpenLane-V2_sample.tar

usage() { sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --cache) CACHE="$2"; shift 2 ;;
    --shard) SHARD="$2"; shift 2 ;;
    --suggested) WITH_FULL_INFO=1; WITH_SAMPLE=1; shift ;;
    --with-full-info) WITH_FULL_INFO=1; shift ;;
    --with-sample) WITH_SAMPLE=1; shift ;;
    --no-extract) EXTRACT=0; shift ;;
    --force) FORCE=1; shift ;;
    --delete-archives) DELETE_ARCHIVES=1; shift ;;
    --proxy) PROXY="$2"; shift 2 ;;
    --socks5) SOCKS5="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -n "$PROXY" ]]; then
  export http_proxy="$PROXY" https_proxy="$PROXY" HTTP_PROXY="$PROXY" HTTPS_PROXY="$PROXY"
fi
if [[ -n "$SOCKS5" ]]; then
  export all_proxy="$SOCKS5" ALL_PROXY="$SOCKS5"
fi

if [[ -z "${IMAGE_ID[$SHARD]:-}" ]]; then
  echo "shard must be 0..8 (got $SHARD); 0-6=train, 7=val, 8=test" >&2
  exit 2
fi

mkdir -p "$CACHE" "$DEST"

md5_of() {
  if command -v md5sum >/dev/null 2>&1; then
    md5sum "$1" | awk '{print $1}'
  else
    md5 -q "$1"
  fi
}

check_free_space() {
  local need_gb="$1" avail_gb
  avail_gb=$(df -Pk "$CACHE" | awk 'NR==2 {printf "%d", $4/1024/1024}')
  if (( avail_gb < need_gb )); then
    echo "need ~${need_gb} GB free under $CACHE, have ${avail_gb} GB" >&2
    exit 1
  fi
}

download_gdrive() {
  local id="$1" out="$2" name="$3" want_md5="$4"
  if [[ $FORCE -eq 0 && -f "$out" ]]; then
    local got
    got="$(md5_of "$out")"
    if [[ "$got" == "$want_md5" ]]; then
      echo "== $name already downloaded (md5 ok) =="
      return 0
    fi
    echo "== $name exists but md5 is $got; resuming/repairing =="
  fi
  if [[ $FORCE -eq 1 ]]; then
    rm -f "$out" "$out.part"
  fi

  echo "== downloading $name =="
  # Use the bounded-range downloader. On this Drive endpoint an open-ended
  # `Range: bytes=N-` (what gdown --continue and curl -C - send) is answered
  # with 200 + an HTML confirm page, which makes gdown rename a partial file to
  # the final name without appending anything. Bounded ranges get a 206, so
  # tools/download_gdrive_chunked.py can always resume from the file size.
  local url="https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t"
  if "$PYTHON" "$ROOT/tools/download_gdrive_chunked.py" --url "$url" --out "$out" \
       --expect-md5 "$want_md5"; then
    :
  elif command -v gdown >/dev/null 2>&1; then
    echo "chunked downloader failed; falling back to gdown" >&2
    gdown "$id" -O "$out" --continue
  elif "$PYTHON" -c 'import gdown' >/dev/null 2>&1; then
    echo "chunked downloader failed; falling back to gdown" >&2
    "$PYTHON" -m gdown "$id" -O "$out" --continue
  else
    echo "chunked downloader failed and gdown is not installed" >&2
    exit 1
  fi

  # A Drive warning page is ~2 KB of HTML; fail before hashing 14 GB.
  if head -c 16 "$out" 2>/dev/null | grep -qi '<!DOCTYPE\|<html'; then
    echo "$name downloaded an HTML page, not the archive (Drive quota/confirm?)" >&2
    rm -f "$out"
    exit 1
  fi

  echo "== md5 $name =="
  local got
  got="$(md5_of "$out")"
  echo "$got  $out"
  if [[ "$got" != "$want_md5" ]]; then
    echo "md5 mismatch for $name (expected $want_md5)" >&2
    echo "rerun with --force, or delete $out and retry" >&2
    exit 1
  fi
}

extract_archive() {
  local archive="$1"
  [[ -f "$archive" ]] || { echo "missing $archive" >&2; return 1; }
  # The official tars either start with './train/...' or 'OpenLane-V2/train/...'.
  # Normalise both so DEST always ends up as data/OpenLane-V2/train/...
  local first target
  first="$(tar -tf "$archive" 2>/dev/null | head -n 1 || true)"
  first="${first#./}"
  first="${first%%/*}"
  target="$DEST"
  if [[ "$first" == "OpenLane-V2" ]]; then
    target="$(dirname "$DEST")"
  fi
  mkdir -p "$DEST"
  echo "== extracting $(basename "$archive") -> $target =="
  if tar -tzf "$archive" >/dev/null 2>&1; then
    tar -xzf "$archive" -C "$target"
  else
    tar -xf "$archive" -C "$target"
  fi
}

shard_gb="${IMAGE_SIZE[$SHARD]%%.*}"
need_gb=$(( shard_gb * 2 + 3 ))
check_free_space "$need_gb"

if [[ $WITH_SAMPLE -eq 1 ]]; then
  download_gdrive "$SAMPLE_ID" "$CACHE/$SAMPLE_NAME" "$SAMPLE_NAME" "$SAMPLE_MD5"
fi
download_gdrive "${IMAGE_ID[$SHARD]}" "$CACHE/OpenLane-V2_subset_A_image_${SHARD}.tar" \
  "OpenLane-V2_subset_A_image_${SHARD}.tar" "${IMAGE_MD5[$SHARD]}"
if [[ $WITH_FULL_INFO -eq 1 ]]; then
  download_gdrive "$FULL_INFO_ID" "$CACHE/$FULL_INFO_NAME" "$FULL_INFO_NAME" "$FULL_INFO_MD5"
fi
download_gdrive "$INFO_LS_ID" "$CACHE/$INFO_LS_NAME" "$INFO_LS_NAME" "$INFO_LS_MD5"

if [[ $EXTRACT -eq 1 ]]; then
  [[ $WITH_SAMPLE -eq 1 ]] && extract_archive "$CACHE/$SAMPLE_NAME"
  extract_archive "$CACHE/OpenLane-V2_subset_A_image_${SHARD}.tar"
  [[ $WITH_FULL_INFO -eq 1 ]] && extract_archive "$CACHE/$FULL_INFO_NAME"
  extract_archive "$CACHE/$INFO_LS_NAME"
  echo
  echo "== extracted segments =="
  find "$DEST" -mindepth 2 -maxdepth 2 -type d \
    \( -path '*/train/*' -o -path '*/val/*' -o -path '*/test/*' \) | head -n 10
fi

if [[ $DELETE_ARCHIVES -eq 1 ]]; then
  rm -f "$CACHE/OpenLane-V2_subset_A_image_${SHARD}.tar"
  [[ $WITH_FULL_INFO -eq 1 ]] && rm -f "$CACHE/$FULL_INFO_NAME"
  rm -f "$CACHE/$INFO_LS_NAME"
  echo "deleted archives under $CACHE"
fi

echo
echo "Next:"
echo "  python tools/prepare_openlane_v2_subset_2to8.py"
echo "  # then train with projects/configs/lanesegnet_r18_olv2_local_2to8.py"
