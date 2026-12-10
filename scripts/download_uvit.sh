#!/usr/bin/env bash
# Fetch the pretrained ImageNet64 U-ViT-M/4 state_dict from a shared file on Yandex Disk.
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: $0 PUBLIC_YANDEX_DISK_FILE_URL [CHECKPOINT_PATH]" >&2
    exit 2
fi

target=${2:-assets/imagenet64_uvit_mid.pth}
if [[ -e "$target" || -L "$target" ]]; then
    echo "Destination already exists: $target" >&2
    exit 1
fi
parent=$(dirname "$target")
mkdir -p "$parent"
tmp=$(mktemp "$parent/.uvit-download.XXXXXXXX")
trap 'rm -f -- "$tmp"' EXIT

url=$(curl --fail --silent --show-error --retry 3 --get \
    --data-urlencode "public_key=$1" \
    https://cloud-api.yandex.net/v1/disk/public/resources/download | \
    python3 -c 'import json, sys; print(json.load(sys.stdin)["href"])')
curl --fail --location --silent --show-error --retry 3 --proto '=https' \
    --proto-redir '=https' --output "$tmp" "$url"
if [[ ! -s "$tmp" ]]; then
    echo "Empty checkpoint download" >&2
    exit 1
fi
ln "$tmp" "$target"
echo "$target"
