#!/usr/bin/env bash
# Download and unpack a shared wallaby snapshot. Supply a SHA-256 to verify it.
set -euo pipefail
if (( $# < 1 || $# > 3 )); then
    echo "Usage: $0 PUBLIC_YANDEX_DISK_FILE_URL [NEW_DIRECTORY] [ARCHIVE_SHA256]" >&2
    exit 2
fi
target=${2:-wallaby_real_uint8}
mkdir -p "$(dirname "$target")"
if [[ -e "$target" || -L "$target" ]]; then
    echo "Destination already exists: $target" >&2
    exit 1
fi
work=$(mktemp -d "$(dirname "$target")/.wallaby-download.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
curl --fail --silent --show-error --retry 3 --get \
    --data-urlencode "public_key=$1" \
    https://cloud-api.yandex.net/v1/disk/public/resources/download -o "$work/link.json"
url=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["href"])' "$work/link.json")
curl --fail --location --silent --show-error --retry 3 --proto '=https' \
    --proto-redir '=https' "$url" -o "$work/snapshot.zip"
python3 - "$work" "$target" "${3:-}" <<'PY'
import hashlib
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

work = Path(sys.argv[1])
archive = work / 'snapshot.zip'
expected = sys.argv[3]
if expected and hashlib.sha256(archive.read_bytes()).hexdigest() != expected.lower():
    raise SystemExit('Archive SHA-256 mismatch')
stage = work / 'extracted'
with zipfile.ZipFile(archive) as z:
    snapshot = json.loads(z.read('snapshot.json'))
    if snapshot['format_version'] != 2 or snapshot['label'] != 'wallaby_real_uint8':
        raise SystemExit('Expected a wallaby uint8 snapshot')
    if expected:
        identity = {k: v for k, v in snapshot.items() if k != 'snapshot_id'}
        if hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() != snapshot['snapshot_id']:
            raise SystemExit('Snapshot ID mismatch')
    rows = snapshot['files']
    if not {'canonical_real/manifests/real_train_manifest.jsonl',
            'canonical_real/manifests/real_val_manifest.jsonl',
            'canonical_real/uint8_cache/train/metadata.json',
            'canonical_real/uint8_cache/val/metadata.json'} <= rows.keys():
        raise SystemExit('Missing model inputs')
    for name, digest in rows.items():
        path = PurePosixPath(name)
        if path.parts[:1] != ('canonical_real',) or '..' in path.parts or path.as_posix() != name:
            raise SystemExit('Invalid snapshot member')
        content = z.read('data/' + name)
        if expected and hashlib.sha256(content).hexdigest() != digest:
            raise SystemExit('Payload SHA-256 mismatch: ' + name)
        dest = stage / 'data' / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
    (stage / 'snapshot.json').write_bytes(z.read('snapshot.json'))
stage.rename(sys.argv[2])
print(Path(sys.argv[2]) / 'data/canonical_real')
PY
