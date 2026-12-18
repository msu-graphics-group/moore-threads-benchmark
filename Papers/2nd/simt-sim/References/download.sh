#!/usr/bin/env bash
# Prepared by `Hermes/DeepSeek-v4.1-Flash`
# Download the papers listed in REFERENCES.md into this directory.
# Usage: ./download.sh [--force]
# Without --force, valid existing PDFs are skipped.

set -euo pipefail

FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        -h|--help)
            echo "Usage: $(basename "$0") [--force]"
            echo "Downloads the PDFs referenced by REFERENCES.md into $(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)."
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"

papers=(
    "2009_Bakhoda.pdf|https://people.ece.ubc.ca/aamodt/publications/papers/gpgpusim.ispass09.pdf"
    "2009_Hong.pdf|https://faculty.cc.gatech.edu/~hyesoon/hong_isca09.pdf"
    "2010_Collange.pdf|https://hal.science/hal-00359342/document"
    "2014_Huang.pdf|https://hsienhsinlee.github.io/MARS/pub/micro14.pdf"
    "2014_Malhotra.pdf|https://srsarangi.github.io/files/papers/gputejas.pdf"
    "2017_Gong.pdf|https://ispass.org/ispass2017/slides/gong_multi2sim.pdf"
    "2018_Jia.pdf|https://arxiv.org/pdf/1804.06826"
    "2020_Khairy.pdf|https://people.ece.ubc.ca/aamodt/publications/papers/accelsim.isca2020.pdf"
    "2021_Villa.pdf|https://d1qx31qr3h6wln.cloudfront.net/publications/HPCA_2021_NVArchSim.pdf"
    "2026_Yu.pdf|https://arxiv.org/pdf/2609.15311"
)

is_pdf() {
    local f=$1
    [ -s "$f" ] || return 1
    head -c 5 "$f" | grep -aq '^%PDF-' || return 1
    tail -c 2048 "$f" | grep -aq '%%EOF' || return 1
}

download_ranged() {
    # NVArchSim's CloudFront endpoint can truncate a long single-stream
    # download. Fetch it with Range requests and reassemble. This also
    # works as a fallback for servers that support byte ranges.
    local url=$1 out=$2
    python3 - "$url" "$out" <<'PY'
import os
import sys
import time
import urllib.request

url, out = sys.argv[1], sys.argv[2]
part = out + ".part"
chunk = 16366  # CloudFront's edge here caps a response at this size
start = 0
total = None

with open(part, "wb") as f:
    while True:
        end = start + chunk - 1
        if total is not None:
            end = min(end, total - 1)
        req = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": "Mozilla/5.0 (SIMT-Sim reference downloader)",
            },
        )
        last_err = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = r.read()
                    status = r.status
                    content_range = r.headers.get("Content-Range")
                break
            except Exception as e:
                last_err = e
                if attempt == 4:
                    raise
                time.sleep(1.5)
        if status == 200:
            # Server ignored Range and sent the whole file.
            f.write(data)
            start = len(data)
            break
        if not data:
            break
        if content_range and "/" in content_range:
            total = int(content_range.rsplit("/", 1)[1])
        f.write(data)
        start += len(data)
        if total is not None and start >= total:
            break
        if content_range is None:
            raise RuntimeError("206 response without Content-Range")

print(f"{out}: {start} bytes")
os.replace(part, out)
PY
}

fetch() {
    local name=$1 url=$2 tmp="$name.part"

    if [ "$FORCE" -eq 0 ] && [ -f "$name" ] && is_pdf "$name"; then
        printf '  = %s (exists)\n' "$name"
        return 0
    fi

    rm -f "$name" "$tmp"
    printf '  -> %s\n' "$name"

    if [ "$name" = "2021_Villa.pdf" ]; then
        # Avoid a long timeout on the known-flaky CloudFront single stream.
        if command -v python3 >/dev/null 2>&1 && download_ranged "$url" "$tmp" && is_pdf "$tmp"; then
            mv "$tmp" "$name"
            return 0
        fi
    else
        if curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 --max-time 180 \
            -o "$tmp" "$url" && is_pdf "$tmp"; then
            mv "$tmp" "$name"
            return 0
        fi
    fi

    rm -f "$tmp" "$tmp.part"
    if command -v python3 >/dev/null 2>&1 && download_ranged "$url" "$tmp" && is_pdf "$tmp"; then
        mv "$tmp" "$name"
        return 0
    fi

    rm -f "$tmp" "$tmp.part"
    printf 'ERROR: failed to download %s from %s\n' "$name" "$url" >&2
    return 1
}

echo "Downloading reference PDFs into $SCRIPT_DIR"
failed=0
for entry in "${papers[@]}"; do
    name=${entry%%|*}
    url=${entry#*|}
    if ! fetch "$name" "$url"; then
        failed=1
    fi
done

if [ "$failed" -ne 0 ]; then
    echo "One or more downloads failed." >&2
    exit 1
fi
echo "Done: ${#papers[@]} PDFs in $SCRIPT_DIR"
