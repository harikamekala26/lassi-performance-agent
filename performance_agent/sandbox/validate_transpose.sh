#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SOURCE="$ROOT/workloads/transpose"

CANDIDATE="${1:-optimized}"

case "$CANDIDATE" in
    optimized|incorrect) ;;
    *)
        echo "Unsupported control candidate"
        exit 2
        ;;
esac

RUN_ID="transpose-${CANDIDATE}-$(date +%Y%m%d-%H%M%S)-$$"
OUT="$ROOT/runs/$RUN_ID"

mkdir "$OUT"

IMAGE="gcc@sha256:de5c5093e2ceb5c09901ed541ecab0660d1f01b7fd79587ad0294fa758a1690e"

echo "RUN ID: $RUN_ID"
echo "CANDIDATE: $CANDIDATE"

shasum -a 256 \
    "$SOURCE/baseline.cpp" \
    "$SOURCE/$CANDIDATE.cpp" \
    "$SOURCE/correctness.cpp" \
    > "$OUT/source-hashes.txt"

set +e

docker run --rm \
    --pull never \
    --platform linux/arm64 \
    --network none \
    --read-only \
    --cap-drop ALL \
    --security-opt no-new-privileges \
    --memory 1g \
    --memory-swap 1g \
    --cpus 1 \
    --pids-limit 64 \
    --user 65534:65534 \
    --ulimit core=0:0 \
    --ulimit fsize=67108864:67108864 \
    --tmpfs /tmp:rw,exec,nosuid,nodev,size=256m,mode=1777 \
    --mount "type=bind,source=$SOURCE,target=/src,readonly" \
    --workdir /tmp \
    "$IMAGE" \
    timeout --kill-after=5s 180s \
    sh -c '
        g++ -std=c++17 -O3 \
            /src/baseline.cpp \
            "/src/$1.cpp" \
            /src/correctness.cpp \
            -o /tmp/validate || exit 20

        /tmp/validate
    ' sh "$CANDIDATE" \
    > "$OUT/correctness-output.txt" \
    2> "$OUT/stderr.txt"

STATUS=$?

set -e

echo "$STATUS" > "$OUT/exit-code.txt"

echo "===== CORRECTNESS SUMMARY ====="
tail -n 3 "$OUT/correctness-output.txt"

echo "===== EXIT STATUS ====="
echo "$STATUS"

echo "===== STDERR ====="
cat "$OUT/stderr.txt"

echo "===== REPORT DIRECTORY ====="
echo "$OUT"

exit "$STATUS"
