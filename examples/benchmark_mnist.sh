#!/bin/sh
# benchmark_mnist.sh — train both MNIST presets on all 60 000 training images
# and test on the 10 000 test images. Needs `cmake --build build --target data`. Slow: a few minutes.
# Usage: sh examples/benchmark_mnist.sh [path/to/neuromz]
set -e
B=${1:-./build/neuromz}
# never the user's client.conf: local mode, every run guarded (tests/isolate.sh)
NMZ_ISOLATE_SH="$(cd "$(dirname "$0")/../tests" && pwd)/isolate.sh"
. "$NMZ_ISOLATE_SH"
NMZ_ISO=$(mktemp -d "${TMPDIR:-/tmp}/nmz_iso.XXXXXX") || exit 1
trap 'rm -rf "$NMZ_ISO"' EXIT
nmz_isolate "$NMZ_ISO" "$B" || exit 2
OUT=build/bench
mkdir -p "$OUT"
[ -f data/train-images-idx3-ubyte ] || { echo "MNIST missing: run: cmake --build build --target data" >&2; exit 1; }

for p in mnist-cnn mnist-mlp; do
    echo "== $p"
    "$B" new --preset "$p" --seed 42 -o "$OUT/$p.nmz" | tail -1   # seed 42: the same run every time
    start=$(date +%s)
    "$B" -m "$OUT/$p.nmz" train mnist -o "$OUT/$p.nmz" | grep -E "epoch|Trained|Converged"
    end=$(date +%s)
    "$B" -m "$OUT/$p.nmz" test mnist | sed -n 2p
    echo "   wall time for training: $((end - start)) s"
done

# the naive-vs-im2col convolution timing is a library benchmark:
# `cmake --build build --target bench` in the neuromz repository
