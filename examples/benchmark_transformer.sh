#!/bin/sh
# benchmark_transformer.sh — a small decoder-only Transformer against
# the LSTM and the GRU of benchmark_gated.sh with about the same number of weights
# (char-gpt 32 043 / 64:lstm 32 107 / 75:gru 32 400 on Alice), on Alice and on
# Kalila wa-Dimna; then the best Transformer that trains in about 20 minutes
# on one laptop core; the KV cache; the
# attention patterns of the trained models; the gradient-survival comparison.
# The books need `cmake --build build --target data-text`. Slow: about two hours on a laptop CPU.
# Usage: sh examples/benchmark_transformer.sh [neuromz] [names] [alice] [kalila] [big]
# (the matrix-product timing is a library benchmark: `--target bench` in neuromz)
set -e
B=${1:-./build/neuromz}
# never the user's client.conf: local mode, every run guarded (tests/isolate.sh)
NMZ_ISOLATE_SH="$(cd "$(dirname "$0")/../tests" && pwd)/isolate.sh"
. "$NMZ_ISOLATE_SH"
NMZ_ISO=$(mktemp -d "${TMPDIR:-/tmp}/nmz_iso.XXXXXX") || exit 1
trap 'rm -rf "$NMZ_ISO"' EXIT
nmz_isolate "$NMZ_ISO" "$B" || exit 2
[ $# -gt 0 ] && shift
OUT=build/bench
mkdir -p "$OUT"
WHICH=${*:-names alice kalila big}
GPT="text 128 32:embed 32:heads=4 32:heads=4 V:out"

# run NAME DATA NEW-ARGS... -- GEN-ARGS...   (create, train, report, sample)
run() {
    name=$1; data=$2; shift 2
    n=0
    for a in "$@"; do [ "$a" = "--" ] && break; n=$((n + 1)); done
    echo "== $name"
    i=0; newargs=""; genargs=""
    for a in "$@"; do
        if [ $i -lt $n ]; then newargs="$newargs $a"; elif [ $i -gt $n ]; then genargs="$genargs $a"; fi
        i=$((i + 1))
    done
    # V:out below is the output of a model whose vocabulary is the data's characters: its size, from new's message
    norm=""   # the vocabulary after the model's text normalisation, if any
    case " $newargs " in *" --strip-diacritics "*) norm="$norm --strip-diacritics" ;; esac
    case " $newargs " in *" --unify-alef "*) norm="$norm --unify-alef" ;; esac
    # shellcheck disable=SC2086
    V=$("$B" new text 8 4:embed 4:rnn 1:out --vocab "$data" $norm 2>&1 | sed -n 's/.*has \([0-9]*\) characters.*/\1/p')
    newargs=$(printf '%s' "$newargs" | sed "s/V:out/$V:out/")
    # shellcheck disable=SC2086
    "$B" new $newargs --vocab "$data" --seed 42 -o "$OUT/$name.nmz" | grep -E "^text "   # seed 42: the same run every time
    start=$(date +%s)
    "$B" -m "$OUT/$name.nmz" train "$data" -o "$OUT/$name.nmz" --quiet | grep -E "Early stop|Trained|Stopped" || true
    end=$(date +%s)
    echo "   wall time for training: $((end - start)) s"
    # shellcheck disable=SC2086
    "$B" -m "$OUT/$name.nmz" generate $genargs
    echo
}

for w in $WHICH; do
    case $w in
    names)
        d=examples/names_en.txt
        run names_en-lstm5 "$d" text 16 16:embed 64:lstm V:out --lr 0.01 --batch 32 --epochs 40 -- --count 10 --seed 1 --data "$d" --length 20
        run names_en-gpt "$d" text 32 32:embed 32:heads=4:ff=96:dropout=0.1 32:heads=4:ff=96:dropout=0.1 V:out --lr 0.01 --batch 16 --epochs 40 -- --count 10 --seed 1 --data "$d" --length 20
        d=examples/names_ar.txt
        run names_ar-gpt "$d" text 32 32:embed 32:heads=4:ff=96:dropout=0.1 32:heads=4:ff=96:dropout=0.1 V:out --lr 0.01 --batch 16 --epochs 40 -- --count 10 --seed 1 --data "$d" --length 20
        ;;
    alice)
        if [ ! -f data/alice.txt ]; then echo "== alice: skipped (run: cmake --build build --target data-text)"; continue; fi
        G="--length 300 Alice --temperature 0.7 --seed 1"
        # shellcheck disable=SC2086
        run alice-lstm5 data/alice.txt text 64 32:embed 64:lstm V:out --lr 0.01 --batch 16 --epochs 30 -- $G
        # shellcheck disable=SC2086
        run alice-gru5 data/alice.txt text 64 32:embed 75:gru V:out --lr 0.01 --batch 16 --epochs 30 -- $G
        # shellcheck disable=SC2086
        run alice-gpt data/alice.txt text 128 32:embed 32:heads=4 32:heads=4 V:out --lr 0.01 --batch 8 --epochs 30 -- $G
        echo "== KV cache: 20 x 300 characters from the trained char-gpt (same text both ways)"
        t0=$(date +%s%N)
        "$B" -m "$OUT/alice-gpt.nmz" generate --length 300 --count 20 --seed 1 > "$OUT/kv_cache.txt"
        t1=$(date +%s%N)
        "$B" -m "$OUT/alice-gpt.nmz" generate --length 300 --count 20 --seed 1 --no-cache > "$OUT/kv_full.txt"
        t2=$(date +%s%N)
        cmp -s "$OUT/kv_cache.txt" "$OUT/kv_full.txt" && same=identical || same=DIFFERENT
        echo "   with the cache: $(( (t1 - t0) / 1000000 )) ms, recomputing the window: $(( (t2 - t1) / 1000000 )) ms, text $same"
        echo "== gradient survival, Alice (65 characters from the validation part)"
        "$B" compare "$OUT/alice-lstm5.nmz" "$OUT/alice-gru5.nmz" "$OUT/alice-gpt.nmz" --data data/alice.txt \
            --from 140000 --chars 65
        echo "== attention patterns, char-gpt on Alice"
        "$B" -m "$OUT/alice-gpt.nmz" show attention --data data/alice.txt --from 130000 --chars 8000 --layer 1 --head 1
        ;;
    kalila)
        if [ ! -f data/kalila.txt ]; then echo "== kalila: skipped (run: cmake --build build --target data-text)"; continue; fi
        G="--length 300 قال --temperature 0.7 --seed 1"
        # shellcheck disable=SC2086
        run kalila-lstm5 data/kalila.txt text 64 32:embed 64:lstm V:out --lr 0.01 --batch 16 --epochs 30 -- $G
        # shellcheck disable=SC2086
        run kalila-gru5 data/kalila.txt text 64 32:embed 75:gru V:out --lr 0.01 --batch 16 --epochs 30 -- $G
        # shellcheck disable=SC2086
        run kalila-gpt data/kalila.txt $GPT --lr 0.01 --batch 8 --epochs 30 -- $G
        # shellcheck disable=SC2086
        run kalila-arabic-gpt data/kalila.txt text 128 64:embed 64:heads=4:dropout=0.1 64:heads=4:dropout=0.1 64:heads=4:dropout=0.1 V:out --lr 0.005 --batch 8 --epochs 20 -- $G
        echo "== gradient survival, Kalila wa-Dimna (65 characters from the validation part)"
        "$B" compare "$OUT/kalila-lstm5.nmz" "$OUT/kalila-gru5.nmz" "$OUT/kalila-gpt.nmz" --data data/kalila.txt \
            --from 230000 --chars 65
        echo "== attention patterns, arabic-gpt on Kalila"
        "$B" -m "$OUT/kalila-arabic-gpt.nmz" show attention --data data/kalila.txt --from 225000 --chars 8000
        ;;
    big)
        if [ ! -f data/alice.txt ]; then echo "== big: skipped (run: cmake --build build --target data-text)"; continue; fi
        # the best of three larger configurations tried within ~30 min of one core (README): D = 64,
        # 4 blocks, dropout 0.2 (213 k weights); D = 96 with dropout 0.1 / 0.3 overfitted or lagged
        BB="64:heads=4:dropout=0.2"
        # shellcheck disable=SC2086
        run alice-gpt-big data/alice.txt text 128 64:embed $BB $BB $BB $BB V:out \
            --lr 0.005 --batch 8 --epochs 30 -- --length 300 Alice --temperature 0.7 --seed 1
        "$B" -m "$OUT/alice-gpt-big.nmz" show attention --data data/alice.txt --from 130000 --chars 8000
        if [ -f "$OUT/alice-gru5.nmz" ]; then
            echo "== gradient survival, Alice: GRU vs the big Transformer"
            "$B" compare "$OUT/alice-gru5.nmz" "$OUT/alice-gpt-big.nmz" --data data/alice.txt --from 140000 --chars 65
        fi
        ;;
    esac
done
