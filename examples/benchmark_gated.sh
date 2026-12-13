#!/bin/sh
# benchmark_gated.sh — RNN vs LSTM vs GRU with about the same number of
# weights (128:rnn, 64:lstm, 75:gru: within ±3% of each other) on the four
# example texts: validation loss, perplexity, training time, samples, and the
# gradient-survival comparison of the trained models. Learning rates are the
# best of a small sweep per architecture (README: gated layers take a larger step). The
# books need `cmake --build build --target data-text`. Slow: about an hour on a laptop CPU.
# Usage: sh examples/benchmark_gated.sh [neuromz] [names] [alice] [kalila]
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
WHICH=${*:-names alice kalila}
NL='
'

# run NAME DATA NEW-ARGS... -- GEN-ARGS...   (create, train, report)
run() {
    name=$1; data=$2; shift 2
    n=0
    for a in "$@"; do [ "$a" = "--" ] && break; n=$((n + 1)); done
    echo "== $name"
    # the arguments before -- go to `new`, the rest to `generate`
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
        for f in en ar; do
            d=examples/names_$f.txt
            run "names_$f-rnn" "$d" text 16 16:embed 128:rnn V:out --lr 0.003 --batch 32 --epochs 40 -- --count 10 --seed 1 --data "$d" --length 20
            run "names_$f-lstm" "$d" text 16 16:embed 64:lstm V:out --lr 0.01 --batch 32 --epochs 40 -- --count 10 --seed 1 --data "$d" --length 20
            run "names_$f-gru" "$d" text 16 16:embed 75:gru V:out --lr 0.01 --epochs 40 -- --count 10 --seed 1 --data "$d" --length 20
        done
        echo "== gradient survival, English names"
        "$B" compare "$OUT/names_en-rnn.nmz" "$OUT/names_en-lstm.nmz" "$OUT/names_en-gru.nmz" \
            --text "${NL}Maximilian${NL}Christopher"
        ;;
    alice)
        if [ ! -f data/alice.txt ]; then echo "== alice: skipped (run: cmake --build build --target data-text)"; continue; fi
        run alice-rnn data/alice.txt text 64 32:embed 128:rnn V:out --lr 0.004 --batch 16 --epochs 20 -- --length 300 Alice --temperature 0.7 --seed 1
        run alice-lstm data/alice.txt text 64 32:embed 64:lstm V:out --lr 0.01 --batch 16 --epochs 30 -- --length 300 Alice --temperature 0.7 --seed 1
        run alice-gru data/alice.txt text 64 32:embed 75:gru V:out --lr 0.01 --batch 16 --epochs 30 \
            -- --length 300 Alice --temperature 0.7 --seed 1
        echo "== gradient survival, Alice (65 characters from the validation part)"
        "$B" compare "$OUT/alice-rnn.nmz" "$OUT/alice-lstm.nmz" "$OUT/alice-gru.nmz" --data data/alice.txt \
            --from 140000 --chars 65
        "$B" -m "$OUT/alice-lstm.nmz" show gates --data data/alice.txt --from 130000 --chars 14000
        ;;
    kalila)
        if [ ! -f data/kalila.txt ]; then echo "== kalila: skipped (run: cmake --build build --target data-text)"; continue; fi
        G="--length 300 قال --temperature 0.7 --seed 1"
        # shellcheck disable=SC2086
        run kalila-rnn data/kalila.txt text 64 32:embed 128:rnn V:out --lr 0.004 --batch 16 --epochs 30 -- $G
        # shellcheck disable=SC2086
        run kalila-lstm data/kalila.txt text 64 32:embed 64:lstm V:out --lr 0.01 --batch 16 --epochs 30 -- $G
        # shellcheck disable=SC2086
        run kalila-gru data/kalila.txt text 64 32:embed 75:gru V:out --lr 0.01 --batch 16 --epochs 30 -- $G
        # shellcheck disable=SC2086
        run kalila-lstm-strip data/kalila.txt text 64 32:embed 64:lstm V:out --lr 0.01 --batch 16 --epochs 30 --strip-diacritics -- $G
        # shellcheck disable=SC2086
        run kalila-stacked data/kalila.txt text 64 32:embed 96:lstm 96:dropout:rate=0.1 96:lstm V:out --lr 0.005 --batch 16 --epochs 15 -- $G
        echo "== gradient survival, Kalila wa-Dimna (65 characters from the validation part)"
        "$B" compare "$OUT/kalila-rnn.nmz" "$OUT/kalila-lstm.nmz" "$OUT/kalila-gru.nmz" --data data/kalila.txt \
            --from 230000 --chars 65
        ;;
    esac
done
