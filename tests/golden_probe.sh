#!/bin/sh
# golden_probe.sh — the golden probe: a fixed set of seeded
# trainings, inferences and traces on the CPU, every model file, trace and
# output (timings removed) written to OUTDIR with their SHA-256 in
# OUTDIR/SUMS. Two builds compute the same when their SUMS are equal; run
# both in the same OUTDIR path (text models store their data file's path).
#
#   sh tests/golden_probe.sh NEUROMZ OUTDIR [reference|fast]
#
# The CPU kernels default to the reference loops (the path that must stay
# bit-identical); OMP_NUM_THREADS sets the threads. Local mode only: OUTDIR
# is the isolation directory of tests/isolate.sh, and the program never
# reads the user's client.conf (its default profile may be a real server).
set -eu
[ $# -ge 2 ] || { echo "usage: golden_probe.sh NEUROMZ OUTDIR [reference|fast]" >&2; exit 2; }
repo=$(cd "$(dirname "$0")/.." && pwd)
case $1 in /*) nmz=$1 ;; *) nmz="$(pwd)/$1" ;; esac
out=$2; kern=${3:-reference}
rm -rf "$out"; mkdir -p "$out"; out=$(cd "$out" && pwd)
NMZ_ISOLATE_SH="$repo/tests/isolate.sh"
. "$NMZ_ISOLATE_SH"
NMZ_TEST_PORTS=""
nmz_isolate "$out" "$nmz" >/dev/null 2>&1 || true
case ${NMZ_PROBE_SELFTEST:-} in # tests/isolation_test.sh
unisolated) unset NEUROMZ_CLIENT_CONFIG ;;
esac
nmz_guard "$out" || { echo "golden_probe: refusing to start: the program would not be isolated" >&2; exit 2; }
ex="$repo/examples"
cd "$out"
cp "$ex"/xor.csv "$ex"/xor_and.csv "$ex"/iris.csv "$ex"/names_en.txt "$ex"/names_ar.txt .
# synthetic 1x6x6 images, 3 classes (deterministic LCG)
awk 'BEGIN{s=12345; for(r=0;r<96;r++){c=r%3; line=""; for(i=0;i<36;i++){s=(s*1103515245+12345)%2147483648; v=(s/2147483648.0)*0.5; if((c==0&&i%6<2)||(c==1&&int(i/6)<2)||(c==2&&i%7==0)) v+=0.5; line=line sprintf("%.4f,",v)} print line "k" c}}' > img.csv
strip() { grep -v -E '[0-9.]+ ?(s|ms)\b|per epoch|samples/s|elapsed|took' || true; }
run() { name=$1; shift; "$B" --device cpu --cpu-kernels "$kern" "$@" > "$name.out" 2>&1 || echo "exit $?" >> "$name.out"; if nmz_refused "$out"; then cat "$name.out" >&2; exit 2; fi; strip < "$name.out" > "$name.txt"; rm "$name.out"; }

run xor_new   new 2 4:tanh 1:sigmoid --seed 7 --loss mse --lr 0.5 -o xor0.nmz
run xor_train -m xor0.nmz train xor.csv --epochs 300 --quiet -o xor1.nmz
run xor_pred  -m xor1.nmz predict 1 0
run xor_trace -m xor1.nmz trace 1 0 --target 1 --json xor_trace.json
run xor_step  -m xor1.nmz step 1 0 --target 1 -o xor2.nmz
run quick     new 2 4 1 --seed 3 -o q0.nmz
run quick_tr  -m q0.nmz train xor_and.csv --epochs 200 --quiet -o q1.nmz
run iris_new  new 4 16:relu 8:relu 3:softmax --seed 11 --optimizer adam --batch 8 -o iris0.nmz
run iris_tr   -m iris0.nmz train iris.csv --epochs 40 --val 0.2 --quiet -o iris1.nmz
run iris_test -m iris1.nmz test iris.csv
run iris_adamw new 4 32:relu 32:dropout:rate=0.2 3:softmax --seed 5 --optimizer adamw --schedule warmup-cosine --warmup 10 --batch 16 -o ia0.nmz
run iris_adamw_tr -m ia0.nmz train iris.csv --epochs 30 --quiet -o ia1.nmz
run conv_new  new 1x6x6 4:conv:k=3:relu 4:pool:k=2 8:relu 3:softmax --seed 2 --optimizer adam --batch 8 -o c0.nmz
run conv_tr   -m c0.nmz train img.csv --epochs 15 --quiet -o c1.nmz
run conv_test -m c1.nmz test img.csv
run conv2_new new 1x6x6 6:conv:k=3:relu:pad=same 4:conv:k=3:tanh:stride=2 8:relu 3:softmax --seed 9 --batch 4 -o c2.nmz
run conv2_tr  -m c2.nmz train img.csv --epochs 10 --quiet -o c3.nmz
run conv_trace -m c3.nmz trace --sample 5 --data img.csv --json conv_trace.json
run conv_gc   -m c3.nmz gradcheck --sample 3 --data img.csv
run rnn_new   new text 16 16:embed 32:rnn 53:out --vocab names_en.txt --seed 4 -o r0.nmz
run rnn_tr    -m r0.nmz train names_en.txt --epochs 2 --quiet -o r1.nmz
run rnn_gen   -m r1.nmz generate --seed 1 --length 60 --count 3
run lstm_new  new text 16 16:embed 32:lstm 32:dropout:rate=0.1 32:lstm 53:out --vocab names_en.txt --seed 4 -o l0.nmz
run lstm_tr   -m l0.nmz train names_en.txt --epochs 1 --quiet -o l1.nmz
run lstm_gen  -m l1.nmz generate --seed 2 --length 60 --temperature 0.8 --top-k 5
run lstm_trace -m l1.nmz trace --text "Anna" --json lstm_trace.json
run gru_new   new text 16 16:embed 32:gru 37:out --vocab names_ar.txt --seed 6 -o g0.nmz
run gru_tr    -m g0.nmz train names_ar.txt --epochs 1 --quiet -o g1.nmz
run gru_gen   -m g1.nmz generate --seed 3 --length 40
run gpt_new   new text 32 32:embed 32:heads=4 32:heads=2:ff=64:relu 53:out --vocab names_en.txt --seed 8 -o t0.nmz
run gpt_tr    -m t0.nmz train names_en.txt --epochs 1 --quiet -o t1.nmz
run gpt_gen   -m t1.nmz generate --seed 4 --length 80 --count 4
run gpt_gen_nc -m t1.nmz generate --seed 4 --length 80 --count 4 --no-cache
run gpt_attn  -m t1.nmz show attention --text "Maria"
run gpt_trace -m t1.nmz trace --text "Mark" --json gpt_trace.json
run gpt2_new  new text 16 32:embed:pos=sin 32:heads=4:ff=64:gelu 37:out:untied --vocab names_ar.txt --seed 1 -o u0.nmz
run gpt2_tr   -m u0.nmz train names_ar.txt --epochs 1 --quiet -o u1.nmz
run gpt2_gen  -m u1.nmz generate --seed 9 --length 50 --context 8
run preset    new text 32 32:embed 32:heads=4:ff=96:dropout=0.1 32:heads=4:ff=96:dropout=0.1 53:out --vocab names_en.txt --items --lr 0.01 --batch 16 --epochs 40 --seed 42 -o p0.nmz
run preset_tr -m p0.nmz train names_en.txt --epochs 1 --limit 400 --quiet -o p1.nmz
run fixtures1 -m "$repo"/tests/data/v3_phase4_names_en.nmz generate --seed 1 --length 50
run fixtures2 -m "$repo"/tests/data/v3_phase3_names_ar.nmz generate --seed 1 --length 50
run fixtures3 -m "$repo"/tests/data/v3_phase2_iris.nmz test iris.csv
rm -f xor.csv xor_and.csv iris.csv names_en.txt names_ar.txt
if command -v sha256sum >/dev/null 2>&1; then sum="sha256sum"; else sum="shasum -a 256"; fi # macOS: shasum
# shellcheck disable=SC2046
$sum $(ls | grep -v -e SUMS -e neuromz-guarded) > SUMS
