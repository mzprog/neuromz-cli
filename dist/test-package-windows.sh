#!/bin/sh
# test-package-windows.sh ZIP TESTDIR — a Windows package on a clean folder (the counterpart of
# dist/test-package.sh), in Git Bash on Windows, in a shell whose PATH has none of CUDA's or NVIDIA's folders
# (CUDA_PATH unset), so that only the package's own files are used. ZIP is the -cuda package
# (neuromz-VERSION-windows-x64-cuda.zip) or the CPU one (neuromz-VERSION-windows-x64.zip, told by its name). Every
# run of the program goes through the isolation guard of tests/isolate.sh. Each line FAIL is a failed check:
#   A. the GPU hidden (CUDA_VISIBLE_DEVICES=-1: what a machine without a GPU sees): QUICKSTART's commands give the
#      guide's output (dist/quickstart_check.py: timings and --version's build ids aside); show device notes the CPU
#      ("no usable GPU"; the CPU package on a machine with NVIDIA's driver, NMZ_PKG_EXPECT_GPU=1: the -cuda package
#      to download); the package's server, on a random port with isolated state, answers the program
#      (dist/srvdev-windows.sh); an MLP trains on the CPU; GPT-2 small generates on the CPU (NMZ_GPT2 names a
#      gpt2.nmz; skipped without it);
#   B. the GPU visible (skipped with NMZ_PKG_EXPECT_GPU=0, a machine without one, and for the CPU package): show
#      device says the GPU is ready; the same MLP trains on the GPU; GPT-2's text on the GPU is the CPU's; the
#      server answers.
# The program never reads the user's client.conf: NEUROMZ_CLIENT_CONFIG names a file inside TESTDIR, and the guard
# refuses anything else. Exit status 0 when every check passed.
# Environment: PY (a Python 3) [python], NMZ_GPT2 [none], NMZ_PKG_EXPECT_GPU [1].
set -u
ZIP=$1; T=$2
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/package-windows-checks.sh"
TAR=/c/Windows/System32/tar.exe
PY=${PY:-python}
GPT2=${NMZ_GPT2:-}
GPU=${NMZ_PKG_EXPECT_GPU:-1}
top=$(basename "$ZIP" .zip)
case $top in *-cuda) full=1 ;; *) full=0 ;; esac
rm -rf "$T"; mkdir -p "$T"
T=$(cygpath -m "$T")
P=$(echo "$PATH" | tr ':' '\n' | grep -vi "cuda\|nvidia" | paste -sd: -)
export PATH="$P"
unset CUDA_PATH CUDA_PATH_V13_5 NMZ_CUDA_MODULE NMZ_CUDNN_PATH 2>/dev/null || true
echo "PATH entries naming CUDA or NVIDIA: $(echo "$PATH" | tr ':' '\n' | grep -ci 'cuda\|nvidia'); CUDA_PATH: ${CUDA_PATH:-unset}"
(cd "$T" && "$TAR" -xf "$(cygpath -w "$ZIP")") || exit 1
D=$T/$top
cd "$D" || exit 1
# the guard: NEUROMZ_CLIENT_CONFIG := $T/iso/no-client.conf (absent: local mode), B := the guarded program
mkdir -p "$T/iso"
NMZ_ISOLATE_SH=$(cd "$HERE/../tests" && pwd)/isolate.sh
. "$NMZ_ISOLATE_SH"
NMZ_TEST_PORTS=""
nmz_isolate "$T/iso" "$D/neuromz.exe" >/dev/null 2>&1 || true
nmz_guard "$T/iso" || { echo "test-package-windows: refusing to start: the program would not be isolated" >&2; exit 2; }
fails=0
count=0
ok() { count=$((count + 1)); echo "ok   $1"; }
bad() { count=$((count + 1)); fails=$((fails + 1)); echo "FAIL $1"; }
echo "=== the package: $(ls | tr '\n' ' ')"
"$B" --version --full | tr -d '\r'

echo "=== A. the GPU hidden (CUDA_VISIBLE_DEVICES=-1)"
export CUDA_VISIBLE_DEVICES=-1
echo "=== A. QUICKSTART, command by command"
"$PY" -I "$HERE/quickstart_check.py" "$D/docs/QUICKSTART.md" "$D" --program sh "$B" && ok "QUICKSTART gives the guide's output" ||
    bad "QUICKSTART differs from the guide (above)"
echo "=== A. show device"
"$B" show device --full >"$T/dev-a.txt" 2>&1
tr -d '\r' <"$T/dev-a.txt"
if [ $full = 0 ] && [ "$GPU" = 1 ]; then # the CPU package where NVIDIA's driver is
    ver=$("$B" --version --full | tr -d '\r' | sed -n 's/^neuromz-cli \([^ ]*\).*/\1/p')
    nmz_cpu_package "$T/dev-a.txt" "$ver" && ok "show device: the CPU package names neuromz-$ver-windows-x64-cuda.zip" ||
        bad "show device does not name the -cuda package"
else
    nmz_cpu_fallback "$T/dev-a.txt" && ok "show device: auto is the CPU, no usable GPU" || bad "show device does not note the CPU fallback"
fi
echo "=== A. the package's server (random port, isolated state)"
sh "$HERE/srvdev-windows.sh" "$D" "$B" "$T/iso/srv-cpu" && ok "the package's server answers the program" ||
    bad "the package's server did not answer the program"
"$PY" -I -c "
import random
random.seed(7)
with open('mlp.csv','w') as f:
    f.write(','.join('x%d'%i for i in range(64))+',label\n')
    for r in range(20000):
        c=random.randrange(10)
        f.write(','.join('%.4f'%(random.gauss(0,1)+(0.8 if i%10==c else 0)) for i in range(64))+',c%d\n'%c)
"
mlp() { # DEVICE: the same seeded MLP (64-256-256-10), 3 epochs, batch 64; its output in $T/mlp-DEVICE.txt
    "$B" --device "$1" new 64 256:relu 256:relu 10:softmax --loss ce --seed 5 -o "mlp-$1.nmz" >/dev/null 2>&1
    "$B" --device "$1" -m "mlp-$1.nmz" train mlp.csv --epochs 3 --batch 64 --verbose -o "mlp-$1.nmz" >"$T/mlp-$1.txt" 2>&1
    tr -d '\r' <"$T/mlp-$1.txt" | grep -E "device:|^  epoch +[0-9]+ +loss|Stopped|GPU memory" | sed "s/^/  [$1] /"
    nmz_trained "$T/mlp-$1.txt" "$1" && [ -f "mlp-$1.nmz" ] && ok "the MLP trains on the $1" || bad "the MLP on the $1"
}
echo "=== A. an MLP on the CPU (20,000 x 64, 10 classes; 64-256-256-10, 3 epochs)"
mlp cpu
gen() { # DEVICE: GPT-2 small, 40 greedy tokens, in $T/gen-DEVICE.txt
    t0=$(date +%s%N)
    "$B" --device "$1" -m "$GPT2" generate "The future of artificial intelligence is" --length 40 --top-k 1 \
        --seed 1 >"$T/gen-$1.txt" 2>&1
    echo "  ($(( ($(date +%s%N) - t0) / 1000000 )) ms on the $1)"; tr -d '\r' <"$T/gen-$1.txt"; echo
}
if [ -n "$GPT2" ]; then
    echo "=== A. GPT-2 small on the CPU (40 greedy tokens)"
    gen cpu
    [ -s "$T/gen-cpu.txt" ] && ! grep -q "^error" "$T/gen-cpu.txt" && ok "GPT-2 generates on the CPU" || bad "GPT-2 on the CPU"
else echo "(NMZ_GPT2 not set: GPT-2 is skipped)"; fi
echo

if [ "$GPU" = 1 ] && [ $full = 1 ]; then
    echo "=== B. the GPU visible"
    unset CUDA_VISIBLE_DEVICES
    "$B" show device --full >"$T/dev-b.txt" 2>&1
    tr -d '\r' <"$T/dev-b.txt"
    nmz_gpu_ready "$T/dev-b.txt" && ok "show device: the GPU is ready" || bad "show device: no GPU ready"
    echo "=== B. the same MLP on the GPU"
    mlp cuda
    for m in cpu cuda; do # both models evaluated the same way (on the CPU)
        echo "  the model trained on the $m: $("$B" --device cpu -m "mlp-$m.nmz" test mlp.csv 2>&1 | tr -d '\r' | grep -E '^  loss')"
    done
    if [ -n "$GPT2" ]; then
        echo "=== B. GPT-2 small on the GPU (40 greedy tokens)"
        gen cuda
        nmz_same_generation "$T/gen-cpu.txt" "$T/gen-cuda.txt" && ok "GPT-2: the CPU and GPU texts are the same" ||
            bad "GPT-2: the CPU and GPU texts differ"
    fi
    echo "=== B. the package's server with the GPU"
    sh "$HERE/srvdev-windows.sh" "$D" "$B" "$T/iso/srv-cuda" && ok "the package's server answers, with the GPU" ||
        bad "the package's server with the GPU did not answer"
else echo "(NMZ_PKG_EXPECT_GPU=0 or the CPU package: the GPU checks are skipped)"; fi
if nmz_refused "$T/iso"; then bad "the isolation guard refused a run (see above)"; fi

echo
echo "test-package-windows: $count checks, $fails failure(s)"
[ "$fails" -eq 0 ]
