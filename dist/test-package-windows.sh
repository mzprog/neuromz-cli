#!/bin/sh
# test-package-windows.sh ZIP TESTDIR — the Windows package on a clean folder (DESIGN C46; the counterpart of
# dist/test-package.sh), in Git Bash on Windows, in a shell whose PATH has none of CUDA's or NVIDIA's folders
# (CUDA_PATH unset), so that only the package's own files are used:
#   A. the GPU hidden (CUDA_VISIBLE_DEVICES=-1: what a machine without a GPU sees): QUICKSTART's commands
#      compared with the guide line by line (dist/quickstart_check.py), show device, the package's server on a
#      random port with isolated state (dist/srvdev-windows.sh), an MLP trained on the CPU, and GPT-2 small's
#      greedy text on the CPU when NMZ_GPT2 names a gpt2.nmz;
#   B. the GPU visible: show device, the same MLP on the GPU (compared with the CPU's), GPT-2's text on the GPU
#      (compared with the CPU's), the server with the GPU.
# The program never reads the user's client.conf: NEUROMZ_CLIENT_CONFIG names a file inside TESTDIR. Exit status
# 0 when QUICKSTART gave the guide's output (the other parts are printed for reading).
# Environment: PY (a Python 3 for quickstart_check.py and the MLP's data) [python], NMZ_GPT2 [none].
set -u
ZIP=$1; T=$2
HERE=$(cd "$(dirname "$0")" && pwd)
TAR=/c/Windows/System32/tar.exe
PY=${PY:-python}
GPT2=${NMZ_GPT2:-}
top=$(basename "$ZIP" .zip)
rm -rf "$T"; mkdir -p "$T"
P=$(echo "$PATH" | tr ':' '\n' | grep -vi "cuda\|nvidia" | paste -sd: -)
export PATH="$P"
unset CUDA_PATH CUDA_PATH_V13_5 NMZ_CUDA_MODULE NMZ_CUDNN_PATH 2>/dev/null || true
export NEUROMZ_CLIENT_CONFIG="$(cygpath -w "$T/client.conf")" # absent: local mode
echo "PATH entries naming CUDA or NVIDIA: $(echo "$PATH" | tr ':' '\n' | grep -ci 'cuda\|nvidia'); CUDA_PATH: ${CUDA_PATH:-unset}"
(cd "$T" && "$TAR" -xf "$(cygpath -w "$ZIP")") || exit 1
D=$T/$top
cd "$D" || exit 1
N=./neuromz.exe
echo "=== the package: $(ls | tr '\n' ' ')"
"$N" --version | tr -d '\r'

echo "=== A. the GPU hidden (CUDA_VISIBLE_DEVICES=-1)"
export CUDA_VISIBLE_DEVICES=-1
echo "=== A. QUICKSTART, command by command"
fails=0
"$PY" -I "$HERE/quickstart_check.py" "$(cygpath -w "$D/docs/QUICKSTART.md")" "$(cygpath -w "$D")" || {
    echo "FAIL QUICKSTART differs from the guide (above)"; fails=$((fails + 1)); }
echo "=== A. show device"
"$N" show device 2>&1 | tr -d '\r'
echo "=== A. the package's server (random port, isolated state)"
sh "$HERE/srvdev-windows.sh" "$D" "$D/neuromz.exe" "$T/srv-cpu"
export NEUROMZ_CLIENT_CONFIG="$(cygpath -w "$T/client.conf")"
"$PY" -I -c "
import random
random.seed(7)
with open('mlp.csv','w') as f:
    f.write(','.join('x%d'%i for i in range(64))+',label\n')
    for r in range(20000):
        c=random.randrange(10)
        f.write(','.join('%.4f'%(random.gauss(0,1)+(0.8 if i%10==c else 0)) for i in range(64))+',c%d\n'%c)
"
mlp() { # DEVICE: the same seeded MLP (64-256-256-10), 3 epochs, batch 64
    "$N" --device "$1" new 64 256:relu 256:relu 10:softmax --loss ce --seed 5 -o "mlp-$1.nmz" >/dev/null 2>&1
    "$N" --device "$1" -m "mlp-$1.nmz" train mlp.csv --epochs 3 --batch 64 -o "mlp-$1.nmz" 2>&1 | tr -d '\r' |
        grep -E "device:|^  epoch +[0-9]+ +loss|Stopped|GPU memory" | sed "s/^/  [$1] /"
}
echo "=== A. an MLP on the CPU (20,000 x 64, 10 classes; 64-256-256-10, 3 epochs)"
mlp cpu
gen() { # DEVICE: GPT-2 small, 40 greedy tokens
    t0=$(date +%s%N)
    "$N" --device "$1" -m "$GPT2" generate --prime "The future of artificial intelligence is" --length 40 --top-k 1 --seed 1 2>&1 |
        tr -d '\r' >"gen-$1.txt"
    echo "  ($(( ($(date +%s%N) - t0) / 1000000 )) ms on the $1)"; cat "gen-$1.txt"; echo
}
if [ -n "$GPT2" ]; then echo "=== A. GPT-2 small on the CPU (40 greedy tokens)"; gen cpu; fi
echo

echo "=== B. the GPU visible"
unset CUDA_VISIBLE_DEVICES
"$N" show device 2>&1 | tr -d '\r'
echo "=== B. the same MLP on the GPU"
mlp cuda
for m in cpu cuda; do # both models evaluated the same way (on the CPU)
    echo "  the model trained on the $m: $("$N" --device cpu -m "mlp-$m.nmz" test mlp.csv 2>&1 | tr -d '\r' | grep -E '^  loss')"
done
if [ -n "$GPT2" ]; then
    echo "=== B. GPT-2 small on the GPU (40 greedy tokens)"
    gen cuda
    "$PY" -I -c "
a,b=(open(p,encoding='utf-8').read().split('\n(generated')[0] for p in ('gen-cpu.txt','gen-cuda.txt'))
print('GPT-2: the CPU and GPU texts are the same' if a==b else 'GPT-2: the CPU and GPU texts DIFFER')
"
fi
echo "=== B. the package's server with the GPU"
sh "$HERE/srvdev-windows.sh" "$D" "$D/neuromz.exe" "$T/srv-cuda"
echo
echo "test-package-windows: $fails check(s) failed (QUICKSTART; the rest above is for reading: show device, the MLP, GPT-2)"
[ "$fails" -eq 0 ]
