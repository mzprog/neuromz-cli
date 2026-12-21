#!/usr/bin/env bash
# package_checks_test.sh — the checks of dist/package-windows.sh (dist/package-windows-checks.sh),
# run on any system with fake `dumpbin /dependents` outputs, under the script's own `set -eu -o pipefail`:
#   - the DLL list is read from dumpbin's text (CRLF, headers, mixed case); no DLL at all is an empty list, not
#     an error that stops the script; a dumpbin that fails stops it;
#   - the CUDA check rejects a list with a CUDA DLL (cudart, cublas, nvrtc, cudnn) and accepts one without;
#   - the import check accepts Windows' own DLLs and those in the package, and names any other;
#   - the old form, `if deps | grep | sed; then` without pipefail, took sed's status and "found" CUDA in a
#     clean list: the bug the Windows check found (2.0.0);
#   - dist/test-package-windows.sh's checks on the program's outputs (show device, a training, generate), on fake
#     outputs and, given this build's program, on its real ones;
#   - given this build's program and a server, dist/srvdev-windows.sh: the server starts on a random port and the
#     program (through the isolation guard) reaches it; a server that writes no port, or a program that does not
#     reach it, fails.
#   bash tests/package_checks_test.sh [NEUROMZ [NEUROMZ-SERVER]]
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/../dist/package-windows-checks.sh"
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_pkgchk.XXXXXX")
trap 'rm -rf "$T"' EXIT
if command -v cygpath >/dev/null 2>&1; then T=$(cygpath -m "$T"); fi # C:/... on Windows (the guard compares it)
fails=0
count=0
ok() { count=$((count + 1)); echo "ok   $1"; }
bad() { count=$((count + 1)); fails=$((fails + 1)); echo "FAIL $1"; }

# dumpbin /dependents's text, with CRLF line ends; $1: the DLL lines
fake_dumpbin() {
    printf 'Microsoft (R) COFF/PE Dumper Version 14.50.35717.0\r\nCopyright (C) Microsoft Corporation.  All rights reserved.\r\n\r\n'
    printf '\r\nDump of file C:\\nmz\\neuromz.exe\r\n\r\nFile Type: EXECUTABLE IMAGE\r\n\r\n  Image has the following dependencies:\r\n\r\n'
    printf '%s' "$1" | while IFS= read -r l; do printf '    %s\r\n' "$l"; done
    printf '\r\n  Summary\r\n\r\n        1000 .data\r\n        2000 .rdata\r\n'
}
clean='KERNEL32.dll
VCOMP140.DLL
VCRUNTIME140.dll
api-ms-win-crt-runtime-l1-1-0.dll
'

# --- the DLL list
got=$(fake_dumpbin "$clean" | nmz_dll_list)
want='kernel32.dll
vcomp140.dll
vcruntime140.dll
api-ms-win-crt-runtime-l1-1-0.dll'
[ "$got" = "$want" ] && ok "the DLL list from dumpbin's text (CRLF, headers, lower case)" || { bad "the DLL list"; printf '%s\n' "$got"; }
if got=$(fake_dumpbin "" | nmz_dll_list); then
    [ -z "$got" ] && ok "no DLL at all: an empty list, and the script goes on" || bad "no DLL: not empty ($got)"
else bad "no DLL at all stopped the script (a grep that found nothing taken for an error)"; fi
if (false | nmz_dll_list) >/dev/null; then bad "a dumpbin that fails went unnoticed"; else ok "a dumpbin that fails fails the list (pipefail)"; fi

# --- the CUDA check
for dll in cudart64_13.dll cublas64_13.dll cublasLt64_13.dll nvrtc64_130_0.dll cudnn64_9.dll CUDART64_13.DLL; do
    lst=$(printf '%s%s\n' "$clean" "$dll" | nmz_dll_list)
    if out=$(printf '%s\n' "$lst" | nmz_cuda_imports neuromz.exe); then bad "the CUDA check accepted $dll"
    else
        [ $? -eq 1 ] && printf '%s' "$out" | grep -q "neuromz.exe: $(printf '%s' "$dll" | tr 'A-Z' 'a-z')" &&
            ok "the CUDA check rejects a program importing $dll ($out)" || bad "the CUDA check: $dll ($out)"
    fi
done
lst=$(fake_dumpbin "$clean" | nmz_dll_list)
if out=$(printf '%s\n' "$lst" | nmz_cuda_imports neuromz.exe) && [ -z "$out" ]; then
    ok "the CUDA check accepts a program without CUDA"
else bad "the CUDA check rejected a clean program ($out)"; fi
if printf '' | nmz_cuda_imports neuromz.exe >/dev/null; then ok "the CUDA check accepts an empty list"; else bad "empty list rejected"; fi

# --- the import check
mkdir -p "$T/pkg"
: >"$T/pkg/vcruntime140.dll"
: >"$T/pkg/vcomp140.dll"
if printf '%s\n' "$(printf '%s' "$clean" | tr 'A-Z' 'a-z')" | nmz_missing_imports neuromz.exe "$T/pkg" >"$T/out"; then
    ok "the import check accepts Windows' own DLLs and the package's"
else bad "the import check: $(cat "$T/out")"; fi
if printf 'kernel32.dll\nmsvcp140.dll\nvcomp140.dll\n' | nmz_missing_imports neuromz_cuda.dll "$T/pkg" >"$T/out"; then
    bad "the import check accepted msvcp140.dll, which is not in the package"
else grep -q "neuromz_cuda.dll: msvcp140.dll" "$T/out" && ok "the import check names a DLL that is not in the package ($(cat "$T/out"))" ||
    bad "the import check: $(cat "$T/out")"; fi

# --- the old form, without pipefail: sed's status decided
if bash -c 'set -eu; deps() { printf "kernel32.dll\nvcruntime140.dll\n"; }
            if deps | grep -i "cuda\|cublas" | sed "s|^|  x: |"; then exit 0; else exit 1; fi'; then
    ok "the old form (no pipefail) \"found\" CUDA in a clean list: the bug this test guards against"
else bad "the old form behaved (the test no longer shows the bug)"; fi

# --- dist/test-package-windows.sh's output checks, on fake outputs
printf 'Device: cpu [auto] no usable GPU, using the CPU\r\n  requested: auto\r\nDevices:\r\n  cpu    ready: host CPU\r\n  cuda   not usable: no NVIDIA driver is installed: x\r\n' >"$T/dev-cpu"
printf 'Device: cuda [auto] NVIDIA GeForce GTX 1660 Ti, 6144 MiB: a usable GPU was found\r\nDevices:\r\n  cpu    ready: host CPU\r\n  cuda   ready: NVIDIA GeForce GTX 1660 Ti\r\n' >"$T/dev-gpu"
printf 'Device: cpu [auto] no usable CUDA device (the NVIDIA driver supports CUDA 12.8; ...), using the CPU\n  cuda   not usable: the NVIDIA driver supports CUDA 12.8\n' >"$T/dev-old"
nmz_cpu_fallback "$T/dev-cpu" && ok "fallback check: a machine without a GPU (CRLF)" || bad "fallback check rejected the CPU fallback"
if nmz_cpu_fallback "$T/dev-gpu"; then bad "fallback check accepted a GPU machine"; else ok "fallback check rejects a GPU machine"; fi
if nmz_cpu_fallback "$T/dev-old"; then bad "fallback check accepted an old driver's note"; else ok "fallback check rejects an old driver's note (not the short one)"; fi
printf 'Device: cpu [auto] NVIDIA driver found, but this package is CPU-only: download neuromz-2.2.0-windows-x64-cuda.zip to use the GPU\r\n' >"$T/dev-pkg"
nmz_cpu_package "$T/dev-pkg" 2.2.0 && ok "CPU package check: names the -cuda zip (CRLF)" || bad "CPU package check rejected its note"
if nmz_cpu_package "$T/dev-pkg" 2.3.0; then bad "CPU package check accepted another version"; else ok "CPU package check: another version rejected"; fi
if nmz_cpu_package "$T/dev-cpu" 2.2.0; then bad "CPU package check accepted the short note"; else ok "CPU package check: the short note rejected"; fi
if nmz_cpu_package "$T/dev-pkg" 2.2.0 linux-x64-cuda.tar.gz; then bad "CPU package check accepted the zip's name for the Linux package"; else ok "CPU package check: another package's name rejected"; fi
nmz_gpu_ready "$T/dev-gpu" && ok "GPU check: ready" || bad "GPU check rejected a ready GPU"
if nmz_gpu_ready "$T/dev-cpu"; then bad "GPU check accepted no GPU"; else ok "GPU check rejects no GPU"; fi
printf 'Training on mlp.csv: 20000 samples\r\n  device: cuda [yours] NVIDIA GeForce GTX 1660 Ti\r\n  epoch      1   loss 2.1\r\nStopped after 3 epoch(s)\r\n' >"$T/tr-gpu"
nmz_trained "$T/tr-gpu" cuda && ok "training check: on the GPU" || bad "training check rejected a GPU training"
if nmz_trained "$T/tr-gpu" cpu; then bad "training check accepted the GPU for the CPU"; else ok "training check: the wrong device rejected"; fi
printf 'error: --device cuda: the cuda backend cannot be used: x\n' >"$T/tr-err"
if nmz_trained "$T/tr-err" cuda; then bad "training check accepted an error"; else ok "training check: an error rejected"; fi
printf 'The future of AI is bright\r\n(generated on server x)\r\n' >"$T/g1"; printf 'The future of AI is bright\n' >"$T/g2"
printf 'The future of AI is dark\n' >"$T/g3"; : >"$T/g4"
nmz_same_generation "$T/g1" "$T/g2" && ok "generation check: the same text (CRLF and the note aside)" || bad "generation check: same text rejected"
if nmz_same_generation "$T/g1" "$T/g3"; then bad "generation check accepted another text"; else ok "generation check: another text rejected"; fi
if nmz_same_generation "$T/g4" "$T/g4"; then bad "generation check accepted two empty outputs"; else ok "generation check: empty outputs rejected"; fi

# --- with this build's program (through the isolation guard): the real outputs; with a server, srvdev
if [ $# -ge 1 ] && [ -f "$1" ]; then
    NMZ_ISOLATE_SH="$here/isolate.sh"
    . "$NMZ_ISOLATE_SH"
    NMZ_TEST_PORTS=""
    mkdir -p "$T/iso"
    nmz_isolate "$T/iso" "$1" >/dev/null 2>&1 || true
    nmz_guard "$T/iso" || { echo "package_checks_test: refusing to run the program: not isolated" >&2; exit 2; }
    "$B" show device --full >"$T/real-dev" 2>&1 || true
    if nmz_gpu_ready "$T/real-dev"; then
        echo "     (this machine has a usable GPU: the fallback check on a real output is skipped)"
    else
        # no GPU: "no usable GPU"; NVIDIA's driver but a build without the CUDA module (a CPU build on a machine with
        # a GPU): the CPU package's note, naming this system's -cuda package of this version
        ver=$("$B" --version --full | tr -d '\r' | sed -n 's/^neuromz-cli \([^ ]*\).*/\1/p')
        case $(uname -s) in Linux) cuda_pkg=linux-x64-cuda.tar.gz ;; *) cuda_pkg=windows-x64-cuda.zip ;; esac
        { nmz_cpu_fallback "$T/real-dev" || nmz_cpu_package "$T/real-dev" "$ver" "$cuda_pkg"; } &&
            ok "fallback check on this build's show device (no GPU, or NVIDIA's driver without the module)" ||
            { bad "fallback check on the real output"; cat "$T/real-dev"; }
    fi
    (cd "$T/iso" && "$B" --device cpu new 2 8 1 --seed 3 -o xor.nmz >/dev/null 2>&1 &&
        "$B" --device cpu -m xor.nmz train "$here/../examples/xor.csv" --epochs 50 --verbose >"$T/real-train" 2>&1) || true
    nmz_trained "$T/real-train" cpu && ok "training check on this build's training (cpu)" || { bad "training check on the real output"; cat "$T/real-train"; }
    if [ $# -ge 2 ] && [ -f "$2" ]; then
        mkdir -p "$T/srvdir"
        cp "$2" "$T/srvdir/neuromz-server"
        if sh "$here/../dist/srvdev-windows.sh" "$T/srvdir" "$B" "$T/iso/srv" >"$T/srvdev.out" 2>&1; then
            ok "srvdev: the server starts and the program reaches it ($(grep '^test server' "$T/srvdev.out"))"
        else bad "srvdev with the real server"; cat "$T/srvdev.out"; fi
        printf '#!/bin/sh\nexit 0\n' >"$T/srvdir/neuromz-server" # a server that writes no port
        if sh "$here/../dist/srvdev-windows.sh" "$T/srvdir" "$B" "$T/iso/srv2" >"$T/srvdev2.out" 2>&1; then
            bad "srvdev passed with a server that writes no port"
        else ok "srvdev fails with a server that writes no port"; fi
        cp "$2" "$T/srvdir/neuromz-server"
        printf '#!/bin/sh\necho "Device: cpu"\n' >"$T/fake-cli"; chmod +x "$T/fake-cli"
        if sh "$here/../dist/srvdev-windows.sh" "$T/srvdir" "$T/fake-cli" "$T/iso/srv3" >"$T/srvdev3.out" 2>&1; then
            bad "srvdev passed with a program that does not reach the server"
        else ok "srvdev fails when the program does not reach the server"; fi
    else echo "     (no server given: srvdev is not run)"; fi
    if nmz_refused "$T/iso"; then bad "the isolation guard refused a run"; fi
else echo "     (no program given: the checks on real outputs are not run)"; fi

echo
echo "$count package check tests, $fails failure(s)"
[ "$fails" -eq 0 ]
