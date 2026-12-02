#!/usr/bin/env bash
# package_checks_test.sh — the checks of dist/package-windows.sh (dist/package-windows-checks.sh; DESIGN C46),
# run on any system with fake `dumpbin /dependents` outputs, under the script's own `set -eu -o pipefail`:
#   - the DLL list is read from dumpbin's text (CRLF, headers, mixed case); no DLL at all is an empty list, not
#     an error that stops the script; a dumpbin that fails stops it;
#   - the CUDA check rejects a list with a CUDA DLL (cudart, cublas, nvrtc, cudnn) and accepts one without;
#   - the import check accepts Windows' own DLLs and those in the package, and names any other;
#   - the old form, `if deps | grep | sed; then` without pipefail, took sed's status and "found" CUDA in a
#     clean list: the bug the Windows check found (2.0.0).
#   bash tests/package_checks_test.sh
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/../dist/package-windows-checks.sh"
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_pkgchk.XXXXXX")
trap 'rm -rf "$T"' EXIT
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

echo
echo "$count package check tests, $fails failure(s)"
[ "$fails" -eq 0 ]
