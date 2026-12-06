#!/bin/sh
# package-windows.sh BUILD OUT — the Windows package, laid out as dist/package-linux.sh lays out the
# Linux one: one zip with everything, from a CUDA + OpenMP build of the four checkouts (the library's
# scripts' win-check cudaomp variant, NMZ_CUDA_ARCHITECTURES = the Linux package's architectures:
# 75-real;80-real;86-real;89-real;90-real;100-real;120). Run in Git Bash (MSYS2) on Windows:
#
#   neuromz-VERSION-windows-x64.zip   neuromz.exe, neuromz-server.exe, neuromz_cuda.dll (the CUDA module, from the
#                                     program's build) with cuBLAS (cublas64_13.dll, cublasLt64_13.dll), the
#                                     Visual C++ runtime DLLs the programs and the module import, README.md,
#                                     CHANGELOG.md, LICENSE, INSTALL.md (dist/INSTALL-WINDOWS.md),
#                                     THIRD-PARTY-NOTICES.md, LICENSE-NVIDIA-CUDA.txt, docs\ (QUICKSTART,
#                                     USING-NEUROMZ, SERVER, TRACE, BENCHMARKS), examples\, config\ (example
#                                     server.conf and client.conf)
#   SHA256SUMS.windows
#
# BUILD holds cli\ (the program's build, with the module) and server\ (the server's). Every DLL the programs
# and the module import is checked: Windows' own, or in the package; the programs import nothing of CUDA.
#
# Environment (defaults in brackets):
#   NMZ_SERVER_SRC, NMZ_LIBRARY_SRC, NMZ_PROTOCOL_SRC   the checkouts [next to this one]
#   VS            Visual Studio [C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools]
#   CUDA_PATH     the CUDA toolkit [its installer sets it]; cuBLAS from its bin\x64 (or bin), NVIDIA's EULA.txt
set -eu
# a failing command anywhere in a pipeline fails it (without this, `deps | grep | sed` as a condition took sed's
# status: the CUDA check always "found" CUDA); the checks themselves are in package-windows-checks.sh, where a
# grep that finds nothing is an answer, not an error
set -o pipefail
. "$(cd "$(dirname "$0")" && pwd)/package-windows-checks.sh"
B=$1
OUT=$2
CLI=$(cd "$(dirname "$0")/.." && pwd)
SRV=${NMZ_SERVER_SRC:-$CLI/../neuromz-server}
LIB=${NMZ_LIBRARY_SRC:-$CLI/../neuromz}
PROTO=${NMZ_PROTOCOL_SRC:-$CLI/../neuromz-protocol}
VS=${VS:-"/c/Program Files (x86)/Microsoft Visual Studio/18/BuildTools"}
REDIST=$(ls -d "$VS"/VC/Redist/MSVC/14.*/x64 | tail -1)
DUMPBIN=$(ls -d "$VS"/VC/Tools/MSVC/*/bin/Hostx64/x64 | tail -1)/dumpbin.exe
CUDA=$(cygpath -u "${CUDA_PATH:?set CUDA_PATH to the CUDA toolkit}")
CUDA_BIN=$CUDA/bin/x64
[ -f "$CUDA_BIN/cublas64_13.dll" ] || CUDA_BIN=$CUDA/bin
NV_EULA=$CUDA/EULA.txt
TAR=/c/Windows/System32/tar.exe
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
st=$OUT/stage
rm -rf "$st"; mkdir -p "$st"
NEUROMZ_CLIENT_CONFIG="$(cygpath -w "$st/no-client.conf")"; export NEUROMZ_CLIENT_CONFIG # absent: local mode
prog=$B/cli/Release/neuromz.exe; server=$B/server/Release/neuromz-server.exe; module=$B/cli/Release/neuromz_cuda.dll
[ -f "$module" ] || { echo "package-windows: no $module: build the program with -DNMZ_CUDA=ON" >&2; exit 1; }
ver=$("$prog" --version --full | tr -d '\r' | sed -n 's/^neuromz-cli \([^ ]*\) .*/\1/p')
sver=$("$server" --version | tr -d '\r' | sed -n 's/^neuromz-server \([^ ]*\).*/\1/p')
[ -n "$ver" ] && [ "$ver" = "$sver" ] || { echo "package-windows: the program is '$ver', the server '$sver'" >&2; exit 1; }
name=neuromz-$ver-windows-x64
echo "version $ver: $("$prog" --version --full | tr -d '\r')"

# --- the package
d=$st/$name
mkdir -p "$d/docs" "$d/examples" "$d/config"
cp "$prog" "$server" "$module" "$d/"
cp "$CUDA_BIN/cublas64_13.dll" "$CUDA_BIN/cublasLt64_13.dll" "$d/"
cp "$NV_EULA" "$d/LICENSE-NVIDIA-CUDA.txt"
cp "$CLI/README.md" "$CLI/LICENSE" "$CLI/CHANGELOG.md" "$d/"
cp "$CLI/docs/QUICKSTART.md" "$CLI/docs/USING-NEUROMZ.md" "$CLI/docs/SERVER.md" "$CLI/docs/TRACE.md" "$d/docs/"
cp "$LIB/docs/BENCHMARKS.md" "$d/docs/"
cp "$CLI/examples/"*.csv "$CLI/examples/"*.txt "$CLI/examples/DATASETS.md" "$d/examples/"
mkdir -p "$d/scripts" # the data scripts (PowerShell, and sh for Git Bash)
cp "$LIB/scripts/get_mnist.ps1" "$LIB/scripts/get_cifar10.ps1" "$LIB/scripts/get_text.ps1" "$LIB/scripts/get_mnist.sh" \
    "$LIB/scripts/get_cifar10.sh" "$LIB/scripts/get_text.sh" "$LIB/scripts/strip_wikitext.awk" "$d/scripts/"
cp "$CLI/dist/INSTALL-WINDOWS.md" "$d/INSTALL.md"
cp "$SRV/dist/server.conf.example" "$d/config/server.conf.example"
cp "$CLI/dist/client.conf.example" "$d/config/client.conf.example"
{
    cat "$CLI/dist/THIRD-PARTY-NOTICES-WINDOWS.md"
    printf '\n## Zstandard (zstd)\n\n```\n'
    cat "$PROTO/third_party/zstd/LICENSE"
    printf '```\n'
} >"$d/THIRD-PARTY-NOTICES.md"

# the Visual C++ runtime the programs and the module import, from the redistributable folder (Windows has the
# UCRT itself)
deps() { "$DUMPBIN" //dependents "$(cygpath -w "$1")" | nmz_dll_list; } # dumpbin failing fails the script
for f in "$d/neuromz.exe" "$d/neuromz-server.exe" "$d/neuromz_cuda.dll"; do
    for dl in $(deps "$f"); do
        for sub in "$REDIST"/Microsoft.VC*.CRT "$REDIST"/Microsoft.VC*.OpenMP; do
            [ -f "$sub/$dl" ] && cp "$sub/$dl" "$d/" || true
        done
    done
done
echo "=== imports that are neither Windows' own nor in the package (must be none)"
missing=0
for f in "$d"/*.exe "$d/neuromz_cuda.dll"; do
    deps "$f" >"$st/deps.txt"
    nmz_missing_imports "$(basename "$f")" "$d" <"$st/deps.txt" || missing=1
done
echo "=== CUDA in the programs (must be none)"
cuda_in=0
for f in "$d"/*.exe; do
    deps "$f" >"$st/deps.txt"
    nmz_cuda_imports "$(basename "$f")" <"$st/deps.txt" || cuda_in=1
done
[ $missing = 0 ] && [ $cuda_in = 0 ] || { echo "package-windows: see above" >&2; exit 1; }
echo "=== the module's GPU code"
"$CUDA/bin/cuobjdump.exe" --list-elf "$(cygpath -w "$d/neuromz_cuda.dll")" 2>/dev/null | sed 's/.*\.\(sm_[0-9a-z]*\)\..*/  machine code \1/' | sort -u || true
"$CUDA/bin/cuobjdump.exe" --list-ptx "$(cygpath -w "$d/neuromz_cuda.dll")" 2>/dev/null | sed 's/.*\.\(sm_[0-9a-z]*\)\..*/  PTX \1/' | sort -u || true

rm -f "$OUT/$name.zip"
(cd "$st" && "$TAR" -a -c -f "$(cygpath -w "$OUT/$name.zip")" "$name")
(cd "$OUT" && sha256sum "$name.zip" >SHA256SUMS.windows)
echo "=== the package"
s=$(stat -c %s "$OUT/$name.zip"); printf '  %s  %s bytes (%s MiB)\n' "$name.zip" "$s" "$(awk -v s="$s" 'BEGIN{printf "%.1f", s/1048576}')"
cat "$OUT/SHA256SUMS.windows"
echo "=== contents"
"$TAR" -tvf "$(cygpath -w "$OUT/$name.zip")" | awk '{printf "  %12s  %s\n", $5, $NF}'
rm -rf "$st"
