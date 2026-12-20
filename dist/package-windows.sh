#!/bin/sh
# package-windows.sh BUILD OUT — the Windows packages, laid out as dist/package-linux.sh lays out the
# Linux ones: two zips of the same programs, from a CUDA + OpenMP build of the four checkouts (the library's
# scripts' win-check cudaomp variant, NMZ_CUDA_ARCHITECTURES = the Linux package's architectures:
# 75-real;80-real;86-real;89-real;90-real;100-real;120). Run in Git Bash (MSYS2) on Windows:
#
#   neuromz-VERSION-windows-x64.zip        the CPU package: neuromz.exe, neuromz-server.exe, the Visual C++
#                                          runtime DLLs they import, README.md, CHANGELOG.md, LICENSE, INSTALL.md
#                                          (dist/INSTALL-WINDOWS.md), THIRD-PARTY-NOTICES.md, docs\ (QUICKSTART,
#                                          USING-NEUROMZ, SERVER, TRACE, BENCHMARKS), examples\, scripts\,
#                                          config\ (example server.conf and client.conf)
#   neuromz-VERSION-windows-x64-cuda.zip   the same, and neuromz_cuda.dll (the CUDA module, from the program's
#                                          build) with cuBLAS (cublas64_13.dll, cublasLt64_13.dll), the Visual
#                                          C++ runtime DLLs the module imports, LICENSE-NVIDIA-CUDA.txt
#   SHA256SUMS.windows
#
# BUILD holds cli\ (the program's build, with the module) and server\ (the server's). Every DLL the programs
# and the module import is checked, in each package: Windows' own, or in the package; the programs import nothing
# of CUDA.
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

# --- the CPU package (the -cuda one is a copy of it with the GPU's part)
d=$st/$name
g=$st/$name-cuda
mkdir -p "$d/docs" "$d/examples" "$d/config"
cp "$prog" "$server" "$d/"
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
# the notices; the CPU package's without the row of NVIDIA's files, which it has not
{
    cat "$CLI/dist/THIRD-PARTY-NOTICES-WINDOWS.md"
    printf '\n## Zstandard (zstd)\n\n```\n'
    cat "$PROTO/third_party/zstd/LICENSE"
    printf '```\n'
} >"$st/notices.md"
grep -v 'LICENSE-NVIDIA-CUDA.txt' "$st/notices.md" >"$d/THIRD-PARTY-NOTICES.md"

# the Visual C++ runtime that FILES import, from the redistributable folder, into DIR (Windows has the UCRT
# itself)
deps() { "$DUMPBIN" //dependents "$(cygpath -w "$1")" | nmz_dll_list; } # dumpbin failing fails the script
vc_runtime() { # DIR FILE...
    vd=$1
    shift
    for f in "$@"; do
        for dl in $(deps "$f"); do
            for sub in "$REDIST"/Microsoft.VC*.CRT "$REDIST"/Microsoft.VC*.OpenMP; do
                [ -f "$sub/$dl" ] && cp "$sub/$dl" "$vd/" || true
            done
        done
    done
}
vc_runtime "$d" "$d/neuromz.exe" "$d/neuromz-server.exe"

# --- the -cuda package: the module, cuBLAS, NVIDIA's EULA and notice, the runtime the module imports
cp -R "$d" "$g"
cp "$st/notices.md" "$g/THIRD-PARTY-NOTICES.md"
rm "$st/notices.md"
cp "$module" "$g/"
cp "$CUDA_BIN/cublas64_13.dll" "$CUDA_BIN/cublasLt64_13.dll" "$g/"
cp "$NV_EULA" "$g/LICENSE-NVIDIA-CUDA.txt"
vc_runtime "$g" "$g/neuromz_cuda.dll"

echo "=== imports that are neither Windows' own nor in their package (must be none)"
missing=0
for f in "$d"/*.exe "$g"/*.exe "$g/neuromz_cuda.dll"; do
    deps "$f" >"$st/deps.txt"
    nmz_missing_imports "$(basename "$(dirname "$f")")/$(basename "$f")" "$(dirname "$f")" <"$st/deps.txt" || missing=1
done
echo "=== CUDA in the programs (must be none)"
cuda_in=0
for f in "$d"/*.exe; do
    deps "$f" >"$st/deps.txt"
    nmz_cuda_imports "$(basename "$f")" <"$st/deps.txt" || cuda_in=1
done
[ $missing = 0 ] && [ $cuda_in = 0 ] || { echo "package-windows: see above" >&2; exit 1; }
rm "$st/deps.txt"
echo "=== the module's GPU code"
"$CUDA/bin/cuobjdump.exe" --list-elf "$(cygpath -w "$g/neuromz_cuda.dll")" 2>/dev/null | sed 's/.*\.\(sm_[0-9a-z]*\)\..*/  machine code \1/' | sort -u || true
"$CUDA/bin/cuobjdump.exe" --list-ptx "$(cygpath -w "$g/neuromz_cuda.dll")" 2>/dev/null | sed 's/.*\.\(sm_[0-9a-z]*\)\..*/  PTX \1/' | sort -u || true

zips="$name.zip $name-cuda.zip"
for z in $zips; do
    rm -f "$OUT/$z"
    (cd "$st" && "$TAR" -a -c -f "$(cygpath -w "$OUT/$z")" "${z%.zip}")
done
# shellcheck disable=SC2086
(cd "$OUT" && sha256sum $zips >SHA256SUMS.windows)
echo "=== the packages"
for z in $zips; do
    s=$(stat -c %s "$OUT/$z"); printf '  %s  %s bytes (%s MiB)\n' "$z" "$s" "$(awk -v s="$s" 'BEGIN{printf "%.1f", s/1048576}')"
done
cat "$OUT/SHA256SUMS.windows"
for z in $zips; do
    echo "=== contents of $z"
    "$TAR" -tvf "$(cygpath -w "$OUT/$z")" | awk '{printf "  %12s  %s\n", $5, $NF}'
done
rm -rf "$st"
