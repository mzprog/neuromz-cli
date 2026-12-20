#!/bin/sh
# package-linux.sh — the Linux packages (see docs/DESIGN.md): the program and the server, built once, in two
# archives, as the Windows zips are (dist/package-windows.sh):
#
#   neuromz-VERSION-linux-x64.tar.gz        the CPU package: neuromz, neuromz-server, lib/libgomp.so.1 (found
#                                           through the programs' $ORIGIN/lib RUNPATH), the guides, LICENSE, the
#                                           third-party notices, the examples, example server.conf, client.conf and
#                                           systemd unit
#   neuromz-VERSION-linux-x64-cuda.tar.gz   the same, and the GPU's part: libneuromz_cuda.so (the CUDA module,
#                                           which the library loads at run time) with cuBLAS (libcublas.so.13,
#                                           libcublasLt.so.13) next to the programs, and NVIDIA's EULA
#   SHA256SUMS
#
# The programs are the same in both: with the module they compute on an NVIDIA GPU where it can use one, and on
# the CPU otherwise (with a short note); without it, on the CPU (where NVIDIA's driver is, the note names the
# -cuda package).
#
#   sh dist/package-linux.sh OUTDIR
#
# Environment:
#   NMZ_SERVER_SRC   a neuromz-server checkout (required); its library pin must equal the program's
#   CUDA             a CUDA toolkit folder (nvcc, the runtime, libcublas*.so.13): required for the packages;
#                    without it (NMZ_PKG_NO_CUDA=1) only the CPU package is made, for a local test
#   NVIDIA_EULA      NVIDIA's EULA (the redistributable archives' LICENSE); default $CUDA/LICENSE
#   NMZ_CUDA_ARCHITECTURES  default 75-real;80-real;86-real;89-real;90-real;100-real;120 (machine code for
#                    Turing to Blackwell, and PTX for later GPUs)
#   NMZ_PKG_CMAKE_ARGS  more arguments for both configures (-DNMZ_LOCAL_PATH=..., -DNMZP_LOCAL_PATH=...)
#   NMZ_PKG_BUILD    the build folder (default OUTDIR/build)
#   JOBS             parallel compile jobs (default 2)
#
# The glibc of the build machine is the oldest the programs run on: CI builds on Ubuntu 22.04 (glibc 2.35),
# so the packages run on Ubuntu 22.04 or newer and Debian 12 or newer.
set -eu
[ $# -eq 1 ] || { echo "usage: package-linux.sh OUTDIR" >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
srv=${NMZ_SERVER_SRC:?set NMZ_SERVER_SRC to a neuromz-server checkout}
srv=$(cd "$srv" && pwd)
bld=${NMZ_PKG_BUILD:-$out/build}
jobs=${JOBS:-2}
cuda=${CUDA:-}
[ -n "$cuda" ] || [ "${NMZ_PKG_NO_CUDA:-}" = 1 ] || {
    echo "package-linux: set CUDA to a CUDA toolkit (or NMZ_PKG_NO_CUDA=1 for a package without the GPU parts)" >&2
    exit 1; }
archs=${NMZ_CUDA_ARCHITECTURES:-"75-real;80-real;86-real;89-real;90-real;100-real;120"}

# one library for both programs: the pins must agree (unless both use a local checkout)
pin() { sed -n 's/^set(NMZ_LIBRARY_REF "\([0-9a-f]*\)".*/\1/p' "$1/CMakeLists.txt"; }
case " ${NMZ_PKG_CMAKE_ARGS:-} " in
*NMZ_LOCAL_PATH=*) ;;
*) [ "$(pin "$here")" = "$(pin "$srv")" ] || {
       echo "package-linux: the program pins the library at $(pin "$here"), the server at $(pin "$srv")" >&2; exit 1; } ;;
esac

# --- build: Release, OpenMP, the programs' RUNPATH $ORIGIN/lib (libgomp next to them in lib/)
# (the install RUNPATH used at build time: CMake's build RUNPATH would end with an empty entry, kept for
# rewriting at install, and an empty entry means the current folder)
common="-DCMAKE_BUILD_TYPE=Release -DNMZ_OPENMP=ON -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=\$ORIGIN/lib ${NMZ_PKG_CMAKE_ARGS:-}"
cudaargs=""
if [ -n "$cuda" ]; then
    cudaargs="-DNMZ_CUDA=ON -DCMAKE_CUDA_COMPILER=$cuda/bin/nvcc -DCUDAToolkit_ROOT=$cuda"
fi
# shellcheck disable=SC2086
cmake -S "$here" -B "$bld/cli" $common $cudaargs ${cuda:+"-DNMZ_CUDA_ARCHITECTURES=$archs"}
cmake --build "$bld/cli" -j "$jobs"
# the server: the same library, built without CUDA (the module comes from the program's build: one module)
# shellcheck disable=SC2086
cmake -S "$srv" -B "$bld/server" $common
cmake --build "$bld/server" -j "$jobs" --target neuromz-server

prog=$bld/cli/neuromz
server=$bld/server/neuromz-server
NEUROMZ_CLIENT_CONFIG=$bld/no-client.conf
export NEUROMZ_CLIENT_CONFIG
ver=$("$prog" --version --full | sed -n 's/^neuromz-cli \([^ ]*\) .*/\1/p')
[ -n "$ver" ] || { echo "package-linux: no version from $prog --version" >&2; exit 1; }
sver=$("$server" --version | sed -n 's/^neuromz-server \([^ ]*\).*/\1/p')
[ "$sver" = "$ver" ] || { echo "package-linux: the program is $ver, the server $sver" >&2; exit 1; }
name=neuromz-$ver-linux-x64

# --- the CPU package (the -cuda one is a copy of it with the GPU's part)
stage=$out/stage
rm -rf "$stage"
d=$stage/$name
mkdir -p "$d/lib" "$d/docs" "$d/examples" "$d/config"
cp "$prog" "$server" "$d/"
strip --strip-unneeded "$d/neuromz" "$d/neuromz-server"
# GCC's OpenMP runtime (GPL 3 with the GCC Runtime Library Exception, which allows this): shipped, so the
# package needs nothing installed beyond glibc
gomp=$(${CC:-gcc} -print-file-name=libgomp.so.1)
[ -f "$gomp" ] || { echo "package-linux: libgomp.so.1 not found ($gomp)" >&2; exit 1; }
cp -L "$gomp" "$d/lib/libgomp.so.1"
chmod 644 "$d/lib/libgomp.so.1"
for p in neuromz neuromz-server; do
    # exactly $ORIGIN/lib: no other folder, no empty entry (the current folder)
    readelf -d "$d/$p" | grep -q 'R.*PATH.*\[\$ORIGIN/lib\]$' || {
        echo "package-linux: $p's RUNPATH is not exactly \$ORIGIN/lib:" >&2; readelf -d "$d/$p" | grep PATH >&2; exit 1; }
done
lib=$bld/cli/_deps/neuromz-src
[ -d "$lib" ] || lib=$(sed -n 's/^NMZ_LOCAL_PATH:PATH=//p' "$bld/cli/CMakeCache.txt")
cp "$here/README.md" "$here/LICENSE" "$here/CHANGELOG.md" "$d/"
cp "$here/docs/QUICKSTART.md" "$here/docs/USING-NEUROMZ.md" "$here/docs/SERVER.md" "$here/docs/TRACE.md" "$d/docs/"
cp "$lib/docs/BENCHMARKS.md" "$d/docs/"
cp "$here/examples/"*.csv "$here/examples/"*.txt "$here/examples/DATASETS.md" "$d/examples/"
mkdir -p "$d/scripts" # MNIST, CIFAR-10 and the texts, checksum-verified (`sh scripts/get_mnist.sh` makes data/)
cp "$lib/scripts/get_mnist.sh" "$lib/scripts/get_cifar10.sh" "$lib/scripts/get_text.sh" "$lib/scripts/strip_wikitext.awk" "$d/scripts/"
cp "$here/dist/INSTALL-LINUX.md" "$d/INSTALL.md"
cp "$srv/dist/server.conf.example" "$d/config/server.conf.example"
cp "$here/dist/client.conf.example" "$d/config/client.conf.example"
# the unit names the package's folder (INSTALL.md: /opt/neuromz)
sed 's|/usr/local/bin/neuromz-server|/opt/neuromz/neuromz-server|g' "$srv/dist/neuromz-server.service" \
    >"$d/config/neuromz-server.service"
# third-party notices: the header (with the Unicode Character Database's licence), zstd's (vendored in the
# protocol library), libgomp's; the CPU package's without the row of NVIDIA's files, which it has not
proto=$bld/cli/_deps/neuromz_protocol-src
[ -d "$proto" ] || proto=$(sed -n 's/^NMZP_LOCAL_PATH:PATH=//p' "$bld/cli/CMakeCache.txt")
{
    cat "$here/dist/THIRD-PARTY-NOTICES.md"
    printf '\n## Zstandard (zstd)\n\n```\n'
    cat "$proto/third_party/zstd/LICENSE"
    printf '```\n\n## GCC OpenMP runtime (lib/libgomp.so.1)\n\n```\n'
    if [ -f /usr/share/doc/libgomp1/copyright ]; then cat /usr/share/doc/libgomp1/copyright; else
        echo "GPL version 3 with the GCC Runtime Library Exception, version 3.1: https://www.gnu.org/licenses/gcc-exception-3.1.html"; fi
    printf '```\n'
} >"$stage/notices.md"
grep -v 'LICENSE-NVIDIA-CUDA.txt' "$stage/notices.md" >"$d/THIRD-PARTY-NOTICES.md"
files="$name.tar.gz"
# the -cuda package: the module next to the programs (where the loader looks first) and cuBLAS next to it (the
# module loads it from its own folder first; cuBLAS finds cuBLASLt through NVIDIA's $ORIGIN RUNPATH)
if [ -n "$cuda" ]; then
    g=$stage/$name-cuda
    cp -R "$d" "$g"
    cp "$stage/notices.md" "$g/THIRD-PARTY-NOTICES.md"
    cp "$bld/cli/libneuromz_cuda.so" "$g/"
    strip --strip-unneeded "$g/libneuromz_cuda.so"
    for l in libcublas.so.13 libcublasLt.so.13; do
        src=$(ls "$cuda"/lib64/$l "$cuda"/lib/$l 2>/dev/null | head -1)
        [ -n "$src" ] || { echo "package-linux: $l not found in $cuda" >&2; exit 1; }
        cp -L "$src" "$g/$l"
        chmod 644 "$g/$l"
    done
    cp "${NVIDIA_EULA:-$cuda/LICENSE}" "$g/LICENSE-NVIDIA-CUDA.txt"
    files="$files $name-cuda.tar.gz"
else
    echo "package-linux: no CUDA: the CPU package only (a local test, not a release)" >&2
fi
rm "$stage/notices.md"
mkdir -p "$out"
for f in $files; do
    tar -C "$stage" --owner=0 --group=0 --numeric-owner --sort=name -czf "$out/$f" "${f%.tar.gz}"
done

# shellcheck disable=SC2086
(cd "$out" && sha256sum $files >SHA256SUMS)
echo "packages in $out:"
(cd "$out" && ls -l $files SHA256SUMS && cat SHA256SUMS)
