#!/bin/sh
# linux_package_checks_test.sh [NEUROMZ] — dist/check-linux-package.sh's checks, each on an input
# that must pass and on one that must fail: fake ldd, nm, objdump and cuobjdump outputs, and, given this build's
# program, its real ldd and objdump (Linux: binutils), and a package folder made from it, whole and then broken.
#   sh tests/linux_package_checks_test.sh [NEUROMZ]
set -u
here=$(cd "$(dirname "$0")" && pwd)
NMZ_CHECK_LINUX_PACKAGE_SOURCED=1
. "$here/../dist/check-linux-package.sh"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nmz_lpc.XXXXXX") || exit 2
trap 'rm -rf "$tmp"' EXIT
T=$tmp
fails=0
count=0
ok() { count=$((count + 1)); echo "ok   $1"; }
bad() { count=$((count + 1)); fails=$((fails + 1)); echo "FAIL $1"; }
yes_() { if "$@" >/dev/null 2>&1; then ok "$desc"; else bad "$desc"; fi; }
no_() { if "$@" >/dev/null 2>&1; then bad "$desc"; else ok "$desc"; fi; }

# --- fake tool outputs
printf '\tlinux-vdso.so.1 (0x1)\n\tlibgomp.so.1 => /p/lib/libgomp.so.1 (0x2)\n\tlibc.so.6 => /lib/libc.so.6 (0x3)\n' >"$T/ldd-ok"
printf '\tlibcudart.so.13 => /usr/local/cuda/lib64/libcudart.so.13 (0x4)\n' | cat "$T/ldd-ok" - >"$T/ldd-cuda"
desc="no CUDA import: a clean program passes"; yes_ nmz_no_cuda_import <"$T/ldd-ok"
desc="no CUDA import: a program importing libcudart fails"; no_ nmz_no_cuda_import <"$T/ldd-cuda"
printf 'undefined symbol: nmz__op_failed\t(/p/libneuromz_cuda.so)\n' | cat "$T/ldd-ok" - >"$T/lddr-bad"
desc="no undefined symbol: a complete module passes"; yes_ nmz_no_undefined <"$T/ldd-ok"
desc="no undefined symbol: an undefined one fails"; no_ nmz_no_undefined <"$T/lddr-bad"
printf '0000000000001100 T nmz_cuda_module_abi\n0000000000001110 T nmz_cuda_module_backend\n0000000000001000 T _init\n' >"$T/nm-ok"
printf '0000000000002000 T cudaMalloc\n' | cat "$T/nm-ok" - >"$T/nm-more"
grep -v backend "$T/nm-ok" >"$T/nm-less"
desc="two exports: exactly the entry points pass"; yes_ nmz_two_exports <"$T/nm-ok"
desc="two exports: the CUDA runtime's names exported too fail"; no_ nmz_two_exports <"$T/nm-more"
desc="two exports: one entry point missing fails"; no_ nmz_two_exports <"$T/nm-less"
printf '0 DF *UND* 0 GLIBC_2.2.5 memcpy\n0 DF *UND* 0 GLIBC_2.34 __libc_start_main\n0 DF *UND* 0 GLIBC_2.4 x\n' >"$T/obj-ok"
printf '0 DF *UND* 0 GLIBC_2.38 __isoc23_strtol\n' | cat "$T/obj-ok" - >"$T/obj-new"
desc="glibc: 2.34 needed, 2.35 allowed passes (2.4 < 2.34 numerically)"; yes_ nmz_glibc_at_most 2.35 <"$T/obj-ok"
desc="glibc: 2.38 needed fails"; no_ nmz_glibc_at_most 2.35 <"$T/obj-new"
desc="glibc: no version found fails"; no_ nmz_glibc_at_most 2.35 </dev/null
for a in 75 80 86 89 90 100 120; do echo "ELF file    $a: libneuromz_cuda.1.sm_$a.cubin"; done >"$T/elf-ok"
grep -v sm_120 "$T/elf-ok" >"$T/elf-less"
echo "PTX file    1: libneuromz_cuda.1.sm_120.ptx" >"$T/ptx-ok"
echo "PTX file    1: libneuromz_cuda.1.sm_90.ptx" >"$T/ptx-old"
desc="GPU code: the stated machine code passes"; yes_ nmz_gpu_code_is "$GPU_ELF" <"$T/elf-ok"
desc="GPU code: sm_120 missing fails"; no_ nmz_gpu_code_is "$GPU_ELF" <"$T/elf-less"
desc="GPU code: PTX for sm_120 passes"; yes_ nmz_gpu_code_is "$GPU_PTX" <"$T/ptx-ok"
desc="GPU code: PTX for sm_90 only fails"; no_ nmz_gpu_code_is "$GPU_PTX" <"$T/ptx-old"

# --- this build's program: its real ldd and objdump, and a package folder made from it
if [ $# -ge 1 ] && [ -f "$1" ] && command -v objdump >/dev/null 2>&1; then
    ldd "$1" >"$T/real-ldd" 2>&1
    desc="no CUDA import: this build's program passes"; yes_ nmz_no_cuda_import <"$T/real-ldd"
    objdump -T "$1" >"$T/real-obj" 2>&1
    desc="glibc: this build's program, against its own newest version, passes"
    g=$(grep -o 'GLIBC_[0-9][0-9.]*' "$T/real-obj" | sed 's/GLIBC_//' | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)
    yes_ nmz_glibc_at_most "$g" <"$T/real-obj"
    desc="glibc: this build's program, against 2.0, fails"; no_ nmz_glibc_at_most 2.0 <"$T/real-obj"
    # a package folder: the program as both programs, lib/, the documents; NMZ_PKG_NO_CUDA=1 (no module here)
    P=$T/pkg
    mkdir -p "$P/docs" "$P/examples" "$P/config" "$P/lib" "$P/scripts"
    cp "$1" "$P/neuromz"; cp "$1" "$P/neuromz-server"
    for d in INSTALL.md README.md CHANGELOG.md LICENSE docs/QUICKSTART.md docs/USING-NEUROMZ.md docs/SERVER.md \
        docs/TRACE.md docs/BENCHMARKS.md examples/iris_train.csv examples/DATASETS.md config/server.conf.example \
        config/client.conf.example config/neuromz-server.service lib/libgomp.so.1 scripts/get_mnist.sh scripts/get_cifar10.sh \
        scripts/get_text.sh; do echo x >"$P/$d"; done
    printf 'UNICODE LICENSE V3\nUnicode Character Database 15.1.0\nBSD License\nZstandard\nGCC RUNTIME LIBRARY EXCEPTION\n' >"$P/THIRD-PARTY-NOTICES.md"
    # this build's program as the package's: its own newest glibc is the ceiling (CI builds on a newer distribution
    # than the packages' Ubuntu 22.04; the ceiling itself is tested above)
    run() { NMZ_PKG_GLIBC_MAX=$g NMZ_PKG_NO_CUDA=1 sh "$here/../dist/check-linux-package.sh" "$P" >"$T/out" 2>&1; }
    desc="the package folder, whole (no module, NMZ_PKG_NO_CUDA=1), passes"; yes_ run
    rm "$P/docs/TRACE.md"
    desc="a document missing (docs/TRACE.md) fails"; no_ run
    echo x >"$P/docs/TRACE.md"
    grep -v "UNICODE" "$P/THIRD-PARTY-NOTICES.md" >"$T/n" && cp "$T/n" "$P/THIRD-PARTY-NOTICES.md"
    desc="the notices without the Unicode licence fail"; no_ run
    printf 'UNICODE LICENSE V3\n' >>"$P/THIRD-PARTY-NOTICES.md"
    desc="... and pass again with it"; yes_ run
    echo x >"$P/libneuromz_cuda.so"
    desc="a module in the CPU package fails"; no_ run
    rm "$P/libneuromz_cuda.so"
    echo x >"$P/LICENSE-NVIDIA-CUDA.txt"
    desc="NVIDIA's EULA in the CPU package fails"; no_ run
    rm "$P/LICENSE-NVIDIA-CUDA.txt"
    cp "$P/THIRD-PARTY-NOTICES.md" "$T/n"
    echo "| NVIDIA's cuBLAS | libcublas.so.13 | LICENSE-NVIDIA-CUDA.txt |" >>"$P/THIRD-PARTY-NOTICES.md"
    desc="NVIDIA's notice in the CPU package fails"; no_ run
    cp "$T/n" "$P/THIRD-PARTY-NOTICES.md"
    desc="a -cuda package without its module (NMZ_PKG_NO_CUDA unset) fails"
    if NMZ_PKG_GLIBC_MAX=$g sh "$here/../dist/check-linux-package.sh" "$P" >"$T/out" 2>&1; then bad "$desc"; else ok "$desc"; fi
else echo "     (no program given, or no objdump: the checks on real files are not run)"; fi

echo
echo "$count linux package check tests, $fails failure(s)"
[ "$fails" -eq 0 ]
