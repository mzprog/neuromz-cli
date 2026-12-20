#!/bin/sh
# check-linux-package.sh PKGDIR — what a Linux package is made of (see docs/DESIGN.md), checked on the build
# machine (binutils: ldd, nm, objdump; cuobjdump from $CUDA when the package has the CUDA module). Run by the
# Packages workflow after dist/package-linux.sh, before the clean-container test (dist/test-package.sh); the
# checks are functions (sourced by tests/linux_package_checks_test.sh with fake tool outputs):
#   - the programs import no CUDA library;
#   - the CUDA module has no undefined symbol and exports its two entry points only;
#   - the newest glibc symbol version the programs and the module need is at most the stated minimum (2.35:
#     Ubuntu 22.04; INSTALL.md says so);
#   - the module's GPU code is the stated set: machine code for sm_75 sm_80 sm_86 sm_89 sm_90 sm_100 sm_120, PTX
#     for sm_120 (NMZ_CUDA_ARCHITECTURES of dist/package-linux.sh);
#   - the package has its documents, and its THIRD-PARTY-NOTICES.md the Unicode, zstd and GCC runtime notices (the
#     -cuda package's NVIDIA's too, with cuBLAS and NVIDIA's EULA).
# The CPU package (neuromz-VERSION-linux-x64) has no GPU part: set NMZ_PKG_NO_CUDA=1 for it, and the module's
# checks are skipped (and a module, cuBLAS, NVIDIA's EULA or its notice found is an error). Prints the findings;
# exit 0 when every check passed.
set -u

GLIBC_MAX=${NMZ_PKG_GLIBC_MAX:-2.35} # the stated minimum; the tests set another for a program built elsewhere
GPU_ELF="sm_100 sm_120 sm_75 sm_80 sm_86 sm_89 sm_90"
GPU_PTX="sm_120"

# ldd output on stdin: status 1 (and the line) when it names a CUDA library
nmz_no_cuda_import() { ! grep -E 'libcuda|libcudart|libcublas|libcudnn|libnvrtc'; }
# ldd -r output on stdin: status 1 when a symbol is undefined
nmz_no_undefined() { ! grep 'undefined symbol'; }
# nm -D --defined-only output on stdin: status 0 when the exported names are exactly the two entry points (the
# linker's _init/_fini aside)
nmz_two_exports() {
    nmz_x=$(awk 'NF == 3 && $2 ~ /^[TDBRVWiu]$/ && $3 != "_init" && $3 != "_fini" {print $3}' | sort | tr '\n' ' ')
    [ "$nmz_x" = "nmz_cuda_module_abi nmz_cuda_module_backend " ] || { echo "exports: $nmz_x"; return 1; }
}
# objdump -T output on stdin: the newest GLIBC_x.y; status 1 when it is newer than $1
nmz_glibc_at_most() {
    nmz_g=$(grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//' | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)
    echo "newest glibc symbol version needed: ${nmz_g:-none}"
    [ -n "$nmz_g" ] || return 1
    [ "$(printf '%s\n%s\n' "$nmz_g" "$1" | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)" = "$1" ]
}
# cuobjdump --list-elf (or --list-ptx) output on stdin: status 0 when its architectures are exactly $1
nmz_gpu_code_is() {
    nmz_a=$(sed -n 's/.*\.\(sm_[0-9a-z]*\)\..*/\1/p' | sort -u | tr '\n' ' ' | sed 's/ $//')
    echo "  $nmz_a"
    [ "$nmz_a" = "$1" ]
}

nmz_check_linux_package() { # PKGDIR
    p=$1
    f=0
    note() { echo "ok   $1"; }
    fail() { echo "FAIL $1"; f=1; }
    for x in neuromz neuromz-server; do
        ldd "$p/$x" >"$tmp/ldd" 2>&1 || fail "ldd $x failed"
        nmz_no_cuda_import <"$tmp/ldd" && note "$x imports no CUDA library" || fail "$x imports a CUDA library"
    done
    mods=""
    if [ "${NMZ_PKG_NO_CUDA:-}" = 1 ]; then
        for x in libneuromz_cuda.so libcublas.so.13 libcublasLt.so.13 LICENSE-NVIDIA-CUDA.txt; do
            [ ! -e "$p/$x" ] && note "no $x (the CPU package)" || fail "$x in the CPU package"
        done
        ! grep -q "NVIDIA" "$p/THIRD-PARTY-NOTICES.md" 2>/dev/null && note "no NVIDIA notice (the CPU package)" ||
            fail "THIRD-PARTY-NOTICES.md of the CPU package names NVIDIA's files"
    elif [ ! -e "$p/libneuromz_cuda.so" ]; then
        fail "no libneuromz_cuda.so in the package"
    else
        mods="$p/libneuromz_cuda.so"
        for x in libcublas.so.13 libcublasLt.so.13 LICENSE-NVIDIA-CUDA.txt; do
            [ -s "$p/$x" ] || fail "no $x in the package"
        done
        grep -q "LICENSE-NVIDIA-CUDA.txt" "$p/THIRD-PARTY-NOTICES.md" 2>/dev/null || fail "THIRD-PARTY-NOTICES.md lacks NVIDIA's files"
        ldd -r "$mods" >"$tmp/lddr" 2>&1 || fail "ldd -r of the module failed"
        nmz_no_undefined <"$tmp/lddr" && note "the module has no undefined symbol" || fail "the module has undefined symbols"
        nm -D --defined-only "$mods" >"$tmp/nm" 2>&1 || fail "nm -D of the module failed"
        nmz_two_exports <"$tmp/nm" && note "the module exports nmz_cuda_module_abi and nmz_cuda_module_backend only" ||
            fail "the module exports more (or less) than its two entry points"
        if [ -x "${CUDA:-}/bin/cuobjdump" ]; then
            echo "the module's machine code:"
            "$CUDA/bin/cuobjdump" --list-elf "$mods" >"$tmp/elf" 2>&1 || fail "cuobjdump --list-elf failed"
            nmz_gpu_code_is "$GPU_ELF" <"$tmp/elf" && note "machine code for $GPU_ELF" || fail "the module's machine code is not $GPU_ELF"
            echo "the module's PTX:"
            "$CUDA/bin/cuobjdump" --list-ptx "$mods" >"$tmp/ptx" 2>&1 || fail "cuobjdump --list-ptx failed"
            nmz_gpu_code_is "$GPU_PTX" <"$tmp/ptx" && note "PTX for $GPU_PTX" || fail "the module's PTX is not $GPU_PTX"
        else
            fail "no cuobjdump (\$CUDA/bin/cuobjdump): the module's GPU code cannot be checked"
        fi
    fi
    # shellcheck disable=SC2086
    objdump -T "$p/neuromz" "$p/neuromz-server" $mods >"$tmp/objdump" 2>&1 || fail "objdump -T failed"
    nmz_glibc_at_most "$GLIBC_MAX" <"$tmp/objdump" && note "glibc $GLIBC_MAX is enough (Ubuntu 22.04, Debian 12)" ||
        fail "the package needs a glibc newer than $GLIBC_MAX"
    for d in INSTALL.md README.md CHANGELOG.md LICENSE THIRD-PARTY-NOTICES.md docs/QUICKSTART.md docs/USING-NEUROMZ.md \
        docs/SERVER.md docs/TRACE.md docs/BENCHMARKS.md examples/iris_train.csv examples/DATASETS.md \
        config/server.conf.example config/client.conf.example config/neuromz-server.service lib/libgomp.so.1 \
        scripts/get_mnist.sh scripts/get_cifar10.sh scripts/get_text.sh; do
        [ -s "$p/$d" ] || fail "$d is missing or empty"
    done
    for n in "UNICODE LICENSE V3" "Unicode Character Database 15.1.0" "BSD License" "Zstandard" "GCC RUNTIME LIBRARY EXCEPTION"; do
        grep -q "$n" "$p/THIRD-PARTY-NOTICES.md" 2>/dev/null || fail "THIRD-PARTY-NOTICES.md lacks \"$n\""
    done
    [ $f = 0 ] && note "the package's documents and notices"
    return $f
}

if [ "${NMZ_CHECK_LINUX_PACKAGE_SOURCED:-}" != 1 ]; then
    [ $# -eq 1 ] || { echo "usage: check-linux-package.sh PKGDIR" >&2; exit 2; }
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/nmz_pkgcheck.XXXXXX") || exit 2
    trap 'rm -rf "$tmp"' EXIT
    nmz_check_linux_package "$1"
fi
