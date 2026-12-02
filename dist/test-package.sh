#!/bin/sh
# test-package.sh — the Linux package's test (DESIGN C45, C46), for a clean machine or container: POSIX sh,
# coreutils, grep, sed, awk and ldd only (Ubuntu's and Debian's base images).
#
#   sh dist/test-package.sh PKGDIR    PKGDIR: the unpacked neuromz-VERSION-linux-x64.tar.gz
#
# Every program and library finds what it needs (the programs libgomp in lib/, the module and cuBLAS theirs);
# show device says why the GPU is not used on this machine (the package has the CUDA module: on a machine
# without a GPU its init reports no driver or no device; a local package built without CUDA has no module);
# a training run on the CPU has no error; and QUICKSTART's steps, as the package's own docs/QUICKSTART.md
# writes them, give the guide's output (timings aside). With NMZ_PKG_EXPECT_GPU=1 (a GPU machine), show device
# must say the GPU is ready instead.
#
# The program never reads a real client.conf here: NEUROMZ_CLIENT_CONFIG names a file in the test's own
# folder that does not exist (local mode). Exit status 0 when every check passed.
set -u
[ $# -eq 1 ] || { echo "usage: test-package.sh PKGDIR" >&2; exit 2; }
pkg=$(cd "$1" && pwd -P) || exit 2
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_pkg_test.XXXXXX") || exit 2
trap 'rm -rf "$T"' EXIT
NEUROMZ_CLIENT_CONFIG="$T/no-client.conf"
export NEUROMZ_CLIENT_CONFIG
unset LD_LIBRARY_PATH NMZ_CUDA_MODULE
fails=0
count=0
ok() { count=$((count + 1)); echo "ok   $1"; }
bad() { count=$((count + 1)); fails=$((fails + 1)); echo "FAIL $1"; }

# every file finds what it needs: the programs libgomp in lib/, the module and cuBLAS theirs
libs_found() {
    for f in "$@"; do
        [ -e "$pkg/$f" ] || continue
        if ldd "$pkg/$f" >"$T/ldd" 2>&1 && ! grep -q "not found" "$T/ldd"; then ok "ldd $f: every library found"
        else bad "ldd $f"; cat "$T/ldd"; fi
    done
}

"$pkg/neuromz" --version >"$T/v" 2>&1 && ok "$(cat "$T/v")" || { bad "neuromz --version"; cat "$T/v"; }
"$pkg/neuromz-server" --version >"$T/v" 2>&1 && ok "$(cat "$T/v")" || { bad "neuromz-server --version"; cat "$T/v"; }
if ldd "$pkg/neuromz" | grep -q "libgomp.so.1 => $pkg/lib/libgomp.so.1"; then
    ok "the program's OpenMP runtime is the package's (lib/libgomp.so.1)"
else
    bad "libgomp.so.1 is not the package's"; ldd "$pkg/neuromz"
fi
for p in neuromz neuromz-server; do # $ORIGIN/lib and nothing after it: an empty entry would be the current folder
    if grep -a -q '\$ORIGIN/lib:' "$pkg/$p" || ! grep -a -q '\$ORIGIN/lib' "$pkg/$p"; then
        bad "$p: its RUNPATH is not exactly \$ORIGIN/lib"
    else ok "$p: its RUNPATH is \$ORIGIN/lib, with no empty entry"; fi
done
module=0
if [ -e "$pkg/libneuromz_cuda.so" ]; then
    module=1
    for f in libcublas.so.13 libcublasLt.so.13 LICENSE-NVIDIA-CUDA.txt; do
        [ -e "$pkg/$f" ] && ok "the GPU part: $f" || bad "the GPU part $f is missing"
    done
else
    echo "     (no libneuromz_cuda.so: a package built without CUDA, a local test)"
fi
libs_found neuromz neuromz-server libneuromz_cuda.so libcublas.so.13 libcublasLt.so.13
"$pkg/neuromz" show device >"$T/dev" 2>&1
cat "$T/dev"
cudaline=$(grep -E '^ *cuda +(not usable|ready)' "$T/dev" | sed 's/^ *//')
if [ "${NMZ_PKG_EXPECT_GPU:-}" = 1 ]; then
    case $cudaline in "cuda   ready"*|"cuda ready"*) ok "show device: $cudaline" ;; *) bad "show device: no GPU ready ($cudaline)" ;; esac
elif [ $module = 1 ]; then
    if grep -q "no CUDA module" "$T/dev"; then bad "the CUDA module was not loaded"
    else ok "the CUDA module loads"; fi
    if printf '%s' "$cudaline" | grep -E -q "not usable: (no NVIDIA driver is installed|no CUDA device found)"; then
        ok "show device: $cudaline"
    else bad "show device does not say that there is no NVIDIA driver or device ($cudaline)"; fi
else
    if printf '%s' "$cudaline" | grep -F -q "not usable: no CUDA module: libneuromz_cuda.so is not next to the program ($pkg)"; then
        ok "show device: no CUDA module, next to the program ($pkg)"
    else bad "show device does not say the CUDA module is missing ($cudaline)"; fi
fi
if [ "${NMZ_PKG_EXPECT_GPU:-}" != 1 ]; then
    grep -q "Device: cpu \[auto\] no usable GPU, using the CPU" "$T/dev" && ok "auto is the CPU: no usable GPU" ||
        bad "auto is not the CPU with the short note"
    # --device cuda: refused with the reason before anything is computed, no crash (exit 1)
    (cd "$T" && "$pkg/neuromz" --device cuda new 2 4 1 -o cuda.nmz) >"$T/devc" 2>&1
    rc=$?
    if [ $rc -eq 1 ] && grep -q "^error: --device cuda: the cuda backend cannot be used: " "$T/devc" && [ ! -e "$T/cuda.nmz" ]; then
        ok "--device cuda fails cleanly (exit 1): $(head -1 "$T/devc" | cut -c1-110)"
    else bad "--device cuda: exit $rc"; cat "$T/devc"; fi
fi
# a training on the CPU (auto), with no error
(cd "$T" && "$pkg/neuromz" new 2 8 1 --seed 3 -o xor.nmz >"$T/new" 2>&1 &&
    "$pkg/neuromz" -m xor.nmz train "$pkg/examples/xor.csv" --epochs 200 >"$T/train" 2>&1)
rc=$?
if [ $rc -eq 0 ] && ! grep -i -q "error\|warning" "$T/train"; then
    ok "training with auto, no error: $(grep -m1 'device:' "$T/train" | sed 's/^ *//'); $(tail -n 2 "$T/train" | head -1 | cut -c1-90)"
else bad "training (exit $rc)"; cat "$T/new" "$T/train"; fi

if [ "${NMZ_PKG_EXPECT_GPU:-}" = 1 ]; then # the guide's numbers are the CPU's
    echo; echo "$count package checks (QUICKSTART skipped: a GPU machine), $fails failure(s)"; [ "$fails" -eq 0 ]; exit
fi

# --- QUICKSTART, from the package's own copy: every "$ command" of its plain ``` blocks, run in a copy of the
# package (the commands write models), the output compared with the guide's lines after it. A guide line "…"
# ends the comparison (the guide shortens there); timings are not compared (0.0s, 0.1s); --version is skipped
# (the build differs); "$ cat FILE" writes FILE with the guide's lines (the lesson the shell reads).
W=$T/work
mkdir -p "$W"
cp -R "$pkg/." "$W/"
mkdir -p "$T/cases"
awk -v dir="$T/cases" '
    function close_case() { if (ef != "") close(ef); ef = ""; blank = 0 }
    /^```/ { if (infence) { infence = 0; plain = 0; close_case() } else { infence = 1; plain = ($0 == "```") } next }
    !plain { next }
    /^\$ / { close_case(); n++; f = dir "/" n ".cmd"; print substr($0, 3) > f; close(f); ef = dir "/" n ".exp"; printf "" > ef; next }
    ef != "" { if ($0 == "") { blank++; next } while (blank > 0) { print "" > ef; blank-- } print > ef }
' "$pkg/docs/QUICKSTART.md"
norm() { sed -e 's/[[:space:]]*$//' -e 's/[0-9][0-9]*\.[0-9][0-9]*s\b/#s/g' "$1"; }
i=1
while [ -f "$T/cases/$i.cmd" ]; do
    cmd=$(cat "$T/cases/$i.cmd")
    case $cmd in
    *--version*) i=$((i + 1)); continue ;;
    "cat "*) cp "$T/cases/$i.exp" "$W/${cmd#cat }"; ok "quickstart: $cmd (written from the guide)"; i=$((i + 1)); continue ;;
    esac
    run=$(printf '%s' "$cmd" | sed 's|\./build/neuromz|./neuromz|g')
    (cd "$W" && sh -c "$run") >"$T/got" 2>&1
    norm "$T/cases/$i.exp" >"$T/want.n"
    norm "$T/got" >"$T/got.n"
    # up to a "…" line of the guide
    cut=$(grep -n '^[[:space:]]*…[[:space:]]*$' "$T/want.n" | head -1 | cut -d: -f1)
    if [ -n "$cut" ]; then
        head -n $((cut - 1)) "$T/want.n" >"$T/w2"; mv "$T/w2" "$T/want.n"
        head -n $((cut - 1)) "$T/got.n" >"$T/g2"; mv "$T/g2" "$T/got.n"
    fi
    if cmp -s "$T/want.n" "$T/got.n"; then ok "quickstart: $cmd"
    else
        bad "quickstart: $cmd"
        echo "  the guide:"; sed 's/^/    /' "$T/want.n"
        echo "  the package:"; sed 's/^/    /' "$T/got.n"
    fi
    i=$((i + 1))
done
[ "$i" -gt 10 ] && ok "quickstart: $((i - 1)) commands read from the guide" || bad "quickstart: only $((i - 1)) commands found in docs/QUICKSTART.md"

echo
echo "$count package checks, $fails failure(s)"
[ "$fails" -eq 0 ]
