#!/bin/sh
# test-package.sh — the Linux package's test, for a clean machine or container: POSIX sh,
# coreutils, grep, sed, awk and ldd only (Ubuntu's and Debian's base images). Every run of the program goes through
# the isolation guard of tests/isolate.sh, so this file needs the repository's tests/ next to dist/.
#
#   sh dist/test-package.sh PKGDIR    PKGDIR: the unpacked neuromz-VERSION-linux-x64-cuda.tar.gz, or with
#                                     NMZ_PKG_NO_CUDA=1 the CPU package (neuromz-VERSION-linux-x64.tar.gz)
#
# Checked:
#   - the program and the server run, report the same version, and the program's --version has its shape;
#   - the programs use the package's libgomp (lib/), their RUNPATH is exactly $ORIGIN/lib, and every program and
#     library finds what it needs (ldd);
#   - the GPU parts are there (the module, cuBLAS, NVIDIA's EULA) — the CPU package has none, and only then
#     (NMZ_PKG_NO_CUDA=1) is that accepted;
#   - show device: on a machine without a GPU the module loads and reports no driver or no device (or, without the
#     module, says so), auto is the CPU with the short note, and --device cuda fails cleanly; with
#     NMZ_PKG_EXPECT_GPU=1 (a GPU machine) the GPU must be ready instead;
#   - the CPU package where NVIDIA's driver is (an empty libcuda.so.1 on LD_LIBRARY_PATH: only its presence is looked
#     at): auto's note and the cuda line say the package is CPU-only and name the -cuda package of this version;
#   - a training on the CPU has no error;
#   - QUICKSTART's steps, as the package's own docs/QUICKSTART.md writes them, give the guide's output: timings and
#     --version's build ids and dates aside (they differ on every build); at least 8 commands compared. A new model
#     starts from random weights unless --seed is given and the guide's commands give none: its outputs are those of
#     seed 42, which the check adds to every `new` without --seed (as dist/quickstart_check.py does).
# The program never reads a real client.conf: NEUROMZ_CLIENT_CONFIG names a file in the test's own folder that does
# not exist (local mode), and the guard refuses anything else. Exit status 0 when every check passed.
set -u
[ $# -eq 1 ] || { echo "usage: test-package.sh PKGDIR" >&2; exit 2; }
pkg=$(cd "$1" && pwd -P) || exit 2
iso=$(cd "$(dirname "$0")/../tests" 2>/dev/null && pwd)/isolate.sh
[ -f "$iso" ] || { echo "test-package: no tests/isolate.sh next to dist/ (the isolation guard)" >&2; exit 2; }
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_pkg_test.XXXXXX") || exit 2
trap 'rm -rf "$T"' EXIT
unset LD_LIBRARY_PATH NMZ_CUDA_MODULE
NMZ_ISOLATE_SH=$iso
. "$NMZ_ISOLATE_SH"
NMZ_TEST_PORTS=""
nmz_isolate "$T" "$pkg/neuromz" >/dev/null 2>&1 || true
nmz_guard "$T" || { echo "test-package: refusing to start: the program would not be isolated" >&2; exit 2; }
fails=0
count=0
ok() { count=$((count + 1)); echo "ok   $1"; }
bad() { count=$((count + 1)); fails=$((fails + 1)); echo "FAIL $1"; }
# a build id and its date ("build 0a5828b 2026-12-01", "-dirty", "unknown"): differ on every build
BUILD_RE='build \([0-9a-f]\{7,40\}\(-dirty\)\{0,1\}\|unknown\) [0-9]\{4\}-[0-9]\{2\}-[0-9]\{2\}'

# --- the programs, their versions
if "$B" --version --full >"$T/v" 2>&1; then
    v=$(sed -n 's/^neuromz-cli \([^ ]*\) .*/\1/p' "$T/v")
    if sed "s/$BUILD_RE/build B/g" "$T/v" | grep -q '^neuromz-cli [0-9][^ ]* (build B; library [0-9][^ ]*, build B; protocol [0-9][^ ]*, build B)$'; then
        ok "$(cat "$T/v")"
    else bad "neuromz --version has not the shape the guide shows: $(cat "$T/v")"; fi
else bad "neuromz --version: $(cat "$T/v")"; v=""; fi
if "$pkg/neuromz-server" --version >"$T/sv" 2>&1; then
    sv=$(sed -n 's/^neuromz-server \([^ ]*\).*/\1/p' "$T/sv")
    [ -n "$v" ] && [ "$sv" = "$v" ] && ok "$(cat "$T/sv")" || bad "the server's version ($sv) is not the program's ($v)"
else bad "neuromz-server --version: $(cat "$T/sv")"; fi

# --- libraries: the package's libgomp, the RUNPATH, every dependency found
if ldd "$pkg/neuromz" >"$T/ldd" 2>&1 && grep -q "libgomp.so.1 => $pkg/lib/libgomp.so.1" "$T/ldd"; then
    ok "the program's OpenMP runtime is the package's (lib/libgomp.so.1)"
else bad "libgomp.so.1 is not the package's"; cat "$T/ldd"; fi
for p in neuromz neuromz-server; do # the RUNPATH string itself (NUL-ended in the file): exactly $ORIGIN/lib
    rp=$(grep -a -o '[[:print:]]*\$ORIGIN[[:print:]]*' "$pkg/$p" | sort -u | tr '\n' ' ')
    [ "$rp" = '$ORIGIN/lib ' ] && ok "$p: its RUNPATH is exactly \$ORIGIN/lib" || bad "$p: its RUNPATH is '$rp', not \$ORIGIN/lib"
done
gpu=1
[ "${NMZ_PKG_NO_CUDA:-}" = 1 ] && gpu=0
for f in libneuromz_cuda.so libcublas.so.13 libcublasLt.so.13 LICENSE-NVIDIA-CUDA.txt; do
    if [ -e "$pkg/$f" ]; then
        [ $gpu = 1 ] && ok "the GPU part: $f" || bad "$f in a package built without CUDA (NMZ_PKG_NO_CUDA=1)"
    else
        [ $gpu = 1 ] && bad "the GPU part $f is missing" || ok "no $f (a package built without CUDA, NMZ_PKG_NO_CUDA=1)"
    fi
done
for f in neuromz neuromz-server libneuromz_cuda.so libcublas.so.13 libcublasLt.so.13; do
    [ -e "$pkg/$f" ] || continue
    if ldd "$pkg/$f" >"$T/ldd" 2>&1 && ! grep -q "not found" "$T/ldd"; then ok "ldd $f: every library found"
    else bad "ldd $f"; cat "$T/ldd"; fi
done

# --- show device, auto, --device cuda
"$B" show device --full >"$T/dev" 2>&1   # the devices and the notes (--full)
cat "$T/dev"
cudaline=$(grep -E '^ *cuda +(not usable|ready)' "$T/dev" | sed 's/^ *//')
if [ "${NMZ_PKG_EXPECT_GPU:-}" = 1 ]; then
    case $cudaline in "cuda   ready"*) ok "show device: $cudaline" ;; *) bad "show device: no GPU ready ($cudaline)" ;; esac
elif [ $gpu = 1 ]; then
    if grep -q "no CUDA module" "$T/dev"; then bad "the CUDA module was not loaded"; else ok "the CUDA module loads"; fi
    case $cudaline in
    "cuda   not usable: no NVIDIA driver is installed"* | "cuda   not usable: no CUDA device found"*) ok "show device: $cudaline" ;;
    *) bad "show device does not say that there is no NVIDIA driver or device ($cudaline)" ;;
    esac
else
    case $cudaline in
    "cuda   not usable: no CUDA module: libneuromz_cuda.so is not next to the program ($pkg)"*) ok "show device: no CUDA module, next to the program ($pkg)" ;;
    *) bad "show device does not say the CUDA module is missing ($cudaline)" ;;
    esac
fi
if [ "${NMZ_PKG_EXPECT_GPU:-}" != 1 ]; then
    grep -q "^Device: cpu \[auto\] no usable GPU, using the CPU$" "$T/dev" && ok "auto is the CPU: no usable GPU" ||
        bad "auto is not the CPU with the short note"
    # --device cuda: refused with the reason before anything is computed, no crash (exit 1)
    (cd "$T" && "$B" --device cuda new 2 4 1 -o cuda.nmz) >"$T/devc" 2>&1
    rc=$?
    if [ $rc -eq 1 ] && grep -q "^error: --device cuda: the cuda backend cannot be used: " "$T/devc" && [ ! -e "$T/cuda.nmz" ]; then
        ok "--device cuda fails cleanly (exit 1): $(head -1 "$T/devc" | cut -c1-110)"
    else bad "--device cuda: exit $rc"; cat "$T/devc"; fi
fi
if [ $gpu = 0 ] && [ "${NMZ_PKG_EXPECT_GPU:-}" != 1 ]; then # the CPU package on a machine with NVIDIA's driver
    mkdir -p "$T/driver"
    : >"$T/driver/libcuda.so.1"
    LD_LIBRARY_PATH=$T/driver "$B" show device --full >"$T/devd" 2>&1
    cat "$T/devd"
    want="NVIDIA driver found, but this package is CPU-only: download neuromz-$v-linux-x64-cuda.tar.gz to use the GPU"
    grep -qxF "Device: cpu [auto] $want" "$T/devd" && ok "a driver, the CPU package: auto names neuromz-$v-linux-x64-cuda.tar.gz" ||
        bad "a driver, the CPU package: auto does not name the -cuda package"
    grep -qF "  cuda   not usable: $want (libneuromz_cuda.so is not next to the program: $pkg)" "$T/devd" &&
        ok "a driver, the CPU package: show device's cuda line says so" || bad "a driver, the CPU package: the cuda line does not say so"
fi

# --- a training (auto), with no error
(cd "$T" && "$B" new 2 8 1 --seed 3 -o xor.nmz >"$T/new" 2>&1 && "$B" -m xor.nmz train "$pkg/examples/xor.csv" --epochs 200 --verbose >"$T/train" 2>&1)
rc=$?
# (the program's errors and warnings start their line with "error:" / "warning:"; "squared error" is a default's
# explanation, not one)
if [ $rc -eq 0 ] && grep -q "^  epoch " "$T/train" && ! grep -q "^error:\|^warning:" "$T/new" "$T/train"; then
    ok "training with auto, no error: $(grep -m1 'device:' "$T/train" | sed 's/^ *//')"
else bad "training (exit $rc)"; cat "$T/new" "$T/train"; fi

if [ "${NMZ_PKG_EXPECT_GPU:-}" = 1 ]; then # the guide's numbers are the CPU's
    echo; echo "$count package checks (QUICKSTART skipped: a GPU machine), $fails failure(s)"; [ "$fails" -eq 0 ]; exit
fi

# --- QUICKSTART, from the package's own copy: every "$ command" of its plain ``` blocks, run in a copy of the
# package's examples (the commands write models), the output compared with the guide's lines after it. A guide line
# "…" ends the comparison (the guide shortens there); timings and --version's build ids and dates are not compared
# (they differ on every build); "$ cat FILE" writes FILE with the guide's lines (the lesson the shell reads);
# commands that are not the program (head) run as they are.
W=$T/work
mkdir -p "$W" "$T/cases"
cp -R "$pkg/examples" "$W/"
awk -v dir="$T/cases" '
    function close_case() { if (ef != "") close(ef); ef = ""; blank = 0 }
    /^```/ { if (infence) { infence = 0; plain = 0; close_case() } else { infence = 1; plain = ($0 == "```") } next }
    !plain { next }
    /^\$ / { close_case(); n++; f = dir "/" n ".cmd"; print substr($0, 3) > f; close(f); ef = dir "/" n ".exp"; printf "" > ef; next }
    ef != "" { if ($0 == "") { blank++; next } while (blank > 0) { print "" > ef; blank-- } print > ef }
' "$pkg/docs/QUICKSTART.md"
norm() { sed -e 's/[[:space:]]*$//' -e 's/[0-9][0-9]*\.[0-9][0-9]*s\b/#s/g' -e "s/$BUILD_RE/build B/g" "$1"; }
i=1
compared=0
while [ -f "$T/cases/$i.cmd" ]; do
    cmd=$(cat "$T/cases/$i.cmd")
    case $cmd in
    "cat "*) cp "$T/cases/$i.exp" "$W/${cmd#cat }"; ok "quickstart: $cmd (written from the guide)"; i=$((i + 1)); continue ;;
    esac
    run=$(printf '%s' "$cmd" | sed "s|\\./build/neuromz|\"$B\"|g")
    case "$cmd " in "./build/neuromz new "*) case "$cmd " in *" --seed "*) ;; *) run="$run --seed 42" ;; esac ;; esac
    (cd "$W" && sh -c "$run") >"$T/got" 2>&1
    norm "$T/cases/$i.exp" >"$T/want.n"
    norm "$T/got" >"$T/got.n"
    # up to a "…" line of the guide
    cut=$(grep -n '^[[:space:]]*…[[:space:]]*$' "$T/want.n" | head -1 | cut -d: -f1)
    if [ -n "$cut" ]; then
        head -n $((cut - 1)) "$T/want.n" >"$T/w2"; mv "$T/w2" "$T/want.n"
        head -n $((cut - 1)) "$T/got.n" >"$T/g2"; mv "$T/g2" "$T/got.n"
    fi
    case $cmd in ./build/neuromz*) compared=$((compared + 1)) ;; esac
    if cmp -s "$T/want.n" "$T/got.n"; then ok "quickstart: $cmd"
    else
        bad "quickstart: $cmd"
        echo "  the guide:"; sed 's/^/    /' "$T/want.n"
        echo "  the package:"; sed 's/^/    /' "$T/got.n"
    fi
    i=$((i + 1))
done
[ "$compared" -ge 8 ] && ok "quickstart: $compared commands of the program compared with the guide" ||
    bad "quickstart: only $compared commands of the program found in docs/QUICKSTART.md (at least 8 expected)"
if nmz_refused "$T"; then bad "the isolation guard refused a run (see above)"; fi

echo
echo "$count package checks, $fails failure(s)"
[ "$fails" -eq 0 ]
