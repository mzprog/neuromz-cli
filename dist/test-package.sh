#!/bin/sh
# test-package.sh — the Linux package's test (DESIGN C45), for a clean machine or container: POSIX sh,
# coreutils, grep, sed, awk and ldd only (Ubuntu's and Debian's base images).
#
#   sh dist/test-package.sh core PKGDIR    QUICKSTART's steps, as the package's own docs/QUICKSTART.md writes
#                                          them, give the guide's output (timings aside); show device says
#                                          there is no CUDA module; every program finds its libraries
#   sh dist/test-package.sh cuda PKGDIR    after the CUDA package is unpacked over PKGDIR: the module loads
#                                          (no "no CUDA module") and its init names what is missing on a
#                                          machine without a GPU; the module and cuBLAS find theirs
#
# The program never reads a real client.conf here: NEUROMZ_CLIENT_CONFIG names a file in the test's own
# folder that does not exist (local mode). Exit status 0 when every check passed.
set -u
[ $# -eq 2 ] || { echo "usage: test-package.sh core|cuda PKGDIR" >&2; exit 2; }
mode=$1
pkg=$(cd "$2" && pwd -P) || exit 2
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
libs_found neuromz neuromz-server libneuromz_cuda.so libcublas.so.13 libcublasLt.so.13
"$pkg/neuromz" show device >"$T/dev" 2>&1
cat "$T/dev"

if [ "$mode" = cuda ]; then
    if grep -q "no CUDA module" "$T/dev"; then bad "the CUDA module was not loaded"
    else ok "the CUDA module loads"; fi
    if grep -E -q "cuda +not usable: .*(no NVIDIA driver is installed|no CUDA device found)" "$T/dev" ||
       grep -E -q "cuda +ready" "$T/dev"; then
        ok "show device: $(grep -E 'cuda +(not usable|ready)' "$T/dev" | sed 's/^ *//')"
    else bad "show device names no driver, device or GPU"; fi
    echo
    echo "$count package checks (cuda), $fails failure(s)"
    [ "$fails" -eq 0 ]
    exit
fi

if grep -F -q "not usable: no CUDA module: libneuromz_cuda.so is not next to the program ($pkg)" "$T/dev"; then ok "show device: no CUDA module, next to the program ($pkg)"; else bad "show device does not say the CUDA module is missing"; fi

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
echo "$count package checks (core), $fails failure(s)"
[ "$fails" -eq 0 ]
