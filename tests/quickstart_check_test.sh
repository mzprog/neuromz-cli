#!/bin/sh
# quickstart_check_test.sh PYTHON NEUROMZ — dist/quickstart_check.py (DESIGN C46), the Windows package test's
# QUICKSTART checker, run on this build's program through the isolation guard (tests/isolate.sh):
#   - the guide as it is: exit 0 (QUICKSTART's --version line has other build ids: they are not compared);
#   - the guide's build ids and dates changed: still 0;
#   - one output line changed (the test's loss): exit 1, and the line is named;
#   - the --version line's version changed (9.9.9), or its shape broken: exit 1;
#   - a guide with no commands: exit 1 (nothing compared is not a pass).
# QUICKSTART's numbers are those of an x86-64 build (CMake registers the test there only).
set -u
[ $# -eq 2 ] || { echo "usage: quickstart_check_test.sh PYTHON NEUROMZ" >&2; exit 2; }
PY=$1
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_qs_test.XXXXXX") || exit 2
trap 'rm -rf "$T"' EXIT
if command -v cygpath >/dev/null 2>&1; then T=$(cygpath -m "$T"); fi
NMZ_ISOLATE_SH="$here/isolate.sh"
. "$NMZ_ISOLATE_SH"
NMZ_TEST_PORTS=""
nmz_isolate "$T" "$2" >/dev/null 2>&1 || true
nmz_guard "$T" || { echo "quickstart_check_test: refusing to start: the program would not be isolated" >&2; exit 2; }
fails=0
count=0
ok() { count=$((count + 1)); echo "ok   $1"; }
bad() { count=$((count + 1)); fails=$((fails + 1)); echo "FAIL $1"; }

# a package-like folder: the guide and the examples, fresh for every run (the commands write models there)
run() { # GUIDE: the checker's exit status; its output in $T/out
    rm -rf "$T/pkg"
    mkdir -p "$T/pkg/docs" "$T/pkg/examples"
    cp "$1" "$T/pkg/docs/QUICKSTART.md"
    cp "$repo/examples/"*.csv "$T/pkg/examples/"
    "$PY" "$repo/dist/quickstart_check.py" "$T/pkg/docs/QUICKSTART.md" "$T/pkg" --program "$B" >"$T/out" 2>&1
}
G=$repo/docs/QUICKSTART.md

run "$G"
rc=$?
if [ $rc -eq 0 ]; then ok "the guide as it is: $(tail -1 "$T/out")"; else bad "the guide as it is: exit $rc"; cat "$T/out"; fi
grep -q "^same .*neuromz --version" "$T/out" && ok "  ... --version compared (versions and shape)" || bad "  ... --version not compared"

sed 's/build [0-9a-f]\{7\} 20[0-9-]*/build ffffff0 2031-01-01/g' "$G" >"$T/g1.md"
run "$T/g1.md"
rc=$?
[ $rc -eq 0 ] && ok "other build ids and dates in the guide: still exit 0" || { bad "other build ids: exit $rc"; grep -A3 DIFFERS "$T/out"; }

line=$(grep -n -m1 '^  loss 0\.0561373   accuracy  96\.7%' "$G" | cut -d: -f1)
if [ -n "$line" ]; then
    sed "${line}s/0\\.0561373/0.0561374/" "$G" >"$T/g2.md"
    run "$T/g2.md"
    rc=$?
    [ $rc -eq 1 ] && grep -q "guide: *loss 0.0561374" "$T/out" && ok "one output line changed (the test's loss): exit 1, the line named" ||
        { bad "one output line changed: exit $rc"; tail -5 "$T/out"; }
else bad "the guide has no test loss line to change"; fi

sed 's/^neuromz-cli [0-9][^ ]* (build/neuromz-cli 9.9.9 (build/' "$G" >"$T/g3.md"
run "$T/g3.md"
rc=$?
[ $rc -eq 1 ] && grep -q "DIFFERS.*--version" "$T/out" && ok "another version in the guide's --version line: exit 1" ||
    { bad "another version: exit $rc"; tail -5 "$T/out"; }

sed 's/; library \([^ ]*\), build/; library \1 build/' "$G" >"$T/g4.md" # a comma dropped: the line's shape
run "$T/g4.md"
rc=$?
[ $rc -eq 1 ] && grep -q "DIFFERS.*--version" "$T/out" && ok "the --version line's shape broken: exit 1" ||
    { bad "the shape broken: exit $rc"; tail -5 "$T/out"; }

printf '# Quick start\n\nNo commands here.\n' >"$T/g5.md"
run "$T/g5.md"
rc=$?
[ $rc -eq 1 ] && ok "a guide with no commands: exit 1 ($(tail -1 "$T/out"))" || bad "a guide with no commands: exit $rc"

if nmz_refused "$T"; then bad "the isolation guard refused a run"; fi
echo
echo "$count quickstart_check tests, $fails failure(s)"
[ "$fails" -eq 0 ]
