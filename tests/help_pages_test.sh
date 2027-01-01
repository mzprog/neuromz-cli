#!/bin/sh
# help_pages_test.sh — every help page stays well below the 4,095 characters an ISO C99 compiler must accept in
# one string literal (each page is one), and every `new` example the help shows runs as written.
#   sh tests/help_pages_test.sh PATH/TO/neuromz      (from the source folder)
# Topics: the commands' and the server commands' help tables in src/commands.c, `options`, and each type of
# `help new TYPE`. A page's size is its text after the usage line, in bytes (the literal's size).
LIMIT=3500
PROG=$1
[ -n "$PROG" ] || { echo "usage: sh tests/help_pages_test.sh PATH/TO/neuromz" >&2; exit 2; }
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_help.XXXXXX") || exit 1
trap 'rm -rf "$T"' EXIT
if command -v cygpath >/dev/null 2>&1; then T=$(cygpath -m "$T"); fi
NMZ_ISOLATE_SH="$(cd "$(dirname "$0")" && pwd)/isolate.sh"
. "$NMZ_ISOLATE_SH"
NMZ_TEST_PORTS=""
nmz_isolate "$T" "$PROG" || exit 1
fails=0
count=0
ok() { count=$((count + 1)); }
bad() { count=$((count + 1)); fails=$((fails + 1)); echo "FAIL $1"; }

# the topics: `    {"NAME", cmd_` in the commands' table, `    {"NAME", "USAGE",` in the server commands' one
cmds=$(sed -n 's/^    {"\([^"]*\)", cmd_.*/\1/p' src/commands.c)
srv=$(sed -n '/k_server_help\[\] = {/,/^};/s/^    {"\([^"]*\)", ".*/\1/p' src/commands.c)
types=$("$B" help new | sed -n 's/^ *Types: //p' | tr -d ',')
[ -n "$cmds" ] && [ -n "$srv" ] && [ -n "$types" ] || { echo "FAIL could not read the topics"; exit 1; }

page() { # TOPIC...: the page's size in bytes after its usage line, without the CRs Windows prints (the literal has
          # none); the page itself in $T/page
    "$B" help "$@" >"$T/page" 2>&1 || return 1
    tail -n +2 "$T/page" | tr -d '\r' | wc -c | tr -d ' '
}
for t in $cmds $srv options; do
    n=$(page "$t") || { bad "help $t failed: $(head -2 "$T/page")"; continue; }
    if [ "$n" -le "$LIMIT" ]; then ok; else bad "help $t is $n bytes (at most $LIMIT; the C99 literal limit is 4095)"; fi
done
for t in $types; do
    n=$(page new "$t") || { bad "help new $t failed: $(head -2 "$T/page")"; continue; }
    if [ "$n" -le "$LIMIT" ]; then ok; else bad "help new $t is $n bytes (at most $LIMIT)"; fi
done
n=$(page generate top) || bad "help generate top failed: $(head -2 "$T/page")" # (round 6b: a page of its own)
if [ -n "$n" ] && [ "$n" -le "$LIMIT" ]; then ok; else bad "help generate top is $n bytes (at most $LIMIT)"; fi
for t in stages values weights; do # (round 6c: the network explorer's views, one page)
    n=$(page show "$t") || { bad "help show $t failed: $(head -2 "$T/page")"; continue; }
    if [ -n "$n" ] && [ "$n" -le "$LIMIT" ] && grep -q "show weights --stage S" "$T/page"; then ok
    else bad "help show $t is $n bytes (at most $LIMIT), or not the explorer's page"; fi
done
"$B" help new nothing >"$T/page" 2>&1 && bad "help new nothing succeeded" || ok

# every example of `help new` and `help new TYPE` (a line `    new ...`) runs as written, in an empty folder
mkdir -p "$T/run"
{ "$B" help new; for t in $types; do "$B" help new "$t"; done; } | sed -n 's/^    \(new [^ ].*\)$/\1/p' |
    sed 's/   .*$//' >"$T/examples"   # the example, without the words after it (three spaces or more)
[ -s "$T/examples" ] || bad "no examples found"
while IFS= read -r ex; do
    (cd "$T/run" && eval "\"\$B\" $ex" >"$T/out" 2>&1)
    if [ $? -eq 0 ]; then ok; else bad "example failed: $ex: $(tail -1 "$T/out")"; fi
done <"$T/examples"
if [ -n "$(ls -A "$T/run")" ]; then bad "the examples left files: $(ls "$T/run")"; fi

echo "help pages: $count checks, $fails failed"
[ "$fails" -eq 0 ]
