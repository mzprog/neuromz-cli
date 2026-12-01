#!/bin/sh
# isolation_test.sh — the guard of tests/isolate.sh stops every mistake that
# would let a test reach a real server (DESIGN C40). A fake program stands in
# for neuromz: it only leaves a mark, so a guard that let it run is seen, and
# no real program ever starts here.
#   sh tests/isolation_test.sh
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_iso_test.XXXXXX") || exit 1
trap 'rm -rf "$T"' EXIT
if command -v cygpath >/dev/null 2>&1; then T=$(cygpath -m "$T"); fi
unset NEUROMZ_CLIENT_CONFIG NMZ_TEST_PORTS
MARK="$T/ran"
printf '#!/bin/sh\n: >"%s"\n' "$MARK" >"$T/fake-neuromz"
chmod +x "$T/fake-neuromz"
fails=0
count=0
ok() { count=$((count + 1)); echo "ok   $1"; }
bad() { count=$((count + 1)); fails=$((fails + 1)); echo "FAIL $1"; }

# expect RC PATTERN RAN(0|1) DESCRIPTION CMD...: exit status, a pattern in the output, whether the fake ran
expect() {
    want=$1; pat=$2; ran=$3; what=$4; shift 4
    rm -f "$MARK"
    "$@" >"$T/out" 2>&1
    rc=$?
    did=0
    [ -e "$MARK" ] && did=1
    if [ "$rc" -eq "$want" ] && [ "$did" -eq "$ran" ] && { [ -z "$pat" ] || grep -q -- "$pat" "$T/out"; }; then
        ok "$what"
    else
        bad "$what (rc=$rc want $want, program ran: $did want $ran)"
        head -5 "$T/out"
    fi
}

# --- the smoke test and the golden probe refuse to start without their own client.conf
expect 2 "refusing to start" 0 "cli_smoke without NEUROMZ_CLIENT_CONFIG refuses to start" \
    env NMZ_SMOKE_SELFTEST=unisolated sh "$here/cli_smoke.sh" "$T/fake-neuromz"
expect 2 "refusing to start" 0 "cli_smoke with the user's client.conf refuses to start" \
    env NMZ_SMOKE_SELFTEST=outside sh "$here/cli_smoke.sh" "$T/fake-neuromz"
expect 2 "refusing to start" 0 "golden_probe without NEUROMZ_CLIENT_CONFIG refuses to start" \
    env NMZ_PROBE_SELFTEST=unisolated sh "$here/golden_probe.sh" "$T/fake-neuromz" "$T/probe"

# --- the guard itself, around the fake program
NMZ_ISOLATE_SH="$here/isolate.sh"
. "$NMZ_ISOLATE_SH"
D="$T/iso"
mkdir -p "$D"
NMZ_TEST_PORTS="41234"
nmz_isolate "$D" "$T/fake-neuromz" >/dev/null 2>&1
expect 0 "" 1 "local mode (no client.conf in the test's directory) runs" "$B" --version
rm -f "$D/.isolation-refused"

conf() { printf '%b' "$1" >"$D/no-client.conf"; }
refuse() { # PATTERN DESCRIPTION CMD...: refused, the program never ran
    pat=$1; what=$2; shift 2
    expect 97 "$pat" 0 "$what" "$@"
    if nmz_refused "$D"; then ok "  ... and the refusal is marked for the script"; else bad "  ... no refusal mark"; fi
    rm -f "$D/.isolation-refused"
}
conf 'default = gpu\n[gpu]\nhost = 192.168.100.26\nport = 6769\ntoken = x\n'
refuse "not this test's own" "a profile naming a LAN server is refused" "$B" show device
conf '[srv]\nhost = 127.0.0.1\n'
refuse "not this test's own" "this machine without a port (the default, 6769) is refused" "$B" --profile srv show device
conf '[srv]\nhost = 127.0.0.1:\n'
refuse "not this test's own" "an empty port (a server that never wrote it) is refused" "$B" --profile srv show device
conf '[srv]\nhost = 127.0.0.1:6769\n'
refuse "not this test's own" "this machine on a port that is not the test's is refused" "$B" --profile srv show device
# 6769 even when NMZ_TEST_PORTS names it by mistake: on the Windows GPU server 127.0.0.1:6769 is production
refuse "not this test's own" "127.0.0.1:6769 is refused even in NMZ_TEST_PORTS" \
    env NMZ_TEST_PORTS="41234 6769" "$B" --profile srv show device
conf ''
refuse "--host" "--host 127.0.0.1:6769 is refused even in NMZ_TEST_PORTS" \
    env NMZ_TEST_PORTS="41234 6769" "$B" --host 127.0.0.1:6769 show device
conf '[a]\nhost = 127.0.0.1:41234\n[b]\nhost = example.org:41234\n'
refuse "example.org" "one bad profile among good ones is refused" "$B" --profile a show device
conf '[srv]\nhost = 127.0.0.1:41234\ntoken = t\n[ip6]\nhost = [::1]:41234\n[loc]\nhost = localhost\nport = 41234\n'
expect 0 "" 1 "the test's own server (127.0.0.1, [::1], localhost with port =) runs" "$B" --profile srv show device
conf ''
refuse "--host" "--host naming another machine is refused" "$B" --host 10.1.2.3:41234 show device
refuse "--host" "--host on this machine without a port is refused" "$B" --host 127.0.0.1 show device
expect 0 "" 1 "--host on the test's own port runs" "$B" --host 127.0.0.1:41234 show device
NEUROMZ_CLIENT_CONFIG="$T/elsewhere.conf"
refuse "not inside" "a client.conf outside the test's directory is refused" "$B" show device
NEUROMZ_CLIENT_CONFIG="$D/../elsewhere.conf"
refuse "climbs out" "a path that climbs out of the directory is refused" "$B" show device
unset NEUROMZ_CLIENT_CONFIG
refuse "not set" "no NEUROMZ_CLIENT_CONFIG at all is refused" "$B" show device

echo
echo "$count isolation checks, $fails failure(s)"
[ "$fails" -eq 0 ]
