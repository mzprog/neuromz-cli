#!/bin/sh
# srvdev-windows.sh SERVERDIR CLI OUTDIR (DESIGN C46; used by dist/test-package-windows.sh, and on Linux by
# tests/package_checks_test.sh): start the package's SERVERDIR/neuromz-server(.exe) on a random port (--port 0:
# never 6769) with isolated state and an empty server.conf of its own, ask it `show device` through an isolated
# client.conf in OUTDIR (127.0.0.1 and that port only), stop it. CLI may be the isolation guard's wrapper
# (tests/isolate.sh): the port is exported in NMZ_TEST_PORTS before the program runs.
# Exit 0 when the server started and the program reached it ("Device on server 127.0.0.1:PORT"); 1 otherwise.
set -u
SD=$1; N=$2; D=$3
srv=$SD/neuromz-server.exe
[ -f "$srv" ] || srv=$SD/neuromz-server
# C:/... on Windows (the form the isolation guard compares; the program takes it too)
w() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s' "$1"; fi; }
rm -rf "$D"; mkdir -p "$D"
tr=$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')
printf 'trainer train %s\n' "$tr" >"$D/tokens.conf"
: >"$D/server.conf"
"$srv" --config "$D/server.conf" --port 0 --port-file "$D/port" --models-dir "$D/models" --datasets-dir "$D/datasets" \
    --tokens-file "$D/tokens.conf" --log-file "$D/server.log" \
    --set "auth.accounts_file=$D/accounts.json" --set "jobs.dir=$D/jobs" --set "logging.audit_file=$D/audit.log" \
    >"$D/server.out" 2>&1 &
pid=$!
i=0
while [ $i -lt 200 ] && [ ! -s "$D/port" ]; do sleep 0.1; i=$((i + 1)); done
[ -s "$D/port" ] || { echo "srvdev: the server wrote no port"; cat "$D/server.out"; kill $pid 2>/dev/null; exit 1; }
port=$(tr -d '\r\n' <"$D/port")
case $port in "" | *[!0-9]* | 6769) echo "srvdev: bad port '$port'"; kill $pid 2>/dev/null; exit 1 ;; esac
printf 'default = t\n\n[t]\nhost = 127.0.0.1\nport = %s\ntoken = %s\n' "$port" "$tr" >"$D/client.conf"
NEUROMZ_CLIENT_CONFIG="$(w "$D/client.conf")"
NMZ_TEST_PORTS="$port"
export NEUROMZ_CLIENT_CONFIG NMZ_TEST_PORTS
echo "test server on 127.0.0.1:$port"
"$N" show device >"$D/device.out" 2>&1
tr -d '\r' <"$D/device.out"
kill $pid 2>/dev/null
wait $pid 2>/dev/null
grep -i "cuda\|gpu" "$D/server.log" | head -5
if tr -d '\r' <"$D/device.out" | grep -q "^Device on server 127\.0\.0\.1:$port "; then
    echo "srvdev: the program reached the test server"
else
    echo "srvdev: FAIL: the program did not reach the test server"; exit 1
fi
