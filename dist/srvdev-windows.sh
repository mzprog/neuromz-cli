#!/bin/sh
# srvdev-windows.sh SERVERDIR CLI OUTDIR (DESIGN C46; used by dist/test-package-windows.sh): start the package's
# SERVERDIR/neuromz-server.exe on a random port (--port 0: never 6769) with isolated state, ask it `show device`
# through an isolated client.conf in OUTDIR (127.0.0.1 and that port only), stop it.
set -u
SD=$1; N=$2; D=$3
rm -rf "$D"; mkdir -p "$D"
tr=$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')
printf 'trainer train %s\n' "$tr" >"$D/tokens.conf"
"$SD/neuromz-server.exe" --port 0 --port-file "$D/port" --models-dir "$D/models" --datasets-dir "$D/datasets" \
    --tokens-file "$D/tokens.conf" --log-file "$D/server.log" \
    --set "auth.accounts_file=$D/accounts.json" --set "jobs.dir=$D/jobs" --set "logging.audit_file=$D/audit.log" \
    >"$D/server.out" 2>&1 &
pid=$!
i=0
while [ $i -lt 200 ] && [ ! -s "$D/port" ]; do sleep 0.1; i=$((i + 1)); done
[ -s "$D/port" ] || { echo "no port"; cat "$D/server.out"; kill $pid; exit 1; }
port=$(tr -d '\r\n' <"$D/port")
printf 'default = t\n\n[t]\nhost = 127.0.0.1\nport = %s\ntoken = %s\n' "$port" "$tr" >"$D/client.conf"
export NEUROMZ_CLIENT_CONFIG="$(cygpath -w "$D/client.conf")"
echo "test server on 127.0.0.1:$port"
"$N" show device 2>&1 | tr -d '\r'
kill $pid 2>/dev/null
wait $pid 2>/dev/null
grep -i "cuda\|gpu" "$D/server.log" | head -5
