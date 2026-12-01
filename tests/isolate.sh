# isolate.sh — sourced by every script that runs the neuromz program (the
# smoke test, the golden probe, the example benchmarks; DESIGN C40). The
# user's client.conf may name a real server as its default profile, so such
# a script must never read it:
#
#   nmz_isolate DIR PROGRAM   NEUROMZ_CLIENT_CONFIG := DIR/no-client.conf
#                             (absent: local mode) and B := a guard in DIR
#                             that runs PROGRAM only after nmz_guard passes
#   nmz_guard DIR [ARGS...]   0 when NEUROMZ_CLIENT_CONFIG is a file inside
#                             DIR, every host in it (and a --host in ARGS)
#                             is this machine (127.0.0.1, localhost, ::1) on
#                             a port in NMZ_TEST_PORTS (the script's own test
#                             servers), and nothing else; else a message on
#                             standard error, DIR/.isolation-refused, and 1
#   nmz_refused DIR           0 when the guard refused something in DIR
#
# A script that starts a test server adds its port to NMZ_TEST_PORTS
# (exported) before any profile names it. The guard refuses an empty port,
# so a server that did not start can never send a check to the default port.
# The functions run in subshells: they set no variable of the script.

nmz_guard_fail() (  # DIR MESSAGE
    echo "refusing to run neuromz: $2" >&2
    : >"$1/.isolation-refused"
    return 1
)

nmz_port_ok() (  # PORT: one of NMZ_TEST_PORTS, never 6769
    # 6769 is the protocol's port, a real server's: a test server always takes a random one (--port 0, an
    # ephemeral port, never 6769), and where the production server runs on this machine (the Windows GPU
    # server), 127.0.0.1:6769 is production; so it is refused even when NMZ_TEST_PORTS names it by mistake
    [ "$1" != 6769 ] || return 1
    case " ${NMZ_TEST_PORTS:-} " in
    *" $1 "*) [ -n "$1" ] ;;
    *) return 1 ;;
    esac
)

nmz_host_ok() (  # HOST[:PORT] [PORT]: this machine, on a test port
    hp=$1
    case $hp in
    \[::1\]:*) h=::1 p=${hp#\[::1\]:} ;;
    \[::1\]) h=::1 p=${2:-} ;;
    ::1) h=::1 p=${2:-} ;;
    *:*) h=${hp%%:*} p=${hp#*:} ;;
    *) h=$hp p=${2:-} ;;
    esac
    case $h in 127.0.0.1 | localhost | ::1) ;; *) return 1 ;; esac
    nmz_port_ok "$p"
)

# every profile of a client.conf that names a host which is not this test's own: one line each. A function of
# its own: bash 3.2 (macOS's sh) misreads a case pattern's ")" inside "$( )"
nmz_profiles_bad() (
    c=$1
    awk '
    function flush() { if (host != "") print host, port; host = ""; port = "" }
    /^[ \t]*\[/ { flush(); next }
    { sub(/\r$/, "") }
    /^[ \t]*host[ \t]*=/ { v = $0; sub(/^[^=]*=[ \t]*/, "", v); sub(/[ \t]+(#.*)?$/, "", v); host = v
                   if (v ~ /^\[/) { if (v ~ /\]:[0-9]+$/) { p = v; sub(/.*\]:/, "", p); port = p } }
                   else if (v ~ /:/) { p = v; sub(/^[^:]*:/, "", p); port = p } next }
    /^[ \t]*port[ \t]*=/ { v = $0; sub(/^[^=]*=[ \t]*/, "", v); sub(/[ \t]+(#.*)?$/, "", v); if (port == "") port = v; next }
    END { flush() }' "$c" | while read -r h p; do
        hh=$h
        case $hh in \[*\]:*) hh=${hh%:*} ;; \[*\]) ;; *:*) hh=${hh%%:*} ;; esac
        hh=$(printf '%s' "$hh" | tr -d '[]')
        nmz_host_ok "$hh" "$p" || echo "$h (port '${p}')"
    done
)

nmz_guard() (  # DIR [ARGS...]
    d=$1
    shift
    c=${NEUROMZ_CLIENT_CONFIG:-}
    [ -n "$c" ] || { nmz_guard_fail "$d" "NEUROMZ_CLIENT_CONFIG is not set (the user's client.conf would be read)"; return 1; }
    case $c in
    "$d"/*) ;;
    *) nmz_guard_fail "$d" "NEUROMZ_CLIENT_CONFIG ($c) is not inside the test's directory $d"; return 1 ;;
    esac
    case $c in
    *..*) nmz_guard_fail "$d" "NEUROMZ_CLIENT_CONFIG ($c) climbs out with .."; return 1 ;;
    esac
    if [ -f "$c" ]; then
        # every profile with a host: HOST PORT (PORT empty when neither host:port nor port = gives one)
        bad=$(nmz_profiles_bad "$c")
        [ -z "$bad" ] || { nmz_guard_fail "$d" "$c names a server that is not this test's own: $bad (test ports: ${NMZ_TEST_PORTS:-none})"; return 1; }
    fi
    while [ $# -gt 0 ]; do
        if [ "$1" = --host ]; then
            nmz_host_ok "${2:-}" || { nmz_guard_fail "$d" "--host ${2:-} is not this test's own server (test ports: ${NMZ_TEST_PORTS:-none})"; return 1; }
        fi
        shift
    done
    return 0
)

nmz_refused() { [ -e "$1/.isolation-refused" ]; }

nmz_isolate() { # DIR PROGRAM
    NMZ_ISOLATE_SH=${NMZ_ISOLATE_SH:-}
    [ -n "$NMZ_ISOLATE_SH" ] || { echo "nmz_isolate: set NMZ_ISOLATE_SH to this file's path before sourcing it" >&2; return 1; }
    NEUROMZ_CLIENT_CONFIG="$1/no-client.conf"
    export NEUROMZ_CLIENT_CONFIG NMZ_TEST_PORTS
    NMZ_TEST_PORTS=${NMZ_TEST_PORTS:-}
    case $2 in
    /* | [A-Za-z]:/*) nmz_prog=$2 ;;
    *) nmz_prog="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")" ;;
    esac
    cat >"$1/neuromz-guarded" <<EOF
#!/bin/sh
. "$NMZ_ISOLATE_SH"
nmz_guard "$1" "\$@" || exit 97
exec "$nmz_prog" "\$@"
EOF
    chmod +x "$1/neuromz-guarded"
    B="$1/neuromz-guarded"
    nmz_guard "$1"
}
