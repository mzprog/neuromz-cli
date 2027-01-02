#!/bin/sh
# cli_smoke.sh — drive the neuromz CLI through normal use and abuse.
# Usage: sh tests/cli_smoke.sh path/to/neuromz
# Every command must exit with the expected status (0 ok, 1 handled error),
# never crash, and (under `--target sanitize`) never trigger ASan/UBSan.
B=${1:-./build/neuromz}
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_smoke.XXXXXX") || exit 1
umask 077 # the test's client.conf files hold tokens: private, as a user's should be
# (the test's servers stopped however it ends, also one left stopped by a check of Ctrl-C: kill -CONT first)
SRV_PID= USR_PID=
trap '[ -n "$SRV_PID" ] && kill -CONT "$SRV_PID" 2>/dev/null && kill "$SRV_PID" 2>/dev/null
[ -n "$USR_PID" ] && kill "$USR_PID" 2>/dev/null
rm -rf "$T"' EXIT
trap 'exit 143' TERM
trap 'exit 129' HUP
# Git for Windows' bash: a Windows program cannot open /tmp/...; C:/.../Temp
# works for both bash and the program (also inside script files)
if command -v cygpath >/dev/null 2>&1; then T=$(cygpath -m "$T"); fi
# local mode unless a check names a profile: the user's client.conf (its
# default profile may be a real server) is never read. Every run of the
# program goes through tests/isolate.sh's guard: NEUROMZ_CLIENT_CONFIG
# inside $T, every host in it this machine on a port of this test's own
# servers; else the script stops (status 2) before the program runs.
NMZ_ISOLATE_SH="$(cd "$(dirname "$0")" && pwd)/isolate.sh"
. "$NMZ_ISOLATE_SH"
NMZ_TEST_PORTS=1 # 127.0.0.1:1, where nothing listens: the "cannot connect" check
nmz_isolate "$T" "$B" >/dev/null 2>&1 || true
case ${NMZ_SMOKE_SELFTEST:-} in # tests/isolation_test.sh: the mistakes the guard must stop
unisolated) unset NEUROMZ_CLIENT_CONFIG ;;
outside) NEUROMZ_CLIENT_CONFIG="${HOME:-/home/user}/.config/neuromz/client.conf" ;;
esac
if ! nmz_guard "$T"; then
    echo "cli_smoke: refusing to start: the program would not be isolated from the user's client.conf"
    exit 2
fi
export ASAN_OPTIONS="${ASAN_OPTIONS:+$ASAN_OPTIONS:}exitcode=99"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:+$UBSAN_OPTIONS:}exitcode=99"
fails=0
count=0

check() { # check WANT_RC PATTERN-or-"" CMD...
    want=$1; pat=$2; shift 2
    count=$((count + 1))
    "$@" >"$T/out" 2>"$T/err"
    rc=$?
    if nmz_refused "$T"; then
        cat "$T/err"
        echo "cli_smoke: stopped: the isolation guard refused a run of the program (see above)"
        exit 2
    fi
    if [ "$rc" -ne "$want" ] || grep -q "Sanitizer\|runtime error" "$T/err" ||
        { [ -n "$pat" ] && ! grep -q -- "$pat" "$T/out" "$T/err"; }; then
        echo "FAIL (rc=$rc, want $want${pat:+, pattern '$pat'}): $*"
        head -20 "$T/out" "$T/err"
        fails=$((fails + 1))
    else
        echo "ok   $*"
    fi
}

# A path as the program names it in a message (its absolute form), as a grep pattern: the path itself on POSIX;
# on Windows (Git Bash) the Windows form, C:\dir\file, with the backslashes escaped
abs_pat() {
    if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1" | sed 's/\\/\\\\/g'; else printf '%s' "$1"; fi
}
# Git Bash's kill and timeout do not reach a native Windows program as a console Ctrl-C (the program runs to the
# end), so the Ctrl-C checks run where signals do; on Windows they are checked with a console's Ctrl-C (see
# tests/ctrl_c_windows.ps1)
if command -v cygpath >/dev/null 2>&1; then can_sigint=0; else can_sigint=1; fi
# sigint_after N CMD...: CMD, and one SIGINT to it alone after N seconds, as a terminal's Ctrl-C sends; CMD's exit
# status. What GNU timeout --foreground -s INT --preserve-status N does, in POSIX sh (macOS has no timeout). CMD reads
# the caller's input through fd 3: an asynchronous command's own input is /dev/null
sigint_after() {
    _sig_n=$1
    shift
    exec 3<&0
    "$@" <&3 3<&- &
    _sig_pid=$!
    exec 3<&-
    sleep "$_sig_n"
    kill -INT "$_sig_pid" 2>/dev/null
    wait "$_sig_pid"
}
# a home folder that does not exist, as the program receives it (Git Bash rewrites /x in a Windows program's
# environment to its own install folder; C:/x it leaves alone)
if command -v cygpath >/dev/null 2>&1; then nohome=C:/nonexistent-home; else nohome=/nonexistent-home; fi

check_not() { # check_not WANT_RC PATTERN CMD...: the output must NOT contain PATTERN
    want=$1; pat=$2; shift 2
    count=$((count + 1))
    "$@" >"$T/out" 2>"$T/err"
    rc=$?
    if nmz_refused "$T"; then
        cat "$T/err"
        echo "cli_smoke: stopped: the isolation guard refused a run of the program (see above)"
        exit 2
    fi
    if [ "$rc" -ne "$want" ] || grep -q "Sanitizer\|runtime error" "$T/err" || grep -q -- "$pat" "$T/out" "$T/err"; then
        echo "FAIL (rc=$rc, want $want, without '$pat'): $*"
        head -20 "$T/out" "$T/err"
        fails=$((fails + 1))
    else
        echo "ok   $* (without '$pat')"
    fi
}

stdin_check() { # stdin_check WANT_RC PATTERN INPUT-FILE
    want=$1; pat=$2; in=$3
    check "$want" "$pat" sh -c "\"$B\" < \"$in\""
}
quote_check() { # quote_check PATTERN LINE [OPTIONS]: LINE in the shell (started with OPTIONS, default -m the tiny GPT-2)
    printf '%s\n' "$2" >"$T/q"
    check 0 "$1" sh -c "\"$B\" ${3:--m '$T/tiny-l.nmz'} < '$T/q'"
}

# --- basics
check 0 "^Models$" "$B" --help   # the commands by group, one line each
# every command of `help` has its own help
for c in new load save import show set reinit clear preset train test predict pack trace step gradcheck compare generate chat embed collections search \
    status jobs datasets models batch project grant revoke user token quota retention settings release options version quit exit; do
    check 0 "^usage: \|Global options\|^  -m FILE" "$B" help "$c"
done
check 0 "^  train      train on data files$" "$B" help
check 0 "^usage: train DATA" "$B" help train
check 1 "no help for 'frob'" "$B" help frob
# a client.conf others can read gives its tokens away: a warning (POSIX modes, not under Windows)
if ! command -v cygpath >/dev/null 2>&1; then
    printf '[local]\nmode = local\n' >"$T/open.conf"
    chmod 644 "$T/open.conf"
    check 0 "can be read by other users of this computer (mode 0644)" env NEUROMZ_CLIENT_CONFIG="$T/open.conf" "$B" show device
    chmod 600 "$T/open.conf"
    check_not 0 "can be read by other users" env NEUROMZ_CLIENT_CONFIG="$T/open.conf" "$B" show device
fi
# 2.3.0: no fixed limits. client.conf's lines whole (a 5,000-byte comment and value: before, the rest of a line past
# 1,023 bytes was read as a line of its own); the numbers that were fixed are its keys, a wrong one refused
LONG5K=$(head -c 5000 /dev/zero | tr '\0' 'c')
printf '; %s\ndefault = here\n[here]\nmode = local\ncudnn_path = /x%s\npoll_ms = 250\nhistory = 300\n' "$LONG5K" "$LONG5K" >"$T/long.conf"
chmod 600 "$T/long.conf"
check 0 "^Device: " env NEUROMZ_CLIENT_CONFIG="$T/long.conf" "$B" show device
printf '[here]\nmode = local\n' >"$T/key.conf"
for kv in "checkpoint_minutes = 0" "transfer_retries = 10" "hashes_kept = 2000" "poll_ms = 1" "detach_wait_s = 0" "history = 0"; do
    printf '%s\n[here]\nmode = local\n' "$kv" >"$T/key.conf"
    chmod 600 "$T/key.conf"
    check 0 "^Device: " env NEUROMZ_CLIENT_CONFIG="$T/key.conf" "$B" show device
done
printf 'poll_ms = fast\n' >"$T/key.conf"
chmod 600 "$T/key.conf"
check 2 "^error: client.conf: poll_ms is a whole number of milliseconds, 1 or more, not 'fast'$" env NEUROMZ_CLIENT_CONFIG="$T/key.conf" "$B" show device
printf 'history = -1\n' >"$T/key.conf"
chmod 600 "$T/key.conf"
check 2 "^error: client.conf: history is a whole number of lines, 0 or more, not '-1'$" env NEUROMZ_CLIENT_CONFIG="$T/key.conf" "$B" show device
check 0 "^neuromz 2\.[0-9]*\.[0-9]*[^ ]*$" "$B" --version   # the version alone
check 0 "^neuromz-cli 2\.[0-9]*\.[0-9]*[^ ]* (build [^ ]* [0-9-]*; library 2\.[^ ]*, build [^;]*; protocol 1\.[^ ]*, build [^)]*)" "$B" --version --full   # the builds
check 0 "^neuromz-cli 2\." "$B" version --full
check 0 "trace (X1" "$B" help trace
for t in models datasets jobs batch project grant revoke user token quota retention settings release; do
    check_not 0 "No help for" "$B" help "$t" # every command has its help
done
check 1 "unknown command" "$B" frobnicate

# --- nothing loaded: every command fails cleanly
for c in predict train trace step save gradcheck set reinit; do
    check 1 "no model loaded" "$B" $c 1 2
done
check 1 "no model loaded" "$B" test data.csv
check 1 "no model loaded" "$B" show
check 1 "no model loaded" "$B" show filters
check 0 "no network" "$B" clear

# --- quick mode, training, prediction, persistence
check 0 "\[default\]" "$B" new --explain 2 4 1 --seed 1 -o "$T/xor.nmz"
check 0 "Converged" "$B" -m "$T/xor.nmz" train examples/xor.csv -o "$T/xor.nmz"
check 0 "examples/xor.csv: read and parsed (4 samples)" env NEUROMZ_TIMING=1 "$B" -m "$T/xor.nmz" train examples/xor.csv --epochs 1
# one of something is not "1 samples" (plurals everywhere)
printf '1,0,1\n' >"$T/one.csv"
check 0 "Tested on $T/one.csv: 1 sample (" "$B" -m "$T/xor.nmz" test "$T/one.csv"
check 0 "^predict -> $T/one-out.csv ([0-9.]* [KB]*)$" "$B" -m "$T/xor.nmz" predict --data "$T/one.csv" --out "$T/one-out.csv"   # one line
check 0 "Predicted 1 row of" "$B" --verbose -m "$T/xor.nmz" predict --data "$T/one.csv" --out "$T/one-out.csv"
check 1 "test takes a data file" "$B" -m "$T/xor.nmz" test 1 1   # numbers
check 1 "^hint: one sample is .predict 1 1.$" "$B" -m "$T/xor.nmz" test 1 1
check 1 "^hint: one sample is .predict 0.5 -2.$" "$B" test 0.5 -2
check 1 "1 number, the model takes 2" sh -c "printf '5\n' | '$B' -m '$T/xor.nmz' predict --rows -"
check_not 0 "timing:" "$B" -m "$T/xor.nmz" train examples/xor.csv --epochs 1
check 0 "output" "$B" -m "$T/xor.nmz" predict 1 0
check 0 "accuracy 100.0%" "$B" -m "$T/xor.nmz" test examples/xor.csv
check 0 "dense 2->4" "$B" -m "$T/xor.nmz" show weights
check 0 "WEIGHT UPDATE" "$B" -m "$T/xor.nmz" trace 1 1 --target 0
# --out FILE: one line here, the trace as one JSON object there
check 0 "^trace -> $T/t.json ([0-9.]* [KB]*)$" "$B" -m "$T/xor.nmz" trace 1 1 --target 0 --out "$T/t.json"
check_not 0 "WEIGHT UPDATE" "$B" -m "$T/xor.nmz" trace 1 1 --target 0 --out "$T/t.json"
check 0 "WEIGHT UPDATE" "$B" -m "$T/xor.nmz" trace 1 1 --target 0 --out "$T/t.json" --verbose
check 0 '^{"model": .*"input": \[1, 1\], "target": \[0\],$' head -1 "$T/t.json"
check 0 '^"backward": \[{"type": *"' cat "$T/t.json"
check_not 0 '"time_step":-1\|"detail":""\|"phase"' cat "$T/t.json"
# global options anywhere on the command line, `--` ends them, CMD --help
check 0 '^{"ok": true, "server": null, "model": {"file": ".*xor.nmz", "params": 17}, "steps": \[{"step": "load", "ok": true, "file": "[^"]*xor.nmz", "params": 17, "inputs": 2, "outputs": 1}, {"step": "predict", "ok": true, "outputs": \[' "$B" predict 1 1 -m "$T/xor.nmz" --json
check 0 "^usage: predict" "$B" -m "$T/xor.nmz" predict --help
check 1 "unknown command '--version'" "$B" -- --version
check 0 "TRACE for one sample" "$B" trace 1 1 --target 0 --full -m "$T/xor.nmz"
# a shell line with a command-line option: the shell's way instead; ~/ is the home folder
check 1 "^error: -m is for the command line$" sh -c "printf 'predict 1 1 -m x.nmz\n' | '$B'"
check 1 "^hint: in the shell use .load FILE.$" sh -c "printf -- '-m x.nmz\n' | '$B'"
check 1 "^hint: in the shell use .save FILE.$" sh -c "printf 'predict 1 1 -o x.nmz\n' | '$B'"
check 1 "^hint: start the shell with it" sh -c "printf 'show --profile x\n' | '$B'"
# (on Windows the expanded path has one kind of separator: C:\Users\me\x.nmz, not C:\Users\me/x.nmz)
check 0 "^Loaded $(abs_pat "$T/home-xor.nmz"): " sh -c "cp '$T/xor.nmz' '$T/home-xor.nmz' && printf 'load ~/home-xor.nmz\n' | HOME='$T' USERPROFILE='$T' '$B'"
check 1 "no file $(abs_pat "$nohome/x.nmz")" sh -c "printf 'load ~/x.nmz\n' | HOME=$nohome USERPROFILE=$nohome '$B'"
# every "no such file" names the absolute path that was looked up
check 1 "^error: no file $(abs_pat "$(pwd)/nope-rows.txt")$" "$B" -m "$T/xor.nmz" predict --rows nope-rows.txt
check 1 "^error: the list: no file $(abs_pat "$(pwd)/nope.lst")$" "$B" -m "$T/xor.nmz" train @nope.lst
check 1 "^error: load: no file $(abs_pat "$(pwd)/nope-model.nmz")$" "$B" -m nope-model.nmz show
# the shell's prompt in colour on a terminal, not with NO_COLOR (script(1) gives the program a terminal)
if command -v script >/dev/null 2>&1 && script -qec true /dev/null >/dev/null 2>&1; then
    check 0 "$(printf '\033')\[1;36mneuromz" sh -c "printf 'quit\n' | script -qec '$B' /dev/null"
    # NO_COLOR: no colour code (the line editor's cursor moves are not colours)
    check_not 0 "$(printf '\033')\[[0-9;]*m" sh -c "printf 'quit\n' | NO_COLOR=1 script -qec '$B' /dev/null"
    check_not 0 "$(printf '\033')" sh -c "printf 'quit\n' | '$B'"   # no terminal: no colour
else
    echo "     (no script(1) with -e: the prompt's colours are not checked)"
fi
check 0 "^step [0-9]* done in [0-9.]*s, loss [0-9.e-]* -> [0-9.e-]*$" "$B" -m "$T/xor.nmz" step 1 1 -t 0 --lr 0.1 --momentum 0   # one line
check 0 '"update_norm": ' "$B" --json -m "$T/xor.nmz" step 1 1 -t 0 --lr 0.1 --momentum 0
check 0 "^1$" sh -c "\"$B\" -m \"$T/xor.nmz\" step 1 1 -t 0 | wc -l | tr -d ' '"
check 0 "Weights updated" "$B" --verbose -m "$T/xor.nmz" step 1 1 -t 0 --lr 0.1 --momentum 0       # the trace: --verbose
check_not 0 "FORWARD" "$B" -m "$T/xor.nmz" step 1 1 -t 0
check 0 "PASS" "$B" -m "$T/xor.nmz" gradcheck 0.3 0.7 --target 1
# trace --out --no-weights leaves the parameters (and their gradients) out of the file
check 0 "^trace -> " "$B" -m "$T/xor.nmz" trace 1 1 -t 0 --out "$T/tw.json"
check 0 "^trace -> " "$B" -m "$T/xor.nmz" trace 1 1 -t 0 --out "$T/tnw.json" --no-weights
check_not 0 '"W":\|"dL/dW":\|"value":' cat "$T/tnw.json"
check 0 '"W":' cat "$T/tw.json"
check 0 '"z":' cat "$T/tnw.json"
check 0 "^Training: lr 0.25, epochs 10 (stored with the model" "$B" -m "$T/xor.nmz" set lr 0.25 epochs 10 -o "$T/xor.nmz"
check 0 "^  training     optimizer sgd, lr 0.25, schedule constant, batch 32, epochs 10, loss mse$" "$B" -m "$T/xor.nmz" show
check 0 "^               momentum      0.9$" "$B" -m "$T/xor.nmz" show --full
check 1 "'--lr' is not a setting: a setting is a word and its value, e.g. set lr VALUE" "$B" -m "$T/xor.nmz" set --lr 0.1
check 1 "lr needs a positive number" "$B" -m "$T/xor.nmz" set lr -1
check 1 "'speed' is not a training setting\|unknown setting 'speed'" "$B" -m "$T/xor.nmz" set speed 2
check 1 "set batch needs a value" "$B" -m "$T/xor.nmz" set batch
# a run's own options change that run only: the stored settings stay
check 0 "sgd lr 0.1" "$B" --verbose -m "$T/xor.nmz" train examples/xor.csv --lr 0.1 --epochs 2 -o "$T/xor_run.nmz"
check 0 "lr 0.25, schedule constant, batch 32, epochs 10" "$B" -m "$T/xor_run.nmz" show
check 0 "seed 9" "$B" -m "$T/xor.nmz" reinit 9
check 0 "--ascii" "$B" help options
check 0 "sum_i x_i\*W_ij" "$B" --ascii -m "$T/xor.nmz" trace 1 0 -t 1

# --- advanced mode and classification
check 0 "\[yours\]" "$B" new --explain 4 6:relu:he 5:leaky_relu=0.1 3:softmax --loss ce --seed 3 --lr 0.02 -o "$T/iris.nmz"
check 0 "accuracy" "$B" -m "$T/iris.nmz" train examples/iris_train.csv --epochs 300 --every 100 -o "$T/iris.nmz"
check 0 "confusion" "$B" -m "$T/iris.nmz" test examples/iris_test.csv
check 0 "predicted class" "$B" -m "$T/iris.nmz" predict 6.3 2.9 5.6 1.8
check 0 "softmax + cross-entropy" "$B" -m "$T/iris.nmz" trace 5.1 3.5 1.4 0.2 --target setosa
check 0 "2 hidden" sh -c "\"$B\" new 2 3 3 1 && echo 2 hidden"
check 0 "\[yours\]" "$B" new --explain 2 6 2:sigmoid --loss mse --seed 1 -o "$T/xa.nmz"
check 0 "Converged" "$B" -m "$T/xa.nmz" train examples/xor_and.csv

# --- regression is not classification, and a
# value you set is explained as yours
printf '0,0,0.1,0.9\n0,1,0.5,0.4\n1,0,0.6,0.3\n1,1,0.2,0.8\n0.5,0.5,0.3,0.3\n' >"$T/reg.csv"
check 0 "Saved" "$B" new 2 6 2:sigmoid --loss mse --seed 4 -o "$T/reg.nmz"
check 0 "Saved" "$B" -m "$T/reg.nmz" train "$T/reg.csv" --epochs 50 -o "$T/reg.nmz"
check 0 "accuracy n/a" "$B" -m "$T/reg.nmz" test "$T/reg.csv"
check_not 0 "confusion" "$B" -m "$T/reg.nmz" test "$T/reg.csv"
check 0 "outputs: " "$B" -m "$T/reg.nmz" show sample 2 --data "$T/reg.csv"
check 0 "targets: 0.5 0.4" "$B" -m "$T/reg.nmz" show sample 2 --data "$T/reg.csv"
check_not 0 "%" "$B" -m "$T/reg.nmz" show sample 2 --data "$T/reg.csv"
check 0 "prediction" "$B" -m "$T/xa.nmz" show sample 2 --data examples/xor_and.csv   # 0/1 targets: classes
check 0 "\[yours\]   mini-batches of 128 " "$B" new --explain 2 4 1 --batch 128
check 0 "\[yours\]   0 = no loss target" "$B" new --explain 2 4 1 --target-loss 0
check 0 "\[yours\]   stop when the average 1/2\*error^2 <= 0.2" "$B" new --explain 2 4 1 --target-loss 0.2
check 0 "\[yours\]   at most 7 passes" "$B" new --explain 2 4 1 --epochs 7

# --- studies: binary data, several files, columns,
# windows, batch predict, per-row tests, importance, --json, the shell
for k in 1 2 3; do
    awk -v s=$k 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = s + 7; print "a,b,y"; for (i = 0; i < 60; i++) { a = rnd(); b = rnd();
        printf "%.4f,%.4f,%.4f\n", a, b, 0.5 * a - 0.3 * b } }' >"$T/m$k.csv"
done
printf '%s/m1.csv\n# a comment\n%s/m2.csv\n' "$T" "$T" >"$T/months.txt"
check 0 "^pack -> $T/m1.nmzd (" "$B" pack "$T/m1.csv" --out "$T/m1.nmzd"   # one line
check 0 "60 rows x 3 columns" "$B" --verbose pack "$T/m2.csv"
check 0 "Saved" "$B" new 2 6 1 --seed 3 -o "$T/st.nmz"
check 0 "loss " "$B" -m "$T/st.nmz" test "$T/m1.nmzd"
"$B" -m "$T/st.nmz" test "$T/m1.csv" 2>&1 | grep "loss" >"$T/l_csv"
"$B" -m "$T/st.nmz" test "$T/m1.nmzd" 2>&1 | grep "loss" >"$T/l_bin"
check 0 "" cmp "$T/l_csv" "$T/l_bin"   # the same numbers from CSV and from .nmzd
# float64 columns: prices kept exact; windows from the float64 file equal the CSV's, a float32 file's do not
awk 'BEGIN { print "open,high,low,close,next"; for (i = 0; i < 80; i++) { o = 2650 + (i * 37 % 101) * 0.013 + i * 0.001;
    printf "%.3f,%.3f,%.3f,%.3f,%.3f\n", o, o + 0.123, o - 0.087, o + (i * 53 % 17 - 8) * 0.011, o + (i * 29 % 13 - 6) * 0.007 } }' >"$T/gold.csv"
check 0 "float64 columns (5; .nmzd version 2" "$B" --verbose pack "$T/gold.csv" --out "$T/gold64.nmzd" --f64-columns auto
check 0 '"version": 2' "$B" --json pack "$T/gold.csv" --out "$T/gold64b.nmzd" --f64-columns auto
check 0 "" cmp "$T/gold64.nmzd" "$T/gold64b.nmzd"
check_not 0 "float64" "$B" pack "$T/gold.csv" --out "$T/gold32.nmzd"
check 0 "float64 columns (2;" "$B" --verbose pack "$T/gold.csv" --out "$T/goldoc.nmzd" --f64-columns open,close
check 1 "no column named 'x'" "$B" pack "$T/gold.csv" --out "$T/goldx.nmzd" --f64-columns x
check 0 "Saved" "$B" new 6x4 8:tanh 1:linear --seed 2 -o "$T/gw.nmz"
for f in gold.csv gold64.nmzd gold32.nmzd; do
    "$B" -m "$T/gw.nmz" test "$T/$f" --inputs open..close --targets next --window 6 --window-scale minmax \
        --scale-targets same 2>&1 | grep "loss" >"$T/l_$f"
done
check 0 "loss" cat "$T/l_gold.csv"
check 0 "" cmp "$T/l_gold.csv" "$T/l_gold64.nmzd"   # the same windows, scaled from the exact prices
check 1 "" cmp -s "$T/l_gold.csv" "$T/l_gold32.nmzd" # float32 prices: other windows
check 0 "Training on 3 files: 180 samples" "$B" --verbose -m "$T/st.nmz" train "$T/m1.csv" "$T/m2.csv" "$T/m3.csv" --epochs 2
check 0 "in a new order every epoch" "$B" --verbose -m "$T/st.nmz" train "$T/m*.csv" --shuffle-files --seed 4 --epochs 2
check 0 "Training on 2 files" "$B" --verbose -m "$T/st.nmz" train @"$T/months.txt" --epochs 2 --val-file "$T/m3.csv" --patience 1
check 1 "no file matches" "$B" -m "$T/st.nmz" train "$T/nothing*.csv"
# a glob matches as POSIX glob(3) does on every system: *.csv is not x.csv1 (Windows' own wildcards take it), a
# name starting with '.' only for a pattern that does, [set] and ? as sets and one character
mkdir -p "$T/gl"
for f in m1.csv m2.csv m3.csv m1.csv1 .m4.csv; do cp "$T/m1.csv" "$T/gl/$f"; done
check 0 "Training on 3 files: 180 samples" "$B" --verbose -m "$T/st.nmz" train "$T/gl/*.csv" --epochs 1
check 0 "Training on 2 files: 120 samples" "$B" --verbose -m "$T/st.nmz" train "$T/gl/m[12].csv" --epochs 1
check 0 "Training on 3 files: 180 samples" "$B" --verbose -m "$T/st.nmz" train "$T/gl/m?.csv" --epochs 1
check 0 "Training on 4 files: 240 samples" "$B" --verbose -m "$T/st.nmz" train "$T/gl/*.csv*" --epochs 1
check 0 "rate steps 0.1 x2, 0.01" "$B" --verbose -m "$T/st.nmz" train "$T/m1.csv" --lr-steps 0.1x2,0.01 --epochs 3
check 1 "lr-steps" "$B" -m "$T/st.nmz" train "$T/m1.csv" --lr-steps 0.1,0.01x2
# (round 5d) a schedule of 80 steps (past the library's old 16), its line whole (it was cut at 600 bytes)
LRS=$(awk 'BEGIN { for (k = 0; k < 79; k++) printf "%.4fx1,", 0.1 - k * 0.001; printf "0.0123" }')
check 0 "rate steps 0.1 x1, 0.099 x1, .*, 0.022 x1, 0.0123" "$B" --verbose -m "$T/st.nmz" train "$T/m1.csv" --lr-steps "$LRS" --epochs 3
check 0 "^Trained 1 epoch: loss " "$B" -m "$T/st.nmz" train "$T/m1.csv" --inputs a,b --targets y --epochs 1
check 0 "Training on" "$B" -m "$T/st.nmz" train "$T/m1.csv" --inputs a,b --targets y --epochs 1 --verbose
check_not 0 "Training on\|epoch  *1 \|device" "$B" -m "$T/st.nmz" train "$T/m1.csv" --inputs a,b --targets y --epochs 2   # one line without a terminal
check 0 "^  epoch      2 " "$B" -m "$T/st.nmz" train "$T/m1.csv" --inputs a,b --targets y --epochs 2 --verbose
check 1 "no column named 'z'" "$B" -m "$T/st.nmz" train "$T/m1.csv" --inputs a,z --targets y
check 0 "^predict -> $T/p.csv (" "$B" -m "$T/st.nmz" predict --data "$T/m2.csv" --out "$T/p.csv" --limit 5
check 0 "" sh -c "[ \$(wc -l <'$T/p.csv') -eq 6 ] && head -1 '$T/p.csv' | grep -q '^out0$'"
check 0 "^out0" "$B" -m "$T/st.nmz" predict --data "$T/m2.csv" --limit 2
check 0 "^test -> $T/t.csv (" "$B" -m "$T/st.nmz" test "$T/m1.csv" --out "$T/t.csv"
check 0 "Input importance" "$B" -m "$T/st.nmz" show importance --data "$T/m1.csv" --repeats 2
check 0 "group" "$B" -m "$T/st.nmz" show importance --data "$T/m1.csv" --groups "both=a,b" --repeats 2
# the remaining gaps: overlapping groups from a file, seeds; weights in full; rows; a curriculum
printf 'first=a\n# both overlap first\nboth = a, b\n' >"$T/groups.txt"
check 0 "seeds of the repeats (one row order each, the same for every group): 7 8" "$B" -m "$T/st.nmz" show importance \
    --data "$T/m1.csv" --groups @"$T/groups.txt" --repeats 2 --seed 7
check 0 "both  *2  " "$B" -m "$T/st.nmz" show importance --data "$T/m1.csv" --groups @"$T/groups.txt" --repeats 2   # overlapping: both counted
check 1 "group 'none' has no inputs" "$B" -m "$T/st.nmz" show importance --data "$T/m1.csv" --groups "a=a;none="
check 0 '"seeds": \[7, 8\]' "$B" --json -m "$T/st.nmz" show importance --data "$T/m1.csv" --groups @"$T/groups.txt" --repeats 2 --seed 7
# the verdicts say what holds: a model of y = x, judged on rows where y = -x, does better with x
# shuffled in every repeat, so its whole interval is below 0 (it was called "no measurable effect")
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 9 + 7; print "x,y"; for (i = 0; i < 200; i++) { x = 2 * rnd() - 1; printf "%.4f,%.4f\n", x, x } }' >"$T/lin.csv"
awk -F, 'NR == 1 { print; next } { printf "%s,%.4f\n", $1, -$2 }' "$T/lin.csv" >"$T/inv.csv"
check 0 "Saved" "$B" new 1 1 --loss mse --seed 2 -o "$T/lin.nmz"
check 0 "Saved" "$B" -m "$T/lin.nmz" train "$T/lin.csv" --epochs 100 -o "$T/lin.nmz"
check 0 "below zero (shuffling it lowered the loss: the whole interval is under 0) in 1 group(s): x" \
    "$B" -m "$T/lin.nmz" show importance --data "$T/inv.csv" --repeats 3
check_not 0 "measurable" "$B" -m "$T/lin.nmz" show importance --data "$T/inv.csv" --repeats 3
check 0 '"verdict": "below_zero"' "$B" --json -m "$T/lin.nmz" show importance --data "$T/inv.csv" --repeats 3
check 0 '"no_effect": false' "$B" --json -m "$T/lin.nmz" show importance --data "$T/inv.csv" --repeats 3
check 0 "lowered the loss in its one repeat (no interval" "$B" -m "$T/lin.nmz" show importance --data "$T/inv.csv" --repeats 1
check 0 "Saved" "$B" new 2 20 1 --seed 3 -o "$T/wide.nmz"
check 0 "more columns: --full shows them" "$B" -m "$T/wide.nmz" show weights
check 0 "columns j=13..20 of 20" "$B" -m "$T/wide.nmz" show weights --full
check 0 "^weights -> $T/wts.csv (" "$B" -m "$T/wide.nmz" show weights --out "$T/wts.csv"
check 0 "" sh -c "[ \$(wc -l <'$T/wts.csv') -eq 82 ] && head -1 '$T/wts.csv' | grep -q '^layer,tensor,shape,index,value$'"
check 1 "for .show weights." "$B" -m "$T/wide.nmz" show --out "$T/x.csv"
check 1 "not a .csv file" "$B" -m "$T/wide.nmz" show weights --out "$T/x.txt"
printf '0.5 0.25\n0.1,0.9\n\n0.3 0.3\n' >"$T/rows.txt"
check 0 "" sh -c "[ \$('$B' -m '$T/st.nmz' predict --rows '$T/rows.txt' | grep -c '^output:') -eq 3 ]"
"$B" -m "$T/st.nmz" predict 0.1 0.9 | sed -n 1p >"$T/one.txt"   # through sed as the other side: Git Bash's sed drops the CR of CRLF lines
check 0 "" sh -c "'$B' -m '$T/st.nmz' predict --rows '$T/rows.txt' | sed -n 2p | cmp - '$T/one.txt'"   # as one predict
check 1 "rows.bad:1: expected 2 numbers" sh -c "printf '1 2 3\n' >'$T/rows.bad' && '$B' -m '$T/st.nmz' predict --rows '$T/rows.bad'"
check 0 "in this order for epoch 1, then in a new order every epoch" "$B" --verbose -m "$T/st.nmz" train "$T/m1.csv" "$T/m2.csv" \
    "$T/m3.csv" --shuffle-files-from 2 --seed 4 --epochs 2
check 1 "is for jobs on a neuromz-server" "$B" -m "$T/st.nmz" train "$T/m1.csv" --detach
check 1 "is a neuromz-server.s command" "$B" batch list
check 1 "^error: .release. is a neuromz-server.s command; this is local mode" "$B" release
check 1 "^error: .jobs cancel. is a neuromz-server.s command; this is local mode" "$B" jobs cancel j1 j2
check 1 "^error: .jobs retry. is a neuromz-server.s command; this is local mode" "$B" jobs retry j1 j2
check 1 "is a neuromz-server.s command" "$B" batch show b1 b2
check 0 "^usage: neuromz \[OPTIONS\]" "$B" options   # help lists it: a command too
check 0 "usage: jobs list" "$B" help jobs
check 0 "usage: batch create" "$B" help batch
# noise: the validation loss is best early; "Early stop" only when patience ends the run. The epochs
# themselves are not pinned: they move with the platform's rounding. rnd() is a Park-Miller generator, exact in
# every awk, so the data are the same everywhere (BSD awk's rand() is not GNU awk's or mawk's)
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 9 + 7; print "a,b,y"; for (i = 0; i < 80; i++) printf "%.4f,%.4f,%.4f\n", rnd(), rnd(), rnd() }' >"$T/noise.csv"
check 0 "^Trained 8 epochs (kept epoch [1-7]): loss [0-9.e-]*, val " "$B" -m "$T/st.nmz" train "$T/noise.csv" \
    --epochs 8 --patience 20 --val 0.3 --lr 1 --target-loss 0
check 0 "^Early stop after [0-9]* epochs (kept epoch [0-9]*): " "$B" -m "$T/st.nmz" train "$T/noise.csv" \
    --epochs 30 --patience 2 --val 0.3 --lr 2 --target-loss 0
check 0 '"steps": \[{"step": "load", "ok": true, [^}]*}, {"step": "train", "ok": true' "$B" --json -m "$T/st.nmz" train "$T/m1.csv" --epochs 1
check 0 '"history": \[{"epoch": 1' "$B" --json -m "$T/st.nmz" train "$T/m1.csv" --epochs 1
# collapse warnings, once each; several validation files; your presets
awk 'BEGIN { for (i = 0; i < 300; i++) { a = (i * 37 % 100) / 100; b = (i * 61 % 100) / 100; printf "%f,%f,%f\n", a, b, a * 3 + b } }' > "$T/c1.csv"
"$B" new 2 32:relu 32:relu 1 --seed 1 -o "$T/c1.nmz" >/dev/null 2>&1
check 0 "^warning: [0-9]* of 64 relu units output 0 for every sample" "$B" -m "$T/c1.nmz" train "$T/c1.csv" --epochs 20 --lr 5
"$B" new 2 32:relu 32:relu 1 --seed 1 -o "$T/c1.nmz" >/dev/null 2>&1
check 0 "^warning: the output is the same for every sample" "$B" -m "$T/c1.nmz" train "$T/c1.csv" --epochs 20 --lr 5
check_not 0 "^warning: .*relu units" "$B" -m "$T/st.nmz" train "$T/m1.csv" --epochs 2
cp "$T/m1.csv" "$T/vcopy.csv"
check 0 "^Trained 1 epoch.*val " "$B" -m "$T/st.nmz" train "$T/m1.csv" --val-file "$T/m1.csv" --val-file "$T/vcopy.csv" --epochs 1
# 2.3.0: a run of one epoch measures its loss as it trains (no pass after it), and says so; more epochs, or the pass
# forced (NMZ_EPOCH_PASS=1), as before
check 0 "^Trained 1 epoch.*: loss [^ ]* (during training), val " "$B" -m "$T/st.nmz" train "$T/m1.csv" --val-file "$T/vcopy.csv" --epochs 1
check 0 "on the training set, measured as it trained" "$B" --verbose -m "$T/st.nmz" train "$T/m1.csv" --epochs 1
check 0 '"measured_in_training": true' "$B" --json -m "$T/st.nmz" train "$T/m1.csv" --val-file "$T/vcopy.csv" --epochs 1
check_not 0 "during training\|measured_in_training" "$B" --json -m "$T/st.nmz" train "$T/m1.csv" --val-file "$T/vcopy.csv" --epochs 2
check_not 0 "during training" "$B" -m "$T/st.nmz" train "$T/m1.csv" --val-file "$T/vcopy.csv" --epochs 2
check_not 0 "during training" env NMZ_EPOCH_PASS=1 "$B" -m "$T/st.nmz" train "$T/m1.csv" --epochs 1
check 0 "^Saved preset tiny-sm (5 arguments)" "$B" preset save tiny-sm 2 8:relu 1 --loss mse
check 0 "^  tiny-sm  *2 8:relu 1 --loss mse" "$B" preset list
check 0 "^new --preset tiny-sm = 2 8:relu 1 --loss mse" "$B" preset show tiny-sm
check 0 "^Network: dense 2->8 relu, dense 8->1" "$B" new --preset tiny-sm --seed 3
check 0 "^Deleted preset tiny-sm" "$B" preset delete tiny-sm
check 1 "no preset named 'tiny-sm'" "$B" new --preset tiny-sm
# the shipped presets: copied into the folder the first time; deleted ones stay deleted; restore writes them again
check 0 "^  names-lstm  *an LSTM that invents names" "$B" preset list
check 0 "^names-lstm: an LSTM that invents names" "$B" preset show names-lstm
check 0 "^new --preset names-lstm = text 16 16:embed 64:lstm 53:out --vocab examples/names_en.txt --items" "$B" preset show names-lstm
check 0 "^  training     optimizer adam, lr 0.01, schedule constant, batch 32, epochs 40, loss cross_entropy$" "$B" preset show names-lstm
check 0 "^               clip          5$" "$B" preset show names-lstm --full
check 0 "^Deleted preset mnist-mlp" "$B" preset delete mnist-mlp
check 1 "no preset named 'mnist-mlp'" "$B" new --preset mnist-mlp
check_not 0 "mnist-mlp" "$B" preset list
check 0 "^Restored 6 shipped presets" "$B" preset restore
check 0 "^  mnist-mlp " "$B" preset list
# the folder follows the program: an unedited copy of an older shipped version is updated, an edited one kept
# (one line when the program ships another version), a deleted one stays deleted; the marker holds the hashes
PD="$(dirname "$NEUROMZ_CLIENT_CONFIG")/presets"
check 0 "^mnist-mlp [0-9a-f]\{64\}$" cat "$PD/.shipped"
printf '# an older version\n784\n10:softmax\n' >"$PD/mnist-mlp.preset"
OLDH=$(sha256sum "$PD/mnist-mlp.preset" | cut -d' ' -f1)
sed "s/^mnist-mlp .*/mnist-mlp $OLDH/" "$PD/.shipped" >"$PD/.shipped.new" && mv "$PD/.shipped.new" "$PD/.shipped"
check 0 "^Updated preset mnist-mlp to the program's version (you had not edited it)$" "$B" preset list
check 0 "^128:relu$" cat "$PD/mnist-mlp.preset"
check_not 0 "Updated preset" "$B" preset list                              # once
echo "# mine" >>"$PD/names-lstm.preset"                                   # edited: kept, nothing said (same version)
check_not 0 "note: preset names-lstm" "$B" preset show names-lstm
sed "s/^names-lstm .*/names-lstm $OLDH/" "$PD/.shipped" >"$PD/.shipped.new" && mv "$PD/.shipped.new" "$PD/.shipped"
check 0 "^note: preset names-lstm is your edited copy; the program ships another version" "$B" preset show names-lstm
check 0 "^# mine$" cat "$PD/names-lstm.preset"                            # kept
check 0 "^  names-lstm .*(edited; the program ships another version)$" "$B" preset list
check 0 '"newer_shipped": true' "$B" --json preset list
check 0 "^Restored 1 shipped preset in .*: names-lstm$" "$B" preset restore names-lstm
check_not 0 "^# mine$" cat "$PD/names-lstm.preset"
check 1 "'nope' is not a preset shipped with the program" "$B" preset restore nope
check 1 "not a preset name" "$B" preset save "a b" 2 1
# importance on a sample; stopped (Ctrl-C) it keeps the groups it finished
awk 'BEGIN { for (i = 0; i < 30000; i++) { a = (i * 37 % 1000) / 1000; b = (i * 61 % 1000) / 1000; c = (i * 17 % 1000) / 1000; printf "%f,%f,%f,%f\n", a, b, c, a * 2 + b } }' > "$T/imp.csv"
"$B" new 3 16:tanh 1 --seed 1 -o "$T/imp.nmz" >/dev/null 2>&1
check 0 "^Input importance on .*imp.csv: 200 samples" "$B" -m "$T/imp.nmz" show importance --data "$T/imp.csv" --sample 200 --repeats 2
check 0 '"targets_ci95"' "$B" --json -m "$T/imp.nmz" show importance --data "$T/imp.csv" --sample 200 --repeats 2
if [ "$can_sigint" = 1 ]; then
    G100=$(awk 'BEGIN { for (i = 1; i <= 100; i++) printf "%sg%d=%d", (i > 1 ? ";" : ""), i, (i - 1) % 3 }') # ~8 s, 80 ms a group
    check 0 "^Stopped (Ctrl-C) after [1-9][0-9]* of 100 group(s), each with all its repeats" \
        sigint_after 2 "$B" -m "$T/imp.nmz" show importance --data "$T/imp.csv" --groups "$G100" --repeats 20
    check 1 "error: show importance: stopped before a whole group" \
        sigint_after 1 "$B" -m "$T/imp.nmz" show importance --data "$T/imp.csv" --repeats 1000
    # training stopped (Ctrl-C): after the batch running, the model as it is saved to -o FILE, exit 0
    check 0 "^Stopped (Ctrl-C) after batch [0-9]* of [0-9]* in epoch [0-9]*: the model as it is saved to $T/int.nmz" \
        sigint_after 2 "$B" -m "$T/imp.nmz" train "$T/imp.csv" --epochs 100000 --device cpu -o "$T/int.nmz"
    check 0 "dense 3->16 " "$B" -m "$T/int.nmz" show   # it loads
    check 0 '"interrupted": true' \
        sigint_after 2 "$B" --json -m "$T/imp.nmz" train "$T/imp.csv" --epochs 100000 --device cpu
    # in the shell: the model stays in the session and the next command runs
    printf 'load %s/imp.nmz\ntrain %s/imp.csv --epochs 100000 --device cpu\nsave %s/int2.nmz\n' "$T" "$T" "$T" >"$T/int-shell"
    check 0 "^Stopped (Ctrl-C) after batch [0-9]* of [0-9]* in epoch [0-9]*: the model as it is, in this session" \
        sigint_after 2 "$B" <"$T/int-shell"
    check 0 "" test -s "$T/int2.nmz"
    # the stop comes after the batch running, not at the epoch's end: one long epoch (7,500 batches of 4 rows through
    # a wide net), one Ctrl-C soon after "training starts" (NEUROMZ_TIMING), the stop in the epoch's first half
    "$B" new 3 1024:tanh 1024:tanh 1 --seed 1 -o "$T/long.nmz" >/dev/null 2>&1
    check 0 "^Stopped (Ctrl-C) after batch [0-9]* of 7500 in epoch 1: " sh -c "NEUROMZ_TIMING=1 \"$B\" -m '$T/long.nmz' \
        train '$T/imp.csv' --batch 4 --epochs 1 --device cpu 2>'$T/long.err' & p=\$!; i=0
        while ! grep -q 'training starts' '$T/long.err' && [ \$i -lt 300 ]; do sleep 0.1; i=\$((i + 1)); done
        sleep 0.2; kill -INT \$p; wait \$p"
    cp "$T/out" "$T/long.out"
    check 0 "" awk '/^Stopped \(Ctrl-C\) after batch/ { early = $5 * 2 < $7 } END { exit !early }' "$T/long.out"
    # Ctrl-C twice during one long batch (a wide net, the whole set one batch): the second ends the program, nothing
    # saved; the first once "training starts" (NEUROMZ_TIMING) says the handler is in place. 4,000 rows through
    # 2,048 units: about a second's batch in 0.3 GiB (a batch's time grows with the width squared, its memory with the
    # width), so the test does not depend on how much memory the machine has free
    head -n 4000 "$T/imp.csv" >"$T/wide.csv"
    "$B" new 3 2048:tanh 2048:tanh 1 --seed 1 -o "$T/wide.nmz" >/dev/null 2>&1
    check 130 "" sh -c "NEUROMZ_TIMING=1 \"$B\" -m '$T/wide.nmz' train '$T/wide.csv' --batch 4000 --epochs 1000 --device cpu \
        -o '$T/wide2.nmz' 2>'$T/wide.err' & p=\$!; i=0
        while ! grep -q 'training starts' '$T/wide.err' && [ \$i -lt 1500 ]; do sleep 0.02; i=\$((i + 1)); done
        kill -INT \$p; sleep 0.1; kill -INT \$p; wait \$p"
    check 1 "" test -e "$T/wide2.nmz"
else
    echo "     (Windows: Ctrl-C during importance and training is not checked here: see tests/ctrl_c_windows.ps1)"
fi
check 0 '{"step": "predict", "ok": true, "outputs": \[' "$B" --json -m "$T/st.nmz" predict 0.5 0.25
check 0 '"ok": false' sh -c "\"$B\" --json -m '$T/st.nmz' train '$T/none.csv'; true"
printf 'new 2 3 1\nshow\n' >"$T/piped"
check_not 0 "^> new" sh -c "\"$B\" < '$T/piped'"   # a piped shell does not echo (the guide's promise)
check 0 "^> new" sh -c "\"$B\" --echo < '$T/piped'"
printf '\357\273\277new 2 3 1\nshow\n' >"$T/piped-bom"   # a UTF-8 BOM first (Windows PowerShell 5.1 writes one)
check 0 "^> new 2 3 1" sh -c "\"$B\" --echo < '$T/piped-bom'"
# new --name NAME: the model's file, NAME.nmz, written at once; a taken name is refused unless --overwrite
check 0 "^Saved to named-local.nmz" sh -c "cd '$T' && '$B' new 2 4 1 --name named-local"
check 0 "^Network .*named-local.nmz" "$B" -m "$T/named-local.nmz" show
check 1 "a model of that name exists here (named-local.nmz): --overwrite replaces it" sh -c "cd '$T' && '$B' new 2 4 1 --name named-local"
check 0 "^Saved to named-local.nmz" sh -c "cd '$T' && '$B' new 2 4 1 --name named-local --overwrite"
check 0 "^Saved to named-local.nmz" sh -c "cd '$T' && printf 'new 2 4 1 --name named-local --overwrite\nset lr 0.1\nsave\n' | '$B'"
check 1 "not a valid model name" "$B" new 2 4 1 --name "a/b"
check 0 "Saved" "$B" new 2 4 1 --normalize zscore -o "$T/nz.nmz"
check 0 "fitted on $T/m2.csv: 60 rows" "$B" -m "$T/nz.nmz" train "$T/m1.csv" --normalize-from "$T/m2.csv" --epochs 1
check 0 "Saved" "$B" new 2 4 1 --normalize zscore -o "$T/nz2.nmz"
check 0 "fitted on 60 rows only" "$B" -m "$T/nz2.nmz" train "$T/m1.csv" --epochs 1
check 0 "Saved" "$B" new 2 4 1 --normalize minmax -o "$T/nz3.nmz"
check 0 "^Trained 1 epoch" "$B" -m "$T/nz3.nmz" train "$T/m1.csv" --normalize-groups feature --epochs 1
# windows cut from a series, and numbers in sequence for a recurrent net
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 7 + 7; p = 100; print "sym,open,close,next"; for (i = 0; i < 120; i++) { s = i < 60 ? "A" : "B";
    o = p; p = p + rnd() - 0.5; printf "%s,%.4f,%.4f,%.4f\n", s, o, p, p + 0.1 } }' >"$T/ser.csv"
check 0 "Saved" "$B" new 6x2 6:lstm 6:last 1 -o "$T/w.nmz"
check 0 "block 6x8->6x8 *2 heads x 4" "$B" new 6x2 8:proj 8:heads=2 8:mean 4:relu 1:linear --explain
# a block's heads: one per 64 of width; heads=H alone, H of width/H; head_dim=K alone, width/K of K; both as written
check 0 "block Tx256->Tx256 *4 heads x 64 *\[default\] one head per 64 of the width" "$B" new text 64 256:embed 256 96:out --explain
check 0 "8 heads x 32 *\[yours\] *heads=8: width / heads = 32 numbers each" "$B" new text 64 256:embed 256:heads=8 96:out --explain
check 0 "8 heads x 32 *\[yours\] *head_dim=32: width / head_dim = 8 heads" "$B" new text 64 256:embed 256:head_dim=32 96:out --explain
check 0 "2 heads x 32 *\[yours\] *heads and head_dim as written: attention 64 wide" "$B" new text 64 256:embed 256:heads=2:head_dim=32 96:out --explain
check 1 "'256:head_dim=48': head_dim=48 does not divide the width 256" "$B" new text 64 256:embed 256:head_dim=48 96:out
check 1 "^       new 64x4 32:proj 32:heads=4 32:last 1$" "$B" new 64x4 proj:32 pos:learned:64 block last 1
check 1 "Transformer blocks need N:proj first" "$B" new 64x4 8 8:last 1
check 0 "windows of 6 rows x 2 features" "$B" --verbose -m "$T/w.nmz" train "$T/ser.csv" --window 6 --stride 2 --inputs open,close \
    --targets next --series sym --window-scale last --scale-ref close --scale-targets same --epochs 2
check 0 "Tested on" "$B" -m "$T/w.nmz" test "$T/ser.csv" --window 6 --inputs open,close --targets next --series sym \
    --window-scale last --scale-ref close --scale-targets same
check 1 "--window needs the columns" "$B" -m "$T/w.nmz" train "$T/ser.csv" --window 6
# one bar file, both splits: --window-rows marks the training windows, --val-window-rows the validation ones
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 9 + 7; p = 100; print "open,close,next,tr,va"; for (i = 0; i < 120; i++) { o = p; p = p + rnd() - 0.5;
    printf "%.4f,%.4f,%.4f,%d,%d\n", o, p, p + 0.1, (i < 80), (i >= 90) } }' >"$T/split.csv"
check 0 "Validating on $T/split.csv: 30 samples" "$B" --verbose -m "$T/w.nmz" train "$T/split.csv" --window 6 --inputs open,close \
    --targets next --window-rows tr --val-file "$T/split.csv" --val-window-rows va --epochs 1
check 1 "give it with --val-file" "$B" -m "$T/w.nmz" train "$T/split.csv" --window 6 --inputs open,close --targets next \
    --val-window-rows va --epochs 1
check 0 "windows of 6 rows x 2 features" "$B" --verbose -m "$T/w.nmz" train "$T/ser.csv" --window 6 --inputs open,close --targets next \
    --series sym --window-scale minmax:-1,1 --scale-columns close --scale-only open --scale-targets diff --epochs 1
check 1 "LO < HI" "$B" -m "$T/w.nmz" train "$T/ser.csv" --window 6 --inputs open,close --targets next --window-scale minmax:1,1
# 2.2: a window option without --window is an error naming it, in every command that reads data
for o in "--series sym" "--window-scale last" "--scale-columns close" "--scale-only open" "--window-rows tr" "--stride 2" \
    "--horizon 1" "--scale-ref close" "--scale-targets same" "--val-window-rows va"; do
    check 1 "^error: ${o%% *} needs --window N$" "$B" -m "$T/w.nmz" train "$T/ser.csv" --inputs open,close --targets next $o --epochs 1
done
for c in "test $T/ser.csv" "predict --data $T/ser.csv" "show sample 1 --data $T/ser.csv"; do
    check 1 "^error: --series needs --window N$" "$B" -m "$T/w.nmz" $c --inputs open,close --targets next --series sym
done
check 1 "both a scale column and a scale-only column" "$B" -m "$T/w.nmz" train "$T/ser.csv" --window 6 --inputs open,close \
    --targets next --window-scale minmax --scale-only close --epochs 1
check 0 "groups" sh -c "\"$B\" --json -m '$T/w.nmz' show importance --data '$T/ser.csv' --window 6 --inputs open,close --targets next --series sym --window-scale last --scale-ref close --scale-targets same --groups features --repeats 2"
# the losses and layers of this phase, through the program
check 0 "head 1" sh -c "\"$B\" new 2 6 3 --loss 'mse:0,bce:1,huber:2' -o '$T/h.nmz' && printf 'a,b,y,c,z\n1,0,0.5,1,0.2\n0,1,0.1,0,0.4\n1,1,0.9,1,0.1\n0,0,0.2,0,0.3\n' >'$T/h.csv' && \"$B\" -m '$T/h.nmz' train '$T/h.csv' --epochs 3 >/dev/null && \"$B\" -m '$T/h.nmz' test '$T/h.csv'"
check 0 "Saved" "$B" new 1x8x4 2:conv:k=3:relu:pad=same 2:pool:k=2x1 2:bn res\( 2:conv:k=3 \) 2:pool:k=2x2:avg 2 -o "$T/cv.nmz"

# --- image layers on a tiny generated dataset (1x4x4 images, 2 classes)
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 7 + 7; for (i = 0; i < 40; i++) { c = i % 2; s = "";
    for (p = 0; p < 16; p++) { x = int(rnd() * 60); if ((c == 0 && p % 4 == 1) || (c == 1 && int(p / 4) == 2)) x += 180;
        s = s x ","; } print s (c ? "bar" : "stripe"); } }' >"$T/img.csv"
check 0 "conv 1x4x4->2x4x4" "$B" new --explain 1x4x4 2:conv:k=3:relu:pad=same 2:pool:k=2 2:dropout:rate=0.2 2:softmax --normalize minmax \
    --optimizer adam --schedule cosine --seed 5 -o "$T/img.nmz"
check 0 "flatten 2x2x2->8" "$B" -m "$T/img.nmz" show
check 0 "accuracy" "$B" -m "$T/img.nmz" train "$T/img.csv" --limit 30 --epochs 20 -o "$T/img.nmz"
check 0 "Adam state stored" "$B" -m "$T/img.nmz" show
check 0 "input patch x" "$B" -m "$T/img.nmz" trace --sample 2 --data "$T/img.csv" --at 1,2,3
check 0 "Adam step" "$B" -m "$T/img.nmz" trace --sample 2 --data "$T/img.csv"
check 0 "winner" "$B" -m "$T/img.nmz" step --sample 1 --data "$T/img.csv" --full
check 0 "PASS" "$B" -m "$T/img.nmz" gradcheck --sample 3 --data "$T/img.csv"
check 0 "conv2d: 2 filters" "$B" -m "$T/img.nmz" show filters
check 0 "prediction" "$B" -m "$T/img.nmz" show sample 4 --data "$T/img.csv"
"$B" new 1x4x4 2:conv:k=3:relu:pad=same 2:pool:k=2 2:softmax --seed 1 -o "$T/img0.nmz" >/dev/null 2>&1
check 1 "normalization (zscore) is not fitted yet" "$B" -m "$T/img0.nmz" show sample 4 --data "$T/img.csv"   # an error, said so
check 0 "predicted class" "$B" -m "$T/img.nmz" predict --sample 4 --data "$T/img.csv"
check 0 "^Training: optimizer sgd, schedule step, step-size 2, gamma 0.5 " "$B" -m "$T/img.nmz" set optimizer sgd schedule step step-size 2 gamma 0.5
check 0 "Saved" "$B" -m "$T/img.nmz" save "$T/img2.nmz" --no-optimizer
check 0 "accuracy" "$B" -m "$T/img.nmz" test "$T/img.csv" --limit 10
# an image's squares: patches, Transformer blocks, the mean over the squares
check 0 "patches 1x4x4->4x4 .* the image cut into 4 squares of 2x2" "$B" new --explain 1x4x4 8:patch:k=2 8 2:softmax --seed 5 -o "$T/pt.nmz"
check 0 "^  \[layer 4\]  time_mean 4x8->8" "$B" -m "$T/pt.nmz" show
check 0 "accuracy" "$B" -m "$T/pt.nmz" train "$T/img.csv" --epochs 20 -o "$T/pt.nmz"
check 0 "Adam state stored" "$B" -m "$T/pt.nmz" show
check 0 "PASS" "$B" -m "$T/pt.nmz" gradcheck --sample 3 --data "$T/img.csv"
check 0 "predicted class" "$B" -m "$T/pt.nmz" predict --sample 4 --data "$T/img.csv"
check 0 "accuracy" "$B" -m "$T/pt.nmz" test "$T/img.csv"
# attention modes: a block's squares see every square (full), or the prefix's (here all of them)
check 0 "attention  *full  *\[yours\] *each position sees every position" "$B" new --explain 1x4x4 8:patch:k=2 8:attn=full 8:attn=prefix 2:softmax --seed 5 -o "$T/pf.nmz"
check 0 "attention  *prefix  *\[yours\] *the 4 squares (the prefix) see one another" "$B" -m "$T/pf.nmz" new --explain 1x4x4 8:patch:k=2 8:attn=prefix 2:softmax --seed 5
check 0 "block 8 attn=full (1 heads x 8" "$B" -m "$T/pf.nmz" show
check 0 "accuracy" "$B" -m "$T/pf.nmz" train "$T/img.csv" --epochs 20 -o "$T/pf.nmz"
check 0 "block 8 attn=prefix (1 heads x 8" "$B" -m "$T/pf.nmz" show
check 0 "PASS" "$B" -m "$T/pf.nmz" gradcheck --sample 3 --data "$T/img.csv"
check 0 "predicted class" "$B" -m "$T/pf.nmz" predict --sample 4 --data "$T/img.csv"
check 0 "accuracy" "$B" -m "$T/pf.nmz" test "$T/img.csv"
check 0 "attention" "$B" -m "$T/pf.nmz" trace --sample 2 --data "$T/img.csv"
check 0 "Saved" "$B" -m "$T/pf.nmz" save "$T/pf2.nmz"
check 0 "block 8 attn=full (1 heads x 8" "$B" -m "$T/pf2.nmz" show
check 0 "" sh -c "'$B' -m '$T/pf.nmz' predict --sample 4 --data '$T/img.csv' >'$T/pf-a' && '$B' -m '$T/pf2.nmz' predict --sample 4 --data '$T/img.csv' >'$T/pf-b' && cmp '$T/pf-a' '$T/pf-b'"
check 1 "attn is causal, full or prefix (e.g. 64:attn=full), in '8:attn=all'" "$B" new 1x4x4 8:patch:k=2 8:attn=all 2
check 0 "^text 16 -> embed 16 -> block 16 attn=full -> out 53" "$B" new text 16 16:embed 16:attn=full 53:out --vocab examples/names_en.txt --seed 1 -o "$T/tf-full.nmz"
check 1 "attn=full blocks: each position sees the later ones" "$B" -m "$T/tf-full.nmz" generate --count 2
check 1 "--sample: the model has attn=full blocks" "$B" -m "$T/tf-full.nmz" train examples/names_en.txt --epochs 1 --sample Ma
check 0 "^text 16 -> embed 16 -> block 16 attn=prefix -> out 53" "$B" new text 16 16:embed 16:attn=prefix 53:out --vocab examples/names_en.txt --seed 1 -o "$T/tf-pre.nmz"
check 0 "" sh -c "'$B' new text 16 16:embed 16 53:out --vocab examples/names_en.txt --seed 1 -o '$T/tf-cau.nmz' >/dev/null &&
    '$B' -m '$T/tf-pre.nmz' generate --seed 3 --count 2 --length 12 >'$T/tg-a' && '$B' -m '$T/tf-cau.nmz' generate --seed 3 --count 2 --length 12 >'$T/tg-b' && cmp '$T/tg-a' '$T/tg-b'"
# text about an image: join( image + text ), a CSV of PNG paths and texts, generate --image
JN="join( image 3x4x4 16:patch:k=2 + text 12 16:embed ) 16:attn=prefix 96:out"
check 0 "^join( image 3x4x4 + text 12 ) 16 -> block 16 attn=prefix -> out 96" "$B" new $JN --seed 5 --lr 0.01 -o "$T/jn.nmz"
check 0 "branch 1  *image  *\[yours\] *image 3x4x4" "$B" new --explain $JN --seed 5
check 0 "val accuracy 100.0%" "$B" -m "$T/jn.nmz" train tests/data/img/caps.csv --epochs 100 -o "$T/jn.nmz"
check 0 "accuracy 100.0%" "$B" -m "$T/jn.nmz" test tests/data/img/caps.csv
check 0 "^blue right$" "$B" -m "$T/jn.nmz" generate --image tests/data/img/blue-right.png --seed 1 --temperature 0.1
check 0 "^red left$" "$B" -m "$T/jn.nmz" generate --image tests/data/img/red-left.png "red" --seed 1 --temperature 0.1
check 0 "^TRACE of one image and its text" "$B" -m "$T/jn.nmz" trace --image tests/data/img/red-left.png --text "red"
check 0 "^TRACE of one image and its text" "$B" -m "$T/jn.nmz" trace --sample 2 --data tests/data/img/caps.csv
check 0 "Saved" "$B" -m "$T/jn.nmz" save "$T/jn2.nmz"
check 0 "^red right$" "$B" -m "$T/jn2.nmz" generate --image tests/data/img/red-right.png --seed 1 --temperature 0.1
check 1 "give one (generate --image FILE)" "$B" -m "$T/jn.nmz" generate "red"
check 1 "no file .*nope.png" "$B" -m "$T/jn.nmz" generate --image tests/data/img/nope.png
# images of other sizes (8x8, 2x2, 8x4, 4x8): refused, or with --resize fitted to the model's 4x4
check 1 "the image is 8x8 (width x height), the model reads 4x4 (--resize fits it)" "$B" -m "$T/jn.nmz" test tests/data/img/sizes/caps.csv
check 1 "the image is 8x8 (width x height), the model reads 4x4 (--resize fits it)" "$B" -m "$T/jn.nmz" generate --image tests/data/img/sizes/red-left-8x8.png
check 1 "row 1 .*the image is 8x8" "$B" -m "$T/jn.nmz" train tests/data/img/caps.csv --val-file tests/data/img/sizes/caps.csv --epochs 1
check 0 "accuracy  *[0-9.]*%" "$B" -m "$T/jn.nmz" test tests/data/img/sizes/caps.csv --resize
check 0 "^red left$" "$B" -m "$T/jn.nmz" generate --image tests/data/img/sizes/red-left-8x8.png --resize --seed 1 --temperature 0.1
check 0 "^red left$" "$B" -m "$T/jn.nmz" generate --resize --image tests/data/img/sizes/red-left-8x8.png "red" --seed 1 --temperature 0.1
check 0 "val accuracy" "$B" -m "$T/jn.nmz" train tests/data/img/caps.csv --val-file tests/data/img/sizes/caps.csv --resize --epochs 1 -o "$T/jn3.nmz"
check 0 "val accuracy" "$B" -m "$T/jn.nmz" train tests/data/img/sizes/caps.csv --val-file tests/data/img/caps.csv --resize --epochs 1 -o "$T/jn3.nmz"
check 1 "--resize is for the image of --image FILE" "$B" -m "$T/jn.nmz" generate "red" --resize
check 1 "--resize is for an image model's images" "$B" -m "$T/xor.nmz" test examples/xor.csv --resize
printf 'image,text\n%s/tests/data/img/red-left.png,red left\nnope.png,red\n' "$(pwd -W 2>/dev/null || pwd)" >"$T/jn-bad.csv" # Git Bash: C:/..., not /c/...
check 1 "row 2.*, image 'nope.png': no file " "$B" -m "$T/jn.nmz" test "$T/jn-bad.csv"
printf 'picture,text\nred-left.png,red left\n' >"$T/jn-col.csv"
check 1 "no column 'image' (its columns: picture, text)" "$B" -m "$T/jn.nmz" test "$T/jn-col.csv"
# an image out: res( ... ), C:out, the l1 loss, --noise, PSNR, generate --out (a CSV's image column; text ignored)
check 0 "^Network: res 3x4x4$" "$B" new 3x4x4 res\( 4:conv:k=3 3:conv:k=3 \) 3:out --seed 1 -o "$T/den.nmz"
check 0 "out  *image 3x4x4" "$B" new --explain 3x4x4 res\( 4:conv:k=3 3:conv:k=3 \) 3:out
check 0 "val PSNR  *[0-9.]* dB" "$B" --verbose -m "$T/den.nmz" train tests/data/img/caps.csv --val-file tests/data/img/caps.csv \
    --noise 25 --epochs 2 --seed 2 -o "$T/den.nmz"
check 0 "PSNR [0-9.]* dB (the noisy input: [0-9.]* dB)" "$B" -m "$T/den.nmz" test tests/data/img/caps.csv --noise 25 --seed 3
check 0 '"history": \[{"epoch": 1, [^}]*"psnr": [0-9.]*, "val_psnr": [0-9.]*, .*"val_accuracy": null, "psnr": [0-9.]*, "val_psnr": [0-9.]*, "best_epoch"' \
    "$B" --json -m "$T/den.nmz" train tests/data/img/caps.csv --val-file tests/data/img/caps.csv --noise 25 --epochs 1 --seed 2
check_not 0 '"psnr"' "$B" --json -m "$T/xor.nmz" train examples/xor.csv --epochs 1   # other models: no psnr
check 0 "^Wrote $T/den-out.png (3x4x4)$" "$B" -m "$T/den.nmz" generate --image tests/data/img/red-left.png --out "$T/den-out.png" --seed 4
check 0 "^Wrote" "$B" -m "$T/den.nmz" generate --image tests/data/img/sizes/red-left-8x8.png --resize --out "$T/den-8.png"
check 0 "^Wrote" "$B" -m "$T/den.nmz" generate --image "$T/den-out.png" --out "$T/den-again.png"   # its own PNG read back
check 0 "PSNR" "$B" -m "$T/den.nmz" train tests/data/img/sizes/caps.csv --resize --noise 10 --epochs 1
check 1 "trains on noisy copies of its images: give --noise N" "$B" -m "$T/den.nmz" train tests/data/img/caps.csv
check 1 "needs --noise N" "$B" -m "$T/den.nmz" test tests/data/img/caps.csv
check 1 "needs --image FILE and --out FILE.png" "$B" -m "$T/den.nmz" generate --image tests/data/img/red-left.png
check 1 "'--length': an image-output model's generate takes" "$B" -m "$T/den.nmz" generate --image tests/data/img/red-left.png --out "$T/x.png" --length 3
# (round 5d) any noise above 0, as the library takes (still clipped to 0..255): it was at most 255
check 0 "PSNR [0-9.]* dB (the noisy input: [0-9.]* dB)" "$B" -m "$T/den.nmz" test tests/data/img/caps.csv --noise 300 --seed 3
check 1 "--noise needs the noise's sigma" "$B" -m "$T/den.nmz" test tests/data/img/caps.csv --noise 0
check 1 "--noise is for an image-output model" "$B" -m "$T/img.nmz" test "$T/img.csv" --noise 25
# text to image: --diffusion, unpatch, the noise drawn for each row, test's mse, generate "TEXT" --out (DDIM)
check 0 "unpatch 3x4x4" "$B" new "join( text 12 8:embed + image 3x4x4 8:patch:k=2 )" 8:attn=full 3:unpatch:k=2 3:out --diffusion --seed 1 -o "$T/dif.nmz"
check 0 "diffusion  *1000 steps, cosine" "$B" new --explain "join( text 12 8:embed + image 3x4x4 8:patch:k=2 )" 8:attn=full 3:unpatch:k=2 3:out --diffusion
check 0 "Trained 2 epochs" "$B" -m "$T/dif.nmz" train tests/data/img/caps.csv --val-file tests/data/img/caps.csv --epochs 2 --seed 2 -o "$T/dif.nmz"
check 0 "mse [0-9.]* (the predicted noise, seed 3)" "$B" -m "$T/dif.nmz" test tests/data/img/caps.csv --seed 3
check 0 "^Wrote $T/dif.png (3x4x4, seed 1, 5 steps, guidance 3)$" "$B" -m "$T/dif.nmz" generate "red left" --out "$T/dif.png" --steps 5 --seed 1
check 0 "^Wrote $T/dif-2.png (3x4x4, seed 1, 5 steps, guidance 3)$" "$B" -m "$T/dif.nmz" generate "red left" --out "$T/dif-{n}.png" --steps 5 --seed 1 --count 2
check 0 "" cmp "$T/dif.png" "$T/dif-1.png"   # image 1 of 2 is the one image of the seed
check 0 "guidance 1)" "$B" -m "$T/dif.nmz" generate "" --out "$T/dif-g1.png" --steps 5 --guidance 1
# (round 5d) --guidance past the old 100 and --count past the old 1024: what the library takes, and memory
check 0 "guidance 500)" "$B" -m "$T/dif.nmz" generate "red left" --out "$T/dif-g500.png" --steps 2 --guidance 500
check 1 "^error: --guidance is a number, 0 or more (1: none), got '-1'$" "$B" -m "$T/dif.nmz" generate "red left" --out "$T/dif-g.png" --guidance -1
check 0 "^Wrote $T/many/dif-1030.png (3x4x4, seed 1, 2 steps, guidance 3)$" "$B" -m "$T/dif.nmz" generate "red left" --out "$T/many/dif-{n}.png" --steps 2 --seed 1 --count 1030
check 0 "diffusion  *1000 timesteps" "$B" -m "$T/dif.nmz" show
check 1 "put {n}" "$B" -m "$T/dif.nmz" generate "red left" --out "$T/dif.png" --count 2
check 1 "generate writes a PNG" "$B" -m "$T/dif.nmz" generate "red left"
check 1 "'--image': a diffusion model's generate takes" "$B" -m "$T/dif.nmz" generate "red left" --image tests/data/img/red-left.png --out "$T/x.png"
check 1 "longer than the model's text length of 12" "$B" -m "$T/dif.nmz" generate "a text far too long" --out "$T/x.png"
check 1 "draws its own noise" "$B" -m "$T/dif.nmz" train tests/data/img/caps.csv --noise 25 --epochs 1
check 1 "no trace of a text" "$B" -m "$T/dif.nmz" trace --sample 1 --data tests/data/img/caps.csv
check 1 "write D:attn=full" "$B" new "join( text 12 8:embed + image 3x4x4 8:patch:k=2 )" 8 3:unpatch:k=2 3:out --diffusion -o "$T/x.nmz"
check 1 "is a diffusion model: add --diffusion" "$B" new "join( text 12 8:embed + image 3x4x4 8:patch:k=2 )" 8:attn=full 3:unpatch:k=2 3:out
check 1 "unpatch lays out as many" "$B" new "join( text 12 8:embed + image 3x4x4 8:patch:k=2 )" 8:attn=full 3:unpatch:k=4 3:out --diffusion
check 1 "'3:out': the image reaching it has 4 channels (from 4:conv); write 4:out" "$B" new 3x4x4 4:conv:k=3 3:out
check 1 "--loss l1 is for an image output" "$B" new 2 4 1 --loss l1
check 1 "--loss: an image output trains with l1 or mse" "$B" new 3x4x4 res\( 4:conv:k=3 3:conv:k=3 \) 3:out --loss huber
check 0 "loss  *mse" "$B" new --explain 3x4x4 res\( 4:conv:k=3 3:conv:k=3 \) 3:out --loss mse
check 1 "res( ... ) is not closed" "$B" new 3x4x4 res\( 4:conv:k=3 3:out
check 1 "join: the branches end at different widths (image 16, text 8)" "$B" new "join(" image 3x4x4 16:patch:k=2 + text 12 8:embed ")" 8 96:out
check 1 "'8:patch:k=3': the image is 4x4, not a multiple of k=3" "$B" new 1x4x4 8:patch:k=3 8 2
check 1 "'8:patch:k=2:frob': patch takes k=K, pos=" "$B" new 1x4x4 8:patch:k=2:frob 8 2
check 0 "max epochs  *3  *\[yours\]" "$B" new --preset mnist-cnn --explain
check 0 "^Network: " "$B" new --preset mnist-mlp
check 1 "no preset named 'imagenet'" "$B" new --preset imagenet
check 1 "brings the input and the layers; add options only (got '2')" "$B" new --preset mnist-cnn 2 3
check 0 "max epochs  *1  *\[yours\]" "$B" new --preset mnist-cnn --epochs 1 --explain
check 1 "image input shape" "$B" new 16 2:conv:k=3 2
check 1 "must be a dense layer" "$B" new 1x4x4 2:conv:k=3
check 1 "conv needs its kernel size, e.g. 8:conv:k=3" "$B" new 1x4x4 2:conv 2
check 1 "pool needs its window size" "$B" new 1x4x4 1:pool 2
check 1 "dropout's rate must be in \[0, 1)" "$B" new 4 4:dropout:rate=1.0 2
check 1 "^error: 4:pool: the layer keeps the channels it receives, 2 (from 2:conv); write 2:pool$" "$B" new 1x4x4 2:conv:k=3 4:pool:k=2 2
check 1 "^       new 1x4x4 2:conv:k=3:pad=0:relu 2:pool:k=2 2:dropout:rate=0.2 2:softmax$" "$B" new 1x4x4 conv:2:3:relu pool:2 flatten dropout:0.2 dense:2:softmax
check 1 "^       new 4 4:bn res( 4:relu 4 ) 2$" "$B" new 4 bn "res(4:relu,4)" 2
check 1 "^       new 4 res( 4:relu 4 ) 2$" "$B" new 4 "4:res(4:relu,4)" 2
check 1 "larger than" "$B" new 1x4x4 2:conv:k=7:pad=0 2
check 0 "conv 1x4x4->2x4x4  *2x 7x7" "$B" new --explain 1x4x4 2:conv:k=7 2   # same: zeros around
check 0 "conv 1x4x4->2x2x2  *2x 3x3" "$B" new --explain 1x4x4 2:conv:k=3:pad=0 2
check 1 "pad=same needs" "$B" new 1x4x4 2:conv:k=2:pad=same 2
check 1 "--at needs" "$B" -m "$T/img.nmz" trace --sample 1 --data "$T/img.csv" --at 0,1
check 1 "out of range" "$B" -m "$T/img.nmz" trace --sample 99 --data "$T/img.csv"
check 1 "target data" env NEUROMZ_DATA="$T/none" "$B" -m "$T/img.nmz" test mnist
check 1 "scripts.get_mnist\.\(sh\|ps1\) (in the package)" env NEUROMZ_DATA="$T/none" "$B" -m "$T/img.nmz" test mnist   # the data script is named
check 1 "unknown optimizer" "$B" new 2 4 1 --optimizer rmsprop
check 1 "unknown normalization" "$B" new 2 4 1 --normalize max

# --- text models: character RNN, Arabic, generation, unrolled trace
check 0 "^text 16 -> embed 16 -> rnn 128 -> out 53   (26,501 parameters)$" "$B" new text 16 16:embed 128:rnn 53:out --vocab examples/names_en.txt --items --epochs 3 --length 20 --seed 42 -o "$T/n.nmz"
check 0 ", val [0-9]" "$B" -m "$T/n.nmz" train examples/names_en.txt --limit 300 -o "$T/n.nmz"
check 0 " 5\. " "$B" -m "$T/n.nmz" generate --count 5 --data examples/names_en.txt
"$B" -m "$T/n.nmz" generate --seed 7 --count 3 >"$T/g1" 2>&1
"$B" -m "$T/n.nmz" generate --seed 7 --count 3 >"$T/g2" 2>&1
check 0 "" cmp "$T/g1" "$T/g2"                     # same seed, same names
# (round 5d) client.conf's generate_attempts (50 an item, it was fixed): 100 one-letter names cannot all differ
printf 'generate_attempts = 2\n[here]\nmode = local\n' >"$T/att.conf"
chmod 600 "$T/att.conf"
check 0 "^(only [0-9]* distinct item(s) after 200 attempts)$" env NEUROMZ_CLIENT_CONFIG="$T/att.conf" "$B" -m "$T/n.nmz" generate --seed 7 --count 100 --length 1
check 0 "^(only [0-9]* distinct item(s) after 5000 attempts)$" "$B" -m "$T/n.nmz" generate --seed 7 --count 100 --length 1
printf 'generate_attempts = 0\n' >"$T/att.conf"
check 2 "^error: client.conf: generate_attempts is a whole number of tries an item, 1 or more, not '0'$" env NEUROMZ_CLIENT_CONFIG="$T/att.conf" "$B" -m "$T/n.nmz" generate --count 2
# (round 6b) a text holding the byte 0x00 (a vocabulary that has it): written whole, as \u0000 in --json and
# byte for byte by --out, one text or several
printf 'a\000b\na\000b\n' >"$T/nul.txt"
check 0 "" "$B" new text 8 8:embed 8 4:out --vocab "$T/nul.txt" --seed 1 -o "$T/nul.nmz"
check 0 '"text": "a[^"]*\\u0000' "$B" --json -m "$T/nul.nmz" generate a --length 12 --seed 1 --temperature 3
check 0 '"texts": \[{"seed": 1, "text": "[^"]*\\u0000.*"seed": 2, "text": "[^"]*\\u0000' "$B" --json -m "$T/nul.nmz" generate a --length 12 --count 2 --seed 1 --temperature 3
check 0 "(13 bytes)" "$B" -m "$T/nul.nmz" generate a --length 12 --seed 1 --temperature 3 --out "$T/nul-out.txt"
check 0 "^13$" sh -c "wc -c <'$T/nul-out.txt' | tr -d ' '" # (a and the 12 units: the bytes 0x00 among them)
# (round 6c) train --sample prints the sample whole, a byte 0x00 in it too (printf's %s ended it there)
i=0; while [ $i -lt 10 ]; do printf 'a\000b\nU:A:\n'; i=$((i + 1)); done >"$T/nul2.txt"
check 0 "" "$B" new text 64 8:embed 8 7:out --vocab "$T/nul2.txt" --seed 1 -o "$T/nul2.nmz"
"$B" -m "$T/nul2.nmz" train "$T/nul2.txt" --epochs 1 --sample a --sample-length 30 >"$T/smp" 2>&1
check 0 "" sh -c "tr '\\000' '@' <'$T/smp' | grep -q 'sample after epoch 1: a.*@.'"
# (round 6c) chat's history keeps the answers whole, a byte 0x00 in them too: the next turn's prompt holds the whole
# answer, so the session's cache gives more of it than the bytes before the 0x00 (the history was cut there)
check 0 "" "$B" -m "$T/nul2.nmz" set chat-user U: chat-agent A: -o "$T/nulc.nmz"
"$B" --json -m "$T/nulc.nmz" chat --say a --say b --length 10 --temperature 3 --seed 1 >"$T/chat0" 2>&1
command -v python3 >/dev/null 2>&1 && check 0 "" python3 -c '
import json, sys
t = json.load(open(sys.argv[1], encoding="utf-8"))["steps"][-1]["turns"]
a = t[0]["agent"]
assert "\x00" in a, t
assert t[1]["cached"] > len("U:a\nA:") + a.index("\x00") + 1, t' "$T/chat0"
# 2.3.0: more --stop texts than 16, and a model of 1,002 blocks named whole (it was "block 4 x63": 64 items at most)
check 0 "" "$B" -m "$T/n.nmz" generate --seed 7 --count 2 --stop a --stop b --stop c --stop d --stop e --stop f --stop g \
    --stop h --stop i --stop j --stop k --stop l --stop m --stop n --stop o --stop p --stop q --stop r
BLOCKS=$(i=0; while [ $i -lt 1002 ]; do printf '4 '; i=$((i + 1)); done)
# shellcheck disable=SC2086
check 0 "^text 4 -> embed 4 -> block 4 x1002 -> out 53   (244,777 parameters)$" "$B" new text 4 4:embed $BLOCKS 53:out --vocab examples/names_en.txt --items --seed 42 -o "$T/b1002.nmz"
check 0 "^  layers  *text 4 -> embed 4 -> block 4 x1002 -> out 53$" "$B" -m "$T/b1002.nmz" show
# 2.2: models grow: Transformer blocks that pass their input through: the same test loss and the same names; a
# new model with --as, in place without; a model without blocks, --add 0 and a taken --as refused
check 0 "^text 16 -> embed 16 -> block 16 -> block 16 -> out 53 " "$B" new text 16 16:embed 16 16 53:out --vocab examples/names_en.txt --items --seed 42 -o "$T/gr.nmz"
check 0 "^Trained" "$B" -m "$T/gr.nmz" train examples/names_en.txt --limit 300 --epochs 2 -o "$T/gr.nmz"
"$B" -m "$T/gr.nmz" test examples/names_en.txt --limit 300 2>&1 | grep -o "loss [0-9.e-]*" >"$T/gr-t1"
"$B" -m "$T/gr.nmz" generate --seed 7 --count 3 >"$T/gr-g1" 2>&1
check 0 "^Model $T/gr2.nmz: $T/gr.nmz with 2 blocks added$" "$B" -m "$T/gr.nmz" models grow --add 2 --as "$T/gr2.nmz" # the paths as given
cp "$T/out" "$T/gr.out"
check 0 "^text 16 -> embed 16 -> block 16 x4 -> out 53 " cat "$T/gr.out"
"$B" -m "$T/gr2.nmz" test examples/names_en.txt --limit 300 2>&1 | grep -o "loss [0-9.e-]*" >"$T/gr-t2"
"$B" -m "$T/gr2.nmz" generate --seed 7 --count 3 >"$T/gr-g2" 2>&1
check 0 "" cmp "$T/gr-t1" "$T/gr-t2"
check 0 "" cmp "$T/gr-g1" "$T/gr-g2"
check 0 "^  layers  *text 16 -> embed 16 -> block 16 -> block 16 -> out 53$" "$B" -m "$T/gr.nmz" show   # --as: the source as it was
check 0 "^Model $T/gr.nmz: 1 block added$" "$B" models grow "$T/gr.nmz" --add 1
cp "$T/out" "$T/gr.out"
check 0 "block 16 x3 " cat "$T/gr.out"
check 0 "^Trained" "$B" -m "$T/gr.nmz" train examples/names_en.txt --limit 300 --epochs 1
check 1 "^error: --add N: the blocks to add, 1 or more, not '0'$" "$B" -m "$T/gr.nmz" models grow --add 0
check 1 "exists$" "$B" -m "$T/gr.nmz" models grow --add 1 --as "$T/gr2.nmz"
check 1 "no Transformer blocks" "$B" -m "$T/n.nmz" models grow --add 1
# 2.2: without --seed a new seed each run (--verbose prints it, and --seed N repeats it)
"$B" -m "$T/n.nmz" generate --count 4 >"$T/g3" 2>&1
"$B" -m "$T/n.nmz" generate --count 4 >"$T/g4" 2>&1
check 1 "" cmp -s "$T/g3" "$T/g4"
"$B" --verbose -m "$T/n.nmz" generate --count 4 >"$T/g5" 2>&1
SEED=$(sed -n 's/^(seed \([0-9]*\))$/\1/p' "$T/g5")
"$B" -m "$T/n.nmz" generate --count 4 --seed "$SEED" >"$T/g6" 2>&1
check 0 "" sh -c "grep '^ *[0-9]\. ' '$T/g5' | tr -d '\r' >'$T/g5n' && tr -d '\r' <'$T/g6' | cmp - '$T/g5n'" # Git Bash's grep drops the CR
check 0 "Mar" "$B" -m "$T/n.nmz" generate Mar --count 2 --temperature 0.5 --top-k 3
# 2.2: train --sample TEXT: the model's continuation after each epoch; test --batch N; --accumulate N
check 0 "^  sample after epoch 2: Ma" "$B" -m "$T/n.nmz" train examples/names_en.txt --limit 300 --epochs 2 --sample Ma --sample-length 8
check 1 "goes with --sample" "$B" -m "$T/n.nmz" train examples/names_en.txt --epochs 1 --sample-length 8
check 1 "not a text model" "$B" -m "$T/xor.nmz" train examples/xor.csv --epochs 1 --sample x
check 0 "^Tested on examples/names_en.txt" "$B" -m "$T/n.nmz" test examples/names_en.txt --batch 3
"$B" -m "$T/n.nmz" test examples/names_en.txt >"$T/tb1" 2>&1
"$B" -m "$T/n.nmz" test examples/names_en.txt --batch 3 >"$T/tb2" 2>&1
check 0 "^same loss$" sh -c "[ \"\$(grep -o 'loss [0-9.e+-]*' \"$T/tb1\")\" = \"\$(grep -o 'loss [0-9.e+-]*' \"$T/tb2\")\" ] && echo same loss"
check 1 "--batch needs a positive number of rows (sequences) a pass, got '0'" "$B" -m "$T/n.nmz" test examples/names_en.txt --batch 0
# (round 5c: no 1000000 here; the memory check bounds a pass)
check 0 "^Tested on examples/xor.csv: 4 samples" "$B" -m "$T/xor.nmz" test examples/xor.csv --batch 2000000
check 0 "1001 permutation(s) each" "$B" -m "$T/xor.nmz" show importance --data examples/xor.csv --repeats 1001   # (it was 1..1000)
check 0 ", batch 2 x 2 = 4 an update" "$B" -m "$T/xor.nmz" train examples/xor.csv --epochs 2 --batch 2 --accumulate 2
check 0 "U+000A" "$B" -m "$T/n.nmz" show vocab
check 0 "perplexity" "$B" -m "$T/n.nmz" test examples/names_en.txt --limit 50
check 0 "UNROLLED" "$B" -m "$T/n.nmz" trace --text "Anna"
check 0 "VANISHING" "$B" -m "$T/n.nmz" trace --text "Christopher" --unit 3
check 0 "^step [0-9]* done in " "$B" -m "$T/n.nmz" step --sample 2 --data examples/names_en.txt
check 0 "PASS" "$B" -m "$T/n.nmz" gradcheck --text "Eve"
check 0 "^text 16 -> embed 16 -> rnn 128 -> out 37 " "$B" new text 16 16:embed 128:rnn 37:out --vocab examples/names_ar.txt --items --epochs 2 --length 20 --seed 42 -o "$T/ar.nmz"
check 0 ", val [0-9]" "$B" -m "$T/ar.nmz" train examples/names_ar.txt -o "$T/ar.nmz"
check 0 " 3\. " "$B" -m "$T/ar.nmz" generate --count 3
check 0 "م ح م" "$B" -m "$T/ar.nmz" trace --text "محمد"
check 0 "U+0645" "$B" --ascii -m "$T/ar.nmz" trace --text "محمد"
check 0 "rnn Tx4->Tx6" "$B" new --explain text 8 4:embed 6:rnn 53:out --vocab examples/names_en.txt --no-carry
check 1 "not in the model's vocabulary" "$B" -m "$T/ar.nmz" trace --text "abc"
check 1 "not in the model's vocabulary" "$B" -m "$T/ar.nmz" train examples/names_en.txt
check 1 "at least 2 characters" "$B" -m "$T/n.nmz" trace --text "A"
check 1 "^error: 53:out: the vocabulary has 96 characters (printable ASCII and newline, --vocab ascii); write 96:out$" "$B" new text 16 8:embed 8:rnn 53:out
check 1 "^error: a text model needs D:embed after its length, D the model.s width, e.g. new text 320 64:embed 64 64 96:out$" "$B" new text 16 8:rnn 96:out
check 1 "'rnn:8' is an older form of a sequence layer" "$B" new 4 rnn:8 3
check 1 "text model" "$B" -m "$T/xor.nmz" generate
# a text model written layer by layer: one line; every refusal says what to write
check 0 "^text 320 -> embed 64 -> block 64 -> block 64 -> out 96   (126,816 parameters)$" "$B" new text 320 64:embed 64 64 96:out --length 120 --end "_agent_done_" --seed 42 -o "$T/agent.nmz"
check 0 "generate     length 120, temperature 0.7 (default), end \"_agent_done_\"" "$B" -m "$T/agent.nmz" show
check 1 "^error: 32 (a Transformer block): the layer keeps the width it receives, 64 (from 64:embed); write 64$" "$B" new text 320 64:embed 32 96:out
check 1 "^error: a text model needs its maximum text length first" "$B" new text 64:embed 64 96:out
check 1 "^       new text 64 32:embed 64:lstm 96:out$" "$B" new text 64 embed:32 lstm:64 96:out
check 1 "^       new text 64 32:embed 32:dropout:rate=0.1 96:out$" "$B" new text 64 32:embed dropout:0.1 96:out
check 1 "^       new text 128 64:embed 64:heads=4 SIZE:out$" "$B" new text embed:64 pos:learned:128 block:heads=4 ln vocab:tied --data examples/names_en.txt
check 1 "^error: this is an older way of writing layers" "$B" new text 64 32:embed block:heads=4 96:out
check 1 "ends with its output layer" "$B" new text 64 32:embed 32
check 1 "^error: --data is not needed by new" "$B" new text 16 8:embed 8:rnn 53:out --data examples/names_en.txt
check 0 "^text 64 -> embed 32 -> lstm 128 -> block 128 -> out 96 " "$B" new text 64 32:embed 128:lstm 128:heads=4 96:out
check 0 "a table of its own: the width that reaches it (128)" "$B" new --explain text 64 32:embed 128:lstm 96:out
check 0 "seed  *[0-9]* *\[random\]" "$B" new --explain text 16 8:embed 8 96:out
printf 'ab\377cd\nabce\nabcf\n' >"$T/bad.txt"
check 0 "U+FFFD" sh -c "\"$B\" new text 2 2:embed 3:rnn 8:out --vocab \"$T/bad.txt\" -o \"$T/b.nmz\" && \"$B\" -m \"$T/b.nmz\" show vocab"

# --- gated layers: LSTM, GRU, stacks, gate views, compare
check 0 "^text 16 -> embed 16 -> lstm 64 -> out 53 " "$B" new --preset names-lstm --epochs 2 --length 20 --seed 42 -o "$T/nl.nmz"
check 0 ", val [0-9]" "$B" -m "$T/nl.nmz" train examples/names_en.txt --limit 200 -o "$T/nl.nmz"
check 0 "forget gate" "$B" -m "$T/nl.nmz" trace --text "Anna"
check 0 "FORGET GATE f of every cell" "$B" -m "$T/nl.nmz" trace --text "Christopher" --unit 2
check 0 "along the cell state" "$B" -m "$T/nl.nmz" trace --text "Christopher"
check 0 "PASS" "$B" -m "$T/nl.nmz" gradcheck --text "Eve"
check 0 "^step [0-9]* done in " "$B" -m "$T/nl.nmz" step --text "Bob"
check 0 "Weights updated" "$B" --verbose -m "$T/nl.nmz" step --text "Bob"
# one step is one backward pass (the trace's view of the last position is not counted)
"$B" new text 32 8:embed 8:heads=2 53:out --vocab examples/names_en.txt --no-items --seed 42 -o "$T/st.nmz" >/dev/null 2>&1
check 0 "^step 1 done in " "$B" -m "$T/st.nmz" step --text "Anna" -o "$T/st1.nmz"
check 0 "steps        1 backward" "$B" -m "$T/st1.nmz" show
check 0 "Weights updated (step 2)" "$B" --verbose -m "$T/st1.nmz" step --text "Anna" -o "$T/st2.nmz"
check 0 "steps        2 backward" "$B" -m "$T/st2.nmz" show
check 0 "^step -> .*step.json" "$B" -m "$T/st2.nmz" step --text "Anna" --out "$T/step.json"

# --- predictions as .nmzd; --f64-columns digits; missing cells; show sample of a .nmzd, no model
check 0 "^predict -> .*pd1.nmzd" "$B" -m "$T/xor.nmz" predict --data examples/xor.csv --out "$T/pd1.nmzd"
check 0 "^NMZD$" sh -c "head -c 5 '$T/pd1.nmzd' | tail -c 4"   # its magic (after a byte that is not text)
printf 'p,q,y\n2034.567,0.25,1\n2034.12345678,0.5,2\n2035.5,0.75,3\n' >"$T/d2.csv"
check 0 "p .*12 significant digits.*float64" "$B" --verbose pack "$T/d2.csv" --out "$T/d2.nmzd" --f64-columns digits
printf 'p,y\n2034.567,1\n2034.125,2\n' >"$T/d2b.csv"
check 0 "float32" "$B" --verbose pack "$T/d2b.csv" --out "$T/d2b.nmzd" --f64-columns digits
check 0 "^Sample 2 of .*d2.nmzd" "$B" show sample 2 --data "$T/d2.nmzd"
printf 'a,b,y\n1,,3\n2,nan,4\n3,1,5\n' >"$T/d3.csv"
"$B" new 2 4 1 -o "$T/d3.nmz" >/dev/null 2>&1
check 1 "2 missing value(s) (an empty or nan cell), the first in sample 1, input 2" "$B" -m "$T/d3.nmz" train "$T/d3.csv" --epochs 1
check 0 "^out0$" "$B" -m "$T/d3.nmz" predict --data "$T/d3.csv" --inputs a,b --out -

# --- predict without --targets reads the inputs only, whatever the other columns
printf 'a,b,c,d,e\n1,2,3,4,5\n2,3,4,5,6\n' >"$T/f4.csv"
"$B" new 2 4 1 -o "$T/f4.nmz" >/dev/null 2>&1
check 0 "^out0$" "$B" -m "$T/f4.nmz" predict --data "$T/f4.csv" --inputs a,b --out -
check 1 "3 target value" "$B" -m "$T/f4.nmz" test "$T/f4.csv" --inputs a,b   # test needs its targets

# --- class labels by name: each file numbers its labels as they first appear; the model keeps its order
cls_csv() { # cls_csv FILE "L1 L2 L3": 90 rows, the labels first in that order (cat 1,0; dog 0,1; eel and fox 0,0)
    awk -v order="$2" 'BEGIN { n = split(order, l, " "); print "x,y,label"
        for (i = 0; i < 90; i++) { c = l[i % n + 1]; xy = "0,0"; if (c == "cat") xy = "1,0"; if (c == "dog") xy = "0,1"
            printf "%s,%s\n", xy, c } }' >"$1"
}
cls_csv "$T/cls-a.csv" "cat dog eel"
cls_csv "$T/cls-b.csv" "eel dog cat"
cls_csv "$T/cls-c.csv" "dog cat"
cls_csv "$T/cls-f.csv" "fox dog cat"
"$B" new 2 8:relu 3:softmax --seed 1 -o "$T/cls.nmz" >/dev/null 2>&1
check 0 "Saved" "$B" -m "$T/cls.nmz" train "$T/cls-a.csv" --epochs 200 -o "$T/cls-t.nmz"
check 0 "accuracy 100.0%" "$B" -m "$T/cls-t.nmz" test "$T/cls-b.csv"     # another order: matched by name
check 0 "accuracy 100.0%" "$B" -m "$T/cls-t.nmz" test "$T/cls-c.csv"     # fewer classes
check 1 "class 'fox' is not one of the model's 3 classes" "$B" -m "$T/cls-t.nmz" test "$T/cls-f.csv"
check 1 "class 'fox' is not one of the model's 3 classes" "$B" -m "$T/cls-t.nmz" train "$T/cls-a.csv" --val-file "$T/cls-f.csv" --epochs 1
check 1 "its outputs have no room for another" "$B" -m "$T/cls-t.nmz" train "$T/cls-f.csv" --epochs 1
check 0 "^out0,out1,out2$\|^p_cat" "$B" -m "$T/cls-t.nmz" predict --data "$T/cls-f.csv" --inputs x,y --out -   # labels ignored
printf '%s\n%s\n' "$T/cls-c.csv" "$T/cls-b.csv" >"$T/cls-list.txt"
check 0 "Saved" "$B" -m "$T/cls.nmz" train @"$T/cls-list.txt" --epochs 100 -o "$T/cls-l.nmz"   # dog cat, then eel
check 0 "classes      1=dog 2=cat 3=eel" "$B" -m "$T/cls-l.nmz" show
check 0 "accuracy 100.0%" "$B" -m "$T/cls-l.nmz" test "$T/cls-a.csv"

# --- bce outputs: each one's accuracy, validation and test; their mean is the accuracy
"$B" new 2 4 2:linear --loss bce --seed 1 -o "$T/b2.nmz" >/dev/null 2>&1
printf 'a,b,y,z\n1,0,1,0\n0,1,0,1\n1,1,1,1\n0,0,0,0\n' >"$T/b2.csv"
check 0 "^  accuracy per output (p >= 0.5, validation): 1 [0-9.]*% 2 [0-9.]*%; their mean is the accuracy" \
    "$B" -m "$T/b2.nmz" train "$T/b2.csv" --val-file "$T/b2.csv" --epochs 2
check 0 "^  accuracy per output (p >= 0.5, .*b2.csv): 1 " "$B" -m "$T/b2.nmz" test "$T/b2.csv"
check 0 '"val_output_accuracy": \[' "$B" --json -m "$T/b2.nmz" train "$T/b2.csv" --val-file "$T/b2.csv" --epochs 2

# --- show sample of a window: raw, scaled, normalized
awk 'BEGIN { print "open,close,atr,y"; for (i = 0; i < 40; i++) printf "%d,%d,%d,%d\n", 100 + i % 7, 101 + i % 5, 1 + i % 3, i % 2 }' >"$T/sw.csv"
SW="--window 4 --inputs open,close,atr --window-scale minmax:-1,1 --scale-columns open,close --scale-only atr"
check 0 "^  raw (the file's rows):" "$B" show sample 2 --data "$T/sw.csv" $SW
check 0 "^  scaled (the window's scaling):" "$B" show sample 2 --data "$T/sw.csv" $SW
check 0 '"raw": \[101, 102, 2, ' "$B" --json show sample 2 --data "$T/sw.csv" $SW
"$B" new 4x3 8:lstm 8:last 1 --seed 1 -o "$T/sw.nmz" >/dev/null 2>&1
"$B" -m "$T/sw.nmz" set normalize zscore -o "$T/sw.nmz" >/dev/null 2>&1
"$B" -m "$T/sw.nmz" train "$T/sw.csv" $SW --targets y --epochs 1 -o "$T/sw.nmz" >/dev/null 2>&1
check 0 "^  normalized (the model's input normalization" "$B" -m "$T/sw.nmz" show sample 2 --data "$T/sw.csv" $SW
check 1 "are for .show sample N --data FILE." "$B" -m "$T/sw.nmz" show weights --window 4

# --- a fixed ASCII vocabulary; escapes in text options; generate --escape
check 0 "embedding 96 tokens" "$B" --verbose -m "$T/agent.nmz" show
"$B" new text 64 8:embed 8:heads=2 96:out --seed 42 -o "$T/asc.nmz" >/dev/null   # --vocab ascii is the default
printf 'hello\ncaf\303\251 au lait\n' >"$T/utf.txt"
check 1 "utf.txt, line 2, column 4: character '.*' (U+00E9) is not in the model's vocabulary" "$B" -m "$T/asc.nmz" train "$T/utf.txt" --epochs 1
check 1 "latin1" "$B" new text 8 8:embed 8:rnn 96:out --vocab latin1
printf 'User said:\nHello,\nAgent said:\n' >"$T/prime.txt"
"$B" -m "$T/asc.nmz" generate 'User said:\nHello,\nAgent said:\n' --length 20 --seed 3 >"$T/pe1" 2>&1
"$B" -m "$T/asc.nmz" generate --file "$T/prime.txt" --length 20 --seed 3 >"$T/pe2" 2>&1
check 0 "" cmp "$T/pe1" "$T/pe2"   # \n in the text is the file's newline
check 0 '^a\\\\b\\nc' "$B" -m "$T/asc.nmz" generate 'a\\b\nc' --length 5 --escape --seed 1   # one line, escaped
check 0 "^1$" sh -c "\"$B\" -m \"$T/asc.nmz\" generate 'a\\nb' --length 30 --escape | wc -l | tr -d ' '"
# the length, temperature and end stored with the model; generate's own options for one run
check 1 "^error: no output length: set length N, or generate ... --length N$" "$B" -m "$T/asc.nmz" generate "Hi"
check 1 "unknown option '--prime' for generate" "$B" -m "$T/asc.nmz" generate --prime "Hi" --length 5
check 1 "takes one text to continue" "$B" -m "$T/asc.nmz" generate Hi there --length 5
check 0 "^Generation: length 12, temperature 0.5, end \"x\"$" "$B" -m "$T/asc.nmz" set length 12 temperature 0.5 end x -o "$T/asc2.nmz"
"$B" -m "$T/asc2.nmz" generate "ab" --seed 4 --continuation >"$T/gs1" 2>&1
check 0 "" test "$(head -c 13 "$T/gs1" | tr -d '\r\n' | wc -c)" -le 12
check_not 0 "x" cat "$T/gs1"                                         # the end text is not printed
"$B" -m "$T/asc2.nmz" generate "ab" --seed 4 --continuation --length 12 --temperature 0.5 --end x >"$T/gs2" 2>&1
check 0 "" cmp "$T/gs1" "$T/gs2"                                    # the stored settings are generate's defaults
check 0 '"length": 12' "$B" --json -m "$T/asc2.nmz" show
check 0 "^Generation: length none (generate --length N, or set length N), temperature 0.7 (default), end none$" "$B" -m "$T/asc2.nmz" set length none temperature none end ""
check 1 "set length needs" "$B" -m "$T/asc2.nmz" set length -3
# (round 5d) set temperature takes any float above 0, as generate --temperature does: it was at most 1000
check 0 "^Generation: .*temperature 5000," "$B" -m "$T/asc2.nmz" set temperature 5000 -o "$T/asc3.nmz"
check 1 "set temperature needs a number > 0" "$B" -m "$T/asc2.nmz" set temperature 1e40
check 0 "^step 1 done in " "$B" -m "$T/asc.nmz" step --text 'two\nlines'
check_not 1 "^a" "$B" -m "$T/st.nmz" generate 'a\\b' --length 5   # a text the model refuses is not printed
# generate --out FILE: each result in its file, not on the screen ({n} with --count above 1; folders made);
# --run CMD after each, through this machine's shell ({out}, {n}); a failing CMD does not stop the next result
"$B" -m "$T/asc.nmz" generate "ab" --length 8 --seed 4 2>&1 | tr -d '\r' >"$T/go-screen"   # as the file: LF
check 0 "^Wrote $T/go/one.txt (10 bytes)$" "$B" -m "$T/asc.nmz" generate "ab" --length 8 --seed 4 --out "$T/go/one.txt"
check 0 "" sh -c "{ cat '$T/go/one.txt'; echo; } | cmp - '$T/go-screen'"   # the text the screen shows
check 0 "" sh -c "'$B' -m '$T/asc.nmz' generate ab --length 8 --seed 4 --continuation --out '$T/go/c.txt' >/dev/null && printf ab | cat - '$T/go/c.txt' | cmp - '$T/go/one.txt'"
check 0 "ran 3 .*t-3.txt" "$B" -m "$T/asc.nmz" generate "ab" --length 8 --count 3 --out "$T/go/t-{n}.txt" --run "echo ran {n} {out}"
check 0 "" test -f "$T/go/t-2.txt"
check 0 "^ran 1$" "$B" -m "$T/asc.nmz" generate "ab" --length 8 --run "echo ran {n}"   # without --out: the screen's text
check 1 "put {n} (the result's number, 1..N) in --out" "$B" -m "$T/asc.nmz" generate "ab" --length 8 --count 2 --out "$T/go/x.txt"
check 1 "{out} in --run is the file --out writes" "$B" -m "$T/asc.nmz" generate "ab" --length 8 --run "echo {out}"
check 1 "^error: --run for result 1 exited with code 3: exit 3$" "$B" -m "$T/asc.nmz" generate "ab" --length 8 --count 2 --out "$T/go/f-{n}.txt" --run "exit 3"
check 0 "" test -f "$T/go/f-2.txt"                                      # the next result went on
check 1 '"outputs": \[{"n": 1, "file": ".*f-1.txt", "run_exit": 3}' "$B" --json -m "$T/asc.nmz" generate "ab" --length 8 --count 2 --out "$T/go/f-{n}.txt" --run "exit 3"
# ! COMMAND in the shell: the system's shell, here; a non-zero exit code shown
check 0 "^hello from the shell$" sh -c "printf '! echo hello from the shell\n' | '$B'"
check 1 "^(exit code 3)$" sh -c "printf '! exit 3\n' | '$B'"
check 1 "is a line of the shell" "$B" '!' echo hi

# --- a text model trained on CSV rows and on items; the validation rows taken at random
{
    echo 'topic,input,output'
    i=0
    while [ $i -lt 30 ]; do
        echo "$i,\"User said:
hi $i
Agent said:
\",\"Hello, how can I help?_done_\""
        i=$((i + 1))
    done
} >"$T/chat.csv"
"$B" new text 64 16:embed 16:heads=2 35:out --vocab "$T/chat.csv" --seed 42 -o "$T/chat.nmz" >/dev/null 2>&1
check 0 "^30 rows: 27 train, 3 validate (taken at random" "$B" -m "$T/chat.nmz" train "$T/chat.csv" --epochs 1
check 0 "3 rows taken at random" "$B" --verbose -m "$T/chat.nmz" train "$T/chat.csv" --epochs 1
check 0 "only the output is counted" "$B" --verbose -m "$T/chat.nmz" train "$T/chat.csv" --epochs 1
check 0 "^30 rows, all of them train" "$B" -m "$T/chat.nmz" train "$T/chat.csv" --epochs 1 --val 0
check 0 '"val_random": true' "$B" --json -m "$T/chat.nmz" train "$T/chat.csv" --epochs 1
sed 's/^topic,input,output$/id,question,answer/' "$T/chat.csv" >"$T/chat2.csv"
check 1 "no column 'input' (its columns: id, question, answer)" "$B" -m "$T/chat.nmz" train "$T/chat2.csv" --epochs 1
check 0 "^30 rows: 27 train" "$B" -m "$T/chat.nmz" train "$T/chat2.csv" --inputs question --targets answer --epochs 1
"$B" new text 16 16:embed 16:heads=2 35:out --vocab "$T/chat.csv" --seed 42 -o "$T/chat16.nmz" >/dev/null 2>&1
check 1 "row 1 (line 2): input + output are 56 characters, longer than the model's context window of 16" "$B" -m "$T/chat16.nmz" train "$T/chat.csv" --epochs 1
check 1 "are for CSV and .nmzd files" "$B" -m "$T/chat.nmz" train examples/names_en.txt --inputs question --epochs 1
check 0 "^[0-9]* lines: [0-9]* train, [0-9]* validate (taken at random" "$B" -m "$T/nl.nmz" train examples/names_en.txt --epochs 1
check 0 "mean forget gate f per cell" "$B" -m "$T/nl.nmz" show gates --data examples/names_en.txt --chars 500
check 0 "longest memory" "$B" -m "$T/nl.nmz" show gates --text "AnnaMaria"
# a file with Windows line endings (CRLF) reads like the LF original
sed 's/$/\r/' examples/names_en.txt >"$T/names_crlf.txt"
check 0 "mean forget gate f per cell" "$B" -m "$T/nl.nmz" show gates --data "$T/names_crlf.txt" --chars 500
# the model remembers its training data
check 0 "of the training data" "$B" -m "$T/nl.nmz" show gates
check 0 " 3\. " "$B" -m "$T/nl.nmz" generate --count 3 --new-only
check 0 "the 8 largest" "$B" -m "$T/nl.nmz" trace --text "Anna"
check 0 "val accuracy" "$B" -m "$T/nl.nmz" train examples/names_en.txt --limit 100 --epochs 1
check 0 "" sh -c "\"$B\" --verbose -m \"$T/nl.nmz\" train examples/names_en.txt --limit 50 --epochs 1 | grep 'adam lr' | grep -v 'sgd lr'"
check 1 "give --data FILE" "$B" -m tests/data/v3_names_en.nmz generate --new-only --length 20   # a file of an older library
check 0 " 3\. " "$B" -m tests/data/v3_names_en.nmz generate --new-only --count 3 --data examples/names_en.txt --length 20
check 1 "no output length" "$B" -m tests/data/v3_names_en.nmz generate --count 3   # an old file stores none
check 0 " 4\. " "$B" -m "$T/nl.nmz" generate --count 4 --seed 3
check 0 "gru Tx8->Tx6" "$B" new --explain text 16 8:embed 6:gru 53:out --vocab examples/names_en.txt --epochs 2 --length 20 --seed 42 -o "$T/ng.nmz"
check 0 ", val [0-9]" "$B" -m "$T/ng.nmz" train examples/names_en.txt --limit 100 -o "$T/ng.nmz"
check 0 "UPDATE GATE z" "$B" -m "$T/ng.nmz" trace --text "Anna"
check 0 "GRADIENT SURVIVAL" "$B" compare "$T/n.nmz" "$T/nl.nmz" "$T/ng.nmz" --text "Maximilian"
check 0 "lstm c" "$B" compare "$T/nl.nmz" --data examples/names_en.txt --from 100 --chars 30 --full
check 0 "sigmoid(2.5) = 0.92" "$B" new --explain text 16 4:embed 6:lstm:forget_bias=2.5:xavier 6:dropout:rate=0.2 5:lstm 37:out --vocab examples/names_ar.txt --seed 42 -o "$T/st.nmz"
check 0 "layer 3 (lstm)" "$B" -m "$T/st.nmz" trace --text "سارة" --layer 2
check 0 "Validating on" "$B" --verbose -m "$T/st.nmz" train examples/names_ar.txt --epochs 1 --val-file examples/names_ar.txt
check 0 "orthogonal" "$B" new --explain text 16 4:embed 6:rnn:orthogonal 53:out --vocab examples/names_en.txt
check 0 "strip-marks" "$B" new --explain text 16 4:embed 4:lstm 37:out --vocab examples/names_ar.txt --strip-diacritics --length 20 --seed 42 -o "$T/sd.nmz"
check 0 "tashkeel" "$B" -m "$T/sd.nmz" show vocab
check 0 " 2\. " "$B" -m "$T/sd.nmz" generate "مُ" --count 2
check 1 "fewer recurrent layers" "$B" -m "$T/st.nmz" trace --text "سارة" --layer 3
check 1 "no gated layer" "$B" -m "$T/n.nmz" show gates --text "Anna"
check 1 "not in the vocabulary" "$B" compare "$T/nl.nmz" "$T/st.nmz" --text "Anna"
check 1 "usage: compare" "$B" compare
# (round 5d) compare takes any number of models (it took 6 at most, lettered A..F): 30, lettered A..Z, AA..AD
set --
for k in 1 2 3 4 5 6 7 8 9 10; do set -- "$@" "$T/n.nmz" "$T/nl.nmz" "$T/ng.nmz"; done
check 0 "^  AD  ng.nmz " "$B" compare "$@" --text "Maximilian"
cp "$T/out" "$T/compare30.out"
check 0 "^  Z  nl.nmz " cat "$T/compare30.out"
check 0 "^  AD gru h " cat "$T/compare30.out"
check 0 "^  AA: [0-9]* of " cat "$T/compare30.out"
check_not 0 "^  AE \|^  \[" cat "$T/compare30.out" # (no 31st model; no letter past Z as 'A' + 26)
check 0 "^  G  n.nmz " cat "$T/compare30.out"
set --
check 1 "embed takes pos=learned|sin and an init" "$B" new text 16 4:embed:orthogonal 53:out --vocab examples/names_en.txt
check 1 "forget_bias" "$B" new text 16 4:embed 4:lstm:forget_bias=x 53:out --vocab examples/names_en.txt
check 1 "^       new text 16 4:embed 4:gru 53:out$" "$B" new text 16 4:embed gru 53:out --vocab examples/names_en.txt
check 1 "text models only" "$B" new 2 4 1 --strip-diacritics
check 1 "cannot open\|cannot read" "$B" -m "$T/nl.nmz" train examples/names_en.txt --val-file "$T/missing.txt"

# --- Transformers: specs, trace, show attention/params, KV-cache generation, compare
NL='
'
check 0 "Transformer: context 16" "$B" new --explain text 16 8:embed 8:heads=2 8:heads=2:relu:dropout=0.1 53:out --vocab examples/names_en.txt --length 20 --seed 42 -o "$T/g.nmz"
check 0 "weight decay 0.05" "$B" --verbose -m "$T/g.nmz" train examples/names_en.txt --epochs 1 --weight-decay 0.05 --warmup 3 -o "$T/g.nmz"
check 0 "ATTENTION AT ONE POSITION" "$B" -m "$T/g.nmz" trace --text "${NL}Anna${NL}Bo"
check 0 "head 2 of 2" "$B" -m "$T/g.nmz" trace --text "Anna" --layer 2 --head 2 --pos 1 --full
check 0 "THE RESIDUAL STREAM" "$B" -m "$T/g.nmz" trace --text "Anna" --ascii
check 0 "AdamW" "$B" --verbose -m "$T/g.nmz" step --text "Anna" -o "$T/g2.nmz"
check 1 "context window is 16" "$B" -m "$T/g.nmz" trace --text "abcdefghijklmnopqrstuvwxyz"
check 1 "positions 0..2" "$B" -m "$T/g.nmz" trace --text "Anna" --pos 9
check 1 "fewer attention layers" "$B" -m "$T/g.nmz" trace --text "Anna" --layer 3
check 1 "head is 1-based" "$B" -m "$T/g.nmz" trace --text "Anna" --head 0
check 1 "Transformer models" "$B" -m "$T/nl.nmz" trace --text "Anna" --pos 1
check 0 "WHAT EACH HEAD ATTENDS TO" "$B" -m "$T/g.nmz" show attention --data examples/names_en.txt --chars 300
check 0 "layer 2, head 2" "$B" -m "$T/g.nmz" show attention --text "AnnaMariaBob" --layer 2 --head 2 --full
check 1 "has 2 heads" "$B" -m "$T/g.nmz" show attention --text "Anna" --head 3
check 1 "needs a Transformer" "$B" -m "$T/nl.nmz" show attention --text "Anna"
check 0 "feed-forward" "$B" -m "$T/g.nmz" show params
check 0 "reuses the embedding" "$B" -m "$T/g.nmz" show params --explain
check 0 "   3. " "$B" -m "$T/g.nmz" generate --count 3 --seed 2
check 0 "   3. " "$B" -m "$T/g.nmz" generate --count 3 --seed 2 --no-cache --context 8
check 1 "longer than the model" "$B" -m "$T/g.nmz" generate --context 99
check 0 "gpt x" "$B" compare "$T/nl.nmz" "$T/g.nmz" --data examples/names_en.txt --from 100 --chars 16
check 1 "sees at most 16" "$B" compare "$T/g.nmz" --data examples/names_en.txt --chars 40
check 0 "Transformer: context 8" "$B" new --explain text 8 8:embed:pos=sin 8:heads=2:ff=16:relu 37:out:untied --vocab examples/names_ar.txt --seed 42 -o "$T/ga8.nmz"
check 1 "names_ar.txt, line [0-9]*: 9 characters, longer than the model's context window of 8" "$B" -m "$T/ga8.nmz" train examples/names_ar.txt --epochs 1   # every name is a sequence
check 0 "Transformer: context 16" "$B" new --explain text 16 8:embed:pos=sin 8:heads=2:ff=16:relu 37:out:untied --vocab examples/names_ar.txt --seed 42 -o "$T/ga.nmz"
check 0 ", val [0-9]" "$B" -m "$T/ga.nmz" train examples/names_ar.txt --epochs 1 -o "$T/ga.nmz"
check 0 "ATTENTION HEATMAP" "$B" -m "$T/ga.nmz" trace --text "سارة"
check 0 "WHAT EACH HEAD" "$B" -m "$T/ga.nmz" show attention --data examples/names_ar.txt --chars 100 --ascii
check 0 "^text 32 -> embed 32 -> block 32 -> block 32 -> out 53 " "$B" new text 32 32:embed 32:heads=4:ff=96:dropout=0.1 32:heads=4:ff=96:dropout=0.1 53:out --vocab examples/names_en.txt --items --epochs 1 --seed 42 -o "$T/ngp.nmz"
# a Transformer's schedule follows each run: 5% of its updates, a tenth of its rate (--explain says what it does)
check 0 "^ *warmup  *5%$" "$B" -m "$T/ngp.nmz" show --full
check 0 "^ *min-lr  *10%$" "$B" -m "$T/ngp.nmz" show --full
check 0 "warm-up [0-9]* batches then cosine to 0.0003 (per batch)" "$B" -m "$T/ngp.nmz" train examples/names_en.txt --epochs 1 --lr 0.003 --explain
check 0 "(end rate: 10% of the run's rate 0.003)" "$B" -m "$T/ngp.nmz" train examples/names_en.txt --epochs 1 --lr 0.003 --explain
# values given for the run win over the shares
check 0 "warm-up 7 batches then cosine to 0.0002 " "$B" -m "$T/ngp.nmz" train examples/names_en.txt --epochs 1 --lr 0.003 --warmup 7 --min-lr 0.0002 --verbose
check 1 "carry does not apply" "$B" new text 8 8:embed 8 53:out --vocab examples/names_en.txt --carry
check 1 "'block' is an older form of a sequence layer" "$B" new 4 block 2
check 1 "heads needs a positive" "$B" new text 8 8:embed 8:heads=x 53:out --vocab examples/names_en.txt
check 1 "4 heads do not split the width 10" "$B" new text 8 10:embed 10:heads=4 53:out --vocab examples/names_en.txt
check 1 "pos=learned (a learned vector per position, the default) or pos=sin" "$B" new text 8 8:embed:pos=foo 8 53:out --vocab examples/names_en.txt
check 1 "longer than the model.s text length 8" "$B" new text 8 8:embed 8 53:out --vocab examples/names_en.txt --seq-len 20
check 1 "weight-decay needs" "$B" -m "$T/g.nmz" train examples/names_en.txt --weight-decay -1
check 1 "warmup needs" "$B" -m "$T/g.nmz" train examples/names_en.txt --warmup x
check 1 "not an option of a Transformer block" "$B" new text 8 8:embed 8:foo=1 53:out --vocab examples/names_en.txt

if [ -f data/alice.txt ]; then
    check 0 "^text 64 -> embed 32 -> rnn 128 -> out " "$B" new text 64 32:embed 128:rnn 75:out --vocab data/alice.txt --epochs 1 --seed 42 -o "$T/c.nmz"
    check 0 ", val [0-9]" "$B" -m "$T/c.nmz" train data/alice.txt --limit 60 -o "$T/c.nmz"
    check 0 "" "$B" -m "$T/c.nmz" generate "Alice" --length 40
    check 0 "seed 2" "$B" -m "$T/c.nmz" generate --length 20 --count 2 --seed 1
    check 0 "^text 64 -> embed 32 -> lstm 64 -> out " "$B" new text 64 32:embed 64:lstm 75:out --vocab data/alice.txt --epochs 1 --seed 42 -o "$T/cl.nmz"
    check 0 ", val [0-9]" "$B" -m "$T/cl.nmz" train data/alice.txt --limit 40 -o "$T/cl.nmz"
    check 0 "GRADIENT SURVIVAL" "$B" compare "$T/c.nmz" "$T/cl.nmz" --data data/alice.txt --from 1000
    check 0 "^text 128 -> embed 32 -> block 32 -> block 32 -> out " "$B" new --preset char-gpt --epochs 1 --seed 42 -o "$T/cg.nmz"
    check 0 ", val [0-9]" "$B" -m "$T/cg.nmz" train data/alice.txt --limit 40 -o "$T/cg.nmz"
    check 0 "gpt x" "$B" compare "$T/cl.nmz" "$T/cg.nmz" --data data/alice.txt --from 1000
    check 0 "" "$B" -m "$T/cg.nmz" generate "Alice" --length 300 --seed 4
else
    echo "skip the Alice checks (run: cmake --build build --target data-text)"
fi
if [ -f data/kalila.txt ]; then
    check 0 "^text 64 -> embed 32 -> lstm 96 -> lstm 96 -> out " "$B" new text 64 32:embed 96:lstm 96:dropout:rate=0.1 96:lstm 45:out --vocab data/kalila.txt --epochs 1 --strip-diacritics --seed 42 -o "$T/k.nmz"
    check 0 ", val [0-9]" "$B" -m "$T/k.nmz" train data/kalila.txt --limit 20 -o "$T/k.nmz"
    check 0 "" "$B" -m "$T/k.nmz" generate "قال" --length 30
    check 0 "^text 128 -> embed 64 -> block 64 x3 -> out " "$B" new --preset arabic-gpt --epochs 1 --seed 42 -o "$T/kg.nmz"
    check 0 ", val [0-9]" "$B" -m "$T/kg.nmz" train data/kalila.txt --limit 20 -o "$T/kg.nmz"
    check 0 "WHAT EACH HEAD" "$B" -m "$T/kg.nmz" show attention --data data/kalila.txt --chars 500
    check 0 "ATTENTION AT ONE POSITION" "$B" -m "$T/kg.nmz" trace --text "قال دمنة"
else
    echo "skip Arabic text checks (run: cmake --build build --target data-text)"
fi

# --- byte-level BPE models: generate in tokens, --stop/--end, chat; import
printf 'User: Hi there\nAssistant: Hello! How can I help you today?\n<|endoftext|>User: What is two plus two?\nAssistant: Two plus two is four.\n<|endoftext|>' >"$T/dlg1.txt"
for i in 1 2 3 4 5 6 7 8; do cat "$T/dlg1.txt"; done >"$T/dlg.txt"
check 0 "Transformer: context 64 tokens" "$B" new --explain text 64 16:embed 16:heads=2 300:out --vocab "$T/dlg.txt" --bpe 300 --seq-len 32 --seed 42 -o "$T/b.nmz"
check 1 "^error: 299:out: the tokenizer has 300 tokens; write 300:out$" "$B" new text 64 16:embed 16 299:out --vocab "$T/dlg.txt" --bpe 300
check 0 "tokenizer    byte-level BPE" "$B" -m "$T/b.nmz" show
# (round 6a) how the tokenizer cuts a text; the vocabulary's review before training: show vocab --full, vocab remove
check 0 "^b.nmz: [0-9]* tokens$\|: [0-9]* tokens$" "$B" -m "$T/b.nmz" tokenize "User: Hi there<|endoftext|>"
cp "$T/out" "$T/prev" # (the output above: a check writes $T/out anew)
check 0 "<|endoftext|>" cat "$T/prev"
check 0 '"count": [0-9]*, "unknown": 0, "units": "tokens", "tokens": \[{"id": ' "$B" --json -m "$T/b.nmz" tokenize Hi there
check 1 "^error: usage: tokenize TEXT" "$B" -m "$T/b.nmz" tokenize
check 0 "^The 3 most likely next tokens after \"User\":" "$B" -m "$T/b.nmz" predict User --top 3
check 1 "^error: --top takes" "$B" -m "$T/b.nmz" predict User --top 0
# (round 6b) generate TEXT --top N: a number a line from standard input; a wrong one asked again; 0 or the end ends it
printf '1\nx\n\n2\n0\n' >"$T/top_in"
check 0 "^The text (2 tokens chosen):$" "$B" -m "$T/b.nmz" generate User --top 3 <"$T/top_in"
cp "$T/out" "$T/prev"; cp "$T/err" "$T/prev_err"
check 0 "^     1\. .*%$" cat "$T/prev"
check 0 "^Next (1-3, or 0 to end): 1$" cat "$T/prev"
check 0 "^'x' is not one of the numbers: type 1 to 3 for the next token, or 0 to end$" cat "$T/prev_err"
check 0 "^The text (0 tokens chosen):$" "$B" -m "$T/b.nmz" generate User --top 2 </dev/null
check 0 '"chosen": \[{"choice": 1, "id": ' "$B" --json -m "$T/b.nmz" generate User --top 3 <"$T/top_in"
check 0 "^The text (1 character chosen):$" sh -c 'printf "2\n" | "$0" -m "$1" generate an --top 4' "$B" "$T/n.nmz"
check 1 "^error: --temperature does not apply with --top" "$B" -m "$T/b.nmz" generate User --top 3 --temperature 2 </dev/null
check 1 "^error: --count does not apply with --top" "$B" -m "$T/b.nmz" generate User --count 2 --top 3 </dev/null
check 1 "^error: --top takes any whole number of units" "$B" -m "$T/b.nmz" generate User --top -1 </dev/null
check 1 "^error: generate --top needs a text model" "$B" -m "$T/xor.nmz" generate --top 3 </dev/null
check 0 "^Vocabulary: 300 tokens (byte-level BPE" "$B" -m "$T/b.nmz" show vocab --full
cp "$T/out" "$T/prev" # (the output above: a check writes $T/out anew)
check 0 "^  \`vocab remove TOKEN...\` takes tokens out" cat "$T/prev"
check 0 '"editable": true' "$B" --json -m "$T/b.nmz" show vocab --full
TOK=$("$B" -m "$T/b.nmz" show vocab --full 2>/dev/null | awk '/ = [0-9]+ \+ [0-9]+$/ {print $2; exit}') # (a merged one)
check 0 "^Would remove from the vocabulary of " "$B" -m "$T/b.nmz" vocab remove "$TOK" --dry-run
check 1 "there is no terminal to ask on: nothing removed" "$B" -m "$T/b.nmz" vocab remove "$TOK" </dev/null
check 1 "with --json it cannot ask" "$B" --json -m "$T/b.nmz" vocab remove "$TOK"
check 0 "^The vocabulary has 300 tokens again" "$B" -m "$T/b.nmz" vocab remove "$TOK" --yes -o "$T/b-rm.nmz"
check_not 0 "Also no longer in the vocabulary" "$B" -m "$T/b.nmz" vocab remove "$TOK" --yes -o "$T/b-rm2.nmz"   # (only the listed ones go)
check_not 0 '"also_gone"' "$B" --json -m "$T/b.nmz" vocab remove "$TOK" --yes
check 0 "removed so far: " "$B" -m "$T/b-rm.nmz" show vocab --full
check 1 "is one of the 256 byte tokens" "$B" -m "$T/b.nmz" vocab remove a --yes   # (the library's sentence, as written)
check 1 "has no token 'nosuch'" "$B" -m "$T/b.nmz" vocab remove nosuch --yes
# (round 6c) the network explorer's views: the stages, a slice of a stage's weights, the values of a text's pass
check 0 "^The network in 5 stages, a neuron for each position of the text" "$B" -m "$T/n.nmz" show stages
check 0 "^      2  layer 2 · rnn  *128  1  *16  dense  *yes  *yes  *tanh$" "$B" -m "$T/n.nmz" show stages
check 0 '"stages": \[{"stage": 1, "name": "layer 1 · embedding", "layer": 0, "source": 0, "units": 16, "inputs": 53, "links": "table"' "$B" --json -m "$T/n.nmz" show stages
check 0 "^  neurons 1-2 of 128, inputs 1-3 of 16$" "$B" -m "$T/n.nmz" show weights --stage 2 --units 1-2 --inputs 1-3
check 0 '"units": \[1, 2\], "inputs": \[1, 3\], "bias": \[[^]]*\], "weights": \[\[' "$B" --json -m "$T/n.nmz" show weights --stage 2 --units 1-2 --inputs 1-3
check 0 "^  neurons 1-16 of 16, tokens 0-2 of the 53 (ids)$" "$B" -m "$T/n.nmz" show weights --stage 1 --tokens 0-2 --full
check 0 "^  neurons 5-5 of 128, inputs 1-12 of 16 (--units A-B, --inputs C-D, --full: all)$" "$B" -m "$T/n.nmz" show weights --stage 'layer 2 · rnn' --units 5
check 0 "^  neurons 5-5 of 128, inputs 1-12 of 16 (" "$B" -m "$T/n.nmz" show weights --stage 'LAYER 2 . RNN' --units 5
check 0 "^      2  layer 2 . rnn  *128 " "$B" --ascii -m "$T/n.nmz" show stages    # (--ascii: the names' · as .)
check 0 "^The text in 3 tokens: a \\\\n b$" "$B" --ascii -m "$T/n.nmz" show values --text 'a\nb' --stage 2
check 1 "^error: --stage 9: this network has stages 1 to 5 (see \`show stages\`)$" "$B" -m "$T/n.nmz" show weights --stage 9
check 1 "this network has no stage of that name" "$B" -m "$T/n.nmz" show weights --stage 'layer 7'
check 1 "give --tokens" "$B" -m "$T/n.nmz" show weights --stage 1 --inputs 1-2
check 1 "^error: --units 0-3:" "$B" -m "$T/n.nmz" show weights --stage 2 --units 0-3
check 1 "^error: --units 3-200: give a range A-B (or one number) of 1 to 128$" "$B" -m "$T/n.nmz" show weights --stage 2 --units 3-200
check 1 "--stage" "$B" -m "$T/n.nmz" show weights --units 1-2 --stage
check 0 "^The text in 3 tokens: a n n$" "$B" -m "$T/n.nmz" show values --text ann --stage 2 --units 1-3
check 0 "^  at position 2 (from 0): n$" "$B" -m "$T/n.nmz" show values --text ann --stage 2 --units 1-3
check 0 "^  at position 0 (from 0): a$" "$B" -m "$T/n.nmz" show values --text ann --pos 0 --stage 2
check 0 "^The text in 3 tokens: a ⏎ b$" "$B" -m "$T/n.nmz" show values --text 'a\nb' --stage 2    # (\n as a line break, as generate's)
check 0 '"text": "ann", "tokens": \["a", "n", "n"\], "pos": 2, "stage": 2, "name": "layer 2 · rnn", "activation": "tanh", "units": \[1, 2\], "input": \[' "$B" --json -m "$T/n.nmz" show values --text ann --stage 2 --units 1-2
check 1 "needs the text" "$B" -m "$T/n.nmz" show values --stage 2
check 1 "position" "$B" -m "$T/n.nmz" show values --text ann --pos 3 --stage 2
check 1 "^error: no model" "$B" show stages
check 0 "^  neurons 1-2 of 128, inputs 1-3 of 16$" "$B" show weights --stage 2 --units 1-2 --inputs 1-3 --file "$T/n.nmz"    # (a file, slice by slice)
check 0 "^The text in 2 tokens: a n$" "$B" show values --text an --stage 5 --file "$T/n.nmz"
check 1 "^error: the model file: no file .*none.nmz$" "$B" show stages --file "$T/none.nmz"
check 0 "" "$B" new 4 8:relu 3:softmax --loss ce --seed 1 -o "$T/ex4.nmz"
check 0 "^The sample's 4 numbers$" "$B" -m "$T/ex4.nmz" show values 1 2 3 4 --stage 1
check 0 '"inputs": \[1, 2, 3, 4\]' "$B" --json -m "$T/ex4.nmz" show values 1 2 3 4 --stage 1
check 1 "4 numbers" "$B" -m "$T/ex4.nmz" show values 1 2 3 --stage 1
# (round 6d) a model of numbers: the position read is said as it is, not -1
check 0 '"pos": 0, "stage": 1' "$B" --json -m "$T/ex4.nmz" show values 1 2 3 4 --stage 1
check 0 '"pos": 0, "stage": 1' "$B" --json -m "$T/ex4.nmz" show values 1 2 3 4 --stage 1 --pos -1
check 0 "^  neurons 1-8 of 8, inputs 2-3 of 4$" "$B" -m "$T/ex4.nmz" show weights --stage 1 --inputs 2-3
printf 'show stages\nshow weights --stage 2 --units 1\nshow values 1 0 1 0 --stage 2\n' >"$T/ex.in"
check 0 "^The sample's 4 numbers$" "$B" -m "$T/ex4.nmz" <"$T/ex.in"    # (in a session too)
# (round 6a) each validation file's loss; the fixed counts as options
check 0 "" "$B" new 2 4 1 --seed 1 -o "$T/vp.nmz"
check 0 "^  validation per file (the kept epoch):" "$B" -m "$T/vp.nmz" train examples/xor.csv --val-file examples/xor.csv --val-file examples/xor.csv --epochs 2
check 0 '"val_losses": \[' "$B" --json -m "$T/vp.nmz" train examples/xor.csv --val-file examples/xor.csv --val-file examples/xor.csv --epochs 2
check 0 "" "$B" -m "$T/vp.nmz" train examples/xor.csv --epochs 1 --health-rows 2
check 1 "^error: --health-rows takes a number of rows, 1 or more" "$B" -m "$T/vp.nmz" train examples/xor.csv --health-rows 0
check 1 "^error: --confusion-max takes a number of outputs, 2 or more" "$B" -m "$T/vp.nmz" test examples/xor.csv --confusion-max 1
printf 'Assistant\n<|sep|>\n' >"$T/req.txt"
check 0 "" "$B" new text 64 16:embed 16:heads=2 300:out --vocab "$T/dlg.txt" --bpe 300 --required "$T/req.txt" --require "two plus" --digits 1 --max-repeat 2 --no-symbols-apart --seed 42 -o "$T/b-req.nmz"
check 0 "^  2 required tokens\|required tokens" "$B" -m "$T/b-req.nmz" show vocab --full
cp "$T/out" "$T/prev" # (the output above: a check writes $T/out anew)
check 0 "digits 1, max-repeat 2, symbols with letters" cat "$T/prev"
check 0 "<|sep|>  *required" cat "$T/prev"
check 0 ", val [0-9]" "$B" -m "$T/b.nmz" train "$T/dlg.txt" --epochs 2 -o "$T/b.nmz"
check 1 "has been trained (2 steps\|has been trained" "$B" -m "$T/b.nmz" vocab remove "$TOK" --yes   # (round 6a) refused, saying why
check 0 "\`vocab remove\` is not possible: the model has been trained" "$B" -m "$T/b.nmz" show vocab --full
check 0 "" "$B" -m "$T/b.nmz" generate "User: Hi" --length 20 --stop "\nUser:" --end "<|endoftext|>" --seed 1
check 0 "seed 2" "$B" -m "$T/b.nmz" generate --length 8 --count 2 --seed 1
check 1 "new-only is for character models" "$B" -m "$T/b.nmz" generate --new-only --length 5
# generation: top-p, several stops, the penalty, streaming, --continuation, --prime-file, the session
G="generate User: --length 24 --top-k 40 --top-p 0.9 --repetition-penalty 1.3 --stop \nUser: --stop \nAssistant: --seed 3"
"$B" -m "$T/b.nmz" $G >"$T/gen1" 2>&1
"$B" -m "$T/b.nmz" $G >"$T/gen2" 2>&1
check 0 "" cmp "$T/gen1" "$T/gen2"                        # the seed decides
check 0 "User:" cat "$T/gen1"
check_not 0 "Assistant:" "$B" -m "$T/b.nmz" $G --continuation   # a stop text never printed
check_not 0 "User:" "$B" -m "$T/b.nmz" $G --continuation
check 1 "top-p must be in 0..1" "$B" -m "$T/b.nmz" generate --top-p 1.5 --length 5
check 1 "repetition-penalty must be 1 or more (1: off)" "$B" -m "$T/b.nmz" generate --repetition-penalty 0.5 --length 5
check 0 "" "$B" -m "$T/b.nmz" generate User: --repetition-penalty 1000 --length 5 --seed 1   # (round 5d: it was at most 100)
printf 'User: Hi there\nAssistant:' >"$T/prime.txt"
check 0 "Assistant:" "$B" -m "$T/b.nmz" generate --file "$T/prime.txt" --length 6 --seed 1
check 1 "^error: --file: no file $(abs_pat "$T/no-such-prime")$" "$B" -m "$T/b.nmz" generate --file "$T/no-such-prime" --length 5
# a shell: the model loaded once, generate after generate; the second call reuses the cache of the first
printf 'load %s\ngenerate --file %s --length 6 --seed 1\ngenerate --file %s --length 6 --seed 2\n' \
    "$T/b.nmz" "$T/prime.txt" "$T/prime.txt" | "$B" --marker "<<done>>" >"$T/sh_out" 2>&1
check 0 "" test "$(grep -c '^<<done>>$' "$T/sh_out")" -eq 3   # a marker after each command
printf 'load %s\ngenerate --file %s --length 6 --seed 1\ngenerate --file %s --length 6 --seed 2\n' \
    "$T/b.nmz" "$T/prime.txt" "$T/prime.txt" | "$B" --json >"$T/sh_json" 2>&1
check 0 '"cached_tokens": [1-9]' tail -1 "$T/sh_json"            # the second generate took its prime from the cache
if command -v iconv >/dev/null 2>&1; then # (Git for Windows may come without it)
    check 0 "" iconv -f UTF-8 -t UTF-8 "$T/sh_json"   # valid UTF-8 (JSON), though the text generated may stop inside a character
else echo "skip the UTF-8 check of the shell's JSON (no iconv)"; fi
# GPT-2 (when NEUROMZ_GPT2 names gpt2.nmz): greedy continuations equal PyTorch's (tests/gpt2_greedy.tsv)
if [ -n "${NEUROMZ_GPT2:-}" ] && [ -f "$NEUROMZ_GPT2" ]; then
    while IFS="$(printf '\t')" read -r prompt want; do
        got=$("$B" -m "$NEUROMZ_GPT2" generate "$prompt" --length 40 --top-k 1 --continuation 2>/dev/null |
            tr -d '\r' | tr '\n' '~')   # CRLF lines on Windows: the text's own newlines become \r\n there
        check 0 "" test "$got" = "$(printf '%s~' "$want")"
    done <tests/gpt2_greedy.tsv
else
    echo "skip GPT-2 greedy checks (set NEUROMZ_GPT2 to gpt2.nmz, made by \`import DIR\`)"
fi
# the views of a model that reads BPE tokens: its text in tokens
check 0 "^TRACE of one sequence (1 position) through a Transformer" "$B" -m "$T/b.nmz" trace --text "Hi"
check 1 "has 1 token; it needs at least 2 tokens" "$B" -m "$T/b.nmz" trace --text "H"
check 0 "^Attention over [0-9]* tokens" "$B" -m "$T/b.nmz" show attention --text "Hi there"
# chat: the turn format is the model's (set chat-user / chat-agent); none: refused, saying how to set it
check 1 "has no chat format" "$B" -m "$T/b.nmz" chat --say "Hi"
check 1 'set chat-user "User said:\\n" chat-agent "Agent said:\\n"' "$B" -m "$T/b.nmz" chat --say "Hi"
check 0 '^Chat: user "User: ", agent "Assistant: "$' "$B" -m "$T/b.nmz" set chat-user "User: " chat-agent "Assistant: " -o "$T/bc.nmz"
check 0 '^  chat         user "User: ", agent "Assistant: "$' "$B" -m "$T/bc.nmz" show
check 0 "^Assistant: " "$B" -m "$T/bc.nmz" chat --say "Hi there" --say "What is two plus two?" --length 12 --seed 1
check 0 "^User: What is two plus two?$" "$B" -m "$T/bc.nmz" chat --say "Hi there" --say "What is two plus two?" --length 12 --seed 1
check 0 '"agent": ' "$B" --json -m "$T/bc.nmz" chat --say "Hi" --length 4
check 0 '"cached": [1-9]' "$B" --json -m "$T/bc.nmz" chat --say "Hi" --say "Again" --length 4   # the second turn reuses the first's cache
check 1 "temperature must be > 0" "$B" -m "$T/bc.nmz" chat --say "Hi" --temperature 0
check 1 "unknown option" "$B" -m "$T/bc.nmz" chat --frob
check 1 "no output length: set length N, or chat ... --length N" "$B" -m "$T/bc.nmz" chat --say "Hi"
check 0 '^Chat: none (set chat-user TEXT and chat-agent TEXT)$' "$B" -m "$T/bc.nmz" set chat-user "" chat-agent ""
# a character model chats the same way; the prefixes from new, with \n
check 0 'chat user  *User said:\\n  *\[yours\]' "$B" new --explain text 64 8:embed 8 96:out --length 10 --chat-user "User said:\n" --chat-agent "Agent said:\n" --seed 1 -o "$T/cc.nmz"
check 0 "^Agent said:$" "$B" -m "$T/cc.nmz" chat --say "hello"
check 1 "is not in the model's vocabulary" "$B" -m "$T/cc.nmz" chat --say "héllo"
check 1 "has no chat format" "$B" -m "$T/g.nmz" chat --say "Hi"
check 1 "a text model's generation settings" "$B" new 2 4 1 --chat-user "U: "
check 0 "byte-level BPE from" "$B" new --explain text 32 16:embed 16:heads=2 300:out:nobias --tokenizer "$T/b.nmz" --seed 42 -o "$T/b2.nmz"
check 0 "byte-level BPE tokens as ids" "$B" new --explain text 32 16:embed 16:heads=2 300:out --tokenizer "$T/b.nmz"
check 0 "a learned vector per token" "$B" new --explain text 32 16:embed 16:heads=2 300:out --tokenizer "$T/b.nmz"
check 0 "no bias, GPT-2" "$B" new --explain text 32 16:embed 16:heads=2:gelu_tanh 300:out:nobias --tokenizer "$T/b.nmz"
check 1 "not both" "$B" new text 32 16:embed 16 300:out --vocab "$T/dlg.txt" --bpe 300 --tokenizer "$T/b.nmz"
check 1 "257 .. 16777216" "$B" new text 32 16:embed 16 300:out --vocab "$T/dlg.txt" --bpe 10
check 1 "learns the tokenizer from a text: --vocab FILE" "$B" new text 32 16:embed 16 300:out --bpe 300
# import FILE|DIR: the format detected, the architecture from config.json; import-gpt2 is gone
check 1 "usage: import FILE|DIR" "$B" import
# --name and --overwrite name the model on a server: here they are refused in plain words, not by the usage line
check 1 "^error: --name and --overwrite are for an import on a server" "$B" import tests/data/tiny-gpt2 --name tiny
check 1 "^hint: import FILE|DIR, then .save FILE. (or -o FILE) keeps it" "$B" import tests/data/tiny-gpt2 --overwrite
check 1 "no file $(abs_pat "$T/no-such-dir")" "$B" import "$T/no-such-dir"
check 1 "unknown command 'import-gpt2'" "$B" import-gpt2 "$T"
check_not 0 "import-gpt2\|gpt2\|GPT-2" "$B" help
check_not 0 "gpt2\|GPT-2" "$B" help import
mkdir -p "$T/ckpt" && printf 'GGUF\003\000\000\000' >"$T/ckpt/m.gguf"
check 1 "a corrupt GGUF header" "$B" import "$T/ckpt/m.gguf"   # read now: a cut-off file
cp "$T/ckpt/m.gguf" "$T/ckpt/model.gguf"
check 1 "model.gguf: a corrupt GGUF header" "$B" import "$T/ckpt"   # found in a folder by its usual name
printf 'PK\003\004' >"$T/ckpt/m.keras"
check 1 "a Keras file; reading it needs the HDF5 library" "$B" import "$T/ckpt/m.keras"
# a checkpoint of a few kilobytes (tests/make_tiny_gpt2.py): its folder or its weights file, the same model
check 0 "^Imported tests/data/tiny-gpt2: 3072 parameters, context 16 tokens$" "$B" import tests/data/tiny-gpt2 -o "$T/tiny-l.nmz"
check 0 "^Imported " "$B" import tests/data/tiny-gpt2/model.safetensors -o "$T/tiny-l2.nmz"
check 0 "" cmp "$T/tiny-l.nmz" "$T/tiny-l2.nmz"
if [ -n "${NEUROMZ_GPT2_DIR:-}" ] && [ -d "$NEUROMZ_GPT2_DIR" ]; then   # the original files: the same greedy text as 2.0.0's import
    check 0 "^Imported .*: 124.4M parameters, context 1024 tokens$" "$B" import "$NEUROMZ_GPT2_DIR" -o "$T/gpt2-imported.nmz"
    head -2 tests/gpt2_greedy.tsv | while IFS="$(printf '\t')" read -r prompt want; do
        got=$("$B" -m "$T/gpt2-imported.nmz" generate "$prompt" --length 40 --top-k 1 --continuation 2>/dev/null |
            tr -d '\r' | tr '\n' '~')
        [ "$got" = "$(printf '%s~' "$want")" ] || echo "FAIL import's greedy text: $prompt"
    done >"$T/imp-greedy"
    check 0 "" test ! -s "$T/imp-greedy"
    rm -f "$T/gpt2-imported.nmz"
else
    echo "skip the import of GPT-2's files (set NEUROMZ_GPT2_DIR to its Hugging Face directory)"
fi

# --- (round 6d) embeddings, collections, search, generate and chat --context (here: files NAME.nmzc)
check 0 "" "$B" new text 128 32:embed 32 96:out --length 12 --seed 1 -o "$T/rag.nmz"
check 0 "" "$B" new text 128 48:embed 48 96:out --seed 1 -o "$T/rag2.nmz"
check 0 "^Embedding of 11 tokens by .*rag.nmz (mean of the last hidden states, 32 values, length 1):$" "$B" -m "$T/rag.nmz" embed "hello world"
check 0 '"dim": 32, "pool": "last", "tokens": 11, "vector": \[' "$B" --json -m "$T/rag.nmz" embed "hello world" --pool last
check 0 "^Embedding of 11 tokens (mean, 32 values, length 1) -> " "$B" -m "$T/rag.nmz" embed "hello world" --out "$T/emb.txt"
check 0 "" awk -F, 'NF != 32 { exit 1 }' "$T/emb.txt"
printf 'one text\nof two lines\n' >"$T/emb-in.txt"
check 0 "^Embedding of 22 tokens" "$B" -m "$T/rag.nmz" embed --file "$T/emb-in.txt"
check 1 "^error: --pool is mean or last, not 'max'" "$B" -m "$T/rag.nmz" embed hi --pool max
check 1 "makes no embedding" "$B" -m "$T/xor.nmz" embed hi
check 1 "^error: usage: embed TEXT" "$B" -m "$T/rag.nmz" embed
i=0
while [ $i -lt 40 ]; do
    printf 'Line %s of the notes. The cat sat on the mat number %s, and the dog ran far away.\n' "$i" "$i"
    i=$((i + 1))
done >"$T/notes.txt"
check 0 "^Collection .*notes.nmzc: made by model .*rag.nmz (32 values a vector)" "$B" -m "$T/rag.nmz" collections create "$T/notes"
check 1 "^error: collection .*notes.nmzc exists" "$B" -m "$T/rag.nmz" collections create "$T/notes"
check 1 "^error: '123' is a plain number, which generate --context N reads as a smaller window" "$B" -m "$T/rag.nmz" collections create 123
check 1 "" "$B" collections create "$T/nomodel"
check 0 "^Added 3 texts to collection .*notes.nmzc: ids 0, 1, 2$" "$B" -m "$T/rag.nmz" collections add "$T/notes" "the cat" "a dog" 'two\nlines'
check 0 "^Added .*notes.txt to collection .*notes.nmzc: [0-9]* items (ids 3 to [0-9]*)$" "$B" collections add "$T/notes" --file "$T/notes.txt" --chunk 60 --overlap 8
check 1 "must be less than the chunk" "$B" collections add "$T/notes" --file "$T/notes.txt" --chunk 8 --overlap 8
check 1 "are for files" "$B" collections add "$T/notes" "a text" --chunk 10
check 1 "texts or files, not both" "$B" collections add "$T/notes" "a text" --file "$T/notes.txt"
check 1 "its vectors were made by the model" "$B" -m "$T/rag2.nmz" collections add "$T/notes" "another model"
check 0 "notes.nmzc .*rag.nmz" "$B" collections list "$T"
check 0 '"collections": \[{"name": "notes", "file": ' "$B" --json collections list "$T"
check 0 "^  items      [0-9]*, from 1 file$" "$B" collections show "$T/notes"
check 0 "^    #0        (a text)  *the cat$" "$B" collections show "$T/notes" --items
check 0 "^    #3 " "$B" collections show "$T/notes" --source "$T/notes.txt"
check 0 "^The 3 nearest of .*notes to the text (exact search):$" "$B" search "$T/notes" "the cat sat" --k 3
check 0 '"search": "exact", "k": 2, "search_ms": [0-9.e-]*, "hits": \[{"id": [0-9]*, "score": ' "$B" --json search "$T/notes" "the cat sat" --k 2
check 1 "its vectors were made by the model" "$B" -m "$T/rag2.nmz" search "$T/notes" "cat"
check 1 "^error: usage: search NAME" "$B" search "$T/notes"
check 1 "^error: --k needs a whole number, 1 or more, not '0'" "$B" search "$T/notes" cat --k 0
check 1 "^error: there is no collection at .*/none.nmzc (no such file)$" "$B" search "$T/none" cat
check 1 "^error: there is no collection named 'none-here' in this folder (no file none-here.nmzc)$" "$B" search none-here cat
# from its size setting on, an HNSW index: its search, and --exact all the same
printf 'collections.hnsw_min_items = 5\n' >"$T/hnsw.conf"
check 0 "(hnsw search)" env NEUROMZ_CLIENT_CONFIG="$T/hnsw.conf" "$B" search "$T/notes" "the cat sat" --k 3
check 0 "(exact search)" env NEUROMZ_CLIENT_CONFIG="$T/hnsw.conf" "$B" search "$T/notes" "the cat sat" --k 3 --exact
check 0 "^Added 1 text to collection" env NEUROMZ_CLIENT_CONFIG="$T/hnsw.conf" "$B" collections add "$T/notes" "the cat sat on the mat"
check 0 "" test -f "$T/notes.nmzc.hnsw"   # (written by an add: a search reads the collection only)
check 0 "its HNSW index [0-9.]* [KM]*i*B of it" env NEUROMZ_CLIENT_CONFIG="$T/hnsw.conf" "$B" collections show "$T/notes"
check 0 "#[0-9]* *(a text) *the cat sat on the mat" env NEUROMZ_CLIENT_CONFIG="$T/hnsw.conf" "$B" search "$T/notes" "the cat sat on the mat" --k 1
printf 'collections.hnsw_rebuild_removed = 0\n' >"$T/bad.conf"
check 2 "collections.hnsw_rebuild_removed is a whole percentage, 1 to 100" env NEUROMZ_CLIENT_CONFIG="$T/bad.conf" "$B" search "$T/notes" cat
# generate --context: the nearest texts before the question, in the model's layout (the defaults here)
check 0 "^Context: 2 items of collection .*notes (exact search):$" "$B" -m "$T/rag.nmz" generate "Where is the cat?" --context "$T/notes" --k 2 --seed 1
check 0 "^Where is the cat?" "$B" -m "$T/rag.nmz" generate "Where is the cat?" --context "$T/notes" --k 2 --seed 1
check 0 '"context": {"collection": ".*notes", "search": "exact", "items": \[{"id": ' "$B" --json -m "$T/rag.nmz" generate "Where is the cat?" --context "$T/notes" --k 2 --seed 1
check 0 '"prompt": ".*\\n\\n.*\\n\\nWhere is the cat?"' "$B" --json -m "$T/rag.nmz" generate "Where is the cat?" --context "$T/notes" --k 2 --prompt-only
check_not 0 '"text": "Where is' "$B" --json -m "$T/rag.nmz" generate "Where is the cat?" --context "$T/notes" --k 2 --prompt-only
check 0 "^Context: 1 item of collection" "$B" -m "$T/rag2.nmz" generate "Q?" --context "$T/notes" --k 1 --length 3 --continuation   # (the search by the collection's own model)
check 0 "dropped, the farthest first" "$B" -m "$T/rag.nmz" generate "Where is the cat?" --context "$T/notes" --k 20 --length 40
check 0 "" "$B" -m "$T/rag.nmz" generate "Q" --context 50 --length 3   # a whole number: the smaller window, as before
check 0 "" "$B" -m "$T/rag.nmz" generate "Q" --window 50 --length 3    # (its synonym)
check 1 "give the smaller window once" "$B" -m "$T/rag.nmz" generate "Q" --context "$T/notes" --window 50 --context 40
check 1 "^error: --window needs a whole number of units, not 'x'$" "$B" -m "$T/rag.nmz" generate "Q" --window x
check 0 "dropped, the farthest first: they do not fit the window" "$B" -m "$T/rag.nmz" generate "Where?" --context "$T/notes" --k 2 --window 20 --prompt-only
check_not 0 '\\n\\n\\n' "$B" --json -m "$T/rag.nmz" generate "Where?" --context "$T/notes" --k 2 --prompt-only   # {text}: no trailing line ends
check 1 "needs a question" "$B" -m "$T/rag.nmz" generate --context "$T/notes"
check 1 "is for a drawn text, not --top" "$B" -m "$T/rag.nmz" generate Q --context "$T/notes" --top 3
check 1 "is the number of items of --context COLLECTION" "$B" -m "$T/rag.nmz" generate Q --k 3
check 1 "^error: --prompt-only prints the prompt" "$B" -m "$T/rag.nmz" generate Q --prompt-only
# the layout: the model's settings, saved with it
check 1 "has no {question}" "$B" -m "$T/rag.nmz" set context-layout "{context}"
check 0 '^Context: layout "Notes:\\n{context}Q: {question}", item "\[{n}\] {text}\\n", k 2$' "$B" -m "$T/rag.nmz" set context-layout 'Notes:\n{context}Q: {question}' context-item '[{n}] {text}\n' context-k 2 chat-user "U: " chat-agent "A:" -o "$T/rag.nmz"
check 0 '"prompt": "Notes:\\n\[1\] .*\\nQ: Where?"' "$B" --json -m "$T/rag.nmz" generate "Where?" --context "$T/notes" --prompt-only   # (a window of 64: one item fits)
check 0 '^Context: layout the default' "$B" -m "$T/rag.nmz" set context-layout "" context-item "" context-k 0
check 0 "^Context: 2 items of collection" "$B" -m "$T/rag.nmz" chat --context "$T/notes" --say "cat?" --say "dog?" --length 6
check 0 '"turns": \[{"user": "cat?", "agent": ".*", "cached": [0-9]*, "context": {"collection": ' "$B" --json -m "$T/rag.nmz" chat --context "$T/notes" --say "cat?" --length 4
check 1 "chat --context takes a collection, not a number" "$B" -m "$T/rag.nmz" chat --context 5 --say hi --length 4
# remove, delete
check 0 "^Removed 2 items from collection .*notes.nmzc$" "$B" collections remove "$T/notes" 0 1 999
cp "$T/out" "$T/prev"
check 0 "(1 of the ids given is not in it)" cat "$T/prev"
check 1 "is not an item's id" "$B" collections remove "$T/notes" abc
check 0 "^Removed [0-9]* items from collection .*notes.nmzc (those of .*notes.txt)$" "$B" collections remove "$T/notes" --source "$T/notes.txt"
check 0 "^Would delete here:$" "$B" collections delete "$T/notes" --dry-run
check 0 '"dry_run": true, "items": \[{"name": ".*notes", "file": ' "$B" --json collections delete "$T/notes" --dry-run
check 1 "there is no terminal to ask on: nothing deleted" "$B" collections delete "$T/notes" </dev/null
check 0 "" test -f "$T/notes.nmzc"
check 0 "^Deleted collection .*notes.nmzc.$" "$B" collections delete "$T/notes" --yes
check 0 "" test ! -f "$T/notes.nmzc"
check 0 "" test ! -f "$T/notes.nmzc.hnsw"
check 1 "there is no collection" "$B" collections delete "$T/notes" --yes

# --- CIFAR-10 (only when `cmake --build build --target data-cifar10` has been run)
check 0 "^Network: " "$B" new --preset cifar10-cnn --epochs 1 -o "$T/cf.nmz"
check 1 "CIFAR-10 not found" env NEUROMZ_DATA="$T" "$B" -m "$T/cf.nmz" train cifar10 --limit 10
CF=${NEUROMZ_DATA:-data}/cifar-10-batches-bin
if [ -f "$CF/data_batch_5.bin" ] && [ -f "$CF/test_batch.bin" ]; then
    check 0 "200 samples" "$B" -m "$T/cf.nmz" train cifar10 --limit 200 -o "$T/cf.nmz"
    check 0 "accuracy" "$B" -m "$T/cf.nmz" test cifar10 --limit 100
else
    echo "skip CIFAR-10 checks (run: cmake --build build --target data-cifar10)"
fi

# --- MNIST (only when `cmake --build build --target data` has been run)
if [ -f data/train-images-idx3-ubyte ] && [ -f data/t10k-labels-idx1-ubyte ]; then
    check 0 "^Network: " "$B" new --preset mnist-cnn --epochs 1 -o "$T/m.nmz"
    check 0 "200 samples" "$B" -m "$T/m.nmz" train mnist --limit 200 -o "$T/m.nmz"
    check 0 "accuracy" "$B" -m "$T/m.nmz" test mnist --limit 100
    check 0 "prediction" "$B" -m "$T/m.nmz" show sample 3
    check 0 "where this filter responds most" "$B" -m "$T/m.nmz" trace --sample 1
else
    echo "skip MNIST checks (run: cmake --build build --target data)"
fi

# --- bad input never crashes
check 1 "usage" "$B" new
check 1 "usage" "$B" new 2
check 1 "positive integer" "$B" new 2 0 1
check 1 "'x' is not a layer" "$B" new 2 x 1
check 1 "is not an activation" "$B" new 2 4:swish 1
check 1 "is not an activation" "$B" new 2 4:relu:magic 1
check 1 "only leaky_relu" "$B" new 2 4:tanh=3 1
check 1 "softmax" "$B" new 2 4 1 --loss ce
check 1 "needs a value" "$B" new 2 4 1 --lr
check 1 "positive number" "$B" new 2 4 1 --lr -3
check 1 "momentum" "$B" new 2 4 1 --momentum 1.5
check 1 "unknown option" "$B" new 2 4 1 --bogus
check 1 "output" "$B" -m "$T/xor.nmz" train examples/xor_and.csv
check 1 "no file $(abs_pat "$T/missing.csv")" "$B" -m "$T/xor.nmz" train "$T/missing.csv"
check 1 "no file $(abs_pat "$(pwd)/missing-here.csv")" "$B" -m "$T/xor.nmz" train missing-here.csv   # the absolute path
check 1 "expected 2 input" "$B" -m "$T/xor.nmz" predict 1
check 1 "too many" "$B" -m "$T/xor.nmz" predict 1 2 3
check 1 "not a number" "$B" -m "$T/xor.nmz" predict 1 abc
check 1 "target is needed" "$B" -m "$T/xor.nmz" trace 1 0
check 1 "expected 1 target" "$B" -m "$T/xor.nmz" trace 1 0 --target
check 1 "no file $(abs_pat "$T/nope.nmz")" "$B" -m "$T/nope.nmz" show
printf 'garbage that is not a model' >"$T/bad.nmz"
check 1 "not a NeuroMZ model" "$B" load "$T/bad.nmz"
head -c 100 "$T/xor.nmz" >"$T/trunc.nmz"
check 1 "end of file" "$B" load "$T/trunc.nmz"
check 2 "needs a file" "$B" show -m
printf '1,2,3\n4,5\n' >"$T/ragged.csv"
check 1 "expected 3 columns" "$B" -m "$T/xor.nmz" train "$T/ragged.csv"

# --- devices: --device, set device, show device; the same checks pass
# with and without CUDA (built without it, or no usable GPU: auto = the CPU)
check 0 "^Device: [a-z]*, ready (auto: " "$B" show device   # the device and whether it is ready
check_not 0 "Devices:\|CPU kernels" "$B" show device
check 0 "Devices:" "$B" show device --full
check 0 "^Program: neuromz-cli 2\.[^ ]*, protocol 1\.[0-9]*, library 2\." "$B" show device --full   # its own protocol
check 0 "cpu    ready" "$B" --device cpu show device --full
check 0 "^Device: cpu, ready (" "$B" --device=cpu show device
check 0 "\[yours\]" "$B" --device=cpu show device --full
check 2 "takes auto, cpu or cuda" "$B" --device tpu show device
check 2 "gpu_driver is native or cudnn" "$B" --gpu-driver tpu show device
check 0 "Devices:" "$B" --gpu-driver cudnn show device --full   # with or without a GPU and cuDNN
check 2 "needs auto, cpu or cuda" "$B" --device
check 2 "takes auto, cpu or cuda" "$B" new 2 4 1 --device gpu
check 0 "^Network: dense 2->4 tanh, dense 4->1 sigmoid$" "$B" new 2 4 1   # two lines
check 0 "^17 parameters, loss mse, sgd lr 0.5$" "$B" new 2 4 1
check_not 0 "\[default\]" "$B" new 2 4 1
check 0 "device  " "$B" new 2 4 1 --explain
check 0 "device: cpu \[yours\]" "$B" --verbose -m "$T/xor.nmz" train examples/xor.csv --device cpu --epochs 3
check 0 "Device: cpu \[yours\]" "$B" set device cpu
check 1 "no model loaded" "$B" set device cpu lr 0.1
printf 'set device cpu\nshow device --full\nload %s/xor.nmz\ntrain examples/xor.csv --epochs 2 --device auto\nshow device --full\n' \
    "$T" >"$T/dev1"
stdin_check 0 "requested: cpu" "$T/dev1"   # train --device: that run only
printf 'new 2 4 1 --device gpu\nset device npu\n' >"$T/dev2"
stdin_check 1 "takes auto, cpu or cuda" "$T/dev2"
if "$B" show device --full 2>/dev/null | grep -q "^  cuda   ready"; then
    echo "     (a usable GPU: the GPU checks run)"
    check 0 "device: cuda \[auto\]" "$B" --verbose -m "$T/xor.nmz" train examples/xor.csv --epochs 3
    check 0 "GPU memory" "$B" -m "$T/xor.nmz" train examples/xor.csv --device cuda --epochs 3 -o "$T/gpu.nmz"
    check 0 "^1$" sh -c "\"$B\" --verbose -m '$T/xor.nmz' train examples/xor.csv --device cuda --epochs 3 | grep -c 'GPU memory'"
    check 0 "accuracy" "$B" --device cpu -m "$T/gpu.nmz" test examples/xor.csv   # a GPU file on the CPU
    check 0 "PASS" "$B" --device cuda -m "$T/gpu.nmz" gradcheck 0.3 0.7 --target 1
    check 0 "WEIGHT UPDATE" "$B" --device cuda -m "$T/gpu.nmz" trace 1 1 --target 0
    check 0 "compute capability" "$B" --device cuda show device --full
    # with almost no GPU memory, training is refused before it allocates anything
    check 1 "needs .* of the GPU's memory; 0.0 MiB is available" env NMZ_CUDA_MEMORY=0.0001 "$B" --device cuda -m "$T/xor.nmz" train examples/xor.csv
    # generate and chat compute on the device asked for: with almost no GPU memory they are refused too
    check 0 "^Assistant: " "$B" --device cuda -m "$T/bc.nmz" chat --say "Hi" --length 4
    check 1 "needs .* of the GPU's memory; 0.0 MiB is available" env NMZ_CUDA_MEMORY=0.0001 "$B" --device cuda -m "$T/bc.nmz" chat --say "Hi" --length 4
    check 1 "needs .* of the GPU's memory; 0.0 MiB is available" env NMZ_CUDA_MEMORY=0.0001 "$B" --device cuda -m "$T/bc.nmz" generate "Hi" --length 4
else
    echo "     (no usable GPU: auto is the CPU, --device cuda fails cleanly)"
    check 0 "device: cpu \[auto\]" "$B" --verbose -m "$T/xor.nmz" train examples/xor.csv --epochs 3
    check 1 "--device cuda" "$B" --device cuda new 2 4 1
    check 1 "--device cuda" "$B" -m "$T/xor.nmz" train examples/xor.csv --device cuda
    check 1 "--device cuda" "$B" --device cuda -m "$T/bc.nmz" chat --say "Hi" --length 4
    check 1 "--device cuda" "$B" --device cuda -m "$T/bc.nmz" generate "Hi" --length 4
    check 0 "not usable\|not built in" "$B" show device --full
fi

# --- remote mode: the same commands against a neuromz-server (NMZ_SERVER =
# its program; skipped without one). One-shot commands name the server
# model with -m NAME; a shell session keeps it.
if [ -n "$NMZ_SERVER" ] && [ -f "$NMZ_SERVER" ]; then
    S="$T/srv"
    mkdir -p "$S"
    TOK=smoke-admin-token-0123456789abcdef
    printf 'admin admin %s\n' "$TOK" >"$S/tokens.conf"
    "$NMZ_SERVER" --port 0 --port-file "$S/port" --models-dir "$S/models" --datasets-dir "$S/datasets" \
        --tokens-file "$S/tokens.conf" --log-file "$S/server.log" --set "auth.accounts_file=$S/accounts.json" \
        --set "jobs.dir=$S/jobs" --set "logging.audit_file=$S/audit.log" --set "jobs.split_rows=200" \
        --set "jobs.max_concurrent=2" >"$S/out" 2>&1 &
    SRV_PID=$!
    i=0
    while [ ! -s "$S/port" ] && [ $i -lt 600 ] && kill -0 "$SRV_PID" 2>/dev/null; do sleep 0.1; i=$((i + 1)); done # (a loaded machine: up to 60 s)
    PORT=$(tr -d '\r\n' <"$S/port" 2>/dev/null)
    case $PORT in '' | *[!0-9]* | 0) # never a profile without its port (it would mean the default, 6769)
        echo "FAIL: the test server did not write its port (see $S/out): stopping before any remote check"
        kill "$SRV_PID" 2>/dev/null
        exit 1 ;;
    esac
    NMZ_TEST_PORTS="$NMZ_TEST_PORTS $PORT"
    echo "     (a neuromz-server on port $PORT: the remote checks run)"
    printf 'default = local\n[srv]\nhost = 127.0.0.1:%s\ntoken = %s\nsave = server\n[srvc]\nhost = 127.0.0.1:%s\ntoken = %s\nsave = client\n[local]\nmode = local\n' \
        "$PORT" "$TOK" "$PORT" "$TOK" >"$T/client.conf"
    printf 'default = srv\n[srv]\nhost = 127.0.0.1\nport = %s\ntoken = %s\n' "$PORT" "$TOK" >"$T/client2.conf"
    NEUROMZ_CLIENT_CONFIG="$T/client.conf"
    export NEUROMZ_CLIENT_CONFIG
    check 0 "^Device on server 127.0.0.1:[0-9]*: [a-z]*, ready (the server's default" "$B" --profile srv show device
    check 0 '"machine": "server"' "$B" --json --profile srv show device
    # (round 6a) set device on a server: this computer's, said; the server's device stays its own
    printf 'set device cpu
show device
' >"$T/sd.in"
    check 0 "^Device of this computer: cpu" "$B" --profile srv <"$T/sd.in"
    cp "$T/out" "$T/prev" # (the output above: a check writes $T/out anew)
    check 0 "^note: the device of server 127.0.0.1:[0-9]* is not changed" cat "$T/prev"
    check 0 "^Device on server 127.0.0.1:[0-9]*: [a-z]*, ready (the server's default" cat "$T/prev"
    check 0 "Device on server 127.0.0.1" "$B" --profile srv show device --full
    check 0 "cpu    ready" "$B" --profile srv show device --full
    # the protocol both sides agreed on: this program's own with a server of the same build
    OWNP=$(NEUROMZ_CLIENT_CONFIG="$T/none.conf" "$B" show device --full 2>/dev/null | sed -n 's/^Program: .*, protocol \([0-9.]*\),.*/\1/p')
    check 0 "^Server: .*, protocol $OWNP, library " "$B" --profile srv show device --full
    check 0 "^17 parameters, loss mse, sgd lr 0.5$" "$B" --profile srv new 2 4 1 --name sm-xor   # two lines, as locally
    check 0 "\[default\]" "$B" --profile srv new 2 4 1 --name sm-xor --overwrite --explain --seed 1
    check 0 "built on server 127.0.0.1" "$B" --verbose --profile srv new 2 4 1 --name sm-xor2
    check 1 '"code": "conflict"' "$B" --json --profile srv new 2 4 1 --name sm-xor   # (round 6a: the name is in --json)
    check_not 1 "conflict" "$B" --profile srv new 2 4 1 --name sm-xor                 # and never in the text
    check 1 "'x' is not a layer" "$B" --profile srv new 2 x 1 --name sm-bad
    check 0 "uploaded" "$B" --verbose --profile srv -m sm-xor train examples/xor.csv
    check 0 "Converged" "$B" --profile srv -m sm-xor train examples/xor.csv --lr 0.5
    # NEUROMZ_TIMING: on stderr only; `-m NAME train` describes the model once; the known file is not read
    NEUROMZ_TIMING=1 "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 2 >"$T/tm.out" 2>"$T/tm.err"
    check 0 "epochs*: loss" cat "$T/tm.out"
    check 0 "client.hashes hit (the file is not read)" cat "$T/tm.err"
    check 0 "jobs.train: answered" cat "$T/tm.err"
    check 0 "^1$" grep -c "models.describe: answered" "$T/tm.err"
    check 0 "event end succeeded" cat "$T/tm.err"
    check_not 0 "timing:" cat "$T/tm.out"
    check_not 0 "timing:" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 1
    check 0 "running on device cpu" "$B" --verbose --profile srv -m sm-xor train examples/xor.csv --epochs 3 --device cpu
    check 1 "--lr needs a positive number" "$B" --profile srv -m sm-xor train examples/xor.csv --lr -1
    check 0 "accuracy 100.0%" "$B" --profile srv -m sm-xor test examples/xor.csv
    check 0 "computed on server" "$B" --verbose --profile srv -m sm-xor predict 1 0
    check_not 0 "computed on server" "$B" --profile srv -m sm-xor predict 1 0
    # an image model: the CSV goes with its images (once), generate --image sends the image
    check 0 "^join( image 3x4x4 + text 12 ) 16 -> block 16 attn=prefix -> out 96" "$B" --profile srv new $JN --seed 5 --lr 0.01 --name sm-jn
    check 0 "(4 image(s) of tests/data/img/caps.csv sent to .*, 0 there already)" "$B" --profile srv -m sm-jn train tests/data/img/caps.csv --epochs 100
    check 0 "(0 image(s) of tests/data/img/caps.csv sent to .*, 4 there already)" "$B" --verbose --profile srv -m sm-jn test tests/data/img/caps.csv
    check 0 "accuracy 100.0%" "$B" --profile srv -m sm-jn test tests/data/img/caps.csv
    check 0 "^Dataset .*: tests/data/img/caps.csv" "$B" --profile srv -m sm-jn datasets upload tests/data/img/caps.csv
    check 0 "^blue left$" "$B" --profile srv -m sm-jn generate --image tests/data/img/blue-left.png --seed 1 --temperature 0.1
    check 0 "^TRACE of one image and its text" "$B" --profile srv -m sm-jn trace --image tests/data/img/red-left.png --text "red"
    check 1 "row 2.*, image 'nope.png': no file " "$B" --profile srv -m sm-jn test "$T/jn-bad.csv"
    check 1 "the image is 8x8 (width x height), the model reads 4x4 (--resize fits it)" "$B" --profile srv -m sm-jn test tests/data/img/sizes/caps.csv
    check 1 "\"image\": the image is 8x8 .*(--resize fits it)" "$B" --profile srv -m sm-jn generate --image tests/data/img/sizes/red-left-8x8.png
    check 1 "the image is 8x8" "$B" --profile srv -m sm-jn train tests/data/img/caps.csv --val-file tests/data/img/sizes/caps.csv --epochs 1
    check 0 "accuracy  *[0-9.]*%" "$B" --profile srv -m sm-jn test tests/data/img/sizes/caps.csv --resize
    check 0 "^red left$" "$B" --profile srv -m sm-jn generate --image tests/data/img/sizes/red-left-8x8.png --resize --seed 1 --temperature 0.1
    check 0 "val accuracy" "$B" --profile srv -m sm-jn train tests/data/img/sizes/caps.csv --val-file tests/data/img/sizes/caps.csv --resize --epochs 1 --as sm-jn3
    check 1 "--resize is for the image of --image FILE" "$B" --profile srv -m sm-jn generate "red" --resize
    check 0 "Saved" "$B" --profile srv -m sm-jn save "$T/jn-srv.nmz"
    # an image out on the server: its images go with the CSV, the noise is drawn there, generate sends back a PNG
    check 0 "^Network: res 3x4x4$" "$B" --profile srv new 3x4x4 res\( 4:conv:k=3 3:conv:k=3 \) 3:out --seed 1 --name sm-den
    check 0 "val PSNR [0-9.]* dB" "$B" --profile srv -m sm-den train tests/data/img/caps.csv --val-file tests/data/img/caps.csv --noise 25 --epochs 2 --seed 2
    "$B" new 3x4x4 res\( 4:conv:k=3 3:conv:k=3 \) 3:out --seed 1 -o "$T/den0.nmz" >/dev/null 2>&1
    "$B" -m "$T/den0.nmz" train tests/data/img/caps.csv --val-file tests/data/img/caps.csv --noise 25 --epochs 2 --seed 2 -o "$T/den0.nmz" >/dev/null 2>&1
    "$B" -m "$T/den0.nmz" test tests/data/img/caps.csv --noise 25 --seed 3 >"$T/den-here.txt" 2>&1
    check 0 "$(sed -n 2p "$T/den-here.txt")" "$B" --profile srv -m sm-den test tests/data/img/caps.csv --noise 25 --seed 3   # the same draws there
    check 0 "^Wrote $T/den-srv.png (3x4x4)" "$B" --profile srv -m sm-den generate --image tests/data/img/red-left.png --out "$T/den-srv.png"
    "$B" -m "$T/den0.nmz" generate --image tests/data/img/red-left.png --out "$T/den-here.png" >/dev/null 2>&1
    check 0 "" cmp "$T/den-srv.png" "$T/den-here.png"   # the server's PNG, byte for byte the one made here
    check 0 '"history": \[{"epoch": 1, [^}]*"psnr": [0-9.]*, "val_psnr": [0-9.]*, .*"val_accuracy": null, "psnr": [0-9.]*, "val_psnr": [0-9.]*, "best_epoch"' \
        "$B" --json --profile srv -m sm-den train tests/data/img/caps.csv --val-file tests/data/img/caps.csv --noise 25 --epochs 1 --seed 2
    check 1 "needs --noise N" "$B" --profile srv -m sm-den test tests/data/img/caps.csv
    check 1 "trains on noisy copies" "$B" --profile srv -m sm-den train tests/data/img/caps.csv --epochs 1
    # a diffusion model on the server: the same draws (the command's --seed) and the same images as here
    check 0 "unpatch 3x4x4" "$B" --profile srv new "join( text 12 8:embed + image 3x4x4 8:patch:k=2 )" 8:attn=full 3:unpatch:k=2 3:out --diffusion --seed 1 --name sm-dif
    check 0 "Trained 2 epochs" "$B" --profile srv -m sm-dif train tests/data/img/caps.csv --val-file tests/data/img/caps.csv --epochs 2 --seed 2
    "$B" new "join( text 12 8:embed + image 3x4x4 8:patch:k=2 )" 8:attn=full 3:unpatch:k=2 3:out --diffusion --seed 1 -o "$T/dif0.nmz" >/dev/null 2>&1
    "$B" -m "$T/dif0.nmz" train tests/data/img/caps.csv --val-file tests/data/img/caps.csv --epochs 2 --seed 2 -o "$T/dif0.nmz" >/dev/null 2>&1
    "$B" -m "$T/dif0.nmz" test tests/data/img/caps.csv --seed 3 >"$T/dif-here.txt" 2>&1
    check 0 "$(sed -n 2p "$T/dif-here.txt")" "$B" --profile srv -m sm-dif test tests/data/img/caps.csv --seed 3   # the same draws there
    check 0 "^Wrote $T/dif-srv-2.png (3x4x4, seed 4, 5 steps, guidance 2)" "$B" --profile srv -m sm-dif generate "blue right" --out "$T/dif-srv-{n}.png" --steps 5 --guidance 2 --seed 4 --count 2
    "$B" -m "$T/dif0.nmz" generate "blue right" --out "$T/dif-here-{n}.png" --steps 5 --guidance 2 --seed 4 --count 2 >/dev/null 2>&1
    check 0 "" cmp "$T/dif-srv-2.png" "$T/dif-here-2.png"   # the server's PNG, byte for byte the one made here
    check 1 "draws its own" "$B" --profile srv -m sm-dif test tests/data/img/caps.csv --noise 25
    check 0 "^blue left$" "$B" -m "$T/jn-srv.nmz" generate --image tests/data/img/blue-left.png --seed 1 --temperature 0.1
    check 0 "Saved model sm-xor" "$B" --profile srv -m sm-xor save "$T/sm.nmz"
    check 0 "accuracy 100.0%" "$B" --profile local -m "$T/sm.nmz" test examples/xor.csv   # the server's file, here
    # save --no-optimizer, the option before or after the file: the server leaves the state out
    check 0 "without the optimizer state)" "$B" --profile srv -m sm-xor save --no-optimizer "$T/slim.nmz"
    check 0 "without the optimizer state)" "$B" --profile srv -m sm-xor save "$T/slim2.nmz" --no-optimizer
    check 0 "" cmp "$T/slim.nmz" "$T/slim2.nmz"
    check 0 "Saved" "$B" --profile local -m "$T/sm.nmz" save --no-optimizer "$T/slim-here.nmz"
    check 0 "" cmp "$T/slim.nmz" "$T/slim-here.nmz"   # the same bytes as a local save
    check 0 "smaller" sh -c "[ \$(wc -c <'$T/slim.nmz') -lt \$(wc -c <'$T/sm.nmz') ] && echo smaller"
    check 0 "accuracy 100.0%" "$B" --profile local -m "$T/slim.nmz" test examples/xor.csv
    check 1 "usage: save" "$B" --profile srv -m sm-xor save a b
    check 0 "Uploaded" "$B" --verbose --profile srv load "$T/reg.nmz"
    check 0 "accuracy n/a" "$B" --profile srv -m reg test "$T/reg.csv"
    check_not 0 "confusion" "$B" --profile srv -m reg test "$T/reg.csv"
    # studies on the server
    check 0 "^Network: " "$B" --profile srv new 2 6 1 --seed 3 --name sm-st --overwrite
    check 0 "3 datasets" "$B" --verbose --profile srv -m sm-st train "$T/m1.csv" "$T/m3.csv" "$T/m2.nmzd" --epochs 2 --shuffle-files --seed 2
    # float64 columns on a server: uploaded as they are, the windows scaled there from the exact prices
    check 0 "Uploaded" "$B" --verbose --profile srv load "$T/gw.nmz"
    check 0 "loss" "$B" --profile srv -m gw test "$T/gold64.nmzd" --inputs open..close --targets next --window 6 \
        --window-scale minmax --scale-targets same
    "$B" --profile srv -m gw test "$T/gold64.nmzd" --inputs open..close --targets next --window 6 --window-scale minmax \
        --scale-targets same 2>&1 | grep "^ *loss" >"$T/r_gold64"
    "$B" --profile srv -m gw test "$T/gold.csv" --inputs open..close --targets next --window 6 --window-scale minmax \
        --scale-targets same 2>&1 | grep "^ *loss" >"$T/r_gold"
    check 0 "loss" cat "$T/r_gold"
    check 0 "" cmp "$T/r_gold" "$T/r_gold64"   # the server's windows: the CSV's equal the float64 file's
    # compressed uploads: zstd when the server takes it; --no-compress and compress = no send it plain
    awk 'BEGIN { for (i = 0; i < 4000; i++) printf "%.3f,%.3f,%d\n", 2650 + (i % 97) * 0.013, 2649 + (i * 7 % 89) * 0.011, i % 3 }' >"$T/z1.csv"
    cp "$T/z1.csv" "$T/z2.csv"; echo "1.000,2.000,1" >>"$T/z2.csv"
    cp "$T/z1.csv" "$T/z3.csv"; echo "1.000,2.000,2" >>"$T/z3.csv"
    check 0 "sent zstd-compressed" "$B" --verbose --profile srv datasets upload "$T/z1.csv"
    # several files, two of them missing: the count of those uploaded (it was the count less the return code)
    check 1 "^1 of 3 file(s) on server" "$B" --profile srv datasets upload "$T/z1.csv" "$T/no-such-1.csv" "$T/no-such-2.csv"
    check_not 0 "file(s) on server" "$B" --profile srv datasets upload "$T/z1.csv"   # (one file, the server holds it already)
    check 1 "^error: unknown option '--as' for datasets upload" "$B" --profile srv datasets upload "$T/z1.csv" --as foo
    # the upload's figures inside the file's object, not loose in the array (invalid JSON before)
    check 0 '"datasets": \[{"file": "[^"]*z2\.csv", "upload_bytes": [0-9]*, "upload_wire_bytes": [0-9]*, "name": "[^"]*", "ok": true}\]' \
        "$B" --profile srv --json datasets upload "$T/z2.csv"
    check_not 0 "zstd" "$B" --profile srv --no-compress datasets upload "$T/z3.csv"
    { printf 'compress = no\n'; cat "$T/client.conf"; } >"$T/client-nz.conf"   # above every profile
    cp "$T/z1.csv" "$T/z4.csv"; echo "1.000,2.000,0" >>"$T/z4.csv"
    NEUROMZ_CLIENT_CONFIG="$T/client-nz.conf"
    check_not 0 "zstd" "$B" --profile srv datasets upload "$T/z4.csv"
    { printf 'compress = maybe\n'; cat "$T/client.conf"; } >"$T/client-bad.conf"
    NEUROMZ_CLIENT_CONFIG="$T/client-bad.conf"
    check 2 "compress is yes or no" "$B" --profile srv show server
    NEUROMZ_CLIENT_CONFIG="$T/client.conf"
    check 0 "Training model sm-st" "$B" --verbose --profile srv -m sm-st train @"$T/months.txt" --epochs 1 --lr-steps 0.1x1,0.01
    check 0 "Training model sm-st" "$B" --verbose --profile srv -m sm-st train "$T/m1.csv" --inputs a,b --targets y --epochs 1
    check 0 "^predict -> $T/rp.csv (" "$B" --profile srv -m sm-st predict --data "$T/m2.csv" --out "$T/rp.csv" --limit 5
    check 0 "Saved model sm-st" "$B" --profile srv -m sm-st save "$T/smst.nmz"
    check 0 "^predict -> $T/lp.csv (" "$B" --profile local -m "$T/smst.nmz" predict --data "$T/m2.csv" --out "$T/lp.csv" --limit 5
    check 0 "" cmp "$T/rp.csv" "$T/lp.csv"   # the server's rows are the program's, bit for bit
    check 0 "^test -> $T/rt.csv (" "$B" --profile srv -m sm-st test "$T/m1.csv" --out "$T/rt.csv"
    check 0 "Input importance" "$B" --profile srv -m sm-st show importance --data "$T/m1.csv" --repeats 2
    # the verdicts remotely: the same model, the same words
    check 0 "^Network: " "$B" --profile srv new 1 1 --loss mse --seed 2 --name sm-lin --overwrite
    check 0 "Training model sm-lin" "$B" --verbose --profile srv -m sm-lin train "$T/lin.csv" --epochs 100
    check 0 "below zero (shuffling it lowered the loss: the whole interval is under 0) in 1 group(s): x" \
        "$B" --profile srv -m sm-lin show importance --data "$T/inv.csv" --repeats 3
    check 0 '"verdict": "below_zero"' "$B" --json --profile srv -m sm-lin show importance --data "$T/inv.csv" --repeats 3
    # jobs without waiting, batches, deleting
    # --detach waits until the server has started the job, or it failed: then the failure at once, with its reason
    check 0 "^Job j[0-9]* (train) \(is running\|has succeeded\) on .*detached: .jobs wait" \
        "$B" --profile srv -m sm-st train "$T/m1.csv" --epochs 2 --detach
    JD=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "Job $JD (train of sm-st" "$B" --profile srv jobs wait "$JD"
    check 0 "^Job j[0-9]* (train of sm-st on [^)]*): Trained [0-9]* epoch" "$B" --profile srv jobs wait "$JD"   # train's line
    printf '1,2,3,4,5\n2,3,4,5,6\n' >"$T/fourcols.csv"
    check 1 "^error: job j[0-9]* (train) failed on .*has 4 input(s) and 1 target value(s) per sample, but the model has 2" \
        "$B" --profile srv -m sm-xor train "$T/fourcols.csv" --inputs 0-3 --targets 4 --detach
    check 0 "sm-xor .*made by j[0-9]" "$B" --profile srv models list   # the job that made it
    # a training plan, one job per file in order; status per stage
    check 0 "^Job j[0-9]* (train of sm-xor on xor-csv[^)]*): [A-Z]" "$B" --profile srv -m sm-xor train examples/xor.csv "$T/m1.csv" --inputs 0-1 --targets 2 --epochs 2 --stages
    # 2.2: the plan summed up when queued; a --val-file is every stage's; save=client chains on a stored model
    # (a second plan on the model: its stages go on at 3)
    check 0 "^Plan: 2 stages on model sm-xor (versions stage3 ... stage4), 2 epochs each, each from the one before; one learning-rate schedule" "$B" --profile srvc -m sm-xor train examples/xor.csv "$T/m1.csv" --inputs 0-1 --targets 2 --epochs 2 --stages --val-file examples/xor.csv
    cp "$T/out" "$T/plan.out"
    check 0 "^  validation: examples/xor.csv, the same for every stage" cat "$T/plan.out"
    check 0 '"validation": "xor-csv' "$B" --json --profile srv jobs show "$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')"
    check_not 0 "sm-xor\.j[0-9]" "$B" --profile srv models list
    check 0 "^  sm-xor  *server " "$B" --profile srv models list
    # 2.2: jobs wait MODEL follows the model's plan: a line a stage as it ends (its version, losses, time)
    # (an ended plan: its stages' lines)
    check 0 "^Network: " "$B" --profile srv new 2 4 1 --seed 1 --name sm-pw
    # both of the server's job slots (max_concurrent 2) held by long jobs on other models: the plan's first stage
    # queues, so its last stage waits, whatever the timing; then they are cancelled (the plan is not theirs)
    awk 'BEGIN { print "a,b,y"; for (i = 0; i < 20000; i++) printf "%d,%d,%d\n", i % 2, int(i / 2) % 2, (i + int(i / 2)) % 2 }' >"$T/pwbig.csv"
    PWB=
    for i in 1 2; do
        "$B" --profile srv new 2 4 1 --seed 1 --name "sm-pwb$i" >/dev/null 2>&1
        PWB="$PWB $("$B" --profile srv -m "sm-pwb$i" train "$T/pwbig.csv" --inputs 0-1 --targets 2 --epochs 10000 --batch 1 \
            --target-loss 0 --no-split --detach 2>/dev/null | awk '/^Job / {print $2; exit}')"
    done
    "$B" --profile srv -m sm-pw train examples/xor.csv "$T/m1.csv" examples/xor.csv --inputs 0-1 --targets 2 --epochs 2 \
        --stages --detach >"$T/pw.out" 2>&1
    check 0 "^Job j[0-9]* (train) is queued on .* (after j[0-9]*); detached" cat "$T/pw.out"   # a waiting stage: the job it runs after
    # jobs cancel A B of one model, both queued (the slots are held): A's cancel cancels B, which is reported as
    # cancelled already, not as a failure; jobs retry A B queues every job given, each reported
    "$B" --profile srv new 2 4 1 --seed 1 --name sm-cc >/dev/null 2>&1
    CC=
    for i in 1 2; do
        CC="$CC $("$B" --profile srv -m sm-cc train examples/xor.csv --inputs 0-1 --targets 2 --epochs 1 --detach 2>/dev/null |
            awk '/^Job / {print $2; exit}')"
    done
    CB=${CC##* }
    check 0 "^2 of 2 job(s) cancelled$" "$B" --profile srv jobs cancel $CC
    cp "$T/out" "$T/cc.out"
    check 0 "^Job $CB has already cancelled$" cat "$T/cc.out"
    check 0 "^2 of 2 job(s) retried$" "$B" --profile srv jobs retry $CC
    cp "$T/out" "$T/cr.out"
    for j in $CC; do check 0 "^Queued again: job $j:$" cat "$T/cr.out"; done
    check 0 '"cancelled": 2, "jobs": 2' "$B" --json --profile srv jobs cancel $CC
    check 1 "^1 of 2 job(s) retried$" "$B" --profile srv jobs retry j999999 $CB   # the one refused, the next one retried
    cp "$T/err" "$T/cr.err"
    check 0 "no job j999999" cat "$T/cr.err"
    check_not 0 "not_found" cat "$T/cr.err"
    check 0 "^Cancelling job $CB:$" "$B" --profile srv jobs cancel $CB
    # jobs cancel A B: every job given, each reported; non-zero while one is still queued or running
    check 0 "^2 of 2 job(s) cancelled$" "$B" --profile srv jobs cancel $PWB
    cp "$T/out" "$T/pwc.out"
    for j in $PWB; do check 0 "^Cancelling job $j:$" cat "$T/pwc.out"; done
    "$B" --profile srv jobs wait $PWB >/dev/null 2>&1   # (cancelled: their slots free)
    check 0 "^2 of 2 job(s) cancelled$" "$B" --profile srv jobs cancel $PWB   # cancelled already: counted so
    cp "$T/out" "$T/pwc2.out"
    for j in $PWB; do check 0 "^Job $j has already cancelled$" cat "$T/pwc2.out"; done
    check 0 '"cancelled": 2, "jobs": 2' "$B" --json --profile srv jobs cancel $PWB
    check 0 "^  stage 3/3  j[0-9]*  *sm-pw@stage3  *succeeded  loss [0-9.e-]*  [0-9.]*s$" "$B" --profile srv jobs wait sm-pw
    cp "$T/out" "$T/pwait.out"
    check 0 "^Plan of model sm-pw on .*: 3 stages (batch b[0-9]*), [0-3] done" cat "$T/pwait.out"
    check 0 "^  stage 1/3  j[0-9]*  *sm-pw@stage1  *succeeded" cat "$T/pwait.out"
    check 0 "^Plan of model sm-pw on .*: 3 stages (batch b[0-9]*), 3 done" "$B" --profile srv jobs wait sm-pw
    check 0 "^Model sm-none on .*: no job running or waiting" "$B" --profile srv jobs wait sm-none
    check 0 "Deleted model sm-pw" "$B" --profile srv models delete sm-pw --yes
    # 2.2: models copy: a version as a new, trainable model; locally a file
    check 0 "^Copied sm-xor@stage2 to the new model sm-copy on " "$B" --profile srv models copy sm-xor@stage2 sm-copy
    check 0 "^Trained" "$B" --profile srv -m sm-copy train examples/xor.csv --inputs 0-1 --targets 2 --epochs 1
    check 1 "exists.*overwrite" "$B" --profile srv models copy sm-xor sm-copy
    check 0 "^Copied" "$B" --profile srv models copy sm-xor sm-copy --overwrite
    check 1 "read-only" "$B" --profile srv models copy sm-xor sm-copy@x
    check 0 "Deleted model sm-copy" "$B" --profile srv models delete sm-copy --yes
    # 2.2: models grow on the server: the same test loss and names, a new version; --as a new model; refusals
    check 0 "^text 16 -> embed 16 -> block 16 -> block 16 -> out 96 " "$B" --profile srv new text 16 16:embed 16 16 96:out --vocab ascii --items --seed 42 --name sm-gr
    check 0 "^Trained" "$B" --profile srv -m sm-gr train examples/names_en.txt --limit 300 --epochs 2
    "$B" --profile srv -m sm-gr test examples/names_en.txt --limit 300 2>&1 | grep -o "loss [0-9.e-]*" >"$T/sgr-t1"
    "$B" --profile srv -m sm-gr generate --seed 7 --count 3 2>&1 | grep -v "generated on" >"$T/sgr-g1"
    check 0 "^Model sm-gr: 2 blocks added, version [0-9]* on " "$B" --profile srv models grow sm-gr --add 2
    cp "$T/out" "$T/sgr.out"
    check 0 "^text 16 -> embed 16 -> block 16 x4 -> out 96 " cat "$T/sgr.out"
    "$B" --profile srv -m sm-gr test examples/names_en.txt --limit 300 2>&1 | grep -o "loss [0-9.e-]*" >"$T/sgr-t2"
    "$B" --profile srv -m sm-gr generate --seed 7 --count 3 2>&1 | grep -v "generated on" >"$T/sgr-g2"
    check 0 "" cmp "$T/sgr-t1" "$T/sgr-t2"
    check 0 "" cmp "$T/sgr-g1" "$T/sgr-g2"
    check 0 "^Model sm-gr2: sm-gr with 1 block added, on " "$B" --profile srv -m sm-gr models grow --add 1 --as sm-gr2
    cp "$T/out" "$T/sgr.out"
    check 0 "block 16 x5 " cat "$T/sgr.out"
    check 1 "already\|exists\|conflict" "$B" --profile srv models grow sm-gr --add 1 --as sm-gr2
    check 1 "no Transformer blocks" "$B" --profile srv models grow sm-xor --add 1
    check 1 "^error: --add N: the blocks to add, 1 or more, not '0'$" "$B" --profile srv models grow sm-gr --add 0
    check 0 "^Trained" "$B" --profile srv -m sm-gr2 train examples/names_en.txt --limit 300 --epochs 1
    check 0 "Deleted model sm-gr2" "$B" --profile srv models delete sm-gr2 --yes
    check 0 "Deleted model sm-gr" "$B" --profile srv models delete sm-gr --yes
    # 2.2: a window option without --window, on the server
    for c in "train examples/xor.csv --epochs 1" "test examples/xor.csv" "predict --data examples/xor.csv" "show sample 1 --data examples/xor.csv"; do
        check 1 "^error: --series needs --window N$" "$B" --profile srv -m sm-xor $c --inputs 0-1 --targets 2 --series 0
    done
    check 0 "^Copied $T/xor.nmz to the new model $T/xc.nmz$" "$B" --profile local models copy "$T/xor.nmz" "$T/xc.nmz"
    check 1 "exists (--overwrite replaces it)" "$B" --profile local models copy "$T/xor.nmz" "$T/xc.nmz"
    check 0 "^Network " "$B" --profile local -m "$T/xc.nmz" show
    check 0 "^  2/2 *j[0-9]* *train *sm-xor@stage2 .*succeeded *done in [0-9.]*s$" "$B" --profile srv status sm-xor
    # (round 6a) the stages' metrics as a file: CSV and JSON
    check 0 "^sm-xor: [0-9]* stages, [0-9]* epoch rows" "$B" --profile srv status sm-xor --export "$T/sx-metrics.csv"
    check 0 "^stage,job,version,dataset,epoch,loss,accuracy,val_loss,val_accuracy,learning_rate,elapsed_s,improved" head -1 "$T/sx-metrics.csv"
    check 0 ",sm-xor@stage[0-9]*," cat "$T/sx-metrics.csv"
    check 0 "" "$B" --profile srv status sm-xor --export "$T/sx-metrics.json"
    check 0 '"stages": \[' cat "$T/sx-metrics.json"
    check 0 "" python3 -c "import json,sys; json.load(open(sys.argv[1]))" "$T/sx-metrics.json"
    check 0 "^stage,job" "$B" --profile srv status sm-xor --export - --format csv
    check 1 "^error: --format is csv or json" "$B" --profile srv status sm-xor --export - --format xml
    check 1 "--json's answer uses" "$B" --json --profile srv status sm-xor --export -
    check 0 '"stages": \[{"job": ' "$B" --json --profile srv status sm-xor
    check 1 "is a neuromz-server's command" "$B" --profile local status x
    # (round 5e) the deletes are a server's: locally they say so, and that no file here is deleted
    check 1 "^note: here a model is a .nmz file and a dataset a file of yours: this program deletes no file" "$B" --profile local models delete "$T/x.nmz" --yes
    check 1 "^error: .datasets truncate. is a neuromz-server's command; this is local mode" "$B" --profile local datasets truncate --yes
    # saved versions: each stage's, --as, read-only, usable while the model trains
    check 0 "sm-xor@stage2 .*made by j[0-9]" "$B" --profile srv models list
    check_not 0 "saved as" "$B" --profile srv status sm-xor   # the version column says it
    check 0 "^Trained" "$B" --profile srv -m sm-xor train examples/xor.csv --inputs 0-1 --targets 2 --epochs 1 --label best
    check 0 "^Tested on" "$B" --profile srv -m sm-xor@best test examples/xor.csv --inputs 0-1 --targets 2
    # show: the model's name on the server, its version and its saved versions
    check 0 "^Model sm-xor on server [^ ]* in project [^,]*, version [0-9]*$" "$B" --profile srv -m sm-xor show
    check 0 "^  saved versions  .*sm-xor@best (v1)" "$B" --profile srv -m sm-xor show
    check 0 "^Model sm-xor@best (a saved version of sm-xor, read-only) on server " "$B" --profile srv -m sm-xor@best show
    check 1 "is a saved version" "$B" --profile srv -m sm-xor@best train examples/xor.csv --epochs 1
    check 1 "\"labels\": 3 for a plan of 2 stages" "$B" --profile srv -m sm-xor train examples/xor.csv "$T/m1.csv" --stages --label a,b,c
    check 1 "give --stages too" "$B" --profile srv -m sm-xor train examples/xor.csv --label a,b
    # 2.2: data larger than the server's limits (split_rows 200 here) cut into parts and trained as a chain; a folder;
    # --no-split; --sample, test --batch, --accumulate on a server
    awk 'BEGIN { print "x1,x2,xor"; for (i = 0; i < 500; i++) print i % 2 "," int(i / 2) % 2 "," (i % 2 + int(i / 2) % 2) % 2 }' >"$T/x500.csv"
    check 0 "^17 parameters" "$B" --profile srv new 2 4 1 --name sm-split
    check 0 "^  split: x500-csv.* into 3 parts" "$B" --profile srv -m sm-split train "$T/x500.csv" --epochs 1
    cp "$T/out" "$T/split.out"
    check 0 "^Plan: 3 stages on model sm-split (versions stage1 ... stage3)" cat "$T/split.out"
    check 0 "sm-split@stage3 .*made by j[0-9]" "$B" --profile srv models list
    check 0 "^Trained" "$B" --profile srv -m sm-split train "$T/x500.csv" --epochs 1 --no-split
    mkdir -p "$T/fold" && cp examples/xor.csv "$T/fold/a.csv" && cp examples/xor.csv "$T/fold/b.csv"
    check 0 "^Plan: 2 stages on model sm-split (versions stage4 ... stage5)" "$B" --profile srv -m sm-split train "$T/fold" --epochs 1 --stages
    check 0 "stage 2 of 2 of its plan" "$B" --profile srv jobs show "$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')"
    check 0 ", batch 2 x 2 = 4 an update" "$B" --profile srv -m sm-split train examples/xor.csv --epochs 1 --batch 2 --accumulate 2
    check 0 "^Tested on" "$B" --profile srv -m sm-split test examples/xor.csv --batch 2
    check 1 "the version's label is a name (letters, digits, . _ -), not 'a b'" "$B" --profile srv -m sm-xor train examples/xor.csv --label 'a b'
    # --as NAME: a copy trained, the model left as it was; NAME taken: conflict
    check 0 "^Model sm-xas: a copy of sm-xor, trained by job j[0-9]" "$B" --profile srvc -m sm-xor train examples/xor.csv --inputs 0-1 --targets 2 --epochs 1 --as sm-xas
    check 0 "^  sm-xas  *client " "$B" --profile srv models list
    check 1 "sm-xas" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 1 --as sm-xas
    check 1 '"code": "conflict"' "$B" --json --profile srv -m sm-xor train examples/xor.csv --epochs 1 --as sm-xas
    check 1 "--as NAME trains a copy of a server.s model" "$B" -m "$T/reg.nmz" train examples/xor.csv --as x
    check 0 "Deleted model sm-xas" "$B" --profile srv models delete sm-xas --yes
    # status MODEL: not the jobs of a model of that name deleted since (jobs show says so)
    check 0 "^17 parameters" "$B" --profile srv new 2 4 1 --name sm-gone
    check 0 "^Trained" "$B" --profile srv -m sm-gone train examples/xor.csv --epochs 1
    JG=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "Deleted model sm-gone" "$B" --profile srv models delete sm-gone --yes
    check 0 "^17 parameters" "$B" --profile srv new 2 4 1 --name sm-gone
    check 0 "^Model sm-gone on server .*: 0 jobs" "$B" --profile srv status sm-gone
    check 0 "model sm-gone: deleted (or replaced) since" "$B" --profile srv jobs show "$JG"
    check 0 "Deleted model sm-gone" "$B" --profile srv models delete sm-gone --yes
    check 0 "Deleted model sm-xor@best" "$B" --profile srv models delete sm-xor@best --yes
    # --latest goes back to the newest version (which stays); NAME deletes the model with its versions (below)
    check 0 "Model sm-xor now continues from sm-xor@stage4" "$B" --profile srv models delete --latest sm-xor --yes
    check 0 '"restored": \[{"model": "sm-xor", "from": "sm-xor@stage4"' "$B" --json --profile srv models delete --latest sm-xor --yes
    check 0 "sm-xor@stage2" "$B" --profile srv models list
    check 1 "not a saved version" "$B" --profile srv models delete --latest sm-xor@stage1 --yes
    # names: new --name makes a server model whatever the profile's save; models rename takes the versions along
    check 0 "^17 parameters" "$B" --profile srvc new 2 4 1 --name sm-named
    check 0 "^  sm-named  *server " "$B" --profile srv models list
    CM=$("$B" --json --profile srvc new 2 4 1 2>/dev/null | sed -n 's/.*"name": "\([^"]*\)".*/\1/p')
    check 0 "^  $CM  *client " "$B" --profile srv models list
    check 0 "^Trained" "$B" --profile srvc -m "$CM" train examples/xor.csv --epochs 1 --label stage1
    check 0 "^Renamed model $CM to sm-renamed on .*, with its 1 saved version (sm-renamed@stage1); stored on the server" \
        "$B" --profile srv models rename "$CM" sm-renamed
    check 0 "^  sm-renamed@stage1  *server " "$B" --profile srv models list
    check 0 "^  sm-renamed  *server " "$B" --profile srv models list
    check_not 0 "$CM" "$B" --profile srv models list
    check 1 "sm-named" "$B" --profile srv models rename sm-renamed sm-named
    check 1 '"code": "conflict"' "$B" --json --profile srv models rename sm-renamed sm-named
    check 1 "not a saved version\|the versions go with their model\|the versions go with it" "$B" --profile srv models rename sm-renamed@stage1 x
    check 0 '"renamed": \[' "$B" --json --profile srv models rename sm-renamed sm-renamed2
    # the session's model follows its rename (a version: its new name, so training it is refused by that name)
    check 1 "sm-renamed3@stage1 is a saved version" sh -c "printf 'load sm-renamed2@stage1\nmodels rename sm-renamed2 sm-renamed3\ntrain examples/xor.csv --epochs 1\n' | '$B' --profile srv 2>&1"
    check 0 "Deleted model sm-renamed3" "$B" --profile srv models delete sm-renamed3 sm-named --yes
    # the queue: a long job, one behind it on the same model; pause, move, resume, cancel
    awk 'BEGIN { for (i = 0; i < 16000; i++) printf "%d,%d,%d\n", int(i / 2) % 2, i % 2, (int(i / 2) + i) % 2 }' > "$T/qbig.csv"
    "$B" --profile srv -m sm-xor train "$T/qbig.csv" --inputs 0-1 --targets 2 --epochs 10000 --target-loss 0 --no-split --detach >/dev/null 2>&1
    "$B" --profile srv -m sm-xor train examples/xor.csv --inputs 0-1 --targets 2 --epochs 1 --detach >/dev/null 2>&1
    QB=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    QA=$("$B" --profile srv jobs list --limit 2 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {n++; if (n == 2) {print $1; exit}}')
    check 0 "^Paused job $QB" "$B" --profile srv jobs pause "$QB"
    check 0 "$QB  *train  *queued  *paused " "$B" --profile srv jobs queue
    check 0 "paused: .jobs resume $QB" "$B" --profile srv jobs show "$QB"
    check 0 "^Moved job $QB first" "$B" --profile srv jobs move "$QB" --first
    check 1 "jobs move ID --first" "$B" --profile srv jobs move "$QB"
    check 0 "^Resumed job $QB" "$B" --profile srv jobs resume "$QB"
    check 1 "not paused" "$B" --profile srv jobs resume "$QB"
    check 1 "^1 of 2 job(s) cancelled$" "$B" --profile srv jobs cancel j999999 "$QA"   # the one refused, the next one cancelled
    cp "$T/out" "$T/qac.out"
    cp "$T/err" "$T/qac.err"
    check 0 "^Cancelling job $QA:$" cat "$T/qac.out"
    check 0 "no job j999999" cat "$T/qac.err"
    "$B" --profile srv jobs wait "$QB" >/dev/null 2>&1
    check 1 "only a waiting job is paused" "$B" --profile srv jobs pause "$QA"
    # AUC per bce output, checkpoints, the history in jobs show --json
    awk 'BEGIN { for (i = 0; i < 200; i++) { a = (i * 37 % 100) / 100; b = (i * 61 % 100) / 100; printf "%.2f,%.2f,%d,%d\n", a, b, (a + b > 1), (i % 3 == 0) } }' > "$T/bce.csv"
    "$B" new 2 8 2 --loss bce --seed 1 -o "$T/bce.nmz" >/dev/null 2>&1
    check 0 "^  AUC per output (validation): 1 [01]\.[0-9]* 2 " "$B" -m "$T/bce.nmz" train "$T/bce.csv" --inputs 0-1 --targets 2-3 --epochs 5 --lr 0.05 --val 0.2
    # on a server too: each bce output's accuracy; predict reads the inputs only; classes by name; importance's
    # ranking from jobs output; jobs prune
    "$B" --profile srv new 2 4 2:linear --loss bce --seed 1 --name sm-b2 >/dev/null 2>&1
    check 0 "^  accuracy per output (p >= 0.5, validation): 1 " "$B" --profile srv -m sm-b2 train "$T/b2.csv" --val-file "$T/b2.csv" --epochs 2
    check 0 "^  accuracy per output (p >= 0.5, " "$B" --profile srv -m sm-b2 test "$T/b2.csv"
    "$B" --profile srv new 2 4 1 --name sm-f4 >/dev/null 2>&1
    check 0 "^out0$" "$B" --profile srv -m sm-f4 predict --data "$T/f4.csv" --inputs a,b --out -
    "$B" --profile srv new 2 8:relu 3:softmax --seed 1 --name sm-cls >/dev/null 2>&1
    check 0 "accuracy 100.0%" "$B" --profile srv -m sm-cls train "$T/cls-a.csv" --epochs 200
    check 0 "accuracy 100.0%" "$B" --profile srv -m sm-cls test "$T/cls-b.csv"
    check 1 "class 'fox' is not one of the model's 3 classes" "$B" --profile srv -m sm-cls test "$T/cls-f.csv"
    JI=$("$B" --profile srv -m sm-cls show importance --data "$T/cls-a.csv" --repeats 2 --detach 2>&1 | grep -o 'j[0-9][0-9]*' | head -1)
    check 0 "^  Input importance on" "$B" --profile srv jobs wait "$JI"
    check 0 "^Input importance on" "$B" --profile srv jobs output "$JI"
    check 1 "not a file: drop --out" "$B" --profile srv jobs output "$JI" --out "$T/imp.txt"
    check 0 "^Would delete [1-9][0-9]* finished job" "$B" --profile srv jobs prune --model sm-cls --dry-run
    check 0 "^Deleted [1-9][0-9]* finished job" "$B" --profile srv jobs prune --model sm-cls
    check_not 0 " sm-cls " "$B" --profile srv jobs list --limit 200
    check 1 "--older-than takes an age" "$B" --profile srv jobs prune --older-than 3x
    check 0 "^  checkpoint: .*bce\.checkpoint\.nmz, the model at batch [0-9]* of [0-9]* in epoch 2 (written again every 2 epochs" "$B" -m "$T/bce.nmz" train "$T/bce.csv" --inputs 0-1 --targets 2-3 --epochs 2 --checkpoint-every 2
    check 0 "^Network" "$B" -m "$T/bce.checkpoint.nmz" show
    check 1 "--checkpoint-every" "$B" -m "$T/bce.nmz" train "$T/bce.csv" --checkpoint-every 2x
    check 0 "(kept epoch [0-9]*)" "$B" -m "$T/bce.nmz" train "$T/bce.csv" --inputs 0-1 --targets 2-3 --epochs 3 --val 0.2
    # ~ in paths: ~/x, @~/list (and ~ in the list's lines), also quoted (as the shell does unquoted)
    printf '~/bce.csv\n' > "$T/home-list.txt"
    check 0 "^Network" env HOME="$T" USERPROFILE="$T" "$B" -m '~/bce.nmz' show # Windows: ~ is USERPROFILE
    check 0 "^Trained 1 epoch" env HOME="$T" USERPROFILE="$T" MSYS_NO_PATHCONV=1 "$B" -m '~/bce.nmz' train '@~/home-list.txt' --inputs 0-1 --targets 2-3 --epochs 1 --val-file '~/bce.csv'
    # generation past the window is said first; Ctrl-C stops a generation, here and on a server, not the program
    "$B" new text 16 8:embed 8:heads=2 96:out --vocab ascii --seed 1 -o "$T/gw16.nmz" >/dev/null 2>&1
    check 0 "goes past the model's context window (16 positions)" "$B" -m "$T/gw16.nmz" generate ab --length 40 --end ""
    check_not 0 "context window" "$B" -m "$T/gw16.nmz" generate ab --length 4 --end ""
    check 0 '"window": 16' "$B" --json -m "$T/gw16.nmz" generate ab --length 40 --end ""
    if [ "$can_sigint" = 1 ]; then
        check 0 "^Stopped (Ctrl-C)" sigint_after 2 "$B" -m "$T/gw16.nmz" generate ab --length 1000000 --end ""
        check 0 "Uploaded" "$B" --verbose --profile srv load "$T/gw16.nmz"
        check 0 "goes past the model's context window (16 positions)" "$B" --profile srv -m gw16 generate ab --length 40 --end ""
        check 0 "^Stopped (Ctrl-C)" sigint_after 2 "$B" --profile srv -m gw16 generate ab --length 1000000 --end ""
        check 0 "^Stopped (Ctrl-C)" sigint_after 2 "$B" --profile srv -m gw16 generate ab --length 1000000 --end "" --count 2
        check 0 "^ab" "$B" --profile srv -m gw16 generate ab --length 3 --end ""
        check 0 "Deleted model gw16" "$B" --profile srv models delete gw16 --yes
    fi
    check 0 "^  AUC per output (validation)" "$B" --profile srv -m "$T/bce.nmz" train "$T/bce.csv" --inputs 0-1 --targets 2-3 --epochs 4 --val 0.2 --checkpoint-every 2
    JC=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "checkpoint: bce@checkpoint (epoch 4)" "$B" --profile srv jobs show "$JC"
    check 0 '"history": \[{"epoch": 1' "$B" --json --profile srv jobs show "$JC"
    check 0 '"val_auc": \[' "$B" --json --profile srv jobs show "$JC"
    # save streams the model into FILE.part and names it FILE when whole; a part left by a broken download is
    # resumed, and one of other content is found by the hash and downloaded again from the start
    check 0 "^Saved model sm-xor to " "$B" --profile srv -m sm-xor save "$T/sx1.nmz"
    check 1 "" test -e "$T/sx1.nmz.part"
    head -c 40 "$T/sx1.nmz" >"$T/sx2.nmz.part"
    check 0 "resuming the download of sm-xor at 0.0 MiB" "$B" --profile srv -m sm-xor save "$T/sx2.nmz"
    check 0 "" cmp "$T/sx1.nmz" "$T/sx2.nmz"
    head -c 40 /dev/zero >"$T/sx3.nmz.part"
    check 0 "held part of another version of the model: downloading it from the start" "$B" --profile srv -m sm-xor save "$T/sx3.nmz"
    check 0 "" cmp "$T/sx1.nmz" "$T/sx3.nmz"
    # storage against the quota, a user's quota, the same file under another name not uploaded again
    check 0 "^Storage of admin on server .*: .* (no quota: the disk is the limit), .* free on the server's disk" "$B" --profile srv show storage
    check 0 "^  models  .*(every version" "$B" --profile srv show storage
    check 0 "^  unfinished uploads  .*(deleted 24 hours after their last bytes)" "$B" --profile srv show storage
    check 0 "^  import files  " "$B" --profile srv show storage
    check 0 '"uploads": [0-9]*, "imports": [0-9]' "$B" --json --profile srv show storage
    check 0 "^  model  *default  *sm-xor " "$B" --profile srv show storage --detail
    check 0 '"quota_mb": 0' "$B" --json --profile srv show storage
    check 0 "quota_mb" "$B" --profile srv user quota admin 500
    check 0 "of 500 MiB" "$B" --profile srv show storage
    awk 'BEGIN { for (i = 0; i < 200000; i++) print i "," i % 7 "," i % 3 }' >"$T/big.csv"   # about 2 MiB
    check 0 "quota_mb" "$B" --profile srv user quota admin 1
    check 1 "admin's quota" "$B" --profile srv datasets upload "$T/big.csv"
    check 1 '"code": "quota_exceeded"' "$B" --json --profile srv datasets upload "$T/big.csv"
    check 0 "quota_mb" "$B" --profile srv user quota admin inherit
    check 1 "is a server's" "$B" --profile local show storage
    cp examples/xor.csv "$T/xor-again.csv"
    check 0 "holds this file already: no upload" "$B" --verbose --profile srv -m sm-xor train "$T/xor-again.csv" --inputs 0-1 --targets 2 --epochs 1
    # several validation files on a server: one dataset each; presets are local files, also with a server profile
    check 0 "after 1 epoch.*, val [0-9]" "$B" --profile srv -m sm-xor train examples/xor.csv --inputs 0-1 --targets 2 --epochs 1 --val-file examples/xor.csv --val-file examples/xor.csv   # the server joins them
    "$B" --profile srv new 2 32:relu 32:relu 1 --seed 1 --name sm-c1 --overwrite >/dev/null 2>&1   # a server job's warnings
    check 0 "^warning: [0-9]* of 64 relu units output 0 for every sample" "$B" --profile srv -m sm-c1 train "$T/c1.csv" --epochs 20 --lr 5
    check 0 '"code": "dead_units"' "$B" --json --profile srv jobs show "$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')"
    check 0 "Deleted model sm-c1" "$B" --profile srv models delete sm-c1 --yes
    check 0 "^Presets (" "$B" --profile srv preset list
    # tags, jobs list --tag, jobs show --follow
    check 0 "detached" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 1 --tag exp-1 --tag night --detach
    # (2.3.0: a 5th --tag is refused, not dropped, by a server before no-fixed-limits (PROTOCOL.md: at most 4 of 24); a
    # newer one takes any number of any length (round 5c)
    T30=tttttttttttttttttttttttttttttt
    if "$B" --json --profile srv show server --full 2>/dev/null | grep -q '"no-fixed-limits"'; then
        check 0 "detached" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 1 --tag a --tag b --tag c --tag d --tag e --tag "$T30" --detach
        check 0 "tags: a,b,c,d,e,$T30$" "$B" --profile srv jobs show "$("$B" --profile srv jobs list --tag e 2>/dev/null | awk '/^  j[0-9]/ {print $1; exit}')"
        check 0 "^Model sm-x$T30$T30$T30: a copy of sm-xor" "$B" --profile srvc -m sm-xor train examples/xor.csv --epochs 1 --as "sm-x$T30$T30$T30"
    else
        check 1 "^error: server 127.0.0.1:[0-9]*: --tag: 5 tags, more than the server at 127.0.0.1:[0-9]* (.*) takes (at most 4 tags on a job): the server does not have the capability no-fixed-limits$" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 1 --tag a --tag b --tag c --tag d --tag e
        check 1 "\--tag '$T30' has 30 characters, more than the server .* (a tag of at most 24 characters)" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 1 --tag "$T30"
        check 1 "\--as 'sm-x$T30$T30$T30' has 94 characters, more than the server .* (a name of at most 64 characters)" "$B" --profile srvc -m sm-xor train examples/xor.csv --epochs 1 --as "sm-x$T30$T30$T30"
    fi
    check 0 "tagged night" "$B" --profile srv jobs list --tag night
    check_not 0 "sm-xor" "$B" --profile srv jobs list --tag nothing-such
    JF=$("$B" --profile srv jobs list --tag exp-1 2>/dev/null | awk '/^  j[0-9]/ {print $1; exit}')
    check 0 "tags: exp-1,night$" "$B" --profile srv jobs show "$JF"   # (the list: one line a job)
    check 0 "^Job $JF (train of sm-xor" "$B" --profile srv jobs show "$JF" --follow
    check 1 "a tag is a name" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 1 --tag 'bad tag'
    check 1 "are for the commands that run as jobs" "$B" --profile srv models list --tag x
    check 0 '"detached": true' "$B" --json --profile srv -m sm-st predict --data "$T/m2.csv" --detach
    check 0 "Created batch" "$B" --profile srv batch create smoke2
    BE=$("$B" --profile srv batch list 2>/dev/null | awk '$1 ~ /^b[0-9]+$/ {print $1; exit}')
    check 0 "Created batch" "$B" --profile srv batch create smoke
    check 1 "a batch of 100000 jobs does not fit: [0-9]* fit now" "$B" --profile srv batch create whole --jobs 100000   # refused whole, never half submitted
    # (round 5d) --jobs past the old 100000: the server's queue decides (queue_full, naming how many fit); an older server
    # (without no-fixed-limits) is told nothing: the client refuses it as that server would
    if "$B" --json --profile srv show server --full 2>/dev/null | grep -q '"no-fixed-limits"'; then
        check 1 "a batch of 3000000000 jobs does not fit: [0-9]* fit now" "$B" --profile srv batch create whole --jobs 3000000000
    else
        check 1 "^error: server 127.0.0.1:[0-9]*: --jobs 3000000000, more than the server at 127.0.0.1:[0-9]* (.*) takes (a batch of 100000 jobs at most): the server does not have the capability no-fixed-limits$" "$B" --profile srv batch create whole --jobs 3000000000
    fi
    check 1 "^error: --jobs N: the number of jobs the batch will have, 1 or more, not '0'$" "$B" --profile srv batch create whole --jobs 0
    BD=$("$B" --profile srv batch list 2>/dev/null | awk '$1 ~ /^b[0-9]+$/ {print $1; exit}')
    # batch show B1 B2: every batch given, each reported; non-zero when one is refused
    check 0 "^2 of 2 batch(es) shown$" "$B" --profile srv batch show "$BD" "$BE"
    cp "$T/out" "$T/bs.out"
    for b in "$BD" "$BE"; do check 0 "^Batch $b on " cat "$T/bs.out"; done
    check 1 "^1 of 2 batch(es) shown$" "$B" --profile srv batch show b999999 "$BE"
    check 0 '"shown": 2, "batches": 2' "$B" --json --profile srv batch show "$BD" "$BE"
    check 0 "Deleted batch $BE" "$B" --profile srv batch delete "$BE"
    check 0 "in batch $BD" "$B" --profile srv -m sm-st test "$T/m1.csv" --detach --queue-batch "$BD"
    JT=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "loss " "$B" --profile srv jobs wait "$JT"
    check 0 "^out0,target0" "$B" --profile srv jobs output "$JT"
    check 0 "^jobs output -> $T/jo.csv (" "$B" --profile srv jobs output "$JT" --out "$T/jo.csv"   # one line
    check 0 "1 with state succeeded in batch $BD" "$B" --profile srv jobs list --state succeeded --queue-batch "$BD"
    check 0 "^  $JT  *[a-z]*  *succeeded  *done in " "$B" --profile srv jobs list
    check 0 "mini-batches" "$B" --profile srv show progress-status
    check 0 "Deleted batch $BD and its 1 job" "$B" --profile srv batch delete "$BD"
    check 0 "Deleted job $JD" "$B" --profile srv jobs delete "$JD"
    check 1 "no job $JD" "$B" --profile srv jobs show "$JD"
    check 1 "for the commands that run as jobs" "$B" --profile srv -m sm-st predict 0.5 0.25 --detach
    # a batch past the queue's limits is taken whole, the rest held: two workers run two long
    # jobs, one waits in the queue (max_queued_jobs 1), the fourth is held whatever the timing.
    # The jobs train on 6,000 rows, minutes per job: none ends before the batch is cancelled
    # (on 60 rows a fast machine finished one in a few seconds, and the held job took its place)
    awk 'BEGIN { print "a,b,y"; for (i = 0; i < 6000; i++) { a = (i % 97) / 97; b = (i % 89) / 89
        printf "%.4f,%.4f,%.4f\n", a, b, 0.5 * a - 0.3 * b } }' >"$T/hold.csv"
    check 0 "max_queued_jobs" "$B" --profile srv settings set max_queued_jobs 1 --user admin
    check 0 "Created batch" "$B" --profile srv batch create held
    BH=$("$B" --profile srv batch list 2>/dev/null | awk '$1 ~ /^b[0-9]+$/ {print $1; exit}')
    for k in 1 2 3 4; do
        "$B" --profile srv new 2 6 1 --seed $k --name "sm-h$k" --overwrite >/dev/null 2>&1
        [ $k -lt 4 ] && "$B" --profile srv -m "sm-h$k" train "$T/hold.csv" --epochs 10000 --batch 1 --target-loss 0 \
            --no-split --detach --queue-batch "$BH" >/dev/null 2>&1
    done
    check 0 "is held on .*, in batch $BH (for room in the queue" "$B" --profile srv -m sm-h4 train "$T/hold.csv" \
        --epochs 10000 --batch 1 --target-loss 0 --no-split --detach --queue-batch "$BH"
    JH=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "waiting for room in the queue" "$B" --profile srv jobs show "$JH"
    check 0 " held " "$B" --profile srv jobs list --state held
    check 0 "held for room in the queue" "$B" --profile srv batch show "$BH"
    check 0 "held for room in the queue" "$B" --profile srv show progress-status
    check 1 "^1 of 2 batch(es) cancelled$" "$B" --profile srv batch cancel "$BH" b999999   # each one given
    cp "$T/out" "$T/bc.out"
    check 0 "Cancelled the queued and running jobs of batch $BH" cat "$T/bc.out"
    check 0 "cancelled" "$B" --profile srv jobs show "$JH"
    check 0 "max_queued_jobs" "$B" --profile srv settings set max_queued_jobs inherit --user admin
    check 0 "build " "$B" --profile srv show server   # its build
    # data without a job: names printed, and taken by the job commands
    check 0 "^Dataset m1-csv-" "$B" --profile srv datasets upload "$T/m1.csv"
    check 0 "3 of 3 file(s)" "$B" --profile srv datasets upload "$T/m*.csv"
    check 0 '"datasets": \[{"file": ' "$B" --json --profile srv datasets upload @"$T/months.txt"
    DS1=$("$B" --profile srv datasets upload "$T/m1.csv" 2>/dev/null | awk '/^Dataset/ {sub(":", "", $2); print $2; exit}')
    check 0 "Training model sm-st" "$B" --verbose --profile srv -m sm-st train "$DS1" --epochs 1
    check 0 "Tested on $DS1" "$B" --profile srv -m sm-st test "$DS1"
    check 1 "no dataset of that name on the server" "$B" --profile srv -m sm-st test no-such-dataset
    check 0 "usage: datasets list" "$B" help datasets
    # a new dataset from an old one and a column file (the old one unchanged)
    printf 'x,y\n1,2\n3,4\n' > "$T/dbase.csv"
    printf 'y,z\n5,6\n7,8\n' > "$T/dcols.csv"
    DB=$("$B" --profile srv datasets upload "$T/dbase.csv" 2>/dev/null | awk '/^Dataset/ {sub(":", "", $2); print $2; exit}')
    check 0 "Dataset sm-derived: $DB with 2 row(s); replaced y; added z ($DB is unchanged)" "$B" --profile srv datasets derive sm-derived --from "$DB" --columns-file "$T/dcols.csv"
    check 0 '"added": \["z"\]' "$B" --json --profile srv datasets derive sm-derived3 --from "$DB" --targets-file "$T/dcols.csv"
    check 1 "exists" "$B" --profile srv datasets derive sm-derived3 --from "$DB" --columns-file "$T/dcols.csv"
    printf 'z\n1\n' > "$T/dshort.csv"
    check 1 "the column file has 1 row(s), the dataset 2" "$B" --profile srv datasets derive sm-derived2 --from "$DB" --columns-file "$T/dshort.csv"
    check 0 "Deleted dataset sm-derived" "$B" --profile srv datasets delete sm-derived sm-derived3 --yes
    # (round 5e) a delete lists what it deletes and what it frees, then asks y/n; --yes skips the question; with no
    # terminal (a pipe) or --json it refuses without --yes; --dry-run lists only (--json: as data)
    DX=$("$B" --profile srv datasets upload "$T/dcols.csv" 2>/dev/null | awk '/^Dataset/ {sub(":", "", $2); print $2; exit}')
    check 0 "^Would delete in [^ ]* on server 127.0.0.1:[0-9]*: 1" "$B" --profile srv datasets delete "$DX" --dry-run
    check 0 "^  dataset  $DX  *[0-9]* B" "$B" --profile srv datasets delete "$DX" --dry-run
    check 0 '"dry_run": true, "items": \[{"name": "'"$DX"'"' "$B" --json --profile srv datasets delete "$DX" --dry-run
    check 1 "^error: datasets delete asks before it deletes, and there is no terminal to ask on: nothing deleted" sh -c "'$B' --profile srv datasets delete '$DX' </dev/null"
    check 1 "^hint: --yes deletes without asking; --dry-run lists what it would delete" sh -c "'$B' --profile srv datasets delete '$DX' </dev/null"
    check 1 '"message": "datasets delete asks before it deletes, and with --json it cannot ask: nothing deleted"' "$B" --json --profile srv datasets delete "$DX"
    check 0 "$DX" "$B" --profile srv datasets list   # (still there)
    check 1 "a pattern is the start of a dataset's name followed by \*" "$B" --profile srv datasets delete '*'
    check 1 "not both" "$B" --profile srv datasets delete "$DX" -m sm-st
    if ! "$B" --json --profile srv show server --full 2>/dev/null | grep -q '"lacks": \[[^]]*"datasets-delete-many"'; then
        check 0 "frees [0-9]" "$B" --profile srv datasets delete "$DX" --dry-run
        check 1 '"code": "not_found"' "$B" --json --profile srv datasets delete no-such-prefix-zz'*' --dry-run
        check 0 '"models": \[{"name": "sm-st"' "$B" --json --profile srv datasets delete -m sm-st --dry-run
        check 0 "^Would delete in " "$B" --profile srv datasets truncate --dry-run
        # a dataset a plan still reads, and its model: the dry runs warn, the deletes are refused (the server's words)
        awk 'BEGIN { print "x1,x2,y"; srand(2); for (i = 0; i < 20000; i++) print rand() "," rand() "," int(rand() * 2) }' > "$T/rnd.csv"
        DR=$("$B" --profile srv datasets upload "$T/rnd.csv" 2>/dev/null | awk '/^Dataset/ {sub(":", "", $2); print $2; exit}')
        "$B" --profile srv new 2 4 1 --name sm-blk >/dev/null 2>&1
        BB=$("$B" --json --profile srv -m sm-blk train "$DR" --epochs 10000 --detach 2>/dev/null | sed -n 's/.*"batch": "\(b[0-9]*\)".*/\1/p')
        check 0 "^warning: dataset $DR is used by [0-9]* jobs (j[0-9]* ... j[0-9]*; --verbose names them), of batch $BB: the delete is refused until they end" "$B" --profile srv datasets delete "$DR" --dry-run
        check 0 "^warning: model sm-blk is used by job j[0-9]*: the delete is refused until it ends" "$B" --profile srv models delete sm-blk --dry-run
        check 0 "^warning: project [^ ]* has waiting or running [0-9]* jobs (j.*), of batch.* $BB.*: datasets truncate is refused" "$B" --profile srv datasets truncate --dry-run
        check 0 '"waiting_or_running": {"jobs": \["j' "$B" --json --profile srv datasets truncate --dry-run
        # (round 6a) refused at once, before the question: the client reads the server's dry run first
        check 1 "^error: nothing deleted: dataset $DR is used by a job, so the delete is refused until it ends" "$B" --profile srv datasets delete "$DR" --yes
        check 1 "^error: nothing deleted: project [^ ]* has jobs waiting or running" "$B" --profile srv datasets truncate --yes
        check 1 "^error: nothing deleted: model sm-blk is used by job j[0-9]*" "$B" --profile srv models delete sm-blk
        check_not 1 "\[y/N\]" "$B" --profile srv models delete sm-blk
        "$B" --profile srv batch cancel "$BB" >/dev/null 2>&1
        "$B" --profile srv jobs wait sm-blk >/dev/null 2>&1   # (its jobs ended: cancelled)
    else
        check 1 "cannot do datasets delete PREFIX\* (no capability datasets-delete-many" "$B" --profile srv datasets delete "sm-*"
        check 1 "cannot do datasets delete -m MODEL (no capability datasets-delete-many" "$B" --profile srv datasets delete -m sm-st
        check 1 "cannot do datasets truncate (no capability datasets-delete-many" "$B" --profile srv datasets truncate
        check 0 "^note: .*cannot tell how much space a delete really frees (no capability datasets-delete-many)" "$B" --profile srv datasets delete "$DX" --dry-run
    fi
    # the y/n on a terminal (a pseudo-terminal: POSIX, with a Python 3): no keeps it, yes deletes it
    if [ "$can_sigint" = 1 ] && command -v python3 >/dev/null 2>&1; then
        check 1 "Delete it? \[y/N\]" python3 tests/pty_answer.py n "$B" --profile srv datasets delete "$DX"
        check 1 "nothing deleted (the answer was not yes)" python3 tests/pty_answer.py - "$B" --profile srv datasets delete "$DX"
        check 0 "Deleted dataset $DX" python3 tests/pty_answer.py y "$B" --profile srv datasets delete "$DX"
        check 0 "Deleted model sm-yn" sh -c "'$B' --profile srv models copy sm-st sm-yn >/dev/null && python3 tests/pty_answer.py yes '$B' --profile srv models delete sm-yn"
    else
        check 0 "Deleted dataset $DX" "$B" --profile srv datasets delete "$DX" --yes
    fi
    check_not 0 "$DX" "$B" --profile srv datasets list
    # jobs on one model queue in order: both accepted, the second waits for the first
    check 0 "detached" "$B" --profile srv -m sm-st train "$DS1" --epochs 3 --detach
    check 0 "detached" "$B" --profile srv -m sm-st train "$DS1" --epochs 1 --detach
    J2=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "Job $J2 (train of sm-st" "$B" --profile srv jobs wait "$J2"
    check 0 "seeds of the repeats" "$B" --profile srv -m sm-st show importance --data "$T/m1.csv" --groups @"$T/groups.txt" --repeats 2
    # --sample 1 with --groups @FILE: refused, and the groups' buffer not leaked (a sanitizer build says so if it is)
    check 1 "^error: --sample N: 2 or more rows" "$B" --profile srv -m sm-st show importance --data "$T/m1.csv" --groups @"$T/groups.txt" --sample 1
    check 0 "in this order for epoch 1" sh -c "'$B' --verbose --profile local -m '$T/smst.nmz' train '$T/m1.csv' '$T/m2.csv' --shuffle-files-from 2 --epochs 2"
    check 0 "Training model sm-st" "$B" --verbose --profile srv -m sm-st train "$T/m1.csv" "$T/m2.csv" --shuffle-files-from 2 --epochs 2
    "$B" --profile local new 2 6 1 --seed 3 -o "$T/es.nmz" >/dev/null 2>&1   # as st.nmz was at the local check
    "$B" --profile local -m "$T/es.nmz" train "$T/noise.csv" --epochs 8 --patience 20 --val 0.3 --lr 1 --target-loss 0 2>&1 |
        grep '^Trained' | sed 's/, [0-9.]*s$//' >"$T/l_end"
    "$B" --profile srv load "$T/es.nmz" >/dev/null 2>&1
    "$B" --profile srv -m es train "$T/noise.csv" --epochs 8 --patience 20 --val 0.3 --lr 1 --target-loss 0 2>&1 |
        grep '^Trained' | sed 's/, [0-9.]*s$//' >"$T/r_end"
    check 0 "^Trained 8 epochs (kept epoch" cat "$T/r_end"
    check 0 "" cmp "$T/l_end" "$T/r_end"   # the same words and numbers locally and on the server
    # predict --rows: in requests the server's max_frame takes, the same lines as locally
    "$B" --profile srv -m sm-st save "$T/smst2.nmz" >/dev/null 2>&1
    "$B" --profile local -m "$T/smst2.nmz" predict --rows "$T/rows.txt" | grep -v '^Using model' >"$T/lr.txt"   # both sides through grep (CRLF on Windows)
    check 0 "" sh -c "'$B' --quiet --profile srv -m sm-st predict --rows '$T/rows.txt' | grep -v '^Using model' | cmp - '$T/lr.txt'"
    printf 'predict 0.5 0.25\npredict 0.5 0.25\n' >"$T/rs2"
    check 0 "" sh -c "[ \$(NEUROMZ_CLIENT_CONFIG='$T/client2.conf' '$B' -m sm-st < '$T/rs2' --verbose | grep -c 'computed on') -eq 1 ]"   # once a session
    check_not 0 "computed on" sh -c "NEUROMZ_CLIENT_CONFIG='$T/client2.conf' '$B' --quiet -m sm-st < '$T/rs2'"
    # client.hashes is the user's only, also when it was left open: a new file makes the program rewrite it
    if ! command -v cygpath >/dev/null 2>&1; then
        cp "$T/m1.csv" "$T/m1-private.csv"
        chmod 644 "$T/client.hashes"
        check 0 "epoch" "$B" --profile srv -m sm-st train "$T/m1-private.csv" --epochs 1
        check 0 "^-rw-------" ls -l "$T/client.hashes"
    fi
    # the timing trace with --json: the same steps on stderr
    check 0 "client.hashes hit" sh -c "NEUROMZ_TIMING=1 '$B' --json --profile srv -m sm-st train '$T/m1.csv' --epochs 1 2>&1 >/dev/null"
    check_not 0 "timing:" sh -c "NEUROMZ_TIMING=1 '$B' --json --profile srv -m sm-st train '$T/m1.csv' --epochs 1 2>/dev/null"
    check 0 '"timings": \[{"at": [0-9.]*, "step": [0-9.]*, "what": ' sh -c "NEUROMZ_TIMING=1 '$B' --json --profile srv -m sm-st train '$T/m1.csv' --epochs 1 2>/dev/null"   # NEUROMZ_TIMING=1 with --json
    check 0 "^Network: " "$B" --profile srv new 6x2 6:lstm 6:last 1 --name sm-w --overwrite
    check 0 "Training model sm-w" "$B" --verbose --profile srv -m sm-w train "$T/ser.csv" --window 6 --stride 2 --inputs open,close \
        --targets next --series sym --window-scale last --scale-ref close --scale-targets same --epochs 1
    # a job of lazy windows says its real counts
    check 0 '"samples": [1-9][0-9]*, ' "$B" --json --profile srv -m sm-w train "$T/ser.csv" --window 6 --stride 2 --inputs open,close \
        --targets next --series sym --epochs 1
    check 0 '"train_samples": [1-9]' "$B" --json --profile srv -m sm-w train "$T/ser.csv" --window 6 --inputs open,close --targets next --epochs 1
    check 0 "succeeded  *done in [0-9.]*s " "$B" --profile srv jobs list --state succeeded   # one line a job
    # one bar file, both splits, on the server too: the same validation loss as here
    check 0 "Saved" "$B" new 6x2 6:lstm 6:last 1 --seed 5 -o "$T/vw.nmz"
    check 0 "Uploaded" "$B" --verbose --profile srv load "$T/vw.nmz"
    VW="--window 6 --inputs open,close --targets next --window-rows tr --val-file $T/split.csv --val-window-rows va --epochs 2"
    # shellcheck disable=SC2086
    check 0 "" sh -c "'$B' --json --profile srv -m vw train '$T/split.csv' $VW | grep -o '\"val_loss\": [-0-9.e]*' >'$T/vw-remote' &&
        '$B' --json -m '$T/vw.nmz' train '$T/split.csv' $VW | grep -o '\"val_loss\": [-0-9.e]*' >'$T/vw-local' &&
        test -s '$T/vw-local' && cmp '$T/vw-remote' '$T/vw-local'"
    # study windows on the server
    check 0 "Training model sm-w" "$B" --verbose --profile srv -m sm-w train "$T/ser.csv" --window 6 --inputs open,close --targets next \
        --series sym --window-scale minmax:-1,1 --scale-columns close --scale-only open --scale-targets diff --epochs 1
    printf 'a,b,y\n1,2,3\n4,5\n' >"$T/bad.csv"
    check 1 "bad.csv:3: expected 3 columns, found 2" "$B" --profile srv -m sm-st train "$T/bad.csv" --epochs 1
    if "$B" --profile srv show device --full 2>/dev/null | grep -q "^  cuda   ready"; then
        check 0 "Released the GPU" "$B" --profile srv release   # a CUDA build on a machine with a GPU
    else
        check 1 "no usable GPU" "$B" --profile srv release
    fi
    check 0 "computed on server" "$B" --verbose --profile srv --keep-alive 1m -m sm-st predict 0.5 0.25
    check 1 "keep_alive" "$B" --profile srv --keep-alive soon -m sm-st predict 0.5 0.25
    check 0 '{"step": "predict", "ok": true, "outputs"' "$B" --json --profile srv -m sm-st predict 0.5 0.25
    check_not 0 "Server server" "$B" --profile srv show server
    check 0 "Uploaded" "$B" --verbose --profile srv load "$T/sm.nmz"
    check 0 "Using model sm" "$B" --verbose --profile srv load sm
    check 0 "TRACE for one sample" "$B" --profile srv -m sm-xor trace 1 1 --target 0
    check 0 "^trace -> $T/remote.json (" "$B" --profile srv -m sm-xor trace 1 1 --target 0 --out "$T/remote.json"
    check 0 '^"backward": \[{"type"' cat "$T/remote.json"
    check 0 "dense 2->4" "$B" --profile srv -m sm-xor show
    # a server's model is shown from its structure and the values each view prints, never downloaded:
    # every view prints what it prints for the same model saved here
    check 0 "its structure and the values shown" "$B" --verbose --profile srv -m sm-xor show
    check 0 "Saved model sm-xor" "$B" --profile srv -m sm-xor save "$T/shown.nmz"
    # the lines that name where the model is (a server's model: its name there and its saved versions)
    NOHEAD="grep -v -e '^Using model' -e '^=> ' -e '^(model ' -e '^Network ' -e '^Parameters of '"
    NOHEAD="$NOHEAD -e '^Model .* on server ' -e '^  saved versions '"
    for view in "" "params" "weights" "weights --full"; do
        # shellcheck disable=SC2086
        check 0 "" sh -c "'$B' --profile srv -m sm-xor show $view | $NOHEAD >'$T/v-remote' &&
            '$B' --profile local -m '$T/shown.nmz' show $view | $NOHEAD >'$T/v-local' && cmp '$T/v-remote' '$T/v-local'"
    done
    check 0 "" sh -c "'$B' --profile srv -m sm-xor show weights --out '$T/w-remote.csv' >/dev/null &&
        '$B' --profile local -m '$T/shown.nmz' show weights --out '$T/w-local.csv' >/dev/null && cmp '$T/w-remote.csv' '$T/w-local.csv'"
    check 0 "" sh -c "'$B' --profile srv -m sm-xor show sample 4 --data examples/xor.csv | $NOHEAD >'$T/v-remote' &&
        '$B' --profile local -m '$T/shown.nmz' show sample 4 --data examples/xor.csv | $NOHEAD >'$T/v-local' && cmp '$T/v-remote' '$T/v-local'"
    check 0 "^Network: " "$B" --profile srv new 1x6x6 3:conv:k=3:relu 3:pool:k=2 4:relu 2:softmax --name sm-conv --seed 3
    check 0 "Saved model sm-conv" "$B" --profile srv -m sm-conv save "$T/conv-shown.nmz"
    check 0 "" sh -c "'$B' --profile srv -m sm-conv show filters | $NOHEAD >'$T/v-remote' &&
        '$B' --profile local -m '$T/conv-shown.nmz' show filters | $NOHEAD >'$T/v-local' && cmp '$T/v-remote' '$T/v-local'"
    # a patch model trains on the server as it does here, and comes back as the same model
    check 0 "^Network: " "$B" --profile srv new 1x4x4 8:patch:k=2 8 2:softmax --seed 5 --name sm-patch
    "$B" new 1x4x4 8:patch:k=2 8 2:softmax --seed 5 -o "$T/pt-l.nmz" >/dev/null 2>&1
    check 0 "" sh -c "'$B' --json --profile srv -m sm-patch train '$T/img.csv' --epochs 3 | grep -o '\"loss\": [-0-9.e]*' >'$T/pt-remote' &&
        '$B' --json -m '$T/pt-l.nmz' train '$T/img.csv' --epochs 3 | grep -o '\"loss\": [-0-9.e]*' >'$T/pt-local' &&
        test -s '$T/pt-local' && cmp '$T/pt-remote' '$T/pt-local'"
    check 0 "Saved model sm-patch" "$B" --profile srv -m sm-patch save "$T/pt-r.nmz"
    check 0 "" sh -c "'$B' --profile srv -m sm-patch predict --sample 4 --data '$T/img.csv' | grep '^predicted' >'$T/pt-remote' &&
        '$B' -m '$T/pt-r.nmz' predict --sample 4 --data '$T/img.csv' | grep '^predicted' >'$T/pt-local' &&
        test -s '$T/pt-local' && cmp '$T/pt-remote' '$T/pt-local'"
    check 0 "accuracy" "$B" --profile srv -m sm-patch test "$T/img.csv"
    # the attention modes on the server: the same model, the same training, saved with its modes
    check 0 "attention  *full  *\[yours\]" "$B" --profile srv new --explain 1x4x4 8:patch:k=2 8:attn=full 8:attn=prefix 2:softmax --seed 5 --name sm-full
    "$B" new 1x4x4 8:patch:k=2 8:attn=full 8:attn=prefix 2:softmax --seed 5 -o "$T/full-l.nmz" >/dev/null 2>&1
    check 0 "" sh -c "'$B' --json --profile srv -m sm-full train '$T/img.csv' --epochs 3 | grep -o '\"loss\": [-0-9.e]*' >'$T/full-remote' &&
        '$B' --json -m '$T/full-l.nmz' train '$T/img.csv' --epochs 3 | grep -o '\"loss\": [-0-9.e]*' >'$T/full-local' &&
        test -s '$T/full-local' && cmp '$T/full-remote' '$T/full-local'"
    check 0 "block 8 attn=full (1 heads x 8" "$B" --profile srv -m sm-full show
    check 0 "Saved model sm-full" "$B" --profile srv -m sm-full save "$T/full-r.nmz"
    check 0 "block 8 attn=prefix (1 heads x 8" "$B" -m "$T/full-r.nmz" show
    check 0 "" sh -c "'$B' --profile srv -m sm-full predict --sample 4 --data '$T/img.csv' | grep '^predicted' >'$T/full-remote' &&
        '$B' -m '$T/full-r.nmz' predict --sample 4 --data '$T/img.csv' | grep '^predicted' >'$T/full-local' &&
        test -s '$T/full-local' && cmp '$T/full-remote' '$T/full-local'"
    check 0 "accuracy" "$B" --profile srv -m sm-full test "$T/img.csv"
    check 0 "attention" "$B" --profile srv -m sm-full trace --sample 2 --data "$T/img.csv"
    cp "$T/full-r.nmz" "$T/sm-full2.nmz"
    check 0 "Uploaded" "$B" --verbose --profile srv load "$T/sm-full2.nmz"
    check 0 "block 8 attn=full (1 heads x 8" "$B" --profile srv -m sm-full2 show
    check 0 "^text 16 -> embed 16 -> block 16 attn=full -> out 53" "$B" --profile srv new text 16 16:embed 16:attn=full 53:out --vocab examples/names_en.txt --seed 1 --name sm-tfull
    check 1 "attn=full blocks" "$B" --profile srv -m sm-tfull generate --count 2
    check 1 "attn=full blocks" "$B" --profile srv -m sm-tfull train examples/names_en.txt --epochs 1 --sample Ma
    check 1 "show gates needs a text model with LSTM or GRU layers" "$B" --profile srv -m sm-xor show gates --text "ab"
    check 1 "show attention needs a Transformer text model" "$B" --profile srv -m sm-xor show attention --text "ab"
    check 0 "^text 16 -> embed 16 -> rnn 128 -> out 53   (26,501 parameters)$" "$B" --profile srv new text 16 16:embed 128:rnn 53:out --vocab examples/names_en.txt --items --length 20 --seed 42 --name sm-names
    check 0 "epochs*" "$B" --profile srv -m sm-names train examples/names_en.txt --epochs 1
    check 0 "^  sample after epoch 1: Ma" "$B" --profile srv -m sm-names train examples/names_en.txt --epochs 1 --sample Ma --sample-length 6
    JW=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "^Job $JW (train of sm-names .* epoch .*s$" "$B" --profile srv jobs wait "$JW"
    check_not 0 " 0\.0s$" "$B" --profile srv jobs wait "$JW"   # the finished job's own time (seconds), not 0.0s
    JWT=$("$B" --profile srv jobs list --limit 1 2>/dev/null | sed -n "s/^  $JW  *train  *succeeded  *done in \([0-9dhms .]*s\)  .*/\1/p")
    check 0 ", ${JWT:-the list has no time}$" "$B" --profile srv jobs wait "$JW"   # the same as the list's "done in"
    check 0 "^           sample after epoch 1: Ma" "$B" --profile srv jobs show "$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')"
    check 0 "^         sample after epoch 1: Ma" "$B" --profile srv status sm-names
    check 0 " 1\. " "$B" --profile srv -m sm-names generate --count 3 --seed 4
    "$B" --profile srv -m sm-names generate --count 4 >"$T/rg1" 2>&1
    "$B" --profile srv -m sm-names generate --count 4 >"$T/rg2" 2>&1
    check 1 "" cmp -s "$T/rg1" "$T/rg2"               # a new seed each run, as locally
    "$B" --profile srv --verbose -m sm-names generate --count 4 >"$T/rg3" 2>&1
    SEED=$(sed -n 's/^(generated on .*, seed \([0-9]*\))$/\1/p' "$T/rg3")
    "$B" --profile srv -m sm-names generate --count 4 --seed "$SEED" >"$T/rg4" 2>&1
    check 0 "" sh -c "grep '^ *[0-9]\. ' '$T/rg3' >'$T/rg3.n'; grep '^ *[0-9]\. ' '$T/rg4' | cmp - '$T/rg3.n'"
    # a Transformer's schedule on a server: the job follows the run's rate, as locally
    check 0 "^text 16 -> embed 16 -> block 16 -> out 53 " "$B" --profile srv new text 16 16:embed 16 53:out --vocab examples/names_en.txt --items --seed 3 --name sm-tf
    check 0 "running on device .*warm-up [0-9]* batches then cosine to 0.0003 (per batch)" "$B" --profile srv --verbose -m sm-tf train examples/names_en.txt --epochs 1 --lr 0.003
    check 0 "running on device .*warm-up 7 batches then cosine to 0.0002 " "$B" --profile srv --verbose -m sm-tf train examples/names_en.txt --epochs 1 --lr 0.003 --warmup 7 --min-lr 0.0002
    check 0 "Deleted model sm-tf" "$B" --profile srv models delete sm-tf --yes
    # --out and --run with a server's model: the files and the commands are this machine's
    check 0 "Wrote $T/rgo/n-1.txt.*ran 1 Wrote $T/rgo/n-2.txt.*ran 2" sh -c "'$B' --profile srv -m sm-names generate --count 2 --seed 4 --out '$T/rgo/n-{n}.txt' --run 'echo ran {n}' | tr -d '\r' | tr '\n' ' '"
    check 0 " 1\. $(cat "$T/rgo/n-1.txt" 2>/dev/null)$" "$B" --profile srv -m sm-names generate --count 2 --seed 4   # the item shown
    check 0 "^here$" sh -c "printf '! echo here\n' | '$B' --profile srv"   # ! runs here, not on the server
    # generation on the server: streamed, top-p, stops, the penalty, a BPE model
    check 0 "Uploaded" "$B" --verbose --profile srv load "$T/b.nmz"
    # without the CRs of Windows on both sides: Git Bash's grep keeps or drops a CR depending on how the
    # streamed pieces reach the pipe, so the last line's CR came and went from run to run
    "$B" --profile srv -m b $G --continuation 2>/dev/null | tr -d '\r' | grep -a -v "^Using model\|^(generated on\|^=> " >"$T/rgen"
    "$B" -m "$T/b.nmz" $G --continuation 2>/dev/null | tr -d '\r' >"$T/lgen"
    check 0 "" cmp "$T/rgen" "$T/lgen"          # the server's text is the program's (the same kernels, the same seed)
    check 0 "generated on" "$B" --verbose --profile srv -m b generate User: --length 5 --end "<|endoftext|>"
    # the server's model cache: the model stayed loaded; show server counts it
    check 0 "the model was in the server's memory" "$B" --verbose --profile srv -m b generate User: --length 5 --end "<|endoftext|>"
    check 0 "Model cache: [1-9][0-9]* model.* held (0 in use), [0-9.]* MiB of [0-9]* MiB, .* [1-9][0-9]* hit" \
        "$B" --profile srv show server
    # generation settings on a server: the stored length, temperature and end; no length refused
    check 1 "no output length: set length N, or generate ... --length N" "$B" --profile srv -m b generate User:
    check 0 "^Generation: length 7, temperature 0.6, end \"x\"$" "$B" --profile srv -m b set length 7 temperature 0.6 end x
    # chat on the server: the format stored there, a session that keeps the cache, the program's own answers
    check 1 "has no chat format" "$B" --profile srv -m b chat --say "Hi"
    check 0 '^Chat: user "User: ", agent "Assistant: "$' "$B" --profile srv -m b set chat-user "User: " chat-agent "Assistant: "
    check 0 '^  chat         user "User: ", agent "Assistant: "$' "$B" --profile srv -m b show
    "$B" -m "$T/bc.nmz" set length 7 temperature 0.6 end x -o "$T/bc7.nmz" >/dev/null 2>&1
    "$B" --profile srv -m b chat --say "Hi there" --say "What is two plus two?" --seed 1 2>/dev/null | tr -d '\r' |
        grep -a -v "^Using model\|^=> " >"$T/rchat"
    "$B" -m "$T/bc7.nmz" chat --say "Hi there" --say "What is two plus two?" --seed 1 2>/dev/null | tr -d '\r' >"$T/lchat"
    check 0 "" diff "$T/rchat" "$T/lchat"   # the same conversation, word for word
    check 0 "^Assistant: " cat "$T/rchat"
    check 0 '"cached": [1-9]' "$B" --json --profile srv -m b chat --say "Hi there" --say "What is two plus two?" --seed 1
    check 1 "chat needs a text model" "$B" --profile srv -m sm-xor chat --say "Hi"
    # show gates and attention on a server: computed there (only the numbers come back), the same view as here;
    # without a text, over the model's training data on the server
    check 0 "" "$B" --profile srv load "$T/nl.nmz"
    "$B" --profile srv -m nl show gates --text AnnaMaria 2>/dev/null | grep -v "^=> " | sed 's/, [0-9.]*s)$/)/' >"$T/rgates"
    "$B" -m "$T/nl.nmz" show gates --text AnnaMaria 2>/dev/null | sed 's/, [0-9.]*s)$/)/' >"$T/lgates"
    check 0 "" cmp "$T/rgates" "$T/lgates"
    "$B" --profile srv -m nl show gates --data "$T/names_crlf.txt" --chars 500 2>/dev/null | grep -v "^=> " | sed 's/, [0-9.]*s)$/)/' >"$T/rgates"
    "$B" -m "$T/nl.nmz" show gates --data "$T/names_crlf.txt" --chars 500 2>/dev/null | sed 's/, [0-9.]*s)$/)/' >"$T/lgates"
    check 0 "" cmp "$T/rgates" "$T/lgates"   # a local file's excerpt is sent: CRLF read as here
    check 0 "" "$B" --profile srv load "$T/g.nmz"
    "$B" --profile srv -m g show attention --text AnnaMaria 2>/dev/null | grep -v "^=> " | sed 's/, [0-9.]*s)$/)/' >"$T/ratt"
    "$B" -m "$T/g.nmz" show attention --text AnnaMaria 2>/dev/null | sed 's/, [0-9.]*s)$/)/' >"$T/latt"
    check 0 "" cmp "$T/ratt" "$T/latt"
    check 1 "has 2 heads" "$B" --profile srv -m g show attention --text "Anna" --head 3
    check 1 "has no training data on this server" "$B" --profile srv -m nl show gates
    check 0 "" "$B" --profile srv -m nl train examples/names_en.txt --epochs 1
    check 0 "^(no --text or --data: using 300 characters of the training data, dataset .* on server " "$B" --profile srv -m nl show gates --chars 300
    check 0 "^Attention over [0-9]* characters of examples/names_en.txt " "$B" --profile srv -m g show attention --data examples/names_en.txt
    # import on the server: the files the import reads, uploaded and imported there: the model a local import makes,
    # byte for byte (its folder, or its weights file); a name in use is said before anything is sent
    check 0 "^Imported tests/data/tiny-gpt2 as sm-tiny on .*: 3072 parameters, context 16 tokens$" "$B" --profile srv import tests/data/tiny-gpt2 --name sm-tiny
    check 0 "^Saved model sm-tiny" "$B" --profile srv -m sm-tiny save "$T/tiny-r.nmz"
    check 0 "" cmp "$T/tiny-l.nmz" "$T/tiny-r.nmz"
    # the shell's quoting with a server (`help quoting`)
    quote_check '^"Where are you going?" asked the old woman\.' 'generate "\"Where are you going?\" asked the old woman." --length 1 --seed 1' "--profile srv -m sm-tiny"
    quote_check '^its "quoted" \\c' "generate 'it''s \"quoted\" \\c' --length 1 --seed 1" "--profile srv -m sm-tiny"
    quote_check '^"two words"' 'generate \"two\ words\" --length 1 --seed 1 # a comment' "--profile srv -m sm-tiny"
    check 0 '"format": "safetensors"' "$B" --json --profile srv import tests/data/tiny-gpt2/model.safetensors --name sm-tiny2
    check 0 "^Saved model sm-tiny2" "$B" --profile srv -m sm-tiny2 save "$T/tiny-r2.nmz"
    check 0 "" cmp "$T/tiny-l.nmz" "$T/tiny-r2.nmz"
    check 1 "a model named 'sm-tiny' exists on the server" "$B" --profile srv import tests/data/tiny-gpt2 --name sm-tiny
    check 0 "^Imported " "$B" --profile srv import tests/data/tiny-gpt2 --name sm-tiny --overwrite
    check 0 "  config.json: on the server already\|uploaded" "$B" --verbose --profile srv import tests/data/tiny-gpt2 --name sm-tiny --overwrite
    check 1 "not a model file NeuroMZ knows" "$B" --profile srv import tests/data/tiny-gpt2/config.json --name sm-x
    check 0 "" "$B" --profile srv -m sm-tiny generate "the" --length 3 --seed 1
    check 0 "Deleted" "$B" --profile srv models delete sm-tiny2 --yes
    "$B" --profile srv -m b generate User: --seed 2 --continuation 2>/dev/null | tr -d '\r' | grep -a -v "^Using model\|^(generated on\|^=> " >"$T/rgs"
    "$B" -m "$T/b.nmz" generate User: --seed 2 --continuation --length 7 --temperature 0.6 --end x 2>/dev/null | tr -d '\r' >"$T/lgs"
    check 0 "" cmp "$T/rgs" "$T/lgs"
    check 0 "generate     length 7, temperature 0.6, end \"x\"" "$B" --profile srv -m b show
    check 0 "^Generation: length none" "$B" --profile srv -m b set length none temperature none end ""
    check 0 "TRACE of one sequence" "$B" --profile srv -m sm-names trace --text "Anna"
    # step, gradcheck, compare, reinit and set run on the server; step changes the current version in place
    SMV=$("$B" --profile srv models list 2>/dev/null | awk '$1 == "sm-xor" {print $3; exit}')
    check 0 "^step [0-9]* done in [0-9.]*s, loss [0-9.e-]* -> [0-9.e-]*$" "$B" --profile srv -m sm-xor step 1 1 --target 0
    check 0 "^  sm-xor  *server  *$SMV " "$B" --profile srv models list       # no new version
    check 0 '"update_max": ' "$B" --json --profile srv -m sm-xor step 1 1 --target 0 --lr 0.5
    check 0 "Weights updated (step [0-9]*)" "$B" --verbose --profile srv -m sm-xor step 1 1 --target 0
    check 0 "^step -> $T/rstep.json (" "$B" --profile srv -m sm-xor step 1 1 --target 0 --out "$T/rstep.json"
    check 0 '"loss_after": ' "$B" --json --profile srv -m sm-xor step 1 1 --target 0
    check 0 "PASS" "$B" --profile srv -m sm-xor gradcheck 1 0 --target 1
    check 0 '"passed": true' "$B" --json --profile srv -m sm-xor gradcheck 1 0 --target 1
    check 0 "^Training: lr 0.25, loss mse (stored with the model on " "$B" --profile srv -m sm-xor set lr 0.25 loss mse
    check 0 "lr 0.25" "$B" --profile srv -m sm-xor show
    check 0 '"lr": "0.25"' "$B" --json --profile srv -m sm-xor set lr 0.25
    check 1 "lr needs a positive number" "$B" --profile srv -m sm-xor set lr 0
    check 0 "^  sm-xor  *server  *$SMV " "$B" --profile srv models list       # set: in place too
    check 1 "set device on its own" "$B" --profile srv -m sm-xor set device cpu lr 0.1
    check 1 "unknown setting 'frob'" "$B" --profile srv -m sm-xor set frob 1
    check 0 "New random weights (seed 9).*version" "$B" --profile srv -m sm-xor reinit 9
    check_not 0 "^  sm-xor  *server  *$SMV " "$B" --profile srv models list   # reinit: a new version
    check 0 "^step [0-9]* done in " "$B" --profile srv -m sm-names step --text "Anna"
    check 0 "GRADIENT SURVIVAL" "$B" --profile srv compare sm-names --text "AnnaMaria"
    check 0 '"models": \[{"file": "sm-names", "kind": ' "$B" --json --profile srv compare sm-names --text "AnnaMaria"
    check 1 "no model named 'nope'" "$B" --profile srv compare nope --text "Anna"
    # the server's compare is the program's on the saved model: the same numbers
    "$B" --profile srv -m sm-names save "$T/smn.nmz" >/dev/null 2>&1
    "$B" --profile srv compare sm-names --text AnnaMaria 2>/dev/null | grep -v "^=> " >"$T/rcmp"
    "$B" --profile local compare "$T/smn.nmz" --text AnnaMaria 2>/dev/null | sed 's/smn.nmz /sm-names/' >"$T/lcmp"
    check 0 "" cmp "$T/rcmp" "$T/lcmp"
    # trace and step --verbose are made on the server with the library's views: the lines the program prints for the
    # saved model (only they come back); both sides through the same filter (Git Bash's grep drops the CR of a line end)
    "$B" --profile srv -m sm-names trace --text Anna 2>/dev/null | grep -v "^=> " >"$T/rtr"
    "$B" --profile local -m "$T/smn.nmz" trace --text Anna 2>/dev/null | grep -v "^=> " >"$T/ltr"
    check 0 "" cmp "$T/rtr" "$T/ltr"
    "$B" --profile srv -m sm-xor save "$T/smx.nmz" >/dev/null 2>&1
    "$B" --profile srv -m sm-xor trace 1 1 --target 0 --explain 2>/dev/null | grep -v "^=> " >"$T/rtr"
    "$B" --profile local -m "$T/smx.nmz" trace 1 1 --target 0 --explain 2>/dev/null | grep -v "^=> " >"$T/ltr"
    check 0 "" cmp "$T/rtr" "$T/ltr"
    "$B" --profile srv -m sm-xor step 1 1 --target 0 --full 2>/dev/null | grep -v "^=> " >"$T/rtr"
    "$B" --profile local -m "$T/smx.nmz" step 1 1 --target 0 --full 2>/dev/null | grep -v "^Saved to" >"$T/ltr"
    check 0 "" cmp "$T/rtr" "$T/ltr"
    # a step, a set or a reinit waits for a training job of the model
    RJ=$("$B" --profile srv -m sm-names train examples/names_en.txt --epochs 2000 --patience 100000 --detach 2>/dev/null | awk '/^Job / {print $2; exit}')
    check 1 "has a training job queued or running ($RJ)" "$B" --profile srv -m sm-names step --text "Anna"
    # jobs wait on a terminal: the job's progress line, updated in place (script(1) gives it a terminal)
    if command -v script >/dev/null 2>&1 && script -qec true /dev/null >/dev/null 2>&1 && command -v timeout >/dev/null 2>&1; then
        check 124 "epoch [0-9]*/2000 .*loss [0-9].*s$(printf '\r')" timeout 3 script -qec "'$B' --profile srv jobs wait $RJ" /dev/null
    fi
    # Ctrl-C while following a job detaches (the job goes on), with how to follow it again
    if [ "$can_sigint" = 1 ] && command -v timeout >/dev/null 2>&1; then
        check 130 "detached: job $RJ goes on" timeout -s INT --preserve-status 3 "$B" --profile srv jobs wait "$RJ"
        check 0 "running\|queued\|preparing" "$B" --profile srv jobs show "$RJ"
    fi
    # ... also while it connects (the server stopped: it waits for the greeting): the whole wait is stoppable, from
    # before its first request (it was not until the job's progress was asked for: Ctrl-C ended it, 130, unsaid). The
    # Ctrl-C comes once the program has begun the wait (NEUROMZ_TIMING's "subscribed"), however slow it is to start
    if [ "$can_sigint" = 1 ]; then
        kill -STOP "$SRV_PID"
        rm -f "$T/w.pid"
        : >"$T/err"
        ( i=0; while ! grep -q "subscribed" "$T/err" 2>/dev/null && [ $i -lt 600 ]; do sleep 0.1; i=$((i + 1)); done
          sleep 0.3; kill -INT "$(cat "$T/w.pid" 2>/dev/null)" 2>/dev/null ) &
        check 130 "detached: job $RJ goes on" env NEUROMZ_TIMING=1 sh -c 'echo $$ >"$1"; exec "$2" --profile srv jobs wait "$3"' \
            sh "$T/w.pid" "$B" "$RJ"
        wait $!
        kill -CONT "$SRV_PID"
        check 0 "running\|queued\|preparing" "$B" --profile srv jobs show "$RJ"
    fi
    check 1 "has a training job queued or running" "$B" --profile srv -m sm-names set lr 0.1
    check 1 "has a training job queued or running" "$B" --profile srv -m sm-names reinit 3
    "$B" --profile srv jobs cancel "$RJ" >/dev/null 2>&1
    "$B" --profile srv jobs wait "$RJ" >/dev/null 2>&1
    # on the server: a text model's CSV rows, the validation rows taken at random
    check 0 "^text 64 -> embed 16 -> block 16 -> out 35   (" "$B" --profile srv new text 64 16:embed 16:heads=2 35:out --vocab "$T/chat.csv" --seed 42 --name sm-chat
    check 0 "^30 rows: 27 train, 3 validate (taken at random" "$B" --profile srv -m sm-chat train "$T/chat.csv" --epochs 1
    check 0 "^30 rows: 27 train" "$B" --profile srv -m sm-chat train "$T/chat2.csv" --inputs question --targets answer --epochs 1
    # the same file twice: one model version, the second run uploads nothing
    cp "$T/xor.nmz" "$T/dd.nmz"
    check 0 '{"step": "load", "ok": true, "file": ".*dd.nmz", "name": "dd", "version": 1, "uploaded": true}' "$B" --json --profile srv -m "$T/dd.nmz" predict 1 1
    check 0 '{"step": "load", "ok": true, "file": ".*dd.nmz", "name": "dd", "version": 1, "uploaded": false}' "$B" --json --profile srv -m "$T/dd.nmz" predict 1 1
    check 0 "^  dd  *server  *v1 " "$B" --profile srv models list
    check 0 "^=> server 127.0.0.1:$PORT (srv)$" "$B" --profile srv -m "$T/dd.nmz" predict 1 1   # one provenance line
    check_not 0 "Uploaded\|Using model\|computed on" "$B" --profile srv -m "$T/dd.nmz" predict 1 1
    check 0 "Using model dd on server 127.0.0.1:$PORT (profile srv)" "$B" --verbose --profile srv -m "$T/dd.nmz" predict 1 1
    "$B" --profile local new 2 3 1 -o "$T/dd.nmz" >/dev/null   # another file of the same name: uploaded, a new version
    check 0 '"version": 2, "uploaded": true' "$B" --json --profile srv -m "$T/dd.nmz" predict 1 1
    check 1 "no model selected" "$B" --profile srv test examples/xor.csv
    check 1 '"code": "unauthorized"' "$B" --json --host "127.0.0.1:$PORT" --token wrong-token-0123456789abcdef show device
    check_not 1 "(profile" "$B" --host "127.0.0.1:$PORT" --token wrong-token-0123456789abcdef show device   # no profile was used
    check 1 "cannot connect" "$B" --host 127.0.0.1:1 show device
    check 2 "no \[nope\]" "$B" --profile nope show device
    check 0 "output" "$B" --profile local -m "$T/sm.nmz" predict 1 0   # local mode is unchanged
    printf 'new 2 3 1 --name sm-shell\ntrain examples/xor.csv --epochs 20\nshow device\nsave %s/shell.nmz\n' "$T" >"$T/rs1"
    check 0 "Saved model sm-shell" sh -c "NEUROMZ_CLIENT_CONFIG='$T/client2.conf' '$B' < '$T/rs1'"
    check 0 "event=job" cat "$S/server.log"
    # the server's own commands, in tokens mode
    check 0 "Limits (the server's)" "$B" --profile srv show server
    check 0 "persistent-jobs" "$B" --profile srv show server
    check 0 "project default" "$B" --profile srv show server   # every command names the project
    check 0 "sm-xor " "$B" --profile srv models list
    check 1 "--overwrite. replaces it" "$B" --profile srv new 2 4 1 --name sm-xor
    check 0 "^Network: " "$B" --profile srv new 2 4 1 --name sm-xor --overwrite
    check 0 "Datasets in" "$B" --profile srv datasets list
    check 0 "succeeded" "$B" --profile srv jobs list
    check 0 "Jobs on server 127.0.0.1" "$B" --profile srv jobs list --state succeeded --limit 2
    check 0 "Progress on server" "$B" --profile srv show progress-status
    check 1 "no job j999999" "$B" --profile srv jobs show j999999
    check 1 "jobs show j999999" "$B" --profile srv jobs show j999999   # the error names the job
    check 0 "quota_mb" "$B" --profile srv quota show
    check 0 "client_model_retention" "$B" --profile srv retention show
    check 0 "from system" "$B" --profile srv settings show
    check 0 "default" "$B" --profile srv project list
    check 1 "mode users or both" "$B" --profile srv user list
    check 0 "Deleted model sm-xor2" "$B" --profile srv models delete sm-xor2 --yes
    check 0 "Deleted model sm-xor and its [0-9]* saved version" "$B" --profile srv models delete sm-xor --yes
    check 1 "no model named 'sm-xor@stage1'" "$B" --profile srv -m sm-xor@stage1 show
    DSN=$("$B" --profile srv datasets list 2>/dev/null | awk '/xor-csv/ {print $1; exit}')
    check 0 "Deleted dataset $DSN" "$B" --profile srv datasets delete "$DSN" --yes
    check 1 "is a neuromz-server.s command" "$B" --profile local jobs list
    # --- (round 6a) a text model's units, the review of its vocabulary, the counts, a plan's pause, project info, the
    # models list's columns: this server's, or an older one's refusals naming the capability
    check 0 "" "$B" --profile srv new text 64 16:embed 16:heads=2 300:out --vocab "$T/dlg.txt" --bpe 300 --seed 42 --name sm-bpe
    check 0 "^  name  *storage  *ver  *size  *kind  *parameters  *context  *owner  *updated" "$B" --profile srv models list
    if "$B" --json --profile srv show server --full 2>/dev/null | grep -q '"lacks": \[[^]]*"tokenize"'; then
        check 1 "no capability tokenize" "$B" --profile srv -m sm-bpe tokenize Hi there
        check 1 "no capability vocab-review" "$B" --profile srv -m sm-bpe vocab remove He --yes
        check 1 "no capability vocab-review" "$B" --profile srv new text 64 16:embed 16:heads=2 300:out --vocab "$T/dlg.txt" --bpe 300 --required "$T/req.txt" --name sm-req
        check 0 "gives the 10 most likely only (no capability count-options)" "$B" --profile srv -m sm-bpe predict User --top 12
        check 0 '"notes": \[".*gives the 10 most likely only' "$B" --json --profile srv -m sm-bpe predict User --top 12
        check 1 "no capability count-options" "$B" --profile srv -m sm-bpe test "$T/dlg.txt" --confusion-max 5
        check 1 "no capability batch-pause" "$B" --profile srv batch pause sm-bpe
    else
        check 0 "^sm-bpe: [0-9]* tokens$" "$B" --profile srv -m sm-bpe tokenize "User: Hi there<|endoftext|>"
        check 0 "^sm-bpe: [0-9]* tokens (on server " "$B" --verbose --profile srv -m sm-bpe tokenize Hi
        check 0 '"units": "tokens", "tokens": \[{"id": ' "$B" --json --profile srv -m sm-bpe tokenize Hi there
        check 0 "^The 3 most likely next tokens after" "$B" --profile srv -m sm-bpe predict User --top 3
        check 0 "^Vocabulary of sm-bpe: 300 tokens (byte-level BPE)" "$B" --profile srv -m sm-bpe show vocab --full
        RTOK=$(awk '/ = [0-9]+ \+ [0-9]+$/ {print $2; exit}' "$T/out")
        check 0 "^Would remove from the vocabulary of sm-bpe" "$B" --profile srv -m sm-bpe vocab remove "$RTOK" --dry-run
        check 1 "there is no terminal to ask on: nothing removed" "$B" --profile srv -m sm-bpe vocab remove "$RTOK" </dev/null
        check 0 "^Removed from the vocabulary of sm-bpe" "$B" --profile srv -m sm-bpe vocab remove "$RTOK" --yes
        check 1 "is one of the 256 byte tokens" "$B" --profile srv -m sm-bpe vocab remove a --yes   # (the server's words)
        check 0 "" "$B" --profile srv new text 64 16:embed 16:heads=2 300:out --vocab "$T/dlg.txt" --bpe 300 --required "$T/req.txt" --seed 42 --name sm-req
        check 0 "<|sep|>  *required" "$B" --profile srv -m sm-req show vocab --full
        check 0 " sm-bpe  *server  *v[0-9]*  *[0-9.]* [KM]iB  *text  *[0-9]*  *64 " "$B" --profile srv models list
        check 0 "" "$B" --profile srv -m sm-bpe train "$T/dlg.txt" --epochs 1 --val 0.5 --health-rows 4
        check 1 "trained" "$B" --profile srv -m sm-bpe vocab remove "$RTOK" --yes
        check 0 "" "$B" --profile srv new 2 4 1 --seed 1 --name sm-vp
        check 0 "^  validation per file (the kept epoch):" "$B" --profile srv -m sm-vp train examples/xor.csv --val-file examples/xor.csv --val-file examples/xor.csv --epochs 2
        # (a plan whose stages run long enough to pause the ones waiting: 4 stages of 4000 rows, then cancelled)
        awk 'BEGIN { print "a,b,y"; for (k = 0; k < 4000; k++) { a = k % 2; b = int(k / 2) % 2; print a "," b "," (a != b) } }' >"$T/long.csv"
        check 0 "" "$B" --profile srv -m sm-vp train "$T/long.csv" "$T/long.csv" "$T/long.csv" "$T/long.csv" --stages --epochs 10000 --detach
        check 0 "^Paused batch b[0-9]* (the plan of model sm-vp)" "$B" --profile srv batch pause sm-vp
        BV=$(sed -n 's/^Paused batch \(b[0-9]*\) .*/\1/p' "$T/out")
        check 0 "paused" "$B" --profile srv batch show "$BV"
        check 0 "^Resumed batch b[0-9]* (the plan of model sm-vp)" "$B" --profile srv batch resume sm-vp
        check 0 "" "$B" --profile srv batch cancel "$BV"
        "$B" --profile srv jobs wait sm-vp >/dev/null 2>&1 # (until the cancelled stage has stopped: its end, whatever)
        check 0 "Deleted model sm-vp" "$B" --profile srv models delete sm-vp --yes
        check 0 "Deleted model sm-req" "$B" --profile srv models delete sm-req --yes
    fi
    # (round 6b) any number of --stop texts on a server too (it was at most 16 here; a server before generate-2
    # takes one)
    S20=""
    for w in a b c d e f g h i j k l m n o p q r s t; do S20="$S20 --stop $w"; done
    "$B" --json --profile srv show server --full >"$T/lacks" 2>/dev/null
    if grep -q '"lacks": \[[^]]*"generate-2"' "$T/lacks"; then
        check 1 "no capability generate-2" "$B" --profile srv -m sm-bpe generate User --length 8 --seed 1 $S20
    else # (this build's server takes any number; an older one has a limit of its own, said in its words)
        count=$((count + 1))
        if "$B" --profile srv -m sm-bpe generate User --length 8 --seed 1 $S20 >"$T/s20.out" 2>"$T/s20.err"; then :
        elif grep -q '^error: server 127.0.0.1:[0-9]*: stop is a str or a list of at most 16 str$' "$T/s20.err"; then :
        else
            echo "FAIL 20 --stop texts on the server: $(cat "$T/s20.err")"
            fails=$((fails + 1))
        fi
    fi
    printf '1\n2\n0\n' >"$T/top_in"
    if "$B" --json --profile srv show server --full 2>/dev/null | grep -q '"lacks": \[[^]]*"predict-ids"'; then
        check 1 "no capability predict-ids" "$B" --profile srv -m sm-bpe generate User --top 3 <"$T/top_in"
        check 1 "no capability predict-ids" "$B" --json --profile srv -m sm-bpe generate User --top 3 <"$T/top_in"
    else
        check 0 "^The text (2 tokens chosen):$" "$B" --profile srv -m sm-bpe generate User --top 3 <"$T/top_in"
        cp "$T/out" "$T/prev"
        check 0 "^Next (1-3, or 0 to end): 2$" cat "$T/prev"
        check 0 '"chosen": \[{"choice": 1, "id": ' "$B" --json --profile srv -m sm-bpe generate User --top 3 <"$T/top_in"
        check 0 "^The text (0 tokens chosen):$" "$B" --profile srv -m sm-bpe generate --top 2 </dev/null
        check 1 "^error: --seed does not apply with --top" "$B" --profile srv -m sm-bpe generate User --top 3 --seed 1 </dev/null
    fi
    # (round 6c) the network explorer on a server: slices only, the model never downloaded; an older server refuses
    "$B" --json --profile srv show server --full >"$T/lacks" 2>/dev/null
    if grep -q '"lacks": \[[^]]*"explore"' "$T/lacks"; then
        check 1 "^error: server 127.0.0.1:[0-9]* runs .*, which is older than the network explorer: show stages needs a newer server$" "$B" --profile srv -m sm-bpe show stages
        check 1 "older than the network explorer: show weights needs a newer server" "$B" --profile srv -m sm-bpe show weights --stage 2
        check 1 "older than the network explorer: show values needs a newer server" "$B" --profile srv -m sm-bpe show values --text Hi --stage 2
        check 1 '"hint": "update the server, or walk a model file here' "$B" --json --profile srv -m sm-bpe show stages
    else
        check 0 "^The network in [0-9]* stages" "$B" --profile srv -m sm-bpe show stages
        check 0 "block 1 · attention q" "$B" --profile srv -m sm-bpe show stages
        NEUROMZ_TIMING=1 "$B" --profile srv -m sm-bpe show weights --stage 'block 1 · ffn hidden' --units 1-2 --inputs 1-3 >"$T/xw.out" 2>"$T/xw.err"
        check 0 "^  neurons 1-2 of [0-9]*, inputs 1-3 of 16$" cat "$T/xw.out"
        check 0 "models.stage_weights: answered" cat "$T/xw.err"
        check_not 0 "models.download\|models.parameters" cat "$T/xw.err"    # (the slice alone: the model is not fetched)
        NEUROMZ_TIMING=1 "$B" --profile srv -m sm-bpe show values --text "User: Hi" --stage 3 --units 1-2 >"$T/xv.out" 2>"$T/xv.err"
        check 0 "^The text in [0-9]* tokens: " cat "$T/xv.out"
        check 0 "models.stage_values: answered" cat "$T/xv.err"
        check_not 0 "models.download" cat "$T/xv.err"
        check 0 '"links": "table"' "$B" --json --profile srv -m sm-bpe show weights --stage 1 --tokens 0-1 --units 1-2
        check 1 "^error: --stage 99: this network has stages 1 to " "$B" --profile srv -m sm-bpe show weights --stage 99
    fi
    # (round 6d) embeddings, collections, search and --context on a server: in its current project; an older server
    # refuses each in a sentence
    check 0 "" "$B" --profile srv new text 128 32:embed 32 96:out --length 12 --chat-user "U: " --chat-agent "A:" --seed 1 --name sm-rag
    if grep -q '"lacks": \[[^]]*"collections"' "$T/lacks"; then
        check 1 "^error: server 127.0.0.1:[0-9]* runs .*, which is older than collections: embed needs a newer server$" "$B" --profile srv -m sm-rag embed hi
        check 1 "older than collections: collections create needs a newer server" "$B" --profile srv -m sm-rag collections create sm-notes
        check 1 "older than collections: collections list needs a newer server" "$B" --profile srv collections list
        check 1 "older than collections: collections add --file needs a newer server" "$B" --profile srv collections add sm-notes --file "$T/notes.txt"
        check 1 "older than collections: search needs a newer server" "$B" --profile srv search sm-notes cat
        check 1 "older than collections: collections delete needs a newer server" "$B" --profile srv collections delete sm-notes --yes
        check 1 "older than collections: generate --context needs a newer server" "$B" --profile srv -m sm-rag generate Q --context sm-notes
        check 1 "older than collections: chat --context needs a newer server" "$B" --profile srv -m sm-rag chat --context sm-notes --say hi
        check 1 "older than collections: set context-layout, context-item or context-k needs a newer server" "$B" --profile srv -m sm-rag set context-k 2
        check 1 '"hint": "update the server, or keep the collection here' "$B" --json --profile srv collections list
        check 0 "" "$B" --profile srv -m sm-rag generate Q --context 20 --length 3   # (a window: as before)
    else
        check 0 "^Embedding of 2 tokens by sm-rag on server 127.0.0.1:[0-9]*" "$B" --profile srv -m sm-rag embed hi
        "$B" --json --profile srv -m sm-rag embed "hello world" | sed 's/.*"vector": //' >"$T/emb-srv"
        "$B" --json --profile srv -m sm-rag save "$T/smrag.nmz" >/dev/null 2>&1
        "$B" --json -m "$T/smrag.nmz" embed "hello world" | sed 's/.*"vector": //' >"$T/emb-here"
        check 0 "" cmp "$T/emb-srv" "$T/emb-here"   # the server's vector, the same as here
        "$B" --profile srv new 2 4 1 --name sm-numr >/dev/null 2>&1
        check 1 "makes no embedding\|not a text model" "$B" --profile srv -m sm-numr embed hi
        "$B" --profile srv models delete sm-numr --yes >/dev/null 2>&1
        check 0 "^Collection sm-notes in .* on server 127.0.0.1:[0-9]*: made by model sm-rag (32 values a vector)" "$B" --profile srv -m sm-rag collections create sm-notes
        check 1 "has a collection named 'sm-notes'" "$B" --profile srv -m sm-rag collections create sm-notes
        check 1 "plain number" "$B" --profile srv -m sm-rag collections create 42
        check 1 "needs the model that makes the vectors" "$B" --profile srv collections create sm-none
        check 0 "^Added 2 texts to collection sm-notes on server 127.0.0.1:[0-9]*: ids 0, 1$" "$B" --profile srv collections add sm-notes "the cat" 'a\ndog'
        check 0 "^Added .*notes.txt to collection sm-notes on server 127.0.0.1:[0-9]*: [0-9]* items (ids 2 to [0-9]*)" "$B" --profile srv collections add sm-notes --file "$T/notes.txt" --chunk 60 --overlap 8
        check 0 '"job": "j[0-9]*"' "$B" --json --profile srv collections add sm-notes --file "$T/notes.txt" --chunk 60 --overlap 8
        check 0 'detached: `jobs wait j[0-9]*` follows it' "$B" --profile srv collections add sm-notes --file "$T/notes.txt" --detach
        JC=$(awk '{for (i = 1; i <= NF; i++) if ($i ~ /^j[0-9]+$/) {print $i; exit}}' "$T/out")
        check 0 "" "$B" --profile srv jobs wait "$JC"
        check 0 "sm-notes .*sm-rag@" "$B" --profile srv collections list
        check 0 "^  items      [0-9]*, from 1 file$" "$B" --profile srv collections show sm-notes
        check 0 "^    #0 .*the cat$" "$B" --profile srv collections show sm-notes --items
        check 0 "^The 3 nearest of sm-notes to the text (exact search on server 127.0.0.1:[0-9]*" "$B" --profile srv search sm-notes "the cat sat" --k 3
        check 0 '"search": "exact", "k": 2, "model_version": [0-9]*, "search_ms": [0-9.e-]*, "hits": \[{"id": ' "$B" --json --profile srv search sm-notes "the cat sat" --k 2
        check 1 "^error: collection 'sm-notes': its vectors were made by the model 'sm-rag', not by 'sm-bpe'" "$B" --profile srv -m sm-bpe collections add sm-notes "another model"
        check 1 "not by 'sm-bpe'" "$B" --profile srv -m sm-bpe search sm-notes cat
        check 1 "not by 'sm-bpe'" "$B" --profile srv -m sm-bpe collections add sm-notes --file "$T/notes.txt"
        check 0 "^Context: [12] items* of collection sm-notes (exact search):$" "$B" --profile srv -m sm-rag generate "Where is the cat?" --context sm-notes --k 2 --seed 1
        check 0 "^Where is the cat?" "$B" --profile srv -m sm-rag generate "Where is the cat?" --context sm-notes --k 2 --seed 1
        check 0 '"prompt": ".*Where is the cat?"' "$B" --json --profile srv -m sm-rag generate "Where is the cat?" --context sm-notes --k 2 --prompt-only
        check 0 '"context": {"collection": "sm-notes", "search": "exact", "items": \[{"id": ' "$B" --json --profile srv -m sm-rag generate "Where is the cat?" --context sm-notes --k 2 --seed 1
        check 0 '^Context: layout "N:{context}Q:{question}", item the default .*, k 1$' "$B" --profile srv -m sm-rag set context-layout 'N:{context}Q:{question}' context-k 1
        check 0 '"prompt": "N:.*Q:Where?"' "$B" --json --profile srv -m sm-rag generate "Where?" --context sm-notes --prompt-only
        check 0 "^Context: 1 item of collection sm-notes" "$B" --profile srv -m sm-rag chat --context sm-notes --say "cat?" --length 4
        check 0 "^Removed 1 item from collection sm-notes on server" "$B" --profile srv collections remove sm-notes 0
        check 1 "" "$B" --profile srv collections remove sm-notes 0   # (none removed: the server says so)
        check 0 "(those of .*notes.txt)" "$B" --profile srv collections remove sm-notes --source "$T/notes.txt"
        check 0 "^Would delete on server\|collection *sm-notes" "$B" --profile srv collections delete sm-notes --dry-run
        check 1 "nothing deleted" "$B" --profile srv collections delete sm-notes </dev/null
        check 0 "Deleted" "$B" --profile srv collections delete sm-notes --yes
        check 1 "" "$B" --profile srv search sm-notes cat
    fi
    check 0 "Deleted model sm-rag" "$B" --profile srv models delete sm-rag --yes
    check 0 "Deleted model sm-bpe" "$B" --profile srv models delete sm-bpe --yes
    kill "$SRV_PID" 2>/dev/null
    wait "$SRV_PID" 2>/dev/null
    SRV_PID= # (stopped: not again at the end)
    # --- users mode: an admin made with --create-admin, users, projects, tokens
    U="$T/usr"
    mkdir -p "$U"
    UFLAGS="--models-dir $U/models --datasets-dir $U/datasets --tokens-file $U/tokens.conf --set auth.mode=users"
    UFLAGS="$UFLAGS --set auth.accounts_file=$U/accounts.json --set jobs.dir=$U/jobs --set logging.audit_file=$U/audit.log"
    UFLAGS="$UFLAGS --set auth.password_iterations=4096"
    printf 'root password 1234\n' >"$U/pw"
    check 2 "create-admin" sh -c "'$NMZ_SERVER' $UFLAGS --port 0 --log-file '$U/fail.log'"
    check 0 "admin root is ready" sh -c "'$NMZ_SERVER' $UFLAGS --create-admin root < '$U/pw'"
    # shellcheck disable=SC2086
    "$NMZ_SERVER" $UFLAGS --port 0 --port-file "$U/port" --log-file "$U/server.log" >"$U/out" 2>&1 &
    USR_PID=$!
    i=0
    while [ ! -s "$U/port" ] && [ $i -lt 600 ] && kill -0 "$USR_PID" 2>/dev/null; do sleep 0.1; i=$((i + 1)); done # (a loaded machine: up to 60 s)
    UPORT=$(tr -d '\r\n' <"$U/port" 2>/dev/null)
    case $UPORT in '' | *[!0-9]* | 0)
        echo "FAIL: the users-mode test server did not write its port (see $U/out): stopping"
        kill "$USR_PID" "$SRV_PID" 2>/dev/null
        exit 1 ;;
    esac
    NMZ_TEST_PORTS="$NMZ_TEST_PORTS $UPORT"
    printf '[root]\nhost = 127.0.0.1:%s\nuser = root\npassword_env = SMOKE_ROOT_PW\n[alice]\nhost = 127.0.0.1:%s\nuser = alice\npassword_env = SMOKE_ALICE_PW\n[bob]\nhost = 127.0.0.1:%s\nuser = bob\npassword_env = SMOKE_BOB_PW\n[saved]\nhost = 127.0.0.1:%s\nuser = root\npassword = root password 1234\n' \
        "$UPORT" "$UPORT" "$UPORT" "$UPORT" >"$T/client3.conf"
    NEUROMZ_CLIENT_CONFIG="$T/client3.conf"
    SMOKE_ROOT_PW="root password 1234"
    SMOKE_ALICE_PW="alice password 1"
    export NEUROMZ_CLIENT_CONFIG SMOKE_ROOT_PW SMOKE_ALICE_PW
    # a password saved in the profile (as NeuroMZ Lab saves it) signs in; --user before it is another user's login
    check 0 "^You: root (password)" "$B" --profile saved show server
    check 1 "no password for alice" sh -c "env -u SMOKE_ALICE_PW '$B' --profile saved --user alice show server </dev/null"
    # no password to be had (no variable, no terminal): that error alone, not a misleading "out of memory"
    check 1 "no password for bob" sh -c "env -u SMOKE_BOB_PW '$B' --profile bob show server </dev/null"
    check_not 1 "out of memory" sh -c "env -u SMOKE_BOB_PW '$B' --profile bob show server </dev/null"
    check 0 "^You: root (password), default project default; owner in default" "$B" --profile root show server   # an admin: everything
    check 0 "^Capabilities:" "$B" --profile root show server
    check 0 "password" "$B" --profile root show server
    check 0 "Created user alice" sh -c "printf 'alice password 1\n' | '$B' --profile root user create alice --password-stdin"
    # 2.3.0: a password of 2,000 bytes from stdin, whole (before: its first 511 bytes, the rest left in stdin)
    LONGPW=$(head -c 2000 /dev/zero | tr '\0' 'q')
    printf '%s\n' "$LONGPW" >"$U/longpw"
    check 0 "Created user carol" sh -c "'$B' --profile root user create carol --password-stdin < '$U/longpw'"
    printf '[carol]\nhost = 127.0.0.1:%s\nuser = carol\npassword_env = SMOKE_CAROL_PW\n' "$UPORT" >"$T/carol.conf"
    chmod 600 "$T/carol.conf"
    check 0 "^You: carol" env NEUROMZ_CLIENT_CONFIG="$T/carol.conf" SMOKE_CAROL_PW="$LONGPW" "$B" --profile carol show server
    check 1 "user name or the password" env NEUROMZ_CLIENT_CONFIG="$T/carol.conf" SMOKE_CAROL_PW="$(printf '%s' "$LONGPW" | head -c 511)" "$B" --profile carol show server
    check 0 "Deleted user carol" "$B" --profile root user delete carol
    check 0 "alice" "$B" --profile root user list
    check 1 "at least 8" sh -c "printf 'short\n' | '$B' --profile root user create bob --password-stdin"
    check 0 "^You: alice, owner in project alice, " "$B" --profile alice show server   # a user: role, storage, limits
    check_not 0 "Capabilities\|Authentication" "$B" --profile alice show server
    check 0 "^Capabilities:" "$B" --profile alice show server --full
    check 0 "^Network: " "$B" --profile alice new 2 4 1 --name um --seed 1
    check 0 "Converged" "$B" --profile alice -m um train examples/xor.csv --lr 0.5
    check 0 "Progress on server" "$B" --profile alice show progress-status
    check 0 "Created project shared" "$B" --profile alice project create shared
    if ! command -v cygpath >/dev/null 2>&1; then : >>"$T/client.state" && chmod 644 "$T/client.state"; fi
    check 0 "Using project shared" "$B" --profile alice project use shared
    if "$B" --json --profile alice show server --full 2>/dev/null | grep -q '"lacks": \[[^]]*"project-info"'; then
        check 1 "no capability project-info" "$B" --profile alice project set shared --description hi
    else # (round 6a) a description, the stored size by kind, when last used
        check 0 "description set" "$B" --profile alice project set shared --description "the smoke test's project"
        check 0 "the smoke test's project" "$B" --profile alice project show shared
        cp "$T/out" "$T/prev" # (the output above: a check writes $T/out anew)
        check 0 "last used" cat "$T/prev"
        check 0 "stored: models " cat "$T/prev"
    fi
    if ! command -v cygpath >/dev/null 2>&1; then check 0 "^-rw-------" ls -l "$T/client.state"; fi # private
    check 0 "Models in shared" "$B" --profile alice models list
    check 0 "user's default project" "$B" --profile alice project use -
    check 0 "Models in shared" "$B" --profile alice --project shared models list
    # deleting jobs by role: a trainer deletes her own finished jobs, not another member's
    check 0 "Created user bob" sh -c "printf 'bob password 12\n' | '$B' --profile root user create bob --password-stdin"
    check 0 "bob is trainer of project shared" "$B" --profile alice grant bob trainer --project shared
    check 0 "^Network: " "$B" --profile alice --project shared new 2 4 1 --name shm --seed 1
    check 0 "Converged" "$B" --profile alice --project shared -m shm train examples/xor.csv --lr 0.5
    JA=$("$B" --profile alice --project shared jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 1 "may not delete job $JA" sh -c "SMOKE_BOB_PW='bob password 12' '$B' --profile bob --project shared jobs delete $JA"
    check 0 "Deleted job $JA" "$B" --profile alice --project shared jobs delete "$JA"
    check 0 "Deleted user bob" "$B" --profile root user delete bob
    check 0 "root is reader of project shared" "$B" --profile alice grant root reader --project shared
    check 0 "no longer a member" "$B" --profile alice revoke root --project shared
    check 0 "project:shared" "$B" --profile alice quota set 5 --project shared
    check 1 "may only tighten" "$B" --profile alice settings set max_epochs 20000 --project shared   # system 10000
    check 0 "client_model_retention *downloaded" "$B" --profile alice retention set client-models downloaded --project shared   # the system keeps
    check 0 "downloaded,ttl:12" "$B" --profile alice retention set client-models downloaded,ttl:12 --project shared
    check 0 "client_model_retention" "$B" --profile alice retention show --project shared
    check 0 "Models in alice" "$B" --profile root --project alice models list   # an admin sees every project
    "$B" --profile alice token create ci --scope read >"$T/tok.out" 2>&1
    check 0 "Created API token ci" cat "$T/tok.out"
    CI_TOK=$(awk '/^  nmz_/ {print $1; exit}' "$T/tok.out")
    check 0 "um " "$B" --host "127.0.0.1:$UPORT" --token "$CI_TOK" models list
    check 1 '"code": "forbidden"' "$B" --json --host "127.0.0.1:$UPORT" --token "$CI_TOK" -m um train examples/xor.csv
    check 0 "ci " "$B" --profile alice token list
    check 0 "Deleted API token ci" "$B" --profile alice token delete ci
    check 1 '"code": "unauthorized"' "$B" --json --host "127.0.0.1:$UPORT" --token "$CI_TOK" models list
    check 0 "Changed the password of alice" sh -c "printf 'alice password 2\n' | '$B' --profile alice user passwd --password-stdin"
    check 1 "user name or the password" "$B" --profile alice show server   # the old one
    SMOKE_ALICE_PW="alice password 2"
    check 0 "^You: alice" "$B" --profile alice show server
    check 0 "Deleted user alice" "$B" --profile root user delete alice
    check 0 "action=user_created" cat "$U/audit.log"
    kill "$USR_PID" 2>/dev/null
    wait "$USR_PID" 2>/dev/null
    USR_PID=
    unset SMOKE_ROOT_PW SMOKE_ALICE_PW
    NEUROMZ_CLIENT_CONFIG="$T/no-client.conf"
else
    echo "     (no NMZ_SERVER: the remote checks are skipped)"
fi

# --- the interactive shell, fed from stdin
printf 'help\nnew 2 3 1\nshow\nsave %s/s.nmz\nclear\nload %s/s.nmz\npredict 1 1\nquit\n' "$T" "$T" >"$T/s1"
stdin_check 0 "Loaded" "$T/s1"
printf 'predict 1 2\nnew 2 2 1\n"unterminated\nnosuchcmd\n\n   \n# comment only\nshow' >"$T/s2"
stdin_check 1 "unterminated quote" "$T/s2"     # errors → exit 1, EOF without newline handled
# quoting (`help quoting`): in "..." \" is a quote; '...' as written; outside quotes \" \' \# \space; # a comment
quote_check '^"Where are you going?" asked the old woman\.' 'generate "\"Where are you going?\" asked the old woman." --length 1 --seed 1'
quote_check '^its "quoted" \\c' "generate 'it''s \"quoted\" \\c' --length 1 --seed 1"
quote_check '^"two words"' 'generate \"two\ words\" --length 1 --seed 1 # a comment'
quote_check '^x # y' 'generate "x # y" --length 1 --seed 1'
quote_check '^#b' 'generate \#b --length 1 --seed 1'
quote_check '^a\\b' 'generate "a\\b" --length 1 --seed 1'
printf '%s\n' 'generate "a \"b' >"$T/q"
stdin_check 1 "unterminated quote" "$T/q"
head -c 300000 /dev/zero | tr '\0' 'a' >"$T/long"
stdin_check 1 "unknown command" "$T/long"      # one 300 KB token
# without Ctrl-Z bytes: on Windows a Ctrl-Z ends text-mode input, so garbage
# that starts with one would be an empty script (exit status 0)
# LC_ALL=C: in a UTF-8 locale macOS's tr stops at the first byte that is no UTF-8, leaving a few bytes or none
# (and the shell, given nothing, exits 0)
# without '!': a line starting with one runs the rest through the system's shell, which made files named by
# random bytes here (a '>' in it) and could run anything
head -c 20000 /dev/urandom | LC_ALL=C tr -d '\032!' >"$T/random"
[ "$(wc -c <"$T/random")" -gt 19000 ] || echo "cli_smoke: the random input is only $(wc -c <"$T/random") bytes"
check 1 "" sh -c "\"$B\" < \"$T/random\""       # binary garbage
: >"$T/empty"
stdin_check 0 "" "$T/empty"                     # immediate EOF

# every option of every command in every place on a shell line (round 5d): a line with an option that the command takes
# out of its words (--verbose, --full, --help, --detach, --tag, --queue-batch, trace's --no-weights, ...) and more
# words after it freed a word twice. The options are the commands' own, from their help (the option tables), each one
# first, in the middle, last, last without its value, twice and as a flag; quit (which ends the shell) comes last, and
# `!` lines are the system shell's
mkdir "$T/words"
"$B" help 2>/dev/null | awk '/^  [a-z]/ { print $1 }' | sort -u | grep -v '^quit$' >"$T/words/cmds"
"$B" help options 2>/dev/null >"$T/words/global"
: >"$T/words/lines"
while read -r c; do
    "$B" help "$c" >"$T/words/help" 2>&1
    awk -v c="$c" -v first="$(head -1 "$T/words/cmds")" -v gfile="$T/words/global" '
    function opts(text,   t, m) { # --word, --word=, -x
        t = " " text
        while (match(t, /[^A-Za-z0-9-](--[a-z][a-z0-9-]*=?|-[a-z][^A-Za-z0-9-])/)) {
            m = substr(t, RSTART + 1, RLENGTH - 1)
            if (m ~ /^-[a-z].$/) m = substr(m, 1, 2)
            seen[m] = 1
            t = substr(t, RSTART + RLENGTH - 1)
        }
    }
    { text = text " " $0; if (!usage && sub(/^usage: /, "")) usage = $0 }
    END {
        opts(text)
        if (c == first) { while ((getline g < gfile) > 0) opts(g) }
        n = split("--verbose --full --explain --help -h -- --detach --tag --queue-batch --queue-batch=nmzv --no-weights --user --project", sp, " ")
        for (i = 1; i <= n; i++) seen[sp[i]] = 1
        nf = split(usage, f, / \| /)
        np = 0
        for (i = 1; i <= nf; i++) { # each form: the command and a subcommand of it
            k = split(f[i], w, " ")
            if (w[1] != c) continue
            p = c
            if (k > 1 && w[2] ~ /^[a-z][a-z|-]*$/) { sub(/\|.*/, "", w[2]); p = c " " w[2] }
            if (!(p in pre)) { pre[p] = 1; prefix[++np] = p }
        }
        if (!(c in pre)) prefix[++np] = c
        for (i = 1; i <= np; i++)
            for (o in seen) {
                P = prefix[i]
                print P " " o " nmzv nmzw nmzw"; print P " nmzw " o " nmzv nmzw"; print P " nmzw nmzw " o " nmzv"
                print P " nmzw nmzw " o; print P " " o " nmzv nmzw " o " nmzv nmzw"; print P " " o " nmzw nmzw"
            }
    }' "$T/words/help" >>"$T/words/lines"
done <"$T/words/cmds"
echo 'quit --verbose nmzw nmzw' >>"$T/words/lines"
words_n=$(wc -l <"$T/words/lines" | tr -d ' ')
check 1 "" sh -c "cd '$T/words' && '$B' --marker @@words@@ <lines >out 2>err; rc=\$?; grep 'Sanitizer\|runtime error' err >&2; exit \$rc"
words_m=$(grep -c '^@@words@@$' "$T/words/out")
check 0 "" test "$words_n" -gt 8000 -a "$words_m" -eq "$words_n" # (each line ran: none ended the shell)
echo "     (the shell: $words_n lines of every option in every place, $words_m ran)"

echo
echo "$count CLI checks, $fails failure(s)"
if nmz_refused "$T"; then echo "cli_smoke: the isolation guard refused a run of the program"; exit 2; fi
[ "$fails" -eq 0 ]
