#!/bin/sh
# cli_smoke.sh — drive the neuromz CLI through normal use and abuse.
# Usage: sh tests/cli_smoke.sh path/to/neuromz
# Every command must exit with the expected status (0 ok, 1 handled error),
# never crash, and (under `--target sanitize`) never trigger ASan/UBSan.
B=${1:-./build/neuromz}
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_smoke.XXXXXX") || exit 1
umask 077 # the test's client.conf files hold tokens: private, as a user's should be (C41)
trap 'rm -rf "$T"' EXIT
# Git for Windows' bash: a Windows program cannot open /tmp/...; C:/.../Temp
# works for both bash and the program (also inside script files)
if command -v cygpath >/dev/null 2>&1; then T=$(cygpath -m "$T"); fi
# local mode unless a check names a profile: the user's client.conf (its
# default profile may be a real server) is never read. Every run of the
# program goes through tests/isolate.sh's guard (C40): NEUROMZ_CLIENT_CONFIG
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

# --- basics
check 0 "Commands" "$B" --help
# a client.conf others can read gives its tokens away: a warning (C41; POSIX modes, not under Windows)
if ! command -v cygpath >/dev/null 2>&1; then
    printf '[local]\nmode = local\n' >"$T/open.conf"
    chmod 644 "$T/open.conf"
    check 0 "can be read by other users of this computer (mode 0644)" env NEUROMZ_CLIENT_CONFIG="$T/open.conf" "$B" show device
    chmod 600 "$T/open.conf"
    check_not 0 "can be read by other users" env NEUROMZ_CLIENT_CONFIG="$T/open.conf" "$B" show device
fi
check 0 "^neuromz-cli 2\.[0-9]*\.[0-9]*[^ ]* (build [^ ]* [0-9-]*; library 2\.[^ ]*, build [^;]*; protocol 1\.[^ ]*, build [^)]*)" "$B" --version   # the builds (C32)
check 0 "trace (X1" "$B" help trace
for t in models datasets jobs batch project grant revoke user token quota retention settings release; do
    check_not 0 "No help for" "$B" help "$t" # every command has its help
done
check 1 "unknown command" "$B" frobnicate

# --- nothing loaded: every command fails cleanly
for c in predict test train trace step save gradcheck set reinit; do
    check 1 "no network loaded" "$B" $c 1 2
done
check 1 "no network loaded" "$B" show
check 1 "no network loaded" "$B" show filters
check 0 "no network" "$B" clear

# --- quick mode, training, prediction, persistence
check 0 "\[default\]" "$B" new 2 4 1 -o "$T/xor.nmz"
check 0 "Converged" "$B" -m "$T/xor.nmz" train examples/xor.csv -o "$T/xor.nmz"
check 0 "examples/xor.csv: read and parsed (4 samples)" env NEUROMZ_TIMING=1 "$B" -m "$T/xor.nmz" train examples/xor.csv --epochs 1
# one of something is not "1 samples" (plurals everywhere)
printf '1,0,1\n' >"$T/one.csv"
check 0 "Tested on $T/one.csv: 1 sample (" "$B" -m "$T/xor.nmz" test "$T/one.csv"
check 0 "Predicted 1 row of" "$B" -m "$T/xor.nmz" predict --data "$T/one.csv" --out "$T/one-out.csv"
check 1 "1 number, the model takes 2" sh -c "printf '5\n' | '$B' -m '$T/xor.nmz' predict --rows -"
check_not 0 "timing:" "$B" -m "$T/xor.nmz" train examples/xor.csv --epochs 1
check 0 "output" "$B" -m "$T/xor.nmz" predict 1 0
check 0 "accuracy 100.0%" "$B" -m "$T/xor.nmz" test examples/xor.csv
check 0 "dense 2->4" "$B" -m "$T/xor.nmz" show weights
check 0 "WEIGHT UPDATE" "$B" -m "$T/xor.nmz" trace 1 1 --target 0 --json "$T/t.jsonl"
check 0 '"phase":"backward"' cat "$T/t.jsonl"
check 0 "Weights updated" "$B" -m "$T/xor.nmz" step 1 1 -t 0 --lr 0.1 --momentum 0
check 0 "PASS" "$B" -m "$T/xor.nmz" gradcheck 0.3 0.7 --target 1
check 0 "lr 0.25" "$B" -m "$T/xor.nmz" set --lr 0.25 --epochs 10 -o "$T/xor.nmz"
check 0 "lr 0.25" "$B" -m "$T/xor.nmz" show
check 0 "seed 9" "$B" -m "$T/xor.nmz" reinit 9
check 0 "--ascii" "$B" --help
check 0 "sum_i x_i\*W_ij" "$B" --ascii -m "$T/xor.nmz" trace 1 0 -t 1

# --- advanced mode and classification
check 0 "\[yours\]" "$B" new 4 6:relu:he 5:leaky_relu=0.1 3:softmax --loss ce --seed 3 --lr 0.02 -o "$T/iris.nmz"
check 0 "accuracy" "$B" -m "$T/iris.nmz" train examples/iris_train.csv --epochs 300 --every 100 -o "$T/iris.nmz"
check 0 "confusion" "$B" -m "$T/iris.nmz" test examples/iris_test.csv
check 0 "predicted class" "$B" -m "$T/iris.nmz" predict 6.3 2.9 5.6 1.8
check 0 "softmax + cross-entropy" "$B" -m "$T/iris.nmz" trace 5.1 3.5 1.4 0.2 --target setosa
check 0 "2 hidden" sh -c "\"$B\" new 2 3 3 1 && echo 2 hidden"
check 0 "\[yours\]" "$B" new 2 6 2:sigmoid --loss mse -o "$T/xa.nmz"
check 0 "Converged" "$B" -m "$T/xa.nmz" train examples/xor_and.csv

# --- the field report's CLI bugs: regression is not classification, and a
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
check 0 "\[yours\]   mini-batches of 128 " "$B" new 2 4 1 --batch 128
check 0 "\[yours\]   0 = no loss target" "$B" new 2 4 1 --target-loss 0
check 0 "\[yours\]   stop when the average 1/2\*error^2 <= 0.2" "$B" new 2 4 1 --target-loss 0.2
check 0 "\[yours\]   at most 7 passes" "$B" new 2 4 1 --epochs 7

# --- studies (DESIGN C12-C17): binary data, several files, columns,
# windows, batch predict, per-row tests, importance, --json, the shell
for k in 1 2 3; do
    awk -v s=$k 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = s + 7; print "a,b,y"; for (i = 0; i < 60; i++) { a = rnd(); b = rnd();
        printf "%.4f,%.4f,%.4f\n", a, b, 0.5 * a - 0.3 * b } }' >"$T/m$k.csv"
done
printf '%s/m1.csv\n# a comment\n%s/m2.csv\n' "$T" "$T" >"$T/months.txt"
check 0 "Packed" "$B" pack "$T/m1.csv" --out "$T/m1.nmzd"
check 0 "60 rows x 3 columns" "$B" pack "$T/m2.csv"
check 0 "Saved" "$B" new 2 6 1 --seed 3 -o "$T/st.nmz"
check 0 "loss " "$B" -m "$T/st.nmz" test "$T/m1.nmzd"
"$B" -m "$T/st.nmz" test "$T/m1.csv" 2>&1 | grep "loss" >"$T/l_csv"
"$B" -m "$T/st.nmz" test "$T/m1.nmzd" 2>&1 | grep "loss" >"$T/l_bin"
check 0 "" cmp "$T/l_csv" "$T/l_bin"   # the same numbers from CSV and from .nmzd
# float64 columns (C35): prices kept exact; windows from the float64 file equal the CSV's, a float32 file's do not
awk 'BEGIN { print "open,high,low,close,next"; for (i = 0; i < 80; i++) { o = 2650 + (i * 37 % 101) * 0.013 + i * 0.001;
    printf "%.3f,%.3f,%.3f,%.3f,%.3f\n", o, o + 0.123, o - 0.087, o + (i * 53 % 17 - 8) * 0.011, o + (i * 29 % 13 - 6) * 0.007 } }' >"$T/gold.csv"
check 0 "float64 columns (5; .nmzd version 2" "$B" pack "$T/gold.csv" --out "$T/gold64.nmzd" --f64-columns auto
check 0 '"version": 2' "$B" --json pack "$T/gold.csv" --out "$T/gold64b.nmzd" --f64-columns auto
check 0 "" cmp "$T/gold64.nmzd" "$T/gold64b.nmzd"
check_not 0 "float64" "$B" pack "$T/gold.csv" --out "$T/gold32.nmzd"
check 0 "float64 columns (2;" "$B" pack "$T/gold.csv" --out "$T/goldoc.nmzd" --f64-columns open,close
check 1 "no column named 'x'" "$B" pack "$T/gold.csv" --out "$T/goldx.nmzd" --f64-columns x
check 0 "Saved" "$B" new 6x4 8:tanh 1:linear --seed 2 -o "$T/gw.nmz"
for f in gold.csv gold64.nmzd gold32.nmzd; do
    "$B" -m "$T/gw.nmz" test "$T/$f" --inputs open..close --targets next --window 6 --window-scale minmax \
        --scale-targets same 2>&1 | grep "loss" >"$T/l_$f"
done
check 0 "loss" cat "$T/l_gold.csv"
check 0 "" cmp "$T/l_gold.csv" "$T/l_gold64.nmzd"   # the same windows, scaled from the exact prices
check 1 "" cmp -s "$T/l_gold.csv" "$T/l_gold32.nmzd" # float32 prices: other windows
check 0 "Training on 3 files: 180 samples" "$B" -m "$T/st.nmz" train "$T/m1.csv" "$T/m2.csv" "$T/m3.csv" --epochs 2
check 0 "in a new order every epoch" "$B" -m "$T/st.nmz" train "$T/m*.csv" --shuffle-files --seed 4 --epochs 2
check 0 "Training on 2 files" "$B" -m "$T/st.nmz" train @"$T/months.txt" --epochs 2 --val-file "$T/m3.csv" --patience 1
check 1 "no file matches" "$B" -m "$T/st.nmz" train "$T/nothing*.csv"
check 0 "rate steps 0.1 x2, 0.01" "$B" -m "$T/st.nmz" train "$T/m1.csv" --lr-steps 0.1x2,0.01 --epochs 3
check 1 "lr-steps" "$B" -m "$T/st.nmz" train "$T/m1.csv" --lr-steps 0.1,0.01x2
check 0 "Training on" "$B" -m "$T/st.nmz" train "$T/m1.csv" --inputs a,b --targets y --epochs 1
check 1 "no column named 'z'" "$B" -m "$T/st.nmz" train "$T/m1.csv" --inputs a,z --targets y
check 0 "Predicted 5 rows" "$B" -m "$T/st.nmz" predict --data "$T/m2.csv" --out "$T/p.csv" --limit 5
check 0 "" sh -c "[ \$(wc -l <'$T/p.csv') -eq 6 ] && head -1 '$T/p.csv' | grep -q '^out0$'"
check 0 "^out0" "$B" -m "$T/st.nmz" predict --data "$T/m2.csv" --limit 2
check 0 "per-row predictions and targets" "$B" -m "$T/st.nmz" test "$T/m1.csv" --out "$T/t.csv"
check 0 "Input importance" "$B" -m "$T/st.nmz" show importance --data "$T/m1.csv" --repeats 2
check 0 "group" "$B" -m "$T/st.nmz" show importance --data "$T/m1.csv" --groups "both=a,b" --repeats 2
# the remaining gaps (DESIGN C20-C28): overlapping groups from a file, seeds; weights in full; rows; a curriculum
printf 'first=a\n# both overlap first\nboth = a, b\n' >"$T/groups.txt"
check 0 "seeds of the repeats (one row order each, the same for every group): 7 8" "$B" -m "$T/st.nmz" show importance \
    --data "$T/m1.csv" --groups @"$T/groups.txt" --repeats 2 --seed 7
check 0 "both  *2  " "$B" -m "$T/st.nmz" show importance --data "$T/m1.csv" --groups @"$T/groups.txt" --repeats 2   # overlapping: both counted
check 1 "group 'none' has no inputs" "$B" -m "$T/st.nmz" show importance --data "$T/m1.csv" --groups "a=a;none="
check 0 '"seeds": \[7, 8\]' "$B" --json -m "$T/st.nmz" show importance --data "$T/m1.csv" --groups @"$T/groups.txt" --repeats 2 --seed 7
# the verdicts say what holds (C31): a model of y = x, judged on rows where y = -x, does better with x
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
check 0 "Wrote 81 parameters" "$B" -m "$T/wide.nmz" show weights --csv "$T/wts.csv"
check 0 "" sh -c "[ \$(wc -l <'$T/wts.csv') -eq 82 ] && head -1 '$T/wts.csv' | grep -q '^layer,tensor,shape,index,value$'"
check 1 "for .show weights." "$B" -m "$T/wide.nmz" show --csv "$T/x.csv"
printf '0.5 0.25\n0.1,0.9\n\n0.3 0.3\n' >"$T/rows.txt"
check 0 "" sh -c "[ \$('$B' -m '$T/st.nmz' predict --rows '$T/rows.txt' | grep -c '^output:') -eq 3 ]"
"$B" -m "$T/st.nmz" predict 0.1 0.9 | sed -n 1p >"$T/one.txt"   # through sed as the other side: Git Bash's sed drops the CR of CRLF lines
check 0 "" sh -c "'$B' -m '$T/st.nmz' predict --rows '$T/rows.txt' | sed -n 2p | cmp - '$T/one.txt'"   # as one predict
check 1 "rows.bad:1: expected 2 numbers" sh -c "printf '1 2 3\n' >'$T/rows.bad' && '$B' -m '$T/st.nmz' predict --rows '$T/rows.bad'"
check 0 "in this order for epoch 1, then in a new order every epoch" "$B" -m "$T/st.nmz" train "$T/m1.csv" "$T/m2.csv" \
    "$T/m3.csv" --shuffle-files-from 2 --seed 4 --epochs 2
check 1 "is for jobs on a neuromz-server" "$B" -m "$T/st.nmz" train "$T/m1.csv" --detach
check 1 "is a command of a neuromz-server" "$B" batch list
check 0 "usage: jobs list" "$B" help jobs
check 0 "usage: batch create" "$B" help batch
# noise: the validation loss is best early; "Early stop" only when patience ends the run (C24). The epochs
# themselves are not pinned: they move with the platform's rounding. rnd() is a Park-Miller generator, exact in
# every awk, so the data are the same everywhere (BSD awk's rand() is not GNU awk's or mawk's)
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 9 + 7; print "a,b,y"; for (i = 0; i < 80; i++) printf "%.4f,%.4f,%.4f\n", rnd(), rnd(), rnd() }' >"$T/noise.csv"
check 0 "Finished 8 epoch(s) (the epoch limit): kept the weights of epoch [1-7] (best validation loss)" "$B" -m "$T/st.nmz" train "$T/noise.csv" \
    --epochs 8 --patience 20 --val 0.3 --lr 1 --target-loss 0
check 0 "Early stop after [0-9]* epoch(s) (no better validation loss since epoch [0-9]*)" "$B" -m "$T/st.nmz" train "$T/noise.csv" \
    --epochs 30 --patience 2 --val 0.3 --lr 2 --target-loss 0
check 0 '"command": "train", "ok": true' "$B" --json -m "$T/st.nmz" train "$T/m1.csv" --epochs 1
check 0 '"history": \[{"epoch": 1' "$B" --json -m "$T/st.nmz" train "$T/m1.csv" --epochs 1
check 0 '"command": "predict", "ok": true, "outputs": \[' "$B" --json -m "$T/st.nmz" predict 0.5 0.25
check 0 '"ok": false' sh -c "\"$B\" --json -m '$T/st.nmz' train '$T/none.csv'; true"
printf 'new 2 3 1\nshow\n' >"$T/piped"
check_not 0 "^> new" sh -c "\"$B\" < '$T/piped'"   # a piped shell does not echo (the guide's promise)
check 0 "^> new" sh -c "\"$B\" --echo < '$T/piped'"
printf '\357\273\277new 2 3 1\nshow\n' >"$T/piped-bom"   # a UTF-8 BOM first (Windows PowerShell 5.1 writes one)
check 0 "^> new 2 3 1" sh -c "\"$B\" --echo < '$T/piped-bom'"
check 0 "Saved" "$B" new 2 4 1 --normalize zscore -o "$T/nz.nmz"
check 0 "fitted on $T/m2.csv: 60 rows" "$B" -m "$T/nz.nmz" train "$T/m1.csv" --normalize-from "$T/m2.csv" --epochs 1
check 0 "Saved" "$B" new 2 4 1 --normalize zscore -o "$T/nz2.nmz"
check 0 "fitted on 60 rows only" "$B" -m "$T/nz2.nmz" train "$T/m1.csv" --epochs 1
check 0 "Saved" "$B" new 2 4 1 --normalize minmax -o "$T/nz3.nmz"
check 0 "Training on" "$B" -m "$T/nz3.nmz" train "$T/m1.csv" --normalize-groups feature --epochs 1
# windows cut from a series, and numbers in sequence for a recurrent net
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 7 + 7; p = 100; print "sym,open,close,next"; for (i = 0; i < 120; i++) { s = i < 60 ? "A" : "B";
    o = p; p = p + rnd() - 0.5; printf "%s,%.4f,%.4f,%.4f\n", s, o, p, p + 0.1 } }' >"$T/ser.csv"
check 0 "Saved" "$B" new 6x2 lstm:6 last 1 -o "$T/w.nmz"
check 0 "windows of 6 rows x 2 features" "$B" -m "$T/w.nmz" train "$T/ser.csv" --window 6 --stride 2 --inputs open,close \
    --targets next --series sym --window-scale last --scale-ref close --scale-targets same --epochs 2
check 0 "Tested on" "$B" -m "$T/w.nmz" test "$T/ser.csv" --window 6 --inputs open,close --targets next --series sym \
    --window-scale last --scale-ref close --scale-targets same
check 1 "--window needs the columns" "$B" -m "$T/w.nmz" train "$T/ser.csv" --window 6
# one bar file, both splits: --window-rows marks the training windows, --val-window-rows the validation ones (C43)
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 9 + 7; p = 100; print "open,close,next,tr,va"; for (i = 0; i < 120; i++) { o = p; p = p + rnd() - 0.5;
    printf "%.4f,%.4f,%.4f,%d,%d\n", o, p, p + 0.1, (i < 80), (i >= 90) } }' >"$T/split.csv"
check 0 "Validating on $T/split.csv: 30 samples" "$B" -m "$T/w.nmz" train "$T/split.csv" --window 6 --inputs open,close \
    --targets next --window-rows tr --val-file "$T/split.csv" --val-window-rows va --epochs 1
check 1 "give it with --val-file" "$B" -m "$T/w.nmz" train "$T/split.csv" --window 6 --inputs open,close --targets next \
    --val-window-rows va --epochs 1
check 0 "windows of 6 rows x 2 features" "$B" -m "$T/w.nmz" train "$T/ser.csv" --window 6 --inputs open,close --targets next \
    --series sym --window-scale minmax:-1,1 --scale-columns close --scale-only open --scale-targets diff --epochs 1
check 1 "LO < HI" "$B" -m "$T/w.nmz" train "$T/ser.csv" --window 6 --inputs open,close --targets next --window-scale minmax:1,1
check 1 "both a scale column and a scale-only column" "$B" -m "$T/w.nmz" train "$T/ser.csv" --window 6 --inputs open,close \
    --targets next --window-scale minmax --scale-only close --epochs 1
check 0 "groups" sh -c "\"$B\" --json -m '$T/w.nmz' show importance --data '$T/ser.csv' --window 6 --inputs open,close --targets next --series sym --window-scale last --scale-ref close --scale-targets same --groups features --repeats 2"
# the losses and layers of this phase, through the program
check 0 "head 1" sh -c "\"$B\" new 2 6 3 --loss 'mse:0,bce:1,huber:2' -o '$T/h.nmz' && printf 'a,b,y,c,z\n1,0,0.5,1,0.2\n0,1,0.1,0,0.4\n1,1,0.9,1,0.1\n0,0,0.2,0,0.3\n' >'$T/h.csv' && \"$B\" -m '$T/h.nmz' train '$T/h.csv' --epochs 3 >/dev/null && \"$B\" -m '$T/h.nmz' test '$T/h.csv'"
check 0 "Saved" "$B" new 1x8x4 conv:2:3:relu:pad=same pool:2x1 bn res\(conv:2:3:pad=same\) avgpool:2x2 2 -o "$T/cv.nmz"

# --- image layers on a tiny generated dataset (1x4x4 images, 2 classes)
awk 'function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647 } BEGIN { seed = 7 + 7; for (i = 0; i < 40; i++) { c = i % 2; s = "";
    for (p = 0; p < 16; p++) { x = int(rnd() * 60); if ((c == 0 && p % 4 == 1) || (c == 1 && int(p / 4) == 2)) x += 180;
        s = s x ","; } print s (c ? "bar" : "stripe"); } }' >"$T/img.csv"
check 0 "conv 1x4x4->2x4x4" "$B" new 1x4x4 conv:2:3:relu:pad=same pool:2 dropout:0.2 2:softmax --normalize minmax \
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
check 0 "predicted class" "$B" -m "$T/img.nmz" predict --sample 4 --data "$T/img.csv"
check 0 "step schedule" "$B" -m "$T/img.nmz" set --optimizer sgd --schedule step --step-size 2 --gamma 0.5
check 0 "Saved" "$B" -m "$T/img.nmz" save "$T/img2.nmz" --no-optimizer
check 0 "accuracy" "$B" -m "$T/img.nmz" test "$T/img.csv" --limit 10
check 0 "\[preset\]" "$B" new --preset mnist-cnn
check 0 "\[preset\]" "$B" new --preset mnist-mlp
check 1 "unknown preset" "$B" new --preset imagenet
check 1 "do not also give sizes" "$B" new --preset mnist-cnn 2 3
check 1 "image input shape" "$B" new 16 conv:2:3 2
check 1 "must be a dense layer" "$B" new 1x4x4 conv:2:3
check 1 "conv needs filters" "$B" new 1x4x4 conv:2 2
check 1 "pool needs a window" "$B" new 1x4x4 pool 2
check 1 "dropout needs a rate" "$B" new 4 dropout:1.0 2
check 1 "larger than" "$B" new 1x4x4 conv:2:7 2
check 1 "pad=same needs" "$B" new 1x4x4 conv:2:2:pad=same 2
check 1 "--at needs" "$B" -m "$T/img.nmz" trace --sample 1 --data "$T/img.csv" --at 0,1
check 1 "out of range" "$B" -m "$T/img.nmz" trace --sample 99 --data "$T/img.csv"
check 1 "target data" env NEUROMZ_DATA="$T/none" "$B" -m "$T/img.nmz" test mnist
check 1 "unknown optimizer" "$B" new 2 4 1 --optimizer rmsprop
check 1 "unknown normalization" "$B" new 2 4 1 --normalize max

# --- text models: character RNN, Arabic, generation, unrolled trace
check 0 "\[preset\]" "$B" new --preset names --epochs 3 -o "$T/n.nmz"
check 0 "validation" "$B" -m "$T/n.nmz" train examples/names_en.txt --limit 300 -o "$T/n.nmz"
check 0 " 5\. " "$B" -m "$T/n.nmz" generate --count 5 --data examples/names_en.txt
"$B" -m "$T/n.nmz" generate --seed 7 --count 3 >"$T/g1" 2>&1
"$B" -m "$T/n.nmz" generate --seed 7 --count 3 >"$T/g2" 2>&1
check 0 "" cmp "$T/g1" "$T/g2"                     # same seed, same names
check 0 "Mar" "$B" -m "$T/n.nmz" generate --prime Mar --count 2 --temperature 0.5 --top-k 3
check 0 "U+000A" "$B" -m "$T/n.nmz" show vocab
check 0 "perplexity" "$B" -m "$T/n.nmz" test examples/names_en.txt --limit 50
check 0 "UNROLLED" "$B" -m "$T/n.nmz" trace --text "Anna"
check 0 "VANISHING" "$B" -m "$T/n.nmz" trace --text "Christopher" --unit 3
check 0 "Weights updated" "$B" -m "$T/n.nmz" step --sample 2 --data examples/names_en.txt
check 0 "PASS" "$B" -m "$T/n.nmz" gradcheck --text "Eve"
check 0 "\[preset\]" "$B" new --preset names --data examples/names_ar.txt --epochs 2 -o "$T/ar.nmz"
check 0 "validation" "$B" -m "$T/ar.nmz" train examples/names_ar.txt -o "$T/ar.nmz"
check 0 " 3\. " "$B" -m "$T/ar.nmz" generate --count 3
check 0 "م ح م" "$B" -m "$T/ar.nmz" trace --text "محمد"
check 0 "U+0645" "$B" --ascii -m "$T/ar.nmz" trace --text "محمد"
check 0 "rnn Tx4->Tx6" "$B" new text embed:4 rnn:6 vocab --data examples/names_en.txt --seq-len 8 --no-carry
check 1 "not in the model's vocabulary" "$B" -m "$T/ar.nmz" trace --text "abc"
check 1 "not in the model's vocabulary" "$B" -m "$T/ar.nmz" train examples/names_en.txt
check 1 "at least 2 characters" "$B" -m "$T/n.nmz" trace --text "A"
check 1 "needs --data" "$B" new text embed:8 rnn:8 vocab
check 1 "starts with an embedding" "$B" new text rnn:8 vocab --data examples/names_en.txt
check 1 "need the .text. input" "$B" new 4 rnn:8 3
check 1 "text model" "$B" -m "$T/xor.nmz" generate
printf 'ab\377cd\nabce\nabcf\n' >"$T/bad.txt"
check 0 "U+FFFD" sh -c "\"$B\" new text embed:2 rnn:3 vocab --data \"$T/bad.txt\" --seq-len 2 -o \"$T/b.nmz\" && \"$B\" -m \"$T/b.nmz\" show vocab"

# --- gated layers (phase 4): LSTM, GRU, stacks, gate views, compare
check 0 "\[preset\]" "$B" new --preset names-lstm --epochs 2 -o "$T/nl.nmz"
check 0 "validation" "$B" -m "$T/nl.nmz" train examples/names_en.txt --limit 200 -o "$T/nl.nmz"
check 0 "forget gate" "$B" -m "$T/nl.nmz" trace --text "Anna"
check 0 "FORGET GATE f of every cell" "$B" -m "$T/nl.nmz" trace --text "Christopher" --unit 2
check 0 "along the cell state" "$B" -m "$T/nl.nmz" trace --text "Christopher"
check 0 "PASS" "$B" -m "$T/nl.nmz" gradcheck --text "Eve"
check 0 "Weights updated" "$B" -m "$T/nl.nmz" step --text "Bob"
check 0 "mean forget gate f per cell" "$B" -m "$T/nl.nmz" show gates --data examples/names_en.txt --chars 500
check 0 "longest memory" "$B" -m "$T/nl.nmz" show gates --text "AnnaMaria"
# a file with Windows line endings (CRLF) reads like the LF original
sed 's/$/\r/' examples/names_en.txt >"$T/names_crlf.txt"
check 0 "mean forget gate f per cell" "$B" -m "$T/nl.nmz" show gates --data "$T/names_crlf.txt" --chars 500
# the model remembers its training data (decision 111)
check 0 "of the training data" "$B" -m "$T/nl.nmz" show gates
check 0 " 3\. " "$B" -m "$T/nl.nmz" generate --count 3 --new-only
check 0 "the 8 largest" "$B" -m "$T/nl.nmz" trace --text "Anna"
check 0 "val accuracy" "$B" -m "$T/nl.nmz" train examples/names_en.txt --limit 100 --epochs 1
check 0 "" sh -c "\"$B\" -m \"$T/nl.nmz\" train examples/names_en.txt --limit 50 --epochs 1 | grep 'adam lr' | grep -v 'sgd lr'"
check 1 "give --data FILE" "$B" -m tests/data/v3_phase4_names_en.nmz generate --new-only   # a phase-4 file
check 0 " 3\. " "$B" -m tests/data/v3_phase4_names_en.nmz generate --new-only --count 3 --data examples/names_en.txt
check 0 " 4\. " "$B" -m "$T/nl.nmz" generate --count 4 --seed 3
check 0 "gru Tx8->Tx6" "$B" new text embed:8 gru:6 vocab --data examples/names_en.txt --epochs 2 -o "$T/ng.nmz"
check 0 "validation" "$B" -m "$T/ng.nmz" train examples/names_en.txt --limit 100 -o "$T/ng.nmz"
check 0 "UPDATE GATE z" "$B" -m "$T/ng.nmz" trace --text "Anna"
check 0 "GRADIENT SURVIVAL" "$B" compare "$T/n.nmz" "$T/nl.nmz" "$T/ng.nmz" --text "Maximilian"
check 0 "lstm c" "$B" compare "$T/nl.nmz" --data examples/names_en.txt --from 100 --chars 30 --full
check 0 "sigmoid(2.5) = 0.92" "$B" new text embed:4 lstm:6:forget_bias=2.5:xavier dropout:0.2 lstm:5 vocab --data examples/names_ar.txt -o "$T/st.nmz"
check 0 "layer 3 (lstm)" "$B" -m "$T/st.nmz" trace --text "سارة" --layer 2
check 0 "Validating on" "$B" -m "$T/st.nmz" train examples/names_ar.txt --epochs 1 --val-file examples/names_ar.txt
check 0 "orthogonal" "$B" new text embed:4 rnn:6:orthogonal vocab --data examples/names_en.txt
check 0 "strip-marks" "$B" new text embed:4 lstm:4 vocab --data examples/names_ar.txt --strip-diacritics -o "$T/sd.nmz"
check 0 "tashkeel" "$B" -m "$T/sd.nmz" show vocab
check 0 " 2\. " "$B" -m "$T/sd.nmz" generate --count 2 --prime "مُ"
check 1 "fewer recurrent layers" "$B" -m "$T/st.nmz" trace --text "سارة" --layer 3
check 1 "no gated layer" "$B" -m "$T/n.nmz" show gates --text "Anna"
check 1 "not in the vocabulary" "$B" compare "$T/nl.nmz" "$T/st.nmz" --text "Anna"
check 1 "usage: compare" "$B" compare
check 1 "orthogonal init is for recurrent" "$B" new text embed:4:orthogonal vocab --data examples/names_en.txt
check 1 "forget_bias" "$B" new text embed:4 lstm:4:forget_bias=x vocab --data examples/names_en.txt
check 1 "gru needs a number" "$B" new text embed:4 gru vocab --data examples/names_en.txt
check 1 "text models only" "$B" new 2 4 1 --strip-diacritics
check 1 "cannot open\|cannot read" "$B" -m "$T/nl.nmz" train examples/names_en.txt --val-file "$T/missing.txt"

# --- Transformers (phase 5): specs, trace, show attention/params, KV-cache generation, compare
NL='
'
check 0 "Transformer: context 16" "$B" new text embed:8 pos:learned:16 block:heads=2 block:heads=2:relu:dropout=0.1 ln vocab:tied --data examples/names_en.txt -o "$T/g.nmz"
check 0 "weight decay 0.05" "$B" -m "$T/g.nmz" train examples/names_en.txt --epochs 1 --weight-decay 0.05 --warmup 3 -o "$T/g.nmz"
check 0 "ATTENTION AT ONE POSITION" "$B" -m "$T/g.nmz" trace --text "${NL}Anna${NL}Bo"
check 0 "head 2 of 2" "$B" -m "$T/g.nmz" trace --text "Anna" --layer 2 --head 2 --pos 1 --full
check 0 "THE RESIDUAL STREAM" "$B" -m "$T/g.nmz" trace --text "Anna" --ascii
check 0 "AdamW" "$B" -m "$T/g.nmz" step --text "Anna" -o "$T/g2.nmz"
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
check 0 "reuses the embedding" "$B" -m "$T/g.nmz" show params
check 0 "   3. " "$B" -m "$T/g.nmz" generate --count 3 --seed 2
check 0 "   3. " "$B" -m "$T/g.nmz" generate --count 3 --seed 2 --no-cache --context 8
check 1 "longer than the model" "$B" -m "$T/g.nmz" generate --context 99
check 0 "gpt x" "$B" compare "$T/nl.nmz" "$T/g.nmz" --data examples/names_en.txt --from 100 --chars 16
check 1 "sees at most 16" "$B" compare "$T/g.nmz" --data examples/names_en.txt --chars 40
check 0 "Transformer: context 8" "$B" new text embed:8 pos:sin:8 attn:heads=2 ffn:16:relu ln vocab --data examples/names_ar.txt -o "$T/ga.nmz"
check 0 "validation" "$B" -m "$T/ga.nmz" train examples/names_ar.txt --epochs 1 -o "$T/ga.nmz"
check 0 "ATTENTION HEATMAP" "$B" -m "$T/ga.nmz" trace --text "سارة"
check 0 "WHAT EACH HEAD" "$B" -m "$T/ga.nmz" show attention --data examples/names_ar.txt --chars 100 --ascii
check 0 "\[preset\]" "$B" new --preset names-gpt --epochs 1 -o "$T/ngp.nmz"
check 1 "carry does not apply" "$B" new text embed:8 pos:learned:8 block vocab:tied --data examples/names_en.txt --carry
check 1 "need the .text. input" "$B" new 4 block 2
check 1 "heads needs a positive" "$B" new text embed:8 block:heads=x vocab --data examples/names_en.txt
check 1 "do not split into 4 heads" "$B" new text embed:10 block:heads=4 vocab --data examples/names_en.txt
check 1 "pos needs a kind" "$B" new text embed:8 pos:foo:8 vocab --data examples/names_en.txt
check 1 "longer than the context" "$B" new text embed:8 pos:learned:8 block vocab:tied --data examples/names_en.txt --seq-len 20
check 1 "weight-decay needs" "$B" -m "$T/g.nmz" train examples/names_en.txt --weight-decay -1
check 1 "warmup needs" "$B" -m "$T/g.nmz" train examples/names_en.txt --warmup x
check 1 "see .help new." "$B" new text embed:8 block:foo=1 vocab --data examples/names_en.txt

if [ -f data/alice.txt ]; then
    check 0 "\[preset\]" "$B" new --preset char-rnn --epochs 1 -o "$T/c.nmz"
    check 0 "validation" "$B" -m "$T/c.nmz" train data/alice.txt --limit 60 -o "$T/c.nmz"
    check 0 "" "$B" -m "$T/c.nmz" generate --length 40 --prime "Alice"
    check 0 "seed 2" "$B" -m "$T/c.nmz" generate --length 20 --count 2 --seed 1
    check 0 "\[preset\]" "$B" new --preset char-lstm --epochs 1 -o "$T/cl.nmz"
    check 0 "validation" "$B" -m "$T/cl.nmz" train data/alice.txt --limit 40 -o "$T/cl.nmz"
    check 0 "GRADIENT SURVIVAL" "$B" compare "$T/c.nmz" "$T/cl.nmz" --data data/alice.txt --from 1000
    check 0 "\[preset\]" "$B" new --preset char-gpt --epochs 1 -o "$T/cg.nmz"
    check 0 "validation" "$B" -m "$T/cg.nmz" train data/alice.txt --limit 40 -o "$T/cg.nmz"
    check 0 "gpt x" "$B" compare "$T/cl.nmz" "$T/cg.nmz" --data data/alice.txt --from 1000
    check 0 "" "$B" -m "$T/cg.nmz" generate --length 300 --prime "Alice" --seed 4
else
    echo "skip char-rnn checks (run: cmake --build build --target data-text)"
fi
if [ -f data/kalila.txt ]; then
    check 0 "\[preset\]" "$B" new --preset arabic-text --epochs 1 --strip-diacritics -o "$T/k.nmz"
    check 0 "validation" "$B" -m "$T/k.nmz" train data/kalila.txt --limit 20 -o "$T/k.nmz"
    check 0 "" "$B" -m "$T/k.nmz" generate --length 30 --prime "قال"
    check 0 "\[preset\]" "$B" new --preset arabic-gpt --epochs 1 -o "$T/kg.nmz"
    check 0 "validation" "$B" -m "$T/kg.nmz" train data/kalila.txt --limit 20 -o "$T/kg.nmz"
    check 0 "WHAT EACH HEAD" "$B" -m "$T/kg.nmz" show attention --data data/kalila.txt --chars 500
    check 0 "ATTENTION AT ONE POSITION" "$B" -m "$T/kg.nmz" trace --text "قال دمنة"
else
    echo "skip Arabic text checks (run: cmake --build build --target data-text)"
fi

# --- byte-level BPE models (library decision 174): generate in tokens, --stop/--end, chat; import-gpt2
printf 'User: Hi there\nAssistant: Hello! How can I help you today?\n<|endoftext|>User: What is two plus two?\nAssistant: Two plus two is four.\n<|endoftext|>' >"$T/dlg1.txt"
for i in 1 2 3 4 5 6 7 8; do cat "$T/dlg1.txt"; done >"$T/dlg.txt"
check 0 "Transformer: context 64 tokens" "$B" new text embed:16 pos:learned:64 block:heads=2 ln vocab:tied --data "$T/dlg.txt" --bpe 300 --seq-len 32 -o "$T/b.nmz"
check 0 "tokenizer    byte-level BPE" "$B" -m "$T/b.nmz" show
check 0 "validation" "$B" -m "$T/b.nmz" train "$T/dlg.txt" --epochs 2 -o "$T/b.nmz"
check 0 "" "$B" -m "$T/b.nmz" generate --length 20 --prime "User: Hi" --stop "\nUser:" --end --seed 1
check 0 "seed 2" "$B" -m "$T/b.nmz" generate --length 8 --count 2 --seed 1
check 1 "new-only is for character models" "$B" -m "$T/b.nmz" generate --new-only
# generation (C37): top-p, several stops, the penalty, streaming, --continuation, --prime-file, the session
G="generate --length 24 --prime User: --top-k 40 --top-p 0.9 --repetition-penalty 1.3 --stop \nUser: --stop \nAssistant: --seed 3"
"$B" -m "$T/b.nmz" $G >"$T/gen1" 2>&1
"$B" -m "$T/b.nmz" $G >"$T/gen2" 2>&1
check 0 "" cmp "$T/gen1" "$T/gen2"                        # the seed decides
check 0 "User:" cat "$T/gen1"
check_not 0 "Assistant:" "$B" -m "$T/b.nmz" $G --continuation   # a stop text never printed
check_not 0 "User:" "$B" -m "$T/b.nmz" $G --continuation
check 1 "top-p must be in 0..1" "$B" -m "$T/b.nmz" generate --top-p 1.5
check 1 "repetition-penalty must be in 1..100" "$B" -m "$T/b.nmz" generate --repetition-penalty 0.5
printf 'User: Hi there\nAssistant:' >"$T/prime.txt"
check 0 "Assistant:" "$B" -m "$T/b.nmz" generate --prime-file "$T/prime.txt" --length 6 --seed 1
check 1 "cannot read" "$B" -m "$T/b.nmz" generate --prime-file "$T/no-such-prime"
# a shell: the model loaded once, generate after generate; the second call reuses the cache of the first
printf 'load %s\ngenerate --prime-file %s --length 6 --seed 1\ngenerate --prime-file %s --length 6 --seed 2\n' \
    "$T/b.nmz" "$T/prime.txt" "$T/prime.txt" | "$B" --marker "<<done>>" >"$T/sh_out" 2>&1
check 0 "" test "$(grep -c '^<<done>>$' "$T/sh_out")" -eq 3   # a marker after each command
printf 'load %s\ngenerate --prime-file %s --length 6 --seed 1\ngenerate --prime-file %s --length 6 --seed 2\n' \
    "$T/b.nmz" "$T/prime.txt" "$T/prime.txt" | "$B" --json >"$T/sh_json" 2>&1
check 0 '"cached_tokens": [1-9]' tail -1 "$T/sh_json"            # the second generate took its prime from the cache
# GPT-2 (when NEUROMZ_GPT2 names gpt2.nmz): greedy continuations equal PyTorch's (tests/gpt2_greedy.tsv)
if [ -n "${NEUROMZ_GPT2:-}" ] && [ -f "$NEUROMZ_GPT2" ]; then
    while IFS="$(printf '\t')" read -r prompt want; do
        got=$("$B" -m "$NEUROMZ_GPT2" generate --prime "$prompt" --length 40 --top-k 1 --continuation 2>/dev/null |
            tr -d '\r' | tr '\n' '~')   # CRLF lines on Windows: the text's own newlines become \r\n there
        check 0 "" test "$got" = "$(printf '%s~' "$want")"
    done <tests/gpt2_greedy.tsv
else
    echo "skip GPT-2 greedy checks (set NEUROMZ_GPT2 to gpt2.nmz, made by import-gpt2)"
fi
check 1 "reads BPE tokens" "$B" -m "$T/b.nmz" trace --text "Hi"
check 0 "Assistant: " "$B" -m "$T/b.nmz" chat --say "Hi there" --say "What is two plus two?" --length 12 --seed 1
check 1 "temperature must be > 0" "$B" -m "$T/b.nmz" chat --say "Hi" --temperature 0
check 1 "unknown option" "$B" -m "$T/b.nmz" chat --frob
check 1 "BPE tokenizer" "$B" -m "$T/g.nmz" chat --say "Hi"
check 0 "byte-level BPE from" "$B" new text embed:16 pos:learned:32 block:heads=2 ln vocab:tied:nobias --tokenizer "$T/b.nmz" -o "$T/b2.nmz"
check 0 "byte-level BPE tokens as ids" "$B" new text embed:16 pos:learned:32 block:heads=2 ln vocab:tied --tokenizer "$T/b.nmz"
check 0 "a learned vector per token" "$B" new text embed:16 pos:learned:32 block:heads=2 ln vocab:tied --tokenizer "$T/b.nmz"
check 0 "no bias, GPT-2" "$B" new text embed:16 pos:learned:32 block:heads=2:gelu_tanh ln vocab:tied:nobias --tokenizer "$T/b.nmz"
check 1 "not both" "$B" new text embed:16 block vocab:tied --data "$T/dlg.txt" --bpe 300 --tokenizer "$T/b.nmz"
check 1 "257 .. 1000000" "$B" new text embed:16 block vocab:tied --data "$T/dlg.txt" --bpe 10
check 1 "trains the tokenizer on --data" "$B" new text embed:16 block vocab:tied --bpe 300
check 1 "usage: import-gpt2" "$B" import-gpt2
check 1 "import-gpt2" "$B" import-gpt2 "$T/no-such-dir"

# --- CIFAR-10 (only when `cmake --build build --target data-cifar10` has been run)
check 0 "\[preset\]" "$B" new --preset cifar10-cnn --epochs 1 -o "$T/cf.nmz"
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
    check 0 "\[preset\]" "$B" new --preset mnist-cnn --epochs 1 -o "$T/m.nmz"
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
check 1 "positive integer" "$B" new 2 x 1
check 1 "is not an activation" "$B" new 2 4:swish 1
check 1 "is not an activation" "$B" new 2 4:relu:magic 1
check 1 "only leaky_relu" "$B" new 2 4:tanh=3 1
check 1 "softmax" "$B" new 2 4 1 --loss ce
check 1 "needs a value" "$B" new 2 4 1 --lr
check 1 "positive number" "$B" new 2 4 1 --lr -3
check 1 "momentum" "$B" new 2 4 1 --momentum 1.5
check 1 "unknown option" "$B" new 2 4 1 --bogus
check 1 "output" "$B" -m "$T/xor.nmz" train examples/xor_and.csv
check 1 "cannot open" "$B" -m "$T/xor.nmz" train "$T/missing.csv"
check 1 "expected 2 input" "$B" -m "$T/xor.nmz" predict 1
check 1 "too many" "$B" -m "$T/xor.nmz" predict 1 2 3
check 1 "not a number" "$B" -m "$T/xor.nmz" predict 1 abc
check 1 "target is needed" "$B" -m "$T/xor.nmz" trace 1 0
check 1 "expected 1 target" "$B" -m "$T/xor.nmz" trace 1 0 --target
check 1 "cannot open" "$B" -m "$T/nope.nmz" show
printf 'garbage that is not a model' >"$T/bad.nmz"
check 1 "not a NeuroMZ model" "$B" load "$T/bad.nmz"
head -c 100 "$T/xor.nmz" >"$T/trunc.nmz"
check 1 "end of file" "$B" load "$T/trunc.nmz"
check 2 "needs a file" "$B" show -m
printf '1,2,3\n4,5\n' >"$T/ragged.csv"
check 1 "expected 3 columns" "$B" -m "$T/xor.nmz" train "$T/ragged.csv"

# --- devices: --device, set --device, show device; the same checks pass
# with and without CUDA (built without it, or no usable GPU: auto = the CPU)
check 0 "Devices:" "$B" show device
check 0 "cpu    ready" "$B" --device cpu show device
check 0 "\[yours\]" "$B" --device=cpu show device
check 2 "takes auto, cpu or cuda" "$B" --device tpu show device
check 2 "gpu_driver is native or cudnn" "$B" --gpu-driver tpu show device   # C34
check 0 "Devices:" "$B" --gpu-driver cudnn show device   # with or without a GPU and cuDNN
check 2 "needs auto, cpu or cuda" "$B" --device
check 2 "takes auto, cpu or cuda" "$B" new 2 4 1 --device gpu
check 0 "device  " "$B" new 2 4 1
check 0 "device: cpu \[yours\]" "$B" -m "$T/xor.nmz" train examples/xor.csv --device cpu --epochs 3
check 0 "Device: cpu \[yours\]" "$B" set --device cpu
check 1 "no network loaded" "$B" set --device cpu --lr 0.1
printf 'set --device cpu\nshow device\nload %s/xor.nmz\ntrain examples/xor.csv --epochs 2 --device auto\nshow device\n' \
    "$T" >"$T/dev1"
stdin_check 0 "requested: cpu" "$T/dev1"   # train --device: that run only
printf 'new 2 4 1 --device gpu\nset --device npu\n' >"$T/dev2"
stdin_check 1 "takes auto, cpu or cuda" "$T/dev2"
if "$B" show device 2>/dev/null | grep -q "^  cuda   ready"; then
    echo "     (a usable GPU: the GPU checks run)"
    check 0 "device: cuda \[auto\]" "$B" -m "$T/xor.nmz" train examples/xor.csv --epochs 3
    check 0 "GPU memory" "$B" -m "$T/xor.nmz" train examples/xor.csv --device cuda --epochs 3 -o "$T/gpu.nmz"
    check 0 "accuracy" "$B" --device cpu -m "$T/gpu.nmz" test examples/xor.csv   # a GPU file on the CPU
    check 0 "PASS" "$B" --device cuda -m "$T/gpu.nmz" gradcheck 0.3 0.7 --target 1
    check 0 "WEIGHT UPDATE" "$B" --device cuda -m "$T/gpu.nmz" trace 1 1 --target 0
    check 0 "compute capability" "$B" --device cuda show device
    check 1 "out of GPU memory" env NMZ_CUDA_MEMORY=0.0001 "$B" --device cuda -m "$T/xor.nmz" train examples/xor.csv
else
    echo "     (no usable GPU: auto is the CPU, --device cuda fails cleanly)"
    check 0 "device: cpu \[auto\]" "$B" -m "$T/xor.nmz" train examples/xor.csv --epochs 3
    check 1 "--device cuda" "$B" --device cuda new 2 4 1
    check 1 "--device cuda" "$B" -m "$T/xor.nmz" train examples/xor.csv --device cuda
    check 0 "not usable\|not built in" "$B" show device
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
        --set "jobs.dir=$S/jobs" --set "logging.audit_file=$S/audit.log" >"$S/out" 2>&1 &
    SRV_PID=$!
    i=0
    while [ ! -s "$S/port" ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i + 1)); done
    PORT=$(tr -d '\r\n' <"$S/port" 2>/dev/null)
    case $PORT in '' | *[!0-9]* | 0) # never a profile without its port (it would mean the default, 6769)
        echo "FAIL: the test server did not write its port (see $S/out): stopping before any remote check"
        kill "$SRV_PID" 2>/dev/null
        exit 1 ;;
    esac
    NMZ_TEST_PORTS="$NMZ_TEST_PORTS $PORT"
    echo "     (a neuromz-server on port $PORT: the remote checks run)"
    printf 'default = local\n[srv]\nhost = 127.0.0.1:%s\ntoken = %s\nsave = server\n[local]\nmode = local\n' \
        "$PORT" "$TOK" >"$T/client.conf"
    printf 'default = srv\n[srv]\nhost = 127.0.0.1\nport = %s\ntoken = %s\n' "$PORT" "$TOK" >"$T/client2.conf"
    NEUROMZ_CLIENT_CONFIG="$T/client.conf"
    export NEUROMZ_CLIENT_CONFIG
    check 0 "Device on server 127.0.0.1" "$B" --profile srv show device
    check 0 "cpu    ready" "$B" --profile srv show device
    check 0 "Created a network with 17 parameters" "$B" --profile srv new 2 4 1 --name sm-xor
    check 0 "built on server 127.0.0.1" "$B" --profile srv new 2 4 1 --name sm-xor2
    check 1 "conflict" "$B" --profile srv new 2 4 1 --name sm-xor
    check 1 "layer spec" "$B" --profile srv new 2 x 1 --name sm-bad
    check 0 "uploaded" "$B" --profile srv -m sm-xor train examples/xor.csv
    check 0 "Converged" "$B" --profile srv -m sm-xor train examples/xor.csv --lr 0.5
    # NEUROMZ_TIMING (C19): on stderr only; `-m NAME train` describes the model once; the known file is not read
    NEUROMZ_TIMING=1 "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 2 >"$T/tm.out" 2>"$T/tm.err"
    check 0 "epoch(s): loss" cat "$T/tm.out"
    check 0 "client.hashes hit (the file is not read)" cat "$T/tm.err"
    check 0 "jobs.train: answered" cat "$T/tm.err"
    check 0 "^1$" grep -c "models.describe: answered" "$T/tm.err"
    check 0 "event end succeeded" cat "$T/tm.err"
    check_not 0 "timing:" cat "$T/tm.out"
    check_not 0 "timing:" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 1
    check 0 "running on device cpu" "$B" --profile srv -m sm-xor train examples/xor.csv --epochs 3 --device cpu
    check 1 "--lr needs a positive number" "$B" --profile srv -m sm-xor train examples/xor.csv --lr -1
    check 0 "accuracy 100.0%" "$B" --profile srv -m sm-xor test examples/xor.csv
    check 0 "computed on server" "$B" --profile srv -m sm-xor predict 1 0
    check 0 "Saved model sm-xor" "$B" --profile srv -m sm-xor save "$T/sm.nmz"
    check 0 "accuracy 100.0%" "$B" --profile local -m "$T/sm.nmz" test examples/xor.csv   # the server's file, here
    # save --no-optimizer, the option before or after the file: the server leaves the state out
    check 0 "without the optimizer state;" "$B" --profile srv -m sm-xor save --no-optimizer "$T/slim.nmz"
    check 0 "without the optimizer state;" "$B" --profile srv -m sm-xor save "$T/slim2.nmz" --no-optimizer
    check 0 "" cmp "$T/slim.nmz" "$T/slim2.nmz"
    check 0 "Saved" "$B" --profile local -m "$T/sm.nmz" save --no-optimizer "$T/slim-here.nmz"
    check 0 "" cmp "$T/slim.nmz" "$T/slim-here.nmz"   # the same bytes as a local save
    check 0 "smaller" sh -c "[ \$(wc -c <'$T/slim.nmz') -lt \$(wc -c <'$T/sm.nmz') ] && echo smaller"
    check 0 "accuracy 100.0%" "$B" --profile local -m "$T/slim.nmz" test examples/xor.csv
    check 1 "usage: save" "$B" --profile srv -m sm-xor save a b
    check 0 "Uploaded" "$B" --profile srv load "$T/reg.nmz"
    check 0 "accuracy n/a" "$B" --profile srv -m reg test "$T/reg.csv"
    check_not 0 "confusion" "$B" --profile srv -m reg test "$T/reg.csv"
    # studies on the server (DESIGN C12-C17, S36-S38)
    check 0 "built on server" "$B" --profile srv new 2 6 1 --seed 3 --name sm-st --overwrite
    check 0 "3 datasets" "$B" --profile srv -m sm-st train "$T/m1.csv" "$T/m3.csv" "$T/m2.nmzd" --epochs 2 --shuffle-files --seed 2
    # float64 columns on a server (C35): uploaded as they are, the windows scaled there from the exact prices
    check 0 "Uploaded" "$B" --profile srv load "$T/gw.nmz"
    check 0 "loss" "$B" --profile srv -m gw test "$T/gold64.nmzd" --inputs open..close --targets next --window 6 \
        --window-scale minmax --scale-targets same
    "$B" --profile srv -m gw test "$T/gold64.nmzd" --inputs open..close --targets next --window 6 --window-scale minmax \
        --scale-targets same 2>&1 | grep "^ *loss" >"$T/r_gold64"
    "$B" --profile srv -m gw test "$T/gold.csv" --inputs open..close --targets next --window 6 --window-scale minmax \
        --scale-targets same 2>&1 | grep "^ *loss" >"$T/r_gold"
    check 0 "loss" cat "$T/r_gold"
    check 0 "" cmp "$T/r_gold" "$T/r_gold64"   # the server's windows: the CSV's equal the float64 file's
    # compressed uploads (C36, P77): zstd when the server takes it; --no-compress and compress = no send it plain
    awk 'BEGIN { for (i = 0; i < 4000; i++) printf "%.3f,%.3f,%d\n", 2650 + (i % 97) * 0.013, 2649 + (i * 7 % 89) * 0.011, i % 3 }' >"$T/z1.csv"
    cp "$T/z1.csv" "$T/z2.csv"; echo "1.000,2.000,1" >>"$T/z2.csv"
    cp "$T/z1.csv" "$T/z3.csv"; echo "1.000,2.000,2" >>"$T/z3.csv"
    check 0 "sent zstd-compressed" "$B" --profile srv datasets upload "$T/z1.csv"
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
    check 0 "Training model sm-st" "$B" --profile srv -m sm-st train @"$T/months.txt" --epochs 1 --lr-steps 0.1x1,0.01
    check 0 "Training model sm-st" "$B" --profile srv -m sm-st train "$T/m1.csv" --inputs a,b --targets y --epochs 1
    check 0 "Predicted 5 rows" "$B" --profile srv -m sm-st predict --data "$T/m2.csv" --out "$T/rp.csv" --limit 5
    check 0 "Saved model sm-st" "$B" --profile srv -m sm-st save "$T/smst.nmz"
    check 0 "Predicted 5 rows" "$B" --profile local -m "$T/smst.nmz" predict --data "$T/m2.csv" --out "$T/lp.csv" --limit 5
    check 0 "" cmp "$T/rp.csv" "$T/lp.csv"   # the server's rows are the program's, bit for bit
    check 0 "per-row predictions and targets" "$B" --profile srv -m sm-st test "$T/m1.csv" --out "$T/rt.csv"
    check 0 "Input importance" "$B" --profile srv -m sm-st show importance --data "$T/m1.csv" --repeats 2
    # the verdicts remotely: the same model, the same words (C31)
    check 0 "built on server" "$B" --profile srv new 1 1 --loss mse --seed 2 --name sm-lin --overwrite
    check 0 "Training model sm-lin" "$B" --profile srv -m sm-lin train "$T/lin.csv" --epochs 100
    check 0 "below zero (shuffling it lowered the loss: the whole interval is under 0) in 1 group(s): x" \
        "$B" --profile srv -m sm-lin show importance --data "$T/inv.csv" --repeats 3
    check 0 '"verdict": "below_zero"' "$B" --json --profile srv -m sm-lin show importance --data "$T/inv.csv" --repeats 3
    # jobs without waiting, batches, deleting (DESIGN C20, S41, S42)
    check 0 "detached: .jobs wait" "$B" --profile srv -m sm-st train "$T/m1.csv" --epochs 2 --detach
    JD=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "Job $JD (train of sm-st" "$B" --profile srv jobs wait "$JD"
    check 0 '"detached": true' "$B" --json --profile srv -m sm-st predict --data "$T/m2.csv" --detach
    check 0 "Created batch" "$B" --profile srv batch create smoke
    BD=$("$B" --profile srv batch list 2>/dev/null | awk '$1 ~ /^b[0-9]+$/ {print $1; exit}')
    check 0 "in batch $BD" "$B" --profile srv -m sm-st test "$T/m1.csv" --detach --queue-batch "$BD"
    JT=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "loss " "$B" --profile srv jobs wait "$JT"
    check 0 "^out0,target0" "$B" --profile srv jobs output "$JT"
    check 0 "1 with state succeeded in batch $BD" "$B" --profile srv jobs list --state succeeded --queue-batch "$BD"
    check 0 "rows (100%)" "$B" --profile srv jobs list
    check 0 "mini-batches" "$B" --profile srv show progress-status
    check 0 "Deleted batch $BD and its 1 job" "$B" --profile srv batch delete "$BD"
    check 0 "Deleted job $JD" "$B" --profile srv jobs delete "$JD"
    check 1 "no job $JD" "$B" --profile srv jobs show "$JD"
    check 1 "for the commands that run as jobs" "$B" --profile srv -m sm-st predict 0.5 0.25 --detach
    # a batch past the queue's limits is taken whole, the rest held (S46, C33): two workers run two long
    # jobs, one waits in the queue (max_queued_jobs 1), the fourth is held whatever the timing
    check 0 "max_queued_jobs" "$B" --profile srv settings set max_queued_jobs 1 --user admin
    check 0 "Created batch" "$B" --profile srv batch create held
    BH=$("$B" --profile srv batch list 2>/dev/null | awk '$1 ~ /^b[0-9]+$/ {print $1; exit}')
    for k in 1 2 3 4; do
        "$B" --profile srv new 2 6 1 --seed $k --name "sm-h$k" --overwrite >/dev/null 2>&1
        [ $k -lt 4 ] && "$B" --profile srv -m "sm-h$k" train "$T/m1.csv" --epochs 10000 --batch 1 --target-loss 0 \
            --detach --queue-batch "$BH" >/dev/null 2>&1
    done
    check 0 "is held on .*, in batch $BH (for room in the queue" "$B" --profile srv -m sm-h4 train "$T/m1.csv" \
        --epochs 10000 --batch 1 --target-loss 0 --detach --queue-batch "$BH"
    JH=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "waiting for room in the queue" "$B" --profile srv jobs show "$JH"
    check 0 " held " "$B" --profile srv jobs list --state held
    check 0 "held for room in the queue" "$B" --profile srv batch show "$BH"
    check 0 "held for room in the queue" "$B" --profile srv show progress-status
    check 0 "Cancelled the queued and running jobs of batch $BH" "$B" --profile srv batch cancel "$BH"
    check 0 "cancelled" "$B" --profile srv jobs show "$JH"
    check 0 "max_queued_jobs" "$B" --profile srv settings set max_queued_jobs inherit --user admin
    check 0 "build " "$B" --profile srv show server   # its build (C32, P73)
    # data without a job (C29): names printed, and taken by the job commands
    check 0 "^Dataset m1-csv-" "$B" --profile srv datasets upload "$T/m1.csv"
    check 0 "3 of 3 file(s)" "$B" --profile srv datasets upload "$T/m*.csv"
    check 0 '"datasets": \[{"file": ' "$B" --json --profile srv datasets upload @"$T/months.txt"
    DS1=$("$B" --profile srv datasets upload "$T/m1.csv" 2>/dev/null | awk '/^Dataset/ {sub(":", "", $2); print $2; exit}')
    check 0 "Training model sm-st" "$B" --profile srv -m sm-st train "$DS1" --epochs 1
    check 0 "Tested on $DS1" "$B" --profile srv -m sm-st test "$DS1"
    check 1 "no dataset of that name on the server" "$B" --profile srv -m sm-st test no-such-dataset
    check 0 "usage: datasets list" "$B" help datasets
    # jobs on one model queue in order (S44): both accepted, the second waits for the first
    check 0 "detached" "$B" --profile srv -m sm-st train "$DS1" --epochs 3 --detach
    check 0 "detached" "$B" --profile srv -m sm-st train "$DS1" --epochs 1 --detach
    J2=$("$B" --profile srv jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 0 "Job $J2 (train of sm-st" "$B" --profile srv jobs wait "$J2"
    check 0 "seeds of the repeats" "$B" --profile srv -m sm-st show importance --data "$T/m1.csv" --groups @"$T/groups.txt" --repeats 2
    check 0 "in this order for epoch 1" sh -c "'$B' --profile local -m '$T/smst.nmz' train '$T/m1.csv' '$T/m2.csv' --shuffle-files-from 2 --epochs 2"
    check 0 "Training model sm-st" "$B" --profile srv -m sm-st train "$T/m1.csv" "$T/m2.csv" --shuffle-files-from 2 --epochs 2
    "$B" --profile local new 2 6 1 --seed 3 -o "$T/es.nmz" >/dev/null 2>&1   # as st.nmz was at the local check
    "$B" --profile local -m "$T/es.nmz" train "$T/noise.csv" --epochs 8 --patience 20 --val 0.3 --lr 1 --target-loss 0 2>&1 |
        grep '^Finished' | sed 's/, [0-9.]*s.*//' >"$T/l_end"
    "$B" --profile srv load "$T/es.nmz" >/dev/null 2>&1
    "$B" --profile srv -m es train "$T/noise.csv" --epochs 8 --patience 20 --val 0.3 --lr 1 --target-loss 0 2>&1 |
        grep '^Finished' | sed 's/, [0-9.]*s.*//' >"$T/r_end"
    check 0 "the epoch limit" cat "$T/r_end"
    check 0 "" cmp "$T/l_end" "$T/r_end"   # the same words and numbers locally and on the server
    # predict --rows: in requests the server's max_frame takes, the same lines as locally (C23)
    "$B" --profile srv -m sm-st save "$T/smst2.nmz" >/dev/null 2>&1
    "$B" --profile local -m "$T/smst2.nmz" predict --rows "$T/rows.txt" | grep -v '^Using model' >"$T/lr.txt"   # both sides through grep (CRLF on Windows)
    check 0 "" sh -c "'$B' --quiet --profile srv -m sm-st predict --rows '$T/rows.txt' | grep -v '^Using model' | cmp - '$T/lr.txt'"
    printf 'predict 0.5 0.25\npredict 0.5 0.25\n' >"$T/rs2"
    check 0 "" sh -c "[ \$(NEUROMZ_CLIENT_CONFIG='$T/client2.conf' '$B' -m sm-st < '$T/rs2' | grep -c 'computed on') -eq 1 ]"   # once a session
    check_not 0 "computed on" sh -c "NEUROMZ_CLIENT_CONFIG='$T/client2.conf' '$B' --quiet -m sm-st < '$T/rs2'"
    # client.hashes is the user's only, also when it was left open (C41): a new file makes the program rewrite it
    if ! command -v cygpath >/dev/null 2>&1; then
        cp "$T/m1.csv" "$T/m1-private.csv"
        chmod 644 "$T/client.hashes"
        check 0 "epoch" "$B" --profile srv -m sm-st train "$T/m1-private.csv" --epochs 1
        check 0 "^-rw-------" ls -l "$T/client.hashes"
    fi
    # the timing trace with --json: the same steps on stderr (C24)
    check 0 "client.hashes hit" sh -c "NEUROMZ_TIMING=1 '$B' --json --profile srv -m sm-st train '$T/m1.csv' --epochs 1 2>&1 >/dev/null"
    check_not 0 "timing:" sh -c "NEUROMZ_TIMING=1 '$B' --json --profile srv -m sm-st train '$T/m1.csv' --epochs 1 2>/dev/null"
    check 0 "built on server" "$B" --profile srv new 6x2 lstm:6 last 1 --name sm-w --overwrite
    check 0 "Training model sm-w" "$B" --profile srv -m sm-w train "$T/ser.csv" --window 6 --stride 2 --inputs open,close \
        --targets next --series sym --window-scale last --scale-ref close --scale-targets same --epochs 1
    # one bar file, both splits, on the server too (C43, P82): the same validation loss as here
    check 0 "Saved" "$B" new 6x2 lstm:6 last 1 --seed 5 -o "$T/vw.nmz"
    check 0 "Uploaded" "$B" --profile srv load "$T/vw.nmz"
    VW="--window 6 --inputs open,close --targets next --window-rows tr --val-file $T/split.csv --val-window-rows va --epochs 2"
    # shellcheck disable=SC2086
    check 0 "" sh -c "'$B' --json --profile srv -m vw train '$T/split.csv' $VW | grep -o '\"val_loss\": [-0-9.e]*' >'$T/vw-remote' &&
        '$B' --json -m '$T/vw.nmz' train '$T/split.csv' $VW | grep -o '\"val_loss\": [-0-9.e]*' >'$T/vw-local' &&
        test -s '$T/vw-local' && cmp '$T/vw-remote' '$T/vw-local'"
    # study windows on the server (P69)
    check 0 "Training model sm-w" "$B" --profile srv -m sm-w train "$T/ser.csv" --window 6 --inputs open,close --targets next \
        --series sym --window-scale minmax:-1,1 --scale-columns close --scale-only open --scale-targets diff --epochs 1
    printf 'a,b,y\n1,2,3\n4,5\n' >"$T/bad.csv"
    check 1 "bad.csv:3: expected 3 columns, found 2" "$B" --profile srv -m sm-st train "$T/bad.csv" --epochs 1
    if "$B" --profile srv show device 2>/dev/null | grep -q "^  cuda   ready"; then
        check 0 "Released the GPU" "$B" --profile srv release   # a CUDA build on a machine with a GPU
    else
        check 1 "no usable GPU" "$B" --profile srv release
    fi
    check 0 "computed on server" "$B" --profile srv --keep-alive 1m -m sm-st predict 0.5 0.25
    check 1 "keep_alive" "$B" --profile srv --keep-alive soon -m sm-st predict 0.5 0.25
    check 0 '"command": "predict", "ok": true, "outputs"' "$B" --json --profile srv -m sm-st predict 0.5 0.25
    check_not 0 "Server server" "$B" --profile srv show server
    check 0 "Uploaded" "$B" --profile srv load "$T/sm.nmz"
    check 0 "Using model sm" "$B" --profile srv load sm
    check 0 "TRACE computed on server" "$B" --profile srv -m sm-xor trace 1 1 --target 0 --json "$T/remote.jsonl"
    check 0 '"phase":"backward"' cat "$T/remote.jsonl"
    check 0 "dense 2->4" "$B" --profile srv -m sm-xor show
    # a server's model is shown from its structure and the values each view prints, never downloaded (C42):
    # every view prints what it prints for the same model saved here
    check 0 "its structure and the values shown" "$B" --profile srv -m sm-xor show
    check 0 "Saved model sm-xor" "$B" --profile srv -m sm-xor save "$T/shown.nmz"
    NOHEAD="grep -v -e '^Using model' -e '^(model ' -e '^Network ' -e '^Parameters of '" # the lines that name where the model is
    for view in "" "params" "weights" "weights --full"; do
        # shellcheck disable=SC2086
        check 0 "" sh -c "'$B' --profile srv -m sm-xor show $view | $NOHEAD >'$T/v-remote' &&
            '$B' --profile local -m '$T/shown.nmz' show $view | $NOHEAD >'$T/v-local' && cmp '$T/v-remote' '$T/v-local'"
    done
    check 0 "" sh -c "'$B' --profile srv -m sm-xor show weights --csv '$T/w-remote.csv' >/dev/null &&
        '$B' --profile local -m '$T/shown.nmz' show weights --csv '$T/w-local.csv' >/dev/null && cmp '$T/w-remote.csv' '$T/w-local.csv'"
    check 0 "" sh -c "'$B' --profile srv -m sm-xor show sample 4 --data examples/xor.csv | $NOHEAD >'$T/v-remote' &&
        '$B' --profile local -m '$T/shown.nmz' show sample 4 --data examples/xor.csv | $NOHEAD >'$T/v-local' && cmp '$T/v-remote' '$T/v-local'"
    check 0 "built on server" "$B" --profile srv new 1x6x6 conv:3:3:relu pool:2 4:relu 2:softmax --name sm-conv --seed 3
    check 0 "Saved model sm-conv" "$B" --profile srv -m sm-conv save "$T/conv-shown.nmz"
    check 0 "" sh -c "'$B' --profile srv -m sm-conv show filters | $NOHEAD >'$T/v-remote' &&
        '$B' --profile local -m '$T/conv-shown.nmz' show filters | $NOHEAD >'$T/v-local' && cmp '$T/v-remote' '$T/v-local'"
    check 1 "Save it" "$B" --profile srv -m sm-xor show gates --text "ab"
    check 1 "Save it" "$B" --profile srv -m sm-xor show attention --text "ab"
    check 0 "built on server" "$B" --profile srv new --preset names --data examples/names_en.txt --name sm-names
    check 0 "epoch(s)" "$B" --profile srv -m sm-names train examples/names_en.txt --epochs 1
    check 0 " 1\. " "$B" --profile srv -m sm-names generate --count 3 --seed 4
    # generation on the server (C37, P78): streamed, top-p, stops, the penalty, a BPE model
    check 0 "Uploaded" "$B" --profile srv load "$T/b.nmz"
    # without the CRs of Windows on both sides: Git Bash's grep keeps or drops a CR depending on how the
    # streamed pieces reach the pipe, so the last line's CR came and went from run to run
    "$B" --profile srv -m b $G --continuation 2>/dev/null | tr -d '\r' | grep -a -v "^Using model\|^(generated on" >"$T/rgen"
    "$B" -m "$T/b.nmz" $G --continuation 2>/dev/null | tr -d '\r' >"$T/lgen"
    check 0 "" cmp "$T/rgen" "$T/lgen"          # the server's text is the program's (the same kernels, the same seed)
    check 0 "generated on" "$B" --profile srv -m b generate --length 5 --prime User: --end
    # the server's model cache (C38, its S55): the model stayed loaded; show server counts it
    check 0 "the model was in the server's memory" "$B" --profile srv -m b generate --length 5 --prime User: --end
    check 0 "Model cache: [1-9][0-9]* model.* held (0 in use), [0-9.]* MiB of [0-9]* MiB, .* [1-9][0-9]* hit" \
        "$B" --profile srv show server
    check 0 "TRACE computed on server" "$B" --profile srv -m sm-names trace --text "Anna"
    check 1 "runs locally only" "$B" --profile srv -m sm-xor step 1 1 --target 0
    check 1 "runs locally only" "$B" --profile srv chat --say "Hi"
    check 1 "runs locally only" "$B" --profile srv import-gpt2 "$T"
    check 1 "no model selected" "$B" --profile srv test examples/xor.csv
    check 1 "unauthorized" "$B" --host "127.0.0.1:$PORT" --token wrong-token-0123456789abcdef show device
    check_not 1 "(profile" "$B" --host "127.0.0.1:$PORT" --token wrong-token-0123456789abcdef show device   # no profile was used
    check 1 "cannot connect" "$B" --host 127.0.0.1:1 show device
    check 2 "no \[nope\]" "$B" --profile nope show device
    check 0 "output" "$B" --profile local -m "$T/sm.nmz" predict 1 0   # local mode is unchanged
    printf 'new 2 3 1 --name sm-shell\ntrain examples/xor.csv --epochs 20\nshow device\nsave %s/shell.nmz\n' "$T" >"$T/rs1"
    check 0 "Saved model sm-shell" sh -c "NEUROMZ_CLIENT_CONFIG='$T/client2.conf' '$B' < '$T/rs1'"
    check 0 "event=job" cat "$S/server.log"
    # the server's own commands (DESIGN C10, C11), in tokens mode
    check 0 "Limits (the server's)" "$B" --profile srv show server
    check 0 "persistent-jobs" "$B" --profile srv show server
    check 0 "project default" "$B" --profile srv show server   # every command names the project
    check 0 "sm-xor " "$B" --profile srv models list
    check 1 "--overwrite. replaces it" "$B" --profile srv new 2 4 1 --name sm-xor
    check 0 "built on server" "$B" --profile srv new 2 4 1 --name sm-xor --overwrite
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
    check 0 "Deleted model sm-xor2" "$B" --profile srv models delete sm-xor2
    DSN=$("$B" --profile srv datasets list 2>/dev/null | awk '/xor-csv/ {print $1; exit}')
    check 0 "Deleted dataset $DSN" "$B" --profile srv datasets delete "$DSN"
    check 1 "is a command of a neuromz-server" "$B" --profile local jobs list
    kill "$SRV_PID" 2>/dev/null
    wait "$SRV_PID" 2>/dev/null
    # --- users mode: an admin made with --create-admin, users, projects, tokens (DESIGN S28, C9)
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
    while [ ! -s "$U/port" ] && [ $i -lt 100 ]; do sleep 0.1; i=$((i + 1)); done
    UPORT=$(tr -d '\r\n' <"$U/port" 2>/dev/null)
    case $UPORT in '' | *[!0-9]* | 0)
        echo "FAIL: the users-mode test server did not write its port (see $U/out): stopping"
        kill "$USR_PID" "$SRV_PID" 2>/dev/null
        exit 1 ;;
    esac
    NMZ_TEST_PORTS="$NMZ_TEST_PORTS $UPORT"
    printf '[root]\nhost = 127.0.0.1:%s\nuser = root\npassword_env = SMOKE_ROOT_PW\n[alice]\nhost = 127.0.0.1:%s\nuser = alice\npassword_env = SMOKE_ALICE_PW\n[bob]\nhost = 127.0.0.1:%s\nuser = bob\npassword_env = SMOKE_BOB_PW\n[bad]\nhost = 127.0.0.1:%s\nuser = root\npassword = plain\n' \
        "$UPORT" "$UPORT" "$UPORT" "$UPORT" >"$T/client3.conf"
    NEUROMZ_CLIENT_CONFIG="$T/client3.conf"
    SMOKE_ROOT_PW="root password 1234"
    SMOKE_ALICE_PW="alice password 1"
    export NEUROMZ_CLIENT_CONFIG SMOKE_ROOT_PW SMOKE_ALICE_PW
    check 2 "never kept in client.conf" "$B" --profile bad show server
    # no password to be had (no variable, no terminal): that error alone, not a misleading "out of memory"
    check 1 "no password for bob" sh -c "env -u SMOKE_BOB_PW '$B' --profile bob show server </dev/null"
    check_not 1 "out of memory" sh -c "env -u SMOKE_BOB_PW '$B' --profile bob show server </dev/null"
    check 0 "user root, project default" "$B" --profile root show server
    check 0 "password" "$B" --profile root show server
    check 0 "Created user alice" sh -c "printf 'alice password 1\n' | '$B' --profile root user create alice --password-stdin"
    check 0 "alice" "$B" --profile root user list
    check 1 "at least 8" sh -c "printf 'short\n' | '$B' --profile root user create bob --password-stdin"
    check 0 "user alice, project alice" "$B" --profile alice show server
    check 0 "built on server" "$B" --profile alice new 2 4 1 --name um
    check 0 "Converged" "$B" --profile alice -m um train examples/xor.csv --lr 0.5
    check 0 "Progress on server" "$B" --profile alice show progress-status
    check 0 "Created project shared" "$B" --profile alice project create shared
    if ! command -v cygpath >/dev/null 2>&1; then : >>"$T/client.state" && chmod 644 "$T/client.state"; fi
    check 0 "Using project shared" "$B" --profile alice project use shared
    if ! command -v cygpath >/dev/null 2>&1; then check 0 "^-rw-------" ls -l "$T/client.state"; fi # C41
    check 0 "project shared" "$B" --profile alice models list
    check 0 "user's default project" "$B" --profile alice project use -
    check 0 "Models in shared" "$B" --profile alice --project shared models list
    # deleting jobs by role (S42): a trainer deletes her own finished jobs, not another member's
    check 0 "Created user bob" sh -c "printf 'bob password 12\n' | '$B' --profile root user create bob --password-stdin"
    check 0 "bob is trainer of project shared" "$B" --profile alice grant bob trainer --project shared
    check 0 "built on server" "$B" --profile alice --project shared new 2 4 1 --name shm
    check 0 "Converged" "$B" --profile alice --project shared -m shm train examples/xor.csv --lr 0.5
    JA=$("$B" --profile alice --project shared jobs list --limit 1 2>/dev/null | awk '$1 ~ /^j[0-9]+$/ {print $1; exit}')
    check 1 "may not delete job $JA" sh -c "SMOKE_BOB_PW='bob password 12' '$B' --profile bob --project shared jobs delete $JA"
    check 0 "Deleted job $JA" "$B" --profile alice --project shared jobs delete "$JA"
    check 0 "Deleted user bob" "$B" --profile root user delete bob
    check 0 "root is reader of project shared" "$B" --profile alice grant root reader --project shared
    check 0 "no longer a member" "$B" --profile alice revoke root --project shared
    check 0 "project:shared" "$B" --profile alice quota set 5 --project shared
    check 1 "may only tighten" "$B" --profile alice settings set max_epochs 20000 --project shared   # system 10000
    check 1 "may only tighten" "$B" --profile alice retention set client-models downloaded --project shared   # drops ttl:24
    check 0 "downloaded,ttl:12" "$B" --profile alice retention set client-models downloaded,ttl:12 --project shared
    check 0 "client_model_retention" "$B" --profile alice retention show --project shared
    check 0 "Models in alice" "$B" --profile root --project alice models list   # an admin sees every project
    "$B" --profile alice token create ci --scope read >"$T/tok.out" 2>&1
    check 0 "Created API token ci" cat "$T/tok.out"
    CI_TOK=$(awk '/^  nmz_/ {print $1; exit}' "$T/tok.out")
    check 0 "um " "$B" --host "127.0.0.1:$UPORT" --token "$CI_TOK" models list
    check 1 "forbidden" "$B" --host "127.0.0.1:$UPORT" --token "$CI_TOK" -m um train examples/xor.csv
    check 0 "ci " "$B" --profile alice token list
    check 0 "Deleted API token ci" "$B" --profile alice token delete ci
    check 1 "unauthorized" "$B" --host "127.0.0.1:$UPORT" --token "$CI_TOK" models list
    check 0 "Changed the password of alice" sh -c "printf 'alice password 2\n' | '$B' --profile alice user passwd --password-stdin"
    check 1 "user name or the password" "$B" --profile alice show server   # the old one
    SMOKE_ALICE_PW="alice password 2"
    check 0 "user alice" "$B" --profile alice show server
    check 0 "Deleted user alice" "$B" --profile root user delete alice
    check 0 "action=user_created" cat "$U/audit.log"
    kill "$USR_PID" 2>/dev/null
    wait "$USR_PID" 2>/dev/null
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
head -c 300000 /dev/zero | tr '\0' 'a' >"$T/long"
stdin_check 1 "unknown command" "$T/long"      # one 300 KB token
# without Ctrl-Z bytes: on Windows a Ctrl-Z ends text-mode input, so garbage
# that starts with one would be an empty script (exit status 0)
# LC_ALL=C: in a UTF-8 locale macOS's tr stops at the first byte that is no UTF-8, leaving a few bytes or none
# (and the shell, given nothing, exits 0)
head -c 20000 /dev/urandom | LC_ALL=C tr -d '\032' >"$T/random"
[ "$(wc -c <"$T/random")" -gt 19000 ] || echo "cli_smoke: the random input is only $(wc -c <"$T/random") bytes"
check 1 "" sh -c "\"$B\" < \"$T/random\""       # binary garbage
: >"$T/empty"
stdin_check 0 "" "$T/empty"                     # immediate EOF

echo
echo "$count CLI checks, $fails failure(s)"
if nmz_refused "$T"; then echo "cli_smoke: the isolation guard refused a run of the program"; exit 2; fi
[ "$fails" -eq 0 ]
