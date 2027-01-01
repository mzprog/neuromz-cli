#!/bin/sh
# json_contract_test.sh — the --json contract (docs/JSON.md): every command of the program, run with
# --json, prints exactly ONE JSON object on standard output, of the run's shape:
#   {"ok", "server", "model", "steps": [{"step", "ok", ...}], "error": {"message", "hint"?} when not ok}
# and no step has the text it printed ("output") or empty "messages". --jsonl prints one object per line.
#   sh tests/json_contract_test.sh NEUROMZ PYTHON [NEUROMZ_SERVER [OLDER_SERVER]]
# (Linux and Windows; on Windows from Git for Windows' sh, without the server.)
# With NEUROMZ_SERVER: the server's commands too, against a server of its own (port 0, a temporary folder). With
# OLDER_SERVER (a neuromz-server before 2.2.0, without train-plans): the program's paths for such a server too.
B=${1:?usage: json_contract_test.sh NEUROMZ PYTHON [NEUROMZ_SERVER [OLDER_SERVER]]}
PY=${2:?usage: json_contract_test.sh NEUROMZ PYTHON [NEUROMZ_SERVER [OLDER_SERVER]]}
SRV=${3:-}
OLD_SRV=${4:-}
# exit 77 (the test skipped): PYTHON does not run Python 3 (on Windows, say, the Microsoft Store's python.exe alias)
if ! "$PY" -c 'import json, sys; sys.exit(sys.version_info[0] != 3)' >/dev/null 2>&1; then
    echo "json_contract_test: skipped: $PY does not run Python 3 (it checks each JSON object)"
    exit 77
fi
here=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/nmz_json.XXXXXX") || exit 2
umask 077
if command -v cygpath >/dev/null 2>&1; then T=$(cygpath -m "$T"); fi
SRV_PID=
OLD_PID=
trap '[ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null; [ -n "$OLD_PID" ] && kill "$OLD_PID" 2>/dev/null; rm -rf "$T"' EXIT
NMZ_ISOLATE_SH="$here/isolate.sh"
. "$NMZ_ISOLATE_SH"
NMZ_TEST_PORTS=
nmz_isolate "$T" "$B" >/dev/null 2>&1 || true
if ! nmz_guard "$T"; then
    echo "json_contract_test: refusing to start: the program would not be isolated from the user's client.conf"
    exit 2
fi
fails=0
count=0
ex="$here/../examples"

# the checker: stdout is one JSON object of the contract's shape; WANT is ok, fail or any
cat >"$T/check.py" <<'EOF'
import json, sys
want, path = sys.argv[1], sys.argv[2]
text = open(path, encoding="utf-8").read()
def once(pairs): # each key once in an object (round 4a, item 9; round 4b, item 6; round 4c, item 20)
    keys = [k for k, _ in pairs]
    for k in keys:
        if keys.count(k) > 1:
            sys.exit("the key %r twice in an object" % k)
    return dict(pairs)
try:
    d = json.loads(text, object_pairs_hook=once)
except ValueError as e:
    sys.exit("not one JSON object: %s: %r" % (e, text[:300]))
if not isinstance(d, dict):
    sys.exit("not an object")
for k in ("ok", "server", "model", "steps"):
    if k not in d:
        sys.exit("no %r" % k)
if not isinstance(d["steps"], list):
    sys.exit("steps is not an array")
if want == "ok" and d["ok"] is not True:
    sys.exit("ok is not true: %r" % d.get("error"))
if want == "fail" and d["ok"] is not False:
    sys.exit("ok is not false")
if d["ok"] is False and not (isinstance(d.get("error"), dict) and d["error"].get("message")):
    sys.exit("a failed run without error.message")
if d["ok"] is True and "error" in d:
    sys.exit("error on an ok run")
for s in d["steps"]:
    if not isinstance(s, dict) or "step" not in s or "ok" not in s:
        sys.exit("a step without step/ok: %r" % s)
    for bad in ("output", "messages"):
        if bad in s:
            sys.exit("a step has %r" % bad)
    if s.get("notes") == []:
        sys.exit("empty notes")
EOF

run() { # run WANT ARGS...: one --json run (WANT ok, fail, or any: the shape alone, round 5e)
    want=$1
    shift
    count=$((count + 1))
    "$B" --json "$@" >"$T/out" 2>"$T/err"
    if nmz_refused "$T"; then
        cat "$T/err"
        echo "json_contract_test: stopped: the isolation guard refused a run"
        exit 2
    fi
    if why=$("$PY" "$T/check.py" "$want" "$T/out" 2>&1); then
        echo "ok   $*"
    else
        echo "FAIL $*: $why"
        fails=$((fails + 1))
    fi
}

run_in() { # run_in INPUT WANT ARGS...: run with INPUT (printf's escapes) on standard input (round 6b)
    printf '%b' "$1" >"$T/in"
    shift
    run "$@" <"$T/in"
}

jcheck() { # jcheck WHAT EXPR: EXPR (Python, of d: the last run's object, s: its last step, caps: the server's
    # capabilities, from caps.json) holds (round 6b)
    count=$((count + 1))
    if "$PY" "$T/jcheck.py" "$T/out" "$T/caps.json" "$2" >"$T/jc" 2>&1; then
        echo "ok   $1"
    else
        echo "FAIL $1: $(head -c 600 "$T/out") $(cat "$T/jc")"
        fails=$((fails + 1))
    fi
}
cat >"$T/jcheck.py" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
s = d["steps"][-1] if d["steps"] else {}
try:
    caps = json.load(open(sys.argv[2], encoding="utf-8"))
except (OSError, ValueError):
    caps = []
sys.exit(0 if eval(sys.argv[3]) else 1)
EOF

cd "$T" || exit 2
cp "$ex/xor.csv" "$ex/names_en.txt" .
"$B" new 2 4 1 -o xor.nmz >/dev/null 2>&1
"$B" -m xor.nmz train xor.csv -o xor.nmz >/dev/null 2>&1
"$B" new text 16 16:embed 128:rnn 53:out --vocab names_en.txt --items --epochs 1 --length 20 -o names.nmz >/dev/null 2>&1
"$B" new text 16 8:embed 8:lstm 53:out --vocab names_en.txt --epochs 1 -o lstm.nmz >/dev/null 2>&1
"$B" new text 16 8:embed 8:heads=2 53:out --vocab names_en.txt --epochs 1 -o gpt.nmz >/dev/null 2>&1
"$B" new 1x4x4 2:conv:k=3:relu 2:pool:k=2 2:softmax -o conv.nmz >/dev/null 2>&1
printf '1 1\n0 1\n' >rows.txt

# --- every local command, one object each
run ok version
run ok version --full
run ok help
run ok help train
run fail help frob
run ok new 2 4 1
run ok new --preset mnist-cnn --explain
run ok -m xor.nmz show
run ok -m xor.nmz show weights
run ok -m xor.nmz show weights --out w.csv
run ok -m conv.nmz show filters
run ok -m names.nmz show vocab
run ok -m xor.nmz show params
run ok -m lstm.nmz show gates --text anna
run ok -m gpt.nmz show attention --text anna
run ok -m xor.nmz show sample 1 --data xor.csv
run ok -m xor.nmz show importance --data xor.csv --repeats 2
run ok show device
run ok show device --full
run ok -m xor.nmz train xor.csv --epochs 3
run ok -m xor.nmz test xor.csv
run ok -m xor.nmz test xor.csv --out t.csv
run ok -m xor.nmz predict 1 1
run ok -m xor.nmz predict --rows rows.txt
run ok -m xor.nmz predict --data xor.csv --out p.csv
run ok -m xor.nmz trace 1 1 --target 0
run ok -m xor.nmz trace 1 1 --target 0 --out t.json
run ok -m xor.nmz step 1 1 --target 0
run ok -m xor.nmz gradcheck 1 1 --target 0
run ok -m names.nmz generate --count 3
run ok -m gpt.nmz generate an --length 5
run fail -m gpt.nmz generate an
run ok -m gpt.nmz set length 5 end x
run ok -m lstm.nmz compare lstm.nmz --text anna
# (round 6a) a text model's units, the vocabulary's review, the counts as options, the device's machine
"$B" new text 16 8:embed 8:heads=2 280:out --vocab names_en.txt --bpe 280 -o bpe.nmz >/dev/null 2>&1
run ok -m names.nmz tokenize anna
run ok -m bpe.nmz tokenize anna maria
run ok -m names.nmz predict an --top 3
run ok -m bpe.nmz predict an
run ok -m bpe.nmz show vocab --full
# (round 6b) generate TEXT --top N: the numbers from standard input, one step when it ends
run_in '1\n2\n0\n' ok -m names.nmz generate an --top 3
jcheck "generate --top: top, prime, text, units, ids, chosen, next" 's["top"] == 3 and s["prime"] == "an" and \
    s["units"] == "characters" and len(s["chosen"]) == 2 and [c["choice"] for c in s["chosen"]] == [1, 2] and \
    all(set(c) == {"choice", "id", "text", "bytes", "p"} for c in s["chosen"]) and len(s["next"]) == 3 and \
    all(set(c) == {"id", "text", "bytes", "p"} for c in s["next"]) and len(s["ids"]) == 4 and \
    s["text"].startswith("an") and s["ids"][2:] == [c["id"] for c in s["chosen"]] and "interrupted" not in s'
run_in 'x\n\n1\n' ok -m bpe.nmz generate an --top 2
jcheck "generate --top: a wrong number in the notes, the input's end ends it" 's["units"] == "tokens" and \
    len(s["chosen"]) == 1 and any("is not one of the numbers" in n for n in s.get("notes", []))'
run_in '' ok -m bpe.nmz generate --top 2
# (round 6b) --top has no bound but the vocabulary (the JSON's top as asked, past 2^31 too); a text holding the byte
# 0x00 (a byte-level token) is written whole, as \u0000
run ok -m bpe.nmz predict an --top 3000000000
jcheck "predict --top 3000000000: top as asked, every unit listed" 's["top"] == 3000000000 and len(s["next"]) > 10'
ZN=$("$PY" -c '
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8"))["steps"][-1]
print([k + 1 for k, u in enumerate(s["next"]) if u.get("text") == "\\x00"][0])' "$T/out")
run_in "$ZN\\n0\\n" ok -m bpe.nmz generate an --top 3000000000
jcheck "generate --top: the byte 0x00 chosen, the text whole (\\u0000)" 's["text"] == "an\x00" and \
    s["chosen"][0]["bytes"] == "00"'
count=$((count + 1))
if grep -q '"text": "an\\u0000"' "$T/out"; then echo "ok   ... written as \\u0000"; else echo "FAIL the NUL byte not as \\u0000"; fails=$((fails + 1)); fi
run_in '1\n' fail -m names.nmz generate an --top 3 --temperature 2
run_in '1\n' fail -m names.nmz generate an --top 0
# (round 6c) the network explorer's views: the stages, a slice of a stage's weights, a text's values at a stage
run ok -m names.nmz show stages
jcheck "show stages: every stage with its numbers from 1" 'len(s["stages"]) == 5 and \
    [x["stage"] for x in s["stages"]] == [1, 2, 3, 4, 5] and all(set(x) >= {"stage", "name", "layer", "source", \
    "units", "inputs", "links", "kernel", "bias", "values", "activation"} for x in s["stages"]) and \
    s["stages"][0]["links"] == "table" and s["stages"][1]["activation"] == "tanh" and s["stages"][1]["source"] == 1'
run ok -m names.nmz show weights --stage 2 --units 3-4 --inputs 1-5
jcheck "show weights --stage: the slice, a list of inputs a neuron, its biases" 's["stage"] == 2 and \
    s["links"] == "dense" and s["units"] == [3, 4] and s["inputs"] == [1, 5] and len(s["weights"]) == 2 and \
    all(len(w) == 5 for w in s["weights"]) and len(s["bias"]) == 2'
run ok -m names.nmz show weights --stage 1 --tokens 0-2 --units 1
jcheck "show weights of an embedding: token ids from 0" 's["tokens"] == [0, 2] and "inputs" not in s and \
    s["units"] == [1, 1] and len(s["weights"]) == 1 and len(s["weights"][0]) == 3 and "bias" not in s'
run ok -m names.nmz show values --text 'an\nb' --stage 2 --units 1-3
jcheck "show values: the text, its tokens, the position, input/z/a" 's["text"] == "an\nb" and \
    s["tokens"] == ["a", "n", "⏎", "b"] and s["pos"] == 3 and s["stage"] == 2 and s["activation"] == "tanh" and \
    s["units"] == [1, 3] and all(len(s[k]) == 3 for k in ("input", "z", "a"))'
run ok -m xor.nmz show values 1 0 --stage 1
jcheck "show values of a model of numbers: the inputs" 's["inputs"] == [1, 0] and "text" not in s and len(s["a"]) == 4'
run ok show weights --stage 3 --file names.nmz --units 1-2 --inputs 1-2
run fail -m names.nmz show weights --stage 9
run fail -m names.nmz show values --stage 2
run fail show stages
tok=$("$B" --json -m bpe.nmz show vocab --full 2>/dev/null | "$PY" -c '
import json, sys
d = json.load(sys.stdin)
toks = d.get("tokens") or next((s["tokens"] for s in d.get("steps", []) if "tokens" in s), [])
print(next((t["text"] for t in toks if t.get("merge")), "?"))')   # (the first merged token)
run ok -m bpe.nmz vocab remove "$tok" --dry-run
run fail -m bpe.nmz vocab remove "$tok"             # --json cannot ask: nothing removed without --yes
run ok -m bpe.nmz vocab remove "$tok" --yes
run fail -m names.nmz vocab remove a --yes          # a character model has no tokenizer
run ok -m xor.nmz train xor.csv --val-file xor.csv --val-file xor.csv --epochs 2 --health-rows 2
run ok -m xor.nmz test xor.csv --confusion-max 4
run ok set device cpu
run ok pack xor.csv --out x.nmzd
run ok -m xor.nmz save copy.nmz
run ok -m xor.nmz set lr 0.1
run ok set device cpu
run ok -m xor.nmz reinit 3
run ok -m xor.nmz clear
run ok load xor.nmz
run fail import no-such-checkpoint
run fail -m xor.nmz train no-such.csv
run fail -m xor.nmz test 1 1
run fail -m no-such.nmz predict 1 1
run fail frobnicate
run fail -m
run fail jobs list   # a server's command in local mode
# a shell whose stdin is a pipe: still one object, a step per line
count=$((count + 1))
printf 'load xor.nmz\npredict 1 1\npredict 0 1\n' | "$B" --json >"$T/out" 2>"$T/err"
if why=$("$PY" "$T/check.py" ok "$T/out" 2>&1) && [ "$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["steps"]))' "$T/out")" = 3 ]; then
    echo "ok   a piped shell: one object, 3 steps"
else
    echo "FAIL a piped shell: $why"
    fails=$((fails + 1))
fi
# --jsonl: one object per line, one line per step
count=$((count + 1))
printf 'load xor.nmz\npredict 1 1\n' | "$B" --jsonl >"$T/out" 2>"$T/err"
if "$PY" -c '
import json, sys
lines = open(sys.argv[1]).read().splitlines()
assert len(lines) == 2, lines
for l in lines:
    assert isinstance(json.loads(l), dict)
' "$T/out" 2>"$T/why"; then
    echo "ok   --jsonl: one object per line"
else
    echo "FAIL --jsonl: $(cat "$T/why")"
    fails=$((fails + 1))
fi
# Ctrl-C while a --json shell waits for its next line: the stopped object with the steps that ended (round 4a,
# item 6; POSIX). Python starts it with Ctrl-C's default (a background job of sh ignores it, and so does the
# program then)
if [ -z "$(command -v cygpath)" ]; then
    count=$((count + 1))
    if why=$("$PY" - "$B" 2>&1 <<'PYEOF'
import json, signal, subprocess, sys, time
p = subprocess.Popen([sys.argv[1], "--json"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
p.stdin.write(b"load xor.nmz\npredict 1 1\n")
p.stdin.flush()
time.sleep(2)
p.send_signal(signal.SIGINT)
out = p.stdout.read()
rc = p.wait()
p.stdin.close()
d = json.loads(out)
if d.get("ok") is not False or d.get("stopped") is not True or [s["step"] for s in d["steps"]] != ["load", "predict"]:
    sys.exit("%r" % d)
if d["error"]["message"] != "Stopped (Ctrl-C)" or not d["model"] or rc != -signal.SIGINT:
    sys.exit("exit %d: %r" % (rc, d))
PYEOF
    ); then
        echo "ok   a --json shell, Ctrl-C: the stopped object with its 2 steps, ended by the signal"
    else
        echo "FAIL a --json shell, Ctrl-C: $why"
        fails=$((fails + 1))
    fi
fi

# --- the server's commands (a server of the test's own)
if [ -n "$SRV" ] && [ -f "$SRV" ]; then
    S="$T/srv"
    mkdir -p "$S"
    TOK=json-admin-token-0123456789abcdef
    printf 'admin admin %s\n' "$TOK" >"$S/tokens.conf"
    "$SRV" --port 0 --port-file "$S/port" --models-dir "$S/models" --datasets-dir "$S/datasets" \
        --tokens-file "$S/tokens.conf" --log-file "$S/server.log" --set "auth.accounts_file=$S/accounts.json" \
        --set "jobs.dir=$S/jobs" --set "logging.audit_file=$S/audit.log" >"$S/out" 2>&1 &
    SRV_PID=$!
    i=0
    while [ ! -s "$S/port" ] && [ $i -lt 600 ] && kill -0 "$SRV_PID" 2>/dev/null; do sleep 0.1; i=$((i + 1)); done # (a loaded machine: up to 60 s)
    PORT=$(tr -d '\r\n' <"$S/port" 2>/dev/null)
    case $PORT in '' | *[!0-9]* | 0)
        echo "FAIL: the test server did not write its port (its output:)"
        head -20 "$S/out"
        exit 1 ;;
    esac
    NMZ_TEST_PORTS="$PORT"
    export NMZ_TEST_PORTS
    printf 'default = local\n[srv]\nhost = 127.0.0.1:%s\ntoken = %s\n' "$PORT" "$TOK" >"$T/client.conf"
    NEUROMZ_CLIENT_CONFIG="$T/client.conf"
    export NEUROMZ_CLIENT_CONFIG
    run ok --profile srv new 2 4 1 --name jx
    run ok --profile srv -m jx train xor.csv --epochs 3
    # a training on the server with a validation split: the step's val_accuracy is the server's (it was null)
    count=$((count + 1))
    "$B" --json --profile srv -m jx train xor.csv --epochs 3 --val 0.5 >"$T/out" 2>"$T/err"
    if why=$("$PY" - "$T/out" 2>&1 <<'EOF'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
st = [s for s in d["steps"] if s.get("step") == "train"][0]
v = st.get("val_accuracy")
if not isinstance(v, (int, float)) or not 0 <= v <= 1:
    sys.exit("val_accuracy %r (val_loss %r)" % (v, st.get("val_loss")))
EOF
    ); then
        echo "ok   --profile srv train --val: val_accuracy"
    else
        echo "FAIL --profile srv train --val: $why"
        fails=$((fails + 1))
    fi
    # a step that uploads two files (the data and --val-file): upload_bytes once, their sum (round 4a, item 9)
    cp xor.csv tr2.csv && printf '0,0,0\n' >>tr2.csv
    cp xor.csv val.csv && printf '1,1,0\n' >>val.csv
    run ok --profile srv -m jx train tr2.csv --val-file val.csv --epochs 2
    # show server's text fields in its JSON (round 4a, item 1)
    count=$((count + 1))
    "$B" --json --profile srv show server >"$T/out" 2>"$T/err"
    if why=$("$PY" - "$T/out" 2>&1 <<'PYEOF'
import json, sys
st = json.load(open(sys.argv[1], encoding="utf-8"))["steps"][0]
want = ["server", "version", "protocol", "library", "library_build", "uptime_s", "auth_mode", "user", "auth",
        "limits", "datasets", "model_cache", "authentication", "settings", "capabilities"]
missing = [k for k in want if k not in st]
if missing:
    sys.exit("missing %s" % missing)
PYEOF
    ); then
        echo "ok   --profile srv show server: every field of its text"
    else
        echo "FAIL --profile srv show server: $why"
        fails=$((fails + 1))
    fi
    # --detach: the job object, as jobs show writes it (round 4a, item 5); 9000 rows: one job, below a server's
    # 10 000 that would make it a plan whose first stage runs on after the cancel of the last
    "$PY" -c 'import sys
print("x1,x2,y")
for i in range(9000): print("%d,%d,%d" % (i % 2, i // 2 % 2, i % 3 == 0))' >long.csv
    count=$((count + 1))
    "$B" --json --profile srv -m jx train long.csv --epochs 10000 --detach >"$T/out" 2>"$T/err"
    JOB=$("$PY" -c 'import json, sys
j = json.load(open(sys.argv[1], encoding="utf-8"))["steps"][-1].get("job")
print(j.get("id", "") if isinstance(j, dict) else j or "")' "$T/out" 2>/dev/null)
    if why=$("$PY" - "$T/out" 2>&1 <<'PYEOF'
import json, sys
st = json.load(open(sys.argv[1], encoding="utf-8"))["steps"][-1]
j = st.get("job")
if not isinstance(j, dict) or not j.get("id") or "state" not in j or "model" not in j or st.get("detached") is not True:
    sys.exit("job %r" % (j,))
PYEOF
    ); then
        echo "ok   --profile srv train --detach: the job object"
    else
        echo "FAIL --profile srv train --detach: $why"
        fails=$((fails + 1))
    fi
    # Ctrl-C while a job is followed: one object that says the run was stopped, with the text mode's exit code
    # (130); --jsonl: one line of it (round 4a, item 6)
    if [ -n "$JOB" ]; then
        for mode in --json --jsonl; do
            count=$((count + 1))
            "$B" "$mode" --profile srv jobs wait "$JOB" >"$T/out" 2>"$T/err" &
            p=$!
            sleep 2
            kill -INT "$p"
            wait "$p"
            rc=$?
            if why=$("$PY" - "$T/out" "$mode" "$rc" 2>&1 <<'PYEOF'
import json, sys
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
if sys.argv[3] != "130":
    sys.exit("exit code %s" % sys.argv[3])
if len(lines) != 1:
    sys.exit("%d lines" % len(lines))
d = json.loads(lines[0])
if d.get("ok") is not False or d.get("stopped") is not True or not d.get("error", {}).get("message"):
    sys.exit("%r" % d)
if sys.argv[2] == "--json" and "steps" not in d:
    sys.exit("no steps: %r" % d)
PYEOF
            ); then
                echo "ok   --profile srv $mode jobs wait, Ctrl-C: the stopped object, 130"
            else
                echo "FAIL --profile srv $mode jobs wait, Ctrl-C: $why"
                fails=$((fails + 1))
            fi
        done
        "$B" --profile srv jobs cancel "$JOB" >/dev/null 2>&1
    fi
    run ok --profile srv -m xor.nmz predict 1 1
    run ok --profile srv -m xor.nmz predict 1 1          # the same file: not uploaded again
    run ok --profile srv -m jx test xor.csv
    run ok --profile srv -m jx predict --data xor.csv --out rp.csv
    run ok --profile srv -m jx trace 1 1 --target 0
    run ok --profile srv -m jx show
    run ok --profile srv -m jx save jx.nmz
    run ok --profile srv show server
    run ok --profile srv show server --full
    run ok --profile srv show device
    run ok --profile srv show progress-status
    run ok --profile srv models list
    run ok --profile srv datasets list
    run ok --profile srv datasets upload xor.csv
    run ok --profile srv jobs list
    run ok --profile srv batch create b1
    run ok --profile srv batch list
    run ok --profile srv quota show
    run ok --profile srv settings show
    run ok --profile srv retention show
    run ok --profile srv -m names.nmz generate --count 2
    run ok --profile srv -m xor.nmz gradcheck 1 0 --target 1     # on the server
    run ok --profile srv -m jx step 1 1 --target 0
    run ok --profile srv -m jx set lr 0.1
    run ok --profile srv -m jx reinit 3
    run ok --profile srv -m names.nmz compare names --text anna
    run fail --profile srv import gpt2-dir                       # local only: refused before anything is sent
    # a training in stages: each key once in its step (round 4b, item 6)
    cp xor.csv st1.csv
    cp xor.csv st2.csv
    run ok --profile srv new 2 4 1 --name js
    run ok --profile srv -m js train st1.csv st2.csv --stages --epochs 2
    run ok --profile srv status js --export metrics.csv     # (round 6a) the stages' metrics as a file
    run ok --profile srv status js --export metrics.json
    run any --profile srv -m names.nmz tokenize anna       # (round 6a: an older server refuses, naming the capability)
    # (round 6b) generate --top on the server (an older one refuses, naming predict-ids), and an older server's
    # note that predict --top gives its ten, in the step's notes
    "$B" --json --profile srv show server --full 2>/dev/null | "$PY" -c '
import json, sys
d = json.load(sys.stdin)
st = d["steps"][-1] if d.get("steps") else {}
print(json.dumps(st.get("capabilities", [])))' >"$T/caps.json"
    run_in '1\n0\n' any --profile srv -m names.nmz generate an --top 3
    jcheck "generate --top on the server, or refused by an older one" '("predict-ids" in caps and s["ok"] and \
        len(s["chosen"]) == 1 and len(s["next"]) == 3) or ("predict-ids" not in caps and not s["ok"] and \
        "predict-ids" in s["error"]["message"])'
    run ok --profile srv -m names.nmz predict an --top 12
    jcheck "predict --top 12 on the server: twelve, or the older server's ten and its note in notes" \
        '("count-options" in caps and len(s["next"]) == 12) or ("count-options" not in caps and \
        len(s["next"]) == 10 and any("gives the 10 most likely only" in n for n in s.get("notes", [])))'
    # (round 6c) the network explorer on the server: its slices, or an older server's refusal in a sentence
    run any --profile srv -m names.nmz show stages
    jcheck "show stages on the server, or refused by an older one" '("explore" in caps and s["ok"] and \
        len(s["stages"]) == 5) or ("explore" not in caps and not s["ok"] and \
        "older than the network explorer" in s["error"]["message"])'
    run any --profile srv -m names.nmz show weights --stage 2 --units 1-2 --inputs 1-3
    jcheck "show weights --stage on the server" '("explore" in caps and s["units"] == [1, 2] and \
        len(s["weights"][0]) == 3) or ("explore" not in caps and not s["ok"])'
    run any --profile srv -m names.nmz show values --text anna --stage 5 --units 1-3
    jcheck "show values on the server" '("explore" in caps and s["tokens"] == ["a", "n", "n", "a"] and \
        len(s["a"]) == 3) or ("explore" not in caps and not s["ok"])'
    run any --profile srv batch pause js
    run any --profile srv project show
    # (round 5e) a delete's list as data (--dry-run), and its refusal without --yes (--json cannot ask)
    run ok --profile srv models delete js --dry-run
    run fail --profile srv models delete js
    run any --profile srv datasets delete -m js --dry-run     # (an older server: the capability it lacks)
    run fail --profile srv datasets delete '*'
    run ok --profile srv models delete js --yes
    run ok --profile srv models delete jx --yes
fi

# --- a server before 2.2.0 (no train-plans): the program queues the stages itself (round 4c, item 20)
if [ -n "$SRV" ] && [ -n "$OLD_SRV" ] && [ -f "$OLD_SRV" ]; then
    O="$T/old"
    mkdir -p "$O"
    printf 'admin admin %s\n' "$TOK" >"$O/tokens.conf"
    "$OLD_SRV" --port 0 --port-file "$O/port" --models-dir "$O/models" --datasets-dir "$O/datasets" \
        --tokens-file "$O/tokens.conf" --log-file "$O/server.log" --set "auth.accounts_file=$O/accounts.json" \
        --set "jobs.dir=$O/jobs" --set "logging.audit_file=$O/audit.log" >"$O/out" 2>&1 &
    OLD_PID=$!
    i=0
    while [ ! -s "$O/port" ] && [ $i -lt 600 ] && kill -0 "$OLD_PID" 2>/dev/null; do sleep 0.1; i=$((i + 1)); done # (a loaded machine: up to 60 s)
    OPORT=$(tr -d '\r\n' <"$O/port" 2>/dev/null)
    case $OPORT in '' | *[!0-9]* | 0)
        echo "FAIL: the older test server did not write its port (its output:)"
        head -20 "$O/out"
        exit 1 ;;
    esac
    NMZ_TEST_PORTS="$PORT $OPORT"
    export NMZ_TEST_PORTS
    printf '[old]\nhost = 127.0.0.1:%s\ntoken = %s\n' "$OPORT" "$TOK" >>"$T/client.conf"
    run ok --profile old new 2 4 1 --name js
    run ok --profile old -m js train st1.csv st2.csv --stages --epochs 2
    run ok --profile old -m js train st1.csv st2.csv --stages --epochs 2 --detach
fi

echo
echo "$count JSON contract checks, $fails failure(s)"
[ "$fails" -eq 0 ]
