# Running neuromz-server

[neuromz-server](https://github.com/mzprog/neuromz-server) holds NeuroMZ
models and data sets and runs training and inference for clients over
the network: start it on a machine (one with a GPU, say) and point the
`neuromz` program at it from another. The program's commands stay the
same; a profile in `client.conf` says where they run. This guide covers
running the server: a first start, the configuration, tokens and
accounts, the job queue, remote training, the caches, compressed
uploads, the GPU settings, running it as a service, and the errors you
are likely to meet.

The server speaks the NeuroMZ protocol (protocol 1, binary, over TCP; no
HTTP) on port 6769 by default. There is no TLS yet: tokens and passwords
never cross the network, but models, data and answers do, readable on
the path. Use it on a trusted network, or through an SSH tunnel or a VPN.

**How this guide was checked.** Every `neuromz` and `neuromz-server`
command below was run with NeuroMZ 2.1.0 (on 2026-12-12) against test
servers on one Linux machine (without a GPU), each with its state in a scratch directory, shown here
as `/home/me/nmz-test` (tokens mode) and `/home/me/nmz-users` (users
mode). The test servers listened on a random free port (`--port 0
--port-file port`); the text shows that port as 6769. Tokens and their
hashes are cut to `nmz_…` and `sha256:…`. Not run there: the builds, the
systemd and Windows services, the SSH tunnel and everything that needs a
GPU; those sections say so.

**On Windows** (Windows 11, MSVC 19.52, a GTX 1660 Ti; 2026-12-01, NeuroMZ
2.0.0) the build of section 1 in a fresh clone, sections 2 and 3, the GPU
settings (section 10) and the service options without an administrator
(section 11) were run the same way (section 10's GPU lines are the Windows
machine's, from 2.0.0). In PowerShell an environment variable
is set before the command
(`$env:NEUROMZ_SERVER_JOBS_QUEUE_SIZE = 8`), `Select-String` stands for
`grep` and `Get-ChildItem` for `ls`.

## 1. Build

From the server's README (not run on Linux for this guide; run on Windows
in a fresh clone, below):

```sh
git clone https://github.com/mzprog/neuromz-server && cd neuromz-server
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release          # add -DNMZ_CUDA=ON for GPU jobs
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure   # unit + integration (the conformance suite)
./build/neuromz-server                                  # Windows: build\Release\neuromz-server.exe
```

CMake 3.21 or newer, a C11 compiler (GCC, Clang or MSVC) and git; the
library and the protocol are fetched at pinned commits. For GPU jobs:
the CUDA Toolkit to build, an NVIDIA driver to run. On Windows the tests
make their servers' state inside `build\`: keep the clone out of `%TEMP%`
and its path short. In a clone 129 characters deep in `%TEMP%` the
build passed, but an upload's partial file passed Windows' 260-character
limit (the server now handles longer paths) and the accounts test's restarts,
each reading 2,008 model files while Windows Defender scanned them, ran
out of time.

```
$ neuromz-server --version
neuromz-server 2.1.0 (build 9ee39b9 2026-12-12; library 2.1.0, build 81b9660 2026-12-12; protocol 1.1.0, build 54c34c9 2026-12-12)
```

## 2. A first run

A small configuration file keeps the test's state in one directory
(without it the server uses `~/.config/neuromz/` and
`~/.local/share/neuromz/`, below):

```ini
; /home/me/nmz-test/server.conf
[auth]
tokens_file = /home/me/nmz-test/tokens.conf
accounts_file = /home/me/nmz-test/state/accounts.json

[storage]
models_dir = /home/me/nmz-test/state/models
datasets_dir = /home/me/nmz-test/state/datasets

[jobs]
dir = /home/me/nmz-test/state/jobs
max_concurrent = 1

[logging]
file = /home/me/nmz-test/server.log
audit_file = /home/me/nmz-test/state/audit.log
```

Authentication is on by default, with tokens. On its first start **in a
terminal** the server creates the tokens file with one admin token and
shows that token once:

```
$ neuromz-server --config server.conf
neuromz-server: created /home/me/nmz-test/tokens.conf with one admin token (it is stored hashed; keep it now):
  nmz_…
```

It then runs in the foreground until Ctrl+C or SIGTERM. The log (here in
`server.log`; without `[logging] file`, on standard error) has one line
per event, in logfmt:

```
ts=2026-12-12T13:16:09Z level=info event=accounts mode=tokens users=0 tokens=0 projects=1 file=/home/me/nmz-test/state/accounts.json
ts=2026-12-12T13:16:09Z level=info event=store models=0 datasets=0 models_dir=/home/me/nmz-test/state/models datasets_dir=/home/me/nmz-test/state/datasets
ts=2026-12-12T13:16:09Z level=info event=start version=2.1.0 build="9ee39b9 2026-12-12" protocol=1.1 library=2.1.0 library_build="81b9660 2026-12-12" device=cpu cuda="no CUDA module: libneuromz_cuda.so is not next to the program (/usr/local/bin); the NeuroMZ CUDA package has it there (from source: configure with -DNMZ_CUDA=ON), or set cuda_module to its folder" auth=tokens tokens=1 max_concurrent=1 config=/home/me/nmz-test/server.conf
ts=2026-12-12T13:16:09Z level=info event=listen address=127.0.0.1 port=6769 protocol=1.0
```

It listens on 127.0.0.1 only: this machine. Started without a terminal
(standard error redirected, under a service manager) and without a tokens
file, it refuses to start rather than print a token into a log:

```
error: the tokens file /home/me/nmz-test/tokens.conf does not exist: add a token with `neuromz-server --new-token NAME PERMS` (it prints the line for the file), or start the server once in a console
```

(exit status 2). The tokens file is the secret of the handshake (below),
so the server keeps it, like every file it writes, to its own account
mode 600 on Linux and macOS (directories 700); on
Windows an access list for that account, SYSTEM and the Administrators
only, the same as this PowerShell line, which you no longer need to run:

```powershell
icacls tokens.conf /inheritance:r /grant:r "$($env:USERNAME):(F)" "*S-1-5-18:(F)" "*S-1-5-32-544:(F)"
```

A file left readable by others (by an older server, a copy, an editor)
is made private at the next start, with a `level=warn` line in the log
for each.

### The client's profile

The `neuromz` program finds servers in `client.conf`:
`~/.config/neuromz/client.conf` on Linux and macOS,
`%APPDATA%\NeuroMZ\client.conf` on Windows, or the file named by
`NEUROMZ_CLIENT_CONFIG`. A profile for this server:

```ini
default = test           ; the profile used without --profile (without a default: local mode)

[test]
host = 127.0.0.1         ; or host = 127.0.0.1:6769 (not a URL)
port = 6769
token = nmz_…            ; the token the server showed
save = server            ; trained models stay in the server's store (client: kept for download)
```

The file holds a token: keep it private (`chmod 600`; on Windows
`%APPDATA%` is your account's alone already). The program warns when
others can read it (`warning: ... can be read by other users of this
computer (mode 0644) ...`), and keeps the files it writes beside it,
`client.state` and `client.hashes`, to you (mode 600). Check the connection:

```
$ neuromz show device
=> server 127.0.0.1:6769 (test)
Device: cpu, ready (the server's default: host CPU (4 threads))
```

`show device --full` lists every device of the server (here the CPU, and
the CUDA module it would need for the GPU), the server's version and your
session.

Every remote command says where it ran: the server, the profile, the
user and the project. `--profile NAME` picks another profile; `--host
HOST[:PORT] --token TOKEN` reaches a server without one (all before the
command). `--profile local`, or a profile with `mode = local`, computes
locally.

### The same commands, on the server

```
$ neuromz new 4 8 3 --name iris
=> server 127.0.0.1:6769 (test)
Network: dense 4->8 tanh, dense 8->3 softmax
67 parameters, loss cross_entropy, sgd lr 0.02

$ neuromz -m iris train iris_train.csv
=> server 127.0.0.1:6769 (test)
Converged after 593 epochs: loss 0.0699966 <= 0.07, accuracy 97.5%, 1.0s

$ neuromz -m iris test iris_test.csv
=> server 127.0.0.1:6769 (test)
Tested on iris_test.csv: 30 samples
  loss 0.0561373   accuracy  96.7%
  …

$ neuromz -m iris predict 5.1 3.5 1.4 0.2
=> server 127.0.0.1:6769 (test)
output:  setosa 0.9985  versicolor 0.0015  virginica 0.0000
predicted class: setosa (99.9%)

$ neuromz -m iris save iris.nmz
=> server 127.0.0.1:6769 (test)
Saved model iris to iris.nmz (984 B)
```

`new … --name NAME` builds a model in the server's store (named from the
start, whatever the profile's `save` says); `-m NAME` uses it, and
`models rename OLD NEW` renames it with its saved versions (a client
model, made without a name, becomes a named model of the store). Data files named on the command line are uploaded when a command
needs them, once: the server names a dataset after the file and its
SHA-256, and the program remembers each file's hash (in `client.hashes`
beside `client.conf`), so a known file is not even read again. Training
is a job on the server; the program shows its epochs as the server
pushes them. The numbers are those of a local run with the same seed
(the [quick start](QUICKSTART.md) trains the same model locally; a new
model starts from random weights, and this guide's are those of `new ...
--seed 42`).
`save FILE` downloads the model. The other commands run there too:
`step`, `set` and `reinit` change the model there (`reinit` as a new
version), `gradcheck`, `compare`, `trace` and the views are computed
there, `chat` keeps its conversation there, and `import` uploads the
files an import reads. A server too old for a command refuses it, naming
the capability it lacks; `--profile local` runs it here.

## 3. The configuration

One INI file, read from `--config PATH`, else:

| system | file(s) |
|---|---|
| Linux | `/etc/neuromz/server.conf`, then `~/.config/neuromz/server.conf` (its values win) |
| Windows | `%ProgramData%\NeuroMZ\server.conf` |

Precedence: **defaults < file < environment < flags**. Every key has an
environment variable `NEUROMZ_SERVER_<SECTION>_<KEY>` and a flag `--set
SECTION.KEY=VALUE`; the common ones have short flags (`--port`, `--bind`,
`--backend`, `--models-dir`, `--datasets-dir`, `--tokens-file`,
`--log-file`, `--log-level`, `--no-auth`). `--print-config` prints the
effective value of every key and where it came from:

```
$ NEUROMZ_SERVER_JOBS_QUEUE_SIZE=8 neuromz-server --config server.conf --set compute.model_cache_mb=512 --print-config
# neuromz-server: the effective configuration (defaults < file < environment < flags)
# file read: server.conf

[network]
bind = 127.0.0.1                                 # default
port = 6769                                      # default
max_connections = 64                             # default
…
[compute]
…
model_cache_mb = 512                             # flag --set
model_cache_idle_minutes = 30                    # default

[jobs]
max_concurrent = 1                               # server.conf:12
queue_size = 8                                   # env NEUROMZ_SERVER_JOBS_QUEUE_SIZE
max_held = 1000                                  # default
max_held_per_user = 100                          # default
…
```

Unknown keys and values out of range stop the server at start, with the
key named:

```
$ neuromz-server --config server.conf --set jobs.queue_sizes=3 --print-config
error: --set: unknown key jobs.queue_sizes
$ neuromz-server --config server.conf --set network.port=99999 --print-config
error: --set: [network] port: must be an integer in 0..65535, got '99999'
```

`neuromz-server --example-config` prints a complete `server.conf` with
every key, its default, its range and what it does (it is also
`dist/server.conf.example` in the server's repository). Paths left empty
default to a directory per system: on Linux `~/.config/neuromz/` for the
tokens file and `~/.local/share/neuromz/` for the state (models,
datasets, jobs, accounts; as root `/var/lib/neuromz`, under systemd its
`StateDirectory`), on Windows `%ProgramData%\NeuroMZ`.

The keys you are most likely to change (defaults from `--print-config`):

| key | default | what it does |
|---|---|---|
| `[network] bind` | `127.0.0.1` | the address to listen on; `0.0.0.0` for every interface |
| `[network] port` | `6769` | the TCP port (0 = any free port) |
| `[network] max_connections`, `idle_timeout_s`, `heartbeat_s` | 64, 300, 5 | connections at once; a silent idle connection is closed; the server answers a ping within this many seconds |
| `[auth] enabled`, `mode` | `true`, `tokens` | authentication; `tokens` (the tokens file), `users` (accounts and their API tokens) or `both` |
| `[auth] tokens_file`, `accounts_file` | state paths | the tokens file; the accounts (users mode) |
| `[compute] backend` | `auto` | the device of requests that name none: `auto` (the GPU if usable), `cpu`, `cuda` |
| `[compute] cpu_threads`, `cpu_kernels` | 0, `fast` | threads of a CPU job (0 = OpenMP's default); the fast kernels or the reference loops |
| `[storage] models_dir`, `datasets_dir` | state paths | the model and data set stores |
| `[storage] default_save`, `allowed_save` | `server`, `server,client` | where a trained model goes when the request does not say; what clients may choose |
| `[storage] quota_per_user_mb` | 0 | storage per user (and, as `quota_mb`, per project): the only limit on what is stored, everything counted (models with every version, datasets, jobs, unfinished uploads, files kept for an import); 0 = the disk is the limit |
| `[jobs] max_concurrent`, `queue_size`, `max_held`, `max_held_per_user` | 2, 16, 1000, 100 | jobs at once; jobs waiting; batch jobs held past the queue's limits, server-wide and per user |
| `[jobs] keep_finished_hours`, `dir` | 0, state path | how long finished jobs stay listed (0: until `jobs delete` or `jobs prune`); the queue on disk |
| `[limits] max_epochs` | 10000 | the epochs of one job |
| `[limits] max_generate_count` | 64 | the texts or images of one `generate` (`--count`); more are refused at once, saying the limit |
| `[limits] max_frame_mb`, `max_message_mb` | 4, 256 | the largest frame a client sends; the largest request or answer that goes as a stream when it does not fit a frame (a long text, a large sample or answer; 0 = none) |
| `[logging] level`, `file`, `audit_file` | `info`, stderr, state path | the log; logins and admin actions |

A server that stores large models works best with its data folder (the
state directory: `models_dir`, `datasets_dir`, the jobs) on a disk of its
own, where their reads and writes do not wait behind the system's.

The GPU keys and the caches have their own sections below. Every key is
read at start: a change needs a restart.

## 4. Tokens

In tokens mode (the default) a client authenticates with a token. The
tokens file has one line per token, `NAME PERMISSIONS TOKEN`:

```
$ cat tokens.conf
# neuromz-server tokens: NAME PERMISSIONS TOKEN (permissions read, train, admin)
# add lines with: neuromz-server --new-token NAME PERMISSIONS
admin            admin            sha256:…
```

The permissions: `read` (list, describe, download, predict, test,
generate, trace, follow jobs), `train` (also create, upload, train and
delete one's own models, datasets and jobs), `admin` (everything, on
everyone's resources). The file keeps only the token's SHA-256. A new
token:

```
$ neuromz-server --new-token reader read
token (give it to the user; it is not stored): nmz_…
line for the tokens file:
reader           read             sha256:…
```

Add the line to the file and restart the server: the file is read at
start. The token never travels: the client proves it holds it with an
HMAC-SHA256 over fresh nonces from both sides, keyed by the token's
SHA-256, and the server proves the same back. That key is what the file
holds, so **whoever can read the tokens file can authenticate as its
users**: keep it readable by the server's account only.

`--no-auth` (or `[auth] enabled = false`) turns authentication off, for a
server nobody else can reach. A client that holds a token refuses such a
server (anyone could pose as it); one without a token uses it as
`anonymous`.

## 5. Users, projects and API tokens

With `[auth] mode = users` (or `both`: accounts and the tokens file) the
server has **user accounts**: people log in with a name and a password,
scripts with API tokens of their own, and models, datasets and jobs live
in **projects**. The test server for this section (`/home/me/nmz-users`)
has this configuration:

```ini
[auth]
mode = users
accounts_file = /home/me/nmz-users/state/accounts.json
tokens_file = /home/me/nmz-users/state/tokens.conf

[storage]
models_dir = /home/me/nmz-users/state/models
datasets_dir = /home/me/nmz-users/state/datasets

[jobs]
dir = /home/me/nmz-users/state/jobs

[logging]
file = /home/me/nmz-users/server.log
audit_file = /home/me/nmz-users/state/audit.log
```

Users mode does not start without an admin:

```
$ neuromz-server --config server.conf
error: [auth] mode = users needs an admin account first: run `neuromz-server --create-admin NAME` (the password is read from the terminal or standard input)
```

`--create-admin` runs on the server's machine with the same
configuration. It asks for the password twice on a terminal, or reads
one line of standard input; never from the command line:

```
$ printf '%s\n' "$PW" | neuromz-server --config server.conf --create-admin root
ts=2026-12-01T06:15:36Z level=info event=audit action=admin_created user=root via=--create-admin
admin root is ready in /home/me/nmz-users/state/accounts.json (PBKDF2, 600000 iterations); the server takes passwords with [auth] mode = users or both
```

The accounts file keeps a salt and two keys derived from the password
(PBKDF2), not the password. Like the tokens file it is the server's
only (mode 600, or the access list on Windows): a reader could guess
passwords offline.

A profile that logs in with a password names the user and where the
password comes from: `password =` (saved in `client.conf`, as NeuroMZ Lab
saves it when its user asks), `password_command` (a password manager),
`password_env` (a variable) or, on a terminal, a prompt. `--user` and
`--token` on the command line come before the profile's.

```ini
default = work

[work]
host = 127.0.0.1
port = 6769
user = root
password_env = NMZ_ROOT_PW
```

The admin creates users (each gets a project of their own), projects,
memberships and API tokens from the program:

```
$ neuromz user create alice --password-stdin <<< "$ALICE_PW"
=> server 127.0.0.1:6769 (work)
Created user alice on server 127.0.0.1:6769 (own project alice); the password did not travel, its verifier did.

$ neuromz project create forecasts --owner alice
=> server 127.0.0.1:6769 (work)
Created project forecasts on server 127.0.0.1:6769 (owner alice). `project use forecasts` works in it.

$ neuromz grant bob trainer --project forecasts
=> server 127.0.0.1:6769 (work)
bob is trainer of project forecasts on server 127.0.0.1:6769 now.

$ neuromz project list
=> server 127.0.0.1:6769 (work)
Projects you can see on server 127.0.0.1:6769 (* = your default):
   alice                owner alice          0 B        alice (owner)
   bob                  owner bob            0 B        bob (owner)
  *default              owner root           0 B        root (owner)
   forecasts            owner alice          0 B        alice (owner), bob (trainer)

$ neuromz user list
=> server 127.0.0.1:6769 (work)
Users on server 127.0.0.1:6769:
  alice                       password  default alice            alice (owner), forecasts (owner)
  bob                         password  default bob              bob (owner), forecasts (trainer)
  root                 admin  password  default default          default (owner)

$ neuromz token create ci --scope read --user alice
=> server 127.0.0.1:6769 (work)
Created API token ci (scope read) on server 127.0.0.1:6769:
  nmz_…
It is shown this once and stored hashed on the server: put it in a profile (`token = ...`).
```

(bob was created the same way as alice. On a terminal `user create`
asks for the password twice; `--password-stdin` reads one line.) Below,
the profile `ci` holds that token, and the profile `alice` logs in as
alice (`user = alice`, `password_env = NMZ_ALICE_PW`, `project =
forecasts`).

Roles, per project: a **reader** lists, describes, predicts, tests,
generates, traces and downloads; a **trainer** also uploads, creates and
trains, and deletes what is their own; an **owner** does everything in
the project. An admin is owner of every project. A token's scope caps
the role: alice's `read` token reads her project but may not train in it:

```
$ neuromz --profile ci --project forecasts models list
=> server 127.0.0.1:6769 (ci)
Models in forecasts on server 127.0.0.1:6769 (1):
  iris                         server  v2    984 B      alice          2026-12-12 13:15  made by j1

$ neuromz --profile ci --project forecasts -m iris train iris_train.csv --epochs 1
=> server 127.0.0.1:6769 (ci)
error: server 127.0.0.1:6769: forbidden: alice may not do jobs.train (needs train)
```

Limits come in three levels, system → user → project; each level may
only tighten the one above. `quota`, `settings` and `retention` show and
set them:

```
$ neuromz quota set 100 --user alice
=> server 127.0.0.1:6769 (work)
Set quota_mb of user alice on server 127.0.0.1:6769:
  quota_mb                 100                        from user:alice              (set here)

$ neuromz --profile alice settings show
=> server 127.0.0.1:6769 (alice)
Settings of project forecasts on server 127.0.0.1:6769 (each value as strict as the level above allows: system -> user -> project):
  quota_mb                 100                        from user:alice            
  max_concurrent_jobs      2                          from system                
  max_queued_jobs          16                         from system                
  max_epochs               10000                      from system                
  gpu_minutes_per_day      0 (unlimited)              from system                
  max_keep_alive_minutes   240                        from system                
  dataset_retention        keep                       from system                
  model_retention          keep                       from system                
  client_model_retention   keep                       from system                
  usage now: 0 B
```

Logins and admin actions go to the audit log, one line each:

```
$ tail -2 state/audit.log
ts=2026-12-12T13:15:17Z action=login method=hmac-sha256 user=alice token=ci ip=127.0.0.1:38740 session=c17
ts=2026-12-12T13:17:04Z action=login_failed method=password user=alice ip=127.0.0.1:35120 session=c20
```

Five failed logins lock a name, twenty an address, for `lockout_s`
(300 s, doubling each time). Moving an existing tokens-mode server to
users mode without losing data, the retention rules and the quotas are
in the server's README ("From tokens mode to users mode", "Quotas, limits
and retention").

## 6. The queue: jobs and batches

Training, `predict --data`, `test --out` and `show importance` are
**jobs** on the server. They wait in a queue (`queue_size`, and in users
mode each user's and project's `max_queued_jobs`) and run up to
`max_concurrent` at once (1 on the test server), taken in turn between
users. A job is `queued`, then `preparing` (reading its model and data),
then `running`, then `succeeded`, `failed` or `cancelled`. Jobs on the
same model run in the order they were submitted.

### Without waiting: `--detach`

Here `names` is a character model of the server (`new text 16 16:embed
128:rnn 53:out --vocab names_en.txt --items --length 20 --name names`),
and `iris` the model of section 2:

```
$ neuromz -m names train names_en.txt --epochs 2 --detach
=> server 127.0.0.1:6769 (test)
Job j3 (train) is running on server 127.0.0.1:6769; detached: `jobs wait j3` follows it to the end

$ neuromz -m iris train iris_train.csv --epochs 50 --detach
=> server 127.0.0.1:6769 (test)
Job j4 (train) is queued on server 127.0.0.1:6769; detached: `jobs wait j4` follows it to the end

$ neuromz jobs list
=> server 127.0.0.1:6769 (test)
Jobs on server 127.0.0.1:6769 (4 in all, newest first):
  job     type       state       progress               model              dataset                  created
  j4      train      queued      next                   iris               iris-train-csv-c62f436bf 12-12 13:16
  j3      train      running     2%, 1m 52s left        names              names-en-txt-ee168df922  12-12 13:16
  j2      train      succeeded   done in 0.4s           iris               iris-train-csv-c62f436bf 12-12 13:16
  j1      train      succeeded   done in 3.1s           iris               iris-train-csv-c62f436bf 12-12 13:16

$ neuromz jobs wait j3 j4
=> server 127.0.0.1:6769 (test)
Job j3 (train of names on names-en-txt-ee168df922): Trained 2 epochs: loss 2.15971, val 2.18617, val accuracy 30.8%, 0.0s
  trained model: names
Job j4 (train of iris on iris-train-csv-c62f436bfe): Converged after 1 epoch: loss 0.0699278 <= 0.07, accuracy 97.5%, 0.0s
  trained model: iris
2 of 2 job(s) succeeded
```

`--detach` returns once the server has started the job (it has read the
model and the data), not when the job's work is done; a job that waits for
something the server names (a job ahead on its model, a pause, the GPU, a
limit) is reported at once with the reason, and one queued while every
worker is busy after a few seconds. A job that fails while it prepares is
reported then, with its reason, and the command fails:

```
$ neuromz -m iris train wide.csv --inputs 0-3 --targets 4 --detach
=> server 127.0.0.1:6769 (test)
error: job j5 (train) failed on server 127.0.0.1:6769: wide.csv has 4 input(s) and 1 target value(s) per sample, but the model has 4 input(s) and 3 output(s)
```

The list has one line a job: a running job's part done and time left, a
finished one's time, a waiting one's reason (`after j7`: the earlier job
on its model). `jobs show ID` prints one job with what it waits for, its
error, batch, tags, setup time and result; `jobs wait ID…` follows each job to its end and
exits with 0 only when all succeeded. On a terminal it shows the job's
progress line while it waits, updated in place, as an attached `train`
does: a training job's epoch (and how far into it), loss, validation loss
and time; a predict job's rows; an importance job's passes; while the job
is queued, why. `jobs show ID --follow` does the same for one job.

`jobs wait MODEL` follows a model's plan (`train ... --stages`, or data
the server cut into parts) in one live line, and prints a line a stage as
it ends:

```
$ neuromz jobs wait pw
Plan of model pw on server 127.0.0.1:6769: 6 stages (batch b4), 0 done
  stage 1/6  j25     @stage1    succeeded  loss 0.205504  val 0.197076  2.2s
  stage 2/6  j26     @stage2    succeeded  loss 0.195751  val 0.197076  2.3s
  stage 3/6  42%  epoch 3/6  training 53%  1.1s left, plan 9.9s  loss 0.21959
```

The plan's time left is the stage's and the stages after it at the pace
of those done.

A 2.3 server keeps a long plan going through trouble:

- A stage that fails, or does not fit in memory, while later stages wait
  behind it is **paused** with its reason, and the later stages stay
  queued (a 2.2 server failed it and cancelled them). `jobs show ID` says
  why ("paused: it failed (internal): …"); `jobs resume ID` runs it again,
  from its last checkpoint, and `jobs cancel ID` cancels it and the stages
  after it.
- After a **sudden stop** (a power cut, the process killed, a restart of
  the system) or a clean one, a stage goes on from its last checkpoint and
  ends exactly as if it had not stopped. The checkpoint holds the stage's
  place with its weights (`--checkpoint-every`: every N epochs, or 30m by
  the clock, the default; the server's `[jobs] checkpoint_batches` adds one
  every N mini-batches). A stage that had saved its result just before the
  stop is not trained again.

### Batches

A batch groups jobs (one per file of a study, say) and adds up their
progress. Three models with different seeds, trained in one batch:

```
$ neuromz batch create "three seeds"
=> server 127.0.0.1:6769 (test)
Created batch b2 on server 127.0.0.1:6769, label three seeds: `--queue-batch b2` puts a job into it

$ neuromz -m iris-s1 train iris_train.csv --epochs 300 --detach --queue-batch b2
=> server 127.0.0.1:6769 (test)
Job j8 (train) is preparing on server 127.0.0.1:6769, in batch b2; detached: `jobs wait j8` follows it to the end
$ neuromz -m iris-s2 train iris_train.csv --epochs 300 --detach --queue-batch b2
…
$ neuromz -m iris-s3 train iris_train.csv --epochs 300 --detach --queue-batch b2
…

$ neuromz show progress-status
=> server 127.0.0.1:6769 (test)
Progress on server 127.0.0.1:6769:
  batch b2     running     jobs 0/3 finished, 627/1200+ mini-batches  three seeds
Jobs on server 127.0.0.1:6769 (7 in all, newest first):
  job     type       state       progress               model              dataset                  created
  j10     train      queued      waiting                iris-s3            iris-train-csv-c62f436bf 12-01 06:14
  j9      train      queued      waiting                iris-s2            iris-train-csv-c62f436bf 12-01 06:14
  j8      train      running     52%, 41s left          iris-s1            iris-train-csv-c62f436bf 12-01 06:14
  …

$ neuromz jobs wait j8 j9 j10
=> server 127.0.0.1:6769 (test)
Job j8 (train of iris-s1 on iris-train-csv-c62f436bfe): Converged after 209 epochs: loss 0.0698047 <= 0.07, accuracy 97.5%, 0.0s
  trained model: iris-s1
…
3 of 3 job(s) succeeded

$ neuromz batch list
=> server 127.0.0.1:6769 (test)
Batches on server 127.0.0.1:6769 (2, newest first):
  b2       succeeded   jobs 3/3 finished, 2216/3600 mini-batches  admin  2026-12-12 13:16  three seeds
  b1       empty       jobs 0/0 finished, 0/0 mini-batches  admin  2026-12-12 13:16  first

$ neuromz batch delete b2
=> server 127.0.0.1:6769 (test)
Deleted batch b2 and its 3 job(s) on server 127.0.0.1:6769.
```

(The models were made with `new 4 8 3 --seed N --name iris-sN`.) `1200+`
says that the queued jobs' totals are not known yet. `batch show B` lists
a batch's jobs, `jobs list --queue-batch B` too; `batch cancel B` stops
its queued and running jobs. Jobs submitted into one model one after
another would continue each other's training, in order: give each
experiment its own model.

A **batch is accepted whole**. Past the queue's limits its jobs are
`held` and join the queue in order as places free (up to
`max_held_per_user`, 100 by default, and `max_held` server-wide), where a
job outside a batch gets `queue_full` (see troubleshooting); your held jobs
count against your `max_queued_jobs` for jobs outside a batch. `batch
create LABEL --jobs N` says the size up front: a batch whose N jobs do not
all fit is refused, and the message says how many do.

### Predict jobs and their rows

```
$ neuromz -m iris predict --data iris_test.csv --detach
=> server 127.0.0.1:6769 (test)
Job j11 (predict) has succeeded on server 127.0.0.1:6769; detached: `jobs wait j11` follows it to the end, `jobs output ID --out FILE` then fetches its rows

$ neuromz jobs wait j11
=> server 127.0.0.1:6769 (test)
Job j11 (predict of iris on iris-test-csv-dd243e5c1d) succeeded:
  30 rows predicted; `jobs output j11 --out FILE.csv` fetches them

$ neuromz jobs output j11 --out pred.csv
=> server 127.0.0.1:6769 (test)
jobs output -> pred.csv (1.2 KB)

$ head -2 pred.csv
p_setosa,p_versicolor,p_virginica
0.998550951,0.00144899194,1.40404521e-10
```

(This small job had finished before the command printed its state.)
Finished jobs stay listed until `jobs delete ID…`, `batch delete B` or
`jobs prune` (every finished job at once, or those `--older-than AGE`,
`--model M`, `--tag T`, `--state S` choose) forgets them, or for
`keep_finished_hours` when that is set above 0.

### Cancelling, and later jobs on the same model

`jobs cancel ID` stops a running job after its current mini-batch.
Later jobs on the same model are cancelled with it, each naming the
reason:

```
$ neuromz jobs cancel j15
=> server 127.0.0.1:6769 (test)
Cancelling job j15:
  j15     train      cancelling  83%, 4.1s left         names              names-en-txt-ee168df922  12-12 13:16
           attempt 1, project default, owner admin

$ neuromz jobs list --limit 3
=> server 127.0.0.1:6769 (test)
Jobs on server 127.0.0.1:6769 (7 in all, newest first):
  job     type       state       progress               model              dataset                  created
  j17     train      cancelled   -                      names              names-en-txt-ee168df922  12-01 06:14
  j16     train      cancelled   -                      names              names-en-txt-ee168df922  12-01 06:14
  j15     train      cancelled   stopped at 83%         names              names-en-txt-ee168df922  12-01 06:14
  ... more: --limit N shows more
```

`jobs retry ID...` runs a failed, cancelled or interrupted job again. `jobs cancel`, `jobs retry`
and `batch show|cancel|delete` act on every id given, each reported in turn; a job
already cancelled (cancelling the job ahead of it on its model cancels it too) counts
as cancelled.

### The queue survives a restart

The queue is on disk (`[jobs] dir`, one file per job). A clean stop
(Ctrl+C, SIGTERM, the service's stop) interrupts running jobs after
their current mini-batch and writes nothing for them; at the next start
a job whose model and data are unchanged is queued again by itself.
Stopping the server while job j12 ran:

```
ts=2026-12-01T06:14:33Z level=info event=stop message="stopping: running jobs are interrupted and resume after the restart"
ts=2026-12-01T06:14:34Z level=info event=job id=j12 state=interrupted project=default model=names dataset=names-en-txt-ee168df922 device=cpu save=server user=admin attempt=1 error="the server stopped while job j12 ran: nothing was written; it runs again after the restart when that is safe, or with jobs.retry"
ts=2026-12-01T06:14:34Z level=info event=stop message=stopped
```

and after the restart:

```
ts=2026-12-01T06:14:44Z level=info event=job id=j12 state=queued project=default model=names dataset=names-en-txt-ee168df922 device=cpu save=server user=admin attempt=2
ts=2026-12-01T06:14:44Z level=info event=jobs queued=0 held=0 promoted=0 resumed=1 interrupted=0 message="the queue after the restart"
…
ts=2026-12-01T06:14:44Z level=info event=job id=j12 state=running project=default model=names dataset=names-en-txt-ee168df922 device=cpu save=server user=admin attempt=2
```

Training is deterministic, so the second attempt gives what the first
would have. A job whose model or data changed meanwhile waits as
`interrupted` for `jobs retry`.

## 7. Training from another machine

The server listens on 127.0.0.1 by default. To serve other machines:

* **On a trusted network** (a home or lab LAN): `bind = 0.0.0.0` in
  `[network]`, and a firewall rule for the port, e.g. with ufw: `sudo ufw
  allow from 192.168.1.0/24 to any port 6769 proto tcp`; on Windows
  (private networks only):

  ```powershell
  New-NetFirewallRule -DisplayName "NeuroMZ server" -Direction Inbound -Protocol TCP -LocalPort 6769 -Action Allow -Profile Private
  ```

  The client's profile then names the server's address:

  ```ini
  [gpu]
  host = 192.168.1.20
  port = 6769
  token = nmz_…
  save = server
  ```

* **Anywhere else**, keep `bind = 127.0.0.1` and reach the port through
  an SSH tunnel (or put both machines on a VPN such as WireGuard or
  Tailscale and bind to its address):

  ```sh
  ssh -N -L 6769:127.0.0.1:6769 user@gpu-box        # then: neuromz --host 127.0.0.1 ...
  ```

  The tunnel forwards the laptop's port 6769 to the server's; the profile
  says `host = 127.0.0.1`.

These two set-ups were not run here (one machine, no SSH server); the
commands are the server's README's. An HTTP reverse proxy does not
apply: the server has no HTTP. A server with authentication off warns
when it listens beyond 127.0.0.1.

`save = server` keeps trained models in the server's store; `save =
client` keeps them apart, for this client to download with `save FILE`
(until they are deleted or their retention deletes them; by default they
are kept).

`NEUROMZ_TIMING=1` splits a call's time on standard error (the result
lines stay on standard output), to see whether the network, the upload
or the computation takes it:

```
$ NEUROMZ_TIMING=1 neuromz -m iris test iris_test.csv
timing: 0.0000 s (+0.0000) main
timing: 0.0003 s (+0.0003) configuration read (server 127.0.0.1:6769)
=> server 127.0.0.1:6769 (test)
timing: 0.0019 s (+0.0016) connected to 127.0.0.1:6769 (TCP, greeting, authentication)
timing: 0.0019 s (+0.0000) models.describe: request built
timing: 0.0024 s (+0.0005) models.describe: answered (round trip)
timing: 0.0027 s (+0.0003) iris_test.csv: client.hashes hit (the file is not read)
timing: 0.0027 s (+0.0000) datasets.describe: request built
timing: 0.0034 s (+0.0006) datasets.describe: answered (round trip)
timing: 0.0034 s (+0.0000) models.test: request built
timing: 0.0043 s (+0.0009) models.test: answered (round trip)
Tested on iris_test.csv: 30 samples
…
timing: 0.0046 s (+0.0003) exit 0
```

## 8. The dataset cache and the model cache

**Datasets are parsed once.** The first job that reads a CSV data set
turns it into a table and writes it to `[storage] cache_dir` (default
`datasets_dir/.cache`) as `SHA256.f64.nmzd`, named by the file's
content, not its name. Tables also stay in memory, up to
`dataset_cache_mb` (default 1024; least recently used first out; 0 = read
the `.nmzd` copy for each job). After a restart the copy is read in
binary. The same content in two projects, as two datasets, is parsed
once; within a project the program does not upload a file whose content
the server holds already, whatever its name. Here `tiny` (`new 2 4 1`)
trains on the dataset `small.csv` became, then on `small2.csv`, a copy of
`small.csv`, which is that same dataset:

```
$ neuromz -m tiny train small-csv-2c2e04ed1d --epochs 1 --quiet
=> server 127.0.0.1:6769 (test)
Trained 1 epoch: loss 0.0115414 (target 0.001 not reached), accuracy 99.2%, 0.0s

$ neuromz -m tiny train small2.csv --epochs 1 --quiet
=> server 127.0.0.1:6769 (test)
Trained 1 epoch: loss 0.00804955 (target 0.001 not reached), accuracy 99.2%, 0.0s

$ ls state/datasets/.cache
2c2e04ed1de04081aa8b3a534a36788c9f0a997948941f3c252206e51062cb9f.f64.nmzd
62151142b5904c730a9d3a242167b22061576f007e493d032cbc77f33bec94f7.f64.nmzd
c62f436bfeb147f3744d280510ae0880a9fff300c443b2c792421010438e2c74.f64.nmzd
dd243e5c1d4407a3113dba6aa253c343cadc3794d75f3334b286575329642d39.f64.nmzd
```

The log's timing line of each training job says where its table came
from: `parsed` (the CSV was read), `memory`, `disk` (the `.nmzd` copy) or
`nmzd` (an uploaded `.nmzd`):

```
ts=2026-12-12T13:16:27Z level=info event=job id=j13 message=timing model_s=0.0002 model=file data_s=0.0048 data=parsed train_s=0.0061 save_s=0.0004 cleanup_s=0.0003
ts=2026-12-12T13:16:27Z level=info event=job id=j14 message=timing model_s=0.0001 model=file data_s=0.0001 data=memory train_s=0.0042 save_s=0.0004 cleanup_s=0.0003
```

The copy is derived data: not counted in quotas, removed with the last
dataset of its content. `show server` does not report the dataset cache;
the log and the directory do.

**Models stay loaded for inference.** `predict`, `test` and `generate`
take a recently used model from memory instead of reading its file
again. An entry is keyed by the project, the model's name, a stamp the
store gives each write of the model's file, and the device; any write to the model (an upload, an
overwrite, a training job) makes the next request read the file again,
so no request sees an old version. A cached model keeps its parameters
only (no gradients, no optimizer state). `[compute] model_cache_mb`
(default 2048; 0 = off) bounds the memory, least recently used first out;
`model_cache_idle_minutes` (default 30) frees a model nobody used for
that long. A remote `generate --verbose` says where its model came from,
and `show server` prints the cache:

```
$ neuromz -m names generate --count 3 --seed 1 --verbose
=> server 127.0.0.1:6769 (test)
Using model names on server 127.0.0.1:6769 (profile test), user admin, project default (26501 parameters, version 2).
   1. Faroa
   2. Dina
   3. Thanin
(generated on server 127.0.0.1:6769 (profile test), user admin, project default; the model was read from its file in 0.0 s)

$ neuromz -m names generate --count 3 --seed 1 --verbose
…
(generated on server 127.0.0.1:6769 (profile test), user admin, project default; the model was in the server's memory)

$ neuromz show server | grep 'Model cache'
Model cache: 2 models held (0 in use), 0.1 MiB of 2048 MiB, freed after 30 unused minutes; 2 hits, 3 misses
```

The cache
matters for large models: GPT-2 small takes about 5 s to read, a
fraction of a second from memory. A trace always loads its own copy.

On the GPU a cached model keeps its parameters on the card between
requests (GPT-2 small: 488 MiB): its first token came after 0.015 s
there, against 5.6 s from the file (GTX 1660 Ti, 100 tokens streamed). The
card is given back for anything that needs it, and the model's copy in
memory stays: a job that starts on the GPU first takes the cached models'
GPU copies back (its log line says so, `message="the model cache gave back
the GPU copies of 1 cached model(s), 483.8 MiB, before the job …"`), and
until it ends a GPU request does not leave its copy on the card; the
GPU's idle release and `neuromz release` free them too. The next GPU
request then uploads the parameters again without reading the file
(0.19 s to the first token, the CUDA context included).

## 9. Compressed uploads

Against a server that announces `upload-zstd` (`show server` lists the
capabilities), the program sends dataset files zstd-compressed, and the
upload line of `--verbose` says how much went over the wire:

```
$ neuromz --verbose datasets upload small5.csv iris_train.csv
=> server 127.0.0.1:6769 (test)
(uploaded small5.csv, 78.1 KiB, to server 127.0.0.1:6769 (profile test), user admin, project default as dataset small5-csv-44fa6f1aaa: 31.3 KiB sent zstd-compressed, 40%, 0.0s)
Dataset small5-csv-44fa6f1aaa: small5.csv
Dataset iris-train-csv-c62f436bfe: iris_train.csv
2 of 2 file(s) on server 127.0.0.1:6769 (profile test), user admin, project default; job commands take the names (train NAME ...)

$ neuromz --verbose --no-compress datasets upload small7.csv
=> server 127.0.0.1:6769 (test)
(uploaded small7.csv, 78.1 KiB, to server 127.0.0.1:6769 (profile test), user admin, project default as dataset small7-csv-0dc206b280)
Dataset small7-csv-0dc206b280: small7.csv

$ neuromz --verbose datasets upload small6.csv
=> server 127.0.0.1:6769 (test)
  (small5-csv-44fa6f1aaa holds this file already: no upload)
Dataset small5-csv-44fa6f1aaa: small6.csv
```

`iris_train.csv` was not sent again: the server had it; nor was
`small6.csv`, a copy of `small5.csv`. `datasets upload`
sends data without starting a job; job commands then take the dataset's
name where they take a file. The dataset's name and SHA-256 are those of
the file itself, compressed or not, so deduplication works either way.

On the client, `--no-compress` or in `client.conf`,
above every profile or inside one:

```ini
compress = no          ; or yes (the default)
compress_level = 9     ; 1 (fastest) .. 19 (smallest, slow)
```

On the server, `[limits] upload_zstd_window_mb` (128) bounds the
decoder's window; 0 takes plain uploads only and does not announce the
capability. The quota counts the file's own size, not the compressed
size. An upload cut off resumes where the server is, the next time the
same file is sent.

## 10. GPU settings

The Linux machine of this guide has no GPU; this section was run on the
Windows machine (a GTX 1660 Ti, a CUDA build: `-DNMZ_CUDA=ON`).

| key | default | what it does |
|---|---|---|
| `[compute] backend` | `auto` | the device of requests that name none; each job or request may ask for `cpu`, `cuda` or `auto` (`--device`) |
| `[compute] cuda_device` | 0 | which NVIDIA GPU |
| `[compute] max_vram_mb` | 0 | the GPU memory all jobs together may hold (0 = what was free when the GPU started). A job that runs out of memory beside others waits and runs again alone; out of memory alone, it fails with `out_of_memory` and a message suggesting a smaller batch |
| `[compute] gpu_driver` | `native` | the GPU code of requests that name none: `native`, or `cudnn` (NVIDIA's cuDNN 9 for the convolutions, 2–4× faster on large ones, where it is installed). A request chooses with `neuromz --gpu-driver cudnn …` |
| `[compute] cudnn_path` | `""` | cuDNN's directory, if it is not on the search path |
| `[compute] cuda_module` | `""` | the CUDA module (`neuromz_cuda.dll`, `libneuromz_cuda.so`: its file or its folder) when it is not next to the server; without it the server computes on the CPU and `show device` says what is missing |
| `[compute] gpu_idle_release_minutes` | 5 | after this many minutes without a GPU job or request, the server gives back everything it holds on the card (CUDA context, streams, cuBLAS handles, buffers, cached models' GPU copies); the next GPU job starts them again (a second or so). 0 = never |
| `[compute] max_keep_alive_minutes` | 240 | the longest keep-alive a request may ask (users and projects may lower it) |
| `[jobs] gpu_minutes_per_day` | 0 | GPU time per user and per project per day (UTC); over it, `auto` runs on the CPU and `cuda` waits. 0 = no budget |

From the client:

* `neuromz --keep-alive 30m …` asks the server to keep the GPU loaded for
  30 minutes after the request, for a series of jobs.
* `neuromz release` (an admin) releases the GPU now.
* `neuromz show device` shows the server's devices, the GPU's memory,
  what the server holds, how long it has been idle and when it will be
  released, and the GPU driver.

```
$ neuromz --keep-alive 30m --device cuda -m iris predict 5.1 3.5 1.4 0.2
…
$ neuromz show device --full
=> server 127.0.0.1:6769 (test)
Device on server 127.0.0.1:6769: cuda (the server's default; --device or `set device` asks for another)
  cpu    ready: host CPU (6 threads), CPU kernels fast (avx2+fma)
  cuda   ready: NVIDIA GeForce GTX 1660 Ti, compute capability 7.5, 6143 MiB (5118 free; jobs hold 4.0 MiB, may hold 5132)
         per-thread GPU states: 1 (0 held by a thread now), 4.0 MiB of the 4.0 MiB held
         GPU driver: native by default (cuDNN 9.28.1 there, 0 convolution calls so far; --gpu-driver chooses per command)
         holding: idle 0 s, released in 1800 s (kept alive 1800 s more)
Server: neuromz-server 2.1.0, protocol 1.1, library 2.1.0; you are admin (session c4)

$ neuromz release
=> server 127.0.0.1:6769 (test)
Released the GPU of server 127.0.0.1:6769: 4.0 MiB given back, and the CUDA context; 0.0 MiB still held by models in use
```

After the release `show device` says `free not asked: released` (asking
would start the GPU again) and `holding: nothing`; the next GPU request
starts it. A release gives back the cached models' GPU copies too (section
8): with GPT-2 small cached, `487.1 MiB given back, and the CUDA context`.

On a server without a usable GPU these say so:

```
$ neuromz release
=> server 127.0.0.1:6769 (test)
error: server 127.0.0.1:6769: unavailable: this server has no usable GPU: nothing to release

$ neuromz --device cuda -m iris predict 5.1 3.5 1.4 0.2
=> server 127.0.0.1:6769 (test)
error: server 127.0.0.1:6769: unavailable: the cuda device is not available on this server: no CUDA module: libneuromz_cuda.so is not next to the program (/usr/local/bin); the NeuroMZ CUDA package has it there (from source: configure with -DNMZ_CUDA=ON), or set cuda_module to its folder
```

## 11. As a service

Neither service was installed for this guide (no root on the Linux
machine for systemd, no administrator on the Windows machine); this
section follows the server's README, `dist/neuromz-server.service` and its
Windows service code, and the Windows options' answers without an
administrator are shown below.

**Linux, systemd.** `dist/neuromz-server.service` runs the server in the
foreground as the user `neuromz`, with its state in `/var/lib/neuromz`
(systemd's `StateDirectory`) and the configuration and tokens file in
`/etc/neuromz` (`ConfigurationDirectory`). Its header has the steps:

```sh
sudo install -m 755 build/neuromz-server /usr/local/bin/
sudo useradd --system --no-create-home --shell /usr/sbin/nologin neuromz
sudo install -D -m 644 dist/server.conf.example /etc/neuromz/server.conf    # then edit it
neuromz-server --new-token admin admin        # prints a token and its line for the file:
sudo sh -c 'echo "admin  admin  sha256:..." > /etc/neuromz/tokens.conf'
sudo chown root:neuromz /etc/neuromz/tokens.conf && sudo chmod 640 /etc/neuromz/tokens.conf
sudo install -m 644 dist/neuromz-server.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now neuromz-server
journalctl -u neuromz-server -f              # the log
```

The unit starts `neuromz-server --foreground --config
/etc/neuromz/server.conf`, stops it with SIGTERM (running jobs stop after
their current batch and resume at the next start; `TimeoutStopSec=60`)
and restarts it on failure. A service has no terminal to show a new
token on, so the tokens file must exist first (`--new-token` prints the
line). `systemctl disable --now neuromz-server` removes it from the boot.

**Windows, a native service** (from an administrator's PowerShell):

```powershell
.\neuromz-server.exe --new-token admin admin        # put its line into C:\ProgramData\NeuroMZ\tokens.conf
icacls C:\ProgramData\NeuroMZ\tokens.conf /inheritance:r /grant:r "*S-1-5-18:(F)" "*S-1-5-32-544:(F)"   # optional: the service makes it private at its start
.\neuromz-server.exe --install-service              # NeuroMZServer, starts with Windows (LocalSystem)
sc.exe start NeuroMZServer
.\neuromz-server.exe --uninstall-service            # stops and removes it
```

(`sc.exe`, not `sc`: in Windows PowerShell `sc` is `Set-Content`.) Without
an administrator the options say so and change nothing:

```
PS> .\neuromz-server.exe --install-service --config server.conf
error: cannot open the service manager (run this as administrator): error 5
PS> .\neuromz-server.exe --uninstall-service
error: the service NeuroMZServer is not installed (or this is not an administrator)
PS> .\neuromz-server.exe --service --config server.conf
error: --service is for the Windows service manager (install with --install-service)
```

`--install-service` registers the service `NeuroMZServer` (automatic
start, account LocalSystem) with the command `neuromz-server.exe
--service --config PATH`, where PATH is the `--config` given at
installation or `%ProgramData%\NeuroMZ\server.conf`. The service logs to
`%ProgramData%\NeuroMZ\server.log` unless `[logging] file` says
otherwise, and its stop is the same clean shutdown as Ctrl+C.
`--uninstall-service` leaves models, datasets and tokens where they are.
On Linux these options only point elsewhere:

```
$ neuromz-server --install-service
error: --install-service is for Windows; on Linux use dist/neuromz-server.service (README)
```

## 12. Troubleshooting

Errors go to standard error as `error: …` lines, with exit status 1 (2
for a start-up error). A server error names the server, the profile,
the user and the project, then a stable error name and the message.

**Nothing listens on that port** (a wrong port, or the server is not
running):

```
$ neuromz --host 127.0.0.1:6768 --token nmz_… show device
=> server 127.0.0.1:6768
error: server 127.0.0.1:6768: cannot connect to 127.0.0.1:6768: Connection refused (nothing listens on that port: is the server running, is the port right?)
```

Check the `event=listen` line of the server's log for its address and
port; a server bound to 127.0.0.1 is not reachable from other machines.

**A wrong token:**

```
$ neuromz --host 127.0.0.1:6769 --token nmz_not_a_real_token show device
=> server 127.0.0.1:6769
error: server 127.0.0.1:6769: unauthorized: the token is not valid
  (the token is missing or wrong: `token =` in the profile, or --token)
```

The server logs it as a warning (the token itself never arrives):
`level=warn event=connection session=c47 ip=127.0.0.1:50970
error=unauthorized message="the token is not valid"`. A token added to
the tokens file works only after a restart.

**A wrong or missing password** (users mode):

```
$ neuromz --profile alice models list
=> server 127.0.0.1:6769 (alice)
error: server 127.0.0.1:6769: unauthorized: the user name or the password is not valid
  (the user name or the password is wrong)
```

Without a password source and without a terminal:

```
error: no password for alice
hint: password, password_command or password_env in the profile, the variable NMZ_ALICE_PW, or a terminal to be asked on
```

**A token client and a server without authentication:**

```
$ neuromz --host 127.0.0.1:6769 --token nmz_… show device
=> server 127.0.0.1:6769
error: server 127.0.0.1:6769: 127.0.0.1:6769 does not authenticate clients (auth = none), but this client has a token: it stops, since anyone on the path could pose as that server. Remove the token to use it.
```

**A full queue.** With `queue_size = 1` (the test server restarted with
`--set jobs.queue_size=1`), one job running and one queued, a third job
is refused; the same job in a batch is held instead:

```
$ neuromz -m names train names_en.txt --epochs 6 --detach
=> server 127.0.0.1:6769 (test)
error: server 127.0.0.1:6769: queue_full: 1 job is waiting already (the server's queue_size); try again later

$ neuromz -m names train names_en.txt --epochs 6 --detach --queue-batch b1
=> server 127.0.0.1:6769 (test)
Job j3 (train) is held on server 127.0.0.1:6769, in batch b1 (for room in the queue (1 job is waiting already (the server's queue_size)); held jobs join it in the order they came); detached: `jobs wait j3` follows it to the end
```

Wait (`jobs wait`), raise `queue_size` (or a user's or project's
`max_queued_jobs`), or submit into a batch.

**An upload that does not fit the quota** (the users-mode server with `--set storage.quota_per_user_mb=1`):

```
$ neuromz --profile alice -m iris train big.csv --epochs 1
=> server 127.0.0.1:6769 (alice)
error: server 127.0.0.1:6769: quota_exceeded: this upload (0.9 MiB) does not fit project forecasts's quota: 1 MiB, of which 0.2 MiB used, 0.8 MiB free
```

It is refused before its first byte. `show storage` lists what counts, by
kind (models with every version, datasets, jobs, unfinished uploads, the
files kept for an import); delete what is no longer needed, or ask for a
larger quota.

**Other errors met while writing this guide:**

| error | meaning |
|---|---|
| `not_found: no model named 'nosuch' in project default` | a model name that is not on the server (or in a project you are not a member of: it does not exist for you) |
| `not_found: no batch b3 in project default` | a batch id that does not exist in the project (`batch list` shows them) |
| `invalid_argument: sample 0 has 2 number(s); the model takes 4` | the input does not fit the model |
| `unavailable: the cuda device is not available on this server: …` | `--device cuda` on a server without a usable GPU |
| `forbidden: alice may not do jobs.train (needs train)` | the token's scope or the user's role is too low |
| `conflict: model 'm' has a training job queued or running (j7): step changes the model, so it waits until the job ends` | `step`, `set` and `reinit` change the model: they wait for its training job (`jobs wait j7`) |
| `error: [auth] mode = users needs an admin account first: …` | users mode without an admin: `neuromz-server --create-admin NAME` |

The server's log has one line per connection, request and job event;
a request that failed has its error name and message
(`op=models.predict result=invalid_argument … message="sample 0 has 2
number(s); the model takes 4"`).

## Where next

* The server's [README](https://github.com/mzprog/neuromz-server#readme):
  quotas and retention, moving from tokens mode to users mode, security,
  the log, the protocol.
* [USING-NEUROMZ.md](USING-NEUROMZ.md) sections 2 and 7: the client side
  of remote mode, what runs remotely, jobs and batches in scripts.
* [QUICKSTART.md](QUICKSTART.md) and [TRACE.md](TRACE.md): the program on
  its own.
