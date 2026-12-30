# neuromz-cli — design

The principles of the `neuromz` program: how it behaves, and why. See also the library's
[docs/DESIGN.md](https://github.com/mzprog/neuromz), the protocol's [PROTOCOL.md and
docs/DESIGN.md](https://github.com/mzprog/neuromz-protocol), the server's
[docs/DESIGN.md](https://github.com/mzprog/neuromz-server), and docs/JSON.md for the JSON output.

Contents: Repositories, versions and builds · The command line · Output and JSON · Local and remote
mode · client.conf and the program's files · Transfers · Devices · The shell · Data · Models ·
Training output · Trace, step and the views · Importance · Text models and generation · Server
commands · Packages · Testing

## Repositories, versions and builds

The first six rules are the same in every NeuroMZ repository.

- **No release or version tag until the project is declared ready.** Earlier tags (library
  2.0.0–2.2.0, program 2.0.0–2.3.0, protocol 1.0.0 and 2.0.0, server 0.1.0 and 0.2.0) were
  development snapshots, now withdrawn; the changelog's numbers name those snapshots. NeuroMZ 1
  keeps `v1-legacy` (and the library's `v1.0`).
- **Lockstep MAJOR:** neuromz, neuromz-cli and neuromz-server share it (2.0.0 first, also for later
  repositories); MINOR and PATCH are each one's own. Any 2.x works with any 2.x through the
  handshake's capabilities (a missing feature is a clear error, never a crash); a breaking change,
  such as a new protocol, is 3.0.0 for all. neuromz-protocol's MAJOR is the handshake's protocol
  number (1.0.0 first, minor 0), changed only by incompatible wire bytes; the early HTTP stage never
  counts. Between releases the version is `X.Y.Z-dev` (here `2.1.0-dev`, protocol `1.0.0-dev`), in
  `NMZ_CLI_VERSION_STRING` beside CMake's numeric `project(VERSION)` (checked to match), and
  `NMZ_CLI_VERSION` in the code.
- **Work happens on the `-dev` branch** (named after the next release, GitHub's default); `master`
  moves only at a release (until then the program's and server's pin withdrawn tags and do not build
  from a fresh clone). Nothing reaches GitHub (pushes, branches, tags, releases, settings) without
  the maintainer's approval.
- **Testing is local; `linux-check.sh` passes before any push.** Windows: MSVC plain, OpenMP, CUDA.
  Linux: the library's `scripts/linux-check.sh` builds all four repositories side by side at the
  commits to push (GCC and Clang, Release and ASan + UBSan, warnings as errors everywhere, since
  dependencies are lenient only inside another project's build) and runs every suite, the program's
  smoke test against the server just built. Dependents build on local checkouts, so pins move only
  to commits that passed with them; a GPU test skipped without a GPU is no failure; the script uses
  its own `NEUROMZ_CLIENT_CONFIG`. CI stays for the badge: work is done when local checks pass.
- **Pins are full 40-digit commit SHAs** on the dependency's development branch, never tags or
  branches, so builds reproduce: every FetchContent between repositories and every default CI ref
  (the program's and protocol's CI build the server; the program's library pin is
  `NMZ_LIBRARY_REF`). `-DNMZ_LOCAL_PATH`, `-DNMZP_LOCAL_PATH` and the CI inputs `protocol_ref`,
  `server_ref` serve multi-repository work; one program CI job builds against the library's branch
  head to show breakage early. A dependency change moves the dependents' pins in the same work,
  tested against them; a CI- or docs-only change needs no pin (breaking the protocol CI → server →
  protocol cycle).
- **OS code stays in the portability layers; nothing needs Python.** Only the library's
  `src/platform/platform.c` (file names, process lock, loading shared libraries), the program's
  `src/term.c` and the command layer's `src/platform.c` (terminal detection and width; on Windows UTF-8 output and `argv` by
  `SetConsoleOutputCP(CP_UTF8)`, `CommandLineToArgvW`, and `_wfopen`; absolute paths,
  `realpath`/`_wfullpath`; a monotonic clock, `clock_gettime`/`QueryPerformanceCounter`), the
  protocol's `src/sock.c` (sockets, randomness, sleep, clocks), the server's `src/plat.c` and
  `src/service.c`, and one helper per test suite differ by OS; elsewhere plain C11, whose only
  conditionals are compiler attributes (`__attribute__((format))`), strict-C11 feature macros and
  device backends behind the library's ops table. Python is only in local experiments, in their own
  virtual environment.
- **An installed library is checked for features, not versions:** `-DNMZ_USE_INSTALLED=ON` takes any
  2.x (`find_package(neuromz 2.0)`); the command layer's `src/client.h` stops the build naming a missing
  `NMZ_HAVE_BACKENDS`, `NMZ_HAVE_THREADS` or `NMZ_HAVE_MODEL_WORDS`.
- **Build ids:** `neuromz --version` / `version` prints `neuromz 2.1.0-dev`; `version --full` adds
  builds, `neuromz-cli 2.1.0-dev (build 76af9b8 2026-12-01; library 2.1.0-dev, build 7f5ab9e
  2026-12-01; protocol 1.0.0-dev, build 3293fdf 2026-12-01)` (JSON `build`, `library`,
  `library_build`, `protocol`, `protocol_build`): the git short SHA (`-dirty` if modified) and date,
  stamped by `cmake/build_id.cmake` at every build, `unknown` outside the top of its own checkout.
  `neuromz-server --version` works alike.
- **The commands are the command layer's:** neuromz-client (`include/neuromz_client.h`) reads,
  checks and runs every command and writes its text and `--json`; this program gives it a terminal
  (`main.c`: the shell, Ctrl-C, the progress line drawn from its events; `edit.c`: the line editor;
  `term.c`: the OS's terminal). Its sources are split by command as this program's were
  (`commands.c`, `cmd_*.c`, `options.c`, `json.c`, `remote*.c`).
- **The `data`, `data-text` and `data-cifar10` targets run the library's download scripts,** so the
  checksums exist in one copy.

## The command line

- **Two ways to run:** `neuromz` alone starts the interactive shell; `neuromz CMD ARGS...` runs one
  command, scriptable and testable, with `-m FILE` loading a model before it and `-o FILE` saving it
  after, so one-shot calls compose in shell scripts.
- **Global options go anywhere** before `--`, as with git or docker: `options.c` lists them
  (`--json`, `--jsonl`, `--verbose`, `--full`, `--explain`, `--profile`, `--project`, `--host`,
  `--token`, `--user`, `-m`, `-o`, `--device`, `--cpu-kernels`, `--gpu-driver`, `--marker`,
  `--echo`, `--quiet`, `--no-compress`, ...), except names a command owns with another meaning
  (`quota`/`retention`/`settings` `--user`, `--project`; `token --user`; `grant`/`revoke --project`;
  `train --quiet`; `set device`).
- **`--json` is global only**, so files are written with `--out FILE`, format by extension (`trace
  --out t.json`, `show weights --out w.csv`, `pack --out`; `-o` saves a model).
- **Three detail flags on every command**, shell lines too (`cli_take_flags`): `--verbose` adds
  inputs, settings and where it ran; `--full` every row of a view; `--explain` the reasons where the
  program teaches (new's choices, the views' legends).
- **Help:** `help` is a grouped one-line-per-command list; `help COMMAND` or `COMMAND --help` the
  details, for every command including the server's (`help jobs`, `batch`, `datasets`); `help exit`
  is `help quit`.
- **`--detach` and `--queue-batch B` belong to the program**, removed before the command sees them
  (else `--detach` would reach the server as a training option; `--batch` is the mini-batch size);
  locally an error, as a command runs to its end here.
- **Samples and per-run options:** `--sample N` picks one sample for `predict`, `trace`, `step`,
  `gradcheck` and `show sample`, counted from 1 (the protocol counts from 0; the program converts).
  Options given to `train`, `--val-file` among them, apply to that run only and override the stored
  settings.

## Output and JSON

- **Short by default:** `new` prints layers and parameter count in two lines; training one progress
  line redrawn in place on a terminal (`\r` and spaces, never wider than it, erased exactly as its
  drawn width is remembered, Windows console too), nothing elsewhere, then a one-line summary
  (`--verbose`: header, epoch lines, long summary); a file result prints `trace -> t.json (4.4 KB)`.
- **Errors carry their remedy:** an `error:` line, then `hint:`; "no such file" gives the absolute
  path; a misused command names the right one (`test 1 1`: test takes a data file, one sample is
  `predict 1 1`).
- **One provenance line,** `=> server HOST:PORT (profile)`, at the first connection (the shell at
  start), never with `--json` or `neuromz --quiet` (`train --quiet` keeps its meaning); the rest is
  `--verbose`. Messages name the server by host and port, a job error the job and how to query it; a
  lost connection is reported as lost (the heartbeat), not as slowness.
- **Numbers:** 6 significant digits on screen, 9 in files (a float32 reads back the same), each
  printed by one function for local and remote, like `predict`'s `output:` line
  (`cli_print_outputs`).
- **`--json` is one object per run,** `{"ok", "server", "model", "steps", "error"}` at the end, each
  command (a piped shell's lines too) a step with its own fields (stable names, full precision; the
  server's lists as its objects), never printed text; warnings are `notes`, an error is `{message,
  hint}`. Scripts never parse text for failures, and remote fills the fields local does. `--jsonl`
  streams one step per line. Commands run unchanged with stdout and stderr captured (temporary
  files, `dup`/`_dup` in the portability layer).
- **`NEUROMZ_TIMING=1`** prints a stderr line per step (time since `main` and since the last step):
  configuration, connection (opened at once to time it apart), each request's round trip, hash-cache
  hits, reading and hashing, transfers, job events, local parsing and training. As an environment
  variable it reaches every command and script and leaves stdout alone. With `--json` the lines
  bypass the capture (`cli_stderr_line`) and fill `"timings": [{"at", "step", "what"}]`; with
  `--jsonl` stderr only. The server's own split is its `message=timing` log line. A one-shot `-m
  NAME CMD` reuses the model's description, saving a round trip.

## Local and remote mode

- **Remote mode** keeps the current model on a neuromz-server, by name: `new` builds it there
  (explained with the library's lines), `load FILE` uploads, `load NAME` picks a server model, `save
  FILE` downloads (`-m`/`-o` likewise). `train`, `test`, `predict`, `generate` and `trace` compute
  there; views print the model's structure with the program's own printers, and the views of a
  pass (trace, step, compare) are the library's (`nmz_explain_*`), made on the server from the
  program's sample, so remote output is local output and only the lines travel. `show gates` and `show attention` print the numbers
  the server computes with the library's statistics (`models.gates`, `models.attention`), over the
  given text or, without one, the model's training data on the server. The shell's prompt names the server and the model.
  Without client.conf, or with a local profile, the program is exactly the local one (same output,
  byte-identical model files).
- **Work runs where the model is:** a server's model is computed on by the server, on its device, and
  only the result comes back; local inputs (`--data`, `--file`, `--text`) go to the server. `save` is
  the one command that downloads a model, to send it to someone or move it to another server.
- **Same commands, same words:** remote prints what local prints, through the same function where
  possible; server errors pass through (`unknown_operation`, `invalid_argument`, ...).
- **Capabilities first,** so an older server fails clearly instead of ignoring an argument; the
  error or note names its build (asked once, `server.capabilities`) and everything it lacks.
- **Sizes past 2^31 − 1 only to a server that reads them** (2.3.0): every size the program keeps is
  64-bit, so `--limit`, `--sample`, `--window` and the like take any value the data allows. A
  request with such a size goes only to a server with `wide-sizes`; an older one would cut it, so
  the program does not send that request and says why (`payload_too_large`: which size, and that the
  server lacks: the capability wide-sizes). Everything within 32 bits works with every 2.x server.
- **No fixed limits but an older server's** (round 5c): names, `--as`, `--label`, tags, validation
  files, an import's files, a server's `--checkpoint-every`, `--sample-length` and `test --batch` have
  no limit here. A server without `no-fixed-limits` keeps the protocol's old ones (names of 64, a
  label of 24, 4 tags of 24, 64 validation files, 16 import files, 100000, 4000, 1000000): the
  program asks the server's capabilities (connecting first if it must), and past such a limit sends
  nothing and says it as the server would (`bad_request`, the limit, and that the server needs a newer
  NeuroMZ). A name the program makes itself (from a file's name) stays within 64, so it is the same on
  every server.
- **A remote `train` is a job with the program's own option arguments,** parsed by the server with
  the library's parser, so an option means the same and a bad one gets the same message; its epoch
  events print as local epoch lines. Training always updates the model it trains, as a new version
  (2.2.0), whatever `save` says: `save` only places a new model (a copy made by `--as NAME`, which
  becomes the current one); a `--stages` plan therefore always chains.
- **One connection per run** carries MessagePack requests, files in DATA frames with their SHA-256
  and job subscriptions; the shell reconnects when the server closed it as idle. The token is proved
  in the handshake, never sent; the server's proof is checked, and a program holding a token refuses
  a server offering no authentication, which could be anyone on the path. Connections are plain: TLS
  is a reverse proxy's job.
- **`-m FILE` uploads only a changed file:** hashed (see the hash cache), checked with
  `models.describe`, uploaded only when `upload_sha256` differs, else each command adds a version.
- **`import` on a server sends what the library's import reads** (`nmz_import_files`: the weights,
  an ONNX file's external data, config.json and the tokenizer's files, each with its path below one
  folder) and the server imports them at the same paths, so the stored model is the local import's,
  byte for byte. Each file is sent by content (SHA-256, size) and resumes like a dataset
  (`models.import_offset`, `models.import_upload`); a name in use is refused before anything is
  sent. No command is local only any more.
- **`chat` on a server is the local chat with its turns answered there:** the program keeps the
  history and builds each prompt (one code path, so local and remote conversations are the same
  text), and a chat session on the server (`chat.open`, `chat.turn`, `chat.close`) keeps the
  model and its attention cache on the session's device (the program's device, sent with
  `chat.open`; else the server's default), so the prompt's common prefix with the last one is not
  encoded again. The structure is fetched first for the format, the tokenizer and the context.
- **`--profile local`** needs no `[local]` profile, so a hint can always name it.
- **Server messages name the user's files**, not the datasets they became.

## client.conf and the program's files

- **Profiles** live in `client.conf` (Linux `~/.config/neuromz/`, Windows `%APPDATA%\NeuroMZ\`, or
  `NEUROMZ_CLIENT_CONFIG`): `mode = local|remote`, `host` (`HOST[:PORT]`; a URL is refused, as the
  server speaks no HTTP), `port`, `token`, `user`, `password_env`, `password_command`, `project`,
  `save = server|client`; a top-level `default = NAME` picks one without `--profile`; `--host` and
  `--token` override.
- **`--host H` without `--profile`** uses only the command line and client.conf's top-level keys
  (the program's preferences `cpu_kernels`, `gpu_driver`, `cudnn_path`, `cuda_module`, `compress`,
  `compress_level`, `reply_timeout_ms`: how long a server's answer is waited for, default 600000),
  never a profile, whose token would go to another server. All but `cuda_module`
  may also sit in a profile; a command-line flag wins.
- **Settings that were fixed numbers** (2.3.0) are client.conf keys too, at the top level or in a
  profile, each a whole number with its old value as the default: `checkpoint_minutes` (a local
  run's checkpoints, default 30; 0 = none; `--checkpoint-every` wins), `transfer_retries` (an
  upload, download or import whose connection broke is tried again, default 3), `hashes_kept`
  (the files whose SHA-256 `client.hashes` remembers, default 500), `poll_ms` (how often a followed
  job's status is asked for its progress line, default 1000), `detach_wait_s` (how long `--detach`
  waits for a queued job with nothing ahead of it, default 5) and `history` (the lines the shell's
  line editor keeps, default 200; 0 = none). A wrong value stops the command with
  `error: client.conf: KEY is WHAT, not 'VALUE'`.
- **A password is written down only when the user saves it.** With `user = NAME` it comes from the
  profile's `password =` key (saved there by NeuroMZ Lab when its user asks, or by hand; the file is
  the user's only, and the program warns when others can read it), else `password_command` (its first
  output line, e.g. `pass show neuromz/alice`), else the variable `password_env` names (default
  `NEUROMZ_PASSWORD`), else a prompt without echo. `--user` and `--token` on the command line come
  first: a saved password is used only for the profile's own user. A manager is best; a variable
  avoids files but is readable by the same user and in shell history if typed inline (fine for CI);
  a saved password is as safe as the file; a prompt needs a person. It stays in memory for reconnects; PBKDF2
  runs once per session.
- **client.conf is the user's:** never written, with a warning once per run when others can read it
  (POSIX group/other bits): `warning: PATH can be read by other users of this computer (mode 0644);
  it may hold tokens or passwords: chmod 600 PATH`.
- **The program's own files are private:** `client.state`, `client.hashes` (each file's SHA-256 with
  size and modification time, so a known file is not read again) and a downloaded model's temporary
  copy go through `cli_fopen_private`: 0600 on POSIX even over a wider old file (the atomic replace
  keeps the new mode), the user's `%APPDATA%` and `%TEMP%` on Windows.
- **The project:** `--project`, else `NEUROMZ_PROJECT`, else `project use` (per profile in
  `client.state`; `project use -` forgets), else the profile's `project =`, else the server's
  default. Every model, dataset and job request carries it, so one-shot and shell act alike.
- **New passwords** (`user create`, `user passwd`) are asked twice or read from one stdin line
  (`--password-stdin`); only their verifier is sent. The program draws API tokens and sends only
  their hash (`token create`).

## Transfers

- **Uploads resume** (`upload-resume`): the program asks the server's byte count
  (`datasets.upload_offset`) and sends the rest; after a drop (noticed within 10 s) it retries after
  2, 5 and 10 s and says the same command resumes later. Older servers get whole uploads.
- **Dataset uploads are zstd** (`upload-zstd`): one frame, level `compress_level` (default 9,
  1..19), window 128 MiB, compressed while sent, with the file's SHA-256 for the server to verify; a
  resume compresses from the file offset. `--no-compress` or `compress = no` sends plain, as does a
  fallback (with a note) when the server's window limit refuses. The line gives the wire size ("N
  KiB sent zstd-compressed, P%"); JSON `upload_bytes`, `upload_wire_bytes` (per file with `ok` in
  `datasets upload`; absent when not sent). Models go plain: float32 compresses poorly.
- **Nothing is uploaded twice:** a data file a command needs (CSV, text, MNIST's IDX pair) becomes a
  dataset named from its file name and SHA-256 (`xor.csv` → `xor-csv-` and ten hex digits), skipped
  when present; failing that, a dataset with the same SHA-256 (from `datasets.list`), format and
  labels is reused (`--verbose` says so).
- **Downloads resume:** a broken `save` asks for the rest up to three times, seconds apart, then
  checks SHA-256 and version against the first answer; a model changed meanwhile is refused.
- **A server's model is described, not downloaded** (`model-structure`), since a whole GPT-2 small
  (476 MiB) took minutes to print a table: `fetch` asks `models.download` with `"parameters": false`
  (layers, shapes, vocabulary, tokenizer, classes, settings), and each view fetches what it prints
  (`show weights` 12 columns per row, all with `--full` or `--out`; `show filters` the convolution
  layers; `show sample` predicts remotely, `remote_predict_one`). `show gates` and `show attention`
  need every weight and are refused with the way (`save`, then `--profile local`). Only `save`
  downloads; an older server gets whole downloads, with a note.
- **`predict --rows FILE|-`** reads a sample per line; remote `models.predict` requests are sized by
  `max_frame` and `max_frame_out`, with local output; a row (or its answer) larger than a frame goes alone, as a
  stream (`large-messages`).

## Devices

- **CPU kernels:** training and prediction use the library's fast path (`--cpu-kernels
  fast|reference`, `cpu_kernels =`); `trace`, `step`, `gradcheck`, `compare` always use the
  reference, whose arithmetic they show. OpenMP is on when available (`NMZ_OPENMP`);
  `OMP_NUM_THREADS` sets threads (physical cores are usually fastest).
- **GPU driver:** `--gpu-driver native|cudnn` or `gpu_driver =`, with `cudnn_path = DIR`;
  process-wide locally (`nmz_gpu_driver_set`), sent as `gpu_driver` with every computing request and
  job to a server with `gpu-driver`, else a note once naming its build.
- **The GPU when usable, else the CPU:** the program links no CUDA and uses the GPU through the CUDA
  module (beside the program, or at `cuda_module`). Without a usable GPU the note is `auto: no
  usable GPU, using the CPU`; an old driver or GPU falls back with the remedy (driver older than
  CUDA 13: update; GPU below compute 7.5: CPU).
- **`--device auto` is the program's default** (the library's is the CPU), as a program chooses for
  its user; a plain build has no CUDA, so auto is the CPU, and `-DNMZ_CUDA=ON` asks for the GPU.
  Auto never switches by network size, a threshold being harder to predict than a note: a GPU run
  under 5000 weights notes that the CPU is usually faster, and a GPU run reports the memory used.
- **The choice is always shown,** tagged `[auto]` with its reason or `[yours]` (`device cuda [auto]
  <GPU>, 6144 MiB: a usable GPU was found (--device cpu for the CPU)`), among new's choices and in
  train's header; a fallback prints the library's reason; an unusable explicit `--device cuda` is an
  error with the reason, never a silent fallback.
- **The device is the session's,** not the model's (files record none): `set device D` changes it
  without a network and checks it at once, keeping the old one if unusable; `new --device D` sets
  it; `train --device D` or a one-shot `--device D` (not after `set`) applies to one command. A GPU
  is initialised only by commands that compute (`new`, `train`, `test`, `predict`, `trace`, `step`,
  `gradcheck`, `generate`, `compare`, views running the network), never by `help`, `load`, `save`,
  `show params`.
- **`show device`:** the device and whether it is ready; `--full` adds backends, GPU memory and
  state, CPU kernels (instruction set, threads), driver and cuDNN (version, or where sought), what
  the CUDA module lacks (the folder searched), and the server's kernels, driver, cuDNN and
  cuDNN-computed convolutions. JSON `gpu_driver`, `cudnn`, `server_gpu_driver`, `server_cudnn`.

## The shell

- **A piped shell prints results only** (no prompt, no echo of lines, which would double what a
  script reads; `--echo` restores it). `--marker TEXT` prints TEXT after each command, so a driving
  program knows where a streamed reply ends.
- **`! COMMAND` and `generate --run`** go to `cli_shell_run` (`system`; `_wsystem` on Windows,
  where the line is wrapped in one more pair of quotes for `cmd /c`): always this machine, never a
  request. Its output is the program's standard output, standard error under `--json` (the JSON
  stays one object). A shell `!` line is taken before tokenizing, so the command is as typed.
  `generate --out` writes each result whole (no streaming to the screen); `{n}` and `{out}` are
  replaced as raw text (quoting is the user's), and a server's results are written here.
- **A shell line is a command, not a command line:** command-line options are refused with the
  shell's way (`load FILE` for `-m`); a leading `~/` is HOME (USERPROFILE).
- **Colour** (ANSI prompt) only on a terminal with `NO_COLOR` unset and `TERM` not `dumb`; on
  Windows only if `cli_console_init` enabled `ENABLE_VIRTUAL_TERMINAL_PROCESSING`.
- **Its own line editor** (`edit.c`; readline or linenoise would be a dependency): Tab completes
  file names (folders get a slash, files a space outside quotes; several: the common start, a second
  Tab lists them); Left/Right/Home/End, Ctrl-A/E/B/F, Backspace over UTF-8, Delete, Ctrl-U/K,
  Up/Down over the session's last 200 lines, Ctrl-D on an empty line ends. POSIX uses raw mode
  (termios) per line, keeping ISIG for Ctrl-C; Windows reads key events (`ReadConsoleInputW`),
  converting UTF-16 to UTF-8. Non-terminals and `TERM=dumb` read plain lines, so scripts are
  unaffected. A line takes as many rows as it needs: each redraw goes back to its first row, clears
  down and writes it again, placing each character as the terminal wraps (a wide character that does
  not fit starts the next row) with its display width from a small table (East Asian wide and
  full-width: two columns; combining marks: none; the prompt's ANSI colours: none). POSIX moves the
  cursor with ANSI sequences; Windows with `SetConsoleCursorPosition`, as cursor moves do not depend on
  VT processing. A resize (SIGWINCH, waited for with `pselect` so none is missed; the console's
  `WINDOW_BUFFER_SIZE_EVENT`) reads the width again; the terminal has reflowed the drawn line, so the
  cursor's row is worked out at the new width.

## Data

- **Tables when they say more:** `--inputs`, `--targets`, `--window` and `.nmzd` use the library's
  tables (columns by name, windows from a series); other calls read CSV directly, same results.
  Several files, globs (`cli_glob`: POSIX `glob`, Windows `FindFirstFileW`, sorted bytewise) and
  `@LIST` files make one `train` run; a dataset may also be `mnist`, `mnist:train` or `mnist:test`.
  An empty or `nan` cell is missing.
- **Normalisation is fitted where you say** (`--normalize-from FILE`; `--normalize-groups` per value
  or channel); a fit on fewer than 1,000 rows is reported, as a first shard may be tiny.
- **Windows:** `--window-scale minmax:LO,HI`, `--scale-only COLS`, `--scale-targets M,M,...` (mode
  per target), `--window-rows COL` (remotely `data-windows-2`), each window cut lazily from one copy
  of the series. `--val-window-rows COL` names the `--val-file`'s window-end column (default
  `--window-rows`'s), so one file holds both splits; it needs `--val-file` and `--window` (remotely
  `window.val_rows`, `val-window-rows`).
- **Several validation files:** `--val-file` repeats up to 16 times; the files, read alike, are
  joined (remotely separate datasets in the job's `validations`, joined by the server; needs
  `train-validations`).
- **A curriculum in one call:** `--shuffle-files-from N` keeps the listed file order before epoch N,
  then shuffles (`train-curriculum`); the run's line names the ordered epochs.
- **`pack`** writes `.nmzd`; `--f64-columns SPEC|auto|digits` stores columns as float64 (version 2,
  else 1) so prices stay exact: SPEC as for `--inputs`; `auto` every column float32 cannot hold
  exactly, keeping the CSV's numbers; `digits` (looser opt-in) columns written with over 7
  significant digits. The output names them (JSON `f64_columns`, `version`; `--verbose` why).
  Windows scale from the exact values (remotely `nmzd-f64`; a version-2 upload to a server without
  it stops before sending, naming the build and `need_cap`).
- **A text model reads a CSV as rows** (`train`, `test`): columns `input` and `output` (`--inputs
  NAME --targets NAME`), each row a sequence from position 0, only the output counted, cut to the
  context, uploaded as a csv dataset; plain text is a sequence per line. Validation rows are random,
  so `train` reports both counts.
- **Every row, full precision:** `predict --data FILE [--out FILE]` and `test --out FILE` write a
  line per row (9 digits) under a header of column names, `--out P.nmzd` float32 (remotely
  `jobs.predict`, `jobs.output`). `predict --data --inputs ...` without `--targets` reads inputs
  only; `test` needs targets. `show sample N --data FILE.nmzd` needs no model (the CSV's last-column
  rule).

## Models

- **A text model is written layer by layer:** `new text 320 64:embed 64 64 96:out` prints `text 320
  -> embed 64 -> block 64 -> block 64 -> out 96   (126,816 parameters)` (`nmz_net_text_line`, or the
  server's `line`). Every layer is `NUMBER:type:option=value`
  (`8:conv:k=3`, `8:pool:k=2`, `64:bn`, `64:dropout:rate=0.1`, `res( 16:relu 16 )`, `64:embed`); older forms
  (`conv:8:3`, `pool:2`, `embed:64 pos:learned:1024 block:heads=4 ln vocab:tied`, ...) are refused
  with the whole command in the current form, and a kept width that differs from the one reaching
  the layer is refused naming the layer that set it. `--vocab ascii` (default, no file) or
  `--vocab FILE` (its characters; remotely a dataset name, uploaded first); no `--data`; `--length`,
  `--temperature`, `--end` store how it generates.
- **`--loss bce` after a sigmoid is refused** (`new ... 1:sigmoid --loss bce`), hinting a linear
  output. `new --overwrite` replaces a server model.
- **`new --explain` gives every defaulted choice with the library's one-line reason** (quick and
  advanced use are one command): the LSTM forget-gate bias as the resulting σ(F), a flatten inserted
  before a dense layer after conv/pool, every part of `res( ... )` and the inits used inside it, each
  forecasting head on a line (outputs, weight, formula, target columns the data needs), a text
  model's seed (`[random]` when none was given), and the device.
- **Presets are files the user owns, not code:** `NAME.preset` in `presets/` beside client.conf (so
  tests stay isolated): `new`'s arguments one per line, `#` lines comments (the first is the summary
  `preset list` shows; the others give the reason for each choice, since `--explain` gives the
  general one). The six shipped presets (`presets/` in this repository) are built into the program
  at build time and copied into the folder the first time a preset is needed. A marker file records
  the SHA-256 of each shipped preset as last written there: a copy that still hashes to it was not
  edited, so it is updated when a newer program ships another version (one line says so); an
  edited copy is kept, and `preset show`, `preset list` and `new --preset` say in one line that
  another version ships; a preset the user deleted stays deleted (it has a record but no file).
  `preset restore [NAME]` writes them (or one) again, replacing files of the same names. `new --preset NAME [more]` puts the preset's arguments first and the
  command's options after them; a value that follows no option (a layer) is refused, since the
  preset brings the input and the layers. Remote `new` sends the expanded arguments: a server has
  no presets. Every preset writes a number on every layer, the output's matching its data's
  vocabulary.
- **`import FILE|DIR` names no architecture:** the library detects the format (safetensors, GGUF,
  PyTorch `.bin`, ONNX) and reads the architecture from the files. The help lists formats and GGUF
  types, refuses Keras and other quantised types with the reason, and notes a `.bin` runs no code. A
  quantised GGUF always prints "Weights dequantised to float32 from Q8_0, Q6_K, Q5_0, Q4_K." (JSON
  `dequantised`, `format`). `--verbose` shows the structure from the tensors (never a model's name)
  and the digit rule's source. GPT-2's files import byte-identical to earlier versions.
- **The digit rule** shows on `show`'s line when not the default ("digits one by one"); `new text
  --bpe N` keeps the default until a model needs another.

## Training output

- **Ctrl-C stops a local run after its batch** (`cmd_train.c`): the handler sets a flag that
  `on_batch` and `on_epoch` return, so the library stops after the batch running (on the GPU, with
  its queued steps, after the step already queued behind it; the count comes from the net's step
  counter). The run then ends with the model as it is: "Stopped (Ctrl-C) after batch B of N in
  epoch E" and, in one command, saved to `-o FILE` (exit 0); the shell keeps it in the session. The
  handler puts the default back as it fires (`signal(sig, SIG_DFL)`; POSIX's `sigaction` would keep it,
  Windows resets it itself), so a second Ctrl-C ends the program at once, without
  saving; the default is back after the run too. Tested by `tests/ctrl_c_windows.ps1` (a console's
  Ctrl-C, one and two) and `cli_smoke.sh` (SIGINT, on Linux and macOS).
- **One summary head** (`cli_print_train_head`): "Early stop" only when patience ended the run
  before `--epochs` (`early_stopped`; for an older server, an early end); "Finished N epoch(s) (the
  epoch limit): kept the weights of epoch B" when an earlier epoch was kept, the verbose final line
  "... on the training set" then adding "(re-evaluated with the kept weights)". A run of one epoch
  (2.3.0, the library's or the server's `measured_in_training`) measures as it trains: the line says
  "loss X (during training)", the verbose one "on the training set, measured as it trained".
- **The verbose header** shows only the active optimizer's settings and notes that epoch lines
  re-evaluate the whole set after the epoch's updates while the live bar shows the last batch's
  loss; each epoch line labels its accuracy `train` or `val`, so the two are not confused.
- **bce:** accuracy is right decisions over every output (the mean of the outputs' accuracies), in
  history and summary, then per output on the training set (`accuracy per output (p >= 0.5, training
  set): 1 76.0% 2 82.2%`, JSON `output_accuracy`) and the kept epoch's on the validation set
  (`val_output_accuracy`, also per history entry) and AUC (`AUC per output (validation): 1 0.93 2 0.71`,
  JSON `output_auc`, `val_auc` per history entry), locally and from job events; `test` prints each
  output's accuracy too (a server's `models.test` `output_accuracy`), and no confusion matrix.
- **Class labels by name:** a CSV numbers its labels as they first appear in it; every file is matched
  to the model's classes by name (`nmz_dataset_match_classes`, in the loaders here and in the server's
  `work_data_ex`). The training files give a new model its classes (a model with fewer names than
  outputs takes the next label as its next class); anywhere else an unknown label is an error naming it.
- **Collapse warnings:** `train` checks after epoch 1 and every tenth of the run on one batch of the
  first rows: dead relu units (at least 2, and half), the same output for every sample (from epoch
  2), a pre-activation above 1000. Each is one stderr line per run with the remedy; a server job's
  warnings print once in the same words (`cli_warn_collapse`), and `jobs show --json` has
  `warnings`.
- `--checkpoint-every N` and `--as LABEL` are server options, refused locally with `save FILE`.
- **Accumulation and samples** (here and on a server): `--accumulate N` makes an update the mean
  gradient of N mini-batches (the result line: `batch B x N = M an update`); `--sample TEXT
  [--sample-length N]` (text models, default 200 characters) prints the model's continuation of
  TEXT after each epoch, with seed 1 so the texts differ only by what was learned. `test --batch N`
  evaluates in passes of N rows (the same loss as one pass).

## Trace, step and the views

- **`trace` runs in evaluation mode and changes nothing; `step` is a real training step** (dropout,
  clipping, the update), for every model type.
- **Tables print formulas with the numbers** (`z_j = Σ_i x_i·W_ij + b_j`) and write Δ (an update)
  apart from δ (a backpropagated error); a weight update is a line per matrix (count, mean |Δ|, max
  |Δ| and where) and the 8 largest |Δ| (`--full`: every weight, in index order).
- **Feature maps** show one output position per spatial layer, by default where channel 1's output
  is largest (a centred default showed blank background), the same in the backward pass; `--at
  F,Y,X` (1-based) overrides. The RNN trace shows one hidden unit in full arithmetic (by default the
  one that changes most) and a heatmap of all.
- **`step` is one line**, being repeated often: `step 173 done in 0.00 s, loss 0.001067 ->
  0.001042`, the second loss from an evaluation-mode pass on the same input; the update's L2 norm
  and largest change are JSON `update_norm`, `update_max`; the trace is `--verbose`/`--full` or
  `--out`. A sequence model's extra pass (only the last position's loss) isolates the gradient
  travelling through time, so its per-step factor (vanishing < 1 < exploding) reads directly; it
  runs only for a printed trace, as a view (`nmz_net_backward_view`): a step is one forward,
  backward and update.
- **A trace file** is one JSON object: `model`, `input` (or the text), `target`, then the events by
  phase (`forward`, `loss`, `backward`, `update`), only applicable fields; `--no-weights` drops each
  layer's parameters (`W`, `b`, ...) and gradients, keeping each update's `delta`.
- **A heads loss is traced per head on raw outputs:** bce as `max(z,0) − z·t + log(1 + e^−|z|)`, p =
  σ(z), gradient σ(z) − t; mse, huber, ce and gauss likewise; heads come from the loss event.
- **Text traces:** `trace --text TEXT [--layer N]` unrolls a recurrent layer with every gate; `trace
  --text T [--pos P] [--layer N] [--head H]` shows attention at one position (default the last, and
  the head with the largest single weight there): q, every k, raw scores, mask, the weights as bars
  labelled with characters, the three largest q·k terms for the winner, the weighted sum and its
  three largest contributions. The residual-stream table gives the vector's length before and after
  each block and what attention and the feed-forward net added; the gradient-path view measures
  |∂L/∂x_t| at the embedding output with the last-position pass, as for recurrent models.
- **Views over a text:** `show gates` summarises the gates with the state carried (256-character
  chunks of one stream, one forward pass), its half-life ln 0.5 / ln f̄ an intuition, not a
  measurement; `show attention` gives a heatmap and the head patterns; without a text both use a
  2000-character excerpt of the model's stored training file, and CRLF reads as LF. `show params`
  lists parameters per component. `compare A.nmz B.nmz ...` (any number of models, Transformers
  included) encodes one text with each model's vocabulary and normalisation and shows a table,
  log-scale sparklines and a summary (per-step factor over all steps and from 16 back, what is left
  after 10 and after all steps, steps until below 1 %).
- **Arabic in a terminal** prints in logical order as UTF-8, shaping and direction left to the
  terminal; one character per column shows isolated forms, which is what a character model sees. On
  heatmap axes each Arabic letter is followed by ZWNJ and LRM, each line starts with LRM and
  combining marks get a dotted circle, all zero-width, so columns stay aligned with or without bidi
  support (which would reverse, join and scramble the axis). `--ascii` prints `.` for non-ASCII and
  `_`/`~` for space/newline; row labels keep their positions.
- **`show weights`** prints 12 columns per row; `--full` all, in blocks of 12; `--out FILE.csv`
  writes `layer,tensor,shape,index,value` with `%.9g`.

## Importance

- **Permutation importance with intervals,** as weight norms mislead across input scales (the
  program says so); remotely `jobs.importance`, bit for bit the same.
- **Verdicts state what holds.** With 2+ repeats: interval above 0, no label; reaching 0, "no
  measurable effect (the interval reaches 0)"; wholly below 0, "below zero (shuffling it lowered the
  loss: the whole interval is under 0)". With one repeat: 0 is "no effect (one repeat: shuffling did
  not change the loss)", negative "lowered the loss in its one repeat", positive no label; a
  non-number "not measured". Short form in the table, reasons in the footer. JSON `verdict`
  (`raises_loss`, `no_effect`, `below_zero`, `unchanged`, `raised_once`, `lowered_once`,
  `not_a_number`); `no_effect` is true only for `no_effect` and `unchanged`.
- **Groups:** `--groups @FILE` (`NAME=COLUMNS` per line, sent joined by `;`); groups may overlap,
  each permuted separately; an empty one is an error. Seeds are printed (JSON `seeds`, each group's
  `repeats`). Several targets add a per-target table with 95% half-widths (`targets_ci95`). On an
  older server a note says inputs belong to one group and `--seed` drives one generator for all
  (same ranking, no per-repeat seeds or shared draws, no per-target terms).
- **Long runs:** after the base pass, passes expected to take 2 s or more announce their duration;
  `--sample N` uses N random rows. Ctrl-C stops a local run between passes and ranks the finished
  repeats after "Stopped (Ctrl-C) after R of N" (`sigaction`, as `signal()` resets on delivery and a
  second Ctrl-C would kill the program); a cancelled job keeps its repeats for `jobs wait`. A pass
  costs about a predict, so it is not specially optimised.

## Text models and generation

- **`generate "TEXT"`** continues one text argument, or `--file FILE` (for newlines). The model
  stores length, temperature and end (`new ... --length --temperature --end`; `set length N`, `set
  temperature X`, `set end TEXT`, `none` or `""` removes; `show` prints them); `generate --length`,
  `--temperature`, `--end` override one run. No length is refused: `no output length: set length N,
  or generate ... --length N`. Temperature defaults to 0.7. The end is a text (`--end
  "<|endoftext|>"`), never printed.
- **Options:** `--top-p P`, `--repetition-penalty R`, `--stop TEXT` (up to 16; the first ends the
  output; never printed), `--continuation` (new text only), `--context N`, `--no-cache`; `--count N`
  collects N distinct items, asking the library for exactly the missing number each round, and
  `--new-only` skips items in the training data.
- **Escapes:** only `\n` and `\\`, decoded once in `run_command` for generate's text, `--text`,
  `--stop`, `--say`, `--end`, so local and remote see the same text (`\\n` is backslash, n); `\t` or
  `\x41` would alter Windows paths (`C:\temp`). `generate --escape` prints one line with `\n` and
  `\\`, so a reply feeds the next `generate` as is.
- **Streaming:** text prints as generated (`on_text`, flushed per piece), the prime with the first
  piece, so an unreadable prime gives only the error. Remotely `models.generate_stream`
  (`generate-stream`; items models use `models.generate`); sampling and stop options need
  `generate-2`, stored settings (`generate`, `set length|temperature|end`) `generate-settings`, else
  an error naming the build, since an older server would ignore them. The last line says whether the
  model "was in the server's memory" or "was read from its file in N s" (a slow first answer is the
  file), also as a timing line.
- **The shell's generation session** (`st->gen`): a `generate` extending the previous text and
  output encodes only the new part; any other command or a new net drops it (they may touch its
  state; the cost is one full encoding). JSON `cached_tokens`; a timing line.
- **`chat` is generation in the model's own turn format, nothing more:** the format is data stored
  with the model (a user prefix and an agent prefix: `set chat-user`, `set chat-agent`, `new
  --chat-user/--chat-agent`), never built into the program, so any text model (characters or BPE,
  made here or imported) chats in the format it was trained on; without both prefixes chat refuses,
  naming the `set` command. Each turn is user prefix + line + newline + agent prefix; an answer is
  followed by a newline in the history unless it ends with one or the user prefix starts with one.
  Generation stops at the model's end text, at the next user prefix or with `stop_at_end`; the
  history is cut from the oldest turn, whole turns only, so it plus min(length, a third of the
  context) fits (characters or tokens; a recurrent model has no window). Turns are printed as the
  model reads them. It uses the model's stored settings; `--say TEXT` (repeatable) scripts a turn.
  The answer is printed as it is generated (spaces and newlines around it held back, as the
  history keeps it trimmed); a generation session keeps the cache between turns, here and on a
  server.

## Server commands

In local mode they say they need a server.

- **`show server`** for a user: version, uptime, role in the project, own storage and limits. For an
  admin or with `--full`: every limit (otherwise invisible), authentication, settings, caches,
  capabilities, builds ("build not reported: older than build ids"; "Older than this program (...):
  it lacks N capabilities it uses: ..." from a fixed list, ignoring configuration-dependent ones),
  datasets held by jobs and the per-job limit, and the `model_cache` line (models held and in use,
  MiB of the bound, idle release, hits, misses, or off: `model_cache_mb = 0`; `model-cache`).
- **Jobs:** `--detach` (train, test, predict --data, show importance) prints the id and returns
  once the server has started the job (JSON `"job"`, `"detached": true`): it polls `jobs.status` while
  the job prepares, and up to 5 s while it is queued with no reason given (about to start, or every
  worker busy); a named reason (a job ahead, paused, the GPU, a limit) or `held` returns at once with
  it. A job that fails while it prepares is printed then with its reason (exit 1, JSON `"error"`); `--queue-batch B` joins batch B; `--tag T` (repeatable) tags.
  `jobs list` (`--state S`, `--tag T`; paged) says what it counts ("N with state S in batch B");
  progress names its unit (mini-batches, rows, passes), keeping "batch" for queue batches; an
  unstarted job shows `-`, a preparing one its setup time. `jobs show ID` (`--json` with `history`;
  text with the checkpoint), `jobs cancel|retry|delete`, `jobs output ID [--out FILE]` (predict
  rows).
- **Following:** `jobs wait ID...` follows jobs on one connection to their end however long they
  queue (subscription and heartbeat), printing each outcome as its command would (`Job j7 (train of
  m on d): ` and the summary, a row count, a ranking); exit 0 only if all succeeded. On a terminal,
  first the job's progress line from `jobs.status` every second, the same for every job type (a
  train's epoch, loss, validation loss; a predict's rows; an importance's passes; a waiting job's
  reason; the job's own elapsed time, so the line is right however late the program comes): the
  subscription pushes only a training job's epochs. Then the subscription for the end. `jobs show ID
  --follow` is `jobs wait ID`. Ctrl-C detaches (`(detached: job j7 goes on on server
  ...; jobs wait j7 follows it again, ...)`, status 130): from before the first connection to the
  last job's end the wait is one detachable span (the client's detach_depth counts nested begins, so
  the step from the progress lines to the subscription, or from one job to the next, never leaves a
  gap where Ctrl-C would end the program without the message; round 5c). `jobs wait MODEL` (not `jN`) follows the
  model's plan: the stages of the batch of its oldest unfinished job, else its waiting jobs in turn,
  each polled every second into one line (`stage 6/87`, the job's line, its time left and the
  plan's: the stage's plus the stages after it at the mean time of those done, or the stage's own
  projected time), and a permanent line a stage as it ends (version, loss, val, time).
- **Durations** have one format (`duration.c`): `3.2s` below 10 s, `42s`, `1m 40s` ... `99m 59s`,
  `1h 40m 0s` ... `49h 59m 59s`, `2d 2h 0m 0s`; seconds rounded before the range is chosen.
- **The progress line** keeps the run's part done and the epoch as maxima, so a late status or a
  replayed event never moves it back; the phase keeps its own percentage (`training 45%`,
  `validating 30%`, `saving`), and the time left is the pace so far once 2% is done.
- **Held jobs:** a batch job beyond the queue's limits is `held`, with its `waiting` reason in `jobs
  list|show`; batch lines (`batch list|show`, `show progress-status`) add ", N held for room in the
  queue"; `--detach` says "is held on SERVER ... (for room in the queue ...)" (JSON `state`); a
  followed job prints "held ..." then "queued: it has its place in the queue now".
- **The queue:** `jobs queue` lists queued and held jobs by `order` (after the model's earlier jobs,
  within limits). `jobs pause|resume ID` and `jobs move ID --first | --before ID2` are one request
  each; a paused job's line says how to resume.
- **Batches:** `batch create LABEL [--jobs N]|list|show|cancel|delete`; with `--jobs N` the server
  refuses a batch it cannot hold whole, saying how many fit, so a sweep is never half submitted.
  `show progress-status`: a line per batch and job (id, state, done/total).
- **Plans:** with `train-plans` the server makes the plan in one request: `train A B C --stages` (a
  stage per file, no count limit), or data larger than the server's `split_mb`/`split_rows`, which
  the server cuts into parts (one file or a folder; `--no-split` and `--limit` send it whole). The
  summary prints the stages, their versions (`stage61 ... stage64` after a plan that ended at 60)
  and how each file was cut; the CLI then waits for the plan's jobs (`jobs wait`) unless
  `--detach`. The stages share one schedule (one warmup, one decay). An older server gets the old
  loop: a job per file, each queued behind the previous on the same model, followed in turn.
  `jobs cancel` cancels a waiting stage. `status [MODEL]` lists the model's
  jobs oldest first (stage `k/n` of its plan, job, type, version `@stageK`, dataset, state, progress:
  `30%, 1m 10s left`, `done in 2m 0s`, `after j377` for the earlier job on its model the server
  names as `after`) from `jobs.list` (newest 1000). `jobs list` is one line a job; `jobs show` adds
  what it waits for, its error, batch and tags.
- **`generate`'s seed:** a new one each run (1..999999999, sent to a server too, whose own default
  is fixed); `--verbose` prints it, `--seed N` repeats the text. Training samples keep seed 1.
- **`models copy SRC DST`:** `models.copy` (capability `model-copy`), a model or `NAME@LABEL` as a
  new writable model; locally `nmz_file_copy` of the file (DST refused when it exists, unless
  `--overwrite`).
- **`models grow [NAME] --add N [--as NEW]`:** `models.grow` (capability `model-grow`); locally
  `nmz_net_grow` on the file (default `-m`), written in place or to NEW (refused when it exists; a
  session's model with unsaved changes refused). The new blocks go after the last: the layers below
  see what they saw, and the new ones start at the top where the output is read. The summary is
  `new`'s (`cli_print_net_summary`, `remote_print_summary`).
- **Window options** need `--window` (`cli_data_check`, from the loader and `selection_caps`).
- **Versions** (`model-versions`): `train --as LABEL` also keeps read-only `MODEL@LABEL`; `--stages`
  labels each stage (`stageN`, ... or `--label a,b,c`; one `--label` names the last), and an older server gets no labels rather than
  a refusal, so a plan still runs. `NAME@LABEL` serves test, predict, show, save, generate; train,
  step, set and reinit on it are refused with the command that changes the model.
- **Models:** `models list` names each model's job. `models delete NAME` removes it and every
  `NAME@LABEL`; `NAME@LABEL` one version; `--latest NAME` only the current model, which reverts to
  its newest version's weights (writable; with none left the model goes). Refused while a job uses
  the target. The line counts versions (`--verbose` names them); JSON `deleted`, `restored`. An
  older server deletes the name only; `--latest` needs `model-delete`. `models rename OLD NEW`
  (`model-rename`) sends `save: "server"`: a name is for a model of the store; the session's model
  follows (`OLD@LABEL` becomes `NEW@LABEL`); JSON `model`, `renamed`.
- **`new --name NAME`:** on a server it sends `save: "server"` (a named model is the store's, whatever
  the profile's `save`; without a name the profile decides); locally it writes `NAME.nmz` at once
  (a name is the model's, so it exists from the start, as on a server) and the session's file is that
  one; a taken name (a model, or the file) is refused unless `--overwrite`.
- **Training settings are words, like the generation settings:** `set NAME VALUE` (lr, batch,
  shuffle on|off, loss SPEC, ...) changes what the model stores and `train --NAME VALUE` one run, so
  the two cannot be confused; the names, values and checks are the library's
  (`nmz_net_set_train_setting`), shared with the server, and `show`, `preset show` and the JSON list
  them the same way (the main six on one line, `--full` all). A refused value changes nothing.
- **Model operations:** `step` sends `models.step` with `trace`'s sample and training options as
  `args` (events only with `--verbose`, `--full`, `--out`) and updates the current version in place,
  as a version per step would make `models list` a log. `set` sends the training settings by name
  (`settings`, capability `training-settings`), `normalize` and the generation settings to
  `models.set`, in place; `set device` stays the session's and is
  refused alongside a model setting, so neither is dropped silently. `reinit SEED` is
  `models.reinit` (new version), `gradcheck` `models.gradcheck`; `compare A B ...` takes each
  model's structure and last-position pass (`models.trace`, `last_only`) and computes the gradient's
  survival locally, matching a local compare.
- **Datasets:** `datasets upload FILE...` (globs, @LIST) uploads as job data does (see Transfers),
  printing each name (JSON `datasets: [{file, name}]`); a CSV goes with the images it names (as an image model's
  train sends it) with `--images`, or with `-m` naming a model that reads images; any data argument may be such a name (a spec
  that is no local file is looked up with `datasets.describe`; a local file wins). `datasets
  list|delete`. `datasets derive NEW --from OLD --columns-file FILE` (or `--targets-file`) sends a
  CSV with a header; NEW is OLD with those columns replacing same-named ones or appended, OLD
  unchanged (JSON `dataset`, `from`, `rows`, `added`, `replaced`).
- **Storage:** `show storage` gives the total against the quota and a line of models, datasets and
  jobs (`--detail` or `--full`: every item, largest first). `user quota NAME MB|unlimited|inherit`
  sets the user's `quota_mb`; without a value it shows their storage. Users mode also has `user`,
  `grant`, `revoke`, `project`, `token`, `retention`, `settings`.

## Packages

- **Two packages per system (since 2.2.0):** a small CPU package (`neuromz-VERSION-linux-x64.tar.gz`,
  `neuromz-VERSION-windows-x64.zip`: the programs, docs, examples, configurations) and a full one
  (`...-cuda.tar.gz`, `...-cuda.zip`: the same, with the CUDA module, cuBLAS and NVIDIA's EULA, about
  425 MiB, mostly cuBLAS). Both have `neuromz` and `neuromz-server`, the same programs. 2.1.0 had the
  full one only, so that nobody chose before knowing the machine; most machines have no NVIDIA GPU and
  paid for cuBLAS. On a machine with NVIDIA's driver (its library present, not loaded) the CPU package
  says so and names the -cuda package (`auto`'s note, `show device`); without a GPU the -cuda package's
  module `init` fails and the Devices fallback applies.
- **Rebuildable from the repository:** `dist/package-linux.sh` builds the program and server once
  (Release, OpenMP, the server at CI's pin, both library pins one commit; CUDA required,
  `NMZ_PKG_NO_CUDA=1` for local tests only: the CPU package alone) into
  `neuromz-VERSION-linux-x64.tar.gz`, `neuromz-VERSION-linux-x64-cuda.tar.gz` and `SHA256SUMS`; `packages.yml` runs it on `pre-release`, tags and by hand (artifacts kept 90 days).
  `dist/package-windows.sh BUILD OUT` (Git Bash, checkouts side by side, `CUDA_PATH`, Visual
  Studio's redistributable DLLs) refuses a package importing DLLs other than Windows' and its own,
  or whose programs import CUDA.
- **Linux needs glibc 2.35+** (Ubuntu 22.04+, Debian 12+): the build runs on Ubuntu 22.04 and a
  program needs its build's glibc or newer; INSTALL.md says so.
- **Nothing to install:** GCC's `libgomp.so.1`, absent from base images, ships in `lib/` (allowed by
  the GCC Runtime Library Exception), found through a RUNPATH of exactly `$ORIGIN/lib`, as CMake's
  build RUNPATH ends with an empty entry, read as the current folder (the script refuses any other).
  A symlink to a program works; a copy of the program alone does not.
- **GPU parts (the -cuda package):** `libneuromz_cuda.so` beside the programs (where the loader looks first), with
  `libcublas.so.13` and `libcublasLt.so.13` (the module loads cuBLAS from its folder; cuBLAS finds
  cuBLASLt by its own `$ORIGIN` RUNPATH) and `LICENSE-NVIDIA-CUDA.txt`; one module serves both
  programs (the server is built without CUDA); machine code for 7.5 (Turing) to 12.0, PTX of the
  newest.
- **Contents:** programs, `lib/`, `docs/` (QUICKSTART, USING-NEUROMZ, SERVER, TRACE, the library's
  BENCHMARKS), `examples/` (data only), `scripts/` (`get_mnist`, `get_cifar10`, `get_text`: sh, and
  ps1 on Windows; "MNIST not found" names them), `config/` (server.conf and client.conf examples, a
  systemd unit for `/opt/neuromz`), README, CHANGELOG, LICENSE, INSTALL (`dist/INSTALL-LINUX.md`,
  `-WINDOWS.md`) and THIRD-PARTY-NOTICES (`dist/THIRD-PARTY-NOTICES.md`, `-WINDOWS.md`: zstd, the
  GCC runtime, the Unicode Character Database 15.1.0 behind the tokenizer's tables under Unicode
  License v3, cuBLAS and the CUDA runtime under NVIDIA's EULA).

## Testing

- **No test can reach a real server,** as a user's default profile may be one. Every script that
  runs `neuromz` (smoke test, golden probe, benchmarks, package tests) sources `tests/isolate.sh`:
  `nmz_isolate DIR PROGRAM` points `NEUROMZ_CLIENT_CONFIG` at `DIR/no-client.conf` and wraps the
  program in a guard (POSIX `sh`, `awk`) that runs it only if that file is inside DIR, every host
  (and `--host`) is this machine (127.0.0.1, localhost, ::1) and every port a test server's
  (`NMZ_TEST_PORTS`). Port 6769 is always refused, also as a profile's default: it is a real
  server's (one on 0.0.0.0 answers on 127.0.0.1 too), and test servers use ephemeral ports (`--port
  0`). A refusal marks DIR and stops the script with status 2; the smoke test stops with 1 before
  remote checks if its server wrote no port.
- **The guard is tested both ways:** `tests/isolation_test.sh` (ctest `isolation`) switches the
  mistakes on (`NMZ_SMOKE_SELFTEST`, `NMZ_PROBE_SELFTEST`) around a fake program that only leaves a
  mark, proving nothing is refused late and the program never starts when it must not.
- **The golden probe** (`tests/golden_probe.sh NEUROMZ OUTDIR [reference|fast]`) runs fixed seeded
  trainings, inferences and traces on the CPU, locally, and writes every output (timings removed)
  with its SHA-256 to `OUTDIR/SUMS`: two builds compute the same when their SUMS match (same OUTDIR
  path). It defaults to the reference kernels, which must stay bit-identical.
- **The smoke test** (`tests/cli_smoke.sh`) checks remote results equal local ones byte for byte and
  the file-permission rules, under umask 077 since its configs hold tokens; `NEUROMZ_GPT2=gpt2.nmz`
  adds greedy GPT-2 continuations against PyTorch's (`tests/gpt2_greedy.tsv`).
  `tests/json_contract_test.sh` checks every command prints exactly one JSON object;
  `tests/line_edit_test.py` drives the editor on a pseudo-terminal (not on Windows); the library
  tests the GPU fallback with a fake module.
- **Devices in every build:** without a usable GPU the smoke test checks the fallback and the clean
  failure of `--device cuda`; with one it trains on the GPU, loads the file on the CPU, runs
  gradient checks and traces on the GPU and exhausts a small memory cap; in a CUDA build with a GPU
  the whole script runs there.
- **Package tests** (`dist/test-package.sh PKGDIR`, POSIX sh) run in clean `ubuntu:22.04` and
  `debian:12` containers without GPU: libraries resolve with the package's `libgomp`, the module
  loads and reports no driver, `--device cuda` fails cleanly, RUNPATH and server version are right,
  and QUICKSTART's commands (at least 8, from the package's guide) print its lines with timings and
  build ids normalised. `dist/check-linux-package.sh` refuses a CUDA import, wrong module symbols or
  exports, a glibc symbol above 2.35, a wrong GPU code list or missing documents.
  `dist/test-package-windows.sh ZIP DIR` runs QUICKSTART with the GPU hidden
  (`dist/quickstart_check.py`), the package's server (`dist/srvdev-windows.sh`) and models on CPU
  and GPU, failing on any check.
- **Every check runs both ways,** passing on a correct build and failing on a broken one: the
  packaging checks also run on broken packages and fake tool outputs
  (`tests/package_checks_test.sh`, `tests/linux_package_checks_test.sh`,
  `tests/quickstart_check_test.sh`), and pipelines use `pipefail`, else a pipe returns its last
  command's status.
