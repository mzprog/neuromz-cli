# neuromz-cli — design

Why the `neuromz` program is built the way it is. Its decisions so far are
numbered with the library's, in
[neuromz/docs/DESIGN.md](https://github.com/mzprog/neuromz/blob/2.0.0-dev/docs/DESIGN.md):
§8 describes the program, and among the decisions 111–126 cover its first
public form and the split into repositories, 154–157 devices, 161–168 the
remote mode (over the NeuroMZ protocol since 166, whose records call it
"protocol 2"; it is protocol 1). The protocol's are in
[neuromz-protocol/docs/DESIGN.md](https://github.com/mzprog/neuromz-protocol/blob/1.0.0-dev/docs/DESIGN.md),
the server's in
[neuromz-server/docs/DESIGN.md](https://github.com/mzprog/neuromz-server/blob/2.0.0-dev/docs/DESIGN.md).
Decisions here are numbered C1, C2, …; C1–C4, C6 and C8 are shared by
every NeuroMZ repository; C9–C11 are users, projects and the server's own
commands.

## Versions, branches, pins and platforms

The owner's decisions of 2026-11-28, in the same words in the DESIGN.md of
every NeuroMZ repository (neuromz, neuromz-cli, neuromz-protocol,
neuromz-server).

C1. **No releases and no version tags until the owner says the project is
    ready.** NeuroMZ is in active development. The version tags and GitHub
    releases published before 2026-11-28 (library 2.0.0 to 2.2.0, program
    2.0.0 to 2.3.0, protocol 1.0.0 and 2.0.0, server 0.1.0 and 0.2.0) were
    development snapshots and are withdrawn; where older decisions and
    changelog entries name those numbers, they name the snapshots. The
    NeuroMZ 1 code keeps its tags (`v1-legacy`, and `v1.0` in the library).
    No tag and no release is made in any repository until the owner says the
    project is ready.

C2. **Versions move in lockstep by MAJOR; neuromz-protocol versions the
    protocol.** neuromz, neuromz-cli and neuromz-server share the same MAJOR
    version: their first release will be 2.0.0, and so will the first
    release of every repository created later, even one that never had a
    1.x. MINOR and PATCH are each repository's own: several repositories may
    move together while others stay on older numbers. Any 2.x repository
    works with any other 2.x repository: newer features are negotiated
    through the capabilities of the protocol's handshake, and a missing
    feature gives a clear error, never a crash. A breaking change, a new
    protocol among them, means 3.0.0 for all three. neuromz-protocol is the
    exception, because it versions the protocol itself: its first release
    will be 1.0.0, for protocol 1, and its MAJOR is the protocol's number in
    the handshake (1; the minor there stays 0), which changes only when the
    bytes on the wire change incompatibly. The HTTP stage of early
    development never counts as a protocol version. Until their first
    release the version strings are `2.0.0-dev`, and `1.0.0-dev` for
    neuromz-protocol: CMake's `project(VERSION)` holds numbers only, so it
    says 2.0.0 (1.0.0), and the full string is carried in a variable next to
    it and in a macro in the code. `neuromz --version` names the program,
    the library and the protocol, each with its build since C32 (the git
    short SHA, `-dirty` for a modified tree, and the build date):
    `neuromz-cli 2.0.0-dev (build 76af9b8 2026-12-01; library 2.0.0-dev,
    build 7f5ab9e 2026-12-01; protocol 1.0.0-dev, build 3293fdf
    2026-12-01)`; `neuromz-server --version` the same way.

C3. **Development happens on the `-dev` branches; `master` waits for the
    release; testing is local.** Every repository has a development branch
    named after its next release, created from `master` on 2026-11-28:
    `2.0.0-dev`, and `1.0.0-dev` for neuromz-protocol. It is the default
    branch on GitHub, and all development continues there. `master` stays
    where it was and is updated only at release time (until then the
    program's and the server's `master` pin the withdrawn tags, so they no
    longer build from a fresh clone). All testing is local: Windows with
    MSVC (plain, OpenMP, CUDA), and GCC, Clang and the sanitizers on Linux
    through `linux-check.sh`, which builds the four repositories side by
    side. The CI files stay in the repositories for the public badge; a
    change is done when the local checks pass, not when CI does. Nothing
    reaches GitHub (pushes, branches, tags, releases, settings) without the
    owner's approval.

C4. **The repositories pin each other by full commit SHA.** Every
    FetchContent declaration between the repositories (the program and the
    server fetch the library and the protocol) and every ref that CI checks
    out by default (the program's and the protocol's CI build the server)
    names the full 40-digit SHA of a commit on the dependency's development
    branch, never a tag or a branch, so a build is reproducible. The
    local-path options (`-DNMZ_LOCAL_PATH`, `-DNMZP_LOCAL_PATH`) and the
    manual CI inputs (`protocol_ref`, `server_ref`) stay, for working on
    several repositories at once or trying another commit; one job of the
    program's CI also builds against the library's `2.0.0-dev` as it is, to
    show breakage before a pin moves. **When a dependency changes, the
    pinned SHAs in the dependent repositories are updated in the same piece
    of work**, and the dependents are built and tested against those commits
    (through the local-path options while the commits are not on GitHub yet)
    before the work is done. A pin is a commit on the development branch,
    not necessarily the newest: a commit that changes only a dependency's CI
    or documentation needs no new pins, which also ends the one cycle (the
    protocol's CI builds the server, which pins the protocol).

C6. **Platform code stays in the portability layers; nothing depends on
    Python.** Code that differs between operating systems lives only in each
    repository's portability layer: the library's `src/platform/platform.c` (file
    names, the process-wide lock, loading shared libraries such as cuBLAS),
    the program's `src/platform.c`, the protocol's `src/sock.c` (sockets,
    randomness, sleeping, clocks) and the server's `src/plat.c` (with
    `src/service.c` for the Windows service); the tests keep theirs in one
    helper each. Everything else is plain C11 on top of these layers, with
    no `#if` on the operating system: the only other conditionals are
    compiler attributes (`__attribute__((format))`), the feature macros a
    layer needs for strict C11, and device backends such as CUDA behind the
    library's table of ops. A new platform need is added to the layer, not
    to the code that uses it. No repository needs Python to build, test or
    run: Python is used only in the local experiments, inside their own
    virtual environment.

C8. **Before any push, `linux-check.sh` passes on Linux.** Nothing is
    pushed to any NeuroMZ repository until `scripts/linux-check.sh` (in the
    library's repository; it builds the four repositories side by side)
    has passed on Linux at the commits to be pushed: GCC and Clang, each in
    Release and with ASan + UBSan, warnings as errors in every repository
    (the library and the protocol included, which are lenient only as
    another project's dependency), and every suite — the protocol's unit
    tests, vectors and fuzzer, the library's tests plain and with OpenMP,
    the server's unit, integration and conformance tests, and the
    program's smoke test with its remote section against the server just
    built. The server and the program are built on the local checkouts,
    so a pin only ever moves to commits that passed with their dependents.
    A GPU test that skips without a GPU is not a failure; the Windows
    checks (MSVC plain, OpenMP and CUDA) are still run as the decision on
    local testing says. The script never reads the user's `client.conf`,
    so no check can reach a real server.

For the program itself:

C5. **With an installed library, the program checks features, not
    versions.** `-DNMZ_USE_INSTALLED=ON` accepts any 2.x library
    (`find_package(neuromz 2.0)`), as C2 says any 2.x works with any 2.x;
    `src/cli.h` stops the build with a message naming what is missing when
    the library lacks a feature the program uses (`NMZ_HAVE_BACKENDS`,
    `NMZ_HAVE_THREADS`, `NMZ_HAVE_MODEL_WORDS`), instead of compile errors
    deep in the code. Against a server, the remote mode passes on the
    server's errors as they come (`unknown_operation`, `invalid_argument`,
    …): a feature the server lacks is a clear error, never a crash.

C7. **`chat` is generation in a dialogue format, nothing more.** A chat
    model here is a text model with a BPE tokenizer fine-tuned on
    dialogues written as `User: …` / `Assistant: …` lines, conversations
    separated by `<|endoftext|>` (the experiments' OASST1 format). `chat`
    writes the history in that format, ends the prompt with `Assistant:`,
    and generates with the library's stop text `"\nUser:"` and
    `stop_at_end`, so an answer ends where the model starts the next turn
    or the conversation. The history is cut from the oldest turn, whole
    turns only, so that the prompt plus room for the answer
    (min(--length, a third of the context)) fits the context window: the
    model never sees half a turn. There is no system prompt and no special
    chat tokens, because a model fine-tuned here has none; a model trained
    on another format can still be used with `generate --stop`. `chat` and
    `import-gpt2` are local only. (Updated 2026-12-01: generation streams
    from a server since P78/C37, and a remote `generate` uses it, but a
    remote `chat` is not written: a server keeps no conversation cache, so
    every turn would encode the whole history again, while the local shell
    keeps GPT-2's attention cache between turns. `import-gpt2` reads a
    checkpoint directory here and the protocol has no import operation:
    import here, then `load FILE` uploads the model.)

For users, projects and the server's own commands (2026-11-29; server
decisions S28–S35, protocol decisions P48–P54):

C9. **A password is never written down by the program.** A profile says
    `user = NAME`; the password comes, in that order, from
    `password_command` (the first line a command prints: a password
    manager such as `pass show neuromz/alice` or `secret-tool lookup ...`),
    the variable `password_env` names (`NEUROMZ_PASSWORD` by default), or a
    prompt without echo on the terminal. A `password =` key is refused with
    the reason. The trade-offs, as the guide states them: the command keeps
    it in the manager (best); the variable keeps it out of files but in the
    process's environment, readable by the same user and in shell history
    if typed inline (fine for CI secrets); the prompt is safe but needs a
    person. The password stays in the program's memory for the session (to
    reconnect) and PBKDF2 runs once per session, not per request. New
    passwords (`user create`, `user passwd`) are asked twice, or read from
    one line of standard input with `--password-stdin`; the program sends
    their verifier, never them, and draws API tokens itself, sending only
    their hash (`token create`).

C10. **The project is chosen, in order: `--project`, `NEUROMZ_PROJECT`,
    `project use`, the profile's `project =`, the server's default for the
    user.** `project use NAME` remembers the project per profile in
    `client.state` beside `client.conf` (the configuration file is the
    user's, and stays untouched); `project use -` forgets it. Each request
    on models, datasets and jobs carries the project, so a one-shot command
    and the shell act alike.

C11. **The server's own commands, each naming the server, the user and the
    project.** `show server` (the limits, the authentication, the
    settings in force and the capabilities: the field report's invisible
    limits), `show progress-status` (one line per batch and job: id,
    state, done/total), `jobs list|show|cancel|retry` (read page after page
    through the protocol's paging), `datasets list|delete`, `models
    list|delete`, `new --overwrite`, and for users mode `user`, `grant`,
    `revoke`, `project`, `token`, and `quota`, `retention`, `settings`. In
    local mode they say that they need a server. Every message names
    where it acted — `server HOST:PORT (profile P), user U, project X` —
    as every remote message has named the server since 161; an error about
    a job names the job and how to ask about it, and a lost connection is
    reported as lost (the protocol's heartbeat), not as a slow server.

C12. **Data comes through tables when it can say more than the old split.**
    `--inputs`, `--targets`, `--window` and `.nmzd` files go through the
    library's tables (columns by name, windows cut from a series); every
    other call reads CSV as before, so local results are byte for byte
    what they were. `pack` writes `.nmzd` (`--out`: the program's `-o`
    saves a model). Several files, globs (the portability layer's
    `cli_glob`: POSIX `glob`, Windows `FindFirstFileW`, sorted bytewise on
    both) and `@LIST` files make one `train` run.

C13. **`--json`: one object per command, every command.** The command runs
    as always with its standard output and error captured (temporary
    files, `dup`/`_dup` in the portability layer); then one line of JSON
    holds `command`, `ok`, the command's own fields (train, test, predict,
    importance, pack, release: stable names, full precision), its
    `output` lines, its `messages` and `error`. Commands without fields
    still answer in JSON, so a script never parses text to learn that one
    failed; remote commands fill the same fields as local ones.

C14. **The normalisation is fitted where you say, and you are told where.**
    `--normalize-from FILE` fits it before the run; `--normalize-groups`
    chooses per value or per channel; a run that fitted it on fewer than
    1,000 rows says so (the field report's first shard was one symbol's
    few dozen rows).

C15. **Every row, in full precision, locally and as a server job.**
    `predict --data FILE [--out FILE]` and `test --out FILE` write a line
    per row with 9 significant digits (a float32 reads back the same); a
    header names the columns. Remotely they are `jobs.predict` and the
    rows are downloaded with `jobs.output`: the same numbers as local (the
    smoke test compares them byte for byte). Interactive output keeps 6
    digits, formatted by one function in both modes.

C16. **Importance is permutation importance, with intervals.** Weight norms
    alone mislead when inputs are not on one scale (the program says so);
    shuffling a group's columns measures what the model uses. The ranked
    table marks groups whose interval reaches 0 as "no measurable effect"
    (C31: and the other verdicts, each with a reason that holds).
    Remotely it is `jobs.importance`.

C17. **Remote calls on known files cost nothing on the client either.** A
    file's SHA-256 is kept with its size and modification time in
    `client.hashes` beside `client.state`: a 60 MB file is not read again
    (0.34 s). Every new kind of request first checks the server's
    capability, so an older server fails with a clear message instead of
    ignoring an argument; server messages name the user's own files, not
    the dataset names they became.

C18. **A piped shell prints results only.** The guide always said the
    prompt is shown only on a terminal; the echo of every script line
    (`> predict -.886 ...`, 2,000 numbers) doubled what a script read
    back. `--echo` brings it back for sessions that read like a log.

C19. **Where a call's time goes is measured, not guessed.** The changelog
    gave 0.10–0.15 s for a call on a known dataset; a Windows client
    measured 0.46–0.52 s, and nothing could split the difference.
    `NEUROMZ_TIMING=1` prints one line per step on stderr (the time since
    `main` and since the step before): the configuration, the connection
    (made at once to time it apart), every request's round trip by its
    operation, the hash cache's hit or miss, reading and hashing a file,
    uploads and downloads, the job's events, and locally the reading,
    parsing and training. An environment variable rather than an option:
    it reaches every command and script unchanged, and stdout (and
    `--json`'s object) stay as they are. Measuring it found a needless
    round trip: `-m NAME CMD` described the model for `-m` and again for
    the command; the first answer is kept for the command (one use, only
    in a one-shot call, only for the same model name). The figures are in
    the changelog; the server's own split is its `message=timing` line
    (S40).

### The remaining gaps of a study (2026-11-29, evening)

C20. **Jobs without waiting, batches from the program.** `--detach` on the
    commands that run as jobs (train, test, predict --data, show
    importance) submits the job, prints its id (`--json`: `"job"`,
    `"detached": true`) and returns; `--queue-batch B` puts it into batch B.
    Both are the program's options, taken out of the arguments before a
    command sees them: `--detach` used to reach the server as an unknown
    training option, and `--batch` is the mini-batch size (hence the
    longer name). Locally they are an error that says why (a command runs
    to its end here). `jobs wait ID...` follows each job on one connection
    and prints its outcome as the command that made it would (the training
    summary, a predict job's row count, an importance ranking); the exit
    status is 0 only when all succeeded. `jobs output ID [--out FILE]`
    fetches a predict job's rows; `jobs delete ID...` and `batch delete B`
    forget finished ones (the server's S42); `batch create|list|show|
    cancel`. `help jobs` and `help batch` describe the server's commands,
    which had no help.

C21. **Lists say what they count, in units that cannot be confused.** `jobs
    list --state S` printed "102 in all": the server's count was of the
    filtered jobs, but the header did not say so; it says "N with state S
    in batch B" now. Each job's progress names its unit — mini-batches,
    rows or passes (the server's P64) — and a batch's line says
    "mini-batches", so "batch" means the queue's batch only. A preparing
    job shows its setup time so far.

C22. **The provenance line, once.** "(computed on SERVER ...)" after every
    remote `predict` doubled a piped shell's output for 2,000 rows. It is
    printed once a session (the first prediction), never with `neuromz
    --quiet` (before the command; `train --quiet` keeps its meaning).
    `predict`'s `output:` line is one function for local and remote
    (`cli_print_outputs`).

C23. **Every parameter and many rows.** `show weights` printed 12 of 240
    columns while its help said "every parameter". `--full` prints every
    column in blocks of 12, `--csv FILE` writes `layer,tensor,shape,index,
    value` with `%.9g` (a float32 reads back exactly); the help says what
    each does. `predict --rows FILE|-` reads one sample per line; remotely
    the rows go in `models.predict` requests split by the server's
    `max_frame` and the answers' `max_frame_out` (P65): 700 rows of 4,000
    inputs went in 3 requests of at most 261 and printed what the local
    program prints, byte for byte.

C24. **The same summary everywhere; timing past `--json`; `--host` alone.**
    The training summary's first words are one function
    (`cli_print_train_head`) for local and remote runs: "Early stop" only
    when patience ended the run before `--epochs` (the library's
    `early_stopped`, the server's result; for an older server, a run that
    ended before its epochs), "Finished N epoch(s) (the epoch limit): kept
    the weights of epoch B" when it ran its epochs and kept an earlier one;
    the remote line also says "(re-evaluated with the kept weights)". With
    `--json`, stderr is captured into the object's `messages`, so the
    `NEUROMZ_TIMING` trace vanished there: it is written to the terminal's
    stderr past the capture (`cli_stderr_line`). `--host H` without
    `--profile` read the default profile anyway — its token went to
    another server, and errors named "(profile gpu)": it now takes only the
    command line's settings.

C25. **Uploads that survive a dropped link.** Against a server with
    `upload-resume` (P67) every upload is resumable: the program asks how
    many bytes the server holds (`datasets.upload_offset`) and sends the
    rest; when the connection is lost during the upload (the protocol
    library notices within 10 s that nothing can be sent, P66) it waits 2,
    5 and 10 s and resumes from the server's byte, and says that the same
    command later resumes too. An older server gets a whole upload, as
    before.

C26. **Importance for studies.** `--groups @FILE` (one `NAME=COLUMNS` per
    line; the program joins them with `;`, which every server takes);
    overlapping groups, each permuted on its own pass, and an error for an
    empty one (the library's decision 206); the seeds of the repeats
    printed and in `--json` (`seeds`, each group's `repeats`); with several
    targets a table of each target's term. Locally and remotely the numbers
    are the same, bit for bit (both read the same table and run the same
    library). Against an older server a note says that there an input
    belongs to one group.

C27. **Window options for a study's own rule** (the library's decision
    207): `--window-scale minmax:LO,HI`, `--scale-only COLS`,
    `--scale-targets M,M,...` (a mode per target) and `--window-rows COL`,
    the same locally and on a server with `data-windows-2`; an older server
    is told clearly that it cannot.

C28. **A curriculum in one call**: `--shuffle-files-from N` (the listed
    order before epoch N, then shuffled), locally and with
    `train-curriculum` remotely; the run's line says which epochs keep the
    order.

C29. **Data on the server without a job.** `datasets upload FILE...` sends
    files (globs, @LIST) by the same path as a job's data — the name from
    the file and its SHA-256, the hash cache, the skip when the server has
    it, resumed uploads — and prints each dataset's name (`--json`:
    `datasets: [{file, name}]`). Wherever a command takes a data file it
    also takes such a name: a spec that is no local file and is a valid name
    is looked up with `datasets.describe` (a local file of the same name
    wins). `help datasets`. With the server's model queue (S44, P71) a
    study submits its curriculum call and its shuffled call at once, into
    one batch.

C30. **The CPU kernels: fast by default, the reference on request.** The
    library's decision 208 gives two CPU paths. The program uses the fast
    one for everything that trains or predicts (`--cpu-kernels fast|
    reference`, or `cpu_kernels = ...` in client.conf, at the top or in a
    profile; the flag wins), and always the reference for `trace`, `step`,
    `gradcheck` and `compare`: those commands show the arithmetic, and it
    is the reference's. `show device` says which kernels run, with their
    instruction set and threads (and, remotely, the server's). The program
    is built with OpenMP when the compiler has it (`NMZ_OPENMP` ON):
    `OMP_NUM_THREADS` sets the threads; on a CPU with hyper-threads the
    physical cores are usually the fastest choice.

### A field report's fixes; the Windows check (2026-11-30)

C31. **Every importance verdict says what holds.** C16's rule called a
    group "no measurable effect (the interval reaches 0)" whenever the
    interval's lower end was at or below 0 — also when the whole interval
    lay below it (-0.00059 to -0.00026 in the field report), where
    shuffling the group measurably *lowered* the loss. The verdicts now,
    each with its reason: with an interval (2 or more repeats) above 0, no
    label (shuffling raises the loss); reaching 0, "no measurable effect
    (the interval reaches 0)"; wholly below 0, "below zero (shuffling it
    lowered the loss: the whole interval is under 0)". With one repeat
    there is no interval: an increase of exactly 0 is "no effect (one
    repeat: shuffling did not change the loss)", a negative one "lowered
    the loss in its one repeat", a positive one no label; a loss that is
    not a number is "not measured". The table shows the short form, the
    footer each verdict's groups with the reason. `--json` has `verdict`
    per group (`raises_loss`, `no_effect`, `below_zero`, `unchanged`,
    `raised_once`, `lowered_once`, `not_a_number`) and `no_effect` true for
    `no_effect` and `unchanged` only — a below-zero group was `no_effect:
    true` before. One function prints local and remote results, so both
    say the same. Tested by the smoke test: a model of y = x judged on rows
    where y = -x, locally and on the server.

C32. **A build id in every version line; an older server is named and
    what it lacks is listed.** `neuromz --version` prints the program's,
    the library's and the protocol library's builds ("SHA DATE": the git
    short SHA, `-dirty` for a modified tree, the build date; stamped at
    every build by `cmake/build_id.cmake`; `unknown` for a tree that is not
    the top of its own checkout). `show server` gives the
    server's and its library's build (PROTOCOL P73; "build not reported:
    older than build ids" for an older server) and, when the server lacks
    capabilities this program uses (a fixed list, leaving out the ones a
    server's configuration decides), "Older than this program (...): it
    lacks N capabilities it uses: ...". Every error and note about a
    missing capability names the server's build and lists everything it
    lacks. The importance note for an older server says exactly what
    `--seed` does there: it still decides the permutations (the same seed
    gives the same ranking), but as one generator for every group and
    repeat, so there is no seed per repeat and the groups are not compared
    on the same draws; and there are no per-target terms. The build is
    asked once (`server.capabilities`), only when a note needs it.

C33. **Held jobs are shown as such** (the server's S46, PROTOCOL P74). A
    batch's job past the queue's limits is `held`: `jobs list` and `jobs
    show` print the state and its `waiting` reason, batch lines (`batch
    list|show`, `show progress-status`) say ", N held for room in the
    queue", `--detach` says "is held on SERVER ... (for room in the queue
    ...)" (and `--json` `state`), and a followed job prints "held ..." and
    then "queued: it has its place in the queue now".

C34. **The GPU driver, like the CPU kernels** (the library's decision 210;
    the server's S48). `--gpu-driver native|cudnn` (before the command) or
    `gpu_driver = ...` in client.conf (top level or a profile; the flag
    wins), with `cudnn_path = DIR` naming cuDNN's directory. Locally it is
    process-wide (`nmz_gpu_driver_set`); remotely it goes with every request
    that computes and every job (`gpu_driver`, PROTOCOL P75) when the server
    has `gpu-driver` — an older server gets a note once, naming its build.
    `show device` prints the driver and whether cuDNN is installed (its
    version, or the reason: where it was looked for), and for a server its
    default driver, cuDNN and the convolution calls cuDNN computed there; in
    `--json` `gpu_driver`, `cudnn`, `server_gpu_driver`, `server_cudnn`.

C35. **`pack --f64-columns SPEC|auto`: prices kept exact** (the library's
    decision 215; PROTOCOL P76). A column spec (names, indices, ranges, as
    `--inputs`) or `auto` (every column float32 cannot hold exactly) is
    written as float64, in `.nmzd` version 2; without the option, or when
    `auto` finds no such column, the file is version 1 as before. The
    output names the float64 columns (`--json`: `f64_columns`, `version`).
    Windows from such a file are scaled from the exact values and equal the
    CSV's (locally and on a server with `nmzd-f64`). Uploading a version-2
    file to a server without `nmzd-f64` stops before sending it, naming the
    server's build and what it lacks (`need_cap`): the server would only
    say "version 2 (this library reads 1)" after the upload.

C36. **Dataset uploads compressed** (PROTOCOL P77, the server's S52).
    When the server announces `upload-zstd`, a dataset file is sent as
    one zstd frame (level `compress_level`, 9 by default, 1..19; window
    128 MiB), read and compressed as it is sent, with its SHA-256 in the
    request so the server checks what it decoded. A resumable upload asks
    the server's offset (in the file's bytes) and compresses the rest from
    there. `--no-compress` (before the command) or `compress = no` in
    client.conf (above every profile, or in one) sends files as they are;
    a server whose window limit refuses the stream gets the same file
    uncompressed, with a note. The upload line says what went over the
    wire ("N KiB sent zstd-compressed, P%"), and `--json` has
    `upload_bytes` and `upload_wire_bytes` (for `datasets upload`, in each
    file's object, with `ok`; a file the server has already is not sent
    and has neither). Model uploads stay plain (an
    `.nmz` is float32 weights: little to gain). Also: `--host` without
    `--profile` now reads client.conf's keys above every profile
    (`cpu_kernels`, `gpu_driver`, `cudnn_path`, `compress`,
    `compress_level`), still no profile's (C24): those are the program's
    preferences, not a server's settings.

C37. **Generation for a demo** (the library's decision 216; PROTOCOL P78).
    `generate` takes `--top-p P`, `--repetition-penalty R`, `--stop TEXT`
    any number of times (up to 16, `\n` escapes; the first ends the
    output and none is printed), `--prime-file FILE` (a prime with
    newlines, which a shell line cannot hold) and `--continuation` (the
    generated text only). One running text is printed as it is generated
    (`on_text`, flushed per piece); several (`--count`) as before.
    Remotely it streams through `models.generate_stream` when the server
    has `generate-stream` (an items model falls back to `models.generate`),
    and the new options need `generate-2` (else an error naming the
    server's build: an older server would ignore them). **The shell's
    session**: the shell keeps a generation session for its model
    (`st->gen`), so a `generate` whose prime extends the text of the
    previous one (its prime and output) encodes only the new part; any
    other command drops the session first (it may change or use the
    net's state; the cost is one full encoding), and so does replacing
    the net. `--json` says `cached_tokens`; `NEUROMZ_TIMING=1` too.
    **`--marker TEXT`**: a piped shell prints TEXT on its own line after
    each command, so a program driving it (the GPT-2 chat demo) knows where
    a streamed reply ends. Tested in the smoke test (reproducible with a
    seed, stop texts never printed, bad values, `--prime-file`, a piped
    shell with a marker after each command and `cached_tokens` > 0 on the
    second generate, the server's streamed text equal to the program's),
    and with `NEUROMZ_GPT2=gpt2.nmz` five greedy continuations of GPT-2
    against PyTorch's (`tests/gpt2_greedy.tsv`).

C38. **The server's model cache, shown** (PROTOCOL P79, the server's S55).
    `show server` prints the server's `model_cache` map on one line after
    its limits: the models held (and in use), their MiB of the bound, the
    idle release, hits and misses — or that it is off (`model_cache_mb =
    0`). A remote `generate` adds to its last line where the server's
    model came from: "the model was in the server's memory", or "the model
    was read from its file in N s" (a slow first answer is the file, not
    the model); `NEUROMZ_TIMING=1` prints it as a timing line too. Nothing
    is sent: the cache is the server's, and an older server's answers have
    no such fields, so the lines stay as they were. `model-cache` joins the
    capabilities the program knows (an older server is said to lack it).

### The source layout (2026-12-01)

C39. **The two largest files split by command.** `commands.c` (2,673
    lines) keeps the commands' shared helpers, `predict`, `trace`, `step`,
    `gradcheck`, `save`/`load` and `help`; `show` and `pack` moved to
    `cmd_show.c`, `generate` and its session to `cmd_generate.c`, `train`
    and `test` to `cmd_train.c`, as they were. `remote.c` (2,901 lines)
    keeps the remote commands (`new`, `load`, `save`, `train`, `trace`,
    `show`, the dispatcher); its client.conf handling moved to
    `remote_config.c`, the requests, uploads and downloads to
    `remote_data.c`, and the remote `test`, `predict` and `generate` to
    `remote_run.c`. Each
    group has a private header (`commands.h`, `remote_internal.h`) with
    the functions another of its files calls, which lost their `static`
    and nothing else. No logic changed; the flat `src/` stays (the
    library's layout is its decision 219). Tested: GCC and Clang with
    warnings as errors, the smoke test with its remote section.

### Tests that cannot reach a real server (2026-12-01)

C40. **Every script that runs the program is isolated, and proves it.**
    The default profile of a user's `client.conf` may be a real server
    (on the development laptop it is the production server). Setting
    `NEUROMZ_CLIENT_CONFIG` at the top of a script was not enough: on
    2026-12-01 a golden-probe run from a new wrapper that did not set it
    sent its 43 commands four times to production (172 sessions). Now:
    - `tests/isolate.sh` is sourced by every script that runs `neuromz`:
      `tests/cli_smoke.sh`, `tests/golden_probe.sh` (the golden probe, now
      in the repository) and the example benchmarks. `nmz_isolate DIR
      PROGRAM` sets `NEUROMZ_CLIENT_CONFIG` to `DIR/no-client.conf` and
      replaces the program by a guard that runs it only when
      `NEUROMZ_CLIENT_CONFIG` is a file inside DIR, every host in that file
      (and any `--host`) is this machine (127.0.0.1, localhost, ::1), and
      its port is one of the script's own test servers (`NMZ_TEST_PORTS`);
      a profile without a port (the default, 6769) is refused. A refusal
      marks DIR, and the script stops with status 2: the smoke test before
      its first check when the start is wrong, otherwise at the next check.
    - The smoke test stops (status 1) before any remote check when its test
      server did not write its port, rather than writing a profile without
      one.
    - `tests/isolation_test.sh` (ctest `isolation`) runs the smoke test and
      the probe with the mistakes switched on (`NMZ_SMOKE_SELFTEST`,
      `NMZ_PROBE_SELFTEST`: no `NEUROMZ_CLIENT_CONFIG`, or the user's file)
      and the guard against eleven bad and good configurations, all around a
      fake program that only leaves a mark: nothing is refused late, and the
      program never starts when it must not.
    The guard is a shell script (POSIX `sh`, `awk`): it adds a few
    milliseconds per run. The library's `scripts/linux-check.sh` keeps its
    own `NEUROMZ_CLIENT_CONFIG` in its build directory, as before.

C41. **The program's files are the user's.** `client.conf` holds tokens
    (and `password_env`/`password_command` profiles); the program never
    writes it, but it now warns once per run on standard error when others
    can read it (POSIX group or other bits: `warning: PATH can be read by
    other users of this computer (mode 0644); it may hold tokens or
    passwords: chmod 600 PATH`). What it writes itself — `client.state`
    (the project per profile), `client.hashes` (file hashes, so a known
    file is not read again) and a downloaded model's temporary copy — goes
    through `cli_fopen_private`: 0600 on POSIX, also when the old file was
    wider (an atomic replace keeps the new file's mode); on Windows these
    live in the user's own `%APPDATA%` and `%TEMP%`. The smoke test runs
    with umask 077 (its client.conf files hold tokens) and checks the
    warning, its absence at 0600, and that client.state and client.hashes
    left at 0644 are 0600 after the program rewrote them (POSIX only).

C42. **A server's model is described, not downloaded** (PROTOCOL P80,
    the server's S61, the library's decision 221). The program's views of
    a model (`show`, `show params`, `vocab`, `weights`, `filters`,
    `sample`, a trace's printing) read a net, so a remote `show` downloaded
    the whole file: 476 MiB and 228 s for GPT-2 small on the LAN, to print
    a table of layers. Now `fetch` asks for the model's structure
    (`models.download` `"parameters": false`: layers, shapes, vocabulary,
    tokenizer, classes, settings; 1.1 MiB for GPT-2, 5.1 s against a
    server on the laptop, 4.6 of them its reading the file), which loads
    as a structure-only net, and each view fetches only the values it
    prints: `show weights` the first 12 columns of every row (`--full`,
    `--csv`: every value), `show filters` the convolution layers;
    `show sample` predicts on the server (`remote_predict_one`). `show
    gates` and `show attention` run every weight over a text here: they
    are refused with the way to do it (`save`, then `--profile local`).
    `save` is the only command that downloads a model. An older server
    (no `model-structure`) gets the old whole download, with a note on
    standard error. Tested by the smoke test: on a server's model, `show`,
    `show params`, `show weights` (and `--full`, `--csv`), `show sample`
    and a conv model's `show filters` print what they print for the same
    model saved here, and gates and attention are refused.

C43. **Windows from the series, and a validation mask.** Local windows
    are lazy too (the library's decision 223): `train`, `test`, `test
    --out`, `predict --data`, `show importance` and a sample's `trace` or
    `show sample` cut each window from one copy of the series when it is
    needed, with the numbers of windows made at once. `--val-window-rows
    COL` gives the `--val-file`'s column of window ends (default the
    `--window-rows` column), so one bar file is both splits; remotely it is
    `window.val_rows` (P82, capability `val-window-rows`). It needs
    `--val-file` and `--window`. `show server` prints the datasets the
    server's jobs hold and the limit for one job's (its S65). Tested: the
    smoke test's split file validates on its 30 marked windows, and the
    same run here and on the server gives the same validation loss.

C44. **The guard never lets 6769 through; the CUDA module's place.**
    - On the Windows GPU server the production server listens on
      0.0.0.0:6769, so on that machine `127.0.0.1:6769` *is* production. The
      guard (C40) let a profile or `--host` on this machine through whenever
      its port was in `NMZ_TEST_PORTS`, so a script that put 6769 there by
      mistake reached production. 6769 is the protocol's port, a real
      server's; a test server always takes a random one (`--port 0`, an
      ephemeral port, never 6769). `nmz_port_ok` now refuses 6769 whatever
      `NMZ_TEST_PORTS` says. Tested in `tests/isolation_test.sh` (a profile
      and a `--host` on 127.0.0.1:6769 with 6769 in `NMZ_TEST_PORTS`: both
      refused, the program never ran); the guard was also checked under Git
      Bash through `env` (the test's own file, `[::1]`, local mode: run; a
      LAN server, an empty or unset variable, a file outside the folder or
      climbing out with `..`, the same file named in another path form: all
      refused).
    - `cuda_module` in `client.conf` (above every profile, like
      `cudnn_path`): where the CUDA module is when it is not next to the
      program (the library's decision 224: the program links nothing of
      CUDA and computes on the GPU only where the module is). Without it,
      local `show device` says what is missing and how to add it.

### The Linux packages (2026-12-02)

C45. **Two Linux archives that unpack into one folder, built and tested by
    CI.** `dist/package-linux.sh` builds the program and the server once
    (Release, OpenMP, the server at CI's pin; both programs' library pins
    must be the same commit) and writes `neuromz-VERSION-linux-x64.tar.gz`,
    `neuromz-VERSION-linux-x64-cuda.tar.gz` and `SHA256SUMS`; the
    workflow `packages.yml` runs it on `pre-release`, tags and by hand and
    keeps the archives 90 days as the run's artifacts.
    - **The oldest glibc:** a program needs the glibc it was linked
      against or a newer one, so the packages are built on Ubuntu 22.04
      (glibc 2.35): they run on Ubuntu 22.04+, Debian 12+ (2.36) and other
      x86-64 distributions with glibc 2.35 or newer (INSTALL.md says so).
    - **OpenMP ships in `lib/`:** the programs need GCC's `libgomp.so.1`,
      which no base image (`ubuntu:22.04`, `debian:12`) has. Rather than
      ask for `libgomp1`, the package carries it in `lib/` and the
      programs find it through their RUNPATH `$ORIGIN/lib`
      (exactly that: CMake's build RUNPATH ended with an empty entry,
      `$ORIGIN/lib:`, which the loader reads as the current folder, so a
      `libm.so.6` there would have been loaded; the package uses the
      install RUNPATH at build time, and the script refuses anything else):
      unpacked anywhere, a program runs with
      nothing installed, like the Windows zip. The GCC Runtime Library
      Exception allows shipping it with a program under another licence;
      its terms are in `THIRD-PARTY-NOTICES.md` with zstd's. A symbolic
      link to a program keeps working (`$ORIGIN` is the real file's
      folder); a copy of the program alone does not, as INSTALL.md says.
    - **The CUDA archive has the same top folder**, so `tar -xzf … -C DIR
      --strip-components=1` over the core one puts `libneuromz_cuda.so`
      next to the programs (where the loader looks first: the library's
      decision 224) and `libcublas.so.13`, `libcublasLt.so.13` next to it
      (the module loads cuBLAS from its own folder first; cuBLAS finds
      cuBLASLt through NVIDIA's own `$ORIGIN` RUNPATH), with NVIDIA's EULA
      as `LICENSE-NVIDIA-CUDA.txt`. One module serves both programs: the
      server is built without CUDA, as the programs are the same file
      either way. Architectures: machine code for 7.5 (Turing) to 12.0,
      PTX of the newest.
    - **Contents:** the programs, `lib/`, `docs/` (QUICKSTART,
      USING-NEUROMZ, SERVER, TRACE, the library's BENCHMARKS), `examples/`
      (the data, not the scripts that need a build tree), `config/`
      (server.conf and client.conf examples, the systemd unit with
      `/opt/neuromz`), README, CHANGELOG, LICENSE, THIRD-PARTY-NOTICES,
      INSTALL.
    - **The test** (`dist/test-package.sh`, POSIX sh and the base image's
      tools only) runs in clean `ubuntu:22.04` and `debian:12` containers:
      every program and library resolves its dependencies (`ldd`), the
      program's `libgomp` is the package's; `show device` says there is no
      CUDA module; and QUICKSTART's steps, read from the package's own
      `docs/QUICKSTART.md` (every `$ ` command of its plain blocks, run in
      a copy of the package), print the guide's lines, timings aside. Then
      the CUDA archive is unpacked over it: the module loads and its
      `init` says `no NVIDIA driver is installed` (no GPU in CI).

### One package per system (2026-12-02)

C46. **One archive for Linux and one zip for Windows, each with
    everything; the program uses the GPU when it can.** C45's two archives
    per system (the programs; the CUDA module and cuBLAS to unpack over
    them) made people choose before they knew what their machine has, and
    a CPU install printed one thing, a GPU install another. Like Ollama's,
    each package now holds the programs, the docs, the examples, the
    configurations, the CUDA module, cuBLAS and NVIDIA's EULA: about
    425 MiB, nearly all cuBLAS. The same program computes on an NVIDIA GPU
    when there is a usable one and on the CPU otherwise, as `--device` and
    the settings say; nothing to choose at install.
    - **On a machine without a GPU** the module now loads and its `init`
      fails (no driver, no device), where before the module was absent.
      The library gives all of these one short note (`auto: no usable
      GPU, using the CPU`; its decision 226), so a training prints the same
      device line there, in a build from source without the module, and in
      the guides; `show device` gives the reason.
    - **An old GPU or driver** ends on the CPU with what to do (decision
      226's texts: a driver older than CUDA 13: update it; a GPU older
      than 7.5: the CPU). The library tests these with a fake module whose
      `init` fails as the real one does (`cuda_fallback_*`); what only a
      real machine can confirm is listed there.
    - **Scripts in the repository, so anyone rebuilds the packages:**
      `dist/package-linux.sh` (CUDA required; `NMZ_PKG_NO_CUDA=1` builds
      one without the GPU parts, for a local test only) and
      `dist/test-package.sh PKGDIR`, run by `packages.yml` in clean
      `ubuntu:22.04` and `debian:12` containers (no GPU, no driver): every
      library resolves, the module loads and `show device` says there is
      no NVIDIA driver, `auto` notes the CPU, `--device cuda` fails cleanly
      (exit 1, nothing written), a training on the CPU has no error, and
      QUICKSTART's commands give the guide's output. Windows:
      `dist/package-windows.sh BUILD OUT` (Git Bash; the four checkouts
      side by side, `CUDA_PATH`, Visual Studio's redistributable DLLs; it
      refuses a package whose imports are not all Windows' own or in it,
      or whose programs import CUDA) and `dist/test-package-windows.sh ZIP
      DIR` (the PATH without CUDA; QUICKSTART with the GPU hidden by
      `CUDA_VISIBLE_DEVICES=-1`, `dist/quickstart_check.py`; the package's
      server on a random port, `dist/srvdev-windows.sh`; an MLP and GPT-2
      on the CPU and the GPU).
    - **Notices:** `dist/THIRD-PARTY-NOTICES.md` (Linux) and
      `dist/THIRD-PARTY-NOTICES-WINDOWS.md` add the Unicode Character
      Database 15.1.0, from which the tokenizer's tables are derived, with
      the Unicode License v3 text, and list cuBLAS and the CUDA runtime in
      the module under NVIDIA's EULA. `dist/INSTALL-LINUX.md` and
      `dist/INSTALL-WINDOWS.md` become each package's `INSTALL.md`.
    - **Every check, both ways (2026-12-02).** The Windows check found
      two checks that could not pass on a correct build: the CUDA-import
      check of `package-windows.sh` (no `pipefail`: `deps | grep | sed`
      took sed's status) and QUICKSTART's `--version` line in
      `quickstart_check.py` (its build ids differ on every build). Each
      check of the packaging and its tests was then asked both questions
      (can it pass on a correct build, can it fail on a broken one) and is
      now run both ways: on real Linux builds and packages, and on broken
      ones or fake tool outputs (`tests/package_checks_test.sh`,
      `tests/linux_package_checks_test.sh`,
      `tests/quickstart_check_test.sh`). What changed: the `--version` line
      is compared with its build ids and dates normalized, by both
      QUICKSTART checkers (Linux's skipped it); a guide with fewer than 8
      commands fails; the Linux test needs the GPU parts unless the
      package was built without CUDA, checks the RUNPATH string itself,
      the server's version against the program's, and no longer takes the
      word "error" in a default's explanation for an error; the Packages
      workflow's checks are `dist/check-linux-package.sh` (no CUDA import,
      the module's symbols and exports, the newest glibc symbol at most
      2.35, the GPU code list, the documents and notices) instead of
      greps that could not fail; `srvdev-windows.sh` fails when the
      program does not reach the server; `test-package-windows.sh` fails
      on any of its checks, not on QUICKSTART alone. Every package test
      runs the program through the isolation guard (C40).
