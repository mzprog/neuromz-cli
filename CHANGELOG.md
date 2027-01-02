# Changelog

All notable changes to the `neuromz` program. The library
([neuromz](https://github.com/mzprog/neuromz)) has its own changelog;
`neuromz --version` names the program, the library and the wire protocol.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 2.3.0 — unreleased

### Added (round 6d: retrieval)

- `embed TEXT` (or `--file FILE`): a text model's embedding of a text, the
  mean of its last hidden states over the tokens (`--pool last`: the last
  token's), length 1; printed, or written with `--out FILE`; `--json` has the
  vector. Locally and on a server.
- Collections, managed as datasets: `collections create|list|show|add|remove|
  delete`. A collection holds texts and their vectors, made by one model: here
  a file `NAME.nmzc`, on a server in the project. `collections add NAME TEXT...`
  or `--file FILE...` (cut into chunks, `--chunk N` tokens, `--overlap N`;
  ending at a sentence or a line where it can; each item keeps its text,
  file, place and id). A file goes to a server as a dataset does, with its
  progress and resumable, and the server's `collect` job embeds it
  (`--detach`, `jobs wait`). Another model (`-m`, here or on a server), or
  vectors of another size, is refused in a sentence. `delete` lists what it frees and asks (`--yes`,
  `--dry-run`).
- `search NAME TEXT [--k N] [--exact]`: the nearest items by cosine
  similarity, with score, id and source. Exact below
  `collections.hnsw_min_items` items (20000), through an HNSW index above;
  the index's parameters are settings (client.conf here, the server's
  settings there). `--json` has `search_ms`, the search's own time. In the
  shell (and NeuroMZ Lab) the collection last searched here stays open with
  its index loaded, so the next search does not read it again.
- `generate QUESTION --context NAME [--k N]` and `chat --context NAME`: the
  nearest items are put before the question in the model's layout (`set
  context-layout`, `context-item`, `context-k`; `help rag`), those that do not
  fit the window dropped, the farthest first; the items used are listed (and
  in `--json`). `--prompt-only` gives the prompt without generating.
  `--context N` (a number) is still the smaller window; `--window N` is a
  new synonym of it, so the two read well together (`--context docs
  --window 512`: the items fit the window used). `{text}` in the item is
  the item's text without the line ends it ends with.
- An older server refuses each of these in a sentence ("... which is older
  than collections: ... needs a newer server").

### Changed

- A training run of one epoch, local or on a server, measures its loss and
  accuracy as it trains, with no pass over the training data after it. The
  summary says so: "loss 2.31 (during training)", or "measured as it trained"
  with `--verbose`. `--json` adds `"measured_in_training": true` to the result
  and the epoch. The validation is the same as before.
- `jobs show` of a job the server paused because it does not fit in memory
  (a 2.3.0 server pauses such a stage of a plan instead of cancelling the
  rest) gives the server's reason: "paused: it needs … and … is available
  (`jobs resume ID` runs it again)". The same for a stage that failed (a
  2.3.0 server pauses it too, with the failure as its reason, so the rest of
  the plan waits): "paused: it failed (CODE): MESSAGE (`jobs resume ID` runs
  it again, `jobs cancel ID` cancels it and the jobs after it)". `help jobs`
  says so.
- `compare` takes any number of models (it took 6 at most, lettered A to F):
  past Z they are lettered AA, AB, ... as a spreadsheet's columns.
- `models grow --add N` takes any number of blocks (it stopped at 1000): the
  memory the new blocks take is checked before they are made. A server built
  before this round still refuses more than 1000 and says so.
- client.conf's `reply_timeout_ms` sets how long a server's answer is waited
  for (the default, 600000, is the time it was fixed at).
- A profile may keep its password: `password = ...` in `client.conf` (as
  NeuroMZ Lab saves it when its user asks) logs the profile's user in. It
  was refused, so a profile that Lab had saved could not be used here.
  `--user` and `--token` on the command line come before it.
- The numbers that were fixed are client.conf keys, at the top or in a
  profile, each with its old value as the default: `checkpoint_minutes`
  (30), `transfer_retries` (3), `hashes_kept` (500), `poll_ms` (1000),
  `detach_wait_s` (5) and `history` (200, the shell's remembered lines).
  A wrong value stops the command and names the key.
- No other fixed limits: a password of any length (from a terminal or
  stdin), client.conf lines of any length, `--stop` as often as wanted,
  a 5th `--tag` refused rather than dropped, `generate --count`,
  `--length`, `--top-k`, `--context`, `--layer`, `--unit`, `--limit`,
  `--sample`, `--every`, `--shuffle-files-from`, `--checkpoint-every`
  (locally) and a duration of any size; `--stages` of any number of files
  against an older server.
- The protocol's own limits are gone too, with a server that announces
  `no-fixed-limits` (2.3 from round 5c): model, dataset and project names,
  `--as` and `--label` of any length, any number of `--tag` of any length,
  any number of `--val-file` and of files in one `import`, and a server's
  `--checkpoint-every` past 100000, `--sample-length` past 4000 and
  `test --batch` past 1000000. A name that becomes a file name on the
  server is bounded by its file system, and the server says so
  (`invalid_name`). An older server (2.2, or 2.3 before round 5c) keeps the
  old limits: there the command is refused before anything is sent, with
  the limit and what it needs, e.g. "bad_request: --tag: 5 tags, more than
  the server at HOST:PORT (neuromz-server 2.3.0-dev) takes (at most 4 tags
  on a job): the server does not have the capability no-fixed-limits". The local
  limits that copied the server's are gone (`test --batch`, `show
  importance --repeats`). A user name is of any length too with such a
  server (`--user`, `user = ` in a profile); to an older one a password
  login with a name longer than 64 characters is refused before the
  password is sent, the same way.
- The last fixed sizes of the client are gone: a profile's name (it was
  cut at 63 bytes, a longer `[name]` a bad line) and every text of a
  profile, a preset's name (it was at most 64 characters; the file
  system's own limit is the one there is) and its summary, a model's name
  made from its file's (`load FILE`, `train ... -o FILE`, `import`; cut at
  64 characters, which an older server still takes), a dataset name the
  server holds a file under, a job's id and a job's model, dataset and
  output model in `jobs wait`, and the program's name and version in the
  handshake. client.conf's number settings take any 64-bit value. `set
  temperature` takes any number above 0 that a float holds (it stopped at
  1000; `generate --temperature` never did), `generate
  --repetition-penalty` any of 1 or more (it was 1..100), a diffusion
  model's `--guidance` any of 0 or more (it was 0..100) and `--count` any
  number of images (it was 1..1024; an older server is refused past 1024
  before anything is sent, naming the capability), and `--noise` any sigma
  above 0 (it was at most 255; the noisy image is still clipped to
  0..255), as the library's 2.3.0 takes them. A `--lr-steps` schedule of any
  number of steps (with the library's 2.3.0) is printed whole by
  `--verbose` and `new --explain`, as is `show device`'s reason for the
  device (they were cut at 600 and 320 bytes).
- client.conf's `generate_attempts` (default 50, the number it was fixed
  at) sets how many texts `generate --count N` of a model of items tries
  for each of the N distinct items here (a server has its own, `[limits]
  generate_attempts`).
- client.conf's `page_size` (default 1000, the page every listing asked
  for) sets how many items a listing asks the server for at once: a server
  whose admin set a smaller page limit (`[limits] max_page`) can be asked
  for pages of that size, and a larger one is refused by the server with
  its own message ("limit is 1 to N"). An older server (without
  `no-fixed-limits`, whose page is at most 1000) is asked for pages of 1000
  when `page_size` is larger. `batch create --jobs N` takes any number
  (it was 1..100000): the server says whether they fit; an older server is
  refused past 100000 before anything is sent, naming the capability.
- `jobs wait` (and `train` that waits for a job's stages) on Ctrl-C always
  says "detached: job J goes on" and exits 130; a Ctrl-C while it was
  still connecting, or between one job and the next, could end it with 130
  and no message.
- Every size is 64-bit (with the library's 2.3.0): `--limit`, `--sample`,
  `--window`, `--stride`, `--horizon`, `--pos`, `--at`, `--from`,
  `--chars`, `--length`, `--context`, `set length` and `show sample N`
  take values past 2147483647 (2^31 − 1) and past 2^32, and messages and
  views print them whole. To a server before 2.3 (without the protocol's
  `wide-sizes`) a request with such a size is not sent; the command says
  "payload_too_large: --limit of N is past 2^31-1 (2147483647), which the
  server at HOST:PORT (...) cannot read: the server does not have the
  capability wide-sizes", and everything within 32 bits works as before. The same
  for `train --batch`, `--seq-len` and `--warmup` on a server. A 2.3
  server's answers in 64-bit numbers (a parameter's shape of 2^32 or more
  for the views, `compare`'s units kept past 2^31 − 1) are read whole.
- Deleting (round 5e): `models delete`, `datasets delete` and the new
  `datasets truncate` first list what they delete, with its listed size and
  the space the delete really frees, then ask "Delete these 3? [y/N]".
  `--yes` deletes without asking; `--dry-run` only lists (with `--json`, as
  data: each item, its listed size, the bytes freed and why files stay).
  With no terminal to ask on (a pipe) or with `--json`, nothing is deleted
  without `--yes`, and the command says so. **Scripts that delete must add
  `--yes`.** The space freed is the server's figure (capabilities
  `delete-preview` and `datasets-delete-many`), its reasons shown as it
  wrote them; an older server's delete shows the listed size with a note
  that the server cannot tell the space really freed.
- `datasets delete NAME*` deletes the datasets whose names start with
  NAME (`*` alone is refused; the server refuses a pattern that matches
  the datasets of more than one model, naming them), and `datasets delete
  -m MODEL...` the datasets that trained those models, their validation
  files too: one that another model also used is kept, and only its link
  to the named models goes. `datasets truncate` deletes every dataset of
  the project, refused while a job waits, runs or is paused. The list warns
  of a job that waits, runs or is paused and reads a dataset (the delete is
  refused while it does). These need a server with `datasets-delete-many`;
  an older one is told plainly. With plain names an older server deletes
  one at a time: every name is checked first, and if one fails partway the
  command says which were deleted and which were not.
- A server that keeps only the newest version's optimizer state (round 5e,
  `weights-only-versions`): `models list` marks an older version "weights
  only", `show` of it says so, and `jobs show` gives the job's notes as the
  server wrote them (training from such a version starts the optimizer's
  state from zero); a job followed prints the server's `note` events. The
  parts a plan's stage cuts when it starts (`split-on-demand`) are in `jobs
  show`. Nothing changes with a server that does not send them.
- A plan's summary says when its server cuts each part as its stage starts
  and deletes it when the stage ends (`split-on-demand`): "parts: each cut
  when its stage starts and deleted when it ends (on the server's disk: the
  dataset and one part)". `help plans` says so.
- A server that clamps a listing's page to its `max_page` (round 5e) is
  read to the end; `show server` lists its `max_page` with its other limits.
- client.conf's `max_payload_values` (262144) and `max_payload_depth` (32):
  what the program reads of one answer of a server; above them, a server
  with `payload-limits` is told it may send more.
- Locally, `import DIR --name X` (or `--overwrite`) says in plain words
  that those options are for an import on a server; it gave the usage line
  alone.
- Round 6a: `tokenize TEXT` shows how the model's tokenizer cuts a text, each
  token with its id, and their count (a character model: its characters, -1
  for one it lacks); on a server through `models.tokenize`.
- Round 6a: `predict TEXT [--top N]` on a text model gives the N most likely
  next tokens or characters (10 by default, the server's fixed ten before).
- Round 6a: `new ... --bpe N` takes `--digits grouped|runs|N`, `--max-repeat N`,
  `--symbols-apart`/`--no-symbols-apart`, `--required FILE` and `--require
  TOKEN`; to a server the program reads FILE and sends its tokens.
- Round 6a: the review of a new vocabulary: `show vocab --full` lists every
  token one a line (id, text, byte / special / required / the merge that makes
  it) with how it was built and whether it can still change; `vocab remove
  TOKEN... [--dry-run] [--yes]` takes tokens out with every token built on
  them, asked y/n as a delete is, and fills their places from the same text.
  Refused at once, saying why, on a model that has been trained.
- Round 6a: `test --confusion-max N` (100 by default here and on a server: here it was a fixed 20) and
  `train --health-rows N` (256) were fixed counts.
- Round 6a: `models list` has a header and the columns kind, parameters and
  context; `status MODEL` and `jobs wait MODEL` name each stage's version in
  full (`mzc127@stage1`, not `@stage1`).
- Round 6a: `status MODEL --export FILE.csv|FILE.json|-` writes a plan's
  stages' every epoch; `batch pause B|MODEL` lets the running stage finish
  and holds the rest of the plan until `batch resume`.
- Round 6a: with several `--val-file`, each file's validation loss and
  accuracy, locally and on a server (`val-per-file`): in `--verbose`'s epoch
  lines, after the summary, and in `--json`.
- Round 6a: `project show`/`list` give a project's description, its stored
  size by models, datasets and the rest, and when it was last used;
  `project set NAME --description TEXT` and `project create --description`.
- Round 6a: the shell's prompt on a server is `USER@HOST>` (`USER@HOST[MODEL]>`
  with a model): the name the server knows you by, never the port.
- Round 6a: `show device` on a server says `Device on server HOST:PORT`;
  `set device` there is this computer's device and says so (it is no longer
  sent with each request; `--device D` with a command still asks the server).
- Round 6a: uploads and downloads show on the terminal how much has gone and
  the time left (`uploading FILE  3.1 MiB of 12 MiB (26%)  40 s left`).
- Round 6a: errors are plain sentences: a server's message is shown as it
  wrote it, without its error's name (`--json`'s error object has it as
  `code`).

- Round 6b: `generate TEXT --top N` builds a text one token (or character)
  at a time, chosen by you: it shows the text so far and the N most likely
  next units, numbered with their probabilities (a space `␣`, a line break
  `⏎`, as `tokenize` shows them); a number adds that unit and the next list
  follows; 0, Ctrl-D or Ctrl-C ends it and prints the whole text. An empty
  line asks again; a number that is not in the list is refused in a
  sentence and asked again. The numbers come from the terminal (also in the
  shell) or from standard input, one a line. The options of a drawn text
  (`--temperature`, `--top-k`, `--length`, `--seed`, ...) are refused with
  it. On a server each choice goes to the server (`models.predict` with the
  ids, capability `predict-ids`; nothing is downloaded); an older server
  refuses it and the program says so. A model changed meanwhile (loaded
  again, trained, its vocabulary edited) is refused on the next choice:
  begin again. `--json`: one step with `top`, `prime`, `text`, `units`,
  `ids`, `chosen`, `next` and `interrupted` (docs/JSON.md).
- Round 6c: the network explorer's views, the numbers NeuroMZ Lab's
  explorer draws. `show stages` lists the network in stages (a layer, or a
  part of one: a Transformer block's layer norms, attention q, k, v, its
  output and ffn layers), each with its neurons, the stage it reads, its
  inputs, its lines (dense, one-to-one, kernel, table, none), bias and
  activation. `show weights --stage S [--units A-B] [--inputs C-D |
  --tokens C-D] [--full]` prints a slice of a stage's weights and biases
  (S its number or its name; neurons and inputs from 1, an embedding's
  token ids from 0). `show values --text T --stage S [--pos P] [--units
  A-B]` runs a text through the model (`\n` a line break) and prints each
  neuron's Input, Z and A at a token position (from 0, the last by
  default); `show values X1 ... Xn --stage S` for a model of numbers.
  `--file FILE.nmz` reads a model file slice by slice without loading it.
  On a server only the slice comes back (capability `explore`: nothing is
  downloaded); an older server cannot, and the program says so in a
  sentence. `help show stages`; `--json` in docs/JSON.md.

### Fixed

- (round 6d) `show values` of a model of numbers says the position it read (0)
  for `--pos -1`, as Lab's explorer does (it echoed -1), locally and on a
  server (an older server's -1 is resolved here).
- (round 6d) A server's line-per-item model's items are printed whole when
  they hold the byte 0x00 (they were cut there).

- Round 6c: `chat` kept each answer in its history only up to a byte 0x00
  in it (a byte-level BPE model can make one), so the next turn's prompt
  lost the rest: the history keeps the answers whole, here and on a server.
- Round 6c: `train --sample` printed the sample only up to a byte 0x00 in
  it, here and on a server (and in `jobs show`): it is printed whole.
- Round 6c: `generate --new-only` (and the known items of `--data FILE`)
  compared an item only up to a byte 0x00 in it: the whole item is compared.

- Round 6b: `generate` of a server's model took at most 16 `--stop` texts
  (a limit of this program's, not the server's): any number now, as here.
- Round 6b: `predict TEXT --top N` with N past 2^31 − 1 had `top` cut to
  2147483647 in `--json`: it is N as asked now (any number; the list has the
  model's units, at most).
- Round 6b: a text holding the byte 0x00 (a byte-level BPE model can make
  one) was cut there in `--json`: it is written whole, the byte as `\u0000`
  (`generate`, here and on a server, and `generate --top`; `--out` writes
  its bytes whole as well). Local `generate --count N` waits for the
  library's byte lengths.
- Round 6b: `predict TEXT --top N` on a server older than round 6a, which
  gives its ten, had the note that says so in the text only: `--json` has it
  in the step's `notes` now (it is a message on standard error, as every
  note).
- Round 6a: a delete that a job blocks (`models delete`, `datasets delete`,
  `datasets truncate`) is refused at once, before the y/n question. On a
  server without `delete-preview` (round 4a) `models delete` and
  `datasets delete` read the server's jobs list for this: a job waiting or
  running on the model, or whose data or validation data is the dataset.

- `datasets upload` of several files, some of which failed, said "2 of 3
  file(s)" from the return code; it counts the files that failed now ("1
  of 3").
- `datasets upload FILE --as NAME` (an option it does not take) is refused
  and named; the option and its value were taken for two files that did not
  exist ("1 of 3 file(s)").
- `datasets upload` finds a file the server holds already under another
  name in every page of the server's list (it read the first page only, and
  uploaded the file again when the match was on a later one).
- `show importance --groups @FILE --sample 1` on a server no longer leaks
  the groups' buffer when it refuses the sample size.
- Texts are no longer cut: the server's error words, its build, a job's
  waiting reason, a chat session id, cursors, setting values, a model's
  summary of many blocks (`block 4 x1002`, it said `x63`), the members and
  projects of `user show` and `project show`, every model `models delete`
  put back, every job of `batch show` and `batch cancel` (they stopped at
  1000), a trace's inputs, the accuracy of every output, a terminal wider
  than 1000 columns, a long prompt, and file names in messages.
- The shell (and a program's line) no longer frees a word twice when a
  command's option is followed by more words: `train FILE --tag a --epochs
  1`, `--detach` or `--queue-batch` then more options, `trace --no-weights`
  with words after it, `train --help`. It crashed (a double free) or
  ran the command with words missing.
- A program that calls the layer from more than one thread (NeuroMZ Lab)
  reads the session's connection safely while another thread's request
  changes it: `nmzc_link_get` and `nmzc_session_get` read it without the
  lock, and could read texts being freed. They, `nmzc_failure_get`,
  `nmzc_result` and `nmzc_result_text` now give the caller copies of its
  own, made under the lock (`nmzc_link_free`, `nmzc_session_free`,
  `nmzc_failure_free`, `free`), so a context kept for a whole run does not
  grow with each file or server it names.
- A refusal because the server lacks a newer feature names the capability
  it lacks ("the server does not have the capability no-fixed-limits", or
  "wide-sizes"), not a version: it read "needs a newer NeuroMZ server (2.3
  or later)" against a 2.3.0-dev server.
- On Windows, where a `long` is 32-bit, numbers past 2147483647 were cut:
  a server setting in bytes (`settings set KEY N`), `--limit` and
  `--sample` on a server, and the sizes of the data in messages. They are
  64-bit everywhere now.

- **A change that scripts must follow:** under `--json`, `step` wrote the
  step's number as a second `step` key, beside the step's name; it is
  `step_number` now. A training split into stages on a server wrote `jobs`
  twice (the stages' ids, then their count); the count is left out now: it
  is the length of `jobs`. Each object has each key once.
- `projects list`, `jobs queue`, `status` and `jobs wait` read every page
  the server sends; they read the first page only.
- Ctrl-C stops the download of a model from a server at once while it
  waits to ask again for the rest after the connection broke off; it waited
  out the pause first.
- `batch list` and `show progress-status` read every page the server sends,
  with no cap; they read the first page only (1000 batches).
- `train --stages` under `--json`, against a server without plans (older
  than 2.3.0): each stage wrote its own `job`, `state` and `detached` into
  the one step, so those keys came several times. The step has `jobs`, the
  stages' ids, once, as against a newer server.
- `settings set KEY VALUE --system` (and `quota set` and `retention set`
  with `--system`) asks the server for the system level, which a server
  keeps to its configuration file: it refuses, and its message is shown as
  it wrote it. `--system` was dropped there, and the default project's
  setting was changed in its place.
- The program, the layer and the server are built with the same commit of
  neuromz-protocol (f28f91f); the server had another one.

- **A change that scripts must follow:** under `--json` and `--jsonl`, a
  job run with `--detach` writes `job` as the job object, as `jobs show`
  does (`"job": {"id": "j5", "state": "queued", ...}`), not as the id
  string (`"job": "j5"`). A script that read `job` as the id reads
  `job.id` now.
- `--json`: `show server` (`--full`, or an admin's), `user show` and
  `project show` have every field their text shows; a step
  that sent two files (the data and `--val-file`) had `upload_bytes` and
  `upload_wire_bytes` twice: once now, their sum. docs/JSON.md says what
  every command writes.
- Ctrl-C that ends a run under `--json` or `--jsonl` prints an object that
  says the run was stopped (`"stopped": true`), with the text mode's exit
  code; it printed nothing.
- `user list` lists every user (it stopped at 1000).
- Ctrl-C stops an upload at once while it waits to try again after a lost
  connection.
- `jobs output ID --out FILE` goes on from where an interrupted run stopped
  (the part it left in `FILE.part`), against a server with
  `download-resume`; it started again from zero.
- `chat`: a turn that fails is said, and the chat goes on to the next
  prompt; it stopped there.
- Keys typed while `generate` writes its text no longer appear in it.

## 2.2.0 — 2026-12-21

### Release notes

**New**

- Text to image (diffusion): `new "join( text 40 256:embed + image
  3x32x32 256:patch:k=4 )" 256:attn=full ... 3:unpatch:k=4 3:out
  --diffusion`, trained on a CSV of `text` and `image`, and
  `generate "TEXT" --out img.png` (`help new diffusion`).
- Image-to-image models (denoising): `C:out`, `--loss l1` or `mse`,
  `--noise N`, PSNR in training and test, and
  `generate --image IN --out OUT.png`.
- Text about an image: `join( image ... + text ... )` with
  `D:patch:k=K` and a block's attention mode (`attn=causal|full|prefix`);
  `generate --image FILE`, `trace --image FILE`, and `--resize`.
- Training plans on a server: data larger than the server's limits is
  cut into stages with one learning-rate schedule (`help plans`);
  `train FOLDER`; `jobs wait MODEL` follows the plan in one line.
- `--accumulate N`, `train --sample TEXT`, `test --batch N`, and
  checkpoints every 30 minutes by default, also within an epoch and
  locally.
- `models grow --add N`, `models copy SRC DST`, `jobs prune` and
  `help quoting`.

**Changed**

- Two packages per system: a small CPU one and a `-cuda` one with the
  CUDA module and NVIDIA's cuBLAS. The CPU package on a machine with
  NVIDIA's driver says which package to take.
- With validation the best epoch's weights are kept. Class labels are
  matched by name to the model's classes in every file.
- One format for every duration; the progress line never goes back and
  shows its phase; `jobs` lists one line a job, and `status` has a
  version column.
- `show importance` works a group at a time: Ctrl-C keeps the groups
  finished.
- Training on several files gives each file its own noise draws.

**Fixed**

- `\"` inside double quotes in the shell; `jobs cancel`, `jobs retry` and
  `batch show|cancel` act on every id given; Ctrl-C during `generate`
  stops it.
- A window option without `--window` is an error; `~/` in paths;
  `predict --inputs` on a server with other columns; the per-output AUC
  after training is the kept epoch's.

**Upgrading**

- `new`: a stride-1 conv with an odd kernel pads by default
  (`pad=same`); `pad=0` shrinks as before. The presets keep their sizes.
- `new`: a residual is `res( LAYER LAYER ... )`; `W:res(...)` is refused
  with the command in this form.
- Training a server's model always updates it; `train --as NAME` now
  trains a copy, the new model NAME, and the read-only version label is
  `--label`.
- `generate` without `--seed` uses a new seed each run; `--seed N`
  repeats a text.
- A file with a label the model does not know is an error naming it.
- The protocol is 1.2: 2.2 programs and servers say "1.2" to each other,
  "1.1" with 2.1 and "1.0" with 2.0; what 2.2 adds is announced as
  capabilities. `generate --count N` on a server is refused when N is
  above the server's `max_generate_count` (64 by default).
- Two packages per system: without an NVIDIA GPU take the small one;
  with one take the `-cuda` one.

### Every change

#### Changed

- Two packages per system: a small CPU one (`neuromz-2.2.0-linux-x64.tar.gz`,
  `neuromz-2.2.0-windows-x64.zip`) and a full one with the CUDA module and
  NVIDIA's cuBLAS (`...-linux-x64-cuda.tar.gz`, `...-windows-x64-cuda.zip`),
  both with `neuromz` and `neuromz-server`; 2.1.0 had the full one only.
  `dist/package-linux.sh` makes both Linux archives from one build,
  `dist/package-windows.sh` both zips; CI tests both Linux packages in clean
  Ubuntu 22.04 and Debian 12 containers.
- The CPU package on a machine with NVIDIA's driver says so, and which
  package to take: `auto: NVIDIA driver found, but this package is
  CPU-only: download neuromz-2.2.0-linux-x64-cuda.tar.gz to use the GPU`
  (every training's device note and `show device`).
- `gradcheck`: an `l1` output whose residual switches sign within ±ε is
  counted at the kink, as a relu or a max-pool switching is ("skipped N
  check(s) at kinks (a relu, a max-pool or an l1 residual switching within
  +-e)"), not as a failure.
- Training on several files gives each file its own noise draws (`--noise`
  and a diffusion model's), still reproducible from `--seed`; they were the
  same in every file. One file draws as before.
- `generate --count N` on a server is refused at once when N is above the
  server's `max_generate_count` (64 by default), saying the limit.
- The protocol is 1.2: 2.2 programs and servers say "1.2" to each other,
  "1.1" with 2.1 and "1.0" with 2.0.
- `new`: a stride-1 conv with an odd kernel pads by default (`pad=same`);
  `pad=0` shrinks as before. The presets keep their sizes (`:pad=0`).
- `new`: a residual is `res( LAYER LAYER ... )`; `W:res(...)` is refused with
  the command in this form.
- `--label` with `--stages`: one label names the plan's last stage; several
  (commas) one each.
- Training a server's model always updates it; `train --as NAME` now trains
  a copy, the new model NAME; the read-only version label is `--label`.
- With validation the best epoch's weights are kept; the summary says which.
- One format for every duration: `42s`, `1m 40s`, `1h 40m 0s`, `2d 2h 0m 0s`
  (tenths below 10 seconds).
- The progress line never goes back: the run's percentage, the epoch, its
  phase with its own percentage (`training 45%`, `validating`, `saving`),
  the losses, the time and the time left.
- `jobs` lists one line a job (its progress, or what it waits for); `jobs
  show` has the rest. `status` has a version column (`@stage6`) and short
  progress (`45%, 1m 20s left`, `done in 2m 0s`, `after j377`).
- `generate` without `--seed` uses a new seed each run (`--verbose` prints
  it); `--seed N` repeats a text. Training samples keep their fixed seed.
- Class labels are matched by name to the model's classes in train, test,
  predict and validation files, here and on a server: a file whose labels
  first appear in another order no longer tests or trains the wrong classes,
  and several files (`@LIST`, `--stages`, a server's split) train together.
  An unknown label is an error naming it; the training files give a new
  model its classes, in their order.
- `show importance` (and its jobs) work a group at a time: Ctrl-C or
  `jobs cancel` keeps the groups finished, each with all its repeats.

#### Added

- Text to image (diffusion): `new "join( text 40 256:embed + image 3x32x32
  256:patch:k=4 )" 256:attn=full ... 3:unpatch:k=4 3:out --diffusion` (`help
  new diffusion`); `train`, `test` and `--val-file` on a CSV of `text` and
  `image` (the noise drawn for each row from `--seed`; test: the mse of the
  predicted noise); `generate "TEXT" --out img.png [--steps 50] [--guidance
  3] [--seed N] [--count N]`; `show` gives its diffusion settings; locally
  and on a server (capability `diffusion`).
- `--loss mse` for image outputs (l1 stays their default).
- Image-to-image models (denoising): `new ... C:out`, `--loss l1`;
  `train` and `test --noise N` (a CSV of images, Gaussian noise of sigma N on
  0..255, from `--seed`), PSNR in training and test (and the noisy input's;
  `train --json` and its history: `psnr` and `val_psnr`);
  `generate --image IN --out OUT.png`; locally and on a server.
- Text about an image: `new join( image 3x32x32 64:patch:k=4 + text 40
  64:embed ) 64:attn=prefix 96:out` (`help new join`); `train`, `test` and
  `--val-file` on a CSV of `image` (PNG paths from the CSV's folder) and
  `text`; `generate --image FILE [TEXT]`; `trace --image FILE --text TEXT`
  and `trace --sample N --data FILE.csv`. On a server the CSV goes with every
  image it names that the server lacks (hashed here; a second run sends
  none), and `generate --image` sends the image; `-m MODEL datasets upload
  FILE.csv` sends an image model's CSV the same way. In a shell, quote the
  join (`'join( ... )'`): one argument may hold all its words. `--resize`
  fits an image of another size (aspect ratio kept, the rest its edge
  colour) instead of refusing it, here and on a server.
- `help quoting`: the shell's rules for quotes and backslashes.
- A block's attention mode in `new`: `64:attn=causal` (the default),
  `64:attn=full` (every position sees every position, e.g. an image's
  squares after `patch`) and `64:attn=prefix` (an image's squares see one
  another; the positions after them see them and the positions before
  them). Saved with the model and shown in its summary (`block 64
  attn=full`) and in `new --explain`, locally and on a server; a model with
  full blocks cannot `generate` or `train --sample`, and says so.
- `models grow [NAME] --add N [--as NEW]`: N Transformer blocks after the
  last, each passing its input through, so the model computes what it did
  and training goes on from its level (the old weights keep their optimizer
  state); a new version, or a new model with `--as`. Locally NAME is a file
  (default `-m`). The summary shows the new blocks and parameters.
- `train` on a server cuts data larger than the server's limits into parts
  and trains them as a plan of stages (`--no-split`: one job as before);
  `train FOLDER` trains its files; `--stages` has no 64-file limit; the plan
  summary says how the data was cut. The stages share one learning-rate
  schedule, and their versions go on from the model's last `@stageN`
  (`help plans`).
- `--accumulate N`: an update from N batches; the result line shows the
  effective batch.
- `train --sample TEXT [--sample-length N]`: a continuation after each
  epoch, here and on a server; `jobs show` and `status` show it.
- `test --batch N`: evaluation in passes of N rows, here and on a server;
  without it, passes that fit the memory (a large model's test was killed).
- `D:patch:k=K` in image models: the squares of an image as a sequence for
  Transformer blocks (`help new image`).
- `jobs wait MODEL`: the model's plan in one live line (the stage, its
  progress and loss, the time left for the stage and the plan) and a line a
  stage as it ends.
- `models copy SRC DST`: a model or a version (`NAME@stage15`) as a new,
  trainable model; locally SRC and DST are files.
- `jobs show` and `status` say when a job resumed after a server restart,
  and a job's stage in its plan.
- `--stages` prints the plan when it is queued, and a `--val-file` is every
  stage's.
- The progress line shows the phase: training, then validating, then saving.
- `--checkpoint-every` takes minutes (`30m`, `2h`) and works locally; every
  30 minutes by default, also within an epoch.
- `generate` says at the start when the text goes past the context window.
- `jobs prune [--older-than AGE] [--model M] [--tag T] [--state S]
  [--dry-run]`: finished jobs deleted now, and the batches they leave empty.
- `jobs show` lists a running importance job's finished groups; `jobs
  output ID` prints an importance job's ranking (running or cancelled: of
  the groups finished).
- `show sample N --data FILE` takes the column and window options and
  prints the window raw, scaled and normalized.
- Several bce outputs: each one's validation accuracy after training (the
  kept epoch's, in the history too as `val_output_accuracy`) and each one's
  accuracy in `test`, locally and on a server; the accuracy is their mean.

#### Fixed

- In the shell, `\"` inside double quotes is a double quote:
  `generate "\"Hi,\" she said."` no longer fails with "generate takes one
  text to continue". Single quotes keep everything as written.
- `jobs wait` on a job that has already finished prints the job's own time,
  not `0.0s`.
- `jobs cancel A B ...` cancels every job given, not only the first: each
  one is reported (a refused one with the server's reason), then "N of M
  job(s) cancelled". A job already cancelled (by an earlier one's cancel on
  its model, say) is reported so and counts as cancelled; the exit status is
  non-zero only when a job given is still queued or running afterwards, or
  not found. `--json`: `jobs`, `cancelled`, and each cancelled job's `job`
  under its id.
- `jobs retry A B ...` and `batch show|cancel B1 B2 ...` act on every id
  given the same way, not only the first: each one reported, then "N of M
  job(s) retried" or "N of M batch(es) shown|cancelled"; non-zero when one
  was refused. `--json`: `jobs` or `batches`, and `retried`, `shown` or
  `cancelled`.
- The smoke test's random input no longer holds `!`: a line starting with
  one ran the rest through the system's shell, which could leave an empty
  file with a random name in the checkout.
- A window option (`--series`, `--window-scale`, `--scale-columns`,
  `--scale-only`, `--window-rows`, `--stride`, `--horizon`, `--scale-ref`,
  `--scale-targets`, `--val-window-rows`) without `--window` is an error
  naming it; it was ignored without a word.
- `~/` and `@~/` in paths, also quoted and in list files.
- `status MODEL` shows only the current model's jobs.
- Ctrl-C during `generate`, here or on a server, stops the generation and
  comes back to the shell.
- `predict --data FILE --inputs SPEC` on a server failed when the file had
  other columns; they are ignored, as here.
- The per-output AUC after training was the last epoch's, not the kept
  epoch's.

## 2.1.0 — 2026-12-13

### Release notes

**New**

- `import` reads GGUF (float and quantised), PyTorch `.bin`, ONNX and
  safetensors weights, locally and on a server; `chat` works with any text
  model, in its own turn format, on the CPU, the GPU and a server.
- Every view (`trace`, `step`, `gradcheck`, `show attention`, `compare`)
  works for every text model, BPE tokenizers included.
- `generate --out FILE` and `--run CMD`; `! COMMAND` in the shell; named
  models (`new ... --name NAME`); `train A B C --stages`, job tags and
  `status`; presets as files you own.

**Changed**

- Short by default: the result, with the details behind `--verbose`,
  `--full` and `--explain`; `--json` prints one object per run; a remote
  run says once where it runs (`=> server HOST:PORT (profile)`).
- Every layer is written `NUMBER:type:option=value`, and text and
  time-series models layer by layer; an older form is refused with the
  same command written the new way.
- `help new` is short; `help new numbers|image|series|text` gives a
  type's layers and options.
- A Transformer block has one head per 64 of its width by default; a run's
  warm-up and end rate are shares of the run, unless the run sets them
  (`train --warmup N`, `--min-lr X`).
- Every new model starts from random weights unless `--seed N` is given.
- `generate "TEXT"` replaces `--prime`; `import` replaces `import-gpt2`;
  `--out FILE` replaces `trace --json FILE` and `show weights --csv FILE`.

**Fixed**

- Large uploads no longer stall on a busy 2.1 server; every command works
  on a server; `predict` of a model whose output has several rows.
- `show device --full` names the protocol version the program and the
  server speak (1.1 between 2.1 sides, 1.0 with a 2.0 server), and the
  program's own when local.

**Upgrading**

- Transformer blocks of width 128 or more written without `heads=` now
  get more heads, one per 64 of the width (256 → 4); the parameter count
  is the same, and stored models keep the heads they were saved with.
- 2.0 programs and servers can still stall on uploads to a busy disk:
  the fix needs both sides at 2.1.
- The protocol is 1.1: 2.0 and 2.1 programs and servers still talk to
  each other, and what 2.1 adds is announced as capabilities.
- Scripts that read `--json` follow its new shape (docs/JSON.md, "Changes
  from 2.0.0").

### Every change

Short by default: the result, with the details behind `--verbose`, `--full`
and `--explain`.

- **`show device --full` and the protocol:** on a server its `Server:` line
  gives the version both sides agreed on in the handshake (the smaller
  minor of the two, PROTOCOL §5.4), with `(this program speaks 1.1)` when
  the server's is older; it said the server's own, "1.0" even between 2.1
  sides. Locally a `Program:` line gives the program's version, its
  protocol and its library. `--json`: `protocol`.

#### Changed

- **The sanitizer build at `-O1`:** `NMZ_SANITIZE` compiles with `-O1 -g`
  and the frame pointers, the library's level there.
- **`help new` is short:** the general form, one example per type of
  network and how to get more; `help new numbers|image|series|text`
  gives that type's layers and options, then the options of every type.
  Every example runs as written, and a test keeps every help page well
  below the length a C compiler must accept in one string.
- **A Transformer block's heads: one per 64 of its width by default**
  (the library's rule: the most heads up to width/64 that divide the
  width; 256 → 4, 384 → 6, 160 → 2 of 80, below 128 one head), instead of
  one head; `:heads=H` still chooses (H heads of width/H). `:head_dim=K`
  without `:heads=` gives width/K heads of K (`256:head_dim=32`: 8 heads
  of 32; before, one head of K), and a width K does not divide is an
  error; both given are used as written. `new --explain` tags the block's
  heads `[yours]` when `:heads=` or `:head_dim=` is written and says
  which rule chose them. The presets name their heads and do not change.
- **The schedule follows the run:** `--warmup` and `--min-lr` (and the
  settings `warmup` and `min-lr`) take a share of the run, `5%` and
  `10%`; a Transformer text model gets both from `new`, so `train --lr
  0.003` ends its cosine at 0.0003 and warms up over 5% of the run's
  updates (before: the end rate and warm-up `new` stored, 0.0001 and 10
  batches without data). `train --verbose`, and now `train --explain`,
  print the schedule the run follows in batches and as a rate, locally
  and (from the job) on a server. char-gpt and arabic-gpt write
  `--min-lr 10%` (the same end rate at their own rates). A value given
  for the run (`train --warmup 7 --min-lr 0.0002`) wins over the shares,
  locally and on a server; the shares apply when nothing is given.
- **`chat`'s agent prefix ends without a space:** `help chat`, the README
  and the guide write `chat-agent "Assistant:"` and say why: a BPE model
  such as GPT-2 begins a word's token with its space, and after
  `"Assistant: "` its answers degenerate.
- **`show` of a model on a server** names it there, with its server,
  project and version, and its saved versions (`NAME@LABEL`); it said
  `Network (not saved yet)`.
- **Names for models:** `new ... --name NAME` makes a named model
  locally and on a server. On a server it is a model of the server's store
  from the start (before, a profile or server whose `save` was `client`
  made it a client model); locally the model is written at once to
  `NAME.nmz`, and `save` writes it there again. A name that is taken is
  refused unless `--overwrite`. `models rename OLD NEW` (on a server with
  `model-rename`) gives a model and all its saved versions the new name
  (`OLD@stage1` becomes `NEW@stage1`) and keeps them in the server's store:
  a client model becomes a named server model, with no download. `save`
  is still the only command that downloads a model.
- **`--detach` waits until the job has started, and reports a failure at
  once:** the command returns once the server has read the model and the
  data and started the job (not when its work is done), or at once with the
  reason when the job waits for something the server names (a job ahead on
  its model, a pause, the GPU, a limit). A job that fails while it
  prepares (data that does not fit the model, a missing file) is printed
  then, with its reason, and the command fails; before, it said the job
  was queued and the failure showed only in `jobs show` or `jobs wait`.
- **`jobs wait` shows the job's progress:** on a terminal, the same live
  line as an attached `train`, updated in place, for every job type: a
  training job's epoch (and how far into it), loss, validation loss and
  time; a predict job's rows; an importance job's passes; while it is
  queued, why. Then the same final line as before. `jobs show ID --follow`
  is now `jobs wait ID`. A cancelled job's end no longer ends in ": ?".
- **Every view for a model that reads tokens:** `trace`, `step`,
  `gradcheck`, `show attention`, `compare` and `show vocab` work for BPE
  models (SmolLM, GPT-2), locally and on a server, CPU and GPU, showing
  tokens where a character model shows characters (a space as `␣`, a byte
  that is no whole character as `\xNN`; a heatmap's column headed by its
  token's first letter). Before, `trace`, `step` and `gradcheck` refused
  them and `show attention` found no heads in a Llama-family model. `show
  vocab` lists a tokenizer's tokens (`--json`: each token's bytes in hex);
  `show attention --json` names the count `tokens` for such a model.
- **`step`, `gradcheck` and `trace` are checked before they allocate:** the
  same up-front memory check as `train`, on the CPU and the GPU; refused
  with what they need and what is available. That check, and those of
  `show attention`, `show gates` and `compare`, plan each view's own
  passes from the layers' memory reports (the library's memory test: within
  5 % of the measured peak, on the CPU and on the GPU's memory): before,
  passes that fit were refused (on a GPU capped at 791 MiB, `compare` on
  SmolLM-135M asked for 1.2 GiB; it needs 788.6 MiB).
- **A server's idle memory never refuses a view or a job:** before a
  refusal for memory the server gives back what it keeps idle (the GPU
  states of requests that ended, the cached models no request uses) and
  looks again; an open chat session and a running job keep theirs.
- **`trace` and `step` record what they print:** the pass keeps the values
  its view prints and nothing more (of each weight's update, the rows the
  table shows; all of them with `--full`), locally and on a server; the
  output is the same, byte for byte. `--out FILE` still records every
  value. SmolLM-135M's `trace` over 15 positions: a peak of 2,657 MiB
  instead of 6,953 MiB, in 6.8 s instead of 47 s (with the GPU: 2,972
  instead of 7,268 MiB).
- **Loading for `generate`, `chat`, `predict`, `test` and the views holds the
  weights only:** training's gradients and optimizer state are allocated
  when training starts, and a model file's optimizer state is read back
  then.
- **Dataset uploads stream:** a dataset file is hashed and sent in pieces,
  never whole in memory, and resumes where the server's copy stopped.
  Uploading a 1 GiB text file: a peak of 165 MiB instead of 2.0 GiB, in the
  same time. Its SHA-256 always goes with it, so a file that changed after
  it was hashed is refused by a 2.1 server instead of stored.
- **A Transformer's `trace`, `step`, `gradcheck` and `compare` differ from
  2.0.0's in the last digits:** the library's reference attention gradients
  round a score row once, the more exact form, where 2.0.0 rounded it twice
  (the library's changelog). The other commands are unchanged on the GPU
  and with the default fast CPU kernels; with `--cpu-kernels reference` a
  Transformer's training differs in the last digits too.
- **`trace`, `step --verbose` and `compare` of a server's model are made
  there:** the program sends its sample and choices, the server makes the
  pass and the library's views, and only the printed lines come back (a
  256-unit LSTM over 4 characters: 18 KB instead of 49.7 MB); `compare`'s
  numbers are computed there too. The output is the same as for a local
  model, and the remote trace now has what the local one had (how far the
  gradient reaches, the attention's input gradient). The views are the
  library's, here and there: `show gates`, `show attention` and `show
  weights` print through them too. `--out FILE` still writes every value.
- **`save` from a server streams the file:** the model is written to
  `FILE.part` as its pieces arrive (the program's memory does not grow with
  the model) and named `FILE` once its SHA-256 matches. A download that
  broke off goes on from `FILE.part`, in the same run or a later `save`; a
  part of another version is found by the hash and the model downloaded
  again from the start.
- **`load FILE` on a server streams the file** as it is read, as `import`
  does with its files: uploading GPT-2's 476 MiB model, the program holds
  7.6 MiB at most instead of 493 MiB.
- **A server's model is described without room for its values:** its
  structure is read as a structure-only net (the library's streaming
  reader), and the values `show weights` asks for are given memory as they
  arrive.
- **No fixed memory limits:** a model, training or a dataset that does not
  fit in the memory available is refused before anything is allocated,
  saying what it needs and what is available (locally and on a server);
  `show server` gives the server's memory available instead of a job's
  dataset limit.
- **Work runs where the model is:** `show gates` and `show attention` of a
  server's model are computed on the server (its device) and only the
  numbers come back, printed as for a local model; without `--text` or
  `--data` they use the model's training data there, as a local model's
  file is used. The whole-model download behind them, kept per version, is
  gone: `save` is the one command that downloads a model. A server without
  the capability `model-structure` is refused instead of sending the whole
  model to show it.
- **The storage quota is the only limit on what is stored:** `show
  storage` lists the use by kind (models with every version and client
  models, datasets, jobs, unfinished uploads, files kept for an import)
  and the server's free disk; the setting `max_upload_mb` is gone from
  `settings` and `help`. An upload that does not fit the quota is refused
  before it starts, with the size, the use and what is free.
- **`import` works on a server:** the files the import reads (the weights,
  `config.json`, the tokenizer's files, an ONNX file's external data) are
  sent in pieces that resume after a lost connection, and the server imports
  them into a model (`--name NAME`, default the folder's or file's name;
  `--overwrite`): the same model as a local import, byte for byte. A file
  the server holds already is not sent again. Files are hashed in pieces
  now (a model's weights need not fit in memory to be sent).
- **A shipped preset you never edited follows the program:** the presets
  folder's marker records the SHA-256 of each shipped preset as written
  there, so an unedited copy is updated when a newer program ships another
  version (one line says so), an edited one is kept (`preset show`, `preset
  list` and `new --preset` say in one line that another version ships), and
  a deleted one stays deleted. `preset restore NAME` restores one. `--json`
  `preset list`: `newer_shipped`.
- **`chat` works on a server too,** the same conversation as on this
  computer: `set chat-user`/`chat-agent` store the format with the
  server's model, and the turns run in a chat session there that keeps
  the model's attention cache, so a turn encodes only its new text. Locally
  too the cache is now kept between turns, and the answer is printed as it
  is generated. `--json`: each turn's `cached` positions.
- **`chat` runs on the GPU** with `set device cuda`, locally and on a server
  (there, without `set device`, on the server's default device): the model
  and its attention cache stay on the GPU between turns. On a server the
  session holds the GPU until it ends, and `show device` counts the chat
  sessions holding it.
- **Training settings are visible and editable:** `show` lists the main ones
  (optimizer, lr, schedule, batch, epochs, loss) and `show --full` all 24;
  `set lr 0.005 batch 16` stores them with the model (locally and on a
  server), while `train ... --lr 0.005` changes that run only; `preset show
  NAME` lists the settings its model gets. Every setting of `set` is a word
  and its value: `set device cuda`, `set normalize zscore`, `set lr 0.005`
  (the `set --lr` forms are gone). `--json`: `training`.
- **Every layer is written `NUMBER:type:option=value`:** `64:embed`,
  `8:conv:k=3:stride=2:pad=same:relu`, `8:pool:k=2[:avg]`, `64:bn`,
  `64:dropout:rate=0.1`, `'16:res(16:relu,16)'`. The number is what the
  layer outputs (units, filters, a width) or the width (channels) it keeps,
  and `new` refuses a kept width that differs from the one reaching the
  layer, naming the layer that set it (`16:pool: the layer keeps the
  channels it receives, 8 (from 8:conv); write 8:pool`). `flatten` and
  `dense:N` are gone (a flatten is inserted before a dense layer after
  maps). An older form is refused with the whole command in the current
  form. The shipped presets, `help new`, the docs, the examples and the
  benchmark scripts use the new forms; a preset file copied by an earlier
  2.1 development build is refused the same way (`preset restore` writes
  the shipped ones again).
- **Ctrl-C during local training stops after the batch** and keeps the model
  as it is: one line says where (`Stopped (Ctrl-C) after batch B of N in
  epoch E`), a one-shot command saves it to `-o FILE` and exits 0, the shell
  keeps it in the session and goes on; `--json`: `interrupted: true`. A
  second Ctrl-C ends the program at once. (Before, the first Ctrl-C ended
  the program and the run was lost.)
- **Docs: `.nmzd` for large series,** with read times: 863,951 rows of six
  price columns, 1.00 s from CSV, 0.09 s from `.nmzd` (`pack --f64-columns
  auto`, the same windows); `docs/USING-NEUROMZ.md`, section 3.
- **Presets are files you own:** `new`'s arguments, one per line, with `#`
  comments giving the reason for each choice, in the presets folder next to
  client.conf. Six ship with the program, written with a number on every
  layer — `mnist-mlp`, `mnist-cnn`, `cifar10-cnn`, `names-lstm`, `char-gpt`,
  `arabic-gpt` — and are copied there the first time a preset is needed;
  edit, delete or add your own. `preset list|show|save|delete|restore`
  (`restore`: the shipped ones again). `new --preset NAME [options]` builds
  one, locally or on a server (the arguments are sent). Removed:
  `cifar10-vgg`, `names`, `names-gpt`, `char-rnn`, `char-lstm`,
  `arabic-text` (their layers are written out in the README). `mnist-mlp`'s
  hidden layer is relu, as its description always said (the built-in preset
  built tanh).
- **`chat` works with any text model, in its own turn format:** a user
  prefix and an agent prefix stored with the model (`set chat-user TEXT`,
  `set chat-agent TEXT`, or `new ... --chat-user TEXT --chat-agent TEXT`;
  `\n` is a newline). Each turn is user prefix + line + newline + agent
  prefix; the answer ends at the model's end text, the next user prefix or
  its length. Character models chat as BPE models do. The built-in
  "User:/Assistant:" format is gone: a model without the prefixes is
  refused, with the `set` command to run; `show` prints them; `--json`
  turns are `user` and `agent`.
- **Every new model starts from random weights** unless `--seed N` is given
  (numeric and image models used seed 42); `--explain` shows the seed as
  `[random]`, and `--seed` with it makes the same model again. `reinit`
  without a seed draws one too (locally and on a server) and prints it.
- **Time-series models are written like text models:** `new 64x4 32:proj 32
  32:heads=4 32:last 1:linear` (the steps and features, an optional `N:proj`
  with the positions, a block per number, `W:rnn|lstm|gru`, `W:last` or
  `W:mean`, then the dense head) replaces `proj:32 pos:learned:64 block last`;
  an old command is refused with its new form.
- **Text models are written layer by layer:** `new text 320 embed:64 64 64
  96:out --length 120 --end "_agent_done_"` (the length, embed, a block per
  number, `W:rnn|lstm|gru`, and the output whose number is the vocabulary's
  size) replaces `embed:64 pos:learned:1024 block:heads=4 ln vocab:tied`; an
  old command is refused with its new form; `new` prints one line, `text 320
  -> embed 64 -> block 64 -> block 64 -> out 96   (126,816 parameters)`. The
  vocabulary is printable ASCII and newline by default (`--vocab FILE`: a
  file's characters; `--data` is gone from `new`); without `--seed` a text
  model starts from new random weights.
- **`generate "TEXT"`** continues its first argument (`--file FILE` for a
  file; `--prime` and `--prime-file` are gone). The model stores its length,
  temperature and end text (`new --length --temperature --end`, `set length
  N`, `set temperature X`, `set end TEXT`); `generate`'s options change them
  for one run. There is no default length any more; the default temperature
  is 0.7; `--end TEXT` is a text (it was a flag); `chat` and a server's
  `generate` follow the same rules.
- **`--version`** prints `neuromz 2.1.0`; `--version --full` the builds.
- **Global options anywhere** on the command line, `--` ends them; `CMD
  --help` is `help CMD`. `trace --json FILE` and `show weights --csv FILE`
  are `--out FILE` now (`--json` is global only).
- **`--json` prints one object per run**: `ok`, `server`, `model`, `steps`,
  `error` (docs/JSON.md); no `output` text or `messages`; `--jsonl` for
  streams. Every command has fields.
- **Remote runs** print one line, `=> server HOST:PORT (profile)`; the
  upload and computed-on lines with `--verbose`.
- **`-m FILE` against a server** uploads the file only when the server does
  not hold that exact file already (no new version of an unchanged model).
- **A command an older server cannot do** is refused, naming the
  capability it lacks; `--profile local` runs it here.
- **`help`** lists the commands by group, one line each.
- **`new`** prints two lines (layers, parameters); `--explain` the reasons.
- **Training** shows one progress line on a terminal and a one-line
  summary; `--verbose` the 2.0.0 output.
- **`show server`** for a user: version, role, storage, your limits;
  **`show device`**: the device and whether it is ready (`--full`: all).
- **`--out FILE`** prints one line (`trace -> t.json (4.4 KB)`); a trace
  file is one JSON object.
- **Errors** say what to do on a `hint:` line; file errors name the
  absolute path; `test 1 1` points to `predict 1 1`.
- **`import FILE|DIR`** replaces `import-gpt2` (removed): the format and the
  architecture come from the files.
- **A text model trains on items and CSV rows as sequences of their own**:
  `train FILE.csv` reads the `input` and `output` columns (`--inputs NAME --targets NAME` for
  others), every row from position 0 with only the output counted in the
  loss; one-item-per-line text is a sequence per line; the last piece of a
  running text is no longer dropped; the validation rows of items and rows
  are taken at random, and `train` says how many train and validate.
- **`step`** prints two lines: the step, the loss before and after, the
  update's size; `--verbose` the whole trace. One step counts as
  one backward pass (it counted two on a sequence model).
- **bce:** a sigmoid output before bce is refused; `trace` describes bce
  on logits; accuracy counts each output, with a line per output after
  training.
- **Jobs:** real counts in `train --json` for server jobs; `jobs list`
  shows real progress (`-` before a job computes); following a job waits
  until it ends, and Ctrl-C detaches with how to follow it again.
- **`train A B C --stages`** queues one training job per file on the model;
  **`status [MODEL]`** shows each stage: done, running with the time left,
  or waiting. **`--tag T`**, `jobs list --tag T` and `jobs show ID
  --follow`. Each stage saves a read-only version, `MODEL@stage1` ...
  (or `--as a,b,c`; `train --as LABEL` for one job), and every command that
  takes a server model takes `NAME@VERSION`, while the model trains.
  `jobs queue` lists the waiting jobs in the order they start; `jobs pause
  ID`, `jobs resume ID` and `jobs move ID --first|--before ID2`.
  `train --checkpoint-every N` on a server saves `MODEL@checkpoint`; with
  bce outputs and validation, `train` prints the AUC per output; `jobs show
  ID --json` has every epoch as `history`. `show storage [--detail]`
  is what you keep on a server against your quota (nothing is deleted by
  itself any more); `user quota NAME MB` for admins; a file the server
  holds already under another name is not uploaded again.
- **Training warns** once each about dead relu units, a constant output
  and huge pre-activations; `--val-file` is repeatable.
- **The shell completes file names with Tab** and edits its line
  (arrows, Home/End, history with Up/Down), with a small editor of its
  own.
- **`show importance`** says how long it will take, takes `--sample N`,
  keeps the finished repeats when stopped (Ctrl-C, or `jobs cancel` of a
  job), and gives each target's 95% interval.
- **`save` resumes a download that broke off** and `models list` names the
  job that made a model; `jobs wait` prints `train`'s one-line summary;
  the packages ship the data scripts, and the error names them.
- **`predict --out FILE.nmzd`**; **`pack --f64-columns digits`** and
  why each column is float64 with `--verbose`; **`show sample` of a
  `.nmzd`** without a model.
- **`NEUROMZ_TIMING=1` with `--json`** puts the timings in the object;
  `help exit`; `predict --data` without `--targets` reads the inputs
  only; `trace --out FILE --no-weights`; empty and `nan` CSV
  cells are missing numbers, refused by training with their place.
- **`step` prints one line:** `step N done in T s, loss A -> B`.
- **`new text ... --vocab ascii`:** printable ASCII and newline as a fixed
  vocabulary; another character is refused at training with its line and
  column.
- **`\n` and `\\` in every text option** (`--prime`, `--text`, `--stop`,
  `--say`), and **`generate --escape`** to print a text on one line for the
  next `--prime`.
- **`step`, `gradcheck`, `compare`, `reinit` and `set` run on a server**:
  `step` and `set` change the model's current version in
  place, `reinit` makes a new one, and they wait while a training job of
  the model is queued or running; `compare` names models on the server.
  Only `chat` and `import` stay local. `train FILE.csv` on a text model
  works remotely too.

#### Added

- **`generate --out FILE` and `--run CMD`:** `--out` writes each result to
  FILE instead of the screen (with `--continuation`, only what follows the
  prime), making its folders; with `--count N` above 1 the name must hold
  `{n}`, the result's number (1..N). `--run` runs CMD after each result
  through this machine's shell, also when the model is on a server, with
  `{out}` (the file) and `{n}` replaced; a failing command is reported with
  its exit code and the next result goes on (the run then exits 1).
  Neither is stored in a model or a setting. E.g. `generate "table"
  --count 10 --out data/generated/table-{n}.txt --run "python3
  scripts/convert.py {out}"`. JSON: `outputs` (`n`, `file`, `run_exit`).
- **`! COMMAND` in the shell** runs COMMAND through the system's shell on
  this machine (never on a server), shows its output and, when it is not 0,
  its exit code, which counts as a failed command for a piped script.

- **Any size on a server (protocol 1.1, `large-messages`):** a request
  larger than the server's frame goes as a stream, and so does an answer
  larger than the program's: `trace` and `step` of a long text, `predict
  --rows` with a row (or its answer) larger than a frame, one row a
  request, `generate --file` with a prime past 4 MiB, `show gates` and
  `compare` over long texts give the same output as locally. `trace` and
  `step` send a text model's targets as token or character ids (a SmolLM
  trace of 132 tokens: 528 bytes instead of 26.0 MB of one-hot rows); before,
  a trace past about 21 tokens was refused by the server.
- **`import` reads quantised GGUF files** (dequantised to float32, said in one line).
- **`show` names a tokenizer's digit rule** when it is not the default (imported models).
- **`import` reads GGUF, PyTorch `.bin` and ONNX weights** too, and decoders with RMSNorm, rotary
  attention and a gated feed-forward.
- **`datasets derive NEW --from OLD --columns-file FILE`:** a new dataset on the server with columns added or replaced.
- **Collapse warnings from server jobs**, printed once each as local training prints them.
- **`batch create --jobs N`:** a batch the server cannot take whole is refused, saying how many jobs fit.
- **Several `--val-file` against a server:** each is uploaded and the server joins them.
- **`models delete NAME`** removes the model with its saved versions; `models delete --latest NAME`
  goes back to the newest version; `NAME@LABEL` deletes one version.
- `--verbose`, `--full`, `--explain`, `--jsonl`; `version`; `help options`.
- `~/` in shell arguments; a coloured prompt (not with NO_COLOR).
- `--profile local` without a `[local]` profile.
- `tests/json_contract_test.sh`, a ctest on Linux and Windows (Python 3 checks each object; without
  one the test says so and is skipped).
- **`tests/ctrl_c_windows.ps1`** (a ctest on Windows): Ctrl-C as a console delivers it, which Git
  Bash cannot send to a native program: `show importance` keeps its finished repeats, local
  training stops after its batch and saves the model as it is to `-o FILE` (in the shell: keeps it),
  a second Ctrl-C ends the program, `jobs wait` detaches and says how to follow the job again;
  `cli_smoke.sh` checks training's Ctrl-C with SIGINT on Linux and macOS.

#### Fixed

- **`--json` is valid UTF-8:** a byte that is not part of a character (a
  generated text that stops inside one, as a byte-level BPE model's can) is
  written as U+FFFD; it was copied as it was, and a JSON parser refused the
  line.
- **`train --verbose` with several `--val-file`s:** the validation line
  names every file; a list longer than 300 characters was cut short.
- **The shell's line editor and long commands:** a command longer than the
  terminal's width is drawn once, over as many rows as it takes; before,
  each key redrew only its last row and left copies of the prompt above.
  Editing in its middle, Home, End and the history move over the rows. A
  resize while typing (SIGWINCH; the console's size on Windows) reads the
  width again. Each character takes its display width: two columns for CJK
  and other East Asian wide characters, none for a combining mark; the
  prompt's colour codes take none. `TERM=dumb` reads a plain line. The
  prompt starts on a row of its own: the last line of a command's output
  that does not end in a newline (`! type FILE`, `generate --run`) stays on
  the screen; the prompt had been drawn over it.
- **`predict --rows` and `predict --data` with a model whose output has
  several rows** (a dense layer on `[H, W]` inputs) printed numbers from
  uninitialised memory after the first samples; the library's batch
  prediction now takes every row (also in 2.0.0). A server's `predict
  --rows` was right; its predict jobs had the same fault.
- **`generate --count N` on a server names each passage by its seed**
  (`--- seed 3`, and `seed` in `--json`), as locally; it said
  `--- text 1`. The passages were already the same.
- **Large uploads no longer stall on a busy server:** sending a model or a
  dataset waits while the server shows it lives, and gives up only when
  nothing goes out and nothing comes in for 10 s. A server writing an
  upload to a disk that holds back writes reads nothing for seconds; the
  program gave up after 10 s ("sending to … stalled") and the upload had
  to be started again. A 2.1 server sends PING while it is held; with a
  2.0 server an upload can still stall on such a disk.
- **Every command works on a server** (checked command by command, locally
  and on a server): `show gates` and `show attention` fetch the whole model
  and give the same output as locally (they were refused); `options`, which
  `help` lists, is a command (it was unknown); `release` in local mode says
  it is a server's command; `help` lists `preset`; `show sample` exits 1
  when it cannot predict (it printed the error and exited 0).
- **The dead-unit warning counts relu units only** (the library's count):
  `16:relu:he 8:leaky_relu=0.05` warned "N of 24 relu units" — the 8
  leaky_relu units were counted, though they never die.

- **Windows: a file pattern matches as on Linux.** `train "data\*.csv"` also took `x.csv1`
  (Windows' own wildcards read `*.csv` as every extension starting with csv) and `.hidden.csv`;
  `[set]` matched nothing. Names are now matched as POSIX `glob` does: `*`, `?`, `[set]`, a
  leading `.` only for a pattern that starts with one; letters in either case.
- **Windows: `~/` and `~\` with USERPROFILE** in Tab completion (it read HOME), and the expanded
  path has one kind of separator: `C:\Users\me\x.nmz`, not `C:\Users\me/x.nmz`.
- **Tab completion lists no `.` and `..`,** and a folder is completed with the separator the
  word already uses.
- **The GPU memory line after training is printed once** (twice with `--verbose`).
- **`--json` of a training on a server has its `val_accuracy`** (it was always null).
- **`predict --data` on the GPU keeps the inputs there** (the library's
  `nmz_net_predict_dataset`: a windowed file's windows are cut on the device),
  with the same numbers: 863,951 windows of a small forecaster in 0.52 s of
  computing instead of 0.92 s.
- **Local `chat` computes on the device asked for:** it ran on the CPU
  whatever `--device` or `set device` said. SmolLM-135M, three turns of 128
  tokens: 3.7 s on a GTX 1660 Ti instead of 18.8 s on the CPU.
- **`show sample` on a server exits 1 when the server's prediction fails,**
  with the server's message only (it printed an empty `error: predict:`
  after it and exited 0).

## 2.0.0 — 2026-12-02

The first release of the `neuromz` program in its own repository. NeuroMZ
1.0 (2017) was a beginner's project; 2.0.0 is a complete command-line tool
on the NeuroMZ 2 library. The main changes since 1.0:

- **Commands that explain themselves:** `new`, `train`, `test`, `predict`,
  `generate`, `show`, and `trace` / `step` / `gradcheck`, which print every
  number of a pass with its formula; an interactive shell that also reads
  scripts; `--json` output and stable exit codes for scripts and agents.
- **Models:** dense nets, CNNs, RNN / LSTM / GRU, Transformers and GPT-2,
  from one-line layer specifications; CSV and `.nmzd` data, windows from
  series, text tokenizers.
- **Remote mode:** the same commands on a `neuromz-server` (a GPU box),
  with profiles, tokens or passwords, projects, jobs and batches.
- **Devices:** the CPU (fast kernels, OpenMP) and an NVIDIA GPU through
  the CUDA module, loaded at run time when it is next to the program.
- **Packages:** one per system with everything, the GPU's part included
  (`neuromz-2.0.0-linux-x64.tar.gz` for Ubuntu 22.04+ and Debian 12+,
  `neuromz-2.0.0-windows-x64.zip` for Windows 10 and 11): the same program
  uses an NVIDIA GPU when it can and the CPU otherwise.
- **Packaging fix:** `dist/package-windows.sh` sets `pipefail`, so its CUDA-import check no longer always fails (tested by `tests/package_checks_test.sh`).
- **Package tests:** the Windows QUICKSTART check no longer compares `--version`'s build ids, and every packaging check is tested both ways, on correct and broken builds.

The version numbers 2.0.0, 2.0.1, 2.1.0, 2.2.0 and 2.3.0 in the entries
below were development snapshots, withdrawn on 2026-11-28
(see [`docs/DESIGN.md`](docs/DESIGN.md)); the entries dated after that
are the development of this release.

### One program for the CPU and the GPU; the guard's 6769 — 2026-12-01

- **The program links nothing of CUDA**:
  `-DNMZ_CUDA=ON` also builds the CUDA module (`neuromz_cuda.dll`,
  `libneuromz_cuda.so`) next to the program, which loads it when it first
  uses the GPU: from next to itself, or from client.conf's new
  `cuda_module` (its file or its folder). Without it the program computes
  on the CPU (`device: cpu [auto] no CUDA module, using the CPU`) and
  `show device` says what is missing and how to add it. A module of
  another version is refused with both ABI numbers.
- **The isolation guard never lets port 6769 through**: 6769 is a real
  server's port (on a machine that runs one, `127.0.0.1:6769` is that
  server), and a test server always takes a random one, so a script that
  put 6769 in `NMZ_TEST_PORTS` by mistake is refused. Tested by
  `tests/isolation_test.sh`.
- **Lazy windows train faster on the GPU**:
  cut on the device, the same weights.

### One package per system — 2026-12-02

- **One package per system, with everything**:
  `neuromz-VERSION-linux-x64.tar.gz` and `neuromz-VERSION-windows-x64.zip`
  hold the programs, the guides, the examples, the configurations, the
  CUDA module, NVIDIA's cuBLAS and its EULA. No separate CUDA package: the
  same program computes on an NVIDIA GPU when it can and on the CPU
  otherwise. The packaging and test scripts for both systems are in
  `dist/` (`package-linux.sh`, `test-package.sh`, `package-windows.sh`,
  `test-package-windows.sh`, `quickstart_check.py`, `srvdev-windows.sh`);
  the Packages workflow builds and tests the Linux one in clean
  `ubuntu:22.04` and `debian:12` containers (no GPU, no driver).
- **A machine without a GPU gets one short note**, `device cpu [auto] no
  usable GPU, using the CPU`, in the guides
  and the README; an old GPU or driver is named with what to do.
- `dist/INSTALL-WINDOWS.md`; both INSTALL texts and the README for the
  single package. The third-party notices add the Unicode Character
  Database 15.1.0 (Unicode License v3) and the CUDA parts.

### Linux packages — 2026-12-02

- **Two Linux archives**, built by the new workflow
  `packages.yml` on `pre-release`, tags and by hand, kept 90 days as its
  artifacts: `neuromz-VERSION-linux-x64.tar.gz` (the program, the server,
  GCC's OpenMP runtime in `lib/`, the guides, the examples, example
  server.conf, client.conf and systemd unit, the notices) and
  `neuromz-VERSION-linux-x64-cuda.tar.gz` (the CUDA module and cuBLAS,
  unpacked over the same folder), with `SHA256SUMS`. Built on Ubuntu
  22.04: they run on Ubuntu 22.04+, Debian 12+ (glibc 2.35 or newer).
  `dist/package-linux.sh` builds them anywhere; `dist/test-package.sh`
  runs QUICKSTART's steps from the package's own guide and checks the
  libraries and `show device`, in clean `ubuntu:22.04` and `debian:12`
  containers in CI. New: `dist/INSTALL-LINUX.md` (the package's
  `INSTALL.md`), `dist/client.conf.example`, `dist/THIRD-PARTY-NOTICES.md`.
- The README badges show `master`, the release branch.
- The smoke test's random input is made with `LC_ALL=C tr`: in a UTF-8
  locale macOS's `tr` stopped at the first byte that is no UTF-8, so the
  shell often got nothing and exited 0 (the macOS job failed now and then).

### CI on pre-release and main; the tests run on macOS — 2026-12-01

- **The CI workflow runs only on pushes to `pre-release`, `main` (and
  `master`), on tags and by hand**, never on the dev branches: the local
  checks (`linux-check`) are the gate. A failed job ends with a step that
  writes the failing output as annotations, readable without a sign-in.
- **The smoke test's data are the same under every awk**: its random
  numbers come from a small Park–Miller generator instead of `rand()`
  (BSD awk's `rand()` differs from GNU awk's and mawk's), comparisons in a
  `printf` list are in parentheses (BSD awk took `>=` for a redirection),
  and the early-stopping checks no longer pin the epoch numbers, which move
  with the platform's rounding. `tests/isolate.sh` keeps its `case` out of
  `$( )`, which macOS's bash 3.2 misreads.
- The README shows the CI badge of `main`.

### The Windows check of the model cache and the layout — 2026-12-01

- **The shell skips a UTF-8 BOM at the start of its input**: Windows
  PowerShell 5.1 puts one in front of what it pipes to a program
  (`Get-Content lesson.txt | neuromz --echo`, QUICKSTART's pipe) and into
  every file it saves as UTF-8, and the shell took it for part of the first
  command ("unknown command '\ufeffload'"). The smoke test pipes a script
  that starts with one.
- **QUICKSTART and SERVER checked on Windows** (Windows 11, MSVC 19.52, a
  GTX 1660 Ti): QUICKSTART's build and every command print the guide's
  output; PowerShell has no `<`, so the guide pipes the file in (or lets
  `cmd` redirect it) and names `Get-Content` for `head` and `cat`.
  SERVER.md: the build, the first run, the configuration and the service
  options without an administrator were run there; the GPU section (until
  now untested) shows a GPU server's `show device` and `release`, and the
  model cache's GPU behaviour; on Windows the
  tokens and accounts files are restricted with `icacls` (the server does
  not change permissions, and `%ProgramData%` is readable by every local
  user), and the service starts with `sc.exe`, not `sc` (`Set-Content`).

### Lazy windows, a validation mask — 2026-12-01

- **Windows from the series**: `train`,
  `test`, `test --out`, `predict --data`, `show importance`, `trace` and
  `show sample` cut each window from one copy of the series when needed;
  the same numbers, a fraction of the memory.
- **`--val-window-rows COL`**: the `--val-file`'s own column of
  window ends, so one bar file holds both splits; remotely
  `window.val_rows`.
- `show server` prints the datasets the server's jobs hold and the limit
  for one job's.

### The last 2.0.0 features — 2026-12-01

- **Tests cannot reach a real server**: every script that runs the
  program (the smoke test, the new `tests/golden_probe.sh`, the example
  benchmarks) goes through `tests/isolate.sh`'s guard, which runs it only
  with a client.conf inside the script's own directory naming only the
  script's own test servers; the smoke test stops before its remote checks
  when its server wrote no port. New test `isolation`.
- **A server's model is shown without downloading it**: `show`,
  `show params`, `vocab`, `weights`, `filters`, `sample` and a remote
  trace's printing use the model's structure and the values each view
  prints (GPT-2 small: 1.1 MiB instead of 476 MiB); `show gates` and
  `show attention` ask you to `save` first. Only `save` downloads.
- `show device` says why a server's GPU was released (`release`, or its
  idle minutes) and when; a job's "GPU memory at most" is that job's own.
- **Wording**: a detached job "has succeeded" or "was cancelled" (not "is
  succeeded"); one of something is singular ("1 sample", "1 row",
  "1 number", "1 epoch", "1 group").
- **Every command has its help**: `help models`, `project`, `grant`,
  `revoke`, `user`, `token`, `quota`, `retention`, `settings` and
  `release` printed "No help for".
- A login with no password to be had (no `password_env` variable, no
  terminal) says so alone; it was followed by a misleading "out of memory".
- **The user's files stay the user's**: a warning when others can
  read `client.conf` (it holds tokens); `client.state`, `client.hashes` and
  a downloaded model's temporary copy are written 0600.

### The source layout — 2026-12-01

- **The two largest files split**: `commands.c` into `commands.c`,
  `cmd_show.c`, `cmd_generate.c` and `cmd_train.c`; `remote.c` into
  `remote.c`, `remote_config.c`, `remote_data.c` and `remote_run.c`;
  whole sections unchanged, with the private headers `commands.h` and
  `remote_internal.h`. No change in behaviour.

### The model cache — 2026-11-30

- **The server's model cache, shown**: `show server`
  prints the models the server keeps loaded (count, MiB of its bound,
  hits); a remote `generate` says whether the model was in the server's
  memory or read from its file (and how long that took).

### The Windows check of the 2.0.0 items — 2026-11-30

- **MSVC builds again**: a streamed `generate` reported an
  uninitialized error when it had no client (out of memory, or no
  password); MSVC's C4701 under `/WX` stopped the build. It now says "out
  of memory", as every other call does.
- **The smoke test's GPT-2 checks on Windows**: the continuations are
  compared without the CRs of Windows' text-mode output (they were
  PyTorch's, but none matched); so is the server's streamed text with the
  program's (it failed about one run in three).
- **`datasets upload --json` is valid JSON again**: a file that was
  sent wrote `upload_bytes` and `upload_wire_bytes` loose in the
  `datasets` array; they are now in the file's object, which also has
  `ok`.

### 2.0.0 items — 2026-11-30

- **Generation for a demo**: `generate` streams one text as it is
  produced (locally, and from a server with `generate-stream`), takes
  `--top-p`, `--repetition-penalty`, several `--stop` texts (never
  printed), `--prime-file` and `--continuation`; the shell keeps a
  Transformer's cache between `generate`s (a prime that extends the last
  text encodes only its new part); `--marker TEXT` ends each command's
  output in a piped shell.
- **Compressed uploads**: dataset files go zstd-compressed
  (level 9, a 128 MiB window) to a server with `upload-zstd`, resumable by
  the file's own bytes; the upload line and `--json` (`upload_wire_bytes`)
  say what was sent. `--no-compress`, or `compress = no` /
  `compress_level = N` in client.conf. With `--host` and no `--profile`,
  client.conf's keys above every profile now apply too.
- **`pack --f64-columns SPEC|auto`**: chosen columns, or every column
  float32 cannot hold exactly (prices), kept as float64 in `.nmzd` version
  2; windows from the file equal the CSV's. A version-2 file is not
  uploaded to a server without `nmzd-f64`: the error names the server's
  build.

### The Linux check of the Windows commits — 2026-11-30

- **GCC builds again**: the server's build line (`cli_server_build`)
  failed GCC's `-Wformat-truncation` under `-Werror`; its buffer now holds
  the protocol's longest server name and version and a 48-byte build.
- **The build id of a tree inside another repository**: stamped with
  the enclosing repository's commit; now `unknown`.

### Importance verdicts, build ids, held jobs; the Windows check — 2026-11-30

- **Importance verdicts that hold**: an interval wholly below 0 is
  "below zero (shuffling it lowered the loss ...)", no longer "no
  measurable effect"; one repeat says "no effect", "lowered the loss in its
  one repeat" or nothing, never an interval it does not have. `--json`:
  `verdict` per group; `no_effect` is false for a below-zero group.
- **Build ids**: `--version` prints the program's, the library's and
  the protocol's builds ("SHA DATE"); `show server` the server's and its
  library's, and the capabilities this program uses that an older server
  lacks; every older-server error or note names the server's build, lists
  what it lacks, and the importance note says what `--seed` does there.
- **Held jobs**: a batch's job past the server's queue limits shows
  as `held` with its reason in `jobs list|show`, batch lines and
  `--detach`.
- **`--gpu-driver native|cudnn`**: cuDNN for the convolutions, locally
  (`gpu_driver`, `cudnn_path` in client.conf) and on a server with
  `gpu-driver`; `show device` says which driver runs and whether cuDNN is
  installed, here and on the server. `--cpu-kernels` is in `--help` too.
- Smoke test: `predict --rows` compared through the same filter on both
  sides (Git Bash's sed and grep drop the CR of Windows' CRLF).

### The remaining gaps of a study — 2026-11-29

- **Fast CPU kernels by default**:
  `--cpu-kernels fast|reference`, `cpu_kernels` in client.conf; `show
  device` names them; trace, step, gradcheck and compare always use the
  reference; built with OpenMP threads.
- **`datasets upload FILE...`**: data on the server without a job
  (dedup by SHA-256, the hash cache, resume, globs, @LIST), each dataset's
  name printed and in `--json`; job commands take those names; `help
  datasets`. Against a server with `model-queue`, a second job on a model
  waits for the first instead of being refused.
- **Jobs without waiting**: `--detach` on train, test, predict
  --data and show importance prints the job id and returns (it reached the
  server as an unknown training option); `--queue-batch B` puts the job in
  a batch; `jobs wait ID...` follows jobs to their end (exit 0 only if all
  succeeded), `jobs output ID --out FILE` fetches a predict job's rows,
  `jobs delete ID...`; `batch create|list|show|cancel|delete`; `help jobs`,
  `help batch`.
- **`jobs list --state S` says what it counts** ("N with state S"), and
  progress names its unit: mini-batches, rows, passes; a preparing
  job shows its setup time.
- **`show weights --full` and `--csv FILE`**: every column, every
  parameter at full precision; the help says so.
- **`predict --rows FILE|-`**: many samples in one call, remotely in
  requests split by the server's `max_frame`.
- **The remote "(computed on ...)" line once a session**, none with
  `neuromz --quiet`; `predict`'s output is the same function locally and
  remotely.
- **The training summary**: "Early stop" only when patience stopped
  the run; a run that reached `--epochs` says "(the epoch limit)" and which
  epoch it kept, locally and remotely alike.
- **Fixed: `NEUROMZ_TIMING=1` with `--json`** printed only three steps;
  every step goes to the terminal's stderr now.
- **Fixed: `--host H --token T` used the default profile** too (its token,
  and its name in errors); now only the command line's settings.
- **Uploads resume** after a lost link, from what the server received, and
  a lost link is reported within about 10 s while sending.
- **`show importance`**: `--groups @FILE`, overlapping groups, an
  error for an empty group, the seed of each repeat, the change of each
  target's loss term.
- **Window options**: `--window-scale minmax:LO,HI`, `--scale-only`,
  `--scale-targets M,M,...`, `--window-rows COL`.
- **`--shuffle-files-from N`**: a curriculum, then shuffled epochs.

### Where a call's time goes — 2026-11-29

- **`NEUROMZ_TIMING=1`**: one line per step on stderr (configuration,
  connection, each request's round trip, the hash cache's hit or miss,
  reading and hashing a file, uploads, the job's events, local parsing and
  training), each with the time since `main` and since the step before.
  Off by default; nothing is measured then.
- **One round trip fewer**: `neuromz -m NAME CMD` described the model
  twice (once for `-m`, once for the command); the command now uses the
  first answer.
- **The per-call figure, measured again**: a whole call on a known 60 MB
  CSV (one epoch of a tiny model) takes 0.08–0.09 s against a server on
  the same machine (0.07 s of it is the epoch; the program's own part is
  under 1 ms: the file is not read), and 0.09–0.32 s against a GPU server
  over a LAN (process start 8–10 ms, connecting 11 ms, three round trips
  of 3–10 ms, the job's setup ~10 ms, the rest the epoch). Locally, without
  a server, the same call is 1.0 s, of which 0.95 s is parsing the CSV:
  `pack` it once and the call is 0.17 s.
- `show device` on a server whose GPU was released says "free not asked:
  released" (it printed "0 free").
- GCC: `NEUROMZ_DATA`'s buffer leaves room for the file names after it
  (`-Wformat-truncation` under `-Werror` stopped the build).

### The server's per-thread GPU states; Windows — 2026-11-29

- `show device` (remote) prints the server's per-thread GPU states and
  their memory when the server sends them (`thread_states`); with
  `--json`, `gpu_thread_states` and `gpu_held_mb`.
- MSVC: `cli_file_stamp` (the hash cache's stamp on Windows) initializes
  its `WIN32_FILE_ATTRIBUTE_DATA` (C4701 stopped the `/WX` build).
- Windows: `client.hashes` is replaced in one step with UTF-8 paths
  (`cli_replace_file`; it was never written under a folder named outside
  the ANSI code page), `NEUROMZ_CLIENT_CONFIG`, `NEUROMZ_DATA` and `TEMP`
  are read in UTF-8, and the stamp counts nanoseconds since 1970 (it came
  out negative).
- The smoke test's `release` check passes where the test server has a GPU.

### Studies: data, files, windows, every row, importance, --json — 2026-11-29

- **`train DATA...`**: several files, globs, `@LIST` — one run with one
  schedule, one validation and one early stopping (`--shuffle-files
  --seed N`); `--lr-steps`; `--normalize-from FILE`, `--normalize-groups`,
  and a warning when the normalisation was fitted on few rows.
- **Columns and windows** (`--inputs`, `--targets`, `--window`,
  `--stride`, `--horizon`, `--series`, `--window-scale`, `--scale-columns`,
  `--scale-ref`, `--scale-targets`) for train, test, predict and importance;
  `.nmzd` files; **`pack`**.
- **`predict --data FILE [--out FILE]`** and **`test --out FILE`**: every
  row, 9 digits; remotely as server jobs whose rows are downloaded.
- **`show importance`**: permutation importance with intervals, weights,
  "no measurable effect"; remotely a job.
- **`--json`** for every command; **`--echo`** (a piped shell no longer
  echoes); outputs format alike locally and remotely.
- Remote: **`release`**, **`--keep-alive`**, `show device` says what the
  server holds; capability checks; messages name your files; file hashes
  remembered (`client.hashes`): a whole call on a known 60 MB file (one
  epoch included) went from 1.35 s to 0.08–0.15 s with the server's
  dataset cache (measured precisely in "Where a call's time goes").
- `show server` no longer prints "Server server"; a connection that
  cannot be made says why within 10 s (the protocol library).
- `trace`, `step` and `gradcheck` read the targets the loss reads; `test`
  shows heads models' per-head metrics.
- The guide: number forms, columns, `pack`, windows, a time series end to
  end, `--json` schemas.

### Windows fixes — 2026-11-29

- **`password_command` with quotes**: `cmd /c` dropped the first and the
  last quote of `"C:\Program Files\...\x.exe" show "entry"`; the command
  goes in one more pair of quotes, which cmd removes.
- **`password_env` beyond ASCII**: the variable was read in the ANSI code
  page and the login refused; it is read as UTF-8 now (the prompt already
  was).

### Four CLI bugs: regression models, explanations, save — 2026-11-29

- **`test` on a regression model** printed a confusion matrix (locally,
  and from the server): it is for classifiers only now — where accuracy
  is defined.
- **`new --batch 128`, `--target-loss 0`** (and `--lr`, `--momentum`,
  `--epochs`) showed `[yours]` with the default's reason; the reason now
  describes your value (the library's explanation).
- **`show sample` on a regression model** drew the outputs as class
  percentages; it shows the outputs and the targets as numbers. Models
  trained on 0/1 targets (multi-label, XOR) keep the probability bars,
  following the library's rule for accuracy.
- **`save --no-optimizer FILE` in remote mode** was refused (only
  `save FILE --no-optimizer` was read, and the flag ignored): both orders
  work, the server leaves the optimizer state out (`"optimizer": false`
  on `models.download`), and with an older server the program strips it
  from the downloaded file. The output says which.
- `tests/cli_smoke.sh`: a check for each, local and remote, and
  `check_not` for output that must not appear.

### Users, projects and the server's commands — 2026-11-29

- **Password logins**: `user = NAME` in a profile (or `--user`), the
  password from `password_command`, `password_env` (default
  `NEUROMZ_PASSWORD`) or a prompt; never in `client.conf` (`password =` is
  refused with the reason).
- **Projects**: `--project`, `NEUROMZ_PROJECT`, `project use NAME`
  (remembered per profile in `client.state`), the profile's `project =`.
- **The server's commands**: `show server` (limits, authentication,
  settings in force, capabilities), `show progress-status`, `jobs
  list|show|cancel|retry`, `datasets list|delete`, `models list|delete`,
  `new --overwrite` (a rerun replaces the model of that name), and
  `user`, `grant`, `revoke`, `project`, `token`, `quota`, `retention`,
  `settings`. New passwords travel as verifiers; API tokens are drawn
  here and only their hash is sent.
- Every remote message names the server, the user and the project; an
  error about a job names it and says how to ask about it; a lost
  connection is reported within seconds (the protocol's heartbeat).
- The smoke test's remote section: the new commands in tokens mode, and
  a users-mode server made with `--create-admin` (users, projects, roles,
  limits, API tokens, a password change); its servers keep every state
  file in the test's directory.

### GCC 12 and Clang warnings, linux-check.sh — 2026-11-28

- **Fixed: `trace`, `step` and `gradcheck` on a BPE model freed
  uninitialised pointers** and could abort (`free(): invalid pointer`,
  seen with GCC 12) after the error "this model reads BPE tokens": the
  arguments were refused before they were zeroed. They are zeroed first.
- **The smoke test never reads the user's `client.conf`**: its local
  checks ran against the default profile, so on a machine whose
  `client.conf` names a server by default they went to that server. It now
  sets `NEUROMZ_CLIENT_CONFIG` to a file that does not exist (local mode),
  and only the remote section uses its own configuration.
- **The smoke test's remote section runs under the sanitizers too**: with
  `NMZ_SANITIZE` the test's environment was replaced (not appended to), so
  `NMZ_SERVER` was lost and the remote checks were skipped in every
  sanitizer build.
- **Docs**, a rule shared by every repository: before any push,
  `linux-check.sh` passes on Linux.

### Versions and branches — 2026-11-28

- **Version `2.0.0-dev`** (CMake's `project(VERSION)` 2.0.0 with the full
  string in `NMZ_CLI_VERSION_STRING`, passed to the program as
  `NMZ_CLI_VERSION`). `neuromz --version` prints
  `neuromz-cli 2.0.0-dev (library 2.0.0-dev, wire protocol 2)`.
- **The library and the protocol are pinned by full commit SHA** on their
  `2.0.0-dev` branches (`NMZ_LIBRARY_REF`, `NMZP_REF`; they were the tags
  `NMZ_LIBRARY_TAG`, `NMZP_TAG`), fetched with history since a SHA cannot
  be fetched shallowly. CI builds neuromz-server at a pinned commit for the
  remote section, and its extra library job follows the library's
  `2.0.0-dev` instead of `master`.
- `-DNMZ_USE_INSTALLED=ON` accepts any 2.x library and checks the features
  the program uses (`NMZ_HAVE_*`), with a clear message if one is missing.
- **`docs/DESIGN.md`**: the rules every NeuroMZ repository shares (versions,
  branches, pins), and the program's check of an installed library's features.
- `generate --new-only` on a model without its training items no longer
  names a withdrawn version ("written by an older NeuroMZ").
- **Development on the branch `2.0.0-dev`**, the default branch; CI runs on
  pushes to it and to `master` and on pull requests.
- **No releases and no version tags** until the project is ready.

### A guide for using NeuroMZ as a tool — 2026-11-28

- `docs/USING-NEUROMZ.md`: building on Linux, client.conf profiles for a
  remote GPU server, the data formats (CSV rules, IDX, named datasets, text),
  creating and training models, what runs remotely, exit codes and the
  stable result lines for scripts, and the limitations (recurrent layers
  take token ids only; the windowed-CSV workaround for numeric sequences).
- `chat` names an unknown option as such.

### Tokens, chat, GPT-2, CIFAR-10 — 2026-11-28

- **BPE text models**: `new text … --bpe N` learns a byte-level tokenizer
  from `--data`, `--tokenizer DIR|FILE.nmz` uses GPT-2's or a model's;
  `show` names it; `generate` counts tokens and
  takes `--stop TEXT` and `--end`; `--new-only`, `trace`, `step` and
  `gradcheck` refuse BPE models with a clear message.
- **`chat`**: a conversation with a dialogue model, `User:` /
  `Assistant:` turns, stops at the end of a turn, keeps the newest whole
  turns that fit the context; `--say` for scripted turns, `/reset`, `/quit`.
- **`import-gpt2 DIR`**: a Hugging Face GPT-2 checkpoint as a NeuroMZ model.
- **CIFAR-10**: the data names `cifar10`, `cifar10:train`, `cifar10:test`,
  the presets `cifar10-cnn` and `cifar10-vgg`, `--target data-cifar10`.
- `chat` and `import-gpt2` are refused in remote mode ("runs locally only").
- The smoke test covers all of it (a tiny BPE dialogue model built from a
  generated text).

### Portability layer, protocol 1, port 6769 — 2026-11-28

- **`--version`** prints `neuromz-cli 2.0.0-dev (library 2.0.0-dev,
  protocol 1.0.0-dev)`: the protocol library's version.
- client.conf's default place moved from `remote.c` into `platform.c`, the
  portability layer.
- The remote mode's default port is 6769 (the protocol's); the messages
  and `help` no longer mention HTTP or "protocol 2" (the binary protocol is
  protocol 1); `help` no longer calls the remote mode "plain HTTP".
- The library, the protocol and (in CI) the server are pinned at their new
  commits; the shared rules in their new words. The CI file
  (kept for the badge) reads NVIDIA's index with `jq` instead of Python.

### Fixed — 2026-11-28

- The smoke test's random input has no Ctrl-Z bytes: on Windows a Ctrl-Z
  ends text-mode input, so garbage that began with one (one run in 256)
  was an empty script and exited with status 0.

### 2.3.0 — development snapshot, 2026-11-27 (withdrawn)

Builds against library v2.2.0 (unchanged) and protocol v2.0.0.

#### Changed
- **The remote mode speaks the NeuroMZ protocol 2** (neuromz-protocol
  2.0.0, neuromz-server 0.2.0): one TCP connection, frames and MessagePack
  payloads, the token proved by an HMAC-SHA256 challenge in the handshake
  (it never crosses the network) and the server's proof checked; uploads
  and downloads in chunks with their SHA-256; the training progress pushed
  by the server on the same connection. **HTTP is gone**: a server of
  protocol 1 (neuromz-server 0.1) is not understood any more, and the
  program says so. The same `client.conf` profiles and the same flags;
  `host` is `HOST[:PORT]`, not a URL.
- A program that holds a token refuses a server that offers no
  authentication (an attacker on the path could pose as the server).
- `neuromz --version` names the program, the library and the protocol:
  `neuromz 2.3.0 (library 2.2.0, remote protocol 2.0)`.
- Local mode is unchanged: the same output and the same model files as
  2.2.0.
- The smoke test's remote section runs against neuromz-server 0.2.0 (the
  same 31 checks).

### 2.2.0 — development snapshot, 2026-11-27 (withdrawn)

#### Added
- **Remote mode**: the same commands against a
  [neuromz-server](https://github.com/mzprog/neuromz-server) over the
  [NeuroMZ protocol](https://github.com/mzprog/neuromz-protocol) 1.0.0.
  - Profiles in `client.conf` (Linux `~/.config/neuromz/`, Windows
    `%APPDATA%\NeuroMZ\`, or `$NEUROMZ_CLIENT_CONFIG`): `mode = local`,
    or `host`, `port`, `token`, `save`; `default = NAME` picks one.
  - `--profile NAME`, `--host HOST[:PORT]` and `--token TOKEN` choose or
    override a profile.
  - Commands that run on the server: `new` (on the server, with
    `--name`), `load FILE` (upload) and `load NAME`, `save FILE`
    (download), `train` (live progress from Server-Sent Events), `test`,
    `predict`, `generate` and `trace`.
  - `show` and its views download the model and show it locally;
    `show device` describes the server's devices.
  - Local data files are uploaded once, named by their SHA-256.
  - Every command says where it ran, and the shell's prompt names the
    server and the model.
  - `step`, `gradcheck`, `compare`, `reinit` and `set` stay local and say
    so.
- The smoke test gains a remote section: with `-DNMZ_SERVER=PATH` it
  starts that server on a free port and runs the remote flows (31 checks).
  Without a server, the section is skipped.
- CI builds neuromz-server at its release tag and runs the remote section
  on Linux and Windows.

#### Changed
- `new` builds through the library's `nmz_model_new`: the layer grammar,
  the presets and the explanations moved into the library, so a server
  builds the same models. The output is byte for byte what it was (43
  cases compared).
- Training options are parsed by the library's `nmz_train_option`, and
  the configuration line comes from its `nmz_train_describe`.
- Pins library v2.2.0 and fetches neuromz-protocol v1.0.0 (`NMZP_TAG`,
  `NMZP_LOCAL_PATH`).

#### Unchanged
- Local mode: every command, message and file (the smoke test's local
  checks pass as before).

### 2.1.0 — development snapshot, 2026-11-27 (withdrawn)

#### Added
- Training on an NVIDIA GPU with library v2.1.0: `-DNMZ_CUDA=ON` builds
  the library's CUDA backend; `--device auto|cpu|cuda` (one-shot or for the
  shell; `auto`, the default, takes a usable GPU, else the CPU), `set
  --device D` in the shell (no network needed), `train ... --device D` for
  one run, and `show device` (the device, why it was chosen, its compute
  capability and memory, what this build can use).
- `new` lists the device with the other settings and `train` prints it
  (`[auto]` with the reason, or `[yours]`); after a GPU run `train` reports
  the GPU memory it used, and for networks under 5000 weights it notes that
  the CPU is usually faster.
- Smoke tests for devices that pass with and without CUDA; with a usable
  GPU they train on it, load a GPU-trained file on the CPU, run gradient
  checks and traces on the GPU and run out of GPU memory on purpose.
- CI: a Linux build with CUDA (no GPU on the runner: the fallback to the CPU).

#### Changed
- Pins library v2.1.0.

### 2.0.1 — development snapshot, 2026-11-27 (withdrawn)

#### Fixed
- Pins library v2.0.1, whose Windows data scripts work in Windows
  PowerShell 5.1 (in 2.0.0, `--target data-text` stopped with a checksum
  error there; the CLI's data targets run the library's scripts).

### 2.0.0 — development snapshot, 2026-11-27 (withdrawn)

First release as its own repository. The program was developed in the
library's repository; that history is kept here
(`git log`), with `cli/` renamed to `src/`.

#### The program
- `new` with a beginner path (layer sizes; every default explained) and an
  advanced path (one argument per layer, every training option); presets
  `mnist-cnn`, `mnist-mlp`, `names`, `char-rnn`, `names-lstm`, `char-lstm`,
  `arabic-text`, `names-gpt`, `char-gpt`, `arabic-gpt`.
- `train`, `test`, `predict`, `generate` (temperature, top-k, seeds, distinct
  items, KV cache), `save` / `load` / `set` / `reinit`, an interactive shell.
- `trace` / `step` / `gradcheck`: every number of a forward and backward pass
  with its formula — dense layers, convolutions and pooling, RNN unrolled
  in time, LSTM/GRU gates, attention (scores, mask, softmax bars, heatmaps,
  head patterns, residual stream).
- `compare` (gradient survival N steps back: RNN, LSTM along h and c, GRU,
  Transformer), `show gates`, `show attention`, `show params`, `show filters`,
  `show sample`, `show vocab`.
- English and Arabic text: UTF-8 everywhere, right-to-left labels kept
  aligned, `--ascii` fallback, Arabic normalisation options.

#### Added in 2.0.0
- Builds with CMake on Linux, macOS and natively on Windows (MSVC); the
  library is fetched at its release tag, or taken from `NMZ_LOCAL_PATH` or
  an installed package.
- `src/platform.c`: terminal detection and width, UTF-8 console output and
  UTF-8 arguments on Windows, UTF-8 file names, absolute paths, a monotonic
  clock.
- A trained model remembers its training file (path, and a hash of every
  item of one-item-per-line data): `generate --new-only` and the "(in the
  training data)" note work without `--data`; `show gates` and `show
  attention` without a text use an excerpt of that file.
- CI on GitHub Actions: GCC, Clang (also ASan + UBSan), MSVC, Apple Clang.

#### Fixed in 2.0.0
- The training header printed SGD's settings after Adam's ("…eps 1e-08)sgd
  lr 0.001, momentum 0.9"); it now prints only the active optimizer.
- The epoch lines did not say which set their accuracy was measured on (the
  validation set when there is one) while the final line reported the
  training set; both are labelled now, and the final line says when it was
  re-evaluated with the weights kept by early stopping.
- The live progress bar could be wider than the terminal and was erased
  with a fixed 79 spaces, leaving fragments like "0.0s        .0s".
- With `--prime`, `generate` compared items without their prime against
  the training data, so primed names were never marked as known.
- `--optimizer adamw` chosen by hand kept SGD's learning rate (0.5) and no
  weight decay; it now gets 0.001 and 0.01.

#### Changed in 2.0.0
- Weight-update tables in `trace` / `step` show a summary line per matrix
  (count, mean |Δ|, max |Δ|) and the 8 largest updates; `--full` shows all.
- Preset descriptions quote measured epoch times (the MNIST CNN preset still
  said "about a minute each (naive convolution)"; it is ~30 s with im2col).
- Data downloads are `--target data` / `--target data-text` (the library's
  scripts: shell on Unix-like systems, PowerShell on Windows, the same
  checksums).
