# Using NeuroMZ as a tool

A practical guide for another project — or an AI agent — that wants to
train and use small neural networks through the `neuromz` program, locally
or on a remote GPU server. It describes the program as it is in
release 2.2.0 (`neuromz --version`: `neuromz 2.2.0`; `--version --full`
names the library, the protocol and the builds); everything below was
checked against that code. NeuroMZ is a neural network manager system in
C: it explains its defaults and can print every number of a forward and
backward pass. It is not a replacement for PyTorch; the
[limitations](#limitations) say where it stops.

Contents: [build](#1-build-on-linux) · [remote server](#2-a-remote-gpu-server)
· [data](#3-data-formats) · [models](#4-creating-a-model) ·
[training](#5-training) · [using a model](#6-test-predict-generate-save) ·
[remote vs local](#7-what-runs-remotely) · [scripting](#8-scripting-exit-codes-and-output)
· [a time series](#9-a-time-series-end-to-end) · [limitations](#limitations)

## 1. Build on Linux

```sh
sudo apt install build-essential cmake git          # Debian/Ubuntu; CMake >= 3.21, a C11 compiler
git clone -b v2.2.0 https://github.com/mzprog/neuromz-cli.git
cd neuromz-cli
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release      # fetches the library and the protocol at pinned commits
cmake --build build -j
./build/neuromz --version
cmake --build build --target test                   # the smoke test (optional)
```

Options: `NMZ_OPENMP` (threads for the CPU kernels, on by default when the
compiler has OpenMP; Clang needs `libomp-dev`; `-DNMZ_OPENMP=OFF` for one
thread), `-DNMZ_CUDA=ON` (the GPU: the CUDA module, built
next to the program, which loads it at run time; needs the CUDA Toolkit). A laptop that only drives a remote GPU server needs neither: the
remote mode is in every build. To build from local checkouts instead of the
pinned commits (repositories side by side):

```sh
cmake -S neuromz-cli -B build -DCMAKE_BUILD_TYPE=Release \
      -DNMZ_LOCAL_PATH=$PWD/neuromz -DNMZP_LOCAL_PATH=$PWD/neuromz-protocol
```

Datasets the program knows by name: `cmake --build build --target data`
(MNIST into `data/`), `--target data-cifar10`, `--target data-text`; the
program looks in `./data` or in `$NEUROMZ_DATA`.

## 2. A remote GPU server

A [neuromz-server](https://github.com/mzprog/neuromz-server) holds models
and runs training jobs; the program sends the same commands to it over the
NeuroMZ protocol (TCP, default port 6769). Profiles live in
`~/.config/neuromz/client.conf` (`$XDG_CONFIG_HOME/neuromz/` when that is
set; Windows: `%APPDATA%\NeuroMZ\client.conf`), or the file named by
`NEUROMZ_CLIENT_CONFIG`. It holds tokens, so keep it yours (`chmod 600`):
the program warns on standard error when other users can read it, and
writes the files it keeps beside it (`client.state`, `client.hashes`)
readable by you alone:

```ini
default = gpu              ; profile used when no --profile is given (without it: local mode)

[gpu]
host = 192.168.1.20      ; or host = 192.168.1.20:6769 — not a URL
port = 6769
token = nmz_...            ; from the server's admin: neuromz-server --new-token NAME read,train
save = client              ; where trained models go: client (keep for download) or server (its store)

[work]                     ; a server with user accounts ([auth] mode = users)
host = 192.168.1.20
user = alice               ; a password login instead of a token
password_command = pass show neuromz/alice   ; or password = (saved), password_env = VARIABLE, or nothing: it asks
project = forecasts        ; the project to work in (default: your own)

[local]
mode = local               ; `--profile local` forces local computation
```

Per invocation: `--profile NAME`, or `--host HOST[:PORT] --token TOKEN`
or `--user NAME`, and `--project NAME` (or the variable
`NEUROMZ_PROJECT`), all **before** the command. Check
the connection first:

```sh
neuromz --profile gpu show device
# => server 192.168.1.20:6769 (gpu)
# Device: cuda, ready (the server's default: NVIDIA GeForce GTX 1660 Ti)
# (--full: every backend, the GPU's memory and states, the drivers)
```

How remote work is organised:

* Models on the server have names: `new ... --name NAME` builds one there
  (a model of the server's store from the start), `-m NAME` uses it, `load
  FILE` uploads a local `.nmz`, `models rename OLD NEW` renames one with its
  saved versions, and `save FILE` downloads it.
* Data files named on the command line are uploaded when a command needs
  them, once: the server names a dataset after the file name and its
  SHA-256, so a file it already has is not sent again.
* `save=client` (profile or server default): `new` and `train` keep the
  result only for this client to download (`save FILE`), until its
  retention deletes it (by default 24 hours unused; it survives a restart
  of the server; `retention show`). `save=server` keeps models in the
  server's store. Training always updates the model it trains, as a new
  version, wherever it is kept (a stored model stays stored); `train --as
  NAME` trains a copy instead, the new model NAME (kept as `save` says),
  and leaves the model as it was.
* `save FILE` downloads the current model, written to `FILE.part` as it
  arrives and named `FILE` once whole (a broken download goes on from there,
  also in a later `save`): the same `.nmz` works locally on
  any device (`neuromz -m FILE ...`). `save FILE --no-optimizer` downloads
  it without the optimizer state, as the local `save` does (smaller; the
  server leaves the state out, or the program does with an older server).
* `--device cpu|cuda|auto` asks the server for a device.
* The server's limits apply: the storage quota (the only limit on what is
  stored; an upload that does not fit is refused before it starts), the
  machine's memory, epochs, queue length; errors come back as `error: ...
  server ...: NAME: message`.
* There is no TLS yet: tokens and passwords never travel (a
  challenge–response), but models and data are readable on the path. Use
  a trusted LAN, an SSH tunnel or a VPN.
* A lost connection is reported within about ten seconds ("the connection
  to ... was lost"), not after a long wait: the server answers a heartbeat
  however busy it is. A job is the server's: after a drop, `neuromz jobs
  show ID` tells what became of it, and every error about a job names it.

### Passwords

A profile with `user =` logs in with a password. Where it comes from, best
first:

| source | how | trade-off |
|---|---|---|
| a password manager | `password_command = pass show neuromz/alice` | stays in the manager; the command runs once per session |
| an environment variable | `password_env = NAME` (default `NEUROMZ_PASSWORD`) | not in a file, but visible to your own processes and in shell history if typed inline: good for CI secrets |
| saved in the profile | `password = ...` (NeuroMZ Lab writes it when you ask it to save the password) | as safe as `client.conf`, which only you may read (the program warns when others can) |
| a prompt | none of the above, on a terminal | safest, but needs a person |

`--user NAME` and `--token TOKEN` on the command line come before the
profile's login: a saved password is used only for the profile's own
user. The password never crosses
the network: the program derives keys from it (PBKDF2, 600 000 rounds on
the reference server — a fraction of a second, once per session) and
answers the server's challenge.

### Projects, users and the server's commands

On a server with accounts, models, datasets and jobs live in projects;
yours is the default. Every command says where it acted:

```sh
neuromz --profile work show server            # version, your role and storage, your limits (--full: all)
# neuromz-server 2.1.0, up 3 h 5 min
# You: alice, owner in project forecasts, 12.4 MB stored
neuromz --profile work project list            # the projects you can see (* = your default)
neuromz --profile work project use forecasts   # remembered for this profile (client.state)
neuromz --profile work --project scratch models list
neuromz --profile work grant bob reader        # (as the project's owner) reader | trainer | owner
neuromz --profile work quota show              # each setting and the level it comes from
neuromz --profile work retention set client-models downloaded,ttl:12   # only ever tighter than the level above
neuromz --profile work token create ci --scope read   # an API token for scripts, shown once
```

| command | what it does |
|---|---|
| `show server` | the server's limits, its model cache, authentication, the settings that apply to you, capabilities |
| `show progress-status` | one line per batch and job: id, state, done/total batches |
| `jobs list [--state S] [--queue-batch B] [--all-projects] [--limit N]` | the queue, newest first, read page by page |
| `jobs show ID` / `jobs cancel ID...` / `jobs retry ID...` | one job (cancel, retry: each one given); retry runs a failed, cancelled or interrupted job again (`jobs wait\|output\|delete`, `batch ...`: section 7) |
| `datasets list` / `datasets upload FILE...` / `datasets delete NAME...` | the project's datasets (`upload [--format csv\|nmzd\|text] [--images]`: section 7); `delete NAME*` those whose names start with NAME, `delete -m MODEL...` the datasets that trained those models (one another model also used only loses its link), `datasets truncate` every one. Each lists what it deletes and the space it really frees, then asks y/n (`--yes`: no question; `--dry-run`: the list only; no terminal or `--json`: nothing deleted without `--yes`) |
| `datasets derive NEW --from OLD --columns-file FILE` | a new dataset on the server: OLD (CSV) with FILE's columns replacing those of the same names or added; OLD unchanged |
| `models grow [NAME] --add N [--as NEW]` | N Transformer blocks added after the last, each passing its input through: the same outputs, and training goes on from there; a new version, or the new model NEW (locally NAME is a file, default `-m`) |
| `models list` / `models rename OLD NEW` / `models delete [--latest] NAME...` | the project's models; `rename` gives a model and its saved versions a new name (`OLD@stage1` becomes `NEW@stage1`) and keeps them in the server's store; `delete NAME` removes it with its saved versions, `NAME@LABEL` one version, `--latest NAME` goes back to the newest version (each lists and asks first, as `datasets delete`); `new ... --overwrite` replaces one; a version marked "weights only" keeps no optimizer state (training from it starts that from zero) |
| `project create\|list\|show\|delete\|use` | projects (`create NAME --owner USER`; `delete --force` with their contents; `use -` forgets the choice) |
| `grant USER ROLE` / `revoke USER` | members of the current (or `--project`) project |
| `user create\|list\|show\|delete\|passwd` | accounts (an admin's: `create NAME [--admin] [--password-stdin \| --no-password]`; `passwd [NAME] [--password-stdin]` changes your own) |
| `token create\|list\|delete` | your API tokens (`create NAME [--scope read\|train\|admin] [--expires-hours H]`; an admin's `--user U`, `list --all`) |
| `quota`, `retention`, `settings` `show\|set` | settings: system → user → project, only ever tighter (`--user`, `--project`, `--system`) |

These need a server; in local mode they say so.

## 3. Data formats

`train DATA`, `test DATA` and `--sample N --data DATA` accept:

| DATA | what it is |
|---|---|
| `FILE.csv` (any other name) | comma-separated numbers, see below |
| `FILE.nmzd` | the same table in binary (`pack`, below): read by its magic, whatever its name |
| several files, `'m*.csv'`, `@LIST` | `train` only: one run over all of them (section 5); `@LIST` is a file of paths, one per line (blank lines and `#` comments skipped), relative to where you run the program |
| `PATH/xxx-images-idx3-ubyte` | IDX images; the labels file is found by name (`xxx-labels-idx1-ubyte` next to it) |
| `mnist`, `mnist:train`, `mnist:test` | MNIST in `$NEUROMZ_DATA` (default `./data`); `mnist` = the training set for `train`, the test set for `test` |
| `cifar10`, `cifar10:train`, `cifar10:test` | CIFAR-10's binary batches in `$NEUROMZ_DATA/cifar-10-batches-bin/` |
| a text file | for text models (the model's input is `text`): UTF-8, see below |

### CSV

* Delimiter `,` only. **No quoting**: a field cannot contain a comma (one
  pair of surrounding double quotes is dropped, `"1.5"` is `1.5`). Fields
  are trimmed of spaces, tabs and a CR; empty lines and lines starting
  with `#` are skipped.
* **Numbers**: what C's `strtod` reads whole, in the "C" locale — an
  optional `+`/`-`, digits with an optional `.` (`.5`, `-.25`, `3.`, `007`),
  an optional exponent (`1e3`, `2.5E-4`, `-1e+2`), and C's hexadecimal
  floats (`0x1p3`). Finite and within ±3·10^38 (float32). **Not numbers**:
  `nan`, `inf`, an empty field, `1e39`, `1,5` (a decimal comma), `1 000`.
  Short decimals like `-.123` save about 20 % of a large file.
* **Columns**: the first *INPUTS* columns are inputs, where *INPUTS* is the
  model's input size (`new 4 ...` → 4); all remaining columns are targets.
  The program checks the counts against the model and says what it found.
* **Header**: detected automatically (a non-number in an input field of the
  first row), or `--header` / `--no-header`.
* **Targets**:
  - several numeric target columns: used as they are (one-hot class
    columns, or several regression outputs);
  - one target column with **any non-number** (e.g. `setosa`, `up`): class
    labels, one-hot encoded; at most 10 000 classes. A new model takes its
    classes from its training files, **in order of first appearance** (file
    by file), and stores them (`predict` prints their names). Every file
    after that — test, predict, validation, more training — is matched to
    the model's classes **by name**, whatever order its labels first appear
    in, and may hold fewer of them; a label the model does not know is an
    error naming it;
  - one **numeric** target column: a single regression output. Numeric class
    ids (`0`, `1`, `2`) are *not* one-hot encoded — write them as labels
    (`c0`, `c1`) or as one-hot columns.

```csv
# iris.csv: 4 inputs, a text label (3 classes)
sepal_length,sepal_width,petal_length,petal_width,species
5.1,3.5,1.4,0.2,setosa
7.0,3.2,4.7,1.4,versicolor
```

```csv
# regression: 2 inputs, 1 numeric target (model: new 2 8:tanh 1:linear --loss mse)
x1,x2,y
0.1,0.7,0.82
```

### Choosing columns: one file, many experiments

`--inputs SPEC` and `--targets SPEC` (for `train`, `test`, `predict --data`
and `show importance`, locally and remotely) pick the columns of a CSV or
`.nmzd` file. A SPEC is a comma list of items: an index (0-based), a range
`A-B` of indices, a column name, or a range of names `NAME..NAME`. With
one of the two, the other is every remaining column. Names need a header
(a `.nmzd` always has one; a CSV whose first row names the columns).

```sh
neuromz -m m.nmz train data.csv --inputs 0-1999 --targets 2000-2004
neuromz -m m.nmz train data.csv --inputs open..close,atr --targets d1,d2
```

### Binary: `pack`

```sh
neuromz pack data.csv                     # data.nmzd beside it (--out FILE)
```

`.nmzd` holds the same float32 numbers with the shape and column names (a
label column keeps its class names) and a CRC; it is read about ten
times faster than the CSV (0.09 s against 1.1 s for 3,500 × 2,005) and is
uploaded as it is in remote mode (half the bytes of short decimals, a
third of long ones). The header is decided as `train` decides it, unless
`--header`/`--no-header`.

**Prices and other exact decimals: `--f64-columns`.** float32 rounds
2650.123 to 2650.1230469, so a window scaled from it carries that error.
The program keeps a CSV's columns that float32 cannot hold exactly in
double precision and scales windows from them; to keep that in the binary
file too:

```sh
neuromz pack gold.csv --f64-columns auto            # every column float32 cannot hold exactly
neuromz pack gold.csv --f64-columns open..close     # or these columns
```

Those columns take 8 bytes a value (`.nmzd` version 2); windows from the
file then equal the CSV's, bit for bit. `auto` stays exact on purpose: a
`.nmzd` gives the numbers its CSV gives. For a smaller file, `--f64-columns
digits` (opt-in) keeps float64 only for the columns written with more than 7
significant digits; windows of differences of nearby 7-digit prices then
differ a little from the CSV's (`--verbose` gives each column's reason). Older NeuroMZ builds refuse a
version-2 file ("version 2"), and the program will not upload one to a
server without the capability `nmzd-f64` (it says which server and build).

**Large series: train on the `.nmzd`.** Every run reads its data again
(locally; a server keeps a parsed copy), and parsing a long CSV can take
longer than an epoch. Read times measured on a Windows 11 desktop (the
library's table reader, best of three):

| data | CSV | `.nmzd` float32 | `.nmzd --f64-columns auto` |
|---|---|---|---|
| 863,951 rows × 6 price columns | 1.00 s (44.9 MB) | 0.04 s (20.7 MB) | 0.09 s (41.5 MB) |
| 60 monthly files of such a series | 3.09 s (128 MB) | 0.10 s (80 MB) | 0.27 s (119 MB) |

For prices, pack with `--f64-columns auto`: the float32 file is the
fastest, but its windows, and so the predictions, differ from the CSV's;
with `auto` they are the same, bit for bit.

### Windows of a series

A model of a time series (price bars, sensor readings) reads windows of the last N rows. Instead of
writing every window as a CSV row (each row then repeats ~N times), keep
one row per time step and let NeuroMZ cut the windows — on the server,
in remote mode:

| option | meaning |
|---|---|
| `--window N` | rows per window; the sample is `[N, inputs]` (a sequence net reads `NxF`, a flat net N·F inputs) |
| `--stride S` | rows between window starts (default 1) |
| `--horizon H` | the targets of the row H after the window's last (default 0: the last row's own) |
| `--series COL` | a window never crosses a change of this column (a symbol) |
| `--window-scale none\|minmax\|zscore\|last` | each window on its own: `(x−min)/(max−min)`, `(x−mean)/sd`, or `x/ref−1` |
| `--scale-columns SPEC` | the columns sharing those statistics (default every input: OHLC scale together) |
| `--scale-ref COL` | `last`'s reference (default the last scale column) |
| `--scale-targets none\|same\|diff` | scale the targets like the inputs, or by the scale only (for differences) |
| `--scale-targets diff,diff,none` | a mode per target column, in their order (one mode: every target) |
| `--window-scale minmax:LO,HI` | minmax to the range [LO, HI] instead of [0, 1], e.g. `minmax:-1,1`: `LO + (x−min)·(HI−LO)/(max−min)` |
| `--scale-only SPEC` | input columns divided by the window's scale **without** the shift (`x·mul`): an ATR in units of the window's range; not also in `--scale-columns` |
| `--window-rows COL` | only rows where COL is nonzero end a window: every 8th bar, a seeded offset per symbol, the training split's bars only — whatever the column says (the stride stays 1) |
| `--val-window-rows COL` | the same for the `--val-file` (default: the `--window-rows` column), so one bar file holds both splits: `train bars.csv --window-rows train_end --val-file bars.csv --val-window-rows val_end` |

`--window` needs `--inputs` and `--targets`. Every scaling is
`x' = (x − off)·mul` per window (`+ LO` with a range); a scale-only column is
`x·mul`, a `diff` target `y·mul`.

Windows are not built in memory: the program (and the server) keep one
copy of the columns the windows read, and cut each mini-batch's windows
when it is needed, with the same numbers as
windows made at once. `show sample N --data FILE` with the same window
options prints window N as the net sees it: the file's rows, after the
window's scaling, and after the model's input normalization. Memory is the series plus one batch: a 5-minute series of
2,000,000 bars × 72 features is about 549 MiB, where its 200-bar windows
would take 107 GiB. The series and targets are measured before they are
made, against the memory available (`show server` says how much).

### Images (IDX, CIFAR-10)

IDX: the MNIST format (`idx3-ubyte` images, `idx1-ubyte` labels; 0..255
pixels, labels one-hot with the class names `0`..`9`). Models for images
take a shape as input: `new 1x28x28 8:conv:k=3:relu 8:pool:k=2 ...`; CIFAR-10 is
`3x32x32`. Use `--normalize zscore` (or a preset, which does).

### Images out: denoising

A model whose last layer gives an image ends with `C:out` (§4) and trains on a
CSV with an `image` column of clean PNGs (read as in *Images with text*,
`--resize` too; other columns are ignored). `--noise N` is needed for `train`
and `test` (and their `--val-file`): every time an image is used it gets new
Gaussian noise of sigma N on the 0..255 scale, clipped to 0..255; the noisy
image is the input, the clean one the target. The noise comes from `--seed`
(the same seed, the same noise). The loss is `l1`, the mean absolute error of
the pixels (0..1); training prints it and the PSNR in dB, for the training and
the validation set:

```sh
neuromz new 3x64x64 'res( 64:conv:k=3 64:conv:k=3 64:conv:k=3 3:conv:k=3 )' 3:out --name den
neuromz -m den train photos.csv --val-file photos-val.csv --noise 25 --epochs 20
neuromz -m den test photos-test.csv --noise 25    # L1, PSNR, and the noisy input's PSNR
neuromz -m den generate --image noisy.png --out clean.png
```

(In a shell, quote the residual, as here; neuromz's own shell takes it
unquoted.) `generate --image IN --out OUT.png` writes the image the model gives (8-bit
PNG); `--out` is needed. On a server the images go as in *Images with
text*, the noise is drawn there from the same seed, and `generate` brings
back the PNG.

### Text to image: diffusion

A `--diffusion` model (§4) reads a text and an image and writes the image
(`C:unpatch:k=K C:out`); its blocks are `D:attn=full`, so that every
position sees the text, the image and the step. It trains on a CSV with a `text` and an `image`
column (as in *Images with text*): every time a row is used it gets a random
step t of 1000 and noise of that step, and the model learns to predict the
noise (loss `mse`); a tenth of the training rows read an empty text, so that
`generate` can guide. `test` (and the validation) gives the mse with noise
fixed by `--seed`, the same every time.

```sh
neuromz new "join( text 40 256:embed + image 3x32x32 256:patch:k=4 )" 256:attn=full 256:attn=full 256:attn=full 256:attn=full 256:attn=full 256:attn=full 3:unpatch:k=4 3:out --diffusion --name shapes-gen
neuromz -m shapes-gen train shapes/train.csv --val-file shapes/val.csv --epochs 20
neuromz -m shapes-gen test shapes/test.csv
neuromz -m shapes-gen generate "red circle left" --out img.png --steps 50 --guidance 3 --seed 1
```

`generate "TEXT" --out FILE.png` starts from noise and removes it in
`--steps` steps (DDIM, default 50); the same `--seed`, the same image.
`--guidance G` (default 3) pushes the image towards the text: each step
runs the model with the text and with an empty one and takes
empty + G·(text − empty); `--guidance 1` uses the text's pass alone.
`--count N` writes N images, `{n}` in `--out` their number
(`--out img-{n}.png`). On a server the images go as in *Images with text*
and `generate` brings back the PNGs.

### Images with text

A `join( image ... + text ... )` model (§4) trains on a CSV with an
`image` column and a `text` column (other columns are ignored):

```text
image,text
train/000000.png,a large red square in the middle
train/000001.png,a small blue circle on the left
```

An image is a PNG file (any colour type and depth), its path relative to
the CSV's folder (as in an HTML `img src`) or absolute. Its size must be
the model's (another size is refused, with the row and the file), or with
`--resize` (`train`, `test`, `--val-file`, `generate --image`) it is scaled
to fit: its aspect ratio kept, centred, the rest filled with the mean of its
edge pixels (its background, as a rule); a triangle filter, every pixel
counting when it shrinks;
grey and colour are converted into each other (RGB to grey by
luminance), an alpha channel is dropped; pixels become 0..1. Each text
starts and ends with the end of a text (a newline, or `<|endoftext|>` with
a tokenizer), and only the text counts in the loss. `train`, `test` and
`--val-file` read it; on a server the CSV is uploaded with every image it
names that the server does not hold yet (by content: a second run sends
none). `generate --image FILE [TEXT]` writes the text about FILE (from
TEXT if given) and stops at the end of a text; `trace --image FILE --text
TEXT` traces it.

### Text

UTF-8 (a BOM is dropped, CR LF becomes LF; invalid bytes are read as
U+FFFD with a warning). Two kinds of character models:

* **items**, one per line (names): `--items` (the default for short lines);
  every line is a sequence of its own from position 0, as generation
  starts; a line longer than the context window is refused with its
  number; generation produces whole items;
* **running text** (books): `--no-items`; training reads windows of
  `--seq-len` characters (the last, shorter piece too);
* **the vocabulary:** printable ASCII and newline (96 characters,
  `--vocab ascii`) unless `new text ... --vocab FILE` takes a file's
  characters; training refuses another character with its line and column;
* **rows of a CSV**, `input,output` (a prompt and its answer): `train
  FILE.csv` reads the columns by name (`input` and `output`, or `--inputs
  NAME --targets NAME`; other columns are ignored). Each row is one
  sequence, input + output, from position 0; only the output's
  characters count in the loss, so the model learns to answer and not to
  ask. A row longer than the context window is refused with its number.
  Fields may be quoted and hold newlines (a conversation so far):

```text
topic,input,output
1,hello," my name is Sam_agent_done_"
2,"User said:
hi
Agent said:
","Hello, how can I help you?_agent_done_"
```

  `new ... --vocab FILE.csv` takes the vocabulary of the fields.

  Text read two escapes: `\n` is a newline and `\\` a backslash, in
  generate's text, `--text` (`trace`, `step`, `gradcheck`, `show gates`,
  `show attention`, `compare`), `--stop`, `--end`, `set end` and `--say`.
  So a conversation so far is one argument: `generate "User said:\nHello,\nAgent
  said:\n" --continuation`, the same text as `generate --file F` with F
  holding those three lines. `generate --escape` prints the text on one
  line with its newlines as `\n`, ready to paste into the next generate. The
  validation rows of items and CSV rows (`--val F`, 10% by default) are
  taken at random, and `train` says how many train and how many
  validate: `100 rows: 90 train, 10 validate (taken at random; --val 0:
  all of them train)`.

Models with a byte-level BPE tokenizer (`--bpe N` or `--tokenizer`) read
running text in tokens; separate documents with `<|endoftext|>`.

**Building a BPE vocabulary (2.3).** `new text ... --vocab FILE --bpe N` learns
N tokens from FILE. Rules for the cuts: `--digits grouped|runs|N` (how numbers
are cut: `grouped`, the default, is GPT-2's, a run of digits with the space
before it; `1` each digit alone; `N` groups of up to N; `runs` each run alone),
`--max-repeat N` (the longest run of one repeated symbol, `.....` or `-----`,
a token may hold: 4 by default, 0 any) and `--symbols-apart` (the default: no
token joins a symbol with a letter or a digit; `--no-symbols-apart` allows it).
`--required FILE` lists tokens the vocabulary must hold, one a line (special
tokens, words, terms; `\s` is a space), and `--require TOKEN` adds one; BPE
learns the rest up to N. On a server the client reads FILE and sends its tokens.

Before training, look at it and take out what you do not want:

```text
neuromz> show vocab --full                 # every token: id, text (␣ a space), byte/special/required/= A + B
neuromz> vocab remove ␣th ing --dry-run    # what would go: the tokens named and every token built on them
neuromz> vocab remove ␣th ing              # the same, asked y/n first (--yes: not asked)
neuromz> save
```

The free places are filled with the next best merges of the same text, back to
N tokens; repeat until the vocabulary is right. A model that has been trained
refuses (its weights belong to its tokens), and says so. On a server the model
becomes a new version. `tokenize "TEXT"` shows how the model cuts a text: each
token with its id, and their count (a character model: its characters); and
`predict TEXT --top N` the N most likely next tokens (10 by default).

`chat` writes a conversation in the turn format stored with the model:
a user prefix before each of your lines and an agent prefix before each
answer (`set chat-user "User: " chat-agent "Assistant:"`, or `new ...
--chat-user TEXT --chat-agent TEXT`; `\n` is a newline). Train on text in
the same format, for example:

```text
User: What is a black hole?
Assistant: A region of space where gravity ...
User: How big is it?
Assistant: ...
```

Character models and BPE models chat the same way; a model without the two
prefixes is refused, with the `set` command to run. The agent prefix ends
without a space: a BPE model such as GPT-2 begins a word's token with its
space, so after `"Assistant: "` it has to start a word with no space
before it and its answers degenerate (in other frameworks too); after
`"Assistant:"` it writes the space itself. The answer is printed
as it is generated, and the model's attention cache is kept between turns,
so a turn encodes only its new text. On a server (`--profile srv -m NAME
chat`) the conversation is the same: the format is stored with the
server's model (`set chat-user ...` there), and the turns run in a chat
session on the server that keeps the cache; it ends with the chat.

## 4. Creating a model

```sh
neuromz new 2 4 1 -o xor.nmz                      # quick mode: sizes only, every default explained
neuromz new 4 16:relu 3:softmax -o iris.nmz       # advanced: one argument per layer
neuromz new --preset mnist-cnn -o m.nmz           # a preset
```

`new` prints a table of every choice and its reason (`[default]`,
`[yours]`, `[auto]`). `-o FILE` saves; `--name NAME` names the model:
locally it is written at once to `NAME.nmz` (and `save` writes it there
again), on a server it is a model of the server's store. A name that is
taken is refused unless `--overwrite`.

**Layer grammar** (each layer one argument):

| layer | syntax |
|---|---|
| dense | `N[:ACT][:INIT]` — `64:relu`, `10:softmax`, `1:linear`, `4:tanh:xavier` |
| convolution | `F:conv:k=K[:stride=S][:pad=P\|same][:ACT][:INIT]` — F filters of K×K, or `KxL` (`16:conv:k=3x5`); a stride-1 conv with an odd K×K pads by default (`pad=same`: zeros around, H and W kept), `pad=0` shrinks the image by K−1 |
| pooling | `C:pool:k=K[xL][:stride=S[xT]][:avg\|:max]` — C, the channels it receives (max by default; the stride is the window unless given) |
| `W:bn`, `W:dropout:rate=R` | batch normalisation (`W:bn[:momentum=M][:eps=E]`) and dropout; W is the width (channels) they receive. A flatten is inserted automatically before a dense layer after maps |
| residual | `res( LAYER LAYER ... )`: y = x + f(x), f the layers in order (spaces between them, as in `join( ... )`); it keeps the width and shape it receives; the last layer is linear unless written (in a shell, quote it: `'res( 16:relu 16 )'`) |
| image output | `C:out`, last: the image the layer before gives (C its channels; no weights), with the loss `l1` (`--loss mse`: the squared error); `new 3x64x64 res( 64:conv:k=3 64:conv:k=3 64:conv:k=3 3:conv:k=3 ) 3:out`; data and `--noise`: §3, *Images out* |
| text to image | `new join( text LENGTH D:embed + image CxHxW D:patch:k=K ) LAYER... C:unpatch:k=K C:out --diffusion`: `unpatch` lays the join's image positions back out as the image (the image's shape and K; the other positions are dropped); `--diffusion` adds the timestep to the join and stores the diffusion settings (1000 steps, cosine schedule, the noise predicted, loss `mse`). Data and `generate "TEXT" --out`: §3, *Text to image* |
| image squares | `D:patch:k=K[:pos=learned\|sin\|none][:ACT]`, first: the image's K×K squares (H and W multiples of K), each to D numbers with a learned position, then blocks of D, as in time series; the mean over the squares before the output unless `D:mean` or `D:last` is written (then dense layers may follow). `new 3x32x32 256:patch:k=16 256 256 10:softmax`; `256:attn=full` lets every square see every square (a block's default, causal, lets each see only the squares before it) |
| time series | input `STEPSxFEATURES` (`32x4`): `D:proj[:pos=learned\|sin\|none][:ACT]` (first, optional: each step's features to the width D, with positions), `W` blocks, `W:rnn`/`W:lstm`/`W:gru`, then `W:last` or `W:mean` ([T, W] → [W]) and the dense head |
| text models | `new text LENGTH WIDTH:embed[:pos=learned\|sin] LAYER... SIZE:out[:untied\|:nobias]`, e.g. `new text 320 64:embed 64 64 96:out --length 120 --end "_agent_done_"`: the length (the context), embed (the width, with positions), a plain number a Transformer block of that width (`:heads=H`, `:ff=F`, `:head_dim=K`, `:gelu\|gelu_tanh\|relu`, `:dropout=R`, `:attn=causal\|full\|prefix`: which positions each one sees, below), `W:rnn`, `W:lstm[:forget_bias=F]`, `W:gru`, `W:dropout:rate=R`, and the output, whose number is the vocabulary's size; `--vocab ascii\|FILE`, `--bpe N` (learn a tokenizer from `--vocab FILE`) or `--tokenizer DIR\|FILE.nmz`; `--length`, `--temperature`, `--end` stored for `generate` |
| attention modes | a block's `:attn=`: `causal`, the default, each position sees itself and the positions before it (a text model predicts the next character); `full`, every position sees every position (an image's squares; such a model cannot `generate` or `train --sample`); `prefix`, the sequence's prefix (an image's squares) sees all of itself and a later position the prefix and the positions before it; in a text model it is causal, in an image model full. Shown in the model's summary (`block 64 attn=full`) and in `new --explain`; saved with the model |
| text about an image | `new join( image CxHxW D:patch:k=K LAYER... + text LENGTH D:embed ) LAYER... SIZE:out`: the image's squares, then the text, in one sequence (the squares first: the prefix). The image branch is `CxHxW` (channels x height x width, `1x...` grey), `D:patch` and blocks that read the image alone; the text branch its length and `D:embed`; every branch ends at the same width. The blocks after `)` read both: write `:attn=prefix` so that the text sees every square (they stay causal otherwise). `new join( image 3x64x64 512:patch:k=8 512:attn=full + text 1024 512:embed ) 512:attn=prefix 512:attn=prefix 96:out` (in a shell, quote the join: `neuromz new 'join( image ... )' 512:attn=prefix ...`). Data and `generate --image`: §3, *Images with text* |
| Transformer blocks (time series) | `W[:heads=H][:head_dim=K][:ff=F][:gelu\|gelu_tanh\|relu][:dropout=R][:attn=MODE]`, as in text models: one head per 64 of width by default, `:heads=H` alone H heads of width/H, `:head_dim=K` alone width/K heads of K (K must divide the width), both as written, after `D:proj` (e.g. `new 64x4 32:proj 32:heads=4 32:last 1`) |

Activations: `linear sigmoid tanh relu leaky_relu[=ALPHA] softmax` (and
`gelu`, `gelu_tanh` in Transformer blocks). Inits: `auto xavier he`
`orthogonal` (`auto`: He before relu, Xavier otherwise; orthogonal recurrent
weights). The whole grammar: the library's
[DESIGN.md](https://github.com/mzprog/neuromz/blob/v2.2.0/docs/DESIGN.md).

**Presets** are files of `new`'s arguments, one per line (`#` lines are
comments: what the preset is for and the reason for each choice), in the
presets folder next to client.conf. Six ship with the program — `mnist-mlp`,
`mnist-cnn`, `cifar10-cnn`, `names-lstm`, `char-gpt`, `arabic-gpt` — and are
copied there the first time a preset is needed; from then on the folder is
yours: `preset list`, `preset show NAME` (`--verbose`: the file), `preset save
NAME ARGS...`, `preset delete NAME`, and `preset restore [NAME]` (the shipped
ones, or one, again). A shipped preset you never edited is updated with the
program; an edited one is kept, and the program says in one line when it
ships another version. `new --preset NAME [options]` builds one; options after it add to it
or change it. With a server, the program sends the preset's arguments.

**Options of `new`** (stored in the model as its training configuration):
`--loss mse|ce|huber[:delta=D]|gauss|bce` or heads over output ranges (an image output: `l1`, the default, or
`mse`; a diffusion model's default `mse`), `--diffusion` (a text-to-image model, §3)
(`--loss "mse:0-1,bce:2"`, section 9), `--normalize none|minmax|zscore` (fitted on the training
data at the first `train`, then applied by every command, `predict`
included), `--optimizer sgd|adam|adamw`, `--lr X`, `--momentum X`,
`--beta1/--beta2/--eps`, `--weight-decay X`, `--decay-all`,
`--schedule constant|step|cosine|warmup-cosine`, `--warmup N`,
`--step-size N --gamma X --min-lr X`, `--batch N`, `--epochs N`,
`--target-loss X`, `--no-shuffle`, `--seed N`, `--device`.

`--warmup` and `--min-lr` also take a share of the run: `--warmup 5%` warms
up over 5% of each run's updates (epochs × batches per epoch, at least 10
batches) and `--min-lr 10%` ends the cosine at a tenth of the rate the run
uses, so `train --lr 0.003` ends at 0.0003. A Transformer text model gets
both by default (`show --full` lists `warmup 5%` and `min-lr 10%`); a plain
number is absolute (`set warmup 200`). `train --verbose` and `train
--explain` print the schedule the run follows, in batches and as a rate,
locally and on a server. A Transformer text model made before 2.1.0 takes
the same shares when it is loaded.

Defaults worth knowing: dense models without a preset stop at a target
loss — 0.07 with cross-entropy, 0.001 with MSE — within at most 5000 epochs
(image models 10, numeric sequences 50; training ends early once the loss
reaches it: pass `--target-loss 0` to run every epoch; `huber`, `gauss`,
`bce` and heads have no target); text models hold out 10 % for
validation with early stopping (patience 3, at most 30 epochs);
Transformers use AdamW 1e-3, warm-up + cosine, clip 1 (at most 20 epochs).

## 5. Training

```sh
neuromz -m iris.nmz train iris.csv --epochs 300 --val 0.2 --patience 5 -o iris.nmz
neuromz --device cuda -m m.nmz train mnist --epochs 3 --batch 64 -o m.nmz
```

| option | meaning |
|---|---|
| `--epochs N`, `--batch N`, `--lr X` | the usual |
| `--optimizer sgd\|adam\|adamw`, `--schedule ...`, `--warmup N`, `--min-lr X`, `--weight-decay X` | as for `new` |
| `--target-loss X` | stop when the training loss is ≤ X (`0`: never) |
| `--val F` | validation = the **last** fraction F of the file (no shuffling before the split) |
| `--val-file FILE` | validation on a separate file (all of DATA trains); repeatable (up to 16): the files join, locally and on a server |
| `--patience N` | early stopping on the validation loss; the weights of the best epoch are kept |
| `--limit N` | the first N samples only |
| `--device auto\|cpu\|cuda` | this run's device |
| `--quiet`, `--every N` | fewer progress lines (no per-epoch lines / every N-th epoch) |
| `--header`, `--no-header` | CSV header |
| text models: `--seq-len N`, `--carry/--no-carry`, `--clip X` | windows, state carried between batches, gradient clipping |
| `train A.csv B.csv ...`, `'m*.csv'`, `@LIST` | **one run over several files**: each epoch goes through them in turn, with one schedule, one validation and one early stopping over the whole run; the best epoch's weights are kept |
| `--shuffle-files --seed N` | a new order of the files every epoch (rows are shuffled within each file as always) |
| `--shuffle-files-from N` | the listed order for the epochs before N, then a new order every epoch: a curriculum pass and the shuffled epochs in one run (`--shuffle-files-from 2`: epoch 1 in calendar order) |
| `--lr-steps 1e-3x3,3e-4x3,1e-4` | a rate per run of epochs (the last one lasts to the end) |
| `--val F` with several files | the last fraction F of **each** file |
| `--normalize-from FILE` | fit the input normalisation on FILE before the run (not on the first training data) |
| `--normalize-groups feature\|channel` | one statistic per input value, or per channel (the default: per channel of `CxHxW`, per feature column of `NxF`) |
| `--inputs`, `--targets`, `--window`, ... | columns and windows (section 3) |
| `--detach`, `--queue-batch B` | remotely: submit the job and return / put it into batch B (section 7) |

On a terminal, training shows one line that updates in place (the epoch,
the loss, the validation loss and the time); without a terminal nothing
until the end. Then one summary line says how the run ended: `Converged
after N epochs` (the loss target), `Early stop after N epochs (kept epoch
B)` (patience ended it before `--epochs`), `Trained N epochs (kept epoch
B)` (it ran its epochs; with `--patience` or a validation the best epoch
is kept), or `Trained N epochs` (`(target T not reached)` when there was a
target), with the loss, the validation loss and accuracy and the time.
`--verbose` adds what went in, the settings and a line per epoch, and the
longer summary of 2.0.0. Locally and on a server the words are the same.

The normalisation is fitted on the first data it trains on. With one file
per call, that is the first file alone: the program notes when it was
fitted on fewer than 1,000 rows. Fit it on a representative file
(`--normalize-from`), or train on all the files in one run.

**One-shot commands keep nothing unless told**: `neuromz -m F train ...`
without `-o F` trains, prints the result and exits with the file unchanged.
Options given to `train` apply **to that run only**; `set NAME VALUE`
(in the shell, or `neuromz -m F set lr 0.01 -o F`) changes the stored
settings, which `show` lists: the main ones on one line (optimizer, lr,
schedule, batch, epochs, loss), all 24 with `--full`, and `preset show NAME`
the ones a preset's model gets. The same words work on a server's model. `-o FILE` saves after training; the optimizer state is saved
too, so a later `train` continues where it stopped (`save --no-optimizer`
omits it). Out of GPU memory is an error suggesting a smaller `--batch`.

**Ctrl-C** while a model trains on this computer stops the run after the
batch running and keeps the model as it is: one line says where it stopped
(`Stopped (Ctrl-C) after batch 1200 of 3375 in epoch 4: the model as it is
saved to m.nmz`) and the program exits 0. A one-shot command saves it to
`-o FILE` (without `-o`, nothing is saved, as for any run); the shell keeps
it in the session (`save FILE` keeps it) and waits for the next command. A
second Ctrl-C ends the program at once, without saving. With `--json` the
step has `interrupted: true`. A job on a server goes on when the program
following it is stopped (section 7).

### CPU speed: the fast kernels

On the CPU the program runs the library's fast kernels (a packed GEMM with
AVX2/FMA when the CPU has it, threads, vectorised element-wise code):
training is 4–9× faster than with the reference loops, about PyTorch's
speed on the CPU. Their results are deterministic on
a machine but differ from the reference in the last digits (1e-7 of a pass,
up to ~1e-4 of the loss after a few epochs). `--cpu-kernels reference` (or
`cpu_kernels = reference` in client.conf) runs the reference loops, bit for
bit what earlier versions computed; `trace`, `step`, `gradcheck` and
`compare` always do. `show device` says which run. Threads: `OMP_NUM_THREADS`
(on a CPU with hyper-threads, the number of physical cores is usually
fastest); a server's `[compute] cpu_threads`.

### GPU speed: the cuDNN driver

On an NVIDIA GPU the program runs the library's own kernels with cuBLAS
(`native`). `--gpu-driver cudnn` (or `gpu_driver = cudnn` in client.conf, at
the top or in a profile) computes the convolutions with NVIDIA's cuDNN 9:
2–4× faster on large convolutions (a VGG-sized layer: 13.5 → 4.0 ms a step
on a GTX 1660 Ti), a little slower on tiny ones (a batch of 1, small planes:
~0.1 ms a step), and with less memory; nets without convolutions are the
same with either (the library's docs/DESIGN.md has the measured guide). cuDNN is
loaded only when asked: `cudnn_path = DIR` in client.conf (or
`NMZ_CUDNN_PATH`) names its directory if it is not on the search path;
without it `cudnn` runs the native code. `cuda_module = PATH` in
client.conf names the CUDA module (its file or its folder) when it is not
next to the program. `show device` says which driver
runs and whether cuDNN is there. Remotely `--gpu-driver` is sent with every
command that computes (a server with the capability `gpu-driver`), and
`show device` gives the server's default.

## 6. Test, predict, generate, save

```sh
neuromz -m iris.nmz test iris.csv                 # loss, accuracy, confusion matrix
neuromz -m big.nmz test notes.txt --batch 4       # 4 sequences a pass (without it: as many as fit the memory)
neuromz -m iris.nmz predict 5.1 3.5 1.4 0.2       # one sample, raw values (the model normalises)
neuromz -m m.nmz predict --sample 3 --data mnist:test
neuromz -m story.nmz generate --length 200 --temperature 0.8 --top-k 40 --seed 1
neuromz -m dialog.nmz chat --say "Hello"          # in the model's turn format (set chat-user, chat-agent)
neuromz import gpt2/ -o gpt2.nmz                  # a checkpoint made elsewhere (safetensors + config.json)
neuromz import model.f16.gguf -o m.nmz            # a GGUF file (F32/F16/BF16); .bin and ONNX weights too
neuromz --profile srv import gpt2/ --name gpt2    # on a server: the files sent, imported there
neuromz -m F show                                 # layers, normalisation, parameters, stored config
```

**Generating text.** One text is printed as it is generated, also from a
server with `generate-stream`:

```sh
neuromz -m gpt2.nmz generate "The future of AI is" --length 60 \
    --top-k 40 --top-p 0.9 --repetition-penalty 1.2 --seed 1
neuromz -m gpt2.nmz generate --file chat.txt --continuation \
    --stop '\nUser:' --stop '\nAssistant:' --length 80
```

`--top-p P` keeps the most likely tokens whose probabilities add up to P
(after `--top-k`); `--repetition-penalty R` (> 1) makes tokens already in
the text less likely; `--stop` (repeatable, `\n` for a newline) ends the
output before the first stop text, which is never printed;
`--continuation` prints only what was generated; `--file` takes a
text with newlines. The same `--seed` gives the same text.

**Choosing each token yourself.** `generate TEXT --top N` builds the text one
unit (token, or character of a character model) at a time: it shows the text
so far and the N most likely next units, numbered, each with its probability
(at temperature 1; a space is shown as `␣` and a line break as `⏎`, as
`tokenize` shows them). Type a number and that unit is added, and the list for
the next one follows; `0`, Ctrl-D (the input's end) or Ctrl-C ends it and
prints the whole text. An empty line asks again, and a number that is not in
the list is refused in a sentence and asked again:

```text
neuromz> generate "Once upon" --top 3
Choose the text one token at a time: type the number of the next one; 0, Ctrl-D or Ctrl-C ends.
The text so far: Once upon
     1. ␣a                61.20%
     2. ␣the              12.05%
     3. ,                  4.33%
Next (1-3, or 0 to end): 1
The text so far: Once upon a
...
Next (1-3, or 0 to end): 0
The text (1 token chosen):
Once upon a
```

The numbers may come from standard input too, one a line (`printf '1\n2\n0\n'
| neuromz -m story.nmz generate "Once upon" --top 3`). Nothing is drawn, so
the options of a drawn text (`--temperature`, `--top-k`, `--top-p`,
`--length`, `--stop`, `--seed`, `--count`, ...) are refused with `--top`;
`--file FILE` gives the text and `--escape` prints it on one line. The text is
kept as the model's units: the prime is cut once, as `tokenize` cuts it, and
each chosen unit is added to it (it is never cut again). With no text it
begins where `generate` begins, after the model's end of a text. On a server
each choice goes to the server, which sends the next list back (an older
server cannot, and the program says so). NeuroMZ Lab has the same on a text
model's page: the list to click, the text above it, and a way to end.
`help generate top` has it in full.

`--out FILE` writes each result to a file instead of the screen (its
folders are made), and `--run CMD` runs a command after each one, on this
machine through its shell, also when the model is on a server:

```sh
neuromz -m table.nmz generate "table" --temperature 0.8 --count 10 \
    --out data/generated/table-{n}.txt --run "python3 scripts/convert.py {out}"
```

With `--count` above 1 the file name needs `{n}`, the result's number
(1..N); in `--run`, `{out}` is the file just written and `{n}` its number.
Both go into the command as written, without quotes: when a path may hold
spaces, quote `{out}` for the shell (`--run 'python3 convert.py "{out}"'`;
double quotes serve both `sh` and Windows' `cmd.exe`, and from `cmd.exe`
itself the option is written `--run "type \"{out}\""`).
The file holds the text as generated (with `--continuation`, only what
follows the prime). A command that fails is reported with its exit code,
the next result goes on, and `generate` then exits 1. Neither option is
stored in the model or a setting.

A model stores its length, temperature and end text (`new ... --length 120
--temperature 0.5 --end "_agent_done_"`, or `set length 150`, `set
temperature 0.5`, `set end "TEXT"`; `none` or `""` removes one): `generate
"hello"` then needs nothing else. There is no default length: without one
`generate` says `no output length: set length N, or generate ... --length
N`. The temperature is 0.7 unless the model has one. Generation stops when
the model writes its end text, which is not printed. `--length`,
`--temperature` and `--end` on `generate` apply to that run only; `--stop`
adds stop texts. `chat` and a server's `generate` follow the same rules.

In the shell, `! COMMAND` runs COMMAND through the system's shell (sh; cmd.exe
on Windows) on this machine, never on a server: `! ls data/generated`.
Its output shows as it comes, then its exit code when it is not 0.

The shell splits a line into words at spaces (`help quoting`). `"double
quotes"` and `'single quotes'` group words; in double quotes `\"` is a
double quote, in single quotes everything is as written up to the next
`'`. Outside quotes `\"`, `\'`, `\#` and a backslash before a space are
that character, and `#` starts a comment. Every other backslash goes to the
command as written, so a text's `\n` (a newline) and `\\` (a backslash) are
the command's own escapes, and Windows paths keep theirs:
`generate "\"Where are you going?\" asked the old woman."`. The same with a
server: the shell is this program's.

In the shell the model stays loaded, and a Transformer's cache is kept
between `generate`s: a text that extends the previous one (its text and
output, as a chat's history does) encodes only the new part. Any other
command lets the cache go. A program can drive the shell through a pipe
with `neuromz --marker END`, which prints `END` on its own line after each
command:

```sh
printf 'load gpt2.nmz\ngenerate --file turn1.txt --length 60\n' | neuromz --marker '<<done>>'
```

On a server, a model stays loaded between requests (the server's model
cache): the first `generate` of GPT-2 reads its file (about 5 s), the next
ones start at once. The last line says which:

```text
(with --verbose: generated on server 192.168.1.20:6769 ...; the model was in the server's memory)
```

`show server` prints the cache (`Model cache: 1 model held (0 in use),
482.6 MiB of 2048 MiB, freed after 30 unused minutes; 14 hits, 1 miss`).

**Every row of a file**:

```sh
neuromz -m m.nmz predict --data rows.csv --out pred.csv   # one line per row, %.9g (--limit N: the first N rows)
neuromz -m m.nmz test val.csv --out val_rows.csv          # predictions beside the targets, and the metrics
```

The first line names the columns (`out0`, ...; `p_CLASS` for a classifier;
`mean0`, ..., `sd0`, ... for a Gaussian NLL; then `target0`, ... for
`test --out`); every number has 9 significant digits, which read back as
the same float32. Without `--out`, `predict --data` writes to standard
output. In remote mode it is a job on the server (on its GPU, when it has
one), and the rows are downloaded like a model; they are the same numbers
the program computes locally. A file without target columns is fine for
`predict`. Locally, `predict --data ... --no-out-header` leaves out the
line of column names.

**Many rows without a dataset**: `predict --rows FILE` (`-` = standard
input) reads one sample per line (numbers separated by commas or spaces)
and prints each as a single `predict` does. Remotely they go in as few
requests as the server's frame limit allows (about 260 rows of 4,000 inputs
in a 4 MiB frame), the same numbers as locally; a row larger than a frame
(or its answer) goes alone, as a stream, to a server that takes one
(protocol 1.1, `large-messages`); for a whole file,
`predict --data` (a job) is faster still. A remote run says once where it
runs (`=> server HOST:PORT (profile)`); `--quiet` never.

**The network stage by stage** (round 6c; NeuroMZ Lab's network explorer
draws the same numbers): `show stages` lists the network in stages, each a
column of neurons: a layer, or a part of one (a Transformer block's layer
norms, attention q, k and v, its output, its ffn layers). A stage reads
another (its `reads` column, 0 the inputs) through its lines: `dense` (each
neuron reads all the inputs), `one-to-one` (a layer norm's gain), `kernel`
(a conv layer's filters), `table` (an embedding: a row for each token) or
`none` (no weights of its own: an addition, a position encoding).

    neuromz -m story.nmz show stages
    neuromz -m story.nmz show weights --stage 'block 1 · ffn hidden' --units 1-4 --inputs 1-8
    neuromz -m story.nmz show weights --stage 1 --tokens 0-9 --full
    neuromz -m story.nmz show values --text "Once upon" --stage 7 --pos 0 --units 1-16
    neuromz -m xor.nmz show values 1 0 --stage 1
    neuromz show weights --stage 3 --file big.nmz

Stages and neurons count from 1 (`--stage` takes the number or the name; a
`.` stands for `·`), an embedding's token ids and the text's positions from
0 (as `tokenize` shows them). `show values` prints each neuron's Input
(what reaches it: the weighted sum before its bias, or the value it reads),
Z (after the weights and the bias) and A (after the activation) for the
token at `--pos` (the last by default). `--file FILE.nmz` reads a model file
slice by slice without loading it, for a model too big to load (its values
still need the whole model in memory once). On a server only the slice asked
for comes back: nothing is downloaded (an older server cannot, and the
program says so). `help show stages` has every option.

**Every parameter**: `show weights` prints the first 12 columns of each
matrix; `show weights --full` every column (in blocks of 12) and
`show weights --out FILE.csv` every parameter as `layer,tensor,shape,index,value`
(index 0-based, row after row: a dense `W[i][j]` is `i·columns + j`; 9
significant digits).

`show importance --data FILE [--groups SPEC|@FILE] [--repeats N] [--seed N]`
measures **permutation importance**: how much the loss grows when a group
of inputs is shuffled between the samples, with a 95 % interval over the
repeats, ranked, with the first layer's weight norms beside it and a
verdict for each group that has one, with its reason: **no measurable
effect** (the interval reaches 0), **below zero** (the whole interval is
under 0: shuffling the group lowered the loss), and with one repeat (no
interval) **no effect** or **lowered the loss in its one repeat**. Groups: `inputs` (each value),
`features` (a window's feature over every step), `ages:N` (N steps of a
window, from the end), `NAME=COLS;NAME=COLS`, or `@FILE` with one
`NAME=COLS` per line (blank lines and `#` comments skipped). Groups may
**overlap** (ages 26–500 beside ages 51–500): each is permuted on its own
pass; a group without inputs is an error. Repeat r uses seed `--seed` + r
(printed, and in `--json`'s `seeds`): one row order per repeat, the same for
every group, so the groups are compared on the same draws and a repeat can
be run alone. With several targets a table shows the increase of **each
target's own loss term** (they add up to the group's increase): which
output a group matters for. Remotely it is a job too. The groups are
measured one after the other, each with all its repeats: Ctrl-C (or `jobs
cancel`) keeps the groups finished by then, and while a job runs `jobs
show ID` lists the groups finished so far and `jobs output ID` ranks them.

### Retrieval: embeddings, collections, search, generate with context

A text model gives a text's **embedding** (2.3.0, round 6d): the model's last
hidden state at each token (what its output layer reads, after the final
norm), their mean over every token (`--pool last`: the last token's), scaled
to length 1. D values: a Transformer's width, an LSTM's hidden size.

```sh
neuromz -m story.nmz embed "Where is the cat?"            # the vector, comma-separated
neuromz -m story.nmz embed --file note.txt --out note.vec  # into a file (one line)
```

A **collection** holds texts and their vectors, made by one model. Here it is
a file `NAME.nmzc` (and `NAME.nmzc.hnsw`, its index once it is large); on a
server it is in the current project, beside its datasets.

```sh
neuromz -m story.nmz collections create notes      # notes.nmzc, for this model
neuromz collections add notes "The cat sat on the mat." "The dog ran away."
neuromz collections add notes --file manual.txt --file 'docs/*.txt'   # cut into chunks
neuromz collections show notes --items
neuromz search notes "where is the cat" --k 5
neuromz collections remove notes --source manual.txt   # a changed document: remove it, add it again
neuromz collections delete notes                       # lists what it frees, asks y/n (--yes, --dry-run)
```

A file is cut into **chunks** of about `--chunk N` tokens of the model (256),
neighbours sharing `--overlap N` (32); a chunk ends at a sentence or a line
where it can. Each item keeps its text, its file and place (bytes, first
line) and an id. The collection records its model (here: the model's file
and a fingerprint of its vocabulary and layers): `search` and `add` use it
without `-m`, and another model, or the same one grown to vectors of another
size, is refused in a sentence that names both. A newer version with vectors
of the same size is used (`show` says which versions made the vectors).

`search` gives the nearest items by cosine similarity, best first, with
their score, id and source. Below `collections.hnsw_min_items` items (20000)
every vector is read (in blocks: a collection larger than memory too); from
there the collection keeps an **HNSW index**, updated with each add and
remove, and searches through it (`--exact` reads every vector anyway). The
settings (`client.conf` here, the server's settings of the same names
there): `collections.chunk_tokens`, `chunk_overlap`, `hnsw_min_items`,
`hnsw_m` (16), `hnsw_ef_construction` (200), `hnsw_ef_search` (100),
`hnsw_rebuild_removed` (20 %), `compact_removed` (30 %: removed items' space
comes back), `search_k` (10) and `context_k` (4).

**Generation with context (RAG)**: `generate "QUESTION" --context NAME
[--k N]` searches the collection with the question, puts the nearest texts
before it in the model's layout, lists the items it used, and generates;
`chat --context NAME` does it for each line. The layout is stored with the
model:

```sh
neuromz -m story.nmz set context-layout "Notes:\n{context}Question: {question}\nAnswer:" \
    context-item "[{n}] {text}\n" context-k 3 -o story.nmz
neuromz -m story.nmz generate "Where is the cat?" --context notes
# Context: 3 items of collection notes (exact search):
#   1. #12     0.8731  manual.txt:40
#   ...
neuromz -m story.nmz generate "Where is the cat?" --context notes --prompt-only   # the prompt alone
```

Defaults: layout `{context}{question}`, item `{text}\n\n` (`{n}`, `{text}`:
the item's text without the line ends it ends with, so the default leaves
one blank line after each, `{source}`, `{line}`, `{id}`, `{score}`). Items
that do not fit the window with the question and the answer's room (the
length, at most a third of the window) are dropped, the farthest first, and
that is said. The window is the model's, or the smaller one given with
`--window N` (or `--context N`) beside `--context NAME`:
`generate "Q" --context notes --window 512`. The search
uses the collection's own model; another model may generate. `--context N`
(a whole number) is still generate's smaller window (`--window N` is its
synonym), so a collection's name is never a plain number. On a server a file added goes up as a dataset does
(its progress, resumable) and the server's collect job chunks, embeds and
adds it, followed as `train` follows its job (`--detach` returns at once:
`jobs wait ID`). An older server refuses each of these in a sentence.

## 7. What runs remotely

| command | with a server profile |
|---|---|
| `new ... --name NAME` | built on the server, a model of its store under that name (whatever the profile's `save`) |
| `-m NAME`, `load NAME` / `load FILE` | a stored model / upload a file |
| `train`, `test`, `predict`, `generate`, `trace` | run on the server (data uploaded once; the program remembers each file's hash, so a known file is not even read again); `train` shows the epochs live |
| `predict --data`, `test --out`, `show importance` | jobs on the server; the rows (or the ranking) come back |
| `--detach` (train, test, predict --data, show importance) | the job is submitted, its id printed, and the command returns once the server has started it; a job that fails while it prepares is reported at once with its reason (`jobs wait`) |
| `--queue-batch B` | the job joins batch B (`batch create LABEL`) |
| `jobs wait\|output\|delete`, `batch create\|list\|show\|cancel\|delete` | follow jobs to their end, fetch a predict job's rows, forget finished jobs and batches (below) |
| `train` with several files, columns, windows | one job; windows are cut on the server from the series you upload |
| `release` (admin), `--keep-alive DURATION` | give the server's GPU back now; keep it loaded after each request |
| `save FILE` | downloads the model: the only command that does, to send it to someone or move it to another server (`load FILE` there); every other command computes on the server and sends back its result |
| `show device` | the server's devices and memory (its first line says `Device on server HOST:PORT`) |
| `set device D` | this computer's device, for what runs here (it is not sent: `--device D` with a command asks the server for D) |
| `tokenize TEXT`, `predict TEXT --top N`, `show vocab --full`, `vocab remove TOKEN...` | on the server's model (2.3: capabilities `tokenize`, `count-options`, `vocab-review`; an older server refuses, naming the one it lacks) |
| `generate TEXT --top N` | each choice goes to the server's model and its next list comes back (2.3, round 6b: capability `predict-ids`; an older server refuses, naming it) |
| `status MODEL --export FILE.csv\|FILE.json` | every stage of the model's plan, every epoch a row: loss, accuracy, the validation's (each validation file's too), learning rate, time |
| `batch pause B\|MODEL`, `batch resume B\|MODEL` | the running stage of a plan finishes, then nothing more of it starts until resumed (capability `batch-pause`) |
| `project show`, `project set NAME --description TEXT` | a project's description, its stored size by models, datasets and the rest, when it was last used (capability `project-info`) |
| `show server`, `show progress-status`, `jobs`, `models`, `datasets`, `project`, `user`, `token`, `grant`, `revoke`, `quota`, `retention`, `settings` | the server's own (above) |
| `show`, `show params`, `show vocab`, `show weights`, `show filters`, `show sample N` | shown here from the model's structure (its layers, shapes and vocabulary, no weights: 1.1 MiB for GPT-2 small instead of 476) and only the values the view prints; `show sample` predicts on the server |
| `trace`, `step --verbose`, `compare` | the program's sample (and text) goes to the server, which makes the pass and the library's views (capability `trace-views`); only the printed lines come back (a 256-unit LSTM over 4 characters: 18 KB, not the 50 MB of every value), and `compare`'s numbers are computed there: the same output as locally. `--out FILE` writes every value, so those come back |
| `show stages`, `show weights --stage S`, `show values` | the stages from the server, then only the slice of weights or values asked for (capability `explore`, round 6c); the model is never downloaded. An older server cannot, and the program says so; `--file FILE.nmz` reads a file here instead |
| `show gates`, `show attention` | computed on the server (capability `model-inspect`) over `--text`, `--data FILE` (the excerpt is sent) or, without either, the model's training data on the server (the dataset its job trained on); only the numbers come back, printed as locally: the same output |
| `step`, `gradcheck`, `compare NAME...`, `reinit`, `set` | on the server: `step` changes the model's current version in place, with no new version per step, and keeps its optimizer state, so the next step goes on from it; `set` (the training settings) is in place too, `reinit` makes a new version. The three are refused while a training job of the model is queued or running (`jobs wait ID` first). `gradcheck` and `compare` only read |
| `embed`, `collections ...`, `search`, `generate --context NAME`, `chat --context NAME` | on the server (capability `collections`, round 6d): collections live in the current project; a file added is uploaded (resumable) and a `collect` job chunks and embeds it there; `--context`'s search is the server's, the layout is made here from the model's settings. An older server refuses each in a sentence |
| `chat` | a chat session on the server (capability `chat`): the same turns and answers as locally, streamed; the session computes on its device (`--device` or `set device`, else the server's default: its GPU where it has one) and keeps the model and its cache there between turns, until the chat ends (a session on the GPU holds it until then: `show device` counts them) |
| `import FILE\|DIR [--name NAME] [--overwrite]` | the files the import reads (the weights, `config.json`, the tokenizer's files) are uploaded, in pieces that resume after a lost connection, and imported on the server: the model a local import makes, byte for byte; NAME defaults to the folder's or file's name; a file the server holds already is not sent again |
| `train FILE.csv` on a text model | the rows, as locally: uploaded as a csv dataset, each row input + output with the output counted |

### Jobs without waiting, batches

```sh
neuromz batch create "monthly shards"                             # Created batch b4 ...
for m in 01 02 03; do neuromz -m M train 2024-$m.nmzd --epochs 5 --detach --queue-batch b4; done
neuromz show progress-status                                      # batch b4  running  jobs 1/3 finished, 72/360+ mini-batches
neuromz jobs wait j21 j22 j23                                      # each job's summary; exit 0 only if all succeeded
neuromz -m M predict --data big.nmzd --detach                     # Job j24 (predict) is queued ...
neuromz jobs wait j24 && neuromz jobs output j24 --out pred.csv
neuromz jobs list --state succeeded --queue-batch b4               # "3 with state succeeded in batch b4"
neuromz batch delete b4                                            # the batch and its finished jobs
```

Data can go up first, without a job: `neuromz datasets upload 'shards/*.nmzd'`
prints each dataset's name (`Dataset m01-nmzd-1a2b3c4d5e: shards/m01.nmzd`), and
`train`, `test`, `predict --data`, `show importance --data` and `--val-file`
take those names as they take files. A CSV that names images (an `image` column)
goes with them with `--images`, as an image model's `train` sends it, or with `-m`
naming a model that reads images. Jobs on one model run in the order they
were submitted: `train @months.txt --epochs 1 --detach --queue-batch b4`
followed at once by `train @months.txt --shuffle-files --epochs 12 --detach
--queue-batch b4` queues the second behind the first (`jobs show`: "waiting
for j31"); if the first fails or is cancelled, the second is cancelled too,
naming it.

A batch is taken whole, even past the server's queue limits (a server with
the capability `queue-hold`): a sweep of 20 jobs against a `max_queued_jobs`
of 16 queues 16 and **holds** the other 4 (`held`, "waiting for room in the
queue (... max_queued_jobs 16 ...)"), which join the queue in order as jobs
start. `jobs cancel` ends a held job at once; `batch cancel B` ends all of
B's jobs, held ones included. Outside a batch a full queue still says
`queue_full`.

`neuromz --version` and `show server` name the builds ("SHA DATE": the git
commit and the build date) of the program, the server and their libraries;
an older server is named by its build, with the capabilities it lacks.

Sizes (a `--limit`, a `--sample`, a `--window`, a length, a dimension) may
go past 2147483647 (2^31 − 1). A server before NeuroMZ 2.3 cannot read
such a size, so the program does not send it there and says so:
"payload_too_large: --limit of 3000000000 is past 2^31-1 (2147483647),
which the server at HOST:PORT (...) cannot read: the server does not have
the capability wide-sizes". The connection stays, and every smaller size works
as before.

Names (of models, datasets, projects, `--as`, `--label`), `--tag`, the
number of `--val-file` and of files in one `import`, and a server's
`--checkpoint-every`, `--sample-length` and `test --batch` have no fixed
limit with a server that has `no-fixed-limits` (2.3 from round 5c). Its
file system still bounds a name that becomes a file name there, and the
server says how long one may be. An older server keeps the old limits
(names of 64 characters, a label of 24, 4 tags of 24, 64 validation files,
16 import files, 100000, 4000 and 1000000): the program sends nothing past
them and says so, e.g. "bad_request: --tag: 5 tags, more than the server
at HOST:PORT (...) takes (at most 4 tags on a job): the server does not
have the capability no-fixed-limits". A user name is of any length with such
a server too; to an older one a password login with a longer name than 64
characters is refused before the password is sent, the same way.

Ctrl-C while `jobs wait` (or a `train` that waits for its job) follows a
job detaches: the program says "detached: job J goes on ..." and exits 130.

A job is `queued`, then `preparing` (reading its model and data; `jobs
show` and `jobs list` show the time so far), then `running`, then
`succeeded`, `failed` or `cancelled`. Progress counts mini-batches for
training, rows for predict jobs and passes over the data for importance
jobs. `jobs delete ID...` and `batch delete B` forget finished jobs (a
running one is refused: `jobs cancel` it first); `jobs prune` deletes every
finished (succeeded, failed, cancelled) job now, with the batches it leaves
empty — `--older-than 3d`, `--model M`, `--tag T` and `--state S` choose,
`--dry-run` only lists; a project's trainers delete their own jobs, its
owners every job, readers none. `help jobs`,
`help batch`. (`--batch N` is something else: the mini-batch size.)

**Uploads survive a dropped link.** Against a server with `upload-resume`
the program sends a file so that the server keeps what arrived: when the
link goes (noticed within ten seconds: nothing went out and nothing came
in), it tries again three times (`transfer_retries`, below), from the server's byte, and later the
same command resumes there too (the server keeps the bytes for 24 hours).
The whole file is checked against its SHA-256 at the end. A 2.1 server
whose disk holds back a write says meanwhile that it lives, and the
program waits for it however long the disk takes.

**Uploads are compressed.** Against a server with `upload-zstd` a dataset
file goes as zstd (a 128 MiB window, as `zstd --long=27`, level 9): a
study's CSVs travelled as 13–33% of their size, their `.nmzd` copies as
11–43%, at 30–40 MB/s of compression. The line says it:
`(uploaded m.csv, 7582.1 KiB, ...: 1047.0 KiB sent zstd-compressed, 14%, 0.3s)`.
Resuming, dedup and the hash cache work on the file's own bytes, as
before. `--no-compress`, or in client.conf

```ini
compress = no          ; or yes (the default)
compress_level = 9     ; 1 (fastest) .. 19 (smallest, slow)
```

above every profile (for all) or inside one.

The program's other numbers are client.conf keys too (2.3.0), above every
profile or inside one, each a whole number; without them it does as
before:

```ini
checkpoint_minutes = 30   ; a local run's checkpoint every N minutes (0: none; --checkpoint-every wins)
transfer_retries = 3      ; an upload, download or import whose link broke is tried again N times
hashes_kept = 500         ; the files whose SHA-256 client.hashes remembers
poll_ms = 1000            ; how often a followed job's status is asked for its progress line
detach_wait_s = 5         ; --detach: how long a queued job with nothing ahead of it is waited for
history = 200             ; the lines the shell's line editor keeps (0: none)
page_size = 1000          ; a listing's page: the most items asked of the server at once
generate_attempts = 50    ; generate --count N of items here: at most N x 50 texts tried for N distinct ones
max_payload_values = 262144 ; the most values the program reads in one answer of a server (round 5e)
max_payload_depth = 32    ; ... and its deepest nesting (more is said to a server with payload-limits)
```

A wrong value stops the command: `error: client.conf: poll_ms is a whole
number of milliseconds, 1 or more, not 'fast'`.

`--host HOST --token T` uses only what the command line says, not the
default profile (its token is for its own server), and errors name no
profile; the keys above every profile (`cpu_kernels`, `gpu_driver`,
`compress`, ...) still apply.

### Where a call's time goes

`NEUROMZ_TIMING=1` prints one line per step on stderr, with the time since
the start and since the step before; stdout (and `--json`) stay as they
are — with `--json` the steps still go to the terminal's stderr, not into
the JSON's `messages`:

```sh
NEUROMZ_TIMING=1 neuromz -m bm train m1.csv --epochs 1
```

```
timing: 0.0004 s (+0.0003) connected to 127.0.0.1:32847 (TCP, greeting, authentication)
timing: 0.0004 s (+0.0001) models.describe: answered (round trip)
timing: 0.0005 s (+0.0000) m1.csv: client.hashes hit (the file is not read)
timing: 0.0006 s (+0.0001) datasets.describe: answered (round trip)
timing: 0.0008 s (+0.0002) jobs.train: answered (round trip)
timing: 0.0010 s (+0.0002) event state preparing (epoch 0)
timing: 0.0068 s (+0.0058) event state running (epoch 0)
timing: 0.0787 s (+0.0569) event epoch (epoch 1)
timing: 0.0794 s (+0.0007) event end succeeded (epoch 0)
```

That is (with some steps left out) a call on a known 60 MB CSV (3,500 × 2,005) against a server on
the same machine: 0.08 s, of which the epoch is 0.07 s. Against a GPU
server over a LAN the same call took 0.09–0.32 s: starting the program
8–10 ms, connecting ~11 ms, three round trips of 3–10 ms, the job's setup
~10 ms, the rest the epoch. A file the program has not seen is read and
hashed first (0.5 s for 57 MiB) and uploaded once (15 s at 3.9 MiB/s).
The server logs its own split per job (`event=job message=timing`).

Locally (`--profile local`) there is no cache: every call reads the CSV
again (0.95 s of a 1.0 s call on that file). `pack` it once and train on
the `.nmzd`: 0.10 s to read, 0.17 s for the whole call.

## 8. Scripting: exit codes and output

**Exit codes**: `0` the command succeeded (including a training run that
ended at its epoch limit without reaching the target loss, and one stopped
by a Ctrl-C after its batch); `1` the command
failed (bad arguments, unreadable data, a size mismatch, a server error,
unknown command); `2` a start-up error (a bad global option such as
`--device foo`, `-m` without a file, an unusable profile). Errors go to
standard error as `error: ...` lines, results to standard output.

**`--json`**: the run prints exactly one JSON object on standard output,
on one line: `ok`, `server` (or `null` locally), `model`, `steps` (one per
command it ran, `-m FILE`'s `load` first, each with the command's fields)
and, when something failed, `error` (`message`, and `hint` when there is
one). [JSON.md](JSON.md) is the contract, with every command's fields and
an example of each; `--jsonl` prints one object per step instead, each on
its own line (a stream). Global options go anywhere on the command line:

```json
{"ok": true, "server": null, "model": {"file": "/home/me/xor.nmz", "params": 17},
 "steps": [{"step": "load", "ok": true, "file": "xor.nmz", "params": 17, "inputs": 2, "outputs": 1},
           {"step": "predict", "ok": true, "outputs": [0.953863]}]}
```

**A piped shell does not echo**: `{ echo "load m.nmz"; echo "predict 1 0"; } | neuromz`
prints only the results (as the shell promises: no prompt when standard
input is not a terminal); `--echo` prints each line read as `> ...`.

Without `--json`, the result lines below are stable and safe to parse;
progress and explanation lines are not (they come with `--verbose` and
`--explain`). Output values print with 6
significant digits, the same locally and remotely; `--json` and `--out`
files have all of them.

| command | line (regex) |
|---|---|
| `train` (local and remote) | `^(Converged after \d+ epochs?\|Early stop after \d+ epochs \(kept epoch \d+\)\|Trained \d+ epochs? \(kept epoch \d+\)\|Trained \d+ epochs?\|Cancelled after \d+ epochs?): loss (\S+)` then `, val (\S+)`?, `, (val )?accuracy ([\d.]+)%`?, `, ([\d.]+)s$` |
| per epoch (`--verbose`) | `^  epoch +(\d+) +loss (\S+)` |
| a file written (`--out`, `pack`) | `^(\S+( \S+)?) -> (.+) \((\S+ [KMG]?B)\)$` |
| `test` | `^Tested on (.+): (\d+) samples` then `^  loss (\S+) +accuracy +([\d.]+)%` |
| `predict`, classes | `^output:(  \S+ [\d.]+)+$` (class name and probability) and `^predicted class: (.+) \(([\d.]+)%\)` |
| `predict`, regression | `^output:(  \S+)+$` (the output values) |
| `save` | `^Saved` |

Example (local):

```text
$ neuromz -m iris.nmz train iris_shuffled.csv --epochs 300 --val 0.2 --patience 5
Early stop after 29 epochs (kept epoch 24): loss 0.0932444, val 0.0837799, val accuracy 96.7%, 0.0s
$ neuromz -m iris.nmz predict 5.1 3.5 1.4 0.2
output:  setosa 0.9923  versicolor 0.0077  virginica 0.0000
predicted class: setosa (99.2%)
```

Use `--ascii` for plain ASCII output.

## 9. A time series, end to end

Four months of 30-minute price bars of two symbols (`time,symbol,open,high,low,close,next_move`,
`next_move` the next bar's change in %), a GPU server as the `gpu` profile:

```sh
for m in 01 02 03 04; do neuromz pack 2024-$m.csv; done      # 2024-MM.nmzd: half the bytes, read 10x faster
printf '2024-01.nmzd\n2024-02.nmzd\n2024-03.nmzd\n' > months.txt
neuromz new 32x4 16:lstm 16:last 1 --name bars               # a time series: [32 steps, 4 features]
DATA="--window 32 --stride 4 --inputs open..close --targets next_move --series symbol --window-scale last --scale-ref close"
neuromz -m bars train @months.txt --shuffle-files --seed 1 --val-file 2024-04.nmzd \
        --patience 3 --lr-steps 3e-3x6,1e-3 --epochs 30 --target-loss 0 $DATA
```

With `--verbose`:

```text
  preparing: reading the model and the data
  running on device cpu (after ... of setup): adam lr 0.003 ..., rate steps 0.003 x6, 0.001, batch 32, max epochs 30, target loss 0, ...
  epoch      1   loss 0.00036216  val 0.00035762 *  val accuracy n/a   lr 0.003       0.4s
  ...
  epoch      6   loss 0.00022596  val 0.00017789 *  val accuracy n/a   lr 0.003       2.3s
  epoch      7   loss 0.0002215   val 0.00019288    val accuracy n/a   lr 0.001       2.6s
  ...
Early stop after 9 epoch(s) (no better validation loss since epoch 6): kept the weights of epoch 6, loss 0.000225962, accuracy n/a on the training set (re-evaluated with the kept weights), 3.5s (on server ...)
  validation: loss 0.000177886
```

Without it, the same run prints `=> server ... (gpu)`, the progress line,
and `Early stop after 9 epochs (kept epoch 6): loss 0.000225962, val
0.000177886, 3.5s`.

The series is uploaded once (each bar once, not once per window); the
windows, their scaling (each window relative to its last close) and the
symbol boundaries are the server's work; the three months are one run
with one schedule and one early stopping, and the best epoch is what the
server keeps. Then every bar of the holdout month, as a job on the GPU:

```sh
neuromz -m bars predict --data 2024-04.nmzd --out pred.csv $DATA     # out0 per window, %.9g
neuromz -m bars test 2024-04.nmzd --out test.csv $DATA               # predictions beside the targets
neuromz -m bars show importance --data 2024-04.nmzd --groups features --repeats 3 $DATA
neuromz -m bars show importance --data 2024-04.nmzd --groups ages:8 --repeats 3 $DATA
```

```text
Input importance on 2024-04.nmzd: 186 samples, 4 group(s), 3 permutation(s) each; loss with nothing permuted 0.00035775
  rank  group                    inputs  loss increase (95% interval) weight RMS
     1  high                         32  3.847e-05 [3.725e-05, 3.97e-05] 2.507
     2  low                          32  3.175e-05 [1.411e-05, 4.938e-05] 2.568
     3  open                         32  1.157e-05 [-2.328e-05, 4.642e-05] 2.543         no measurable effect
     4  close                        32  3.035e-06 [3.406e-07, 5.73e-06] 2.604
```

(`features` groups a column over every step of the window; `ages:8` groups
the window's steps by their age, the newest first.)

**A study's own window rule.** A study that scales each window to [−1, 1]
on its price range, gives the ATR in units of that range, predicts two
price moves (differences) and a direction (as it is), and trains only on
every 8th bar of its training split states all of it in the data and the
options — one row per bar uploaded, instead of one row per window:

```sh
# bars: symbol,open,high,low,close,atr,d1,d2,dir,end   (end = 1 on the bars that end a window)
W="--window 500 --series symbol --inputs open..close,atr --targets d1,d2,dir --window-scale minmax:-1,1
   --scale-columns open..close --scale-only atr --scale-targets diff,diff,none --window-rows end"
neuromz -m f train @months.txt --shuffle-files-from 2 --seed 42 --epochs 12 --patience 3 --val-file val.nmzd $W
neuromz -m f show importance --data val.nmzd --groups @groups.txt --repeats 3 --seed 42 $W
```

`--shuffle-files-from 2` makes the calendar-order pass epoch 1 of the same
run; `groups.txt` may name overlapping groups (`age1-5=...`, `tail26-500=...`),
and the importance table shows, per group, which of d1, d2 and dir it moves.

A forecast with a
spread trains with `--loss gauss` (a mean and a log-variance per target;
`predict` gives the mean and the standard deviation), and a direction
beside regression outputs with heads, e.g. `--loss "mse:0-1,bce:2"`
(the library's docs/DESIGN.md has the definitions).

## Limitations

Stated as they are in 2.2.0:

* **Numbers in sequence** (`new 32x4 16:lstm 16:last 1`) feed recurrent and
  Transformer layers (with `D:proj` before the blocks); text models
  still take token ids. On a GPU the new layers (`pool2d`, `W:bn`,
  `res( ... )`, `W:last`, `W:mean`) have device kernels; the losses (`huber`,
  `gauss`, `l1`, heads) compute on the host (measured: the transfer is small
  beside the step).
* **`--val F` takes the last fraction of the file, unshuffled.** Shuffle the
  rows first (sorted data gives a meaningless validation set), or pass
  `--val-file`. For time series that is what you want; for i.i.d. data it is
  not.
* **CSV**: comma only (or another delimiter for `pack --delimiter`), no
  quoted commas, numeric class ids are a regression target, at most 10 000
  classes. Windows are cut from the series per batch; a dataset that does
  not fit in the memory available is refused before it is made.
* **Float32 only.**
* **Speed** (the library's release benchmarks, its docs/BENCHMARKS.md): on
  the GPU PyTorch trains Transformers 1.06–1.07× faster (a 25 M
  Transformer, a GPT, GPT-2's fine-tune) with 60–80 % of NeuroMZ's memory
  peak, while NeuroMZ trains the MNIST CNN 5.1× and an LSTM 3.3× faster.
  Convolutions use im2col and cuBLAS, or cuDNN when it is installed. On the
  CPU the fast kernels train at 0.5–1.0× PyTorch's time on the library's
  benchmarks (bench/).
* **Remote mode**: no TLS (trusted networks or a tunnel only); one GPU per
  server; datasets and models must fit the server's storage quota.
* **Options of `train` do not persist**: they apply to one run; use `set`.
* **The default target loss** (0.07 for cross-entropy, 0.001 for MSE) can
  end training early; pass `--target-loss 0` when you want all epochs.
* **One-shot `train` without `-o FILE` saves nothing** (section 5).
