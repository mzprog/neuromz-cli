# Using NeuroMZ as a tool

A practical guide for another project — or an AI agent — that wants to
train and use small neural networks through the `neuromz` program, locally
or on a remote GPU server. It describes the program as it is on the
`2.0.0-dev` branch (`neuromz-cli 2.0.0-dev (library 2.0.0-dev, protocol
1.0.0-dev)`); everything below was checked against that code. NeuroMZ is an
educational engine: it explains its defaults and can print every number of
a forward and backward pass. It is not a replacement for PyTorch; the
[limitations](#limitations) say where it stops.

Contents: [build](#1-build-on-linux) · [remote server](#2-a-remote-gpu-server)
· [data](#3-data-formats) · [models](#4-creating-a-model) ·
[training](#5-training) · [using a model](#6-test-predict-generate-save) ·
[remote vs local](#7-what-runs-remotely) · [scripting](#8-scripting-exit-codes-and-output)
· [limitations](#limitations)

## 1. Build on Linux

```sh
sudo apt install build-essential cmake git          # Debian/Ubuntu; CMake >= 3.21, a C11 compiler
git clone -b 2.0.0-dev https://github.com/mzprog/neuromz-cli.git
cd neuromz-cli
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release      # fetches the library and the protocol at pinned commits
cmake --build build -j
./build/neuromz --version
cmake --build build --target test                   # the smoke test (optional)
```

Options: `-DNMZ_OPENMP=ON` (multi-threaded CPU, identical results; needs
`libomp-dev` with Clang), `-DNMZ_CUDA=ON` (the GPU backend; needs the CUDA
Toolkit). A laptop that only drives a remote GPU server needs neither: the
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
`~/.config/neuromz/client.conf` (Windows: `%APPDATA%\NeuroMZ\client.conf`,
or the file named by `NEUROMZ_CLIENT_CONFIG`):

```ini
default = gpu              ; profile used when no --profile is given (without it: local mode)

[gpu]
host = 192.168.100.26      ; or host = 192.168.100.26:6769 — not a URL
port = 6769
token = nmz_...            ; from the server's admin: neuromz-server --new-token NAME read,train
save = client              ; where trained models go: client (keep for download) or server (its store)

[work]                     ; a server with user accounts ([auth] mode = users)
host = 192.168.100.26
user = alice               ; a password login instead of a token
password_command = pass show neuromz/alice   ; or password_env = VARIABLE, or nothing: it asks
project = forecasts        ; the project to work in (default: your own)

[local]
mode = local               ; `--profile local` forces local computation
```

Per invocation: `--profile NAME`, or `--host HOST[:PORT] --token TOKEN`
or `--user NAME`, and `--project NAME`, all **before** the command. Check
the connection first:

```sh
neuromz --profile gpu show device
# Device on server 192.168.100.26:6769 (profile gpu): cuda (the server's default; ...)
#   cuda   ready: NVIDIA GeForce GTX 1660 Ti, compute capability 7.5, 6143 MiB (5132 free; ...)
# Server: neuromz-server 2.0.0-dev, protocol 1.0, library 2.0.0-dev; you are laptop (session c1)
```

How remote work is organised:

* Models on the server have names: `new ... --name NAME` builds one there,
  `-m NAME` uses it, `load FILE` uploads a local `.nmz`.
* Data files named on the command line are uploaded when a command needs
  them, once: the server names a dataset after the file name and its
  SHA-256, so a file it already has is not sent again.
* `save=client` (profile or server default): `new` and `train` keep the
  result only for this client to download (`save FILE`), until its
  retention deletes it (by default 24 hours unused; it survives a restart
  of the server; `retention show`); training a stored model with
  `save=client` gives the result a new name, `NAME.jID`, and leaves the
  stored one unchanged. `save=server` keeps models in the server's store.
* `save FILE` downloads the current model: the same `.nmz` works locally on
  any device (`neuromz -m FILE ...`). `save FILE --no-optimizer` downloads
  it without the optimizer state, as the local `save` does (smaller; the
  server leaves the state out, or the program does with an older server).
* `--device cpu|cuda|auto` asks the server for a device.
* The server's limits apply: upload size (`max_upload_mb`), model size,
  epochs, queue length; errors come back as `error: ... server ...: NAME:
  message`.
* There is no TLS yet: tokens and passwords never travel (a
  challenge–response), but models and data are readable on the path. Use
  a trusted LAN, an SSH tunnel or a VPN.
* A lost connection is reported within about ten seconds ("the connection
  to ... was lost"), not after a long wait: the server answers a heartbeat
  however busy it is. A job is the server's: after a drop, `neuromz jobs
  show ID` tells what became of it, and every error about a job names it.

### Passwords

A profile with `user =` logs in with a password; the program never stores
it. Where it comes from, best first:

| source | how | trade-off |
|---|---|---|
| a password manager | `password_command = pass show neuromz/alice` | stays in the manager; the command runs once per session |
| an environment variable | `password_env = NAME` (default `NEUROMZ_PASSWORD`) | not in a file, but visible to your own processes and in shell history if typed inline: good for CI secrets |
| a prompt | neither of the above, on a terminal | safest, but needs a person |

`password = ...` in `client.conf` is refused. The password never crosses
the network: the program derives keys from it (PBKDF2, 600 000 rounds on
the reference server — a fraction of a second, once per session) and
answers the server's challenge.

### Projects, users and the server's commands

On a server with accounts, models, datasets and jobs live in projects;
yours is the default. Every command says where it acted:

```sh
neuromz --profile work show server            # limits, settings in force, capabilities
# Server server 192.168.100.26:6769 (profile work), user alice, project forecasts: neuromz-server 2.0.0-dev, ...
neuromz --profile work project list            # the projects you can see (* = your default)
neuromz --profile work project use forecasts   # remembered for this profile (client.state)
neuromz --profile work --project scratch models list
neuromz --profile work grant bob reader        # (as the project's owner) reader | trainer | owner
neuromz --profile work quota show              # each setting and the level it comes from
neuromz --profile work retention set client-models downloaded,ttl:48
neuromz --profile work token create ci --scope read   # an API token for scripts, shown once
```

| command | what it does |
|---|---|
| `show server` | the server's limits, authentication, the settings that apply to you, capabilities |
| `show progress-status` | one line per batch and job: id, state, done/total batches |
| `jobs list [--state S] [--batch B] [--all-projects] [--limit N]` | the queue, newest first, read page by page |
| `jobs show ID` / `jobs cancel ID` / `jobs retry ID` | one job; retry runs a failed, cancelled or interrupted job again |
| `datasets list` / `datasets delete NAME...` | the project's datasets |
| `models list` / `models delete NAME...` | the project's models; `new ... --overwrite` replaces one |
| `project create|list|show|delete|use` | projects (`delete --force` with their contents) |
| `grant USER ROLE` / `revoke USER` | members of the current (or `--project`) project |
| `user create|list|show|delete|passwd` | accounts (an admin's; `passwd` changes your own) |
| `token create|list|delete` | your API tokens |
| `quota`, `retention`, `settings` `show|set` | settings: system → user → project, only ever tighter (`--user`, `--project`, `--system`) |

These need a server; in local mode they say so.

## 3. Data formats

`train DATA`, `test DATA` and `--sample N --data DATA` accept:

| DATA | what it is |
|---|---|
| `FILE.csv` (any other name) | comma-separated numbers, see below |
| `PATH/xxx-images-idx3-ubyte` | IDX images; the labels file is found by name (`xxx-labels-idx1-ubyte` next to it) |
| `mnist`, `mnist:train`, `mnist:test` | MNIST in `$NEUROMZ_DATA` (default `./data`); `mnist` = the training set for `train`, the test set for `test` |
| `cifar10`, `cifar10:train`, `cifar10:test` | CIFAR-10's binary batches in `$NEUROMZ_DATA/cifar-10-batches-bin/` |
| a text file | for text models (the model's input is `text`): UTF-8, see below |

### CSV

* Delimiter `,` only. **No quoting**: a field cannot contain a comma or
  quotes. Fields are trimmed; empty lines and lines starting with `#` are
  skipped.
* **Columns**: the first *INPUTS* columns are inputs, where *INPUTS* is the
  model's input size (`new 4 ...` → 4); all remaining columns are targets.
  The program checks the counts against the model and says what it found.
* **Header**: detected automatically (a non-number in an input field of the
  first row), or `--header` / `--no-header`.
* **Targets**:
  - several numeric target columns: used as they are (one-hot class
    columns, or several regression outputs);
  - one target column with **any non-number** (e.g. `setosa`, `up`): class
    labels, one-hot encoded; classes are numbered **in order of first
    appearance** in the file and stored in the model (`predict` prints their
    names); at most 10 000 classes;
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

### Images (IDX, CIFAR-10)

IDX: the MNIST format (`idx3-ubyte` images, `idx1-ubyte` labels; 0..255
pixels, labels one-hot with the class names `0`..`9`). Models for images
take a shape as input: `new 1x28x28 conv:8:3:relu pool:2 ...`; CIFAR-10 is
`3x32x32`. Use `--normalize zscore` (or a preset, which does).

### Text

UTF-8 (a BOM is dropped, CR LF becomes LF; invalid bytes are read as
U+FFFD with a warning). Two kinds of character models:

* **items**, one per line (names): `--items` (the default for short lines);
  generation produces whole items;
* **running text** (books): `--no-items`; training reads windows of
  `--seq-len` characters.

Models with a byte-level BPE tokenizer (`--bpe N` or `--tokenizer`) read
running text in tokens; separate documents with `<|endoftext|>`. The
dialogue format `chat` expects:

```text
User: What is a black hole?
Assistant: A region of space where gravity ...
User: How big is it?
Assistant: ...
<|endoftext|>User: next conversation ...
```

## 4. Creating a model

```sh
neuromz new 2 4 1 -o xor.nmz                      # quick mode: sizes only, every default explained
neuromz new 4 16:relu 3:softmax -o iris.nmz       # advanced: one argument per layer
neuromz new --preset mnist-cnn -o m.nmz           # a preset
```

`new` prints a table of every choice and its reason (`[default]`,
`[yours]`, `[auto]`, `[preset]`). `-o FILE` saves; in remote mode
`--name NAME` names the model on the server.

**Layer grammar** (each layer one argument):

| layer | syntax |
|---|---|
| dense | `N[:ACT][:INIT]` — `64:relu`, `10:softmax`, `1:linear`, `4:tanh:xavier` |
| convolution | `conv:F:K[:ACT][:INIT][:stride=S][:pad=P|same]` — square K×K kernels |
| max pooling | `pool:K[:stride=S]` |
| `flatten`, `dropout:RATE` | a flatten is inserted automatically before dense layers |
| text input | `text` with `--data FILE` (character vocabulary), `--bpe N` (learn a tokenizer from `--data`) or `--tokenizer DIR|FILE.nmz` |
| recurrent (text only) | `embed:D`, `rnn:H`, `lstm:H[:forget_bias=F]`, `gru:H`, then `vocab` (softmax over the vocabulary) |
| Transformer (text only) | `pos:learned:CTX` / `pos:sin:CTX`, `block[:heads=H][:head_dim=K][:ff=F][:gelu|gelu_tanh|relu][:dropout=R]`, `attn`, `ffn`, `ln`, `vocab:tied[:nobias]` |

Activations: `linear sigmoid tanh relu leaky_relu[=ALPHA] softmax` (and
`gelu`, `gelu_tanh` in Transformer blocks). Inits: `auto xavier he`
(`auto`: He before relu, Xavier otherwise; orthogonal recurrent weights).

**Presets**: `mnist-cnn`, `mnist-mlp`, `cifar10-cnn`, `cifar10-vgg`,
`names`, `char-rnn`, `names-lstm`, `char-lstm`, `arabic-text`,
`names-gpt`, `char-gpt`, `arabic-gpt` (`neuromz help new`).

**Options of `new`** (stored in the model as its training configuration):
`--loss mse|ce`, `--normalize none|minmax|zscore` (fitted on the training
data at the first `train`, then applied by every command, `predict`
included), `--optimizer sgd|adam|adamw`, `--lr X`, `--momentum X`,
`--beta1/--beta2/--eps`, `--weight-decay X`, `--decay-all`,
`--schedule constant|step|cosine|warmup-cosine`, `--warmup N`,
`--step-size N --gamma X --min-lr X`, `--batch N`, `--epochs N`,
`--target-loss X`, `--no-shuffle`, `--seed N`, `--device`.

Defaults worth knowing: models without a preset stop at a target loss —
0.07 with cross-entropy, 0.001 with MSE — within at most 5000 epochs
(training ends early once the loss reaches it: pass `--target-loss 0` to run
every epoch); text models hold out 10 % for validation with early stopping
(patience 3); Transformers use AdamW 1e-3, warm-up + cosine, clip 1.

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
| `--val-file FILE` | validation on a separate file (all of DATA trains) |
| `--patience N` | early stopping on the validation loss; the weights of the best epoch are kept |
| `--limit N` | the first N samples only |
| `--device auto\|cpu\|cuda` | this run's device |
| `--quiet`, `--every N` | fewer progress lines (no per-epoch lines / every N-th epoch) |
| `--header`, `--no-header` | CSV header |
| text models: `--seq-len N`, `--carry/--no-carry`, `--clip X` | windows, state carried between batches, gradient clipping |

**One-shot commands keep nothing unless told**: `neuromz -m F train ...`
without `-o F` trains, prints the result and exits with the file unchanged.
Options given to `train` apply **to that run only**; `set OPTION VALUE`
(in the shell, or `neuromz -m F set --lr 0.01 -o F`) changes the stored
configuration. `-o FILE` saves after training; the optimizer state is saved
too, so a later `train` continues where it stopped (`save --no-optimizer`
omits it). Out of GPU memory is an error suggesting a smaller `--batch`.

## 6. Test, predict, generate, save

```sh
neuromz -m iris.nmz test iris.csv                 # loss, accuracy, confusion matrix
neuromz -m iris.nmz predict 5.1 3.5 1.4 0.2       # one sample, raw values (the model normalises)
neuromz -m m.nmz predict --sample 3 --data mnist:test
neuromz -m story.nmz generate --length 200 --temperature 0.8 --top-k 40 --seed 1
neuromz -m dialog.nmz chat --say "Hello"          # BPE dialogue models
neuromz import-gpt2 gpt2/ -o gpt2.nmz             # a Hugging Face GPT-2 checkpoint
neuromz -m F show                                 # layers, normalisation, parameters, stored config
```

`predict` takes one sample per command. For many samples, feed one process
from standard input (the interactive shell reads commands line by line):

```sh
{ echo "load iris.nmz"; while IFS=, read -r a b c d _; do echo "predict $a $b $c $d"; done < rows.csv; } \
  | neuromz | grep -E '^(output|predicted class):'
```

## 7. What runs remotely

| command | with a server profile |
|---|---|
| `new ... --name NAME` | built on the server |
| `-m NAME`, `load NAME` / `load FILE` | a stored model / upload a file |
| `train`, `test`, `predict`, `generate`, `trace` | run on the server (data uploaded once); `train` shows the epochs live |
| `save FILE` | downloads the model |
| `show device` | the server's devices and memory |
| `show server`, `show progress-status`, `jobs`, `models`, `datasets`, `project`, `user`, `token`, `grant`, `revoke`, `quota`, `retention`, `settings` | the server's own (above) |
| `show ...` (other views) | the model is downloaded and shown locally |
| `step`, `gradcheck`, `compare`, `reinit`, `set` | local only: refused with "runs locally only" |
| `chat`, `import-gpt2` | local only (download the model, use `--profile local`) |

## 8. Scripting: exit codes and output

**Exit codes**: `0` the command succeeded (including a training run that
ended at its epoch limit without reaching the target loss); `1` the command
failed (bad arguments, unreadable data, a size mismatch, a server error,
unknown command); `2` a start-up error (a bad global option such as
`--device foo`, `-m` without a file, an unusable profile). Errors go to
standard error as `error: ...` lines, results to standard output.

**There is no machine-readable output mode yet** (except
`trace ... --json FILE`, which writes the library's trace events as JSON
lines). The result lines below are stable and safe to parse; progress and
explanation lines are not.

| command | line (regex) |
|---|---|
| `train`, local | `^(Converged after \d+ epoch\(s\): loss \S+ <= target \S+\|Early stop after \d+ epoch\(s\): kept the weights of epoch \d+ \(best validation loss\), loss \S+\|Finished \d+ epoch\(s\): loss \S+\|Stopped at the epoch limit \(\d+\): loss \S+ > target \S+), accuracy +([\d.]+%\|n/a) on the training set` |
| `train`, validation | `^  validation \(.*\): loss (\S+)(, perplexity \S+)?(, accuracy ([\d.]+)%)?` |
| `train`, remote | `^(Converged after\|Early stop after\|Finished\|Cancelled after) \d+ epoch\(s\).*: loss (\S+), ` and `^  validation: loss (\S+)` |
| per epoch (unless `--quiet`) | `^  epoch +(\d+) +loss (\S+)` |
| `test` | `^Tested on (.+): (\d+) samples` then `^  loss (\S+) +accuracy +([\d.]+)%` |
| `predict`, classes | `^output:(  \S+ [\d.]+)+$` (class name and probability) and `^predicted class: (.+) \(([\d.]+)%\)` |
| `predict`, regression | `^output:(  \S+)+$` (the output values) |
| `save` | `^Saved` |

Example (local):

```text
$ neuromz -m iris.nmz train iris_shuffled.csv --epochs 300 --val 0.2 --patience 5 --quiet
Training on iris_shuffled.csv: 150 samples, 4 input(s), 3 output(s)
  device: cpu [auto] this library was built without CUDA, using the CPU
  sgd lr 0.02, momentum 0.9, batch 32, max epochs 300, target loss 0.07, shuffle on, validation 20%, patience 5
Early stop after 29 epoch(s): kept the weights of epoch 24 (best validation loss), loss 0.0932444, accuracy  95.8% on the training set (re-evaluated with the kept weights), 0.0s
  validation (last 20% of the data): loss 0.0837799, perplexity 1.087, accuracy 96.7%
$ neuromz -m iris.nmz predict 5.1 3.5 1.4 0.2
output:  setosa 0.9923  versicolor 0.0077  virginica 0.0000
predicted class: setosa (99.2%)
```

Use `--ascii` for plain ASCII output. **Suggested improvement** (not
implemented): a `--json` mode that prints one JSON object per result
(`train`, `test`, `predict`), so scripts need no regexes.

## Limitations

Stated as they are on `2.0.0-dev`:

* **Recurrent and Transformer layers take token ids only.** `rnn`, `lstm`,
  `gru`, `block`, `attn` need the `text` input, which is a character
  vocabulary or a BPE tokenizer followed by `embed`; `new 30x4 lstm:16 1` is
  refused ("embed/rnn/lstm/gru layers need the `text` input"). A sequence of
  **numeric** feature vectors (e.g. OHLC candles) cannot be fed to them, and
  these models predict the next token at every step, not one value per
  sequence. (The C library's LSTM accepts any `[steps, features]` input, but
  that path is not exposed by the program and not tested.)
  **Workaround — a flattened window as CSV columns** (checked on 400
  synthetic windows of 30 candles: 91 % and 94 % validation accuracy):

  ```csv
  c0_open,c0_high,c0_low,c0_close,...,c29_close,target     # 120 inputs + a label (up/down)
  ```

  ```sh
  neuromz new 120 32:relu 2:softmax --normalize zscore -o mlp.nmz                       # an MLP on the window
  neuromz new 1x30x4 conv:8:3:relu:pad=same flatten 16:relu 2:softmax --normalize zscore -o cnn.nmz
  ```

  The second treats the window as a 1×30×4 image (rows = time steps,
  columns = features; kernels are square, so a 3×3 kernel also mixes
  neighbouring features). For regression use one numeric target and
  `1:linear --loss mse`. Build the windows (and avoid look-ahead) outside
  NeuroMZ.
* **`--val F` takes the last fraction of the file, unshuffled.** Shuffle the
  rows first (sorted data gives a meaningless validation set), or pass
  `--val-file`. For time series that is what you want; for i.i.d. data it is
  not.
* **No batch prediction command**: `predict` is one sample per command; pipe
  commands into one process (section 6), or use `test` for aggregate
  metrics. `test` prints no per-sample outputs.
* **CSV**: comma only, no quoted fields, numeric class ids are a regression
  target, at most 10 000 classes.
* **No machine-readable output** except `trace --json`; parse the stable
  lines of section 8.
* **Layers**: dense, convolution (square kernels), max pooling, dropout,
  embedding, RNN/LSTM/GRU, Transformer blocks. No batch normalisation,
  average pooling, residual connections outside Transformer blocks, or
  custom losses (MSE and cross-entropy only). Float32 only.
* **Speed**: the GPU backend is im2col + cuBLAS: about 3× slower than
  PyTorch/cuDNN on a VGG-sized CNN, 1.4× slower on a small Transformer,
  faster than PyTorch eager on very small nets. The CPU is several times
  slower than PyTorch's (oneDNN). GPU memory for Transformers is about twice
  PyTorch's (measured in neuromz-experiments).
* **Remote mode**: no TLS (trusted networks or a tunnel only); the program
  cannot cancel a server job or delete a stored model or dataset (the
  protocol has `jobs.cancel` and `models.delete`; not exposed yet); one GPU
  per server; datasets and models must fit the server's upload limits.
* **Options of `train` do not persist**: they apply to one run; use `set`.
* **The default target loss** (0.07 for cross-entropy, 0.001 for MSE) can
  end training early; pass `--target-loss 0` when you want all epochs.
* **One-shot `train` without `-o FILE` saves nothing** (section 5).
