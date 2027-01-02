# neuromz-cli

[![CI](https://github.com/mzprog/neuromz-cli/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/mzprog/neuromz-cli/actions/workflows/ci.yml?query=branch%3Amaster)

**`neuromz`, the command-line program of [NeuroMZ](https://github.com/mzprog/neuromz)**, a neural
network manager system in C. Build a network in one command, train it, and
then *look inside*: `neuromz` prints every number of a forward and backward
pass — `z`, `a`, the loss, every `δ`, every gradient and every weight update —
next to the formula that produced it, for dense layers, convolutions, RNNs,
LSTM and GRU gates, and attention.

* a beginner path (give the layer sizes; every default is explained) and an
  advanced path (every layer and training knob is an argument)
* six presets for MNIST, CIFAR-10, names, Alice in Wonderland and Arabic
  prose (MLP, CNN, LSTM, Transformer): files of `new`'s arguments, with the
  reason for each choice, that are yours to edit
* byte-level BPE text models (`new text … --bpe N`), `chat` with any text
  model in its own turn format, and models made elsewhere (`import FILE|DIR`: safetensors, GGUF,
  PyTorch `.bin` or ONNX weights of an architecture NeuroMZ knows)
* `trace` / `step` (one pass, every number), `gradcheck`, `compare` (how much
  gradient survives N steps back, RNN vs LSTM vs GRU vs Transformer),
  `show gates`, `show attention`, `show params`, `generate` with a KV cache
* English and Arabic text in the terminal (multi-byte, right-to-left labels
  kept aligned), with an ASCII fallback (`--ascii`)
* training on an NVIDIA GPU (`-DNMZ_CUDA=ON`, `--device auto|cpu|cuda`,
  `show device`): every model type and every view — traces included
* a remote mode: the same commands against a
  [neuromz-server](https://github.com/mzprog/neuromz-server) over the
  NeuroMZ protocol (profiles in `client.conf`, `--profile`, training
  progress pushed by the server) — train on a GPU machine from a laptop

This is neuromz-cli 2.2.0, released on 2026-12-21 (2.1.0 was released on
2026-12-13, 2.0.0 on 2026-12-02); development continues on the `2.3.0-dev` branch.

Using NeuroMZ from another project, a script or an AI agent (build, remote
GPU profiles, data formats, the stable output lines, exit codes and the
current limitations): [`docs/USING-NEUROMZ.md`](docs/USING-NEUROMZ.md).

More documents:

| | |
|---|---|
| [`docs/QUICKSTART.md`](docs/QUICKSTART.md) | from nothing to a trained network in about five minutes (Iris), Linux and Windows |
| [`docs/TRACE.md`](docs/TRACE.md) | a tutorial on the trace: every step a 2-2-1 net, a convolution and an attention step compute |
| [`docs/SERVER.md`](docs/SERVER.md) | running neuromz-server: configuration, accounts, the queue, caches, GPU settings, services, troubleshooting |
| [BENCHMARKS.md](https://github.com/mzprog/neuromz/blob/v2.2.0/docs/BENCHMARKS.md) | NeuroMZ against PyTorch on the CPU and the GPU, from the library's measured decisions |

The library — the C API, its design, its tests — is
[mzprog/neuromz](https://github.com/mzprog/neuromz) ([design](https://github.com/mzprog/neuromz/blob/v2.2.0/docs/DESIGN.md);
the rules every repository shares are also in [`docs/DESIGN.md`](docs/DESIGN.md));
this repository is the program, its smoke test, the small example datasets
and the benchmarks behind the results below. `neuromz --version` names the
program, the library and the protocol. The other repositories:
[neuromz-server](https://github.com/mzprog/neuromz-server) (hosts models
and runs jobs) and [neuromz-protocol](https://github.com/mzprog/neuromz-protocol)
(the NeuroMZ protocol, protocol 1, which the remote mode speaks — a binary
protocol over TCP; the planned PHP client library `neuromz-php` will speak
it too).

---

## Packages

Two packages per system, both with `neuromz` and `neuromz-server`, the guides, the examples and example configurations:
**without an NVIDIA GPU, take the small one** (no suffix: CPU only); **with one, take `-cuda`** (adds the CUDA module and NVIDIA's cuBLAS, about 400 MiB more).

| package | runs on | install |
|---|---|---|
| `neuromz-VERSION-linux-x64.tar.gz`, `neuromz-VERSION-linux-x64-cuda.tar.gz` | Ubuntu 22.04+, Debian 12+, any x86-64 Linux with glibc 2.35+ | [`dist/INSTALL-LINUX.md`](dist/INSTALL-LINUX.md) |
| `neuromz-VERSION-windows-x64.zip`, `neuromz-VERSION-windows-x64-cuda.zip` | Windows 10 and 11, x64 | [`dist/INSTALL-WINDOWS.md`](dist/INSTALL-WINDOWS.md) |

Nothing else needs to be installed (GCC's OpenMP runtime is in the Linux
package's `lib/`, the Visual C++ runtime next to the Windows programs). The
-cuda package computes on an NVIDIA GPU when it can (NVIDIA's driver for
CUDA 13 or newer, compute capability 7.5 or newer) and on the CPU otherwise,
and `show device` says why; the small package on a machine with NVIDIA's
driver says it is CPU-only and names the -cuda package. They are built from
a release's commits by `dist/package-linux.sh` (CI's
[`packages.yml`](.github/workflows/packages.yml), which also tests both Linux
packages in clean Ubuntu 22.04 and Debian 12 containers) and
`dist/package-windows.sh`, which anyone can run again.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # fetches the library and the protocol (pinned commits)
cmake --build build                              # build/neuromz (Windows: build\Release\neuromz.exe)
cmake --build build --target test                # the CLI smoke test (~340 checks; ~540 with -DNMZ_SERVER=...)
cmake --build build --target examples            # trains XOR, XOR+AND and Iris
cmake --build build --target data                # MNIST (~11 MB) into data/, checksums verified
cmake --build build --target data-text           # Alice in Wonderland and Kalila wa-Dimna into data/
cmake --build build --target sanitize            # GCC/Clang: the smoke test under ASan + UBSan (build-san/)
cmake --build build --target bench               # slow (hours): the benchmarks of "Results"
```

Where the library comes from:

| | |
|---|---|
| default | CMake's FetchContent clones [neuromz](https://github.com/mzprog/neuromz) at the commit `NMZ_LIBRARY_REF` (a full SHA on its `2.3.0-dev` branch, pinned in `CMakeLists.txt`) |
| `-DNMZ_LOCAL_PATH=../neuromz` | a local checkout, for working on both at once |
| `-DNMZ_USE_INSTALLED=ON` | an installed library (`cmake --install` in neuromz): `find_package(neuromz)` |

The remote mode's protocol (`nmzp`) comes from
[neuromz-protocol](https://github.com/mzprog/neuromz-protocol) at the commit
`NMZP_REF` (pinned the same way), or a checkout with
`-DNMZP_LOCAL_PATH=../neuromz-protocol`.
The commands themselves (their options, what they print, their `--json`) are the
NeuroMZ command layer, [neuromz-client](https://github.com/mzprog/neuromz-client),
fetched at `NMZ_CLIENT_REF` or taken from a checkout with
`-DNMZ_CLIENT_LOCAL_PATH=../neuromz-client`; this program is its terminal.
`-DNMZ_SERVER=PATH/neuromz-server` lets the smoke test start that server
and run its remote section.

The library is built multi-threaded with OpenMP when the compiler has it
(`NMZ_OPENMP`, on by default; `-DNMZ_OPENMP=OFF` for one thread);
`-DNMZ_CUDA=ON` adds the GPU's module ([below](#on-the-gpu)). Requirements: CMake ≥ 3.21 and a C11 compiler — GCC, Clang or MSVC (Visual
Studio 2019 16.8 or newer); git for the default fetch. Windows is supported
natively: the program switches the console to UTF-8 and reads its
arguments as UTF-8, so Arabic works in Windows Terminal (the classic console
needs a font with Arabic glyphs); the data targets use PowerShell scripts
with the same checksums; the smoke test needs a POSIX shell (Git for
Windows' bash is found automatically). The examples below write
`./build/neuromz`.

### On the GPU

```bash
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNMZ_CUDA=ON   # needs the CUDA Toolkit (nvcc)
cmake --build build-cuda --config Release
./build-cuda/neuromz show device
```

The program itself links nothing of CUDA:
`-DNMZ_CUDA=ON` also builds the CUDA module, `neuromz_cuda.dll` on Windows
or `libneuromz_cuda.so` on Linux, next to the program, which loads it the
first time it uses the GPU. The module is looked for next to the program,
then where `cuda_module = PATH` in client.conf says (its file or its folder;
or the variable `NMZ_CUDA_MODULE`). Without it the program computes on the
CPU, and `show device` says what is missing and how to add it (`cuda   not
usable: no CUDA module: … the NeuroMZ CUDA package has it there (from source:
configure with -DNMZ_CUDA=ON), or set cuda_module to its folder`); a module
of another version is refused with both ABI numbers.

```
Device: cuda [auto] NVIDIA GeForce GTX 1660 Ti, 6144 MiB: a usable GPU was found (--device cpu for the CPU)
  compute capability 7.5; memory 6144 MiB, 5122 MiB free
  held by this program: 0.0 MiB now, 0.0 MiB at most; it may hold 5122 MiB (NMZ_CUDA_MEMORY)
  requested: auto (the default); how it was chosen: auto: CUDA device found (NVIDIA GeForce GTX 1660 Ti)
CPU kernels: fast (avx2+fma, 1 thread); --cpu-kernels reference for the reference loops (trace, step, gradcheck and compare always use them)
GPU driver: native (cuDNN: ...)
Devices:
  cpu    ready: host CPU (1 thread)
  cuda   ready: NVIDIA GeForce GTX 1660 Ti, compute capability 7.5, 6144 MiB
```

`--device auto` (the default) trains on the GPU when the CUDA module and a
usable GPU are there, otherwise on the CPU — `new` and `train` say which and why:

```
  device                   cuda            [auto]    NVIDIA GeForce GTX 1660 Ti, 6144 MiB: a usable GPU was found (--device cpu for the CPU)
```

`--device cpu|cuda` chooses (`neuromz --device cpu train ...`, or when
starting the shell); in the shell `set device cuda` switches, `train ...
--device cpu` uses another device for one run, and `show device` shows the
GPU's memory. Without a GPU to use (no module, no NVIDIA driver, no GPU) the
program computes on the CPU and notes only `device cpu [auto] no usable
GPU, using the CPU`; `show device` gives the reason (`no NVIDIA driver is
installed: …`). A GPU that is there but cannot be used (older than compute
capability 7.5, a driver older than CUDA 13) is named in that line, with
what to do. `--device cuda` then fails with
the reason. Model files
are the same on both: train on the GPU, `trace` it on a laptop. After a GPU
run, `train` reports the memory it took; out of GPU memory is an error that
suggests a smaller `--batch`, never a crash.

The character Transformer preset, 2 epochs on Alice: **1.1 s on a GTX 1660
Ti, 16.5 s on one CPU core**, the same losses to six digits. The library's
README has the [CPU / OpenMP / GPU table](https://github.com/mzprog/neuromz#on-the-gpu)
(10× for the MNIST CNN to ≈ 240× for a 25 M-weight Transformer). Tiny nets
are the exception: XOR or Iris train faster on the CPU (each GPU operation
costs a launch that their arithmetic does not repay), and `train` says so.

## Remote mode

The same commands, computed by a
[neuromz-server](https://github.com/mzprog/neuromz-server) — say a desktop
with a GPU — while you type on a laptop. The program talks to it over the
[NeuroMZ protocol](https://github.com/mzprog/neuromz-protocol): one TCP
connection per run, the token proved in the handshake (an HMAC-SHA256 over
fresh nonces — it never crosses the network, and the server proves it
holds the token's key too), files in chunks with their SHA-256, the
training progress pushed by the server. There is no TLS yet: beyond a
trusted network, use an SSH tunnel or a VPN. The default port is 6769
(N-R-M-Z on a phone keypad).
Without a remote profile nothing changes: local mode is exactly what it
was (same output, same model files).

Servers are profiles in `client.conf` — `~/.config/neuromz/client.conf` on
Linux and macOS (`$XDG_CONFIG_HOME/neuromz/` when that is set), `%APPDATA%\NeuroMZ\client.conf` on Windows, or the file
named by `NEUROMZ_CLIENT_CONFIG`:

```ini
default = gpu              ; the profile used when no --profile is given (else: local)

[gpu]
host = 192.168.1.20        ; or host = 192.168.1.20:6769 (not a URL)
port = 6769
token = nmz_3f6c...        ; from the server's admin: neuromz-server --new-token NAME train
save = server              ; where trained models go: server (its store) or client (download them)

[work]                     ; a server with user accounts
host = 192.168.1.20
user = alice               ; the password: password_command, password_env, password (saved here) or a prompt
password_command = pass show neuromz/alice
project = forecasts        ; optional: the project to work in

[local]
mode = local
```

`--profile NAME` picks a profile, `--host HOST[:PORT]`, `--token TOKEN`,
`--user NAME` and `--project NAME` override it or stand alone (anywhere on
the command line, like every global option; `--profile local` always means
this machine). A program that
holds a token refuses a server that offers no authentication (anyone on
the path could pose as it); without a token it uses such a server as
`anonymous`. A run says once where it runs (`=> server HOST:PORT
(profile)`); `--verbose` adds the user, the project and every upload:

```
$ neuromz --profile gpu show device --full
=> server 192.168.1.20:6769 (gpu)
Device on server 192.168.1.20:6769: cuda (the server's default; --device or `set device` asks for another)
  cpu    ready: host CPU (1 thread), CPU kernels fast (avx2+fma)
  cuda   ready: NVIDIA GeForce GTX 1660 Ti, compute capability 7.5, 6143 MiB (5132 free; jobs hold 0.0 MiB, may hold 5132)
         ...
Server: neuromz-server 2.1.0, protocol 1.1, library 2.1.0; you are alice (session c1)

$ neuromz --profile gpu new --preset mnist-cnn --name digits
=> server 192.168.1.20:6769 (gpu)
Network: conv2d 1x28x28->8x26x26 relu, maxpool2d 8x26x26->8x13x13, conv2d 8x13x13->16x11x11 relu, maxpool2d 16x11x11->16x5x5, flatten 16x5x5->400, dense 400->64 relu, dense 64->10 softmax
27562 parameters, loss cross_entropy, adam lr 0.001

$ neuromz --profile gpu -m digits train mnist --epochs 1
=> server 192.168.1.20:6769 (gpu)
Trained 1 epoch: loss 0.0618284, accuracy 98.1%, 2.9s

$ neuromz --profile gpu -m digits test mnist:test
=> server 192.168.1.20:6769 (gpu)
Tested on mnist:test: 10000 samples
  loss 0.0666078   accuracy  97.8%
  ...
$ neuromz --profile gpu -m digits save digits.nmz       # download: the same file on every device
$ neuromz -m digits.nmz trace --sample 1                     # ... and look inside it locally
```

What works remotely:

| command | remotely |
|---|---|
| `new ... --name NAME` | builds the model on the server (with the explanation); `--name` names it there, a model of the server's store from the start; `models rename OLD NEW` renames one with its saved versions |
| `-m NAME` / `load NAME` | uses a model on the server; `load FILE` uploads a file |
| `save FILE` | downloads the current model: the only command that does (work runs where the model is) |
| `train`, `test`, `predict`, `generate` | run on the server, with every option; `train` shows the epochs live (events pushed by the server on the same connection) |
| `trace`, `step --verbose`, `compare` | the server makes the pass and the library's views from the program's sample; only the printed lines (and `compare`'s numbers) come back: the same output as locally |
| `show`, `show params`, `vocab`, `weights`, `filters`, `sample N` | shown here from the model's structure and the values each view prints, never a download (GPT-2 small: 1.1 MiB instead of 476); `show sample` predicts on the server |
| `show stages`, `show weights --stage S`, `show values` | the network explorer's views: only the slice asked for comes back, never the model (an older server cannot, and the program says so) |
| `embed`, `collections`, `search`, `generate --context NAME`, `chat --context NAME` | collections of the current project on the server; a file added is uploaded (resumable) and chunked and embedded there by a `collect` job (an older server refuses in a sentence) |
| `show gates`, `show attention` | computed on the server over `--text`, `--data FILE` (the excerpt is sent) or the model's training data there; the numbers come back, printed as locally |
| `show device` | the server's devices, memory and version |
| `step`, `gradcheck`, `compare`, `reinit`, `set` | on the server: `step` changes the model's current version in place (no new version), its optimizer state kept with it; `set` too; `reinit` makes a new version; all three wait while a training job of the model is queued or running; `compare NAME...` takes models on the server |
| `chat` | the same conversation, in a chat session on the server that keeps the model's cache between turns |
| `import` | the checkpoint's files sent (resumable) and imported on the server: the same model as a local import (`--name NAME`, `--overwrite`) |
| `show server`, `show progress-status` | the server's limits, model cache, settings and capabilities; the queue's progress, one line per batch and job |
| `jobs list\|show\|wait\|output\|cancel\|retry\|delete`, `batch create\|list\|show\|cancel\|delete`, `models list\|delete`, `datasets list\|upload\|delete`, `new --overwrite` | the queue (read in pages; `help jobs`, `help batch`) and the store; `datasets upload FILE...` sends data without a job (`help datasets`) |
| `--detach`, `--queue-batch B` (train, test, predict --data, show importance) | submit a job without waiting / into a batch; `jobs wait ID` follows it |
| `project`, `user`, `token`, `grant`, `revoke`, `quota`, `retention`, `settings` | projects, accounts, API tokens and settings on a server with user accounts |

Data files named on the command line are uploaded when a command needs
them — once: datasets are named after the file and its SHA-256, so a file
the server already has is not sent again. `--device` asks the server for a
device; `save = client` in the profile keeps trained models out of the
server's store (download them with `save FILE`). In the shell the prompt
names you as the server knows you, the server and the model
(`laptop@192.168.1.20[digits]>`). `show device` there is the server's device;
`set device` is this computer's.

## The beginner path

Give the layer sizes; NeuroMZ picks everything else (`new 2 4 1` prints
two lines: the layers and the parameters) **and with `--explain` tells you
why**:

```
$ ./build/neuromz new 2 4 1 -o xor.nmz --explain
Input 2   2 value(s) per sample
  dense 2->4               tanh            [default] zero-centred and smooth; in small nets it trains more reliably than relu, ...
  output 4->1              sigmoid         [default] 1 output -> squashed into (0,1), a natural fit for 0/1 targets
    init layer 0 (dense)   xavier          [auto]    Glorot/Xavier: Var(W) = 2/(fan_in+fan_out), keeps tanh/sigmoid layers in their useful range
    init layer 2 (dense)   xavier          [auto]    Glorot/Xavier: Var(W) = 2/(fan_in+fan_out), keeps tanh/sigmoid layers in their useful range
  loss                     mse             [default] squared error is the textbook pairing for a sigmoid output: delta = (y-t)*f'(z)
  normalize                none            [default] inputs are used as they are
  optimizer                sgd             [default] gradient descent with momentum: the textbook method
  learning rate            0.5             [default] 0.5 suits squared error on sigmoid outputs, whose gradients are small (<= 0.25*error)
  momentum                 0.9             [default] 0.9 averages recent gradients: smoother steps and faster progress across plateaus
  schedule                 constant        [default] the same learning rate in every epoch
  batch size               32              [default] mini-batches of 32 (full batch when the dataset is smaller): ...
  max epochs               5000            [default] at most 5000 passes over the data, so training always ends
  target loss              0.001           [default] stop when the average 1/2*error^2 <= 0.001 (outputs within ~0.045 of their targets)
  shuffle                  on              [default] visit samples in a new random order every epoch
  seed                     483920157361    [random]  new initial weights each time; --seed with this number makes the same model again
  device                   cpu             [auto]    no usable GPU, using the CPU
Created a network with 17 parameters.
Saved to xor.nmz

$ ./build/neuromz -m xor.nmz train examples/xor.csv -o xor.nmz
Converged after 172 epochs: loss 0.000993896 <= 0.001, accuracy 100.0%, 0.0s
Saved to xor.nmz

$ ./build/neuromz -m xor.nmz predict 1 0
output:  0.953803
```

With two or more outputs, quick mode uses softmax + cross-entropy (one class
per sample). A CSV whose last column is a text label is one-hot encoded
automatically, and the class names are stored with the model:

```
$ ./build/neuromz new 4 8 3 -o iris.nmz
$ ./build/neuromz -m iris.nmz train examples/iris_train.csv -o iris.nmz
$ ./build/neuromz -m iris.nmz test examples/iris_test.csv
Tested on examples/iris_test.csv: 30 samples (0.0s)
  loss 0.0561373   accuracy  96.7%
  confusion matrix (rows = true class, columns = predicted)
                     setosa versicolor  virginica
          setosa         10          0          0
      versicolor          0         10          0
       virginica          0          1          9
```

(The outputs in this README come from a build without CUDA and the
default fast CPU kernels. `--cpu-kernels reference` computes with the
reference loops instead, which round differently in the last digits: this
Iris run then reaches 100% on the test set. The longer walkthroughs and
"Results" below were measured with the reference loops, before the fast
kernels became the default; rerun now, their numbers differ in the same
way.)

Run `neuromz` with no arguments for an interactive shell (same commands; type
`help`). Scripts can be piped into it: `./build/neuromz < lesson.txt`.

## MNIST: a CNN from the command line

```
$ cmake --build build --target data
$ ./build/neuromz new --preset mnist-cnn -o cnn.nmz --explain
Input 1x28x28   1 channel(s) of 28x28 per sample
  conv 1x28x28->8x26x26    8x 3x3 relu     [yours]   max(0,z): cheap and does not saturate for z > 0 (units can die)
  maxpool 8x26x26->8x13x13 2x2             [default] keeps the largest value of each window; halves the map for a 2x2 window
  conv 8x13x13->16x11x11   16x 3x3 relu    [yours]   max(0,z): cheap and does not saturate for z > 0 (units can die)
  maxpool 16x11x11->16x5x5 2x2             [default] keeps the largest value of each window; halves the map for a 2x2 window
  flatten 16x5x5->400                      [auto]    dense layers need a flat vector: the maps are laid out in one row
  dense 400->64            relu            [yours]   max(0,z): cheap and does not saturate for z > 0 (units can die)
  output 64->10            softmax         [yours]   probabilities over classes that sum to 1
  ...
  normalize                zscore          [yours]   inputs -> mean 0, std 1 (fitted at the first train, stored in the model)
  optimizer                adam            [yours]   Adam: per-weight step sizes, robust for conv nets
  ...
  schedule                 cosine          [yours]   cosine decay of the learning rate over the epochs
    end rate               0               [yours]   the rate the cosine ends at, whatever the run's rate (--min-lr 10% follows it)
  batch size               32              [yours]   mini-batches of 32 (the whole set when it is smaller): one update per batch
  max epochs               3               [yours]   at most 3 passes over the data
  ...
Created a network with 27562 parameters.
Saved to cnn.nmz

$ ./build/neuromz -m cnn.nmz train mnist -o cnn.nmz --verbose
Training on mnist: 60000 samples, 784 input(s), 10 output(s)
  device: cpu [auto] no usable GPU, using the CPU
  adam lr 0.001 (beta1 0.9, beta2 0.999, eps 1e-08), cosine schedule to 0, batch 32, max epochs 3, target loss 0, shuffle on
  (each epoch line: the whole training set re-evaluated after the epoch's updates)
  epoch      1   loss 0.061828   (ppl   1.06)  train accuracy  98.1%   lr 0.001      15.1s
  epoch      2   loss 0.051826   (ppl   1.05)  train accuracy  98.4%   lr 0.00075    31.3s
  epoch      3   loss 0.025918   (ppl   1.03)  train accuracy  99.2%   lr 0.00025    51.9s
  (input normalization was fitted on this data and is now part of the model)
Finished 3 epoch(s): loss 0.0259176, accuracy  99.2% on the training set, 51.9s
Saved to cnn.nmz

$ ./build/neuromz -m cnn.nmz test mnist
Tested on mnist: 10000 samples (0.4s)
  loss 0.0366841   accuracy  98.8%
  confusion matrix (rows = true class, columns = predicted)
                      0      1      2      3      4      5      6      7      8      9
               0    974      0      0      0      2      0      1      1      2      0
               1      0   1128      3      0      0      0      1      1      2      0
               2      4      0   1020      0      2      0      0      5      1      0
               3      1      0      0    996      0      6      0      3      4      0
               4      0      0      0      0    976      0      1      0      0      5
               5      2      0      1      2      0    881      1      0      5      0
               6      4      1      0      0      2      4    945      0      2      0
               7      1      3      5      1      1      0      0   1013      1      3
               8      2      0      1      1      1      1      0      3    960      5
               9      1      4      1      0      6      3      0      4      3    987
```

The preset starts from random weights, so the numbers differ a little
from run to run (`new --preset mnist-cnn --seed N` repeats a run). On a
terminal, training shows a live line
(`epoch 2/3 [#########.....] 61%  batch loss 0.0412      25.0s`) that is left out
when the output is redirected. `--limit N` trains or tests on the first N
images for quick experiments: `train mnist --limit 2000 --epochs 1`.

The preset `mnist-mlp` (784 → 128 relu → 10 softmax) is the fully connected
baseline. Look at what the network learned and at single digits (the empty
border rows of the digit are trimmed here):

```
$ ./build/neuromz -m cnn.nmz show sample 1
Sample 1 of mnist:test, label 7
  +--------------------------------------------------------+
  |            --##**++::..                                |
  |            %%@@@@@@@@@@################**::            |
  |            ::==--==**%%@@%%@@@@@@@@%%@@@@++            |
  |                      ..::  ::::::::..%%@@==            |
  |                                    --@@##..            |
  |                                  ..%%@@--              |
  |                                  ++@@%%::              |
  |                                ::@@@@::                |
  |                                ++@@##                  |
  |                                ##@@::                  |
  |                              ==@@**                    |
  |                            --@@%%::                    |
  |                          ..%%@@**                      |
  |                          ##@@%%..                      |
  |                        ..@@@@--                        |
  |                      ..%%@@==                          |
  |                      ++@@@@::                          |
  |                    ::@@@@@@::                          |
  |                    ==@@@@%%..                          |
  |                    ==@@##..                            |
  +--------------------------------------------------------+
  prediction: 7 (100.0%)
       0   0.00% 
       1   0.00% 
       2   0.00% 
       3   0.00% 
       4   0.00% 
       5   0.00% 
       6   0.00% 
       7 100.00% ########################################  <
       8   0.00% 
       9   0.00%

$ ./build/neuromz -m cnn.nmz show filters
[layer 0] conv2d: 8 filters of 3x3 over 1 channel(s)   (each filter scaled to its own min..max: ' ' lowest, '@' highest)
   f1         f2         f3         f4         f5         f6         f7         f8        
  |@@@@++|  |::--@@|  |@@++..|  |......|  |@@**%%|  |##@@##|  |##****|  |%%  @@|  
  |--##++|  |..  **|  |--::..|  |--==::|  |::**  |  |..%%--|  |  @@##|  |..@@::|  
  |==  %%|  |++**..|  |--    |  |**@@  |  |::  ++|  |  %%##|  |==@@%%|  |::%%##|  
  filter 1, channel 1, row by row:  [ 0.809  0.733  0.212]  [-0.105  0.560  0.170]  [ 0.045 -0.613  0.644]
  ...
```

### Presets are files

`new --preset NAME` reads `NAME.preset` in the presets folder next to
client.conf: `new`'s arguments, one per line, with `#` comments that give the
reason for each choice. Six ship with the program (`mnist-mlp`, `mnist-cnn`,
`cifar10-cnn`, `names-lstm`, `char-gpt`, `arabic-gpt`) and are copied into the
folder the first time a preset is needed; from then on they are yours to edit,
delete or add to:

```sh
neuromz preset list                         # each preset and what it is for
neuromz preset show char-gpt                # its arguments (--verbose: the file, with the reasons)
neuromz preset save tiny 2 8:relu 1 --loss bce
neuromz new --preset tiny --epochs 50       # options after the preset add to it or change it
neuromz preset delete tiny
neuromz preset restore                      # the shipped ones again (or: preset restore NAME)
```

### CIFAR-10: colour images

```sh
cmake --build build --target data-cifar10    # ~163 MB, checksums verified
neuromz new --preset cifar10-cnn -o c.nmz    # the mnist-cnn layers on 3x32x32
neuromz -m c.nmz train cifar10 -o c.nmz      # 50 000 images
neuromz -m c.nmz test cifar10                # 10 000 test images
neuromz new 3x32x32 64:conv:k=3:relu:pad=same 64:conv:k=3:relu:pad=same 64:pool:k=2 \
  128:conv:k=3:relu:pad=same 128:conv:k=3:relu:pad=same 128:pool:k=2 256:conv:k=3:relu:pad=same \
  256:conv:k=3:relu:pad=same 256:pool:k=2 256:relu 256:dropout:rate=0.5 10:softmax --batch 64 --epochs 15 --schedule cosine \
  --device cuda -o v.nmz                     # 3 VGG stages, 2.2 M weights
```

The data names are `cifar10` (training set for `train`, test set for
`test`), `cifar10:train` and `cifar10:test`, read from
`data/cifar-10-batches-bin/` (or `$NEUROMZ_DATA`). `cifar10-cnn` reaches
about 65% test accuracy in 10 epochs; the VGG-style net about 82% after 10 of its 15
epochs (measured on a GTX 1660 Ti with the earlier code, 30 s per epoch; on the CPU, an
OpenMP build shares each sample's convolutions among the threads: 4.3x on six cores of the
Windows machine; both with earlier 2.1.0 development code).

## Text: a character RNN

A character model reads text one Unicode character at a time and learns to
predict the next one. Names work best as one item per line: the newline is
the "end of name" token, so the model can be asked for whole new names.

```
$ ./build/neuromz new text 16 16:embed 128:rnn 53:out --vocab examples/names_en.txt --items --length 20 --seed 4 -o names.nmz
text 16 -> embed 16 -> rnn 128 -> out 53   (26,501 parameters)
Saved to names.nmz
$ ./build/neuromz new text 16 16:embed 128:rnn 53:out --vocab examples/names_en.txt --items --length 20 --explain
  embed 53 chars->16                       [default] a learned vector per character (row id of a V x D table)
  rnn Tx16->Tx128          tanh            [default] h_t = tanh(x_t W_xh + h_{t-1} W_hh + b): the time loop and BPTT run inside the layer
  layernorm Tx128                          [default] part of the output: each position's vector -> mean 0, variance 1, ...
  output Tx128->Tx53       softmax         [default] a table of its own: the width that reaches it (128) is not embed's (16), ...
  ...
  vocabulary               53 chars        [data]    from examples/names_en.txt: 36123 characters; stored in the model, ...
  items                    one per line    [yours]   newline = end of an item: `generate --count N` makes N separate items
  sequence length          16              [default] characters per training sequence = steps of backpropagation through time
  carry state              off             [default] every sequence starts from a zero state; sequences are shuffled
  validation               10%             [default] that share of the lines, taken at random, is held out: train and validation loss are reported every epoch
  clip norm                5               [default] if the gradient's global L2 norm exceeds this, scale it down (exploding gradients)
  patience                 3               [default] stop when the validation loss has not improved for this many epochs; keep the best

$ ./build/neuromz -m names.nmz train examples/names_en.txt -o names.nmz --verbose
  ...
5163 lines: 4647 train, 516 validate (taken at random; --val 0: all of them train)
  epoch      1   loss 2.2329     (ppl   9.33)  val 2.2812    (ppl   9.79) *  val accuracy  28.6%   lr 0.003       0.6s
  ...
  epoch     16   loss 1.7903     (ppl   5.99)  val 1.9981    (ppl   7.37) *  val accuracy  35.4%   lr 0.003      10.2s
  ...
Early stop after 19 epoch(s) (no better validation loss since epoch 16): kept the weights of epoch 16, loss 1.7903, accuracy  41.0% on the training set (re-evaluated with the kept weights), 12.5s
  validation (516 lines taken at random): loss 1.99809, perplexity 7.375, accuracy 35.4%
Saved to names.nmz

$ ./build/neuromz -m names.nmz generate --count 10 --new-only
   1. Danne
   2. Corlene
   3. Shanton
   ...
  10. Sichie
```

Without `--seed` the numbers differ from run to run: a new model starts
from random weights, and the seed also fixes the shuffling and the
validation lines.

`*` marks a new best validation loss; with `--patience` training stops when
it has not improved for that many epochs and keeps the best weights.
`generate` continues its first argument (`generate "Mar"`, or `--file FILE`)
for the model's length (`--length 20` at `new`, `set length N`, or
`generate --length N`; there is no default); options: `--temperature X` (the
model's, else 0.7; below 1 safer, above 1 wilder), `--end TEXT` (stop when
the model writes it), `--top-k K`, `--seed N` (same seed, same text),
`--count N` (distinct items, generated as one batch: item k is exactly
what `--seed` + k gives alone), `--new-only` (skip names that are already in
the training data: `train` stores the file's path and, for one-item-per-line
data, a hash of every item in the model, so this works without the file;
`--data FILE` uses another list), `--out FILE` (each result to a file;
`{n}` its number with `--count`) and `--run CMD` (a command on this machine
after each result, `{out}` its file). `generate TEXT --top N` builds the text
one character or token at a time, chosen by you from the N most likely next
ones (numbered, with their probabilities; 0, Ctrl-D or Ctrl-C ends and
prints the text). In the shell, `! COMMAND` runs a
command of the system's shell here. `show vocab` lists the characters with their
counts. The perplexity e^loss reads as "as unsure as a uniform choice among
that many characters".

**Arabic** works the same way, because tokens are code points, not bytes
(each Arabic letter is 2 bytes of UTF-8; invalid UTF-8 is read as U+FFFD and
reported):

```
$ ./build/neuromz new text 16 16:embed 128:rnn 37:out --vocab examples/names_ar.txt --items --length 20 -o ar.nmz
$ ./build/neuromz -m ar.nmz train examples/names_ar.txt -o ar.nmz
$ ./build/neuromz -m ar.nmz generate --count 10
```

> Terminals differ in how they display right-to-left text: some shape and
> order Arabic correctly, others show isolated letters or reverse the order.
> NeuroMZ prints the characters in logical order as UTF-8; where the trace
> prints one character per column you see the isolated letter forms the
> model actually works with. `--ascii` prints code points (`U+0645`) instead.

**Running text** uses the hidden state across batches (truncated
backpropagation through time):

```
$ cmake --build build --target data-text
$ ./build/neuromz new text 64 32:embed 128:rnn 75:out --vocab data/alice.txt --lr 0.004 --batch 16 -o alice.nmz   # 64-step windows, state carried
$ ./build/neuromz -m alice.nmz train data/alice.txt -o alice.nmz
$ ./build/neuromz -m alice.nmz generate "Alice " --length 300 --temperature 0.7
```

Your own text models write every layer, in the numeric style of `new 2 4 1`:
`new text 100 32:embed 256:rnn 75:out --vocab FILE --carry --clip 1 --patience
5 --val 0.05` (the length first, `WIDTH:embed`, the layers, and `SIZE:out`
whose number is the vocabulary's size; `new` says it when it differs);
`train FILE --val-file OTHER` validates on a separate file instead of the
last part of FILE.

### Trace a sequence: recurrence and BPTT, step by step

`trace --text TEXT` (or `--sample N --data FILE`) runs one sequence through
the net and prints it unrolled through time — for one hidden unit
(`--unit J`; by default the one that changes most) every term of
h_t = tanh(x_t·W_xh + h_{t−1}·W_hh + b), and the next-character
probabilities:

```
$ ./build/neuromz -m names.nmz trace --text "Christopher"
TRACE of one sequence (10 steps): every value of the forward and backward pass, unrolled through time

input : C h r i s t o p h e
target: h r i s t o p h e r
(the target is the input shifted by one character: at every step the net predicts the next one)
  ...
────────────────────────────────────────────────────────────────────────
RNN UNROLLED THROUGH TIME   the same weights at every step; h carries the past forward
────────────────────────────────────────────────────────────────────────
  h_t = tanh(x_t·W_xh + h_{t-1}·W_hh + b)      shown for hidden unit j = 96 of 128 (the unit that changes most here; choose with --unit J)
  x_t = the layer's input at step t, h_{-1} = 0 (or the carried state)

  t=0   input C    h_t[96] = tanh(0.1129 + 0.0000 + 0.0456) = tanh(0.1585) = 0.1572
        x_t·W_xh[:,j]   h_{t-1}·W_hh[:,j]   b[j]
        next: h     43.3% █████████████   <- target
              l      7.5% ██
              ⏎      6.6% ██
              b      3.3% █
              a      2.9% █
        target h: p = 0.4328, loss -log p = 0.8376

  t=1   input h    h_t[96] = tanh(-0.2077 + -0.0487 + 0.0456) = tanh(-0.2108) = -0.2077
        x_t·W_xh[:,j]   h_{t-1}·W_hh[:,j]   b[j]
        next: a     61.6% ██████████████████
              r     13.6% ████   <- target
              e      6.6% ██
              i      6.3% ██
              o      2.7% █
        target r: p = 0.1359, loss -log p = 1.9961

  ...
────────────────────────────────────────────────────────────────────────
HIDDEN STATE OVER TIME   rows = hidden units, columns = time steps
────────────────────────────────────────────────────────────────────────
  ' ' = -1 ... '+' = 0 ... '@' = +1   (tanh range)
        Christophe
      1 +.*. @%.@ 
      2 +#.  #.@@ 
      3 =%+      .
  ...
```

The backward part shows backpropagation through time — how the gradient for
h_t is assembled from the output at t and from step t+1, shrunk by tanh′, and
passed back — and then the key picture: the gradient of the **last**
character's loss alone, followed back through time:

```
────────────────────────────────────────────────────────────────────────
VANISHING / EXPLODING GRADIENTS   the loss of the LAST character only, followed back in time
────────────────────────────────────────────────────────────────────────
  |dL_last/dh_t|: how strongly the last prediction can still teach step t

  step   char  |dL/dh_t|   x/step  (log scale)                   
  t=9    e        0.1518           ██████████████████████████████
  t=8    h        0.1573  x1.036   ██████████████████████████████
  t=7    p        0.1566  x0.995   ██████████████████████████████
  t=6    o        0.1238  x0.791   ███████████████████████████   
  t=5    t        0.0983  x0.794   ████████████████████████      
  t=4    s        0.0941  x0.957   ███████████████████████       
  t=3    i        0.0963  x1.023   ████████████████████████      
  t=2    r        0.0780  x0.810   █████████████████████         
  t=1    h        0.0605  x0.776   ██████████████████            
  t=0    C        0.0751  x1.242   ████████████████████          

  bars: log scale over 1.0 decade(s). Each step back multiplies |dL/dh| by 0.925 on average;
  after 9 steps 0.49 of the h-gradient is left.
  A vanishing gradient.
```

On a 64-character window of Alice only about 3e-11 of it is left after 63
steps (see `compare` below). The trace then shows the gradient clipping
decision (here `global gradient norm sqrt(sum of all g²) = 4.8545 <= clip
5.0000  ->  unchanged`) and the Adam update for every weight. `step` applies it.

## RNN vs LSTM: why gates matter

A vanilla RNN squeezes the whole past into h_t = tanh(x_t·W_xh + h_{t−1}·W_hh
+ b). Learning "what happened 40 characters ago" needs a gradient to travel
40 steps back, and every step multiplies it by W_hhᵀ and by tanh′ ≤ 1: it
shrinks geometrically (the trace above: ×0.93 per step). An **LSTM** adds a
second state, the *cell* c, that is updated by addition and controlled by
gates — numbers between 0 and 1 computed from x_t and h_{t−1}:

```
i, f, o = σ(x_t·W_x + h_{t−1}·W_h + b)   input, forget, output gates
g       = tanh(x_t·W_x + h_{t−1}·W_h + b) candidate
c_t     = f ⊙ c_{t−1} + i ⊙ g             keep part of the old memory, write some new
h_t     = o ⊙ tanh(c_t)                   show part of it
```

Backwards, ∂L/∂c_{t−1} = ∂L/∂c_t ⊙ f: along the cell the gradient is only
multiplied by the forget gate — no weight matrix, no tanh′. A cell whose
forget gate stays near 1 passes the gradient back almost untouched: the
"gradient highway". A **GRU** gets a similar path with two gates:
h_t = z ⊙ h_{t−1} + (1 − z) ⊙ h~, where the update gate z decides how much
of the old state to keep (NeuroMZ uses the original formulation of Cho et
al. 2014: the reset gate applied before the product with W_h).

```bash
./build/neuromz new text 64 32:embed 128:rnn 75:out --vocab data/alice.txt --lr 0.01 --batch 16 --seed 1 -o alice-rnn.nmz
./build/neuromz new text 64 32:embed 64:lstm 75:out --vocab data/alice.txt --lr 0.01 --batch 16 --seed 1 -o alice-lstm.nmz   # the weights of a 128:rnn
./build/neuromz new text 64 32:embed 75:gru 75:out --vocab data/alice.txt --lr 0.01 --batch 16 --seed 1 -o alice-gru.nmz
./build/neuromz -m alice-lstm.nmz train data/alice.txt -o alice-lstm.nmz   # and the same for alice-rnn.nmz and alice-gru.nmz
./build/neuromz new text 64 32:embed 64:lstm 64:dropout:rate=0.2 64:lstm 75:out --vocab data/alice.txt   # stacked
```

`64:lstm` has about as many weights as `128:rnn` (four gates per cell), so
the comparisons below are fair: every model has 29–33 k parameters.
Recurrent matrices start orthogonal (all singular values 1), and the forget
gate's bias starts at 1, so a new cell keeps ~73 % of its memory per step
(`64:lstm:forget_bias=2` to change it; `new --explain` prints what each choice means).

### Every gate, with real numbers

`trace` on an LSTM shows, for one cell (`--unit J`; by default the one whose
output changes most), every gate at every step: the three terms of its
input, the sigmoid, and a bar for how open it is; then the cell update and
the output:

```
$ ./build/neuromz -m alice-lstm.nmz trace --text "the Queen said"
LSTM UNROLLED THROUGH TIME   gates decide what the cell forgets (f), writes (i, g) and shows (o)
────────────────────────────────────────────────────────────────────────
  for cell j = 46 of 64 (the cell whose output changes most here; choose with --unit J)
  ...
  t=1   input h   
     i  input gate  =    σ(  -1.332 +   -0.667 +   0.293) =    σ( -1.706) =  0.154 ███·················
     f  forget gate =    σ(  -1.332 +   -0.358 +   0.490) =    σ( -1.200) =  0.232 █████···············
     g  candidate   = tanh(  -1.294 +    0.741 +  -0.167) = tanh( -0.720) = -0.617     ██████|          
     o  output gate =    σ(  -0.629 +    0.850 +   0.319) =    σ(  0.540) =  0.632 █████████████·······
     c_t = f·c_{t-1} + i·g = 0.232·-0.641 + 0.154·-0.617 = -0.148 + -0.095 = -0.243           ██|          
     h_t = o·tanh(c_t) = 0.632·-0.238 = -0.151
        next: e     89.5% ███████████████████████████   <- target
              i      6.3% ██
  ...
────────────────────────────────────────────────────────────────────────
GATE ACTIVITY OVER TIME   cell 46: one row per gate, columns = time steps
────────────────────────────────────────────────────────────────────────
  gates: ' ' = 0 (closed) ... '@' = 1 (open);   g, c, h: ' ' = -m ... '+' = 0 ... '@' = +m
                 the␣Queen␣sai
  i input gate   #.*%% .+%@##%
  f forget gate  .:%:##-+#.#=*
  o output gate  .*%::*-@@@=#@
  g candidate    .: @@.. -@.  
  c cell         :=:#@%*--#=: 
  ...
```

(The three numbers in each gate are x_t·W_x, h_{t−1}·W_h and the bias. In
the heatmap gates go from ' ' (closed) to '@' (open); g, c and h from ' '
(−m) through '+' (0) to '@' (+m).)

The trace goes on with every cell's forget gate over time, the backward
pass with ∂L/∂h *and* ∂L/∂c per step, and the vanishing-gradient view
along both paths. GRU models show z, r, h~ and h_t
the same way. `--layer N` picks a layer of a stacked model.

### Gradient survival, side by side

`compare` takes trained models and one text and shows how much of the **last
character's** loss gradient reaches each earlier step — for the RNN along h,
for the LSTM along h and along c, plus the product of the forget gates (what
the cell path alone would keep), and for the GRU along h and through its
update gates. Three models trained on Alice with the same number of weights,
on 65 characters of the validation part (some rows and the explanation
lines left out):

```
$ ./build/neuromz compare alice-rnn.nmz alice-lstm.nmz alice-gru.nmz --data data/alice.txt --from 140000 --chars 65
text (64 steps; the models predict the last character from all before it):
  re!” said the King triumphantly, pointing to the
tarts on the tab

models (recurrent layer 1 of each):
  A  alice-rnn.nmz        rnn 128, 32939 parameters            loss of the last prediction 0.751
  B  alice-lstm.nmz       lstm 64, 32235 parameters            loss of the last prediction 0.389
  C  alice-gru.nmz        gru 75, 32550 parameters             loss of the last prediction 0.866

  back  char     A rnn h   B lstm h   B lstm c      B Π f    C gru h      C Π z
     0  a          1.000      1.000      1.000      1.000      1.000      1.000
     1  t          0.956      0.855      0.971      0.565      0.991      0.422
     2  ␣          0.487      0.715      0.776      0.288      0.697      0.094
     4  h          0.062      0.222      0.322      0.045      0.601      0.021
     8  o        3.7e-03      0.057      0.062    9.4e-03      0.242    2.0e-03
    16  e        8.8e-05    3.4e-03    3.6e-03    1.2e-03      0.032    5.2e-05
    24  n        1.1e-06    5.0e-04    7.2e-04    4.4e-04    5.7e-03    3.0e-06
    32  ,        5.1e-08    1.1e-04    1.3e-04    5.5e-05    2.3e-03    2.1e-07
    40  m        1.5e-09    1.4e-05    1.7e-05    1.8e-07    7.2e-04    1.3e-11
    48  i        5.7e-10    4.6e-06    6.1e-06    5.3e-08    2.5e-04    2.9e-12
    56  i        3.6e-11    5.2e-07    8.1e-07    2.9e-08    6.7e-05    2.0e-13
    63  r        3.2e-11    1.2e-07    1.5e-07    1.4e-11    1.5e-05    2.0e-17

the same on a log scale, one column per step back (0 at the left; '█' = 1, empty = below 1e-06):
  A rnn h    ████▇▆▆▅▅▅▅▄▄▄▄▃▃▃▃▃▂▂▂ ▁                                       
  B lstm h   ██████▇▇▇▇▆▆▆▆▆▆▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▄▃▃▂▂▂▂▂▂▂▂▂▂▂▂▁▁▁▂▁▁▁▁▁         
  B lstm c   ██████▇▇▇▇▆▆▆▆▆▆▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▄▃▃▂▂▂▂▂▂▂▂▂▂▂▂▁▂▂▂▂▁▁▁▁         
  B Π f      ███▇▇▇▆▆▆▆▅▅▅▅▅▅▅▅▅▅▄▄▄▄▄▄▄▃▃▃▃▃▃                               
  C gru h    █████████▇▇▇▇▇▇▇▇▆▆▆▆▆▆▆▆▅▅▅▅▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▃▃▃▃▃▃▃▃▂▂▂▂▂
  C Π z      ██▇▇▆▆▅▅▅▄▄▄▄▃▃▃▃▃▂▂▂▂▁▁▁▁▁▁▁▁▁                                 

summary
               x per step    x/step k>=       left at       left at    < 1% after
                    (all)            16          k=10         k=end              
  A rnn h          x0.681        x0.730        0.0011       3.2e-11       7 steps
  B lstm h         x0.777        x0.805         0.017       1.2e-07      13 steps
  B lstm c         x0.780        x0.807         0.018       1.5e-07      13 steps
  B Π f            x0.672        x0.677        0.0032       1.4e-11       8 steps
  C gru h          x0.838        x0.849         0.099       1.5e-05      22 steps
  C Π z            x0.543        x0.544       0.00027         2e-17       6 steps
  B: 0 of 64 cells keep at least half along the cell-state path over all 63 steps (Π f >= 0.5)
  C: 0 of 75 units keep at least half along the direct path over all 63 steps (Π z >= 0.5)
```

How to read it:

* **Far back, the RNN's gradient vanishes fastest.** From 16 steps back on,
  every step costs the RNN ×0.73, the LSTM's cell state ×0.81 and the GRU
  ×0.85; after 63 steps the RNN keeps 3e-11 of the gradient, the LSTM's cell
  1.5e-7 (about 5000× more) and the GRU 1.5e-5. The RNN's only path back
  goes through W_hhᵀ and tanh′ at every step.
* **Close to the last character the difference is larger still**: 10 steps
  back the RNN keeps 0.1 %, the LSTM 1.8 % and the GRU 10 %.
* **These gated models use no long highway on Alice.** Π f, what the cell
  path alone would keep, falls as fast as the RNN's gradient (0 of 64 cells
  keep half of their state over the 63 steps), and Π z collapses within a
  few steps: the GRU's gradient survives through its candidate path, not
  through z. `show gates` below shows why: the forget gates are mostly half
  closed.
* **The best of the three at the last prediction is the LSTM** (loss 0.39),
  and it has the best validation loss (1.563, against 1.609 for the GRU and
  1.623 for the RNN): for predicting the next character of Alice most of
  the information is in the last few characters, and what the gates buy is
  mainly a better use of them.

Which path a trained model uses is something it learns from the data and
the training, which is why `compare` measures it rather than assuming it
(`benchmark_gated.sh` prints the same table for Alice and Kalila wa-Dimna).

### What the gates do: `show gates`

```
$ ./build/neuromz -m alice-lstm.nmz show gates --data data/alice.txt --from 130000 --chars 14000
layer 1: lstm 32->64 (gates i f g o, forget bias 1, orthogonal init)
  gate                mean      < 0.1  0.1-0.5  0.5-0.9    > 0.9    (share of all 896000 values)
  i  input gate      0.498      20.9%    29.5%    28.9%    20.8%
  f  forget gate     0.443      26.0%    30.7%    27.0%    16.2%
  o  output gate     0.490      22.4%    29.2%    26.7%    21.7%

  mean forget gate f per cell (64 cells): how much of its state each one keeps per step
    0.0-0.1    0 
    0.1-0.2    0 
    0.2-0.3    4 ███████
    0.3-0.4   20 ████████████████████████████████████
    0.4-0.5   22 ████████████████████████████████████████
    0.5-0.6   15 ███████████████████████████
    0.6-0.7    2 ████
    0.7-0.8    1 ██
    0.8-0.9    0 
    0.9-1.0    0 
  mostly open (mean > 0.9): 0 of 64; mostly closed (mean < 0.1): 0 of 64
  longest memory (a state that is only multiplied by f halves after ln 0.5 / ln f steps):
    cell   52   mean f = 0.794   half-life ~ 3.0 steps
    cell   37   mean f = 0.686   half-life ~ 1.8 steps
    cell   50   mean f = 0.663   half-life ~ 1.7 steps
    cell   64   mean f = 0.595   half-life ~ 1.3 steps
    cell   33   mean f = 0.587   half-life ~ 1.3 steps
```

This model's forget gates sit around 0.44: no cell keeps its state for
long (the longest half-life is 3 steps), so the cell path carries little
from far back, as `compare` showed. The gates adapt to the data and the
training: a cell that does keep its state shows up here with a mean f near
1 and a long half-life, and `trace --unit J` follows it character by
character.

### Arabic prose, and normalisation

`cmake --build build --target data-text` also fetches *Kalila wa-Dimna* (كليلة ودمنة), Ibn
al-Muqaffaʿ's 8th-century book of fables and a classic of Arabic prose, from
Arabic Wikisource (240 k characters; source and licence in
[`examples/DATASETS.md`](examples/DATASETS.md)). `new text 64 32:embed 96:lstm
96:dropout:rate=0.1 96:lstm 53:out --vocab data/kalila.txt` is two stacked LSTMs (96
cells each, dropout between them) for it; `--preset arabic-gpt` is the shipped
Transformer.

The text is *partly* vocalised: about 1 % of its characters are tashkeel
(mostly tanwin ً ٌ ٍ and some shadda ّ), placed wherever an editor happened
to add them. `new ... --strip-diacritics` removes the harakat and the
tatweel ـ; `--unify-alef` also writes أ إ آ ٱ as ا. The choice is stored in
the model and applied to everything it reads — training text, the text
`generate` continues, `trace --text` — so `generate "قالَ"` works on a stripped model.

The trade-off:

* **Stripping** gives the model a smaller alphabet (53 → 45 characters for Kalila wa-Dimna) and a
  more predictable stream — it no longer has to guess where an editor put a
  tanwin — but it can no longer *write* the marks, and words that differ
  only in their vowels become the same string. The loss is not comparable
  one-to-one either: the stripped model predicts fewer, easier characters
  per word.
* **Unifying alef** goes further: همزة spelling (أ/إ/آ) is information in
  Arabic (أن vs إن), so a unified model cannot learn it. It helps only
  when the source is inconsistent about hamza, which matters more for
  informal text than for an edited classic.

Off is the default: the model learns the text as it is written.

---

## A small Transformer: what attention does

A recurrent network squeezes everything it has read into one state vector
and carries it forward one character at a time. A Transformer keeps a
vector for *every* character it has read and lets each position **look
back** at all of them, choosing with learned weights which ones matter.
NeuroMZ has a decoder-only Transformer, GPT-style:

```
embedding → position encoding → block → block → LayerNorm → output (tied to the embedding) → softmax
block:  h = x + attention(LayerNorm(x))      y = h + feed-forward(LayerNorm(h))
```

```bash
./build/neuromz new --preset char-gpt -o gpt.nmz     # 32 043 weights: the size of a 64-cell LSTM
./build/neuromz -m gpt.nmz train data/alice.txt -o gpt.nmz
./build/neuromz -m gpt.nmz generate Alice --length 300 --temperature 0.7
```

```
$ ./build/neuromz new --preset char-gpt --explain
Input text   characters (Unicode code points) as ids 0..74
  embed 75 chars->32                       [default] a learned vector per character (row id of a V x D table)
  pos Tx32->Tx32           learned 128     [default] a learned vector per position 0..CTX-1 is added: attention alone cannot tell order
  block Tx32->Tx32         4 heads x 8     [yours]   heads=4: width / heads = 8 numbers each; pre-LN with residuals: h = x + attn(LN(x)), y = h + ffn(LN(h))
    feed-forward           128 gelu        [default] feed-forward x*Phi(x) (a smooth relu); hidden size 4D by default; 12704 weights in this block
  block Tx32->Tx32         4 heads x 8     [yours]   heads=4: width / heads = 8 numbers each; pre-LN with residuals: h = x + attn(LN(x)), y = h + ffn(LN(h))
  ...
  layernorm Tx32                           [default] part of the output: each position's vector -> mean 0, variance 1, ...
  output Tx32->Tx75        tied softmax    [default] z = h*E^T + b reuses the embedding matrix E: one table for characters in and out
  ...
  optimizer                adamw           [yours]   AdamW: Adam plus weight decay that is not mixed into the adaptive step (decoupled)
  learning rate            0.01            [yours]   your step size: each update moves the weights by the rate times the gradient
  weight decay             0.1             [default] w <- w - lr*lambda*w for weight matrices only; not biases, LayerNorm, embeddings, positions
  ...
  schedule                 warmup-cosine   [yours]   per batch: rise linearly to the rate, then a cosine down to the end rate (Transformers need the warm-up)
    end rate               10% of rate     [yours]   of the rate each run uses: train --lr X ends at that share of X
    warm-up                5% of updates   [default] of each run's updates (epochs x batches; at least 10): early Adam steps are noisy, and big early updates can stall attention
  ...
Transformer: context 128 characters, 2 block(s) x 4 heads of 8, 32043 parameters (the output shares the embedding)
```

char-gpt is `new text 128 32:embed 32:heads=4 32:heads=4 75:out`: the
length is the context, embed adds the positions (`32:embed:pos=sin` for fixed
waves), a plain number is a block of that width (one head per 64 of width,
or `:heads=H` of width/H, or `:head_dim=K` for width/K heads of K, or both as
written; `:ff=512:relu:dropout=0.1`), and `75:out` holds the
final LayerNorm and reads embed's table backwards (`75:out:untied` for a table
of its own).
`show params` breaks the weights down: in char-gpt 52% are feed-forward,
26% attention, 13% the position table, 7.5% the shared character table
and 1% LayerNorm.

### How attention works — step by step

`trace` on a Transformer follows one position through one head with every
number: the last position by default (`--pos P`, 0-based, picks another),
in `--layer N` and `--head H` (default layer 1 and its most decisive
head). This is the char-gpt trained above, reading "the Queen said to the "
(`trace --text "the Queen said to the Q" --layer 1 --head 2`; the input is
the text without its last character, the target the text shifted by one):

**1. Each character becomes a vector: what it is plus where it is.**

```
  e_t = W_emb[id_t] (32 numbers);  p_t = learned row t of P
  t=0   t  e = [0.604, 0.237, 0.450, -0.336, ...]   p = [0.561, 0.145, -0.029, -0.281, ...]
  t=1   h  e = [-0.463, -0.937, 0.370, -0.737, ...]   p = [0.222, -0.136, -0.052, 0.078, ...]
  t=2   e  e = [-0.246, -0.446, -0.427, -0.176, ...]   p = [0.283, 0.009, 0.031, 0.380, ...]
```

The same `e` at t = 2, 6, 7 and 20 has the same character vector; only `p`
tells them apart. Without it attention could not know what is *previous*:
a weighted sum does not care where a value came from.

**2. The query asks, every key answers.** Each block LayerNorms the vector
and projects it three ways: a query q ("what am I looking for?"), a key k
("what do I offer?") and a value v ("what do I pass on?"), split into 4
heads of 8 numbers. At the last position, the space after "the":

```
  query position 21 = '␣' (the model has read up to here and predicts the next character)
  q = x·W_q + b_q   (8 numbers per head; head 2's part):  q = [0.674, -2.313, 1.011, 3.759, 1.647, -0.461, -0.506, 1.222]
```

**3. Scores, the causal mask and the softmax.** The score of position j is
`q·k_j/√8`. Only j ≤ 21 exist for this query — later positions are masked
(here there are none; at position 5 the 16 positions after it would be
listed as masked, weight 0). The softmax turns scores into weights that
sum to 1:

```
     j  char  k_j (first 3)                     score s_j   weight a_j
     0  t     [-4.697, 3.565, -4.052, ...]       -17.265   6.21e-06
     ...
    13  d     [-2.491, 2.330, -2.078, ...]        -9.192      0.020  █
    15  t     [-2.483, 3.096, -3.071, ...]        -8.417      0.043  █
    19  h     [-2.840, 1.318, -1.999, ...]        -7.917      0.071  ██
    20  e     [-3.347, 2.315, -1.742, ...]        -5.943      0.513  ███████████████  <- largest
    21  ␣     [-2.116, 3.289, -1.992, ...]        -6.562      0.276  ████████

  why 'e' at 20: q·k = Σ q_d·k_d = -16.810; the largest terms: d=2: -2.313·2.315 = -5.355, d=8: 1.222·-2.110 = -2.579, d=4: 3.759·-0.625 = -2.351
```

Every score is negative, and that does not matter: the softmax only sees
*differences*. They fall steadily with distance — −17.3 for the first
character, about −9 for the last two words, −7.9 for 'h', −5.9 for the
previous character 'e' — so this head has learned a positional rule, *look
at the character just before me*, and spends 51% of its attention on 'e'.

**4. The weighted sum.** The head's output is the values mixed by those
weights; mostly the value of 'e':

```
  context c = Σ_j a_j·v_j  (the values, mixed by the weights) = [-1.380, 0.323, 0.364, 0.368, -0.564, 0.051, -0.994, -0.004]
  the largest contributions a_j·v_j:
    0.513 · v_20 = [-0.887, 0.463, 0.527, 0.930, ...]   (e)
    0.276 · v_21 = [-0.471, -0.194, -0.150, -0.474, ...]   (␣)
    0.071 · v_19 = [-0.012, -0.057, 0.108, -0.023, ...]   (h)
```

**5. Four heads look at different things.** The four contexts are put side
by side, projected back to 32 numbers (`W_o`) and *added* to the vector:

```
  head 1:   'e'@20 0.330   '␣'@21 0.228   'h'@19 0.115
  head 2:   'e'@20 0.513   '␣'@21 0.276   'h'@19 0.071
  head 3:   'h'@19 0.374   '␣'@21 0.323   'e'@20 0.086
  head 4:   '␣'@21 0.419   'h'@19 0.276   '␣'@17 0.082
```

Together, layer 1 sees "the␣" — enough to know a noun is coming.

**6. The whole picture: a heatmap.** Rows are query positions, columns the
positions they may look at; right of the diagonal is the masked future.
Head 2 is one bright stripe just left of the diagonal — the previous
character, at every position:

```
           0         1         2
           the␣Queen␣said␣to␣the␣
     0 t   @
     1 h   +=
     2 e   -+:
     3 ␣    :+:
     4 Q    .--:
     5 u      .=:
     6 e       .*.
     ...
    18 t                   .*:
    19 h                    --.
    20 e                    ..::
    21 ␣                      .+:
```

**7. The residual stream.** A block never replaces the vector, it adds to
it. At position 21 the first block's attention adds a vector as long as
the input, the feed-forward net more; in the second block the
feed-forward net dominates (86% of the change):

```
  block         |x|    +|attn|      |h|     +|ffn|      |y|   cos(x,y)   attn share
  1           3.056      3.447    4.036      5.256    6.128      0.474          40%
  2           6.128      2.935    6.235     17.675   18.902      0.437          14%
```

**8. The prediction.** After the final LayerNorm, `z = h·Eᵀ + b` scores each
character by how well the vector matches its *embedding* (weight tying);
the softmax gives the next character:

```
  'M'  0.101  ███
  'D'  0.079  ██
  'c'  0.074  ██
  'C'  0.072  ██
  'w'  0.054  ██
  the actual next character 'Q': p = 0.045 (rank 7 of 75)
```

"the M…" (March Hare, Mock Turtle), "the D…" (Duchess, Dormouse): capital
letters after "the ", as in the book. A 32 k-weight model has not narrowed
it down to the Queen. The trace then shows the gradient of this loss
reaching every earlier position directly, and the AdamW update.

### What the heads learned

`show attention` runs any text through the model in windows of the
context length, draws a heatmap for one head and, for every head,
measures where its attention goes: on itself, the previous character, two
back, earlier copies of the same character, the character after such a
copy (what came next last time), the start of the current word, the last
space or punctuation, the first position, or more than 16 positions back —
each against what uniform attention would give. The label is inferred
from these numbers, not looked up in a table. A model that reads tokens
(SmolLM, GPT-2) is measured over its tokens the same way ("the previous
token", "earlier copies of the same token"), each query head with the
key/value head it reads.

**char-gpt on Alice** (8 000 characters of the validation part,
`show attention --data data/alice.txt --from 130000 --chars 8000`):

```
  layer 1 head 1  the character two back: 23% (uniform 3%);  then the previous character 23%
  layer 1 head 2  the previous character: 50% (uniform 3%);  then itself 23%
                  span 3.5 positions, top weight 0.56 on average
  layer 1 head 3  the previous character: 28% (uniform 3%);  then the character two back 21%
  layer 1 head 4  the previous character: 29% (uniform 3%);  then the character two back 19%
  layer 2 head 1  spread out: no single kind of position stands out (best: the start of the current word 6%, uniform 2%)
                  span 13.6 positions, top weight 0.31 on average
  layer 2 head 3  spread out: no single kind of position stands out (best: the last space or punctuation 9%, uniform 3%)
  ...
```

The first layer has become a set of **local n-gram detectors**: every head
looks at the previous one or two characters (and itself), one of them
with half of its weight on the previous character alone — the clean
diagonal of the heatmap above. The second layer's heads spread over ~14
positions: they mix the word so far rather than point at one place.

**The best model (213 k weights, 4 blocks of 64, below)** has the same
first layer — a previous-character head (60%, span 3.4), two "two back"
heads and a head on *itself and the start of the current word* (37% and
17%) — and three more layers whose heads all spread over 15–22 positions.
None of them is a "copy" head: the pattern *the character after an earlier
copy of this one* (an induction head, which lets a model repeat a name it
has seen) reaches 8% against 6% uniform at best. At this size and data
those heads did not form.

**arabic-gpt on Kalila wa-Dimna** (3 blocks of 64):

```
  layer 1 head 1  the previous character: 58% (uniform 3%);  then the last space or punctuation 19%
  layer 1 head 2  the character two back: 32% (uniform 3%);  then the last space or punctuation 20%
  layer 1 head 3  itself: 30% (uniform 3%);  then the start of the current word 10%
  layer 1 head 4  itself: 35% (uniform 3%);  then the previous character 20%
  layer 2 head 4  the start of the current word: 17% (uniform 2%);  then the character two back 10%
  (the other 7 heads of layers 2 and 3: spread out)
```

The same division of labour in Arabic, plus a layer-2 head that watches
**the start of the current word** — where Arabic puts its prefixes (و، ف،
ب، ال), which constrain what may follow. Its heatmap with Arabic on both
axes (one column per letter, `show attention --text "قال دمنة: زعموا أن"
--layer 1 --head 1`; the previous-character diagonal again):

```
‎           0         1       
‎           ق‌‎ا‌‎ل‌‎␣د‌‎م‌‎ن‌‎ة‌‎:␣ز‌‎ع‌‎م‌‎و‌‎ا‌‎␣أ‌‎ن‌‎
‎     0 ق‌‎   @                 
‎     1 ا‌‎   @                 
‎     2 ل‌‎   *:.               
‎     3 ␣    .*.              
‎     4 د‌‎     .#.             
‎     5 م‌‎      --:            
‎     6 ن‌‎       -+.           
‎     7 ة‌‎        .==          
‎     8 :        .:=:         
‎     9 ␣          :#         
‎    10 ز‌‎           .=:       
‎    11 ع‌‎            .*.      
‎    12 م‌‎             :+.     
‎    13 و‌‎             ..+.    
‎    14 ا‌‎               :*.   
‎    15 ␣                --:  
‎    16 أ‌‎                 .+. 
‎    17 ن‌‎                  :+.
```

### Attention vs recurrence: the gradient path

`compare` accepts Transformers next to RNNs, LSTMs and GRUs. The same
experiment as for the recurrent models — only the last character's loss, followed back —
measured for a Transformer at the input of its first block (`alice-gpt.nmz`
is char-gpt, `new --preset char-gpt --seed 1`, trained on Alice; some rows
left out):

```
$ neuromz compare alice-lstm.nmz alice-gru.nmz alice-gpt.nmz --data data/alice.txt --from 140000 --chars 65
text (64 steps; the models predict the last character from all before it):
  re!” said the King triumphantly, pointing to the
tarts on the tab

models (recurrent layer 1 of each; a Transformer at the input of its first block):
  A  alice-lstm.nmz       lstm 64, 32235 parameters            loss of the last prediction 0.389
  B  alice-gru.nmz        gru 75, 32550 parameters             loss of the last prediction 0.866
  C  alice-gpt.nmz        transformer, 2 blocks, 32043 parameters loss of the last prediction 2.427

  back  char    A lstm h   A lstm c      A Π f    B gru h      B Π z    C gpt x
     0  a          1.000      1.000      1.000      1.000      1.000      1.000
     1  t          0.855      0.971      0.565      0.991      0.422      0.169
     2  ␣          0.715      0.776      0.288      0.697      0.094      0.691
     3  e          0.322      0.323      0.067      0.582      0.036      0.269
     4  h          0.222      0.322      0.045      0.601      0.021      0.202
     5  t          0.223      0.245      0.037      0.421      0.014      0.051
    10  s          0.017      0.018    3.2e-03      0.099    2.7e-04      0.062
    16  e        3.4e-03    3.6e-03    1.2e-03      0.032    5.2e-05      0.017
    24  n        5.0e-04    7.2e-04    4.4e-04    5.7e-03    3.0e-06      0.012
    32  ,        1.1e-04    1.3e-04    5.5e-05    2.3e-03    2.1e-07      0.011
    48  i        4.6e-06    6.1e-06    5.3e-08    2.5e-04    2.9e-12    2.0e-03
    63  r        1.2e-07    1.5e-07    1.4e-11    1.5e-05    2.0e-17    7.0e-05

the same on a log scale, one column per step back (0 at the left; '█' = 1, empty = below 1e-06):
  A lstm h   ██████▇▇▇▇▆▆▆▆▆▆▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▄▃▃▂▂▂▂▂▂▂▂▂▂▂▂▁▁▁▂▁▁▁▁▁         
  A lstm c   ██████▇▇▇▇▆▆▆▆▆▆▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▄▃▃▂▂▂▂▂▂▂▂▂▂▂▂▁▂▂▂▂▁▁▁▁         
  B gru h    █████████▇▇▇▇▇▇▇▇▆▆▆▆▆▆▆▆▅▅▅▅▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▃▃▃▃▃▃▃▃▂▂▂▂▂
  C gpt x    █▇███▇▇▆▅▆▇▆▆▅▆▆▆▆▇▇▆▆▇▅▆▅▆▅▅▆▆▆▆▅▅▅▅▅▅▅▅▄▄▅▆▆▅▅▅▅▅▆▅▅▆▄▄▄▄▄▅▄▃▃

summary
               x per step    x/step k>=       left at       left at    < 1% after
                    (all)            16          k=10         k=end              
  A lstm h         x0.777        x0.805         0.017       1.2e-07      13 steps
  A lstm c         x0.780        x0.807         0.018       1.5e-07      13 steps
  B gru h          x0.838        x0.849         0.099       1.5e-05      22 steps
  C gpt x          x0.859        x0.890         0.062         7e-05       8 steps
```

How to read it:

* **Same size, very different profiles.** 63 characters back the
  Transformer still receives 7e-5 of the last prediction's gradient —
  about 500× more than the LSTM's cell state and 5× more than the GRU. Its
  sparkline stays high for longer while the recurrent ones slope down:
  there is no chain of steps to shrink along.
* **It is not monotonic.** 2 characters back the Transformer's gradient
  *rises* to 0.69, against 0.17 one back, and 10 back it is larger than 8
  back. What reaches a position is decided by where the heads look, not by
  how far away it is.
* **It is still small far away.** "Directly connected" does not mean
  "used": at this size the model leans on the last few characters, like
  the recurrent ones (`show attention` measures how far its heads look).
  The difference is that a Transformer *could* use a character 100
  positions back at the same cost as the previous one; an RNN would first
  have to keep it alive for 100 steps.
* The "x per step" columns are only a summary for the Transformer (its
  gradient is not multiplied step by step). The context window is the
  hard limit: past 128 characters a Transformer sees nothing at all, a
  recurrent model a faint trace.

### Generating with a KV cache

Generation feeds one new character per step. A Transformer would
recompute the keys and values of the whole window every time; with a **KV
cache** each attention layer keeps them (its carried state, like an RNN's
h) and computes only the new row. The text is bit-identical either way —
`generate --no-cache` recomputes everything and is the reference the tests
compare against. When the text outgrows the context window, the newest
half is kept and re-encoded from position 0 (positions are absolute, so a
cached key cannot be moved to a new position), and single steps continue.

On the trained char-gpt, 20 texts of 300 characters (`benchmark_transformer.sh`):

| | time | text |
|---|---|---|
| with the KV cache | **228 ms** | — |
| recomputing the window every step (`--no-cache`) | 8 469 ms (37×) | identical |

Each text outgrows the 128-position window after 127 characters and then
every 64, so it slides three times; a slide costs one full pass over the
64 characters it keeps.

### Training a Transformer: AdamW and warm-up

* **AdamW** (`--optimizer adamw --weight-decay 0.1`) adds `λ·w` to the Adam
  step instead of to the gradient, so every weight decays at the same
  relative rate whatever its gradient history. Only weight matrices decay;
  biases, LayerNorm gains, the character table and the position table do
  not (`--decay-all` changes that; `show params` lists who decays).
* **Warm-up + cosine, per batch** (`--schedule warmup-cosine --warmup N`):
  the rate rises linearly over the first 5% of each run's updates, then
  follows a cosine down to a tenth of the run's rate (`--warmup 5%
  --min-lr 10%`, a Transformer's defaults; plain numbers are absolute). `trace`/`step` show the AdamW formula and the λ
  of each parameter.
* Tiny Transformers want **large** steps. On Alice, char-gpt's peak rate
  0.001 / 0.002 / 0.003 / 0.005 / 0.01 / 0.02 gave validation loss 2.30 /
  2.02 / 1.82 / 1.72 / 1.67 / 1.66 after 30 epochs (batch 16); batch 8 (twice the
  updates) 1.633; sinusoidal positions 1.637; dropout 0.1 1.70 (worse: at
  32 k weights the model underfits rather than overfits).

### Speed: the matrix product

Attention and the feed-forward net are matrix products; `nmz_matmul`
computes them cache-blocked, keeping a 1 × 32 tile of the result in
registers. It gives **bit-identical** results to the three-loop
reference (same sum order; tested), which is also what makes the KV cache
exact. `bench_matmul` (a library benchmark: `--target bench` in [neuromz](https://github.com/mzprog/neuromz)), one core of the i7-7500U
(2026-12-08):

| product (M × N × K), as in a D = 64 model | naive loops | blocked, 1 thread | speedup | GFLOP/s | 2 threads (OpenMP) |
|---|---|---|---|---|---|
| `x·W_qkv` 4096 × 192 × 64 | 41.7 ms | 4.39 ms | 9.5× | 22.9 | 3.05 ms (33.1 GFLOP/s) |
| `a·W2` 4096 × 64 × 256 | 71.3 ms | 5.48 ms | 13.0× | 24.5 | 2.68 ms (50.2) |
| `x·W1` 4096 × 256 × 64 | 60.4 ms | 6.72 ms | 9.0× | 20.0 | 3.55 ms (37.8) |
| `dW1 = xᵀ·dz` 64 × 256 × 4096 | 496 ms | 10.8 ms | 46× | 12.5 | 6.54 ms (20.5) |
| `dx = dz·W1ᵀ` 4096 × 64 × 256 | 64.7 ms | 5.52 ms | 11.7× | 24.3 | 2.71 ms (49.6) |

(The naive weight-gradient loop reads A by columns; the blocked version
copies Aᵀ once.)

`NMZ_OPENMP` builds the library with OpenMP (on by default in this
program's build; the library's own build leaves it off and stays
dependency-free). In the reference loops the row blocks of each product and the (row, head) pairs
of attention are shared among threads, each number is still computed by
one thread in the same order, so results stay bit-identical (all tests
pass in both builds). The library's `bench/run.sh` Transformer trains an epoch
in 6.29 s on one thread with the reference loops, 4.92 s on 2 threads and 6.73 s on 4
(hyper-threads); with the fast kernels, the program's default, 1.95 / 1.49 / 1.91 s.

## Tokens instead of characters: BPE, chat and GPT-2

A character model spends its capacity on spelling. A **byte-level BPE
tokenizer** (GPT-2's scheme) cuts text into frequent
pieces — `" the"`, `" story"`, `"ing"` — learned from the training text, and
the model predicts one piece at a time. Every text is encodable, Arabic and
emoji included: each piece starts as raw bytes.

```sh
# learn an 8192-token tokenizer from the data, then a 6-block GPT on top of it
neuromz new text 256 256:embed 256:heads=8 256:heads=8 256:heads=8 \
            256:heads=8 256:heads=8 256:heads=8 8192:out \
            --vocab stories.txt --bpe 8192 -o story.nmz
neuromz -m story.nmz train stories.txt --epochs 2 -o story.nmz
neuromz -m story.nmz generate "Once" --length 120 --end "<|endoftext|>"
neuromz new text ... --tokenizer story.nmz                 # reuse a model's tokenizer
neuromz new text ... --tokenizer gpt2/                     # or GPT-2's vocab.json + merges.txt
```

`show` names the tokenizer; `generate` counts `--length` in tokens,
`--stop TEXT` ends the output where `TEXT` appears (`\n` for a newline)
and `--end` at `<|endoftext|>`. `trace`, `step`, `gradcheck`, `compare`
and `show attention` show tokens where a character model shows characters:
a space as `␣` (`_` with `--ascii`), a line break as `⏎`, a byte that is
no whole character as `\xNN`; `show vocab` lists the tokenizer's tokens.

### `chat`

```sh
neuromz -m dialog.nmz set chat-user "User: " chat-agent "Assistant:" -o dialog.nmz    # the model's turn format
neuromz -m dialog.nmz chat                                   # type a turn, Enter; /reset, /quit
neuromz -m dialog.nmz chat --say "What is a black hole?" --say "How big is it?" --seed 1
```

The turn format is data stored with the model, the text before a user's
line and the text before the model's answer: `set chat-user TEXT` and
`set chat-agent TEXT` (`\n` is a newline), or `new ... --chat-user TEXT
--chat-agent TEXT`. A model without them is refused, saying how to set
them; nothing is built in, so a character model and a BPE model, made here
or imported, chat the same way in their own format. The conversation is
written as the model was trained on it —

```text
User: What is a black hole?
Assistant: …
User: How big is it?
Assistant:
```

— and each answer stops at the model's end text, at the next user prefix,
or after its length (`--length N`). The agent prefix ends without a space
(`"Assistant:"`, not `"Assistant: "`): a BPE model such as GPT-2 writes a
word's space as the start of the word's token, so a prompt that ends in a
space leaves it to begin a word with no space before it, which it has
rarely seen, and its answer degenerates (in other frameworks too). The
model writes the space itself. When the history no longer fits the
context window, the oldest turns are dropped (and you are told). Defaults:
the model's temperature, top-k 40 (`--temperature`, `--top-k`, `--seed`).
`chat` runs in local mode.

### Retrieval: answers from your own documents

A text model also gives a text's **embedding** (the mean of its last hidden
states, length 1), and a **collection** keeps texts with their vectors for a
search by meaning; `generate --context` puts the nearest ones before the
question (retrieval-augmented generation):

```sh
neuromz -m story.nmz collections create notes
neuromz collections add notes --file manual.txt     # cut into chunks of 256 tokens, 32 shared
neuromz search notes "how do I reset it" --k 5       # the nearest items, their score and source
neuromz -m story.nmz generate "How do I reset it?" --context notes --k 4
neuromz -m story.nmz chat --context notes
```

Locally a collection is a file `NAME.nmzc`; on a server it lives in the
project. A large collection (20000 items by default) keeps an HNSW index and
searches through it (`--exact` reads every vector). `help rag` has the
layout of the prompt; [the guide](docs/USING-NEUROMZ.md) has the rest.

### Importing a model

```sh
# a checkpoint directory: config.json, model.safetensors, and its tokenizer files
neuromz import gpt2/ -o gpt2.nmz
neuromz -m gpt2.nmz generate "The meaning of life is" --length 40 --temperature 0.0001
neuromz -m gpt2.nmz train dialogs.txt --optimizer adamw --lr 5e-5 --batch 4 --seq-len 256 -o gpt2-chat.nmz
neuromz -m gpt2-chat.nmz set chat-user "User: " chat-agent "Assistant:" -o gpt2-chat.nmz    # dialogs.txt's format
neuromz -m gpt2-chat.nmz chat --length 200
```

`import FILE|DIR` detects the weights' format — safetensors, GGUF (F32,
F16, BF16, and quantised files, dequantised to float32: Q4_0 … Q8_0,
Q2_K … Q8_K, IQ4_NL, IQ4_XS; the other IQ types are refused by name), PyTorch
`.bin` (read without running any of the pickle's code) or an ONNX model's
weights; Keras is refused (it would need HDF5) — recognises the structure
from the tensors themselves and reads its settings from `config.json`
beside the weights or from the GGUF file,
then builds that exact arithmetic with its own tokenizer. Two structures
are known: `openai-community/gpt2`'s (124 M
parameters, logits within 10⁻³ of PyTorch + transformers and the same greedy
text), and decoders with RMSNorm, rotary attention
with shared key/value heads and a gated feed-forward (SmolLM-135M from any
of the four formats gives transformers' greedy text). The result is an ordinary model: `show`, `generate`, `train`,
`save`, `chat`.

```sh
neuromz import SmolLM-135M.f16.gguf -o smol.nmz          # one GGUF file: settings and tokenizer inside
neuromz import SmolLM-135M/ -o smol.nmz                  # or its Hugging Face folder
neuromz -m smol.nmz generate "The capital of France is" --length 20 --top-k 1
```

## The advanced path

Every layer is one argument, every training knob is an option. What you set
is marked `[yours]`; the rest is still explained.

```bash
./build/neuromz new 4 16:relu:he 8:leaky_relu=0.05 3:softmax \
    --loss ce --lr 0.01 --momentum 0.9 --batch 16 --epochs 2000 --target-loss 0.05 --seed 7 -o iris.nmz
./build/neuromz new 1x28x28 16:conv:k=5:relu:pad=same 16:pool:k=2 32:conv:k=3:relu:stride=2 32:dropout:rate=0.25 128:relu 10:softmax \
    --optimizer adam --lr 0.002 --schedule step --step-size 2 --gamma 0.5 --normalize minmax --epochs 6 -o big.nmz
```

| | choices |
|---|---|
| input | a size (`784`), an image shape (`1x28x28`, `28x28`), `STEPSxFEATURES` (`500x4`: a time series when the net has a series layer: `N:proj`, `N:rnn\|lstm\|gru`, `N:last`, `N:mean`), or `text` |
| dense | `N[:ACT][:INIT]`: N units |
| conv | `F:conv:k=K[:stride=S][:pad=P\|same][:ACT][:INIT]`: F filters, `K` = `3` or `3x5`; `pad=same` (zeros, the size kept) by default for stride 1 and an odd K×K, `pad=0` shrinks |
| image output | `C:out` last: the image the layer before gives, loss `l1` (or `--loss mse`); `train`/`test --noise N` (Gaussian noise of sigma N on 0..255 added to the input images), `generate --image IN --out OUT.png` |
| text to image | `new "join( text 40 256:embed + image 3x32x32 256:patch:k=4 )" 256:attn=full ... 3:unpatch:k=4 3:out --diffusion`: trains on a CSV of `text,image` rows (the noise drawn there, loss `mse`), `generate "TEXT" --out img.png [--steps 50] [--guidance 3] [--seed N] [--count N]` |
| pooling, other | `C:pool:k=K[xL][:stride=S[xT]][:avg\|:max]` (C = the channels it receives); `W:bn[:momentum=M][:eps=E]`; `W:dropout:rate=R`; the number of these is the width (channels) they receive, checked; a flatten is inserted before a dense layer after maps |
| time series, residual | `D:proj[:pos=learned\|sin\|none][:ACT][:INIT]` (first: each step's features to the width, and the positions), `W` (a block, as in text models), `W:rnn\|lstm\|gru`, `W:last` / `W:mean` (the last step / the mean over steps; W = the width it receives), then the dense head; `res( LAYER LAYER ... )` (y = x + f(x), the shape it receives kept; quote it in a shell: `'res( ... )'`) — the library's [DESIGN.md](https://github.com/mzprog/neuromz/blob/v2.2.0/docs/DESIGN.md) |
| activations | `linear`, `sigmoid`, `tanh`, `relu`, `leaky_relu[=ALPHA]`, `softmax`, `gelu`, `gelu_tanh` |
| init | `auto` (He before relu and for conv, Xavier otherwise; orthogonal for recurrent layers), `xavier`, `he`, `orthogonal` (recurrent layers only) |
| loss | `--loss mse` (½·squared error), `cross_entropy`/`ce` (fused with a softmax output), `huber[:delta=D]`, `gaussian_nll`/`gauss` (a mean and a log-variance per target), `bce`, or heads over output ranges (`mse:0-1,bce:2`, `:w=W` weights); all but mse and ce train without a loss target |
| optimizer | `--optimizer sgd` (`--momentum`), `adam` (`--beta1 --beta2 --eps`) or `adamw` (`--weight-decay X`, `--decay-all`), `--lr` |
| schedule | `--schedule constant\|step\|cosine\|warmup-cosine`, `--step-size N --gamma X`, `--min-lr X` or `P%` (of the run's rate), `--warmup N` (batches) or `P%` (of the run's updates) |
| data | `--normalize none\|minmax\|zscore` (fitted at the first `train`, saved) |
| text | `new text LENGTH WIDTH:embed[:pos=learned\|sin] LAYER... SIZE:out[:untied\|:nobias]`; LAYER = `W[:heads=H][:head_dim=K][:ff=F][:gelu\|gelu_tanh\|relu][:dropout=R]` (a Transformer block; heads as for time-series blocks below), `W:rnn`, `W:lstm[:forget_bias=F]`, `W:gru`, `W:dropout:rate=R`; `--vocab ascii\|FILE` (default ascii; `--bpe N` learns a byte-level BPE tokenizer from FILE, `--tokenizer DIR\|FILE.nmz` reuses GPT-2's or a model's); `--length N`, `--temperature X`, `--end TEXT` (stored for `generate`); `--items`/`--no-items`; `--strip-diacritics`, `--unify-alef` (Arabic) |
| training | `--batch`, `--epochs`, `--target-loss`, `--no-shuffle`, `--seed` |
| validation, stopping | `--val FRACTION` (the last part of the data is held out) or, for `train`, `--val-file FILE` (a separate set), `--patience N` (early stopping, keeps the best weights) |
| recurrent | `--seq-len N` (BPTT window), `--carry`/`--no-carry` (hidden state carried between batches), `--clip NORM` |
| time-series blocks | `W[:heads=H][:head_dim=K][:ff=F][:gelu\|relu][:dropout=R]` (pre-LN block: one head per 64 of width by default, `:heads=H` of width/H, `:head_dim=K` for width/K heads, both as written; needs `N:proj` first), e.g. `new 64x4 32:proj 32:heads=4 32:last 1`; text presets `char-gpt`, `arabic-gpt` |

* `train DATA [options]` overrides the stored settings for one run;
  `set optimizer adam lr 0.001 ...` changes the settings saved with the model,
  and `show` lists them (`--full`: all 24).
  `DATA` is a CSV file, a `.nmzd` file (`pack FILE.csv`), `mnist` (training
  set for `train`, test set for `test`), `mnist:train`/`mnist:test`,
  `cifar10` (likewise), an IDX images file, or for `train` several files,
  a glob or `@LIST` (one run). Columns, windows of a series, validation
  files and the other data options: [`docs/USING-NEUROMZ.md`](docs/USING-NEUROMZ.md#3-data-formats).
* `show` / `show weights [--full] [--out FILE.csv]` / `show filters` / `show vocab` / `show params` /
  `show device` / `show gates [--data FILE]` / `show attention [--data FILE] [--layer N --head H]` (without a
  text: an excerpt of the file the model was trained on) /
  `show sample N [--data SPEC]` / `show importance --data FILE`, `compare A.nmz B.nmz ... --text TEXT`,
  `show stages` / `show weights --stage S [--units A-B] [--inputs C-D]` / `show values --text T --stage S
  [--pos P]` (the network stage by stage, as Lab's network explorer draws it; `--file FILE.nmz` slice by slice),
  `generate [--context N] [--no-cache]`, `generate TEXT --top N` (each next unit chosen from the N likeliest),
  `test DATA [--out FILE]`, `predict X... | --sample N | --rows FILE | --data FILE [--out FILE]`,
  `pack FILE.csv`, `reinit [SEED]`,
  `save [FILE] [--no-optimizer]`, `load FILE`, `clear`, `help [COMMAND]`.
* One-shot use composes in shell scripts: `-m FILE` loads a model before the
  command, `-o FILE` saves it afterwards. `--ascii` replaces Greek letters,
  `--device auto|cpu|cuda` chooses where it computes (`show device`),
  `--cpu-kernels fast|reference` and `--gpu-driver native|cudnn` which
  code computes; `--json`, `--echo`, `--marker TEXT` and `--quiet` are for
  scripts ([the guide, section 8](docs/USING-NEUROMZ.md#8-scripting-exit-codes-and-output)).

Each epoch shuffles the data (seeded), runs every mini-batch — forward, then
**all** gradients, then the optimizer step — and finally measures the loss
over the whole training set; training stops when that loss reaches the target
or at the epoch limit. Model files keep the optimizer state (SGD velocity or
Adam's moments and step count), so `train` continues exactly where it stopped.

## The trace command: see the math

`trace` runs **one sample** forward and backward and prints every value with
its formula. Nothing changes; `step` does the same as a real training step
(dropout active) and applies the update.

```
$ ./build/neuromz new 2 2 1 --seed 1 -o tiny.nmz
Network: dense 2->2 tanh, dense 2->1 sigmoid
9 parameters, loss mse, sgd lr 0.5
Saved to tiny.nmz
$ ./build/neuromz -m tiny.nmz trace 1 0 --target 1
TRACE for one sample: every value of the forward and backward pass

────────────────────────────────────────────────────────────────────────
FORWARD PASS   input -> output
────────────────────────────────────────────────────────────────────────

[layer 0] dense 2 → 2   (forward)
  z_j = b_j + Σ_i x_i·W_ij        x = this layer's input, W_ij = weight from input i to unit j
  z_1 = 0.0000 + 1.0000·0.0332 + 0.0000·0.1656 = 0.0332
  z_2 = 0.0000 + 1.0000·(-0.0018) + 0.0000·0.9014 = -0.0018

[layer 1] activation tanh   (forward)
  a = tanh(z)
  a_1 = tanh(0.0332) = 0.0332
  ...

LOSS  (mse)
  L = ½ Σ_k (y_k − t_k)²       y = network output, t = target
  (y_1 − t_1)² = (0.4949 − 1.0000)² = 0.2551
  L = ½ · 0.2551 = 0.1276

────────────────────────────────────────────────────────────────────────
BACKWARD PASS   output -> input: every gradient is computed first
────────────────────────────────────────────────────────────────────────
  ...

[layer 3] activation sigmoid   (backward)
  δ_j = ∂L/∂a_j · f'(z_j)        f'(z) = σ(z)·(1 − σ(z)) = a·(1 − a)
  f'(z_1) = 0.4949·(1 − 0.4949) = 0.2500
  δ_1 = -0.5051 · 0.2500 = -0.1263

[layer 2] dense 2 → 1   (backward)
  δ = ∂L/∂z (from the layer above): -0.1263
  ∂L/∂W_ij = x_i · δ_j        e.g. ∂L/∂W_11 = 0.0332 · (-0.1263) = -0.0042
  ...
  ∂L/∂x_i = Σ_j W_ij · δ_j        (passed down: it is ∂L/∂a of the layer below)
  ...

────────────────────────────────────────────────────────────────────────
WEIGHT UPDATE (preview only: not applied; use `step`)   η = 0.5, μ = 0.9
  v ← μ·v − η·∂L/∂w        w ← w + v
────────────────────────────────────────────────────────────────────────

  ...

[layer 2] dense W  (2 values)
  2 values: mean |Δ| = 0.0011, max |Δ| = 0.0021 at [1,1]
         i,j        w old        ∂L/∂w        v old    v new = Δ        w new
         1,1      -0.5537      -0.0042       0.0000       0.0021      -0.5516
         2,1       1.1535       0.0002       0.0000      -0.0001       1.1534
```

Each weight matrix gets a summary line (how many values, the mean and
largest update) and, for matrices of more than 8 values, the 8 weights that
moved most, largest first; `--full` lists them all.

For a CNN, `trace --sample N` takes a digit from the test set (its label is the
target). Each spatial layer is shown at one output position — by default where
the filter responds most, or `--at FILTER,ROW,COL` — and the backward pass
returns to the same position:

```
$ ./build/neuromz -m cnn.nmz trace --sample 1
[layer 0] conv2d 1x28x28 → 8x26x26   (forward)   8 filters 3x3, stride 1, pad 0
  z[f,y,x] = b[f] + Σ_c Σ_ky Σ_kx x[c, y·s+ky−p, x·s+kx−p] · W[f,c,ky,kx]
  in focus: filter 1, output position y=9, x=18, where this filter responds most  (choose another with --at F,Y,X)
  channel 1: rows 9..11, cols 18..20 of the input
    input patch x                 kernel W                      x · W (element-wise)
        2.096    2.096    2.096       0.809    0.733    0.212       1.696    1.536    0.445
        2.758    2.491    2.809      -0.105    0.560    0.170      -0.289    1.396    0.478
        0.327   -0.157    2.580       0.045   -0.613    0.644       0.015    0.096    1.661
    Σ of the products = 7.0336
  z = 7.0336 (all 1 channel) + b = 7.0336 + -0.0208 = 7.0128

[layer 1] activation relu   (forward)   applied to all 5408 values of the 8x26x26 maps
  in focus [c=1,y=9,x=18]: a = relu(7.0128) = 7.0128      (3112 of 5408 values are 0 after relu)

[layer 2] maxpool2d 8x26x26 → 8x13x13   (forward)   window 2x2, stride 2
  y = max of the window; the winner's position is remembered for the backward pass
  in focus: channel 1, output y=5, x=9  -> input rows 9..10, cols 17..18
         5.049  [   7.013]
         5.561      6.342 
  winner [ ] at row 9, col 18  ->  y = 7.0128

  ...
[layer 0] conv2d   (backward)   in focus: filter 1, y=9, x=18, δ = ∂L/∂z = 1.451e-06
  this position's share of ∂L/∂W[f] is δ · patch (channel 1 shown):
    input patch x                 δ · x                       
        2.096    2.096    2.096     3.0e-06  3.0e-06  3.0e-06
        2.758    2.491    2.809     4.0e-06  3.6e-06  4.1e-06
        0.327   -0.157    2.580     4.7e-07 -2.3e-07  3.7e-06
  and it sends δ · W[f] back to the same patch of the input (∂L/∂x, channel 1):
    kernel W                      δ · W                       
        0.809    0.733    0.212     1.2e-06  1.1e-06  3.1e-07
       -0.105    0.560    0.170    -1.5e-07  8.1e-07  2.5e-07
        0.045   -0.613    0.644     6.5e-08 -8.9e-07  9.3e-07
  summed over all 676 output positions:
    ∂L/∂b[1] = Σ δ = -8.400e-06
    ∂L/∂W[1] (channel 1):
     -5.5e-05 -4.0e-05 -7.2e-06
     -3.2e-05 -1.9e-06  2.5e-05
      2.5e-05  6.2e-05  5.5e-05
    ∂L/∂x: 606 of 784 input values received a gradient (the input image: nothing to update there)
  ...
```

* `--target` can be a class name: `trace 5.1 3.5 1.4 0.2 --target setosa`.
* With softmax + cross-entropy the trace shows the combined gradient `δ = p − t`.
* With Adam, the update table shows `m`, `v`, `m̂`, `v̂` and `Δ` for every weight.
* `--full` prints every row and channel; `--out FILE.json` writes the whole
  trace as one JSON object (`model`, `input`, `target`, then the events by
  phase: `forward`, `loss`, `backward`, `update`, each with its tensors),
  ready for a plotting script or a future GUI, and prints one line.
* `gradcheck` compares every backprop gradient with `(L(w+ε) − L(w−ε)) / 2ε` —
  a way to *verify* the math. Checks where a relu or a max-pool switches within
  ±ε are reported separately: the loss has a kink there, so the difference
  quotient is not a derivative.


## Results

Measured on 2026-12-08 with NeuroMZ 2.1.0-dev (library e363f76, program
1966254), the fast CPU kernels on one thread (`OMP_NUM_THREADS=1`) of an
Intel Core i7-7500U (2017 laptop, 2.7 GHz), GCC 12.2 `-O3`, seed 42, one run at
a time on an otherwise idle machine. Training is deterministic: a run gives
the same numbers every time on the same build.

**MNIST** (`sh examples/benchmark_mnist.sh`): 60 000 training images, the
10 000 test images. Times include the whole-training-set loss measured after
every epoch.

| model | parameters | epochs | test accuracy | training time |
|---|---|---|---|---|
| `--preset mnist-cnn` (conv 8 → pool → conv 16 → pool → 64 → 10), Adam, cosine | 27 562 | 3 | **98.8%** | 31 s (10 s/epoch) |
| `--preset mnist-mlp` (784 → 128 relu → 10), Adam, cosine | 101 770 | 5 | **97.7%** | 18 s (3.7 s/epoch) |

Convolution is implemented twice: naive loops that mirror the formula, and
im2col (receptive fields copied into a matrix, then contiguous matrix
products; the default). Both pass the same gradient checks and agree to
1e-5. One epoch of the CNN on 10 000 images (`bench_conv`, a library benchmark in [neuromz](https://github.com/mzprog/neuromz)):

| conv implementation | 1 epoch, 10 000 images |
|---|---|
| naive loops | 9.35 s |
| im2col (default) | 4.31 s (2.17× faster) |

**Recurrent text models: RNN vs LSTM vs GRU** (`sh examples/benchmark_gated.sh`,
part of `--target bench`): the same parameter budget for the three
architectures (`128:rnn`, `64:lstm`, `75:gru`: ±3 %). The validation split is
10 % of each text (for a list of names, names taken at random); early
stopping with patience 3. Learning rates: RNN 0.003 (names) and 0.004 (books),
LSTM and GRU 0.01 — the rates of the earlier sweeps; the library's
[BENCHMARKS.md](https://github.com/mzprog/neuromz/blob/v2.2.0/docs/BENCHMARKS.md)
has the new sweeps, where the gated layers do better at half that rate.
Validation loss is in nats per character; lower is better.

| data | RNN (128:rnn) | LSTM (64:lstm) | GRU (75:gru) |
|---|---|---|---|
| English names (5163, 36 k chars) | 1.995 · ppl 7.35 · 15 s | **1.974** · ppl 7.20 · 6 s | 1.985 · ppl 7.28 · 8 s |
| Arabic names (504, 2.7 k chars) | 2.348 · ppl 10.46 · 0.7 s | 2.387 · ppl 10.88 · 0.3 s | **2.323** · ppl 10.21 · 0.5 s |
| Alice (145 k chars, state carried) | 1.637 · ppl 5.14 · 47 s | **1.586** · ppl 4.88 · 18 s | 1.615 · ppl 5.03 · 20 s |
| Kalila wa-Dimna (240 k chars, Arabic) | 1.953 · ppl 7.05 · 58 s | **1.909** · ppl 6.74 · 37 s | 1.930 · ppl 6.89 · 57 s |
| parameters (names / Alice / Kalila) | 26.5 k / 32.9 k / 29.4 k | 25.2 k / 32.2 k / 30.1 k | 25.7 k / 32.6 k / 30.2 k |

Stopping epochs (stopped / best): names 22/19, 10/7, 9/6; Arabic names
10/7, 8/5, 9/6; Alice 20/19 (the limit), 12/9, 11/8; Kalila 17/14, 16/13,
20/17. Also on Kalila: the 64-cell LSTM with `--strip-diacritics` 1.893 (ppl
6.64, 45 instead of 53 characters; a slightly different task, see
"Arabic prose" above), and two stacked LSTMs of 96 (`96:lstm 96:dropout:rate=0.1 96:lstm`,
131 k parameters, 4.3× the others) **1.831** (ppl 6.24, 14 epochs, 115 s): on
the largest text, more capacity helps more than the choice of cell.

Honest summary: **the three cells are close at equal size** — 0.02–0.05
nats per character on the books, where the LSTM leads, and within the
spread of seeds (about 0.04) on the names, where the GRU leads on the
Arabic list. Character-level prediction is dominated by the last few
characters, which is exactly where a vanilla RNN is fine; the long-range
gradient that the LSTM keeps (`compare` above) is worth a few hundredths of
a nat here.

Generated with `--seed 1` (unedited; names marked "(in the data)" were not
invented):

* **English names** — RNN: Edrie, Clementina *(in the data)*, Shanne, Samera, Hally, Latisha *(in the data)*, Saranna, Jeanna *(in the data)*, Tamika *(in the data)*, Elizor.
  LSTM: Edmina, Corine *(in the data)*, Shanika *(in the data)*, Regbie,
  Hantie, Laticha, Sara *(in the data)*, Karole *(in the data)*, Sandra *(in
  the data)*, Elixio. GRU: Hatlie, Erthero, Shaquine, Selena *(in the data)*,
  Jamor, Latindreanne, Satharena, Kellie *(in the data)*, Tamekha, Garylo.
* **Arabic names** — RNN: رامي *(in the data)*، حميم، هجاة، نار، سريى، عبدالحلير، هان، عبدال، هادي *(in the data)*، رافي.
  LSTM: سالي، ريم *(in the data)*، نصب، نار، صبرة، عبدالليم، نال، عبدالرام، هاد، سعفيء.
  GRU: زالم، حوفد، هدر، نارر، شاريم، عبدالغلي، هامد، عبدالحسني، هادية، زمرينة.
* **Alice** (`generate Alice --temperature 0.7`) — GRU:

  > Alice as she as make which said while the Queen sat the soon as she was
  > going and “Come did you have and was brough: I callest very sobse in the
  > door her is onlion, she was a little distance.

* **Kalila wa-Dimna** (`generate قال --temperature 0.7`) — LSTM:

  > قال : لا تن يصدق به الإنسان كان الملك والاحرار به وعلموا على صاحبه وصاحب
  > الملك في الماء والناس، والأشياء التي التي أعاد ما سبي لهم كان الأحوال. قال
  > الملك: فرض ما يعرفته وتتعسل به ذلك من الملك عن الفيلة …

Judged honestly: the **English names** of all three are pronounceable and
name-like, and every model repeats several training names (the LSTM five of
ten). The **Arabic names** are weak with 504 examples: a few real names
(رامي، هادي، ريم were in the data), the compound prefix عبدال learned and
completed with invented endings (عبدالحلير، عبدالليم), and non-words.
**Alice**: book style, dialogue punctuation, the right characters (the
Queen, the March Hare, the Hatter, the Gryphon), real words, no sense — no
visible difference in kind between the three. **Kalila**: mostly real Arabic
words (قال الملك، الإنسان، الناس، الأشياء، الفيلة), the book's frame ("قال
الملك:"), correctly attached prefixes (و، ف، ب، ال), invented words in between
(يعرفته، وتتعسل) and no syntax beyond a few words. A character model of this
size learns spelling and the shape of phrases, not meaning.

**Transformer vs LSTM vs GRU** (`sh examples/benchmark_transformer.sh`,
part of `--target bench`): the LSTM and GRU above against a Transformer with
the same number of weights (char-gpt: 2 blocks of 32, 4 heads, context
128, tied output; for the names 2 blocks of 32 with dropout 0.1, context 32).
The LSTM and GRU numbers reproduce the gated benchmark's exactly. Validation
loss in nats per character:

| data | LSTM (64:lstm) | GRU (75:gru) | Transformer |
|---|---|---|---|
| English names | 1.974 · ppl 7.20 · 5 s | 1.985 · ppl 7.28 · 8 s | **1.901** · ppl 6.69 · 25 s |
| Arabic names | 2.387 · ppl 10.88 · 0.3 s | **2.323** · ppl 10.21 · 0.5 s | 2.479 · ppl 11.92 · 0.7 s |
| Alice | **1.586** · ppl 4.88 · 18 s | 1.615 · ppl 5.03 · 20 s | 1.637 · ppl 5.14 · 109 s |
| Kalila wa-Dimna | **1.909** · ppl 6.74 · 38 s | 1.930 · ppl 6.89 · 57 s | 1.954 · ppl 7.06 · 175 s |
| parameters (names / Alice / Kalila) | 25.2 k / 32.2 k / 30.1 k | 25.7 k / 32.6 k / 30.2 k | 24.1 k / 32.0 k / 31.3 k |

Larger models, each trained once:

| model | parameters | validation | time |
|---|---|---|---|
| Alice: 4 blocks of 64, 4 heads, dropout 0.2, context 128 | 213 k | **1.565** · ppl 4.78 | 386 s (30 epochs) |
| Kalila: `--preset arabic-gpt` (3 blocks of 64, dropout 0.1) | 162 k | 1.883 · ppl 6.57 | 306 s (20 epochs) |
| Kalila: two LSTMs of 96 (`96:lstm 96:dropout:rate=0.1 96:lstm`) | 131 k | **1.831** · ppl 6.24 | 115 s |

Honest summary:

* **At equal size the Transformer wins only on the English names** (1.901
  against 1.974 / 1.985). On the books it is behind both gated models (Alice
  1.637 against 1.586 / 1.615, Kalila 1.954 against 1.909 / 1.930) and it
  takes 3–6× longer to train (every position attends to every earlier one).
  On the 504 Arabic names it is clearly worse (2.48 against 2.32–2.39): with
  2.7 k characters it overfits early, before attention has learned much. A
  recurrent model's built-in bias — read in order, remember recent things —
  is worth a lot when data is small.
* **With more capacity it wins on Alice**: 213 k weights with dropout give
  1.565, better than every 32 k model. On Kalila the larger recurrent model
  is ahead (two stacked LSTMs, 131 k: 1.831; arabic-gpt, 162 k: 1.883).
* **Tiny Transformers need large learning rates**, ten times Adam's usual
  0.001 (the library's BENCHMARKS.md has the sweep), and a warm-up.
* What the comparison does show clearly is the *gradient path*
  ("Attention vs recurrence" above): 63 characters back on Alice the
  Transformer still receives 0.85 % of the last prediction's gradient,
  against 2.4·10⁻⁷ along the LSTM's cell and 4.2·10⁻⁷ along the GRU. At this
  scale, next-character prediction does not need that reach.

Generated with `--seed 1`, `--temperature 0.7` for the books (unedited):

* **English names**, the names Transformer: Edria, Doriella, Shanton, Selena
  *(in the data)*, Ilene *(in the data)*, Latia *(in the data)*, Sarann,
  Karola, Samina, Elizena.
* **Arabic names**, the names Transformer: سامم، ريم *(in the data)*، نسر، نارة، صادي، قالر، نام، عبدالحبدر، ناري، سدري.
* **Alice**, char-gpt (32 k):

  > Alice broud the had grearer again, so not the Queen short the went once
  > looked of you nead. “Yes, that you call, and I’ll you dome to a little put
  > to see the sole one tone, I had the door got for hear.”

  The 213 k model:

  > Alice another the excutione a little this the Queen the should right to
  > growever over she ways to see quite a what to she was crowded about at so
  > sitting to sit was she was and began cross …

* **Kalila wa-Dimna**, arabic-gpt (162 k):

  > قال : ما أن يصدق علي. فقال الفيل، ولا يدي بيدبا من الثور: إني لا يقدر على من
  > العيش به المريم والعاقبة، والأديب المنجل المدين والعمل. باب إذا جهد في الصغر …

Judged honestly: the Transformer's English names are as name-like as the
recurrent models'; its lower loss is not visible in ten samples. Its Arabic
names are the weakest output here. The Alice texts have the book's shape
(dialogue, "the Queen") with many broken words; the 213 k model's are no
different in kind. arabic-gpt writes the book's names and frame (الفيل،
بيدبا، الثور، "باب"), real words and phrases, a few invented words
(المنجل المدين), and no meaning beyond a phrase.

**Small datasets** (`sh examples/benchmark.sh ./build/neuromz 20`, seeds 1–20,
defaults unless shown; measured again on 2026-12-08 with the same results). Iris: 120 training rows, accuracy on the 30 held-out
rows of `examples/iris_test.csv`.

| example (seeds 1..20) | converged | median epochs | mean test accuracy |
|---|---|---|---|
| XOR, quick `new 2 4 1` | 20/20 | 176 | – |
| XOR, minimal `new 2 2 1` | 10/20 | 249 | – |
| XOR+AND, `new 2 4 2:sigmoid --loss mse` | 20/20 | 202 | – |
| Iris, quick `new 4 8 3` | 20/20 | 175 | 99.1% |
| Iris, `new 4 16:relu:he 8:leaky_relu=0.05 3:softmax`, lr 0.01, batch 16 | 20/20 | 105 | 98.8% |

The minimal 2-2-1 XOR network fails for half the seeds: with only two hidden
units the loss surface has well-known local minima. Two extra hidden units make
it reliable — a good thing to try with `trace` and `reinit`.

"Converged" means the whole-training-set loss reached the target (0.001 for
MSE, 0.07 for cross-entropy) before 5000 epochs.


## Tests

`cmake --build build --target test` runs `tests/cli_smoke.sh` (about 340
CLI checks): image layers on a generated dataset, English and Arabic name
models, generation determinism, traces in UTF-8 and ASCII, invalid UTF-8,
LSTM/GRU traces, `show gates`, `compare`, stacked models, Arabic
normalisation, Transformer specs and presets, attention traces in UTF-8 and
ASCII (Arabic included), `show attention`, `show params`, KV-cache and
no-cache generation, models that remember their training data,
no-network commands, malformed input, a 300 KB line and random binary
input, model files written by earlier versions, devices (`--device`, `set
--device`, `show device`; with a usable GPU also GPU training, a GPU file
on the CPU, gradient checks and traces on the GPU, running out of GPU
memory; without one, `--device cuda` failing cleanly), and MNIST, Alice
and Kalila wa-Dimna when they have been downloaded. With `-DNMZ_SERVER=PATH`
it also starts that neuromz-server on a free port and runs the remote flows
against it (about 370 more checks: profiles, `--host`/`--token`, new,
train with progress, test, predict, save and load, trace, generate, show,
show device, gate and attention views, import, step, gradcheck, compare,
reinit and set, jobs, batches, datasets, a users-mode
server with projects and tokens, a wrong token, no server). In a CUDA build with a
GPU the whole script runs on the GPU (`auto`). Every command must exit with the
expected status and never crash; `--target sanitize` runs it under ASan +
UBSan with leak detection. The library's own tests (gradient checks,
hand-computed values, file formats, ~111 000 checks) are in
[neuromz](https://github.com/mzprog/neuromz#tests).

**No test reaches a real server.** Your `client.conf` may name
a real server as its default profile, so every script that runs the
program — the smoke test, `tests/golden_probe.sh`, the example benchmarks —
goes through the guard in `tests/isolate.sh`: `NEUROMZ_CLIENT_CONFIG` must
be a file inside the script's own temporary directory, and every host in
it (and any `--host`) must be this machine on a port of the script's own
test servers. Otherwise the script stops with status 2 before the program
runs. `tests/isolation_test.sh` (the `isolation` test) proves it with a fake
program: no client.conf, the user's client.conf, a LAN server, a missing or
foreign port, `--host` elsewhere.

`tests/golden_probe.sh NEUROMZ OUTDIR [reference|fast]` is the golden probe:
seeded trainings, inferences and traces whose every file and output (timings
removed) gets a SHA-256 in `OUTDIR/SUMS`. Two builds compute the same when
their SUMS are equal (run both in the same OUTDIR path).

CI (GitHub Actions) builds and runs the smoke test with GCC and Clang on
Linux (also under ASan + UBSan), MSVC on Windows and Apple Clang on macOS,
against the pinned library commit, and builds with CUDA on Linux (no GPU
there: the smoke test checks that the program falls back to the CPU).
The Linux and Windows jobs also build neuromz-server at its pinned commit and
run the remote section against it. The tests that count run locally; CI is kept for
the badge. Benchmarks and dataset downloads are
not part of CI.

## Layout

```
src/            the neuromz program: the terminal of the command layer (neuromz-client, which has
                the commands): main.c the shell, Ctrl-C and the progress line, edit.c the line
                editor, term.c the only OS-specific file
tests/          cli_smoke.sh, golden_probe.sh, isolate.sh (the guard every script uses) and
                isolation_test.sh, model files written by earlier versions (fixtures), GPT-2's
                greedy continuations (gpt2_greedy.tsv)
examples/       XOR, XOR+AND, Iris, English and Arabic names; run_examples.sh; the benchmarks
data/           MNIST, Alice, Kalila (downloaded by --target data / data-text, gitignored)
```

Dataset sources and licences: [`examples/DATASETS.md`](examples/DATASETS.md).
Changes: [`CHANGELOG.md`](CHANGELOG.md).

## License

MIT — see [`LICENSE`](LICENSE). Copyright (c) 2017–2026 Mohamad Zbib.
