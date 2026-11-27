# Changelog

All notable changes to the `neuromz` program. Up to 2.2 the versions
followed the library ([neuromz](https://github.com/mzprog/neuromz)): CLI
vX.Y.Z built against library vX.Y.Z. From 2.3 the program moves on its own
when only it changes; `neuromz --version` names both. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [2.3.0] — 2026-11-27

Builds against library v2.2.0 (unchanged) and protocol v2.0.0.

### Changed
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

## [2.2.0] — 2026-11-27

### Added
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

### Changed
- `new` builds through the library's `nmz_model_new`: the layer grammar,
  the presets and the explanations moved into the library, so a server
  builds the same models. The output is byte for byte what it was (43
  cases compared).
- Training options are parsed by the library's `nmz_train_option`, and
  the configuration line comes from its `nmz_train_describe`.
- Pins library v2.2.0 and fetches neuromz-protocol v1.0.0 (`NMZP_TAG`,
  `NMZP_LOCAL_PATH`).

### Unchanged
- Local mode: every command, message and file (the smoke test's local
  checks pass as before).

## [2.1.0] — 2026-11-27

### Added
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

### Changed
- Pins library v2.1.0.

## [2.0.1] — 2026-11-27

### Fixed
- Pins library v2.0.1, whose Windows data scripts work in Windows
  PowerShell 5.1 (in 2.0.0, `--target data-text` stopped with a checksum
  error there; the CLI's data targets run the library's scripts).

## [2.0.0] — 2026-11-27

First release as its own repository. The program was developed in the
library's repository through phases 1–5; that history is kept here
(`git log`), with `cli/` renamed to `src/`.

### The program (phases 1–5)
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

### Added in 2.0.0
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

### Fixed in 2.0.0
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

### Changed in 2.0.0
- Weight-update tables in `trace` / `step` show a summary line per matrix
  (count, mean |Δ|, max |Δ|) and the 8 largest updates; `--full` shows all.
- Preset descriptions quote measured epoch times (the MNIST CNN preset still
  said "about a minute each (naive convolution)"; it is ~30 s with im2col).
- Data downloads are `--target data` / `--target data-text` (the library's
  scripts: shell on Unix-like systems, PowerShell on Windows, the same
  checksums).

[2.3.0]: https://github.com/mzprog/neuromz-cli/releases/tag/v2.3.0
[2.2.0]: https://github.com/mzprog/neuromz-cli/releases/tag/v2.2.0
[2.1.0]: https://github.com/mzprog/neuromz-cli/releases/tag/v2.1.0
[2.0.1]: https://github.com/mzprog/neuromz-cli/releases/tag/v2.0.1
[2.0.0]: https://github.com/mzprog/neuromz-cli/releases/tag/v2.0.0
