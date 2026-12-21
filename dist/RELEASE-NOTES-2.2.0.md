<!-- The GitHub release text of v2.2.0, as published on https://github.com/mzprog/neuromz-cli/releases/tag/v2.2.0
on 2026-12-21. The tagged copy has placeholders for the commits and the Linux packages' sizes and SHA-256s:
CI builds the packages from the tag. -->

# NeuroMZ 2.2.0

NeuroMZ 2.2.0 brings text-to-image diffusion models, image outputs, models that write about an image, and
training plans that resume, accumulate and sample on a server. It consists of four repositories, released
together on 2026-12-21:

| repository | version | what it is | commit |
|---|---|---|---|
| [neuromz](https://github.com/mzprog/neuromz) | 2.2.0 | the library (C11) | `82a8c95` |
| [neuromz-cli](https://github.com/mzprog/neuromz-cli) | 2.2.0 | the `neuromz` program | `e2a7cf4` |
| [neuromz-server](https://github.com/mzprog/neuromz-server) | 2.2.0 | `neuromz-server`, which runs jobs for the program | `75b08c8` |
| [neuromz-protocol](https://github.com/mzprog/neuromz-protocol) | 1.2.0 | the NeuroMZ protocol 1 and its C library | `0af1529` |

All four are under the MIT licence.

## Highlights

**Models and data**
- Text to image (diffusion, DiT-style): `new "join( text 40 256:embed + image 3x32x32 256:patch:k=4 )"
  256:attn=full ... 3:unpatch:k=4 3:out --diffusion`, trained on a CSV of `text` and `image`, and
  `generate "TEXT" --out img.png [--steps 50] [--guidance 3] [--seed N] [--count N]` (DDIM with
  classifier-free guidance; `help new diffusion`).
- Image-to-image models (denoising): `C:out` last, `--loss l1` (the default) or `mse`, `--noise N` (Gaussian
  noise drawn anew each time an image is used), PSNR in training and test, and
  `generate --image IN --out OUT.png`.
- Text about an image: `join( image 3x32x32 64:patch:k=4 + text 40 64:embed )` puts an image's squares and a
  text in one sequence (`help new join`); `generate --image FILE`, `trace --image FILE --text TEXT`. PNG
  images of every colour type and depth are read, and `--resize` fits an image of another size instead of
  refusing it.
- A block's attention mode: `attn=causal` (the default), `full` (every position sees every position) and
  `prefix` (an image's squares see one another; the positions after them see them).
- Class labels are matched by name to the model's classes in train, test, predict and validation files: a
  file whose labels first appear in another order no longer trains or tests the wrong classes.

**Training**
- Training plans on a server: data larger than the server's limits is cut into parts and trained as stages
  with one learning-rate schedule (`help plans`); `train FOLDER` trains its files; `jobs wait MODEL` follows
  the plan in one live line.
- `--accumulate N` (an update from N batches, in the memory of one), `train --sample TEXT` (a continuation
  after each epoch), `test --batch N`, and checkpoints every 30 minutes by default, also within an epoch and
  locally.
- With validation the best epoch's weights are kept, and the summary says which.
- `models grow --add N` adds Transformer blocks that pass their input through, so the model computes what it
  did and training goes on from its level; `models copy SRC DST` makes a model or a version a new, trainable
  model.
- `show importance` works a group at a time: Ctrl-C or `jobs cancel` keeps the groups finished.

**The program**
- One format for every duration (`42s`, `1m 40s`, `1h 40m 0s`); a progress line that never goes back, with
  its phase (`training 45%`, `validating`, `saving`) and the time left.
- `jobs` lists one line a job, `status` has a version column and short progress, and `jobs prune` deletes
  finished jobs now.
- `jobs cancel`, `jobs retry` and `batch show|cancel` act on every id given; `\"` inside double quotes is a
  double quote in the shell (`help quoting`); Ctrl-C during `generate` stops it.
- Generation on the CPU no longer wakes every thread for each small product of a step: beside other busy
  programs a 512-wide model ran at 50 s per 100 characters on 4 cores, now 3 s.

**The server and the protocol (1.2.0)**
- Diffusion, image-output and image-text models; a project's PNG images kept by SHA-256 and sent once
  (`images.missing`, `images.upload`).
- A job interrupted by a stop or a crash goes on from its checkpoint; after a restart it takes its model back
  before the jobs queued behind it.
- Training always updates the model it trains, as a new version: no more `NAME.jID` copies.
- `models.grow`, `models.copy`, `jobs.prune`, a running job's phase and a waiting job's `after`, each
  announced as a capability.
- A failed or cancelled GPU job gives its device memory back.

The full lists of changes are in each repository's `CHANGELOG.md`.

## Upgrading

- `new`: a stride-1 conv with an odd square kernel pads by default (`pad=same`: the height and width kept);
  `pad=0` gives the old size. Saved models keep their padding, the older `conv:F:K` form converts to
  `:pad=0`, and the presets keep their sizes.
- A residual is written `res( LAYER LAYER ... )`; `W:res(...)` is refused with the command in the new form.
  The layer and its file record are unchanged.
- Training a server's model always updates it, as a new version, whatever `save` says; `train --as NAME`
  now trains a copy, the new model NAME, and the read-only version label is `--label`.
- `generate` without `--seed` uses a new seed each run (`--verbose` prints it); `--seed N` repeats a text.
- A file with a label the model does not know is an error naming it; the training files give a new model
  its classes, in their order. Programs that use the library refuse data whose class names are not in the
  model's order: `nmz_dataset_match_classes` puts them there.
- Training on several files gives each file its own noise draws; one file draws as before.
- The protocol is 1.2: 2.2 programs and servers say "1.2" to each other, "1.1" with 2.1 and "1.0" with 2.0;
  what 2.2 adds is announced as capabilities.
- A server's configuration has new keys, with their defaults: `[limits] max_generate_count = 64`, and in
  `[jobs]` `split_mb = 10`, `split_rows = 10000` and `checkpoint_minutes = 30`. `generate --count N` on a
  server is refused at once when N is above `max_generate_count`.
- An interrupted job goes on from its checkpoint; `jobs retry` still runs it from the start.
- A CUDA module of 2.1 does not load: the backend ABI is 14.
- Two packages per system (below): 2.1.0 had the one with the GPU's part only.

## Packages

Two packages per operating system, both with `neuromz` and `neuromz-server`, the same programs:

- **Without an NVIDIA GPU, take the small one** (`neuromz-2.2.0-linux-x64.tar.gz`,
  `neuromz-2.2.0-windows-x64.zip`): CPU only, with no CUDA module, no cuBLAS and no NVIDIA EULA; a few MB.
- **With one, take `-cuda`** (`neuromz-2.2.0-linux-x64-cuda.tar.gz`, `neuromz-2.2.0-windows-x64-cuda.zip`): the
  same, plus the CUDA module (`libneuromz_cuda.so`, `neuromz_cuda.dll`) with NVIDIA's cuBLAS and
  `LICENSE-NVIDIA-CUDA.txt`; about 400 MiB more, mostly cuBLAS. The same programs use an NVIDIA GPU when
  there is a usable one and the CPU otherwise.

| file | for | size | SHA-256 |
|---|---|---|---|
| `neuromz-2.2.0-windows-x64.zip` | Windows 10 and 11, x64; CPU only | 2,377,248 bytes (2.3 MiB) | `747030c191a7c30f4b771e960e0f795edc13c12179d70739e676f6a22a522bdf` |
| `neuromz-2.2.0-windows-x64-cuda.zip` | Windows 10 and 11, x64; with the GPU's part | 431,547,031 bytes (411.6 MiB) | `5015274f6d15e5c222a5eb333e7447cbbffd694cceea5b37c796a0c93d719d93` |
| `neuromz-2.2.0-linux-x64.tar.gz` | Ubuntu 22.04+, Debian 12+ (x86-64, glibc 2.35 or newer); CPU only | 2,926,273 bytes (2.8 MiB) | `6f1df90e6e6c25444a5a0b02406b3abf339d640d62c343212c3ca819f0dbe5d8` |
| `neuromz-2.2.0-linux-x64-cuda.tar.gz` | Ubuntu 22.04+, Debian 12+ (x86-64, glibc 2.35 or newer); with the GPU's part | 448,937,511 bytes (428.1 MiB) | `0512e93531804fdda8e840277d9d317e0ef6b3e367e95bb88f116efecc5e853d` |

`SHA256SUMS` lists all four. Check a download with `sha256sum -c SHA256SUMS` (Linux, Git Bash) or
`Get-FileHash FILE` (PowerShell). The CUDA module holds machine code for compute capabilities 7.5, 8.0, 8.6,
8.9, 9.0, 10.0 and 12.0, and PTX for later GPUs.

The CPU package on a machine with NVIDIA's driver says so, and which package to take, in every training's
device note and in `show device`: `auto: NVIDIA driver found, but this package is CPU-only: download
neuromz-2.2.0-linux-x64-cuda.tar.gz to use the GPU` (the Windows zip names
`neuromz-2.2.0-windows-x64-cuda.zip`).

Each package contains:
- `neuromz` and `neuromz-server`; in the -cuda packages also the CUDA module and cuBLAS;
- on Windows, the Visual C++ runtime DLLs; on Linux, GCC's OpenMP runtime in `lib/`;
- `docs/` (QUICKSTART, USING-NEUROMZ, SERVER, TRACE, BENCHMARKS), `examples/`, and `config/` (example
  `server.conf` and `client.conf`, and on Linux a systemd unit);
- `INSTALL.md`, `README.md`, `CHANGELOG.md`, `LICENSE` and `THIRD-PARTY-NOTICES.md` (Zstandard, the Unicode
  Character Database tables, the Visual C++ runtime or GCC's OpenMP runtime, and in the -cuda packages
  NVIDIA's cuBLAS and CUDA runtime under NVIDIA's CUDA Toolkit EULA, with `LICENSE-NVIDIA-CUDA.txt`).

## Install

### Windows

Unzip the package anywhere, for example into `C:\neuromz` (PowerShell). The folder inside the zip is named
like the zip (`neuromz-2.2.0-windows-x64-cuda`, or `neuromz-2.2.0-windows-x64` for the CPU zip), which
installs the same way:

```powershell
Expand-Archive neuromz-2.2.0-windows-x64-cuda.zip -DestinationPath $env:TEMP\nmz
Move-Item $env:TEMP\nmz\neuromz-2.2.0-windows-x64-cuda C:\neuromz
C:\neuromz\neuromz.exe --version
C:\neuromz\neuromz.exe show device
```

Keep the programs and the DLLs together in one folder. To run `neuromz` from any folder, add the folder to
your `Path`. `neuromz-server.exe --install-service` installs the server as the Windows service
`NeuroMZServer` (from an administrator's PowerShell; `docs\SERVER.md`, "As a service"). To uninstall, delete the
folder and take it off your `Path`; if the server was installed as a service, run
`neuromz-server.exe --uninstall-service` first.

### Linux

```sh
sudo mkdir -p /opt/neuromz
sudo tar -xzf neuromz-2.2.0-linux-x64-cuda.tar.gz -C /opt/neuromz --strip-components=1   # or the CPU package
sudo ln -sf /opt/neuromz/neuromz /opt/neuromz/neuromz-server /usr/local/bin/
neuromz --version
neuromz show device
```

The CPU package (`neuromz-2.2.0-linux-x64.tar.gz`) installs the same way. Any folder works; keep the
programs, `lib/` and the `.so` files together. A symbolic link to a program works; a copy of the program
alone does not find `lib/` or the module. `config/neuromz-server.service` runs the server under systemd from
`/opt/neuromz` (`docs/SERVER.md`, "As a service"). To uninstall, remove the folder and the links.

### Both

With a -cuda package, `--device auto` (the default) uses the GPU when there is a usable one. Otherwise every
training notes `no usable GPU, using the CPU`, and `show device` says why. The CPU package computes on the
CPU; on a machine with NVIDIA's driver it names the -cuda package to take instead. `--device cpu` always
uses the CPU; `--device cuda` asks for the GPU and fails with the reason where there is none. The module may
also be in another folder: `cuda_module = FOLDER` in `client.conf` or in the server's `[compute]` section,
or the variable `NMZ_CUDA_MODULE`. `docs/QUICKSTART.md` trains a first network in a few minutes; on a
machine with a usable GPU its device lines and numbers differ from the guide's, and `--device cpu` gives the
guide's numbers.

## Compatibility

- **Windows:** Windows 10 and Windows 11, x64.
- **Linux:** x86-64 with glibc 2.35 or newer (Ubuntu 22.04 or newer, Debian 12 or newer). The CUDA module uses
  the system's C++ runtime (`libstdc++.so.6`), which these distributions have.
- **GPU (optional, the -cuda packages):** an NVIDIA GPU of compute capability 7.5 (Turing: GeForce 16 and
  RTX 20 series) or newer, with NVIDIA's driver for CUDA 13 or later. Without one, the programs compute on
  the CPU. cuDNN 9 is optional (faster convolutions) and not included; `cudnn_path` names its folder.
- **macOS:** build from source (Apple Clang, CPU only); there is no macOS package.
- **Model files** (`.nmz`) are the same on every platform and device, still format 3: models saved by 2.0.0
  and 2.1.0 load in 2.2.0 and keep their padding; a residual's file record and a causal block's configuration
  are unchanged.
- **The protocol:** the program and the server of this release speak protocol 1.2 with each other, 1.1 with
  a 2.1.0 program or server and 1.0 with a 2.0.0 one.

## Known limitations

From `docs/USING-NEUROMZ.md` ("Limitations"):

- Float32 only.
- CSV: comma-separated (another delimiter for `pack --delimiter`), no quoted commas; numeric class ids are
  read as a regression target; at most 10,000 classes. Windows are cut from the series per batch; a dataset
  that does not fit in the memory available is refused before it is made.
- `--val F` takes the last fraction of the file, unshuffled: shuffle i.i.d. data first, or use `--val-file`.
- Recurrent and Transformer layers take numbers in sequence; text models take token ids. On a GPU the
  losses `huber`, `gauss`, `l1` and heads are computed on the host.
- Speed (the library's release benchmarks): on the GPU PyTorch trains Transformers 1.06–1.07× faster with
  60–80 % of NeuroMZ's memory peak, while NeuroMZ trains the MNIST CNN 5.1× and an LSTM 3.3× faster. On the
  CPU the fast kernels train at 0.5–1.0× PyTorch's time on the library's benchmarks.
- Remote mode has no TLS: use it on trusted networks or through an SSH tunnel or a VPN. One GPU per server.
  Datasets and models must fit the server's storage quota.
- Options given to `train` apply to that run only (`set` keeps them); the default target loss can end
  training early (`--target-loss 0` runs every epoch); a one-shot `train` without `-o FILE` saves nothing.
- Generation on a server runs while the request waits, on one of the server's threads: it is not a job, and
  one request asks for at most `max_generate_count` texts or images (64 by default). Generation as a job is
  planned for 2.3.

## Documentation

- [README](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/README.md) of the program: the beginner and
  advanced paths, MNIST, text models, Transformers, imports, chat, the GPU, results.
- [QUICKSTART](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/QUICKSTART.md),
  [USING-NEUROMZ](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/USING-NEUROMZ.md),
  [TRACE](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/TRACE.md),
  [SERVER](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/SERVER.md),
  [JSON](https://github.com/mzprog/neuromz-cli/blob/v2.2.0/docs/JSON.md).
- The [library's README](https://github.com/mzprog/neuromz/blob/v2.2.0/README.md) and its
  [BENCHMARKS.md](https://github.com/mzprog/neuromz/blob/v2.2.0/docs/BENCHMARKS.md) (NeuroMZ against PyTorch
  on the CPU and the GPU).
- The [server's README](https://github.com/mzprog/neuromz-server/blob/v2.2.0/README.md).
- The protocol's [PROTOCOL.md](https://github.com/mzprog/neuromz-protocol/blob/v1.2.0/PROTOCOL.md).
