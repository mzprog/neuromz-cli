# NeuroMZ for Linux (x86-64)

`neuromz` (the program) and `neuromz-server`, built on Ubuntu 22.04: they run on **Ubuntu 22.04 or newer,
Debian 12 or newer**, or any x86-64 Linux with **glibc 2.35 or newer** (`ldd --version` prints yours).

**Without an NVIDIA GPU, take `neuromz-VERSION-linux-x64.tar.gz`** (CPU only, small).
**With one, take `neuromz-VERSION-linux-x64-cuda.tar.gz`** (the same, with the GPU's part: about 400 MiB more).

Both have GCC's OpenMP runtime in `lib/` (the programs find it there by themselves: their RUNPATH is
`$ORIGIN/lib`). The -cuda package adds the GPU's part next to the programs: the CUDA module
(`libneuromz_cuda.so`) with NVIDIA's cuBLAS. The module uses the system's C++ runtime (`libstdc++.so.6`),
which every Ubuntu and Debian installation has.

## Install

```sh
sudo mkdir -p /opt/neuromz
sudo tar -xzf neuromz-VERSION-linux-x64-cuda.tar.gz -C /opt/neuromz --strip-components=1   # or the CPU package
sudo ln -sf /opt/neuromz/neuromz /opt/neuromz/neuromz-server /usr/local/bin/
neuromz --version
neuromz show device
```

Any folder works (`~/neuromz`, say): keep the programs, `lib/` and the `.so` files together. A symbolic link
to a program (as above) works; a copy of the program alone does not find `lib/` or the module.

## The GPU (NVIDIA)

With the -cuda package the programs compute on an NVIDIA GPU when they can and on the CPU otherwise:
`--device auto` (the default) takes the GPU when there is a usable one. A GPU needs NVIDIA's driver for CUDA 13 or newer and a
compute capability of 7.5 (Turing, GeForce 16 and RTX 20 series) or newer. On a machine without one,
every training notes `no usable GPU, using the CPU`, and `show device` says why: no driver, no GPU, a
driver older than CUDA 13 (update it), or a GPU older than 7.5 (it computes on the CPU). `--device cpu`
always uses the CPU; `--device cuda` asks for the GPU and fails with the reason where there is none.

The CPU package computes on the CPU. On a machine with NVIDIA's driver it says so, and which package to take
instead: `auto: NVIDIA driver found, but this package is CPU-only: download
neuromz-VERSION-linux-x64-cuda.tar.gz to use the GPU`.

The module may also live elsewhere: `cuda_module = FOLDER` in client.conf or in the server's `[compute]`
section, or the variable `NMZ_CUDA_MODULE`.

## First steps

`docs/QUICKSTART.md` trains a first network in five minutes; its commands are written for a build folder
(`./build/neuromz`): run them in this folder with `./neuromz`, or with `neuromz` once it is on the path. On a
machine with a usable GPU the device lines and the numbers differ from the guide's (computed on a CPU);
`--device cpu` gives the guide's numbers.

## The server

`config/server.conf.example` (every setting, with its default), `config/neuromz-server.service` (systemd,
for /opt/neuromz), and `docs/SERVER.md`. The program's profiles: `config/client.conf.example` and
`docs/USING-NEUROMZ.md`.

## Contents

| file | what |
|---|---|
| `neuromz`, `neuromz-server` | the programs |
| `libneuromz_cuda.so` | -cuda package: the CUDA module, which the programs use when there is a usable NVIDIA GPU |
| `libcublas.so.13`, `libcublasLt.so.13` | -cuda package: NVIDIA's cuBLAS, for the module (`LICENSE-NVIDIA-CUDA.txt`) |
| `lib/libgomp.so.1` | GCC's OpenMP runtime (`THIRD-PARTY-NOTICES.md`) |
| `docs/` | QUICKSTART, USING-NEUROMZ, SERVER, TRACE, BENCHMARKS |
| `examples/` | the example data (Iris, XOR, names) and their sources |
| `config/` | example server.conf, client.conf and systemd unit |
| `README.md`, `CHANGELOG.md`, `LICENSE`, `THIRD-PARTY-NOTICES.md` | |
| `LICENSE-NVIDIA-CUDA.txt` | -cuda package: NVIDIA's EULA for cuBLAS and the CUDA runtime |
