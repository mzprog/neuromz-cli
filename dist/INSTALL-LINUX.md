# NeuroMZ for Linux (x86-64)

`neuromz` (the program) and `neuromz-server`, built on Ubuntu 22.04: they run on **Ubuntu 22.04 or newer,
Debian 12 or newer**, or any x86-64 Linux with **glibc 2.35 or newer** (`ldd --version` prints yours).
Nothing else needs to be installed: GCC's OpenMP runtime comes in `lib/`, and the programs find it there
by themselves (their RUNPATH is `$ORIGIN/lib`).

## Install

```sh
sudo mkdir -p /opt/neuromz
sudo tar -xzf neuromz-VERSION-linux-x64.tar.gz -C /opt/neuromz --strip-components=1
sudo ln -sf /opt/neuromz/neuromz /opt/neuromz/neuromz-server /usr/local/bin/
neuromz --version
```

Any folder works (`~/neuromz`, say): keep `neuromz`, `neuromz-server` and `lib/` together. A symbolic link
to a program (as above) works; a copy of the program alone does not find `lib/`.

## The GPU (NVIDIA)

Unpack the CUDA package over the same folder:

```sh
sudo tar -xzf neuromz-VERSION-linux-x64-cuda.tar.gz -C /opt/neuromz --strip-components=1
neuromz show device
```

It adds `libneuromz_cuda.so` (the CUDA module) next to the programs, and cuBLAS next to it. It needs
NVIDIA's driver for CUDA 13 or newer and a GPU of compute capability 7.5 (Turing) or newer. Without the
module, or without a driver or a GPU, the programs compute on the CPU, and `show device` says what is
missing. The module may also live elsewhere: `cuda_module = FOLDER` in client.conf or in the server's
`[compute]` section, or the variable `NMZ_CUDA_MODULE`.

## First steps

`docs/QUICKSTART.md` trains a first network in five minutes; its commands are written for a build folder
(`./build/neuromz`): run them in this folder with `./neuromz`, or with `neuromz` once it is on the path.

## The server

`config/server.conf.example` (every setting, with its default), `config/neuromz-server.service` (systemd,
for /opt/neuromz), and `docs/SERVER.md`. The program's profiles: `config/client.conf.example` and
`docs/USING-NEUROMZ.md`.

## Contents

| file | what |
|---|---|
| `neuromz`, `neuromz-server` | the programs |
| `lib/libgomp.so.1` | GCC's OpenMP runtime (`THIRD-PARTY-NOTICES.md`) |
| `docs/` | QUICKSTART, USING-NEUROMZ, SERVER, TRACE, BENCHMARKS |
| `examples/` | the example data (Iris, XOR, names) and their sources |
| `config/` | example server.conf, client.conf and systemd unit |
| `README.md`, `CHANGELOG.md`, `LICENSE`, `THIRD-PARTY-NOTICES.md` | |
