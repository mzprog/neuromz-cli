# NeuroMZ for Windows (x64)

`neuromz.exe` (the program) and `neuromz-server.exe`, built with Microsoft Visual C++: they run on
**Windows 10 and Windows 11, x64**.

**Without an NVIDIA GPU, take `neuromz-VERSION-windows-x64.zip`** (CPU only, small).
**With one, take `neuromz-VERSION-windows-x64-cuda.zip`** (the same, with the GPU's part: about 400 MiB more).

Nothing else needs to be installed: the Visual C++ runtime and its OpenMP library are next to the programs in
both. The -cuda zip adds the GPU's part: the CUDA module (`neuromz_cuda.dll`) with NVIDIA's cuBLAS.

## Install

Unzip the package anywhere, for example into `C:\neuromz` (PowerShell):

```powershell
Expand-Archive neuromz-VERSION-windows-x64-cuda.zip -DestinationPath $env:TEMP\nmz   # or the CPU zip
Move-Item $env:TEMP\nmz\neuromz-VERSION-windows-x64-cuda C:\neuromz
C:\neuromz\neuromz.exe --version
C:\neuromz\neuromz.exe show device
```

Keep the programs and the DLLs together in one folder. To run `neuromz` from any folder, add that folder
to your `Path` (Settings → System → About → Advanced system settings → Environment Variables).

## The GPU (NVIDIA)

With the -cuda zip the programs compute on an NVIDIA GPU when they can and on the CPU otherwise:
`--device auto` (the default) takes the GPU when there is a usable one. A GPU needs NVIDIA's driver for CUDA 13 or newer and a
compute capability of 7.5 (Turing, GeForce 16 and RTX 20 series) or newer. On a machine without one,
every training notes `no usable GPU, using the CPU`, and `show device` says why: no driver, no GPU, a
driver older than CUDA 13 (update it), or a GPU older than 7.5 (it computes on the CPU). `--device cpu`
always uses the CPU; `--device cuda` asks for the GPU and fails with the reason where there is none.

The CPU zip computes on the CPU. On a machine with NVIDIA's driver it says so, and which zip to take instead:
`auto: NVIDIA driver found, but this package is CPU-only: download neuromz-VERSION-windows-x64-cuda.zip to use
the GPU`.

The module may also live elsewhere: `cuda_module = FOLDER` in client.conf or in the server's `[compute]`
section, or the variable `NMZ_CUDA_MODULE`.

## First steps

`docs\QUICKSTART.md` trains a first network in five minutes; its commands are written for a build folder
(`./build/neuromz`): run them in this folder with `.\neuromz.exe`, or with `neuromz` once it is on the
`Path`. PowerShell has no `<`: QUICKSTART shows how to pipe a file in instead. On a machine with a usable
GPU the device lines and the numbers differ from the guide's (computed on a CPU); `--device cpu` gives the
guide's numbers.

## The server

`config\server.conf.example` (every setting, with its default) and `docs\SERVER.md`, whose section "As a
service" installs `neuromz-server.exe` as the Windows service `NeuroMZServer` (`--install-service`, from an
administrator's PowerShell). The program's profiles: `config\client.conf.example` and
`docs\USING-NEUROMZ.md`.

## Contents

| file | what |
|---|---|
| `neuromz.exe`, `neuromz-server.exe` | the programs |
| `neuromz_cuda.dll` | -cuda zip: the CUDA module, which the programs use when there is a usable NVIDIA GPU |
| `cublas64_13.dll`, `cublasLt64_13.dll` | -cuda zip: NVIDIA's cuBLAS, for the module (`LICENSE-NVIDIA-CUDA.txt`) |
| `vcruntime140.dll`, `vcomp140.dll`, `msvcp140.dll`, `vcruntime140_1.dll` | the Microsoft Visual C++ runtime and its OpenMP library (`THIRD-PARTY-NOTICES.md`): the ones the programs (and, in the -cuda zip, the module) import |
| `docs\` | QUICKSTART, USING-NEUROMZ, SERVER, TRACE, BENCHMARKS |
| `examples\` | the example data (Iris, XOR, names) and their sources |
| `config\` | example server.conf and client.conf |
| `README.md`, `CHANGELOG.md`, `LICENSE`, `THIRD-PARTY-NOTICES.md` | |
| `LICENSE-NVIDIA-CUDA.txt` | -cuda zip: NVIDIA's EULA for cuBLAS and the CUDA runtime |
