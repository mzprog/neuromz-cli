# Third-party notices

NeuroMZ (the `neuromz` program, `neuromz-server` and the libraries they are built from) is MIT-licensed:
see `LICENSE`. These packages also contain:

| what | where | licence |
|---|---|---|
| Zstandard 1.5.7 (compression of uploads), compiled into both programs | the protocol library's `third_party/zstd` | BSD (below) |
| GCC's OpenMP runtime | `lib/libgomp.so.1` | GPL 3 with the GCC Runtime Library Exception 3.1 (below), which allows shipping it with programs that are not GPL |
| the example data sets | `examples/` | see `examples/DATASETS.md` (public domain and CC0) |

The CUDA package (`neuromz-…-linux-x64-cuda.tar.gz`) adds NVIDIA's cuBLAS (`libcublas.so.13`,
`libcublasLt.so.13`) and the CUDA runtime compiled into `libneuromz_cuda.so`, redistributed under NVIDIA's
CUDA Toolkit EULA (Attachment A lists them): `LICENSE-NVIDIA-CUDA.txt`.
