# Third-party notices

NeuroMZ (the `neuromz` program, `neuromz-server` and the libraries they are built from) is MIT-licensed:
see `LICENSE`. This package also contains:

| what | where | licence |
|---|---|---|
| Zstandard 1.5.7 (compression of uploads), compiled into both programs | the protocol library's `third_party/zstd` | BSD (below) |
| tables derived from the Unicode Character Database 15.1.0, compiled into both programs | the library's `src/text/unicode_tables.h` | Unicode License v3 (below) |
| the Microsoft Visual C++ runtime and its OpenMP library | `vcruntime140.dll`, `vcomp140.dll`, `msvcp140.dll`, `vcruntime140_1.dll` | Microsoft's redistributable files of Visual Studio 2026, distributed with these programs under the Visual Studio licence's Distributable Code terms (https://aka.ms/vs/18/redistribution) |
| NVIDIA's cuBLAS, and the CUDA runtime compiled into the CUDA module | `cublas64_13.dll`, `cublasLt64_13.dll`, `neuromz_cuda.dll` | NVIDIA's CUDA Toolkit EULA, which lists them as redistributable (Attachment A): `LICENSE-NVIDIA-CUDA.txt` |
| the example data sets | `examples/` | see `examples/DATASETS.md` (public domain and CC0) |

## Unicode Character Database 15.1.0

The tokenizer's tables of letters and numbers (the library's `src/text/unicode_tables.h`, compiled into both
programs) are derived from the Unicode Character Database 15.1.0
(https://www.unicode.org/Public/15.1.0/ucd/), distributed under the Unicode License v3:

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2023 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```
