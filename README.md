# llama-dory2-pascal

[![Build Status](https://github.com/Opc9/llama-dory2-pascal/actions/workflows/build-dory2-sm61.yml/badge.svg)](https://github.com/Opc9/llama-dory2-pascal/actions/workflows/build-dory2-sm61.yml)
[![Release](https://img.shields.io/github/v/release/Opc9/llama-dory2-pascal?label=Download&color=2ea44f)](https://github.com/Opc9/llama-dory2-pascal/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Prebuilt **Windows x64 CUDA 12.9** binaries of [`shan18/llama.cpp`](https://github.com/shan18/llama.cpp/tree/nemotron-academia) (`nemotron-academia`, commit `c7a2009`) compiled specifically for **NVIDIA Pascal (`sm_61`)** GPUs—GTX 1050, 1050 Ti, 1060, 1070, 1070 Ti, 1080, 1080 Ti, and Titan Xp.

Exists to bridge the gap while upstream `dory2` support ([`ggml-org/llama.cpp#32766`](https://github.com/ggml-org/llama.cpp/pull/32766)) is pending merge, so Pascal owners can run **NVIDIA Nemotron-Labs Dory 2.0 4B** locally without installing Visual Studio Build Tools.

---

## Requirements

- **OS:** Windows 10 / 11 (x64)
- **GPU:** NVIDIA Pascal (`sm_61`) with a CUDA 12–compatible driver
- **CUDA Runtime:** CUDA Toolkit 12.x installed locally (or `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll` placed next to `llama-server.exe`)
- **Model:** A GGUF checkpoint of [NVIDIA-Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) (e.g., `Q8_0` for 8 GB VRAM)

---

## Quick Start

1. Download and extract the latest `.zip` from **[Releases](https://github.com/Opc9/llama-dory2-pascal/releases/latest)**.
2. Open PowerShell in the extracted folder and run:

```powershell
# Add your CUDA 12.x bin folder to PATH (skip if already in system PATH)
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;$env:PATH"

.\llama-server.exe `
  -m "path\to\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf" `
  --alias dory2 `
  --host 127.0.0.1 --port 8080 `
  -ngl 999 `
  --ctx-size 8192 --parallel 1 `
  --batch-size 512 --ubatch-size 512 `
  --cache-type-k f16 --cache-type-v f16 `
  --no-context-shift `
  --jinja --reasoning on `
  --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1 `
  --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:last_loop"
```

3. Open `http://127.0.0.1:8080` in your browser for the Web UI, or point any OpenAI-compatible client to `http://127.0.0.1:8080/v1` (model: `dory2`).

> **Tip:** Set `dory2.num_loops` to `int:1` (fastest), `int:2` (recommended default), or `int:4` (maximum reasoning accuracy). Keeping `recurrent_kv_cache_mode=str:last_loop` holds KV cache VRAM at the 1-loop footprint regardless of loop count.

---

## Verified Benchmark (GTX 1070 8 GB)

| Metric | Result |
| :--- | :--- |
| **GPU** | NVIDIA GeForce GTX 1070 8 GB (`sm_61`) |
| **Model** | `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf` |
| **Settings** | `num_loops=2`, `last_loop` KV cache, `8192` ctx, `f16` KV |
| **VRAM Used** | ~4.15 GB (leaving ~2.8+ GB free) |
| **Prompt Processing** | ~217 tok/s |
| **Generation (Steady-State)** | ~21.3 tok/s |

Benchmark proof with 16834 ctx
![GTX 1070 8 GB Dory 2.0 Benchmark](benchmark-gtx1070.png)
---

## Build Configuration

Compiled via GitHub Actions (`windows-2022`, MSVC 2022, Ninja, CUDA 12.9.1) with:

- `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61`
- `-DGGML_NATIVE=OFF` (portable across non-AVX-512 CPUs)
- `-DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF` (zero external DLL dependencies beyond CUDA 12)

See [`.github/workflows/build-dory2-sm61.yml`](.github/workflows/build-dory2-sm61.yml) for the full reproducible workflow.
