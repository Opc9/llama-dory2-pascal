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
  --ctx-size 16384 --parallel 1 `
  --batch-size 512 --ubatch-size 512 `
  --cache-type-k f16 --cache-type-v f16 `
  --no-context-shift `
  --jinja --reasoning-budget 1024 `
  --temp 1 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1 `
  --override-kv "dory2.num_loops=int:1,dory2.recurrent_kv_cache_mode=str:last_loop"
```

3. Open `http://127.0.0.1:8080` in your browser for the Web UI, or point any OpenAI-compatible client to `http://127.0.0.1:8080/v1` (model: `dory2`).

> **Tip:** Set `--reasoning-budget 1024` with `dory2.num_loops=int:1` to prevent endless *"Wait..."* verification loops while keeping single-loop speed (~29.6 tok/s). Keeping `recurrent_kv_cache_mode=str:last_loop` holds KV cache VRAM at the 1-loop footprint regardless of loop count.

---

## Recommended Findings & Profiles (GTX 1070 8 GB / `Q8_0`)

Out of the box, Dory2 (`num_loops=2`, `temp=1.0`, unbounded thinking) is prone to repetitive *"Wait..."* / *"Let me read carefully..."* verification loops that burn 5k–10k tokens on simple prompts. Capping thinking with `--reasoning-budget` and matching `num_loops` to the task makes the model fast, predictable, and reliable.

### Configuration Comparison

| Profile / Use Case | `num_loops` | Reasoning Setting | Temp | `top_p` | Throughput | Behavior & Benchmark Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **Best Overall (Recommended)** | `1` | `--reasoning-budget 1024` | `1.0` | `0.95` | **~29.6 tok/s** | Clean passes on 5/5 MCQs (1,045 tok, 35.15s), Wolf/Goat/Cabbage (1,242 tok, 42.01s), and Solar JSON (`15.26`, 1,413 tok, 47.73s). Avoids runaway loops while keeping single-loop speed. |
| **Fast / Direct / MCQs** | `1` | `--reasoning off` | `0.3` | `0.95` | **~29.0–29.8 tok/s** | 6/6 consistent on MCQs (656ms) and accurate Solar JSON (`15.26`). Low temp eliminates single-pass sampling flips. |
| **Fast / Direct (Default Temp)** | `1` | `--reasoning off` | `1.0` | `0.95` | **~29.0 tok/s** | Occasional random flips on close MCQ distractors without thinking or lower temp. |
| **2-Loop Budgeted Reasoning** | `2` | `--reasoning-budget 512` | `1.0` | `0.95` | **~20.6–20.7 tok/s** | Stable Solar JSON (`15.26`, 965–1,049 tok, ~47–51s). No extra math accuracy observed over 1-loop + 1024 budget despite ~30% lower throughput. |
| **2-Loop Low Temp (Avoid)** | `2` | `--reasoning off` | `0.3` | `0.95` | — | Consistently produces gross-sum math errors (`18.75` instead of `15.26` on the Solar prompt — omits afternoon battery/load subtraction). |
| **Stock Default (N/R)** | `2` | Unbounded | `1.0` | `0.95` | — | Prone to endless self-verification loops (*"Wait..."*, *"Let me read carefully..."*), burning 5k–10k+ tokens on simple problems. |

### Key Takeaways

- **`--reasoning-budget` is the main fix:** Bounding thinking to `512`–`1024` tokens stops unbounded verification spirals and turns Dory2 from near-unusable into a reliable local model.
- **`num_loops=1` outperforms `2` for daily use:** The extra recurrent pass drops speed from **~29.6 tok/s** to **~20.6 tok/s** without improving math accuracy in these tests.
- **Inverse temperature behavior:** With `num_loops=1` and thinking **off**, `temp=0.3` is far more consistent than `1.0`. With `num_loops=2`, `temp=0.3` collapses onto wrong arithmetic paths (`18.75` gross sum), while `temp=1.0` succeeds.

---

## Verified Benchmark (GTX 1070 8 GB)

### Baseline (`num_loops=2`, `8192` ctx)

| Metric | Result |
| :--- | :--- |
| **GPU** | NVIDIA GeForce GTX 1070 8 GB (`sm_61`) |
| **Model** | `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf` |
| **Settings** | `num_loops=2`, `last_loop` KV cache, `8192` ctx, `f16` KV |
| **VRAM Used** | ~4.15 GB (leaving ~2.8+ GB free) |
| **Prompt Processing** | ~217 tok/s |
| **Generation (Steady-State)** | ~21.3 tok/s |

### Recommended (`num_loops=1`, `--reasoning-budget 1024`, `16384` ctx)

| Metric | Value |
| :--- | :--- |
| **Prompt eval time** | `290.09 ms` / `191 tokens` (`1.52 ms/tok`, **`658.41 tok/s`**) |
| **Generation eval time** | `47732.49 ms` / `1413 tokens` (`33.80 ms/tok`, **`29.58 tok/s`**) |
| **Total time** | `48022.58 ms` / `1604 tokens` |
| **Graphs reused / reallocs** | `1406` / `0` |
| **Slot context / threads** | `16384` ctx, `n_slots=1`, `n_threads=6` |

16K ctx Benchmark 2 Loops
![GTX 1070 8 GB Dory 2.0 Benchmark](benchmark-gtx1070.png)

---

## Build Configuration

Compiled via GitHub Actions (`windows-2022`, MSVC 2022, Ninja, CUDA 12.9.1) with:

- `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61`
- `-DGGML_NATIVE=OFF` (portable across non-AVX-512 CPUs)
- `-DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF` (zero external DLL dependencies beyond CUDA 12)

See [`.github/workflows/build-dory2-sm61.yml`](.github/workflows/build-dory2-sm61.yml) for the full reproducible workflow.
