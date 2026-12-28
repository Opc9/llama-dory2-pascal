# llama-dory2-pascal

[![Build Status](https://github.com/Opc9/llama-dory2-pascal/actions/workflows/build-dory2-sm61.yml/badge.svg)](https://github.com/Opc9/llama-dory2-pascal/actions/workflows/build-dory2-sm61.yml)
[![Release](https://img.shields.io/github/v/release/Opc9/llama-dory2-pascal?label=Download&color=2ea44f)](https://github.com/Opc9/llama-dory2-pascal/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Prebuilt **Windows x64 CUDA 12.9** binaries of [`shan18/llama.cpp`](https://github.com/shan18/llama.cpp/tree/nemotron-academia) (`nemotron-academia`, commit `c7a2009`) compiled specifically for **NVIDIA Pascal (`sm_61`)** GPUs—GTX 1050, 1050 Ti, 1060, 1070, 1070 Ti, 1080, 1080 Ti, and Titan Xp.

This repo bridges the gap while upstream `dory2` support ([`ggml-org/llama.cpp#32766`](https://github.com/ggml-org/llama.cpp/pull/32766)) is pending merge, letting Pascal owners run **NVIDIA Nemotron-Labs Dory 2.0 4B** locally without installing Visual Studio Build Tools.

---

## Requirements

- **OS:** Windows 10 / 11 (x64)
- **GPU:** NVIDIA Pascal (`sm_61`) with a CUDA 12–compatible driver
- **CUDA Runtime:** CUDA Toolkit 12.x installed locally (or `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll` placed next to `llama-server.exe`)
- **Model:** A GGUF checkpoint of [NVIDIA-Nemotron-Labs-Dory2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) (`Q8_0` fits easily on 8 GB VRAM; `Q4_K_M` works well for 4–6 GB cards)

---

## Quick Start

1. Download and extract the latest `.zip` from **[Releases](https://github.com/Opc9/llama-dory2-pascal/releases/latest)**.
2. Open PowerShell in the extracted folder and launch `llama-server.exe`:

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
  --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:last_loop"
```

3. Open `http://127.0.0.1:8080` in your browser for the Web UI, or point any OpenAI-compatible client to `http://127.0.0.1:8080/v1` (model: `dory2`).

> **Important:** Always use `-ngl 999` (not `-ngl 99`). Dory 2.0 counts layers across every recurrent loop, so `-ngl 99` can accidentally leave layers on the CPU at higher loop counts.

---

## Tuning Guide: Loops & Reasoning Budget

Dory 2.0 has two independent knobs that control how hard it thinks: **recurrent loops (`dory2.num_loops`)** and **written thinking tokens (`--reasoning-budget`)**. Out of the box (unbounded thinking), Dory 2.0 frequently falls into repetitive *"Wait..."* / *"Let me double-check..."* verification spirals that burn 6k–8k+ tokens on a single prompt.

### 1. Match `num_loops` to the Task
- **`num_loops=1` (~29.6 tok/s):** Best for fast chat, quick Q&A, MCQs, and straightforward prompts.
- **`num_loops=2` (~20.7 tok/s):** **Clearly improves math accuracy** on harder multi-step calculations (e.g., multi-window energy accounting and strict JSON math where `num_loops=1` drops terms).
- **`num_loops=3` (~15.6 tok/s):** Noticeably slower decode with minimal extra gain over 2 loops in local testing.

### 2. Adjust `--reasoning-budget` to Fit the Task
- **Short / quick work:** Use a **lower budget** (`--reasoning-budget 512`) or turn thinking off (`--reasoning off` with `temp=0.3` on 1 loop) for snappy responses.
- **Harder math / multi-step logic:** Pair **`num_loops=2`** with **`--reasoning-budget 1024`** (or slightly higher if a prompt needs longer derivation). In testing, capping 2-loop thinking at `1024` kept 100% accuracy on a 3-window solar accounting JSON test while cutting total time from **5m 44s (7,092 tokens)** down to **~49–54s (1,100 tokens)**.
- **Avoid unbounded thinking:** Leaving `--reasoning-budget` uncapped regularly triggers 7k+ token self-verification loops without improving the final answer.

### 3. KV Cache Mode (`last_loop`)
- `dory2.recurrent_kv_cache_mode=str:last_loop` keeps KV cache VRAM at the 1-loop footprint regardless of loop count—ideal for 8 GB Pascal cards.
- For **very long documents** where maximum recall matters and you have VRAM to spare, you can omit `last_loop` to avoid a slight long-context accuracy trade-off.

---

## Tested Profiles (GTX 1070 8 GB / `Q8_0`)

| Profile / Use Case | `num_loops` | Reasoning Setting | Temp | Throughput | Observed Behavior & Benchmark Notes |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Hard Math & JSON (Recommended)** | `2` | `--reasoning-budget 1024` | `1.0` | **~20.7 tok/s** | **Exact pass** on 3-window solar accounting JSON (`1,100` tok, `~49–54s`). Captures the 2nd-loop math accuracy boost without runaway loops. |
| **Fast General / Everyday** | `1` | `--reasoning-budget 1024` | `1.0` | **~29.6 tok/s** | Clean passes on 5/5 MCQs (`1,045` tok, `35.2s`), Wolf/Goat/Cabbage (`1,242` tok, `42.0s`), and simpler JSON math. Best speed-to-quality ratio for general use. |
| **Quick / Direct / MCQs** | `1` | `--reasoning off` | `0.3` | **~29.0–29.8 tok/s** | 6/6 consistent on MCQs (`656 ms`) and fast direct answers. Low temp eliminates single-pass sampling flips. |
| **Tight Budget 2-Loop** | `2` | `--reasoning-budget 512` | `1.0` | **~20.6 tok/s** | Good for shorter structured tasks (`~47–51s`); raise to `1024` if complex math gets cut off before the final answer. |
| **2-Loop Low Temp (Avoid)** | `2` | `--reasoning off` | `0.3` | — | Collapses onto incorrect arithmetic paths on multi-step prompts. Keep `temp=1.0` when using 2 loops. |
| **Unbounded Default (Avoid)** | `2` or `3` | Unlimited | `1.0` | ~15.6–20.4 tok/s | Spirals into *"Wait..."* verification loops (`7,092–7,659` tokens, `5m 44s – 8m 6s`) for the exact same answer as budgeted 2-loop. |

---

## Verified Benchmarks (GTX 1070 8 GB)

### 2-Loop Budgeted Math (`num_loops=2`, `--reasoning-budget 1024`, `16384` ctx)

| Metric | Result |
| :--- | :--- |
| **GPU / Model** | NVIDIA GeForce GTX 1070 8 GB (`sm_61`) / `Dory2.0-4B-Q8_0.gguf` |
| **Prompt Eval** | `557.1 tok/s` (`573 ms`), TTFT `811 ms` |
| **Generation** | **`20.7 tok/s`** (`1,100` tokens in `53.0s`, `53.7s` total) |
| **VRAM Used (8K–16K ctx, `last_loop`)** | ~4.15 GB (leaves plenty of headroom on 8 GB cards) |

### 1-Loop Fast Profile (`num_loops=1`, `--reasoning-budget 1024`, `16384` ctx)

| Metric | Result |
| :--- | :--- |
| **Prompt Eval** | **`658.41 tok/s`** (`290.09 ms` / `191` tokens) |
| **Generation** | **`29.58 tok/s`** (`47.73 s` / `1,413` tokens) |
| **Graphs Reused / Reallocs** | `1406` / `0` (`n_slots=1`, `n_threads=6`) |

## 2-Loop, `16384` ctx

![GTX 1070 8 GB Dory 2.0 Benchmark](benchmark-gtx1070.png)

---

## Build Configuration

Compiled via GitHub Actions (`windows-2022`, MSVC 2022, Ninja, CUDA 12.9.1) with:

- `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61`
- `-DGGML_NATIVE=OFF` (portable across non-AVX-512 CPUs)
- `-DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF` (zero external DLL dependencies beyond CUDA 12)

See [`.github/workflows/build-dory2-sm61.yml`](.github/workflows/build-dory2-sm61.yml) for the full reproducible workflow.
