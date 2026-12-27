# llama-dory2-pascal

Automated **Windows x64 CUDA 12.9** builds of [`shan18/llama.cpp`](https://github.com/shan18/llama.cpp) (`nemotron-academia` branch, commit `c7a2009584dce855eb7dece379010e89f1ceb521`) compiled specifically for **NVIDIA Pascal (`sm_61`)** GPUs—e.g., GTX 1050 / 1050 Ti / 1060 / 1070 / 1070 Ti / 1080 / 1080 Ti / Titan Xp.

Exists to bridge the gap while upstream `dory2` support (`ggml-org/llama.cpp#32766`) is pending merge, so Pascal owners don't have to install Visual Studio Build Tools locally.

## Requirements
* **OS:** Windows 10/11 (x64)
* **GPU:** NVIDIA Pascal (`sm_61`) or newer with a compatible CUDA 12 driver
* **CUDA Runtime DLLs:** Install CUDA Toolkit 12.x locally (or place `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll` on your `PATH` / next to `llama-server.exe`)

## Quick Start (Nemotron-Labs Dory 2.0 4B)
Download the artifact zip from the latest green **Actions** run (or **Releases**), extract it, add your CUDA 12 `bin` folder to `PATH`, and run:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;$env:PATH"

.\llama-server.exe `
  -m "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q8_0.gguf" `
  --alias dory2 `
  --host 127.0.0.1 --port 8080 `
  -ngl 99 -c 8192 `
  --override-kv dory2.num_loops=int:2 `
  --override-kv dory2.recurrent_kv_cache_mode=str:last_loop
