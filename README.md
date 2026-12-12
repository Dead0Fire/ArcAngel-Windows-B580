# ArcAngel-Windows-B580

Native Windows 11 port of [itstxl/arcangel](https://github.com/itstxl/arcangel) for running **Qwen4-35B-A3B** (`UD-Q4_K_XL`, 256K context, 4-bit KV) on a single 12 GB Intel Arc B580 over Level-Zero / SYCL, with no WSL2 or Docker.

[English](README.md) | [简体中文](README_CN.md)

## What changed from upstream

Upstream ArcAngel targets Linux (`ext_intel_free_memory`, `mmap`, `libinkling.so`). This fork makes it build and run natively on Windows 11 and adds two MoE inference experiments:

1. **Native Windows 11 SYCL port**
   - `src/device.cpp`: uses DXGI (`IDXGIAdapter3::QueryVideoMemoryInfo`) matched by device LUID so hot-expert cache auto-sizing works on WDDM.
   - `src/gguf_file.cpp`, `src/dflash2.cpp`: Windows `CreateFileMapping` / `MapViewOfFile` support.
   - `CMakeLists.txt`, `windows/build_win.ps1`: `-DINK_QWEN4_ONLY=ON` with `-fsycl-device-code-split=per_kernel` and `-fsycl-max-parallel-link-jobs=16` compiles an AOT `bmg_g21` `inkling.dll` in ~55 seconds.
   - `windows/arcangel_win_server.py`: Anthropic `/v1/messages` + OpenAI `/v1/chat/completions` server (tested with Claude Code), plus a 64-bit `EmptyWorkingSet` call after model load to drop ~15.7 GB of stale GGUF file-mapping working set on Windows.
   - `windows/ArcAngelDesktop.cs`: small C# WinExe wrapper to start/stop/open the server without a console window.

2. **Test-time expert reduction with Watch Your Norms (`arXiv:2612.13386`)**
   - Implemented in `src/qwen4.cpp` across both decode (`topk_body`) and batched prefill (`moe_b`, `route_small`).
   - Instead of renormalizing the kept `top-r` router weights to sum to 1 (which inflates the residual norm), `Q4_TOPK_CALIB=1` keeps the original `top-8` softmax sum as the denominator (`token_alpha` calibration from [arXiv:2612.13386](https://arxiv.org/abs/2612.13386) / [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197)).
   - Dropped tail experts are skipped on both GPU and CPU and do not evict hot experts from the VRAM cache.
   - Controlled at runtime via `Q4_TOPK` (`1..8`) and `Q4_TOPK_CALIB` (`1` or `0`), no rebuild needed.

3. **Qwen4 DFlash2 + DMTP (`src/dflash2.cpp`, `src/draft_kernels.h`, `src/qwen4_cpu.cpp`)**
   - Generalized ArcAngel's DFlash2 drafter to Qwen4 (`D=2048`, 5 target taps `[19, 23, 27, 31, 35]`, GQA ratio 8, planar `Q6_KP` DP4A LM head sharing the target's output weights).
   - Verified `attn_in_next` (`f_mixed_` / `b_mixed_` entering layers `[20, 24, 28, 32, 36]`) as the matching Hyper-Connection tap.
   - Added DMTP (`ink_dmtp_draft`: native MTP-1 + DFlash2 selector conditioning) and fixed `CPUJ_MAX` / `CpuMoe::run()` for `FT=8`.
   - Left off by default on 12 GB cards (see numbers below); kept in-tree for 24 GB+ setups where experts fit in VRAM.

## Numbers on Arc B580 (12 GB)

Machine: Windows 11 Pro, Intel Arc B580 (12 GB GDDR6, driver `32.0.101.9175`), Core Ultra 7 265K (`Q4_CPU_THREADS=10`), 48 GB DDR5. Model: `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 256K context, 4-bit KV, 65 / 256 GPU hot-expert slots, 16.6 GB free host RAM after load).

### Server throughput (`http://127.0.0.1:8082`, `temperature=0`, `MTP k=3` + copy drafting)

| Case | Greedy (`top-8`) | Lossless `top-8` | `top-6` WYN (`calib=1`) |
|---|---:|---:|---:|
| Cold new code (420 tok) | 47.0 tok/s | 91.6 tok/s | 100.2 tok/s |
| Warm code (700 tok) | - | 110.1 tok/s | 128.7 tok/s |
| File rewrite (329 tok, copy + MTP) | - | 127.0 tok/s | 142.3 tok/s |
| Claude Code 20.7K `Read` tool call | - | pass | pass (93.7% MTP acc) |

### Quality vs. speed: Watch Your Norms vs. naive `top-k`

Quality measured teacher-forced over 238 tokens of mixed Chinese prose and Python `asyncio` code (full 248,320-vocab logits, `bench/bench_watch_your_norms.py`). Speed is the 3-prompt mean (Python HTTP pool, C++20 SPSC ring buffer, TypeScript schema validator; 320 tokens each, `MTP k=3`, warm cache).

| Setting | PPL | Δ PPL | KL vs `top-8` | Top-1 match | 3-prompt avg | Avg AL | `draft` | `verify` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `top-8` baseline | 3.983 | 0.000 | 0.0000 | 100.0% | 88.2 tok/s | 2.89 | 3.98 ms | 28.82 ms |
| `top-7` WYN (`calib=1`) | 3.970 | -0.013 | 0.0550 | 93.7% | 90.6 tok/s | 2.93 | 3.97 ms | 28.25 ms |
| `top-7` naive (`calib=0`) | 4.083 | +0.100 | 0.0766 | 93.2% | - | - | - | - |
| `top-6` WYN (`calib=1`) | 4.036 | +0.053 | 0.0737 | 90.8% | 100.3 tok/s | 3.00 | 3.81 ms | 26.19 ms |
| `top-6` naive (`calib=0`) | 4.432 | +0.450 | 0.1527 | 90.8% | - | - | - | - |
| `top-5` WYN (`calib=1`) | 4.116 | +0.134 | 0.1273 | 90.8% | 99.2 tok/s | 2.90 | 3.82 ms | 25.34 ms |
| `top-5` naive (`calib=0`) | 4.726 | +0.743 | 0.2082 | 87.9% | - | - | - | - |
| `top-4` WYN (`calib=1`) | 4.303 | +0.321 | 0.1540 | 88.3% | 103.3 tok/s | 2.92 | 3.75 ms | 24.63 ms |
| `top-4` naive (`calib=0`) | 4.875 | +0.892 | 0.4198 | 82.5% | - | - | - | - |

`top-6` with `calib=1` gives +13.8% speed on the 3-prompt suite with +0.053 PPL (+1.3%) and clean output. At `top-4`, formatting occasionally drifts (for example, emitting a text thinking list even after `</think>`). Setting `Q4_TOPK=8` restores exact `top-8` output.

### Why DFlash2 / DMTP (`FT=8`) is not enabled by default on 12 GB

Same 3 coding prompts, `incoai/Qwen4-35B-A3B-DFlash2` in Q4 (~274 MB VRAM, reducing hot-expert cache from 62 to 54 slots):

| Method | Draft width | 3-prompt avg | Avg AL | Acc% | `draft` | `verify` |
|---|---:|---:|---:|---:|---:|---:|
| Native `MTP` (`top-8`, 62 slots) | `k=3` (`T=4`) | 87.2 tok/s | 2.83 | 61–66% | 3.93 ms | 28.34 ms |
| `DMTP-e0` (MTP-1 + DFlash2) | `k=3` (`T=4`) | 88.1 tok/s | 2.99 | 66.4% | 5.81 ms | 27.89 ms |
| `DFlash2` | `k=3` (`T=4`) | 81.6 tok/s | 2.78 | 59.1% | 4.39 ms | 29.44 ms |
| `DMTP-e0` (`FT=8`) | `k=5` (`T=6`) | 74.6 tok/s | 3.60 | 52.1% | 6.72 ms | 41.17 ms |
| `MTP` (`FT=8`) | `k=5` (`T=6`) | 70.7 tok/s | 3.52 | 50.8% | 6.79 ms | 43.01 ms |
| `MTP` (`FT=8`) | `k=7` (`T=8`) | 68.1 tok/s | 4.02 | 43.8% | 9.21 ms | 49.64 ms |
| `DFlash2` (`FT=8`) | `k=7` (`T=8`) | 57.4 tok/s | 3.24 | 32.0% | 5.09 ms | 51.33 ms |

On a 12 GB card, ~75% of experts live in host RAM and run on CPU AVX2. Checking 6 or 8 tokens at once pulls in too many distinct missed experts per layer (`verify` rises from 28 ms to 41–51 ms), outweighing the longer `AL`. On 24 GB+ cards where experts stay in VRAM, `FT=8` + DFlash2/DMTP should behave differently.

## Build & Run (Windows 11)

Requirements: Windows 11 x64, Visual Studio 2022 or 2026 (C++ workload + CMake + Ninja), Intel Arc driver, and a conda env with Intel DPC++ / oneMKL:

```powershell
conda create -p C:\arcangel-env -y python=3.12
conda install -p C:\arcangel-env -y -c https://software.repos.intel.com/python/conda/ `
    dpcpp_win-64 ocloc mkl-devel-dpcpp onemkl-sycl-blas
C:\arcangel-env\python.exe -m pip install jinja2 numpy tokenizers
```

Build `build\inkling.dll` (AOT `bmg_g21`, Qwen4-only by default):

```powershell
git clone https://github.com/Dead0Fire/ArcAngel-Windows-B580.git
cd ArcAngel-Windows-B580
.\windows\build_win.ps1 -EnvDir C:\arcangel-env -AotTarget bmg_g21
```

Copy `windows\config.example.json` to `windows\config.json`, point `python_exe` and `model` to your local paths, then start the server:

```powershell
.\windows\Start-ArcAngel.ps1
```

Endpoints:
- Web UI: `http://127.0.0.1:8082/`
- Anthropic API: `http://127.0.0.1:8082/v1/messages`
- OpenAI API: `http://127.0.0.1:8082/v1/chat/completions`
- Stats: `http://127.0.0.1:8082/stats`

Using with Claude Code:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8082"
$env:ANTHROPIC_AUTH_TOKEN = "arcangel-local"
$env:ANTHROPIC_MODEL = "qwen4-35b-a3b"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
claude
```

## Runtime knobs

| Env var | Default | Notes |
|---|---|---|
| `Q4_TOPK` | `8` (`6` in `config.example.json`) | Active routed experts per token (`1..8`). Set `8` for lossless. |
| `Q4_TOPK_CALIB` | `1` | `1`: keep original top-8 sum as denominator (`arXiv:2612.13386`); `0`: naive top-r renorm. |
| `ARCANGEL_MTP_K` | `1` (`3` in `config.example.json`) | Native MTP draft count per check. |
| `Q4_KV` | `4` | KV cache bits (`4`, `8`, `16`). |
| `Q4_CPU_THREADS` | auto | AVX2 CPU worker threads for uncached experts. |
| `Q4_CACHE_SLOTS` | `0` | GPU hot-expert slots per layer (`0` = auto via DXGI free VRAM). |
| `Q4_MARGIN_MB` | `320` | VRAM headroom in MiB (use `840` if also loading DFlash2). |
| `Q4_DF_TAP_MODE` | `0` | DFlash2 Hyper-Connection tap (`0` = `attn_in_next`). |
| `Q4_DMTP_EMBED` | `1` | `0`: keep mask token in DFlash2 trunk and condition selector on `mtp1`. |

To reproduce the quality and speed table:

```powershell
C:\arcangel-env\python.exe bench\bench_watch_your_norms.py `
  --model C:\path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
  --lib build\inkling.dll
```

## Credits & License

- Based on [itstxl/arcangel](https://github.com/itstxl/arcangel) (MIT).
- Expert reduction norm calibration: [Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs](https://arxiv.org/abs/2612.13386) and [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197).
- DFlash2 Qwen4 draft weights tested: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2).
- MIT License — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
