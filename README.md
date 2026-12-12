<div align="center">

# ArcAngel-Windows-B580

**Native Windows 11 SYCL / Level-Zero Inference Engine for Qwen4-35B-A3B on a Single 12 GB Intel Arc B580**

**100–142 tok/s · 256K Context · 4-bit KV · Zero WSL2 / Docker · Claude Code Ready**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows 11 Native](https://img.shields.io/badge/Platform-Windows%2011%20Native-0078D6.svg)](#quick-start-windows-11)
[![GPU: Intel Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%2012GB%20Xe2-0071C5.svg)](#hardware--test-environment)
[![Paper: Watch Your Norms](https://img.shields.io/badge/arXiv-2612.13386-b31b1b.svg)](https://arxiv.org/abs/2612.13386)

[English](README.md) | [简体中文](README_CN.md)

</div>

---

## Overview

**ArcAngel-Windows-B580** is a native Windows 11 fork of [itstxl/arcangel](https://github.com/itstxl/arcangel) engineered to push **Qwen4-35B-A3B** (35B total / 3B active MoE, 256K context window) to maximum real-world coding throughput on a single **$250 12 GB Intel Arc B580** (`Xe2 Battlemage`, `bmg_g21`) — without WSL2, Docker, or Linux VMs.

Starting from `47 tok/s` plain greedy decode on Windows 11, combining **native SYCL AOT compilation**, **DXGI LUID hot-expert VRAM auto-sizing**, **hybrid GPU + AVX2 CPU MoE**, **native MTP-3 + Copy Drafting**, and **Watch Your Norms (`arXiv:2612.13386` / SGLang PR `#57197`) test-time expert reduction**, we achieve:

- **91.6 – 127.0 tok/s** in **100% lossless `top-8`** mode (`0.000` KL divergence)
- **100.2 – 142.3 tok/s** in **`top-6` Watch Your Norms (`token_alpha`)** mode (**+14% to +17% faster**, only `+0.053` PPL delta, 8.5× less degradation than naive `top-6`)
- **Full 256K context** with 4-bit KV cache, **65 / 256 resident GPU hot-expert slots (5.19 GiB)**, and **16+ GiB free host RAM** on a 48 GB system via 64-bit Windows working-set reclamation
- **Drop-in Anthropic `/v1/messages` + OpenAI `/v1/chat/completions` server** verified end-to-end with **Claude Code** at 20.7K-token agentic tool-use context

---

## "Are We Sacrificing Intelligence?" — Measured Data, Not Vibes

A common and fair question when pushing a 35B MoE past 100 tok/s on a 12 GB consumer GPU is **whether speed tricks silently degrade intelligence**. We separate **100% lossless** optimizations from **calibrated expert reduction**, and publish exact measurements for both.

### 1. Lossless vs. Watch Your Norms (`arXiv:2612.13386`) Quality Evaluation

In standard top-$k$ expert reduction, dropping from $k_{\text{train}} = 8$ to $r < 8$ experts and naively renormalizing the kept weights to sum to $1$ inflates the residual norm added by every MoE layer. Following **Watch Your Norms** ([arXiv:2612.13386](https://arxiv.org/abs/2612.13386), Eq. 4) and [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197), we apply per-token `token_alpha` calibration — equivalently keeping the **original top-8 softmax sum as the denominator** so each kept expert preserves its exact trained coefficient:

$$w_i^{\text{calibrated}} = \frac{p_i}{\sum_{j \in \text{top-}8} p_j}, \quad i \in \text{top-}r$$

Measured teacher-forced across full vocabulary (`248,320` logits) on mixed Chinese technical prose + Python `asyncio` code (`UD-Q4_K_XL`, 238 tokens, reproducible via [`bench/bench_watch_your_norms.py`](bench/bench_watch_your_norms.py)):

| Active Experts | Normalization | Perplexity (PPL ↓) | Δ PPL vs `top-8` | KL Divergence (↓) | Top-1 Exact Match (↑) | Practical Verdict |
|---|---|---:|---:|---:|---:|---|
| **`top-8`** | Baseline (Lossless) | **3.983** | `0.000` | `0.0000` | `100.0%` | 100% lossless (`91–127 tok/s`) |
| `top-7` | **Watch Your Norms (`c=1`)** | **3.970** | **-0.013** | `0.0550` | `93.7%` | Slightly sharper PPL |
| `top-7` | Naive renorm (`c=0`) | 4.083 | `+0.100` | `0.0766` | `93.2%` | — |
| **`top-6`** | **Watch Your Norms (`c=1`)** | **4.036** | **+0.053 (+1.3%)** | **`0.0737`** | **`90.8%`** | **Recommended sweet spot (`100–142 tok/s`)** |
| `top-6` | Naive renorm (`c=0`) | 4.432 | `+0.450` (**8.5× worse**) | `0.1527` | `90.8%` | Noticeable norm overshoot |
| `top-5` | **Watch Your Norms (`c=1`)** | 4.116 | `+0.134` | `0.1273` | `90.8%` | Clean code, mild drift |
| `top-5` | Naive renorm (`c=0`) | 4.726 | `+0.743` (**5.5× worse**) | `0.2082` | `87.9%` | Severe degradation |
| `top-4` | **Watch Your Norms (`c=1`)** | 4.303 | `+0.321` | `0.1540` | `88.3%` | Minor instruction-format drift |
| `top-4` | Naive renorm (`c=0`) | 4.875 | `+0.892` | `0.4198` | `82.5%` | Broken quality |

> **Switching back to 100% lossless `top-8` takes one line** (`"moe_topk": 8` in `windows/config.json` or `Q4_TOPK=8`) — zero recompilation required.

---

## Benchmarks (Intel Arc B580 12 GB, Native Windows 11)

### Hardware & Test Environment

| Component | Specification |
|---|---|
| **OS** | Windows 11 Pro 64-bit (Native execution, no WSL2 / Docker) |
| **GPU** | Intel Arc B580 (Xe2 Battlemage `bmg_g21`, 12 GB / 11.60 GiB GDDR6, driver `32.0.101.9175`) |
| **CPU** | Intel Core Ultra 7 265K (20 cores, 10 AVX2 MoE worker threads) |
| **RAM** | 48 GB DDR5 (47.38 GiB usable; **16.63 GiB free** after model load + working-set trim) |
| **Compiler** | Intel oneAPI DPC++ `icx 2026.2.1` + `ocloc 2026.2.1` + `oneMKL SYCL BLAS` + Visual Studio MSVC |
| **Model** | `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 256K context, 4-bit KV, 65 / 256 GPU hot-expert slots) |

### 1. Live HTTP Server Speeds (`http://127.0.0.1:8082`)

| Workload | Plain Greedy (`top-8`) | Lossless `top-8` + `MTP-3` + Copy | **`top-6` WYN + `MTP-3` + Copy** | Gain vs Lossless `top-8` |
|---|---:|---:|---:|---:|
| **Cold new code generation** | 47.0 tok/s | 91.60 tok/s | **100.20 tok/s** | **+9.4%** |
| **Warm code generation (700 tok)** | — | 110.07 tok/s | **128.69 tok/s** | **+16.9%** |
| **File refactor / rewrite (Copy + MTP)** | — | 127.03 tok/s | **142.29 tok/s** (`95.0%` acc) | **+12.0%** |
| **Claude Code 20.7K `Read` tool call** | — | Pass | **Pass on 1st try** (`93.7%` MTP acc) | Verified |

### 2. Controlled 3-Prompt Multi-Language Coding Sweep (`MTP k=3`, 320 tok × 3 prompts)

Prompts: Python `asyncio` HTTP/1.1 pool, C++20 lock-free SPSC ring buffer, TypeScript JSON schema validator (warm cache, identical prompt sequence):

| Setting | 3-Prompt Avg | Speedup | Avg `AL` | MTP Acc% | `draft` ms | `verify` ms |
|---|---:|---:|---:|---:|---:|---:|
| `top-8` baseline (lossless) | 88.17 tok/s | `+0.0%` | 2.89 | 63.2% | 3.98 ms | 28.82 ms |
| `top-7` WYN | 90.64 tok/s | `+2.8%` | 2.93 | 64.4% | 3.97 ms | 28.25 ms |
| **`top-6` WYN** | **100.32 tok/s** | **`+13.8%`** | **3.00** | **66.8%** | **3.81 ms** | **26.19 ms** |
| `top-5` WYN | 99.23 tok/s | `+12.5%` | 2.90 | 63.5% | 3.82 ms | 25.34 ms |
| `top-4` WYN | 103.26 tok/s | `+17.1%` | 2.92 | 63.9% | 3.75 ms | 24.63 ms |

Why does `top-6` WYN gain **+13.8%** while even *raising* MTP acceptance (`63.2% → 66.8%`)? Dropping the 2 lowest-weight tail experts per token cuts MoE compute by 25% **and** stops rare tail experts from evicting hot experts out of the 65-slot B580 VRAM cache — dropping `verify` time from `28.82 ms → 26.19 ms`.

### 3. Honest Ablation: Qwen4 DFlash2 + DMTP + `FT=8` on a 12 GB Card

We also implemented native SYCL support for **Qwen4 DFlash2** (`incoai/Qwen4-35B-A3B-DFlash2`, including a custom planar `Q6_KP` DP4A LM-head kernel sharing the target's output head with 0 extra VRAM, verified `attn_in_next` Hyper-Connection taps at layers `[20, 24, 28, 32, 36]`, **DMTP** cascading native MTP-1 into in-distribution DFlash2, and **`FT=8`** 8-token fused verification).

On a **12 GB B580** (54 hot-expert slots after DFlash2's 274 MiB VRAM footprint, same 3 coding prompts):

| Method | Width (`k`) | Avg tok/s | Avg `AL` | Acc% | `draft` ms | `verify` ms |
|---|---:|---:|---:|---:|---:|---:|
| Native `MTP` (`top-8`, 62 slots) | `k=3` (`T=4`) | **87.22** | 2.83 | 61–66% | **3.93** | 28.34 |
| **`DMTP-e0` (MTP-1 + DFlash2)** | `k=3` (`T=4`) | **88.07** | **2.99** | **66.4%** | 5.81 | **27.89** |
| `DFlash2` (pure block-diffusion) | `k=3` (`T=4`) | 81.62 | 2.78 | 59.1% | 4.39 | 29.44 |
| `DMTP-e0` (`FT=8`) | `k=5` (`T=6`) | 74.62 | 3.60 | 52.1% | 6.72 | 41.17 |
| `MTP` (`FT=8`) | `k=5` (`T=6`) | 70.73 | 3.52 | 50.8% | 6.79 | 43.01 |
| `MTP` (`FT=8`) | `k=7` (`T=8`) | 68.11 | 4.02 | 43.8% | 9.21 | 49.64 |
| `DFlash2` (`FT=8`) | `k=7` (`T=8`) | 57.35 | 3.24 | 32.0% | 5.09 | 51.33 |

**Takeaway:** On a 12 GB card where ~75% of MoE experts run on CPU AVX2, widening verification from `T=4` to `T=6/8` dramatically increases distinct missed experts per layer (`verify` climbs from `28 ms → 41–51 ms`), erasing the benefit of longer `AL`. While `DMTP-e0` beats pure `DFlash2` by **+8%** (`88.07` vs `81.62 tok/s`), on 12 GB VRAM **`top-6` Watch Your Norms + native `MTP-3`** (`100–142 tok/s`) is clearly faster with zero extra VRAM cost. All DFlash2 / DMTP / `FT=8` code remains cleanly in-tree for 24 GB+ cards (e.g. Arc Pro B60 / dual-GPU) where all experts fit in VRAM.

---

## Key Technical Additions Over Upstream ArcAngel

1. **100% Native Windows 11 SYCL / Level-Zero Port**
   - DXGI LUID-matched dedicated VRAM query (`IDXGIAdapter3::QueryVideoMemoryInfo`) in [`src/device.cpp`](src/device.cpp) so auto cache-slot sizing works accurately on WDDM (upstream Linux relies on `ext_intel_free_memory`).
   - Windows `CreateFileMapping` / `MapViewOfFile` GGUF & safetensors memory mapping, MSVC/DPC++ header compatibility, and **16-way parallel `ocloc` AOT linking** (`-fsycl-device-code-split=per_kernel -fsycl-max-parallel-link-jobs=16` with `-DINK_QWEN4_ONLY=ON`) cutting full `bmg_g21` AOT builds from 12+ min down to **~55 seconds**.
   - **64-bit Windows RAM Reclamation**: Calls `psapi.EmptyWorkingSet(GetCurrentProcess())` with explicit `c_void_p` signature after GGUF weights finish loading into VRAM / pinned USM buffers, immediately freeing **~15.7 GiB** of stale file-mapping working set on Windows.
2. **Watch Your Norms (`arXiv:2612.13386`) Across Both Decode & Prefill**
   - Implemented in [`src/qwen4.cpp`](src/qwen4.cpp) (`topk_body`, `moe_b`, `route_small`): computes the original `top-8` softmax sum as denominator (`Q4_TOPK_CALIB=1`) while keeping only `top-r` (`Q4_TOPK=6`) experts.
   - Dropped tail experts are never scheduled to GPU/CPU workers, never evict hot cache slots, and are compactly skipped during batched Prefill XMX GEMMs.
3. **Qwen4 DFlash2 + DMTP Support**
   - Generalized [`src/dflash2.h`](src/dflash2.h) / [`src/dflash2.cpp`](src/dflash2.cpp) (`Dflash2Target`, dynamic `target_layer_ids`, `GQA ratio=8`, `D=2048` under `INK_QWEN4_ONLY`, `final_logit_softcapping: null`).
   - Added planar `Q6_KP (2014)` DP4A kernel to [`src/draft_kernels.h`](src/draft_kernels.h) and `draft_dmtp` (MTP-1 + DFlash2 selector conditioning).
   - Fixed `CPUJ_MAX = FT * NUF` and `CpuMoe::run()` (`T <= 8` chunked AVX2 dispatch) in [`src/qwen4_cpu.cpp`](src/qwen4_cpu.cpp).
4. **Windows Serving Layer & Zero-Console Launcher**
   - [`windows/arcangel_win_server.py`](windows/arcangel_win_server.py): Anthropic `/v1/messages` + `/v1/messages/count_tokens` + OpenAI `/v1/chat/completions` + built-in status & chat Web UI.
   - [`windows/ArcAngelDesktop.cs`](windows/ArcAngelDesktop.cs): Optional C# WinExe launcher for background start/stop/open with zero black console window.

---

## Quick Start (Windows 11)

### 1. Prerequisites
- **Windows 11 64-bit** with current Intel Arc drivers (Level-Zero / OpenCL)
- **Visual Studio 2022 or 2026** (*Desktop development with C++*, CMake, Ninja)
- **Isolated Conda oneAPI DPC++ + Python environment**:
  ```powershell
  conda create -p C:\arcangel-env -y python=3.12
  conda install -p C:\arcangel-env -y -c https://software.repos.intel.com/python/conda/ `
      dpcpp_win-64 ocloc mkl-devel-dpcpp onemkl-sycl-blas
  C:\arcangel-env\python.exe -m pip install jinja2 numpy tokenizers
  ```

### 2. Build `inkling.dll` (~55 seconds on B580 / 20-core CPU)
```powershell
git clone https://github.com/Dead0Fire/ArcAngel-Windows-B580.git
cd ArcAngel-Windows-B580
.\windows\build_win.ps1 -EnvDir C:\arcangel-env -AotTarget bmg_g21
```
> Use `-AotTarget bmg_g31` for Arc Pro B70, or `-FullBuild` to include Inkling 2 Mini kernels as well.

### 3. Configure & Run Server
Copy `windows\config.example.json` to `windows\config.json`, fill in your `python_exe` and `model` path (`Qwen4-35B-A3B` 2-shard GGUF), and run:
```powershell
.\windows\Start-ArcAngel.ps1
```
- **Web UI**: `http://127.0.0.1:8082/`
- **Anthropic API**: `http://127.0.0.1:8082/v1/messages`
- **OpenAI API**: `http://127.0.0.1:8082/v1/chat/completions`
- **Live Stats**: `http://127.0.0.1:8082/stats`

### 4. Connect Claude Code
```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8082"
$env:ANTHROPIC_AUTH_TOKEN = "arcangel-local"
$env:ANTHROPIC_MODEL = "qwen4-35b-a3b"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
claude
```

---

## Key Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `Q4_TOPK` | `8` (`6` in `config.example.json`) | Active routed experts per token (`1..8`). Set `8` for 100% lossless, `6` for the Watch Your Norms speed sweet spot. |
| `Q4_TOPK_CALIB` | `1` | `1` = Watch Your Norms (`token_alpha`, original top-8 denominator); `0` = naive top-$r$ renormalization. |
| `ARCANGEL_MTP_K` | `1` (`3` in `config.example.json`) | Native Qwen4 MTP draft length (`3` recommended for `FT=4`). |
| `Q4_KV` | `4` | KV cache precision (`4`, `8`, or `16`). `4` enables full 256K context on 12 GB B580. |
| `Q4_CPU_THREADS` | auto | AVX2 CPU worker threads for cache-missed MoE experts (`10` recommended on Core Ultra 7 265K). |
| `Q4_CACHE_SLOTS` | `0` (auto) | GPU hot-expert slots per layer (`0` = auto-size via DXGI free VRAM). |
| `Q4_MARGIN_MB` | `320` | VRAM safety margin in MiB (increase to `840` when loading DFlash2 alongside Qwen4). |
| `Q4_DF_TAP_MODE` | `0` | DFlash2 Hyper-Connection tap convention (`0` = `attn_in_next`, verified best). |
| `Q4_DMTP_EMBED` | `1` | `0` = keep `<|MASK|>` in DFlash2 trunk and condition selector on `mtp1` (in-distribution, +17.8% higher acceptance). |

---

## Reproducing the Benchmarks
```powershell
C:\arcangel-env\python.exe bench\bench_watch_your_norms.py `
  --model C:\path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
  --lib build\inkling.dll
```

---

## Acknowledgements & License
- Upstream engine: **[itstxl/arcangel](https://github.com/itstxl/arcangel)** (MIT License)
- Norm-calibrated expert reduction: **Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs** ([arXiv:2612.13386](https://arxiv.org/abs/2612.13386)) & [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197)
- Block-diffusion draft model weights: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
- Licensed under the **MIT License** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
