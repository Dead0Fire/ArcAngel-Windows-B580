# ArcAngel-Windows-B580

Native Windows 11 SYCL / Level-Zero port of [itstxl/arcangel](https://github.com/itstxl/arcangel) for running **Qwen4-35B-A3B** (`UD-Q4_K_XL`, up to **512K context via tiered hybrid `HOST_KV`**, 4-bit KV) on a single 12 GB Intel Arc B580 without WSL2 or Docker.

[English](README.md) | [简体中文](README_CN.md)

## Benchmarks (Arc B580 12 GB, Windows 11, Core Ultra 7 265K, 48 GB RAM)

All runs: `Qwen4-35B-A3B UD-Q4_K_XL`, 256K ctx, 4-bit KV, 65/256 GPU hot-expert slots, `Q4_CPU_THREADS=10`, `MTP k=3` + copy drafting.

| Mode | Cold code | Warm code | File rewrite | PPL (Δ vs `top-8`) | KL |
|---|---:|---:|---:|---:|---:|
| Greedy (`top-8`, no spec) | 47.0 tok/s | - | - | 3.983 (0.000) | 0.0000 |
| Lossless `top-8` + MTP-3 | 91.6 tok/s | 110.1 tok/s | 127.0 tok/s | 3.983 (0.000) | 0.0000 |
| **`top-6` Watch Your Norms (`calib=1`)** | **100.2 tok/s** | **128.7 tok/s** | **142.3 tok/s** | **4.036 (+0.053)** | **0.0737** |
| `top-6` naive renorm (`calib=0`) | - | - | - | 4.432 (+0.450) | 0.1527 |
| `top-4` Watch Your Norms (`calib=1`) | - | - | - | 4.303 (+0.321) | 0.1540 |

- Verified end-to-end with Claude Code on a 20.7K-token `Read` tool call (93.7% MTP acceptance).
- `Q4_TOPK=6` with `Q4_TOPK_CALIB=1` implements *Watch Your Norms* ([arXiv:2612.13386](https://arxiv.org/abs/2612.13386) / [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197)): keeps the original `top-8` softmax sum as denominator instead of renormalizing to 1. Set `Q4_TOPK=8` anytime to switch back to exact `top-8`.
- Also includes experimental Qwen4 **DFlash2 + DMTP + `FT=8`** code (`src/dflash2.cpp`, `src/capi_qwen4.cpp`). On 12 GB VRAM, `T=6/8` slows down due to CPU MoE misses (`57–75 tok/s` vs `87–100+ tok/s` at `T=4`), so it stays off by default.

## Main changes from upstream

- **Windows 11 native build**: DXGI LUID free-VRAM query (`src/device.cpp`), Windows `MapViewOfFile`, 16-job parallel `ocloc` AOT build (`~55s` for `bmg_g21` with `-DINK_QWEN4_ONLY=ON`).
- **Tiered Hybrid `HOST_KV` (512K–1M context + more GPU expert slots)**: with `Q4_HOST_KV=1`, the first 16K KV stays in local VRAM (`Q4_HOST_KV_HOT=16384`, 99 MiB, zero PCIe latency ≤16K) while cold KV grows lazily in **64K (384 MiB) pinned host slabs** (0 GiB pinned at startup so the 11.5 GB N-gram table stays resident, auto-released on `reset()`). Combined with `Q4_KPL_FP16=1` (FP16 pooled indexer keys + oneMKL XMX GEMM) and a 36 MiB VRAM prefill staging buffer with lock-free GPU block compaction, a single 12 GB B580 runs **512K context** with **74–81/256** hot-expert slots (vs 62–63 at 256K VRAM KV): **105.0 tok/s** warm short code (up to **121.0 tok/s**), **876 tok/s** prefill / **91.2 tok/s** sparse decode on 64K needle, and **675 tok/s** prefill / **80.9 tok/s** sparse decode on 128K needle (100% recall).
- **Watch Your Norms routing**: decode (`topk_body`) and batched prefill (`moe_b`, `route_small`) skip dropped tail experts on both GPU and CPU (`src/qwen4.cpp`).
- **Windows server & memory fix**: Anthropic `/v1/messages` + OpenAI `/v1/chat/completions` (`windows/arcangel_win_server.py`), 64-bit `EmptyWorkingSet` trim (~16.6 GB free RAM after load), optional no-console WinExe launcher (`windows/ArcAngelDesktop.cs`).

## Build & Run

Requires Windows 11, Visual Studio 2022/2026 (C++ + CMake + Ninja), Intel Arc driver, and a conda oneAPI env:

```powershell
conda create -p C:\arcangel-env -y python=3.12
conda install -p C:\arcangel-env -y -c https://software.repos.intel.com/python/conda/ `
    dpcpp_win-64 ocloc mkl-devel-dpcpp onemkl-sycl-blas
C:\arcangel-env\python.exe -m pip install jinja2 numpy tokenizers

git clone https://github.com/Dead0Fire/ArcAngel-Windows-B580.git
cd ArcAngel-Windows-B580
.\windows\build_win.ps1 -EnvDir C:\arcangel-env -AotTarget bmg_g21
```

Copy `windows\config.example.json` to `windows\config.json`, set `python_exe` and `model`, then run:

```powershell
.\windows\Start-ArcAngel.ps1
```

Connect Claude Code (`http://127.0.0.1:8082`):

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8082"
$env:ANTHROPIC_AUTH_TOKEN = "arcangel-local"
$env:ANTHROPIC_MODEL = "qwen4-35b-a3b"
claude
```

Key env vars: `Q4_HOST_KV` (`1` for 512K tiered host KV), `Q4_HOST_KV_HOT` (default `16384`), `Q4_KPL_FP16` (auto-on with `Q4_HOST_KV`), `Q4_TOPK` (`6` or `8`), `Q4_TOPK_CALIB` (`1`), `ARCANGEL_MTP_K` (`3`), `Q4_KV` (`4`), `Q4_CPU_THREADS` (`10`).
Reproduce benchmarks: `python bench\bench_watch_your_norms.py --model <gguf> --lib build\inkling.dll` or `python bench\bench_host_kv.py --model <gguf> --n-ctx 524288 --needle-tokens 64000,128000`.

## License

MIT — fork of [itstxl/arcangel](https://github.com/itstxl/arcangel). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
