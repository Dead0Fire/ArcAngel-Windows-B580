# ArcAngel-Windows-B580

基于 [itstxl/arcangel](https://github.com/itstxl/arcangel) 的 Windows 11 原生移植版本，用于在单张 12 GB Intel Arc B580 上直接通过 Level-Zero / SYCL 跑 **Qwen4-35B-A3B**（`UD-Q4_K_XL`、256K 上下文、4-bit KV），不依赖 WSL2 或 Docker。

[English](README.md) | [简体中文](README_CN.md)

## 相对上游改了什么

上游 ArcAngel 只面向 Linux（依赖 `ext_intel_free_memory`、`mmap`、`libinkling.so`）。这个分支主要做了三件事：

1. **Windows 11 原生 SYCL 移植**
   - `src/device.cpp`：改用 DXGI（`IDXGIAdapter3::QueryVideoMemoryInfo`）按设备 LUID 查询可用显存，使热点专家缓存槽位自动规划在 WDDM 下生效。
   - `src/gguf_file.cpp`、`src/dflash2.cpp`：适配 Windows 的 `CreateFileMapping` / `MapViewOfFile`。
   - `CMakeLists.txt`、`windows/build_win.ps1`：新增 `-DINK_QWEN4_ONLY=ON`，配合 `-fsycl-device-code-split=per_kernel` 与 `-fsycl-max-parallel-link-jobs=16`，全量 AOT（`bmg_g21`）编译 `inkling.dll` 约 55 秒。
   - `windows/arcangel_win_server.py`：兼容 Anthropic `/v1/messages`（供 Claude Code 直连）与 OpenAI `/v1/chat/completions`；模型加载后调用 64 位 `EmptyWorkingSet` 释放 Windows 下残留的 ~15.7 GB GGUF 文件映射工作集内存。
   - `windows/ArcAngelDesktop.cs`：可选的 C# WinExe 启停壳，避免桌面启动时弹黑框。

2. **Watch Your Norms（`arXiv:2612.13386`）推理期专家裁剪与范数校准**
   - 在 `src/qwen4.cpp` 的解码（`topk_body`）和预填充（`moe_b`、`route_small`）路径同步实现。
   - 相比把保留的 `top-r` 专家权重直接重新归一化到 1（会放大残差范数），开启 `Q4_TOPK_CALIB=1` 后保留原始 `top-8` 概率总和作分母（对应 [arXiv:2612.13386](https://arxiv.org/abs/2612.13386) 与 [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197) 的 `token_alpha` 校准）。
   - 被裁掉的尾部专家不会提交给 GPU/CPU 计算，也不会挤占显存热点缓存槽位。
   - 通过环境变量 `Q4_TOPK`（`1..8`）与 `Q4_TOPK_CALIB`（`1`/`0`）运行时切换，不用重新编译。

3. **Qwen4 DFlash2 + DMTP 实测支持（`src/dflash2.cpp`、`src/draft_kernels.h`、`src/qwen4_cpu.cpp`）**
   - 把上游只给 Inkling 2 Mini 用的 DFlash2 扩展到了 Qwen4（`D=2048`、5 层 tap `[19, 23, 27, 31, 35]`、GQA 比例 8、新增平面 `Q6_KP` DP4A LM head 零额外显存共享目标模型输出头）。
   - 实测验证 Qwen4 超连接对应的 tap 为进入 `[20, 24, 28, 32, 36]` 层的混合输入 `attn_in_next`（`Q4_DF_TAP_MODE=0`）。
   - 实现了 `ink_dmtp_draft`（原生 MTP-1 级联 DFlash2 选择器），并修掉了 `CPUJ_MAX` 与 `CpuMoe::run()` 对 `FT=8` 的硬编码限制。
   - 12 GB 单卡默认不开启（原因见下方数据），代码保留在仓库里供 24 GB+ 显存（如 B60 / 双卡）使用。

## B580（12 GB）实测数据

测试机：Windows 11 Pro，Intel Arc B580（12 GB GDDR6，驱动 `32.0.101.9175`），Core Ultra 7 265K（`Q4_CPU_THREADS=10`），48 GB DDR5。模型：`Qwen4-35B-A3B`（`UD-Q4_K_XL`，256K 上下文，4-bit KV，65 / 256 显存热点槽位，加载后剩余内存 16.6 GB）。

### 服务端吞吐（`http://127.0.0.1:8082`，`temperature=0`，`MTP k=3` + Copy Drafting）

| 场景 | 普通贪心 (`top-8`) | 无损 `top-8` | `top-6` WYN (`calib=1`) |
|---|---:|---:|---:|
| 冷启动写新代码（420 tok） | 47.0 tok/s | 91.6 tok/s | 100.2 tok/s |
| 热缓存写代码（700 tok） | - | 110.1 tok/s | 128.7 tok/s |
| 改文件 / 重构（329 tok，Copy + MTP） | - | 127.0 tok/s | 142.3 tok/s |
| Claude Code 20.7K `Read` 工具调用 | - | 通过 | 通过（MTP 接受率 93.7%） |

### 精度与速度对照：Watch Your Norms vs 普通 `top-k`

精度部分在中英技术文本 + Python `asyncio` 代码（238 tok，全 248,320 词表 teacher-forced logits，`bench/bench_watch_your_norms.py`）上测得；速度部分为三题代码均值（Python 异步连接池、C++20 无锁 SPSC 队列、TypeScript Schema 校验，各 320 tok，`MTP k=3`，热缓存）。

| 配置 | PPL | Δ PPL | 相对 `top-8` KL | Top-1 一致率 | 三题均值 | 平均 AL | `draft` | `verify` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `top-8` 基线 | 3.983 | 0.000 | 0.0000 | 100.0% | 88.2 tok/s | 2.89 | 3.98 ms | 28.82 ms |
| `top-7` WYN (`calib=1`) | 3.970 | -0.013 | 0.0550 | 93.7% | 90.6 tok/s | 2.93 | 3.97 ms | 28.25 ms |
| `top-7` 普通 (`calib=0`) | 4.083 | +0.100 | 0.0766 | 93.2% | - | - | - | - |
| `top-6` WYN (`calib=1`) | 4.036 | +0.053 | 0.0737 | 90.8% | 100.3 tok/s | 3.00 | 3.81 ms | 26.19 ms |
| `top-6` 普通 (`calib=0`) | 4.432 | +0.450 | 0.1527 | 90.8% | - | - | - | - |
| `top-5` WYN (`calib=1`) | 4.116 | +0.134 | 0.1273 | 90.8% | 99.2 tok/s | 2.90 | 3.82 ms | 25.34 ms |
| `top-5` 普通 (`calib=0`) | 4.726 | +0.743 | 0.2082 | 87.9% | - | - | - | - |
| `top-4` WYN (`calib=1`) | 4.303 | +0.321 | 0.1540 | 88.3% | 103.3 tok/s | 2.92 | 3.75 ms | 24.63 ms |
| `top-4` 普通 (`calib=0`) | 4.875 | +0.892 | 0.4198 | 82.5% | - | - | - | - |

`top-6` + `calib=1` 在三题上提速 13.8%，PPL 仅增加 +0.053（+1.3%），输出格式正常；降到 `top-4` 时偶尔会出现轻微格式漂移（比如跳过 `</think>` 后仍输出一段思考步骤）。想切回完全无损，把 `Q4_TOPK` 改回 `8` 即可。

### 为什么 12 GB 单卡默认没开 DFlash2 / DMTP（`FT=8`）

同样三题代码，加载 `incoai/Qwen4-35B-A3B-DFlash2`（Q4 约占 274 MB 显存，热点专家槽从 62 降到 54）：

| 方案 | 草稿宽度 | 三题均值 | 平均 AL | 接受率 | `draft` | `verify` |
|---|---:|---:|---:|---:|---:|---:|
| 原生 `MTP`（`top-8`，62 槽） | `k=3` (`T=4`) | 87.2 tok/s | 2.83 | 61–66% | 3.93 ms | 28.34 ms |
| `DMTP-e0`（MTP-1 + DFlash2） | `k=3` (`T=4`) | 88.1 tok/s | 2.99 | 66.4% | 5.81 ms | 27.89 ms |
| `DFlash2` | `k=3` (`T=4`) | 81.6 tok/s | 2.78 | 59.1% | 4.39 ms | 29.44 ms |
| `DMTP-e0` (`FT=8`) | `k=5` (`T=6`) | 74.6 tok/s | 3.60 | 52.1% | 6.72 ms | 41.17 ms |
| `MTP` (`FT=8`) | `k=5` (`T=6`) | 70.7 tok/s | 3.52 | 50.8% | 6.79 ms | 43.01 ms |
| `MTP` (`FT=8`) | `k=7` (`T=8`) | 68.1 tok/s | 4.02 | 43.8% | 9.21 ms | 49.64 ms |
| `DFlash2` (`FT=8`) | `k=7` (`T=8`) | 57.4 tok/s | 3.24 | 32.0% | 5.09 ms | 51.33 ms |

在 12 GB 卡上约 75% 的专家在内存里由 CPU AVX2 计算，验证宽度从 `T=4` 扩大到 `T=6/8` 时每层激活的不同缺失专家数大增，`verify` 从 28 ms 涨到 41–51 ms，抵消了 `AL` 的提升。24 GB 以上能把专家全放进显存的卡上，`FT=8` + DFlash2/DMTP 会更有优势。

## 编译与运行（Windows 11）

依赖：Windows 11 x64、Visual Studio 2022 或 2026（含 C++ 桌面开发 / CMake / Ninja）、Intel Arc 驱动，以及独立的 conda oneAPI 环境：

```powershell
conda create -p C:\arcangel-env -y python=3.12
conda install -p C:\arcangel-env -y -c https://software.repos.intel.com/python/conda/ `
    dpcpp_win-64 ocloc mkl-devel-dpcpp onemkl-sycl-blas
C:\arcangel-env\python.exe -m pip install jinja2 numpy tokenizers
```

编译 `build\inkling.dll`（默认 `bmg_g21` AOT + 仅编译 Qwen4 内核）：

```powershell
git clone https://github.com/Dead0Fire/ArcAngel-Windows-B580.git
cd ArcAngel-Windows-B580
.\windows\build_win.ps1 -EnvDir C:\arcangel-env -AotTarget bmg_g21
```

把 `windows\config.example.json` 复制成 `windows\config.json`，改好本机 `python_exe` 和 GGUF 路径后启动：

```powershell
.\windows\Start-ArcAngel.ps1
```

接口地址：
- Web 面板：`http://127.0.0.1:8082/`
- Anthropic API：`http://127.0.0.1:8082/v1/messages`
- OpenAI API：`http://127.0.0.1:8082/v1/chat/completions`
- 运行状态：`http://127.0.0.1:8082/stats`

接入 Claude Code：

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8082"
$env:ANTHROPIC_AUTH_TOKEN = "arcangel-local"
$env:ANTHROPIC_MODEL = "qwen4-35b-a3b"
$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
claude
```

## 常用环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `Q4_TOPK` | `8`（示例配置为 `6`） | 每 token 活跃路由专家数（`1..8`），设 `8` 为无损。 |
| `Q4_TOPK_CALIB` | `1` | `1`：保留原 top-8 分母（`arXiv:2612.13386`）；`0`：普通重新归一化。 |
| `ARCANGEL_MTP_K` | `1`（示例配置为 `3`） | 原生 MTP 每次草稿数。 |
| `Q4_KV` | `4` | KV cache 位数（`4`/`8`/`16`）。 |
| `Q4_CPU_THREADS` | 自动 | 计算缓存缺失专家的 AVX2 CPU 线程数。 |
| `Q4_CACHE_SLOTS` | `0` | 每层显存热点专家槽数（`0` 为按 DXGI 可用显存自动分配）。 |
| `Q4_MARGIN_MB` | `320` | 预留显存余量 MiB（如果同时挂 DFlash2 建议设为 `840`）。 |
| `Q4_DF_TAP_MODE` | `0` | DFlash2 超连接 tap 位置（`0` 为 `attn_in_next`）。 |
| `Q4_DMTP_EMBED` | `1` | `0`：DFlash2 主干保持 mask 输入，仅在选择器处条件化 `mtp1`。 |

复现精度与速度对照表：

```powershell
C:\arcangel-env\python.exe bench\bench_watch_your_norms.py `
  --model C:\path\to\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf `
  --lib build\inkling.dll
```

## 参考与协议

- 上游引擎：[itstxl/arcangel](https://github.com/itstxl/arcangel)（MIT）
- 专家裁剪范数校准：[Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs](https://arxiv.org/abs/2612.13386) 与 [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197)
- 测试用 DFlash2 权重：[`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
- 遵循 MIT 协议，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
