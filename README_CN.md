# ArcAngel-Windows-B580

基于 [itstxl/arcangel](https://github.com/itstxl/arcangel) 的 Windows 11 原生 SYCL / Level-Zero 移植版，在单张 12 GB Intel Arc B580 上直接运行 **Qwen4-35B-A3B**（`UD-Q4_K_XL`、256K 上下文、4-bit KV），无需 WSL2 或 Docker。

[English](README.md) | [简体中文](README_CN.md)

## 实测数据（Arc B580 12 GB / Windows 11 / Ultra 7 265K / 48 GB 内存）

统一配置：`Qwen4-35B-A3B UD-Q4_K_XL`、256K 上下文、4-bit KV、65/256 显存热点专家槽、`Q4_CPU_THREADS=10`、`MTP k=3` + Copy Drafting。

| 模式 | 冷启动代码 | 热缓存代码 | 改文件重写 | PPL（相对 `top-8`） | KL |
|---|---:|---:|---:|---:|---:|
| 普通贪心（`top-8`） | 47.0 tok/s | - | - | 3.983 (0.000) | 0.0000 |
| 无损 `top-8` + MTP-3 | 91.6 tok/s | 110.1 tok/s | 127.0 tok/s | 3.983 (0.000) | 0.0000 |
| **`top-6` Watch Your Norms (`calib=1`)** | **100.2 tok/s** | **128.7 tok/s** | **142.3 tok/s** | **4.036 (+0.053)** | **0.0737** |
| `top-6` 普通归一化 (`calib=0`) | - | - | - | 4.432 (+0.450) | 0.1527 |
| `top-4` Watch Your Norms (`calib=1`) | - | - | - | 4.303 (+0.321) | 0.1540 |

- 已通过 Claude Code 20.7K 长上下文真实 `Read` 工具调用测试（MTP 接受率 93.7%）。
- `Q4_TOPK=6` + `Q4_TOPK_CALIB=1` 实现了 *Watch Your Norms*（[arXiv:2612.13386](https://arxiv.org/abs/2612.13386) / [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197)）：保持原 `top-8` 权重总和作分母，不破坏残差范数；改 `Q4_TOPK=8` 可随时无编译切回完全无损。
- 仓库内也保留了实验性的 Qwen4 **DFlash2 + DMTP + `FT=8`** 支持（`src/dflash2.cpp`、`src/capi_qwen4.cpp`）。在 12 GB 单卡上 `T=6/8` 因 CPU 缺失专家激增反而更慢（`57–75 tok/s`），因此默认关闭。

## 主要改动

- **Windows 11 原生构建**：DXGI LUID 显存查询（`src/device.cpp`）、Windows `MapViewOfFile`、16 路并行 `ocloc` AOT 编译（`-DINK_QWEN4_ONLY=ON`，`bmg_g21` 约 55 秒）。
- **Watch Your Norms 专家裁剪**：解码（`topk_body`）与预填充（`moe_b`、`route_small`）同步跳过尾部专家，减少 GPU/CPU 计算与热点缓存冲刷（`src/qwen4.cpp`）。
- **Windows 服务端与内存回收**：Anthropic `/v1/messages` + OpenAI `/v1/chat/completions`（`windows/arcangel_win_server.py`）、64 位 `EmptyWorkingSet` 回收（加载后剩 ~16.6 GB 内存）、可选无黑框 WinExe 启动器（`windows/ArcAngelDesktop.cs`）。

## 编译与运行

需要 Windows 11、Visual Studio 2022/2026（C++ / CMake / Ninja）、Intel Arc 驱动和 conda oneAPI 环境：

```powershell
conda create -p C:\arcangel-env -y python=3.12
conda install -p C:\arcangel-env -y -c https://software.repos.intel.com/python/conda/ `
    dpcpp_win-64 ocloc mkl-devel-dpcpp onemkl-sycl-blas
C:\arcangel-env\python.exe -m pip install jinja2 numpy tokenizers

git clone https://github.com/Dead0Fire/ArcAngel-Windows-B580.git
cd ArcAngel-Windows-B580
.\windows\build_win.ps1 -EnvDir C:\arcangel-env -AotTarget bmg_g21
```

复制 `windows\config.example.json` 为 `windows\config.json`，填好 `python_exe` 和 `model` 路径后运行：

```powershell
.\windows\Start-ArcAngel.ps1
```

连接 Claude Code（`http://127.0.0.1:8082`）：

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8082"
$env:ANTHROPIC_AUTH_TOKEN = "arcangel-local"
$env:ANTHROPIC_MODEL = "qwen4-35b-a3b"
claude
```

常用环境变量：`Q4_TOPK`（`6`/`8`）、`Q4_TOPK_CALIB`（`1`）、`ARCANGEL_MTP_K`（`3`）、`Q4_KV`（`4`）、`Q4_CPU_THREADS`（`10`）。
复现质量与速度基准：`python bench\bench_watch_your_norms.py --model <gguf> --lib build\inkling.dll`。

## 协议

MIT — 基于 [itstxl/arcangel](https://github.com/itstxl/arcangel)，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
