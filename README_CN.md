<div align="center">

# ArcAngel-Windows-B580

**单张 12 GB Intel Arc B580 原生 Windows 11 SYCL / Level-Zero 推理引擎（Qwen4-35B-A3B）**

**100–142 tok/s · 256K 上下文 · 4-bit KV · 零 WSL2 / Docker · 原生直连 Claude Code**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows 11 Native](https://img.shields.io/badge/Platform-Windows%2011%20Native-0078D6.svg)](#快速上手windows-11)
[![GPU: Intel Arc B580](https://img.shields.io/badge/GPU-Intel%20Arc%20B580%2012GB%20Xe2-0071C5.svg)](#测试硬件环境)
[![Paper: Watch Your Norms](https://img.shields.io/badge/arXiv-2612.13386-b31b1b.svg)](https://arxiv.org/abs/2612.13386)

[English](README.md) | [简体中文](README_CN.md)

</div>

---

## 项目简介

**ArcAngel-Windows-B580** 是基于 [itstxl/arcangel](https://github.com/itstxl/arcangel) 的原生 Windows 11 深度优化分支，专为单张 **12 GB 显存的 Intel Arc B580**（`Xe2 Battlemage / bmg_g21`）打造——无需 WSL2、无需 Docker、无需 Linux 虚拟机，直接通过 Level-Zero + SYCL AOT 在 Windows 11 原生跑通 **Qwen4-35B-A3B（256K 上下文）**。

从 Windows 原生普通贪心解码的 **47 tok/s** 起步，通过 **16 路并行 `bmg_g21` AOT 编译**、**DXGI LUID 显存自动探测**、**GPU 热点专家缓存 + CPU AVX2 协同 MoE**、**原生 MTP-3 + Copy Drafting**，以及最新论文 **Watch Your Norms（`arXiv:2612.13386` / SGLang PR `#57197`）推理期专家裁剪与范数校准**：

- **100% 无损模式（`top-8` + MTP-3 + Copy Drafting）**：**91.6 – 127.0 tok/s**（KL 散度 `0.000`）
- **`top-6` Watch Your Norms 校准模式**：**100.2 – 142.3 tok/s**（再提速 **+14% ~ +17%**，PPL 仅 +0.053，相比普通 `top-6` 精度损失缩小 **8.5 倍**）
- **完整 256K 上下文 + 4-bit KV**：自动分配 **65 / 256 显存热点专家槽（5.19 GiB）**，配合 64 位 Windows `EmptyWorkingSet` 内存回收，48 GB 内存主机加载后仍剩 **16.6 GiB 可用内存**
- **开箱即用的 Anthropic `/v1/messages` + OpenAI `/v1/chat/completions` 双协议服务**：实测通过 **Claude Code 20.7K 长上下文 `Read` 工具调用**

---

## 「是不是牺牲了智商？牺牲了多少？」—— 用实测数据说话

把 35B MoE 在 12 GB 消费级显卡上推过 100 tok/s 时，社区最关心的问题就是精度损失。我们把 **100% 无损优化** 和 **范数校准专家裁剪** 严格区分，并公开全部实测数据。

### Watch Your Norms（`arXiv:2612.13386`）vs 普通归一化质量对比

普通推理期专家裁剪（从 $k_{\text{train}}=8$ 减到 $r$ 个专家）会把保留的 $r$ 个专家权重重新归一化到 1，导致每个保留专家的权重被放大、残差流范数剧烈漂移。遵循 **Watch Your Norms**（[arXiv:2612.13386](https://arxiv.org/abs/2612.13386) 公式 4）及 [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197)，我们保持 **原始 top-8 概率总和作为分母**（`token_alpha` 校准），让保留专家维持与训练时完全一致的权重系数：

$$w_i^{\text{calibrated}} = \frac{p_i}{\sum_{j \in \text{top-}8} p_j}, \quad i \in \text{top-}r$$

在中英技术文档 + Python `asyncio` 代码混合文本上（全词表 `248,320` logits，teacher-forced，脚本见 [`bench/bench_watch_your_norms.py`](bench/bench_watch_your_norms.py)）实测结果：

| 活跃专家数 | 校准方式 | 困惑度 PPL (↓) | 相对 `top-8` 变化 | KL 散度 (↓) | Top-1 逐字一致率 (↑) | 评价 |
|---|---|---:|---:|---:|---:|---|
| **`top-8`** | 原版基线（无损） | **3.983** | `0.000` | `0.0000` | `100.0%` | 100% 无损（`91–127 tok/s`） |
| `top-7` | **WYN 校准 (`c=1`)** | **3.970** | **-0.013** | `0.0550` | `93.7%` | PPL 甚至略优于原版 |
| `top-7` | 普通归一化 (`c=0`) | 4.083 | `+0.100` | `0.0766` | `93.2%` | — |
| **`top-6`** | **WYN 校准 (`c=1`)** | **4.036** | **+0.053 (+1.3%)** | **`0.0737`** | **`90.8%`** | **强烈推荐甜点（`100–142 tok/s`）** |
| `top-6` | 普通归一化 (`c=0`) | 4.432 | `+0.450`（**损失大 8.5×**） | `0.1527` | `90.8%` | 明显范数过冲 |
| `top-5` | **WYN 校准 (`c=1`)** | 4.116 | `+0.134` | `0.1273` | `90.8%` | 代码干净，轻微漂移 |
| `top-5` | 普通归一化 (`c=0`) | 4.726 | `+0.743`（**损失大 5.5×**） | `0.2082` | `87.9%` | 精度大幅下滑 |
| `top-4` | **WYN 校准 (`c=1`)** | 4.303 | `+0.321` | `0.1540` | `88.3%` | 轻度指令格式漂移 |
| `top-4` | 普通归一化 (`c=0`) | 4.875 | `+0.892` | `0.4198` | `82.5%` | 质量崩塌 |

> **随时一键切回 100% 无损**：只需在 `windows/config.json` 中将 `"moe_topk": 6` 改为 `8`（或设置环境变量 `Q4_TOPK=8`）并重启服务，**无需重新编译**。

---

## B580 原生 Windows 11 实测基准

### 测试硬件环境
- **系统**：Windows 11 Pro 64-bit（纯原生，无 WSL2 / Docker）
- **显卡**：Intel Arc B580 12 GB GDDR6（`bmg_g21`，驱动 `32.0.101.9175`）
- **CPU / 内存**：Intel Core Ultra 7 265K（10 线程 AVX2 协同计算缺失专家） / 48 GB DDR5（加载后剩余 **16.63 GiB**）
- **模型**：`Qwen4-35B-A3B`（`UD-Q4_K_XL`，256K 上下文，4-bit KV，65 / 256 热点专家常驻显存）

### 1. 线上 HTTP 服务真实吞吐（`http://127.0.0.1:8082`）

| 测试场景 | 普通贪心 (`top-8`) | 无损 `top-8` + `MTP-3` + Copy | **`top-6` WYN + `MTP-3` + Copy** | 相比无损 `top-8` 提速 |
|---|---:|---:|---:|---:|
| **冷启动新代码生成** | 47.0 tok/s | 91.60 tok/s | **100.20 tok/s** | **+9.4%** |
| **热缓存代码生成（700 tok）** | — | 110.07 tok/s | **128.69 tok/s** | **+16.9%** |
| **文件重构 / 改写（Copy + MTP）** | — | 127.03 tok/s | **142.29 tok/s**（命中率 95.0%） | **+12.0%** |
| **Claude Code 20.7K `Read` 工具调用** | — | 通过 | **一次精准命中**（MTP 接受率 93.7%） | 实测可用 |

### 2. 三题多语言代码对照（Python 连接池 / C++20 无锁队列 / TS Schema 校验，各 320 tok）

| 配置 | 三题均值 | 提速 | 平均接受长度 `AL` | MTP 接受率 | `draft` 耗时 | `verify` 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| `top-8` 原版基线 | 88.17 tok/s | `+0.0%` | 2.89 | 63.2% | 3.98 ms | 28.82 ms |
| `top-7` WYN | 90.64 tok/s | `+2.8%` | 2.93 | 64.4% | 3.97 ms | 28.25 ms |
| **`top-6` WYN** | **100.32 tok/s** | **`+13.8%`** | **3.00** | **66.8%** | **3.81 ms** | **26.19 ms** |
| `top-5` WYN | 99.23 tok/s | `+12.5%` | 2.90 | 63.5% | 3.82 ms | 25.34 ms |
| `top-4` WYN | 103.26 tok/s | `+17.1%` | 2.92 | 63.9% | 3.75 ms | 24.63 ms |

### 3. 诚实消融实验：我们在 12 GB B580 上也手写了 Qwen4 DFlash2 + DMTP + `FT=8`

仓库里同时保留了我们完整手写的 **Qwen4 DFlash2 块扩散草稿引擎**（含零额外显存共享 `Q6_KP` 输出头的 DP4A 内核、已实测对齐的 `attn_in_next` 超连接 Tap）、**DMTP 级联（MTP-1 喂给同分布 DFlash2 选择器）** 以及 **`FT=8`（8-token 融合验证 + AVX2 CPU MoE `T<=8` 支持）**。

在单张 12 GB B580 上实测同一套三题基准：
- `T=4 (k=3)`：`DMTP-e0` 跑出 **88.07 tok/s**，显著优于纯 `DFlash2`（**81.62 tok/s**，+8%），与原版 62 槽 `MTP-3`（87.22 tok/s）基本持平；
- `T=6/8 (k=5/7)`：由于 12 GB 卡约 75% 专家在内存由 CPU 计算，单次验证 6~8 个 token 会让每层缺失专家数暴涨，`verify` 耗时从 **28 ms 飙升到 41–51 ms**，吞吐反降至 **57–74 tok/s**。
- **结论**：12 GB 单卡物理最优点是 **`top-6` Watch Your Norms + 原生 `MTP-3` (`T=4`)**；如果你使用 24 GB+ 显存（如 Arc Pro B60 / 双卡，全部 256 专家可常驻显存），仓库内的 DFlash2 / DMTP / `FT=8` 代码可直接启用发挥宽验证优势。

---

## 快速上手（Windows 11）

### 1. 准备隔离工具链（Visual Studio 2022/2026 + Conda oneAPI）
```powershell
conda create -p C:\arcangel-env -y python=3.12
conda install -p C:\arcangel-env -y -c https://software.repos.intel.com/python/conda/ `
    dpcpp_win-64 ocloc mkl-devel-dpcpp onemkl-sycl-blas
C:\arcangel-env\python.exe -m pip install jinja2 numpy tokenizers
```

### 2. 编译 `inkling.dll`（16 路并行 `ocloc` AOT，约 55 秒）
```powershell
git clone https://github.com/Dead0Fire/ArcAngel-Windows-B580.git
cd ArcAngel-Windows-B580
.\windows\build_win.ps1 -EnvDir C:\arcangel-env -AotTarget bmg_g21
```

### 3. 配置并启动服务
复制 `windows\config.example.json` 为 `windows\config.json`，填入本机 `python_exe` 与 Qwen4 GGUF 路径后运行：
```powershell
.\windows\Start-ArcAngel.ps1
```
- 浏览器访问状态与测试面板：`http://127.0.0.1:8082/`
- 接入 Claude Code：
  ```powershell
  $env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8082"
  $env:ANTHROPIC_AUTH_TOKEN = "arcangel-local"
  $env:ANTHROPIC_MODEL = "qwen4-35b-a3b"
  $env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = "1"
  claude
  ```

---

## 致谢与协议
- 上游项目：[itstxl/arcangel](https://github.com/itstxl/arcangel)（MIT License）
- 范数校准专家裁剪：[Watch Your Norms (arXiv:2612.13386)](https://arxiv.org/abs/2612.13386) & [SGLang PR #57197](https://github.com/sgl-project/sglang/pull/57197)
- 本仓库采用 **MIT 开源协议**，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
