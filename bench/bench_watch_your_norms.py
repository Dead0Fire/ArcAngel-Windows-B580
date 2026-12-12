#!/usr/bin/env python3
"""Reproducible quality (PPL / KL / Top-1) and speed (tok/s) benchmark for Watch Your Norms (arXiv:2612.13386)."""

import argparse
import ctypes
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))
import inkling_server as ink  # noqa: E402

EVAL_TEXT = (
    "在混合专家模型（MoE）推理阶段进行专家裁剪时，直接对保留的 top-r 专家重新归一化会导致残差流范数偏移。\n"
    "Watch Your Norms 提出保持原始 top-8 分母不变，使每个保留专家维持原有权重系数，避免多语言与代码任务性能崩塌。\n"
    "```python\n"
    "import asyncio\n"
    "from collections import deque\n\n"
    "class AsyncPool:\n"
    "    def __init__(self, max_conns: int = 16, idle_timeout: float = 30.0):\n"
    "        self._max = max_conns\n"
    "        self._idle = idle_timeout\n"
    "        self._sem = asyncio.Semaphore(max_conns)\n"
    "        self._free: deque = deque()\n\n"
    "    async def acquire(self):\n"
    "        await self._sem.acquire()\n"
    "        now = asyncio.get_running_loop().time()\n"
    "        while self._free:\n"
    "            conn, ts = self._free.pop()\n"
    "            if now - ts < self._idle and not conn.is_closing():\n"
    "                return conn\n"
    "            conn.close()\n"
    "        return await self._open()\n"
    "```\n"
)

PROMPTS = {
    "py_pool": (
        "<|im_start|>system\nYou are an expert Python engineer. Output clean, complete code.<|im_end|>\n"
        "<|im_start|>user\nImplement an async HTTP/1.1 connection pool in Python using asyncio with "
        "per-host limits, idle timeouts, keep-alive reuse, and graceful shutdown.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "cpp_ring": (
        "<|im_start|>system\nYou are a concise systems programmer. Output clean code only.<|im_end|>\n"
        "<|im_start|>user\nWrite a lock-free SPSC ring buffer in C++20 with power-of-two capacity, "
        "acquire/release atomics, cache-line padding, try_push, try_pop, and unit tests.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    ),
    "ts_val": (
        "<|im_start|>system\nYou are a senior TypeScript engineer. Output clean code.<|im_end|>\n"
        "<|im_start|>user\nWrite a zero-dependency TypeScript runtime JSON schema validator supporting "
        "objects, arrays, unions, optional fields, custom error paths, and inferred static types.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    ),
}


def add_win_dll_dirs(lib_path: Path):
    if os.name != "nt":
        return
    cands = [lib_path.parent]
    py_root = Path(sys.executable).resolve().parent
    cands += [py_root / "Library" / "bin", py_root / "Library" / "bin" / "compiler", py_root / "bin", py_root]
    for d in cands:
        if d.is_dir():
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


def trim_working_set():
    if os.name != "nt":
        return
    try:
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        psapi.EmptyWorkingSet.restype = ctypes.c_int
        psapi.EmptyWorkingSet(k32.GetCurrentProcess())
    except Exception:
        pass


def load_lib(lib_path: Path):
    add_win_dll_dirs(lib_path)
    L = ctypes.CDLL(str(lib_path))
    i32p = ctypes.POINTER(ctypes.c_int32)
    f32p = ctypes.POINTER(ctypes.c_float)
    L.ink_error.restype = ctypes.c_char_p
    L.ink_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    L.ink_open.restype = ctypes.c_void_p
    L.ink_close.argtypes = [ctypes.c_void_p]
    L.ink_n_vocab.argtypes = [ctypes.c_void_p]
    L.ink_free_mb.argtypes = [ctypes.c_void_p]
    L.ink_prefill.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
    L.ink_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, f32p]
    L.ink_verify_argmax.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, i32p]
    L.ink_commit.argtypes = [ctypes.c_void_p, ctypes.c_int]
    L.ink_mtp_draft.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p]
    L.ink_q4_reset.argtypes = [ctypes.c_void_p]
    L.ink_q4_set_topk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    return L


def chk(L, rc):
    if rc < 0:
        raise RuntimeError(L.ink_error().decode(errors="replace"))
    return rc


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x)
    e = np.exp(x - m)
    return (x - m) - np.log(np.sum(e))


def eval_quality(L, h, nv, toks, topk, calib, ref_lsm=None, ref_top1=None):
    chk(L, L.ink_q4_set_topk(h, topk, calib))
    chk(L, L.ink_q4_reset(h))
    logits = np.zeros(nv, dtype=np.float32)
    lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    p_len = 32
    arr = (ctypes.c_int32 * p_len)(*toks[:p_len])
    chk(L, L.ink_prefill(h, arr, p_len, 0, lp))
    lsm_list, top1_list = [], []
    nll_sum = kl_sum = 0.0
    match_top1 = 0
    n_eval = len(toks) - p_len
    for i in range(n_eval):
        target = toks[p_len + i]
        lsm = log_softmax(logits.astype(np.float64))
        nll_sum += -float(lsm[target])
        t1 = int(np.argmax(logits))
        if ref_lsm is None:
            lsm_list.append(lsm.astype(np.float32))
            top1_list.append(t1)
        else:
            p_ref = np.exp(ref_lsm[i].astype(np.float64))
            kl_sum += float(np.sum(p_ref * (ref_lsm[i].astype(np.float64) - lsm)))
            if t1 == ref_top1[i]:
                match_top1 += 1
        if i + 1 < n_eval:
            chk(L, L.ink_step(h, target, p_len + i, lp))
    return math.exp(nll_sum / n_eval), (kl_sum / n_eval if ref_lsm else 0.0), (100.0 * match_top1 / n_eval if ref_lsm else 100.0), lsm_list, top1_list


def run_mtp(L, h, nv, pt, max_new, mtp_k=3):
    chk(L, L.ink_q4_reset(h))
    logits = np.zeros(nv, dtype=np.float32)
    lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    arr = (ctypes.c_int32 * len(pt))(*pt)
    chk(L, L.ink_prefill(h, arr, len(pt), 0, lp))
    pos, next_tok = len(pt), int(np.argmax(logits))
    out, d_out, v_out = [], (ctypes.c_int32 * 16)(), (ctypes.c_int32 * 16)()
    rounds = drafted = accepted = 0
    td = tv = 0.0
    t0 = time.perf_counter()
    while len(out) < max_new:
        tk = next_tok
        out.append(tk)
        if len(out) >= max_new:
            break
        kk = min(mtp_k, max_new - len(out))
        p0 = time.perf_counter()
        got = chk(L, L.ink_mtp_draft(h, tk, pos, kk, d_out))
        td += time.perf_counter() - p0
        draft = [int(d_out[i]) for i in range(got)]
        batch = [tk] + draft
        barr = (ctypes.c_int32 * len(batch))(*batch)
        p1 = time.perf_counter()
        chk(L, L.ink_verify_argmax(h, barr, len(batch), pos, v_out))
        tv += time.perf_counter() - p1
        a = 0
        while a < got and int(v_out[a]) == draft[a]:
            a += 1
        next_tok = int(v_out[a])
        keep = a + 1
        chk(L, L.ink_commit(h, keep))
        for j in range(a):
            if len(out) < max_new:
                out.append(draft[j])
        pos += keep
        rounds += 1
        drafted += got
        accepted += a
    dt = time.perf_counter() - t0
    return len(out) / dt, len(out) / rounds, 100.0 * accepted / drafted, 1000 * td / rounds, 1000 * tv / rounds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Path to Qwen4-35B-A3B GGUF (shard 1 of 2)")
    ap.add_argument("--lib", default=str(REPO_ROOT / "build" / "inkling.dll"), help="Path to inkling.dll / libinkling.so")
    ap.add_argument("--n-ctx", type=int, default=262144)
    ap.add_argument("--kv-bits", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--mtp-k", type=int, default=3)
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(ink.qwen4_assets(args.model) / "tokenizer.json"))
    eval_toks = tok.encode(EVAL_TEXT, add_special_tokens=False).ids
    enc = {k: tok.encode(v, add_special_tokens=False).ids for k, v in PROMPTS.items()}

    L = load_lib(Path(args.lib))
    h = L.ink_open(args.model.encode(), args.n_ctx, 512, args.kv_bits)
    if not h:
        raise RuntimeError(L.ink_error().decode(errors="replace"))
    trim_working_set()
    nv = L.ink_n_vocab(h)

    print("=== 1. QUALITY BENCHMARK (Watch Your Norms vs Naive Renorm) ===", flush=True)
    ppl8, _, _, ref_lsm, ref_top1 = eval_quality(L, h, nv, eval_toks, 8, 1)
    print(f"  [top-8 baseline  ] PPL={ppl8:6.3f} | KL=0.0000 | Top1=100.0%", flush=True)
    for k in (7, 6, 5, 4):
        for cal, label in ((1, "WYN  "), (0, "Naive")):
            ppl, kl, m1, _, _ = eval_quality(L, h, nv, eval_toks, k, cal, ref_lsm, ref_top1)
            print(f"  [top-{k} {label} (c={cal})] PPL={ppl:6.3f} ({ppl-ppl8:+.3f}) | KL={kl:.4f} | Top1={m1:5.1f}%", flush=True)

    print(f"\n=== 2. SPEED BENCHMARK (3 coding prompts x {args.max_new} tok, MTP k={args.mtp_k}) ===", flush=True)
    chk(L, L.ink_q4_set_topk(h, 8, 1))
    for pt in enc.values():
        run_mtp(L, h, nv, pt, 160, args.mtp_k)

    base = None
    for k in (8, 7, 6, 5, 4):
        chk(L, L.ink_q4_set_topk(h, k, 1))
        run_mtp(L, h, nv, enc["py_pool"], 120, args.mtp_k)
        rs = [run_mtp(L, h, nv, pt, args.max_new, args.mtp_k) for pt in enc.values()]
        avg = [sum(x[i] for x in rs) / len(rs) for i in range(5)]
        if base is None:
            base = avg[0]
        print(f"  [top-{k} WYN] {avg[0]:6.2f} tok/s ({100*(avg[0]/base-1):+5.1f}%) | AL={avg[1]:.2f} | acc={avg[2]:5.1f}% | d={avg[3]:.2f}ms v={avg[4]:.2f}ms", flush=True)

    L.ink_close(h)


if __name__ == "__main__":
    main()
