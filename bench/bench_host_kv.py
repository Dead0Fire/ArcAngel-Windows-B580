#!/usr/bin/env python3
"""Benchmark Q4_HOST_KV + Q4_KPL_FP16 on Arc B580: short-context speed + long-context needle prefill & sparse decode."""

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))
sys.path.insert(0, str(REPO_ROOT / "bench"))
import inkling_server as ink  # noqa: E402
from bench_watch_your_norms import PROMPTS, chk, load_lib, run_mtp, trim_working_set  # noqa: E402


def get_rss_gb() -> float:
    if os.name != "nt":
        return 0.0
    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / (1024 ** 3)
    return 0.0


def run_needle(L, h, nv, tok, target_tokens: int, mtp_k: int = 3, max_new: int = 96):
    needle = "ARCANGEL-B580-HOSTKV-512K-7749"
    filler_para = (
        "The quarterly engineering archive records routine telemetry from distributed storage clusters, "
        "thermal sensors, network switches, power distribution units, and batch scheduling queues. "
        "All checksums matched nominal baselines across racks A through H with zero packet drops. "
    )
    head = "<|im_start|>system\nYou are a precise assistant. Answer concisely.<|im_end|>\n<|im_start|>user\nHere is a long log document:\n"
    mid = f"\n[CRITICAL SECRET KEY: {needle}]\n"
    tail = (
        "\nEnd of document. What is the exact CRITICAL SECRET KEY mentioned in the document? "
        "Reply with ONLY the key string.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    )
    filler_ids = tok.encode(filler_para, add_special_tokens=False).ids
    head_ids = tok.encode(head, add_special_tokens=False).ids
    mid_ids = tok.encode(mid, add_special_tokens=False).ids
    tail_ids = tok.encode(tail, add_special_tokens=False).ids
    budget = max(0, target_tokens - len(head_ids) - len(mid_ids) - len(tail_ids))
    half = budget // 2
    n_rep = max(1, half // len(filler_ids))
    half_ids = (filler_ids * n_rep)[:half]
    pt = head_ids + half_ids + mid_ids + half_ids + tail_ids

    chk(L, L.ink_q4_reset(h))
    logits = np.zeros(nv, dtype=np.float32)
    lp = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    arr = (ctypes.c_int32 * len(pt))(*pt)

    t0 = time.perf_counter()
    chk(L, L.ink_prefill(h, arr, len(pt), 0, lp))
    dt_pre = time.perf_counter() - t0
    prefill_tps = len(pt) / dt_pre

    pos, next_tok = len(pt), int(np.argmax(logits))
    eos_ids = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    out, d_out, v_out = [], (ctypes.c_int32 * 16)(), (ctypes.c_int32 * 16)()
    rounds = drafted = accepted = 0
    t1 = time.perf_counter()
    while len(out) < max_new:
        tk = next_tok
        if tk in eos_ids:
            break
        out.append(tk)
        if len(out) >= max_new:
            break
        kk = min(mtp_k, max_new - len(out))
        got = chk(L, L.ink_mtp_draft(h, tk, pos, kk, d_out))
        draft = [int(d_out[i]) for i in range(got)]
        batch = [tk] + draft
        barr = (ctypes.c_int32 * len(batch))(*batch)
        chk(L, L.ink_verify_argmax(h, barr, len(batch), pos, v_out))
        a = 0
        while a < got and int(v_out[a]) == draft[a]:
            a += 1
        next_tok = int(v_out[a])
        keep = a + 1
        chk(L, L.ink_commit(h, keep))
        stop = False
        for j in range(a):
            if draft[j] in eos_ids:
                stop = True
                break
            if len(out) < max_new:
                out.append(draft[j])
        pos += keep
        rounds += 1
        drafted += got
        accepted += a
        if stop:
            break
    dt_dec = max(1e-6, time.perf_counter() - t1)
    text = tok.decode(out, skip_special_tokens=True).strip()
    ok = needle in text
    acc = 100.0 * accepted / max(1, drafted)
    return len(pt), dt_pre, prefill_tps, len(out) / dt_dec, acc, ok, text


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=str(REPO_ROOT / "build" / "inkling.dll"))
    ap.add_argument("--n-ctx", type=int, default=524288)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--kv-bits", type=int, default=4)
    ap.add_argument("--host-kv", type=int, default=1)
    ap.add_argument("--kpl-fp16", type=int, default=1)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--mtp-k", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--needle-tokens", type=str, default="64000")
    args = ap.parse_args()

    os.environ["Q4_HOST_KV"] = str(args.host_kv)
    os.environ["Q4_KPL_FP16"] = str(args.kpl_fp16)
    os.environ["Q4_KV"] = str(args.kv_bits)
    os.environ["Q4_TOPK"] = str(args.topk)
    os.environ["Q4_TOPK_CALIB"] = "1"
    os.environ.setdefault("Q4_CPU_THREADS", "10")
    os.environ.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:0")
    os.environ.setdefault("SYCL_CACHE_PERSISTENT", "1")
    os.environ.setdefault("ZES_ENABLE_SYSMAN", "1")
    os.environ.setdefault("UR_L0_DISABLE_USM_ALLOCATOR", "1")
    os.environ.setdefault("SYCL_PI_LEVEL_ZERO_DISABLE_USM_ALLOCATOR", "1")

    tok = Tokenizer.from_file(str(ink.qwen4_assets(args.model) / "tokenizer.json"))
    enc = {k: tok.encode(v, add_special_tokens=False).ids for k, v in PROMPTS.items()}

    L = load_lib(Path(args.lib))
    t0 = time.perf_counter()
    h = L.ink_open(args.model.encode(), args.n_ctx, args.chunk, args.kv_bits)
    if not h:
        raise RuntimeError(L.ink_error().decode(errors="replace"))
    trim_working_set()
    t_load = time.perf_counter() - t0
    nv = L.ink_n_vocab(h)
    free_mb = L.ink_free_mb(h)
    print(f"\n[OPEN] loaded in {t_load:.1f}s | ctx={args.n_ctx} | kv={args.kv_bits}b | host_kv={args.host_kv} | kpl_fp16={args.kpl_fp16} | free_vram={free_mb} MB | rss={get_rss_gb():.2f} GB", flush=True)

    # Warmup + short-context coding speed
    run_mtp(L, h, nv, enc["py_pool"], 96, args.mtp_k)
    rs = [run_mtp(L, h, nv, pt, args.max_new, args.mtp_k) for pt in enc.values()]
    avg = [sum(x[i] for x in rs) / len(rs) for i in range(5)]
    print(f"[SHORT top-{args.topk} MTP-{args.mtp_k}] {avg[0]:6.2f} tok/s | AL={avg[1]:.2f} | acc={avg[2]:5.1f}% | d={avg[3]:.2f}ms v={avg[4]:.2f}ms", flush=True)

    # Long-context needle tests (comma-separated, e.g. 64000,128000)
    for nt_s in [s.strip() for s in args.needle_tokens.split(",") if s.strip()]:
        nt = int(nt_s)
        if nt > 0:
            n_pt, dt_pre, pre_tps, dec_tps, acc, ok, text = run_needle(L, h, nv, tok, nt, args.mtp_k)
            print(f"[NEEDLE {n_pt} tok] prefill={pre_tps:.1f} tok/s ({dt_pre:.1f}s) | sparse_decode={dec_tps:.1f} tok/s (acc={acc:.1f}%) | hit={ok} | out={text!r}", flush=True)
            print(f"[MEM AFTER {n_pt}] free_vram={L.ink_free_mb(h)} MB | rss={get_rss_gb():.2f} GB", flush=True)

    L.ink_close(h)


if __name__ == "__main__":
    main()
