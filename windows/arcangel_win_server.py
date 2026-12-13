#!/usr/bin/env python3
"""Native Windows 11 ArcAngel server (Anthropic /v1/messages + OpenAI /v1/chat/completions + status UI)."""

import argparse
import json
import os
import sys
import time
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
ENV_DIR = Path(sys.executable).resolve().parent
BUILD_DIR = REPO_ROOT / "build"
REPO_SERVER_DIR = REPO_ROOT / "server"

if os.name == "nt":
    for d in (
        BUILD_DIR,
        ENV_DIR / "Library" / "bin",
        ENV_DIR / "Library" / "bin" / "compiler",
        ENV_DIR / "bin",
        ENV_DIR,
    ):
        if d.is_dir():
            os.add_dll_directory(str(d))
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")

if str(REPO_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_SERVER_DIR))

import inkling_server as ink  # noqa: E402


STATUS_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen4-35B ArcAngel Windows 原生极速版</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 820px; margin: 32px auto; padding: 0 18px; background: #0d1117; color: #e6edf3; }
  h1 { font-size: 22px; margin-bottom: 6px; }
  .sub { color: #8b949e; margin-bottom: 20px; font-size: 14px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px 18px; margin-bottom: 16px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
  .metric { background: #0d1117; border: 1px solid #21262d; border-radius: 8px; padding: 10px 12px; }
  .label { color: #8b949e; font-size: 12px; }
  .val { font-size: 18px; font-weight: 600; margin-top: 4px; color: #58a6ff; }
  code { background: #21262d; padding: 2px 6px; border-radius: 4px; font-size: 13px; }
  textarea { width: 100%; box-sizing: border-box; background: #0d1117; color: #e6edf3; border: 1px solid #30363d; border-radius: 8px; padding: 10px; font-size: 14px; min-height: 76px; }
  button { background: #238636; color: #fff; border: 0; border-radius: 6px; padding: 8px 16px; font-size: 14px; cursor: pointer; margin-top: 8px; }
  button:disabled { opacity: 0.5; cursor: wait; }
  pre { background: #0d1117; border: 1px solid #21262d; border-radius: 8px; padding: 12px; white-space: pre-wrap; word-break: break-word; min-height: 60px; font-size: 13px; }
</style>
</head>
<body>
  <h1>Qwen4-35B-A3B · ArcAngel Windows 11 原生极速版</h1>
  <div class="sub">Intel Arc B580 (Native Windows Level Zero · AOT bmg_g21 · 无 WSL2 · MTP + Copy Drafting)</div>
  <div class="card">
    <div class="grid">
      <div class="metric"><div class="label">状态</div><div class="val" id="st">检查中...</div></div>
      <div class="metric"><div class="label">上下文窗口</div><div class="val" id="ctx">-</div></div>
      <div class="metric"><div class="label">最近生成速度</div><div class="val" id="spd">-</div></div>
      <div class="metric"><div class="label">累计请求</div><div class="val" id="req">-</div></div>
    </div>
    <p style="margin:14px 0 4px;font-size:13px;color:#8b949e">
      Claude Code (Anthropic): <code>POST /v1/messages</code> &nbsp;|&nbsp;
      OpenAI / opencode: <code>POST /v1/chat/completions</code> &nbsp;|&nbsp;
      状态: <code>GET /stats</code>
    </p>
  </div>
  <div class="card">
    <div class="label" style="margin-bottom:6px">快速对话测试</div>
    <textarea id="prompt" placeholder="输入测试问题...">用 Python 写一个快速排序，并简短说明时间复杂度。</textarea>
    <button id="send">发送</button>
    <pre id="out"></pre>
  </div>
<script>
async function refresh() {
  try {
    const r = await fetch('/stats');
    const s = await r.json();
    document.getElementById('st').textContent = s.busy ? '生成中' : '就绪 (原生 Win11)';
    document.getElementById('ctx').textContent = (s.n_ctx / 1024).toFixed(0) + 'K (' + s.kv_bits + '-bit KV)';
    document.getElementById('spd').textContent = s.last ? (s.last.gen_tok_s + ' tok/s') : (s.gen_tok_s ? s.gen_tok_s + ' tok/s' : '-');
    document.getElementById('req').textContent = s.requests;
  } catch (e) {
    document.getElementById('st').textContent = '离线';
  }
}
refresh();
setInterval(refresh, 3000);
document.getElementById('send').onclick = async () => {
  const btn = document.getElementById('send');
  const out = document.getElementById('out');
  btn.disabled = true;
  out.textContent = '生成中...';
  try {
    const r = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model: 'qwen4-35b-a3b',
        messages: [{role: 'user', content: document.getElementById('prompt').value}],
        max_tokens: 512,
        stream: false
      })
    });
    const d = await r.json();
    const msg = d.choices?.[0]?.message || {};
    const t = d.timings ? `\\n\\n--- ${d.timings.completion_tokens} tok @ ${d.timings.gen_tok_s} tok/s (prompt ${d.timings.prompt_tokens} tok in ${d.timings.prompt_s}s) ---` : '';
    out.textContent = (msg.reasoning_content ? '[思考]\\n' + msg.reasoning_content + '\\n\\n[回答]\\n' : '') + (msg.content || '') + t;
    refresh();
  } catch (e) {
    out.textContent = '请求失败: ' + e;
  } finally {
    btn.disabled = false;
  }
};
</script>
</body>
</html>
"""


def _extract_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                t = item.get("type")
                if t == "text":
                    parts.append(item.get("text", ""))
                elif t == "thinking":
                    parts.append(item.get("thinking", ""))
                elif "content" in item:
                    parts.append(_extract_text(item["content"]))
        return "\n".join(p for p in parts if p)
    return str(content)


def anthropic_to_openai(body):
    messages = []
    sys_content = body.get("system")
    if sys_content:
        sys_text = _extract_text(sys_content)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": _extract_text(content)})
            continue

        if role == "user":
            text_parts = []
            for blk in content:
                if not isinstance(blk, dict):
                    text_parts.append(str(blk))
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    if text_parts:
                        messages.append({"role": "user", "content": "\n".join(text_parts)})
                        text_parts = []
                    res_text = _extract_text(blk.get("content", ""))
                    if blk.get("is_error"):
                        res_text = f"Error: {res_text}" if res_text else "Error"
                    messages.append({
                        "role": "tool",
                        "tool_call_id": blk.get("tool_use_id", ""),
                        "content": res_text,
                    })
                elif btype == "text":
                    text_parts.append(blk.get("text", ""))
                else:
                    txt = _extract_text(blk)
                    if txt:
                        text_parts.append(txt)
            if text_parts:
                messages.append({"role": "user", "content": "\n".join(text_parts)})
        elif role == "assistant":
            text_parts = []
            tool_calls = []
            for blk in content:
                if not isinstance(blk, dict):
                    text_parts.append(str(blk))
                    continue
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(blk.get("text", ""))
                elif btype == "tool_use":
                    tool_calls.append({
                        "id": blk.get("id") or ("call_" + uuid.uuid4().hex[:24]),
                        "type": "function",
                        "function": {
                            "name": blk.get("name", ""),
                            "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                        },
                    })
            msg = {"role": "assistant", "content": "\n".join(text_parts)}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)
        else:
            messages.append({"role": role, "content": _extract_text(content)})

    oai = {"messages": messages}
    if body.get("max_tokens") is not None:
        oai["max_tokens"] = body["max_tokens"]
    if body.get("temperature") is not None:
        oai["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        oai["top_p"] = body["top_p"]
    if body.get("top_k") is not None:
        oai["top_k"] = body["top_k"]

    tools = body.get("tools") or []
    oai_tools = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and "function" in t:
            oai_tools.append(t)
        elif "name" in t:
            oai_tools.append({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            })
    if oai_tools:
        oai["tools"] = oai_tools

    tc = body.get("tool_choice")
    if isinstance(tc, dict) and tc.get("type") == "none":
        oai["tool_choice"] = "none"

    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        ttype = thinking.get("type")
        if ttype == "disabled":
            oai["chat_template_kwargs"] = {"enable_thinking": False}
        elif ttype in ("enabled", "adaptive"):
            budget = thinking.get("budget_tokens") or 0
            oai["reasoning_effort"] = "high" if budget >= 8000 else "low"

    return oai


def _map_stop_reason(finish):
    if finish == "tool_calls":
        return "tool_use"
    if finish == "length":
        return "max_tokens"
    return "end_turn"


def make_combined_handler(server):
    BaseHandler = ink.make_handler(server)

    class CombinedHandler(BaseHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "":
                data = STATUS_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/health":
                return self._json(200, {
                    "status": "ok",
                    "version": server.version,
                    "model": server.args.name,
                    "n_ctx": server.eng.n_ctx,
                    "kv_bits": server.args.kv_bits,
                    "host_kv": os.environ.get("Q4_HOST_KV", "0") not in ("", "0"),
                    "engine": "arcangel",
                    "platform": "windows-native",
                })
            return super().do_GET()

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            print(f"[HTTP] POST {self.path} cl={self.headers.get('Content-Length')} te={self.headers.get('Transfer-Encoding')}", flush=True)
            if path == "/v1/messages/count_tokens":
                return self._handle_count_tokens()
            if path == "/v1/messages":
                return self._handle_anthropic_messages()
            return super().do_POST()

        def _read_json(self):
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                buf = bytearray()
                while True:
                    line = self.rfile.readline()
                    if not line:
                        break
                    sz = int(line.strip().split(b";", 1)[0], 16)
                    if sz == 0:
                        self.rfile.readline()
                        break
                    buf.extend(self.rfile.read(sz))
                    self.rfile.readline()
                raw = bytes(buf)
            else:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw or b"{}")

        def _handle_count_tokens(self):
            try:
                body = self._read_json()
            except json.JSONDecodeError as e:
                return self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": f"bad JSON: {e}"}})
            oai = anthropic_to_openai(body)
            prompt = server.render(oai)
            ids = server.tok.encode(prompt, add_special_tokens=False).ids
            return self._json(200, {"input_tokens": len(ids)})

        def _handle_anthropic_messages(self):
            try:
                body = self._read_json()
            except json.JSONDecodeError as e:
                return self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": f"bad JSON: {e}"}})

            oai = anthropic_to_openai(body)
            req_model = body.get("model") or server.args.name
            mid = "msg_" + uuid.uuid4().hex[:24]
            stream = bool(body.get("stream"))
            print(f"[ANTHROPIC] stream={stream} msgs={len(oai.get('messages', []))} tools={len(oai.get('tools', []))} max_tokens={oai.get('max_tokens')} temp={oai.get('temperature')} top_p={oai.get('top_p')}", flush=True)

            with server.lock:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    def send_event(ev_type, payload):
                        chunk = f"event: {ev_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
                        self.wfile.flush()

                    state = {"idx": -1, "open_kind": None}

                    def close_block():
                        if state["open_kind"] is not None:
                            send_event("content_block_stop", {"type": "content_block_stop", "index": state["idx"]})
                            state["open_kind"] = None

                    def ensure_block(kind):
                        if state["open_kind"] == kind:
                            return
                        close_block()
                        state["idx"] += 1
                        state["open_kind"] = kind
                        cb = {"type": "thinking", "thinking": ""} if kind == "thinking" else {"type": "text", "text": ""}
                        send_event("content_block_start", {
                            "type": "content_block_start",
                            "index": state["idx"],
                            "content_block": cb,
                        })

                    def emit(kind, val):
                        if kind == "reasoning":
                            ensure_block("thinking")
                            send_event("content_block_delta", {
                                "type": "content_block_delta",
                                "index": state["idx"],
                                "delta": {"type": "thinking_delta", "thinking": val},
                            })
                        elif kind == "content":
                            ensure_block("text")
                            send_event("content_block_delta", {
                                "type": "content_block_delta",
                                "index": state["idx"],
                                "delta": {"type": "text_delta", "text": val},
                            })
                        elif kind == "tool":
                            close_block()
                            state["idx"] += 1
                            fn = val.get("function", {})
                            send_event("content_block_start", {
                                "type": "content_block_start",
                                "index": state["idx"],
                                "content_block": {
                                    "type": "tool_use",
                                    "id": val.get("id") or ("toolu_" + uuid.uuid4().hex[:24]),
                                    "name": fn.get("name", ""),
                                    "input": {},
                                },
                            })
                            args_str = fn.get("arguments", "{}")
                            if args_str:
                                send_event("content_block_delta", {
                                    "type": "content_block_delta",
                                    "index": state["idx"],
                                    "delta": {"type": "input_json_delta", "partial_json": args_str},
                                })
                            send_event("content_block_stop", {"type": "content_block_stop", "index": state["idx"]})

                    try:
                        send_event("message_start", {
                            "type": "message_start",
                            "message": {
                                "id": mid,
                                "type": "message",
                                "role": "assistant",
                                "model": req_model,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": 0, "output_tokens": 0},
                            },
                        })
                        res = server.generate(oai, emit, self.gone)
                        if res["finish"] == "cancelled":
                            print("client went away: generation stopped", flush=True)
                            return
                        close_block()
                        t = res["timing"]
                        send_event("message_delta", {
                            "type": "message_delta",
                            "delta": {"stop_reason": _map_stop_reason(res["finish"]), "stop_sequence": None},
                            "usage": {"input_tokens": t["prompt_tokens"], "output_tokens": t["completion_tokens"]},
                        })
                        send_event("message_stop", {"type": "message_stop"})
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        print("client went away", flush=True)
                    except Exception as e:
                        print(f"anthropic error: {e}", flush=True)
                        try:
                            send_event("error", {"type": "error", "error": {"type": "api_error", "message": str(e)}})
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except Exception:
                            pass
                    return

                parts = {"content": [], "reasoning": []}

                def emit(kind, val):
                    if kind in parts:
                        parts[kind].append(val)

                try:
                    res = server.generate(oai, emit, self.gone)
                    if res["finish"] == "cancelled":
                        print("client went away: generation stopped", flush=True)
                        return
                except Exception as e:
                    return self._json(500, {"type": "error", "error": {"type": "api_error", "message": str(e)}})

                blocks = []
                if parts["reasoning"]:
                    blocks.append({"type": "thinking", "thinking": "".join(parts["reasoning"])})
                text = "".join(parts["content"])
                if text:
                    blocks.append({"type": "text", "text": text})
                for tc in res["tool_calls"]:
                    fn = tc.get("function", {})
                    try:
                        inp = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        inp = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc.get("id") or ("toolu_" + uuid.uuid4().hex[:24]),
                        "name": fn.get("name", ""),
                        "input": inp,
                    })
                if not blocks:
                    blocks.append({"type": "text", "text": ""})
                t = res["timing"]
                self._json(200, {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": blocks,
                    "stop_reason": _map_stop_reason(res["finish"]),
                    "stop_sequence": None,
                    "usage": {"input_tokens": t["prompt_tokens"], "output_tokens": t["completion_tokens"]},
                })

    return CombinedHandler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=str(BUILD_DIR / "inkling.dll"))
    ap.add_argument("--assets", default=None)
    ap.add_argument("--n-ctx", type=int, default=262144)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--kv-bits", type=int, default=4, choices=(16, 8, 4))
    ap.add_argument("--host-kv", action="store_true", default=False)
    ap.add_argument("--stash-ram-gb", type=float, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--name", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--spec-copy", action="store_true", default=True)
    ap.add_argument("--no-spec-copy", action="store_false", dest="spec_copy")
    ap.add_argument("--spec-dspark", default=None)
    ap.add_argument("--spec-dflash2", default=None)
    ap.add_argument("--no-spec-dflash2", action="store_true", default=True)
    ap.add_argument("--spec-draft-k", type=int, default=3)
    ap.add_argument("--spec-min-match", type=int, default=8)
    args = ap.parse_args()
    if args.host_kv:
        os.environ["Q4_HOST_KV"] = "1"

    server = ink.Server(args)

    # Trim transient GGUF file-mapping working set on Windows after weights are loaded into pinned/VRAM buffers
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            psapi.EmptyWorkingSet.restype = ctypes.c_bool
            psapi.EmptyWorkingSet(k32.GetCurrentProcess())
        except Exception:
            pass

    class Quiet(ThreadingHTTPServer):
        allow_reuse_address = True

        def handle_error(self, request, client_address):
            if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
                return
            super().handle_error(request, client_address)

    httpd = Quiet((args.host, args.port), make_combined_handler(server))
    kv_mode = "host-RAM" if os.environ.get("Q4_HOST_KV", "0") not in ("", "0") else "VRAM"
    print(f"ArcAngel Native Windows server listening on http://{args.host}:{args.port} (ctx={args.n_ctx}, kv={args.kv_bits}-bit {kv_mode})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
