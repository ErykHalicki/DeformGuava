"""Minimal OpenAI-compatible chat server for Qwen3.5-based Guava checkpoints on GPUs vLLM no longer supports (V100).

    .venv-vlm/bin/python -m deform_guava.serve.vlm --model AIcell/guava-v13b-qwen3.5-4b --revision <sha> --port 8000

Implements GET /v1/models and POST /v1/chat/completions (non-streaming, greedy when temperature == 0) with
image_url data-URL content parts, matching what deform_guava.agent.engine.episode sends.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

STATE = {}
LOCK = threading.Lock()


def load_image(url: str) -> Image.Image:
    data = url.split(",", 1)[1] if url.startswith("data:") else url
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def convert(messages):
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            parts = [{"type": "text", "text": c}]
        else:
            parts = []
            for p in c or []:
                if p.get("type") == "image_url":
                    parts.append({"type": "image", "image": load_image(p["image_url"]["url"])})
                elif p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
        out.append({"role": m["role"], "content": parts})
    return out


def stop_at_turn_end(model, processor):
    """Stop generation at the chat template's end-of-turn token as well as the model's EOS; checkpoints without a
    generation_config.json only list <|endoftext|>, so chat replies would otherwise run on into invented turns."""
    e = model.generation_config.eos_token_id
    ids = {e} if isinstance(e, int) else set(e or [])
    ids.add(processor.tokenizer.eos_token_id)
    model.generation_config.eos_token_id = sorted(i for i in ids if i is not None)


def generate(req):
    proc, model = STATE["processor"], STATE["model"]
    msgs = convert(req["messages"])
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(model.dtype)
    temp = float(req.get("temperature") or 0.0)
    kw = dict(max_new_tokens=int(req.get("max_tokens") or 2048), do_sample=temp > 0)
    if temp > 0:
        kw.update(temperature=temp, top_p=float(req.get("top_p", 1.0)))
    n_in = inputs["input_ids"].shape[1]
    t = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, **kw)
    new = out[0, n_in:].cpu()
    del out, inputs
    torch.cuda.empty_cache()
    text = proc.tokenizer.decode(new, skip_special_tokens=True)
    eos = {model.generation_config.eos_token_id} if isinstance(model.generation_config.eos_token_id, int) \
        else set(model.generation_config.eos_token_id or [])
    finish = "stop" if len(new) and int(new[-1]) in eos or len(new) < kw["max_new_tokens"] else "length"
    print(f"gen prompt={n_in} completion={len(new)} {time.time() - t:.1f}s", flush=True)
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
        "model": STATE["name"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": n_in, "completion_tokens": int(len(new)), "total_tokens": n_in + int(len(new))},
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/health"):
            self._send(200, {"object": "list", "data": [{"id": STATE["name"], "object": "model", "owned_by": "local"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._send(404, {"error": "not found"})
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            with LOCK:
                body = generate(req)
            self._send(200, body)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"}})

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="AIcell/guava-v13b-qwen3.5-4b")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--served-name", default=None)
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    t = time.time()
    STATE["name"] = a.served_name or a.model
    STATE["processor"] = AutoProcessor.from_pretrained(a.model, revision=a.revision)
    STATE["model"] = AutoModelForImageTextToText.from_pretrained(
        a.model, revision=a.revision, dtype=getattr(torch, a.dtype), device_map="cuda", attn_implementation="sdpa").eval()
    stop_at_turn_end(STATE["model"], STATE["processor"])
    print(f"loaded {a.model} in {time.time() - t:.0f}s on {torch.cuda.get_device_name()}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
