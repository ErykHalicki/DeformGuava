"""OpenAI-compatible chat server for Qwen3.5-based guava checkpoints, with request batching: concurrent greedy requests
are gathered for a short window and generated together (left padding). Requests with temperature > 0, and every
request with --max-batch 1, are generated one at a time. Replies are the raw decoded completion.

    .venv-vlm/bin/python -m deform_guava.serve.vlm --model AIcell/guava-v13b-qwen3.5-4b --revision <sha> --port 8000

Implements GET /v1/models, GET /stats and POST /v1/chat/completions (non-streaming) with image_url data-URL content
parts, matching what deform_guava.agent.engine.episode sends. --offload-lock shares the GPU with the SAM3 server
(deform_guava.serve.gpu_swap).
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from deform_guava.serve.gpu_swap import GpuLease, NoLease, Swappable

STATE = {}
JOBS: queue.Queue = queue.Queue()
STATS = {"requests": 0, "batches": 0, "generate_seconds": 0.0}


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
    finish = "stop" if len(new) and int(new[-1]) in eos_ids(model) or len(new) < kw["max_new_tokens"] else "length"
    print(f"gen prompt={n_in} completion={len(new)} {time.time() - t:.1f}s", flush=True)
    return response(text, finish, n_in, int(len(new)))


class Job:
    def __init__(self, req):
        self.req, self.out, self.err, self.done = req, None, None, threading.Event()


def eos_ids(model) -> set[int]:
    e = model.generation_config.eos_token_id
    return {e} if isinstance(e, int) else set(e or [])


def response(text, finish, n_in, n_out):
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
        "model": STATE["name"],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
    }


def split_completion(new: list[int], eos: set[int], max_new: int) -> tuple[list[int], str]:
    """One row of a batched generate, cut to what an unbatched generate of this request returns."""
    new = new[:max_new]
    for j, t in enumerate(new):
        if t in eos:
            return new[:j + 1], "stop"
    return new, "stop" if len(new) < max_new else "length"


def fits(tokens: int, budget) -> bool:
    """Whether a batch of ``tokens`` padded prompt tokens fits the token cap and the free GPU memory (the GPU may be
    shared, so this is measured per batch)."""
    max_tokens, mb_per_token = budget
    if tokens > max_tokens:
        return False
    if not torch.cuda.is_available():
        return True
    free, _ = torch.cuda.mem_get_info()
    free += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return tokens * mb_per_token * 2**20 < free


def split(reqs, budget):
    h = len(reqs) // 2
    return generate_batch(reqs[:h], budget) + generate_batch(reqs[h:], budget)


def generate_batch(reqs, budget):
    proc, model = STATE["processor"], STATE["model"]
    proc.tokenizer.padding_side = "left"
    inputs = proc.apply_chat_template([convert(r["messages"]) for r in reqs], tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors="pt", padding=True).to(model.device)
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(model.dtype)
    n_pad = inputs["input_ids"].shape[1]
    if len(reqs) > 1 and not fits(n_pad * len(reqs), budget):
        del inputs
        return split(reqs, budget)
    if len(reqs) == 1:
        del inputs
        return [generate(reqs[0])]
    max_new = [int(r.get("max_tokens") or 2048) for r in reqs]
    n_in = inputs["attention_mask"].sum(1).tolist()
    t = time.time()
    out = None
    try:
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max(max_new), do_sample=False)
    except torch.cuda.OutOfMemoryError:
        pass
    if out is None:
        del inputs
        gc.collect()
        torch.cuda.empty_cache()
        print(f"gen batch={len(reqs)} prompt={n_pad} out of memory, splitting", flush=True)
        return split(reqs, budget)
    rows = out[:, n_pad:].cpu().tolist()
    del out, inputs
    torch.cuda.empty_cache()
    eos = eos_ids(model)
    bodies = []
    for row, m, n in zip(rows, max_new, n_in):
        new, finish = split_completion(row, eos, m)
        text = proc.tokenizer.decode(new, skip_special_tokens=True)
        bodies.append(response(text, finish, int(n), len(new)))
    print(f"gen batch={len(reqs)} prompt={n_in} completion={[b['usage']['completion_tokens'] for b in bodies]} "
          f"{time.time() - t:.1f}s", flush=True)
    return bodies


def greedy(req) -> bool:
    return float(req.get("temperature") or 0.0) == 0.0


def scheduler(window: float, max_batch: int, budget: int):
    while True:
        jobs = [JOBS.get()]
        if greedy(jobs[0].req):
            deadline = time.time() + window
            while len(jobs) < max_batch:
                left = deadline - time.time()
                if left <= 0:
                    break
                try:
                    j = JOBS.get(timeout=left)
                except queue.Empty:
                    break
                if greedy(j.req):
                    jobs.append(j)
                else:
                    JOBS.put(j)
                    break
        try:
            with STATE["lease"].use():
                t = time.time()
                if len(jobs) == 1:
                    bodies = [generate(jobs[0].req)]
                else:
                    bodies = generate_batch([j.req for j in jobs], budget)
                STATS["generate_seconds"] += time.time() - t
                STATS["requests"] += len(jobs)
                STATS["batches"] += 1
            for j, b in zip(jobs, bodies):
                j.out = b
        except Exception as e:
            import traceback
            traceback.print_exc()
            for j in jobs:
                j.err = e
        for j in jobs:
            j.done.set()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.rstrip("/") == "/stats":
            lease = STATE["lease"]
            return self._send(200, dict(STATS, swaps=lease.swaps, load_seconds=lease.load_seconds,
                                        evict_seconds=lease.evict_seconds))
        if self.path.rstrip("/") in ("/v1/models", "/health"):
            return self._send(200, {"object": "list", "data": [{"id": STATE["name"], "object": "model",
                                                                 "owned_by": "local"}]})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._send(404, {"error": "not found"})
        job = Job(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        JOBS.put(job)
        job.done.wait()
        if job.err is not None:
            return self._send(500, {"error": {"message": f"{type(job.err).__name__}: {job.err}"}})
        self._send(200, job.out)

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
    ap.add_argument("--window", type=float, default=0.2, help="seconds to wait for more requests after the first")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=24000,
                    help="split a gathered batch while batch size x padded prompt length exceeds this")
    ap.add_argument("--mb-per-token", type=float, default=0.3,
                    help="estimated peak GPU memory per padded prompt token while generating; a batch is split "
                         "while its estimate exceeds the free GPU memory")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--offload-lock", default=None,
                    help="lock file shared with the other model server on this GPU; the weights then wait in pinned "
                         "CPU memory while the other server holds the GPU")
    a = ap.parse_args()
    t = time.time()
    STATE["name"] = a.served_name or a.model
    STATE["processor"] = AutoProcessor.from_pretrained(a.model, revision=a.revision)
    swap = []
    STATE["lease"] = NoLease() if a.offload_lock is None else GpuLease(
        a.offload_lock, "vlm", lambda: swap and swap[0].load(), lambda: swap[0].evict())
    with STATE["lease"].use():
        STATE["model"] = AutoModelForImageTextToText.from_pretrained(
            a.model, revision=a.revision, dtype=getattr(torch, a.dtype), device_map=a.device,
            attn_implementation="sdpa").eval()
        stop_at_turn_end(STATE["model"], STATE["processor"])
        if a.offload_lock is not None:
            swap.append(Swappable(STATE["model"]))
    print(f"loaded {a.model} in {time.time() - t:.0f}s, batching up to {a.max_batch} within {a.window}s", flush=True)
    threading.Thread(target=scheduler, args=(a.window, a.max_batch, (a.max_batch_tokens, a.mb_per_token)), daemon=True).start()
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
