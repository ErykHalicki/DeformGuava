"""Run an evaluation from a placement layout: model servers and batched sim workers on the GPUs the layout names.

    python -m deform_guava.eval.launch configs/layouts/example.yaml

Layout (YAML):
    out: outputs/guava/batch                 # OUT/<task>/trial_XX, read by deform_guava.eval.results
    tasks: {genesis_separate_ropes: 10, genesis_fold_tshirt: [0, 3]}   # a count, or a list of trial indices
    mode: auto                               # lockstep | free | exact; auto = lockstep when VLM and SAM3 swap a GPU
    eval: {harness: guava,                   # guava (tool calls) | code (Python against every arm of the task's rig)
           max_actions: 30, max_decisions: 30, record_video: true, camera: frontview, size: 512, settle: 20,
           video_size: 256, video_fps: 5,   # size: model camera; video_size: separate video camera (omit = reuse it)
           backdrop: auto,                   # HDRI behind the scene: auto = one per seed, a name pins it, none = plain room
           cameras: [frontview, left_wrist], # code harness: the cameras the model sees (omit = camera + wrist ones)
           rig: franka,                      # code harness: the rig (omit = the task's own; guava runs on franka)
           oracle: false}                    # oracle: scripted tool calls from deform_guava.demos.oracle (guava)
    sim:                                     # one batched sim process per entry (device: cpu for logic tests)
      - {device: 0, n_envs: 6, pool_procs: 1}         # pool_procs: eval.run processes for tasks that cannot batch
      - {device: 1, worlds: cpu, n_envs: 8}           # worlds: cpu = n_envs single-core CPU worlds, one per trial,
                                                      # rendering on the device; tasks with particles stay batched on it
    vlm: {device: 0, offload: auto, gb: 13.5, port: 8000, max_batch: 16}       # a guava checkpoint served here, or
        # {url: https://host/v1, model: name, api_key_env: NAME}   the checkpoint served elsewhere (key optional), or
        # {llamacpp: {model: x.gguf, args: [...], threads: 4, server: path}, device: 0, port: 8093, model: alias}
        #                                         a GGUF model in a llama.cpp server started here (server defaults to
        #                                         .cache/llama.cpp/build/bin/llama-server, else llama-server on PATH);
        #                                         for url and llamacpp, native_tools: true sends the tool schema through
        #                                         the server's API and sampling: {temperature: 0.6, top_k: 20} overrides
        #                                         its sampling, or
        # {provider: openrouter, model: anthropic/claude-opus-5.5}  a hosted model (openrouter | openai | nvidia);
        #                                         reasoning_effort: minimal | low | medium | high (default: provider's)
        #                                         pin_provider: one OpenRouter provider for all calls (shared cache)
        #                                         url and api_key_env override the provider's endpoint and key variable
    sam3: {device: 0, offload: auto, gb: 3.5, port: 8114}                      # or {url: http://host:8114}
    sim_gb: {base: 0.8, per_env: 0.3}        # sim memory estimate used by offload: auto

Devices are indices (default 0) into the GPUs this process can see, in PCI bus order (nvidia-smi order); every child
gets CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES of its one GPU. When the VLM and SAM3 are local on the
same GPU and do not fit next to each other (offload: auto) or offload: on, they share it through a lock file
(deform_guava.serve.gpu_swap): whichever model is not in use waits in pinned CPU memory. API keys are read from the environment
(OPENROUTER_API_KEY, OPENAI_API_KEY or api_key_env) and are never written to the outputs.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import yaml

from deform_guava import REPO as ROOT
from deform_guava.agent.llm.provider_settings import DEFAULTS as PROVIDERS

PY_SIM = ROOT / ".venv/bin/python"
PY_VLM = ROOT / ".venv-vlm/bin/python"
PY_SAM3 = ROOT / ".venv-sam3/bin/python"
VLM_REVISION = "19a8c77544cf7c161966f49bbb2654b85c6b2fa3"
DEFAULT_MODEL = "AIcell/guava-v13b-qwen3.5-4b"


def visible_gpus() -> list[dict]:
    """The GPUs this process can see, in PCI bus order: name, total GB and the CUDA_VISIBLE_DEVICES entry for each."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,pci.bus_id", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    gpus = [dict(zip(("index", "name", "mib", "bus"), (x.strip() for x in line.split(","))))
            for line in out.strip().splitlines() if line.count(",") == 3]
    gpus.sort(key=lambda g: g["bus"])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip():
        entries = [v.strip() for v in visible.split(",")]
        if len(entries) == len(gpus):
            ids = entries
        else:
            gpus = [g for g in gpus if g["index"] in entries or g["bus"] in entries]
            ids = [g["index"] for g in gpus]
    else:
        ids = [str(k) for k in range(len(gpus))]
    return [dict(g, cuda=i, gb=int(g["mib"]) / 1024) for g, i in zip(gpus, ids)]


def find_gpu(gpus, device) -> dict:
    i = int(device)
    if not 0 <= i < len(gpus):
        raise SystemExit(f"GPU {device!r} is not visible: {[g['name'] for g in gpus]}")
    return gpus[i]


def wait_http(url, proc, name, timeout=1800):
    t = time.time()
    while time.time() - t < timeout:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"{name} server exited with {proc.returncode}")
        try:
            urllib.request.urlopen(url, timeout=5).read()
            return
        except Exception:
            time.sleep(5)
    raise SystemExit(f"{name} server not up after {timeout}s")


def get_json(url):
    try:
        return json.loads(urllib.request.urlopen(url, timeout=10).read())
    except Exception as e:
        return {"error": str(e)}


def gpu_env(g):
    return dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="" if g is None else g["cuda"])


def sim_gpu(gpus, s):
    return None if s.get("device", 0) == "cpu" else find_gpu(gpus, s.get("device", 0))


def main():
    layout = yaml.safe_load(Path(sys.argv[1]).read_text())
    out = Path(layout.get("out", "outputs/guava/batch"))
    if not out.is_absolute():
        out = ROOT / out
    logs = out / "_launch"
    logs.mkdir(parents=True, exist_ok=True)
    gpus = visible_gpus()
    vlm, sam3 = layout.get("vlm", {}), layout.get("sam3", {})
    sims = layout["sim"]
    sim_gb = layout.get("sim_gb", {"base": 0.8, "per_env": 0.3})

    provider = vlm.get("provider")
    if provider:
        if "model" not in vlm:
            raise SystemExit("vlm.provider needs vlm.model")
        endpoint, key_env = PROVIDERS[provider][:2]
        vlm = dict(vlm, url=vlm.get("url", endpoint), api_key_env=vlm.get("api_key_env", key_env))
    key_env = vlm.get("api_key_env")
    if key_env and not os.environ.get(key_env):
        raise SystemExit(f"{key_env} is not set in this environment")
    llamacpp = vlm.get("llamacpp")
    if llamacpp and "model" not in vlm:
        raise SystemExit("vlm.llamacpp needs vlm.model (the name the server answers to)")
    shared = "url" not in vlm and not llamacpp and "url" not in sam3 and \
        find_gpu(gpus, vlm.get("device", 0))["cuda"] == find_gpu(gpus, sam3.get("device", 0))["cuda"]
    offload = False
    if shared:
        g = find_gpu(gpus, vlm.get("device", 0))
        need = vlm.get("gb", 13.5) + sam3.get("gb", 3.5) + sum(
            sim_gb["base"] + sim_gb["per_env"] * s["n_envs"] for s in sims if sim_gpu(gpus, s) is g)
        mode = str(vlm.get("offload", sam3.get("offload", "auto"))).lower()
        offload = mode in ("on", "true", "1") or (mode == "auto" and need > 0.95 * g["gb"])
        print(f"VLM and SAM3 on {g['name']}: need ~{need:.1f} of {g['gb']:.1f} GB -> "
              f"{'swap through pinned CPU memory' if offload else 'both resident'}", flush=True)
    mode = layout.get("mode", "auto")
    if mode == "auto":
        mode = "lockstep" if offload else "free"
    lock = str(logs / f"gpu_{os.getpid()}.lock") if offload else None

    procs = []

    def stop(*_):
        for p in procs:
            if p.poll() is None:
                p.terminate()
        sys.exit(143)

    signal.signal(signal.SIGTERM, stop)
    hf = dict(HF_HUB_CACHE=str(ROOT / ".cache/hf/hub"), HF_HUB_OFFLINE="1",
              PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if "url" in sam3:
        sam3_url, sam3_proc = sam3["url"].rstrip("/"), None
    else:
        port = sam3.get("port", 8114)
        sam3_url = f"http://127.0.0.1:{port}"
        cmd = [str(PY_SAM3), "-u", "-m", "deform_guava.serve.sam3", "--port", str(port)]
        if lock:
            cmd += ["--offload-lock", lock]
        env = dict(gpu_env(find_gpu(gpus, sam3.get("device", 0))), **hf)
        sam3_proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(logs / "sam3.log", "w"),
                                     stderr=subprocess.STDOUT)
        procs.append(sam3_proc)
        wait_http(sam3_url + "/health", sam3_proc, "SAM3")
    if "url" in vlm:
        vlm_url, vlm_proc = vlm["url"].rstrip("/"), None
    elif llamacpp:
        port = vlm.get("port", 8000)
        vlm_url = f"http://127.0.0.1:{port}/v1"
        server = llamacpp.get("server") or next(
            (str(b) for b in [ROOT / ".cache/llama.cpp/build/bin/llama-server"] if b.exists()), "llama-server")
        cmd = [server, "-m", llamacpp["model"], *map(str, llamacpp.get("args", [])), "--alias", vlm["model"],
               "-t", str(llamacpp.get("threads", 4)), "--jinja", "--host", "127.0.0.1", "--port", str(port)]
        llama_proc = subprocess.Popen(cmd, cwd=ROOT, env=gpu_env(find_gpu(gpus, vlm.get("device", 0))),
                                      stdout=open(logs / "llama-server.log", "w"), stderr=subprocess.STDOUT)
        procs.append(llama_proc)
        wait_http(f"http://127.0.0.1:{port}/health", llama_proc, "llama.cpp")
        vlm_proc = None
    else:
        port = vlm.get("port", 8000)
        vlm_url = f"http://127.0.0.1:{port}/v1"
        cmd = [str(PY_VLM), "-u", "-m", "deform_guava.serve.vlm", "--port", str(port),
               "--model", vlm.get("model", DEFAULT_MODEL), "--revision", vlm.get("revision", VLM_REVISION),
               "--max-batch", str(vlm.get("max_batch", 16)), "--window", str(vlm.get("window", 0.2)),
               "--max-batch-tokens", str(vlm.get("max_batch_tokens", 24000)),
               "--mb-per-token", str(vlm.get("mb_per_token", 0.3))]
        if lock:
            cmd += ["--offload-lock", lock]
        vlm_proc = subprocess.Popen(cmd, cwd=ROOT, env=dict(gpu_env(find_gpu(gpus, vlm.get("device", 0))), **hf),
                                    stdout=open(logs / "vlm.log", "w"), stderr=subprocess.STDOUT)
        procs.append(vlm_proc)
        wait_http(vlm_url + "/models", vlm_proc, "VLM")
    print(f"{time.strftime('%T')} servers up: VLM {vlm_url} ({vlm.get('model', DEFAULT_MODEL)}), SAM3 {sam3_url}, "
          f"mode {mode}", flush=True)

    ev = layout.get("eval", {})
    common = ["--harness", ev.get("harness", "guava"),
              "--mode", mode, "--vlm-url", vlm_url, "--sam3-url", sam3_url, "--model", vlm.get("model", DEFAULT_MODEL),
              "--max-actions", str(ev.get("max_actions", 30)), "--max-decisions", str(ev.get("max_decisions", 30)),
              "--camera", ev.get("camera", "frontview"), "--size", str(ev.get("size", 512)),
              "--backdrop", ev.get("backdrop", "auto") or "none",
              "--settle", str(ev.get("settle", 20)), "--video-fps", str(ev.get("video_fps", 20)),
              "--output-dir", str(out)] + (["--record-video"] if ev.get("record_video", True) else []) + \
        (["--oracle"] if ev.get("oracle") else []) + \
        (["--video-size", str(ev["video_size"])] if ev.get("video_size") else []) + \
        (["--provider", provider] if provider else []) + (["--api-key-env", key_env] if key_env else []) + \
        [x for k in ("reasoning_effort", "pin_provider") if vlm.get(k)
         for x in ("--" + k.replace("_", "-"), str(vlm[k]))] + \
        (["--native-tools"] if vlm.get("native_tools") else []) + \
        (["--sampling", json.dumps(vlm["sampling"])] if vlm.get("sampling") else [])
    if "system_prompt" in ev:
        common += ["--system-prompt", ev["system_prompt"]]
    if ev.get("cameras"):
        common += ["--cameras", *ev["cameras"]]
    if ev.get("rig"):
        common += ["--rig", ev["rig"]]
    tasks = layout["tasks"]
    t0 = time.time()

    def worker(w, s):
        g = sim_gpu(gpus, s)
        for task, n in tasks.items():
            which = ["--trial-ids", *map(str, n)] if isinstance(n, list) else ["--trials", str(n)]
            cmd = [str(PY_SIM), "-u", "-m", "deform_guava.eval.batch", "--task", task, *which,
                   "--batch", str(s["n_envs"]), "--pool-procs", str(s.get("pool_procs", 1))] + common
            if g is None:
                cmd.append("--cpu")
            if s.get("worlds") == "cpu":
                cmd.append("--cpu-worlds")
            print(f"{time.strftime('%T')} sim{w} ({'cpu' if g is None else g['name']}, {s['n_envs']} envs) {task}",
                  flush=True)
            with open(logs / f"sim{w}_{task}.log", "a") as log:
                p = subprocess.Popen(cmd, cwd=ROOT, env=dict(gpu_env(g), PYOPENGL_PLATFORM="egl"),
                                     stdout=log, stderr=subprocess.STDOUT)
                procs.append(p)
                p.wait()
            print(f"{time.strftime('%T')} sim{w} {task} exit {p.returncode}", flush=True)

    threads = [threading.Thread(target=worker, args=(w, s)) for w, s in enumerate(sims)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.time() - t0
    decisions = 0
    for task in tasks:
        for d in (out / task).glob("trial_*/run/summary.json"):
            if d.stat().st_mtime >= t0:
                decisions += sum(r.get("decisions", 0) for r in json.loads(d.read_text()))
    stats = {"layout": layout, "mode": mode, "offload": offload, "wall_seconds": wall, "decisions": decisions,
             "decisions_per_minute": decisions / (wall / 60),
             "vlm_stats": get_json(vlm_url.rsplit("/v1", 1)[0] + "/stats") if vlm_proc else None,
             "sam3_stats": get_json(sam3_url + "/stats") if sam3_proc else None}
    (logs / f"launch_{os.getpid()}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "layout"}), flush=True)
    for p in procs:
        if p.poll() is None:
            p.terminate()
    subprocess.run([str(PY_SIM), "-m", "deform_guava.eval.results", str(out)])


if __name__ == "__main__":
    main()
