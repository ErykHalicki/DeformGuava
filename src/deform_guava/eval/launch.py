"""Run a guava evaluation from a placement layout: model servers and batched sim workers on the GPUs the layout names.

    python -m deform_guava.eval.launch configs/layouts/2060_sim_v100_models.yaml
    bash scripts/launch.sh configs/layouts/2060_sim_v100_models.yaml      # the same through sbatch

Layout (YAML):
    out: outputs/guava/batch                 # OUT/<task>/trial_XX, read by deform_guava.eval.results
    tasks: {genesis_separate_ropes: 10, genesis_fold_tshirt: [0, 3]}   # a count, or a list of trial indices
    mode: auto                               # lockstep | free | exact; auto = lockstep when VLM and SAM3 swap a GPU
    eval: {max_actions: 30, max_decisions: 30, record_video: true, camera: frontview, size: 512, settle: 20,
           video_size: 256, video_fps: 5,   # size: model camera; video_size: separate video camera (omit = reuse it)
           oracle: false}                    # oracle: scripted tool calls from deform_guava.demos.oracle
    sim:                                     # one batched sim process per entry (device: cpu for logic tests)
      - {device: rtx2060, n_envs: 6, pool_procs: 1}   # pool_procs: eval.run processes for tasks that cannot batch
      - {device: v100, worlds: cpu, n_envs: 8}        # worlds: cpu = n_envs single-core CPU worlds, one per trial,
                                                      # rendering on the device; tasks with particles stay batched on it
    vlm: {device: v100, offload: auto, gb: 13.5, port: 8000, max_batch: 16}    # a guava checkpoint served here, or
        # {url: https://host/v1, model: name, api_key_env: NAME}   the checkpoint served elsewhere (key optional), or
        # {provider: openrouter, model: anthropic/claude-opus-5.5}  a hosted general model (openrouter | openai);
        #                                         reasoning_effort: minimal | low | medium | high (default: provider's)
        #                                         pin_provider: one OpenRouter provider for all calls (shared cache)
        #                                         url and api_key_env override the provider's endpoint and key variable
    sam3: {device: v100, offload: auto, gb: 3.5, port: 8114}                   # or {url: http://host:8114}
    sim_gb: {base: 0.8, per_env: 0.3}        # sim memory estimate used by offload: auto

Devices are GPU name substrings (rtx2060, v100) matched in PCI bus order among the GPUs this process can see; every
child gets CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES of its one GPU. When the VLM and SAM3 are local on the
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


def find_gpu(gpus, device: str) -> dict:
    key = device.lower().replace("rtx", "").replace("tesla", "").strip()
    hits = [g for g in gpus if key in g["name"].lower()]
    if not hits:
        raise SystemExit(f"no visible GPU matches {device!r}: {[g['name'] for g in gpus]}")
    return hits[0]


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
    return None if s["device"] == "cpu" else find_gpu(gpus, s["device"])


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
    shared = "url" not in vlm and "url" not in sam3 and \
        find_gpu(gpus, vlm["device"])["cuda"] == find_gpu(gpus, sam3["device"])["cuda"]
    offload = False
    if shared:
        g = find_gpu(gpus, vlm["device"])
        need = vlm.get("gb", 13.5) + sam3.get("gb", 3.5) + sum(
            sim_gb["base"] + sim_gb["per_env"] * s["n_envs"] for s in sims if sim_gpu(gpus, s) is g)
        mode = str(vlm.get("offload", sam3.get("offload", "auto"))).lower()
        offload = mode in ("on", "true", "1") or (mode == "auto" and need > 0.95 * g["gb"])
        print(f"VLM and SAM3 on {g['name']}: need ~{need:.1f} of {g['gb']:.1f} GB -> "
              f"{'swap through pinned CPU memory' if offload else 'both resident'}", flush=True)
    mode = layout.get("mode", "auto")
    if mode == "auto":
        mode = "lockstep" if offload else "free"
    lock = str(logs / f"gpu_{os.environ.get('SLURM_JOB_ID', os.getpid())}.lock") if offload else None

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
        cmd = [str(PY_SAM3), "-u", "-m", "deform_guava.serve.sam3_swap", "--port", str(port)]
        if lock:
            cmd += ["--offload-lock", lock]
        env = dict(gpu_env(find_gpu(gpus, sam3["device"])), **hf)
        sam3_proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(logs / "sam3.log", "w"),
                                     stderr=subprocess.STDOUT)
        procs.append(sam3_proc)
        wait_http(sam3_url + "/health", sam3_proc, "SAM3")
    if "url" in vlm:
        vlm_url, vlm_proc = vlm["url"].rstrip("/"), None
    else:
        port = vlm.get("port", 8000)
        vlm_url = f"http://127.0.0.1:{port}/v1"
        cmd = [str(PY_VLM), "-u", "-m", "deform_guava.serve.vlm_batch", "--port", str(port),
               "--model", vlm.get("model", DEFAULT_MODEL), "--revision", vlm.get("revision", VLM_REVISION),
               "--max-batch", str(vlm.get("max_batch", 16)), "--window", str(vlm.get("window", 0.2)),
               "--max-batch-tokens", str(vlm.get("max_batch_tokens", 24000)),
               "--mb-per-token", str(vlm.get("mb_per_token", 0.3))]
        if lock:
            cmd += ["--offload-lock", lock]
        vlm_proc = subprocess.Popen(cmd, cwd=ROOT, env=dict(gpu_env(find_gpu(gpus, vlm["device"])), **hf),
                                    stdout=open(logs / "vlm.log", "w"), stderr=subprocess.STDOUT)
        procs.append(vlm_proc)
        wait_http(vlm_url + "/models", vlm_proc, "VLM")
    print(f"{time.strftime('%T')} servers up: VLM {vlm_url} ({vlm.get('model', DEFAULT_MODEL)}), SAM3 {sam3_url}, "
          f"mode {mode}", flush=True)

    ev = layout.get("eval", {})
    common = ["--mode", mode, "--vlm-url", vlm_url, "--sam3-url", sam3_url, "--model", vlm.get("model", DEFAULT_MODEL),
              "--max-actions", str(ev.get("max_actions", 30)), "--max-decisions", str(ev.get("max_decisions", 30)),
              "--camera", ev.get("camera", "frontview"), "--size", str(ev.get("size", 512)),
              "--settle", str(ev.get("settle", 20)), "--video-fps", str(ev.get("video_fps", 20)),
              "--output-dir", str(out)] + (["--record-video"] if ev.get("record_video", True) else []) + \
        (["--oracle"] if ev.get("oracle") else []) + \
        (["--video-size", str(ev["video_size"])] if ev.get("video_size") else []) + \
        (["--provider", provider] if provider else []) + (["--api-key-env", key_env] if key_env else []) + \
        [x for k in ("reasoning_effort", "pin_provider") if vlm.get(k)
         for x in ("--" + k.replace("_", "-"), str(vlm[k]))]
    if "system_prompt" in ev:
        common += ["--system-prompt", ev["system_prompt"]]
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
    (logs / f"launch_{os.environ.get('SLURM_JOB_ID', os.getpid())}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k != "layout"}), flush=True)
    for p in procs:
        if p.poll() is None:
            p.terminate()
    subprocess.run([str(PY_SIM), "-m", "deform_guava.eval.results", str(out)])


if __name__ == "__main__":
    main()
