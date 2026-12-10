"""Time-share one GPU between model servers in separate processes (e.g. the VLM and SAM3 on one card).

Each server wraps its model in ``Swappable`` (pinned CPU copies of every parameter and buffer) and runs inference
inside ``lease.use()``. A lease is an exclusive flock on a shared lock file: the holder keeps its weights on the GPU
until another server asks for the GPU (by creating ``<lock>.want.<name>``) and the holder is idle, then it moves its
weights back to the pinned copies, empties the CUDA cache and releases the lock.
"""
from __future__ import annotations

import fcntl
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path


class Swappable:
    def __init__(self, module, device="cuda"):
        import torch
        self.torch, self.device = torch, device
        self.slots = []
        seen = set()
        for m in module.modules():
            for kind, table in (("p", m._parameters), ("b", m._buffers)):
                for name, t in table.items():
                    if t is None or id(t) in seen:
                        continue
                    seen.add(id(t))
                    host = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
                    host.copy_(t.data if kind == "p" else t)
                    self.slots.append((m, kind, name, t, host))
        self.bytes = sum(h.numel() * h.element_size() for *_, h in self.slots)
        self.on_gpu = all(t.device.type == "cuda" for _, _, _, t, _ in self.slots)

    def evict(self):
        for m, kind, name, t, host in self.slots:
            if kind == "p":
                t.data = host
            else:
                m._buffers[name] = host
        self.on_gpu = False
        self.torch.cuda.empty_cache()

    def load(self):
        for m, kind, name, t, host in self.slots:
            x = host.to(self.device, non_blocking=True)
            if kind == "p":
                t.data = x
            else:
                m._buffers[name] = x
        self.torch.cuda.synchronize()
        self.on_gpu = True


class GpuLease:
    def __init__(self, path, name, load, evict, poll=0.05, min_idle=0.3, max_hold=2.0):
        self.path, self.name = Path(path), name
        self.want = Path(f"{path}.want.{name}")
        self._load, self._evict, self.poll, self.min_idle = load, evict, poll, min_idle
        self.max_hold, self.last_used, self.acquired = max_hold, 0.0, 0.0
        self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        self.mutex = threading.Lock()
        self.held, self.busy = False, 0
        self.swaps, self.load_seconds, self.evict_seconds = 0, 0.0, 0.0
        threading.Thread(target=self._watch, daemon=True).start()

    def _others_want(self):
        return any(p != self.want for p in self.path.parent.glob(self.path.name + ".want.*"))

    def acquire(self):
        if self.held:
            return
        self.want.touch()
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX)
        finally:
            self.want.unlink(missing_ok=True)
        t = time.time()
        self._load()
        self.load_seconds += time.time() - t
        self.swaps += 1
        self.held, self.acquired = True, time.time()
        print(f"[lease] {self.name} loaded in {time.time() - t:.2f}s", flush=True)

    def release(self):
        if not self.held:
            return
        t = time.time()
        self._evict()
        self.evict_seconds += time.time() - t
        self.held = False
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        print(f"[lease] {self.name} evicted in {time.time() - t:.2f}s", flush=True)

    def _watch(self):
        while True:
            time.sleep(self.poll)
            with self.mutex:
                now = time.time()
                idle = now - self.last_used > self.min_idle or now - self.acquired > self.max_hold
                if self.held and not self.busy and idle and self._others_want():
                    self.release()

    @contextmanager
    def use(self):
        with self.mutex:
            self.busy += 1
            try:
                self.acquire()
            except BaseException:
                self.busy -= 1
                raise
        try:
            yield
        finally:
            with self.mutex:
                self.busy -= 1
                self.last_used = time.time()


class NoLease:
    swaps, load_seconds, evict_seconds = 0, 0.0, 0.0

    @contextmanager
    def use(self):
        yield
