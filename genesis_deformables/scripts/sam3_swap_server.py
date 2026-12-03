"""sam3_server_v100.py that can share its GPU with another model server (see gpu_swap.py), plus GET /stats.

    cd guava-release && PYTHONPATH=. .venv-sam3/bin/python <repo>/genesis_deformables/scripts/sam3_swap_server.py \
        --port 8114 --offload-lock /tmp/v100.lock
"""
from __future__ import annotations

import argparse
import logging
import time

import torch
import uvicorn

import sam3_server_v100 as v100
from gpu_swap import GpuLease, NoLease, Swappable

server = v100.server
LEASE = NoLease()
STATS = {"requests": 0, "segment_seconds": 0.0}
_segment = server._do_segment


def _segment_leased(*a, **k):
    with LEASE.use():
        t = time.time()
        out = _segment(*a, **k)
        STATS["requests"] += 1
        STATS["segment_seconds"] += time.time() - t
        return out


@server.app.get("/stats")
async def stats():
    return dict(STATS, swaps=LEASE.swaps, load_seconds=LEASE.load_seconds, evict_seconds=LEASE.evict_seconds)


def main():
    global LEASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8114)
    ap.add_argument("--offload-lock", default=None)
    a = ap.parse_args()
    import sam3.model.vitdet as vitdet
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    vitdet.addmm_act = v100._addmm_act_fp16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    swap = []
    if a.offload_lock is not None:
        LEASE = GpuLease(a.offload_lock, "sam3", lambda: swap and swap[0].load(), lambda: swap[0].evict())
    with LEASE.use():
        model = v100.to_half(build_sam3_image_model(device="cuda"))
        server._PROCESSOR = Sam3Processor(model, confidence_threshold=0.0)
        server._DEVICE = "cuda"
        if a.offload_lock is not None:
            swap.append(Swappable(model))
    server._do_segment = _segment_leased
    logging.getLogger(__name__).info("SAM3 ready on %s:%d", a.host, a.port)
    uvicorn.run(server.app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
