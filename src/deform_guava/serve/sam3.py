"""SAM3 perception server: a text-prompt segmentation endpoint for deform_guava.agent.perception.sam3.SAM3Solver.

    .venv-sam3/bin/python -m deform_guava.serve.sam3 --port 8114

--dtype auto runs bf16 autocast on GPUs with native bf16 (compute capability 8.0+) and fp16 weights and autocast on
older ones, which also fits next to a Genesis scene on a small card. --offload-lock shares the GPU with the VLM server
(deform_guava.serve.gpu_swap). GET /stats reports request and swap timings.
"""
from __future__ import annotations

import asyncio
import base64
import functools
import io
import logging
import time
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from deform_guava.serve.gpu_swap import GpuLease, NoLease, Swappable

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

_PROCESSOR: Any | None = None
_DEVICE: str = "cuda"
_DTYPE = torch.bfloat16
_GPU_SEMAPHORE = asyncio.Semaphore(1)
_LEASE = NoLease()
_STATS = {"requests": 0, "segment_seconds": 0.0}


# ---------------------------------------------------------------------------
# Request / response models  (must match deform_guava.agent.perception.sam3.SAM3Solver)
# ---------------------------------------------------------------------------

class SegmentRequest(BaseModel):
    image_b64: str
    text_prompt: str
    top_k: int = 1
    """Number of highest-scoring masks to return. SAM3 emits ~200 proposals and
    every consumer in guava uses only the best one, so returning them all costs
    ~2.6 s per request in Python-object conversion and JSON encoding alone.
    Set <= 0 to return every mask."""


class MaskResult(BaseModel):
    mask: list[list[bool]]   # H x W boolean grid
    score: float


class SegmentResponse(BaseModel):
    masks: list[MaskResult]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_numpy(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu()
        if t.dtype in (torch.bfloat16, torch.float16):
            t = t.float()
        return t.numpy()
    if hasattr(tensor, "numpy"):
        return tensor.numpy()
    return np.asarray(tensor)


async def _run_on_gpu(fn, *args, **kwargs):
    async with _GPU_SEMAPHORE:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, functools.partial(fn, *args, **kwargs))


def _fp16_addmm_act(activation, linear, mat1):
    """SAM3's fused linear + activation in fp16 (its own version assumes bf16)."""
    b, w = linear.bias.detach().half(), linear.weight.detach().half()
    x = mat1.half().reshape(-1, mat1.shape[-1])
    gelu = activation in (torch.nn.functional.gelu, torch.nn.GELU)
    y = torch.ops.aten._addmm_activation(b, x, w.t(), beta=1, alpha=1, use_gelu=gelu)
    return y.view(mat1.shape[:-1] + (y.shape[-1],))


def _cast_inputs(module, args, kwargs):
    dtype = next(module.parameters(recurse=False)).dtype

    def cast(x):
        return x.to(dtype) if torch.is_tensor(x) and x.is_floating_point() and x.dtype != dtype else x

    return tuple(cast(a) for a in args), {k: cast(v) for k, v in kwargs.items()}


def _to_half(model):
    model = model.half()
    for m in model.modules():
        if any(True for _ in m.parameters(recurse=False)):
            m.register_forward_pre_hook(_cast_inputs, with_kwargs=True)
    return model


def _decode_image(b64: str) -> Image.Image:
    try:
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {e}")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def _do_segment(pil_image: Image.Image, text_prompt: str,
                top_k: int = 1) -> SegmentResponse:
    autocast = torch.autocast(_DEVICE, dtype=_DTYPE) if "cuda" in _DEVICE else torch.autocast("cpu")
    with _LEASE.use(), torch.inference_mode(), autocast:
        t = time.time()
        state = _PROCESSOR.set_image(pil_image)
        output = _PROCESSOR.set_text_prompt(state=state, prompt=text_prompt)
        _STATS["requests"] += 1
        _STATS["segment_seconds"] += time.time() - t

    masks_t = output.get("masks")
    scores_t = output.get("scores")
    if masks_t is None:
        return SegmentResponse(masks=[])

    # Rank and truncate BEFORE moving masks to the host. Scores are a handful of
    # floats, so ordering them is free; the masks are (N, 1, H, W) and every one
    # converted to nested Python lists costs ~3 ms plus JSON encoding.
    scores_np = _to_numpy(scores_t)
    order = np.argsort(-scores_np)
    if top_k > 0:
        order = order[:top_k]

    if hasattr(masks_t, "detach"):
        idx = torch.as_tensor(np.ascontiguousarray(order), device=masks_t.device)
        masks_np = _to_numpy(masks_t.index_select(0, idx))
    else:
        masks_np = np.asarray(masks_t)[order]
    scores_np = scores_np[order]

    # (N, 1, H, W) → (N, H, W)
    if masks_np.ndim == 4 and masks_np.shape[1] == 1:
        masks_np = masks_np.squeeze(1)

    # Already ordered by descending score.
    return SegmentResponse(masks=[
        MaskResult(mask=(masks_np[i] > 0).tolist(), score=float(scores_np[i]))
        for i in range(len(scores_np))
    ])


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats")
async def stats():
    return dict(_STATS, swaps=_LEASE.swaps, load_seconds=_LEASE.load_seconds, evict_seconds=_LEASE.evict_seconds)


@app.post("/segment", response_model=SegmentResponse)
async def segment(req: SegmentRequest):
    if _PROCESSOR is None:
        raise HTTPException(status_code=503, detail="Model not initialised")
    pil_image = _decode_image(req.image_b64)
    try:
        return await _run_on_gpu(_do_segment, pil_image, req.text_prompt, req.top_k)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Inference failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(
    device: str = "cuda",
    port: int = 8114,
    host: str = "127.0.0.1",
    dtype: str = "auto",
    offload_lock: str | None = None,
) -> None:
    """dtype: auto | bfloat16 | float16. offload_lock: lock file shared with the VLM server on this GPU."""
    global _PROCESSOR, _DEVICE, _DTYPE, _LEASE
    _DEVICE = device
    if dtype == "auto":
        dtype = "bfloat16" if "cuda" not in device or torch.cuda.get_device_capability(device)[0] >= 8 else "float16"
    _DTYPE = getattr(torch, dtype)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    import sam3.model.vitdet as vitdet
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    if _DTYPE == torch.float16:
        vitdet.addmm_act = _fp16_addmm_act
    swap = []
    if offload_lock is not None:
        _LEASE = GpuLease(offload_lock, "sam3", lambda: swap and swap[0].load(), lambda: swap[0].evict())
    logger.info("Loading SAM3 on %s in %s...", device, dtype)
    with _LEASE.use():
        model = build_sam3_image_model(device=device)
        if _DTYPE == torch.float16:
            model = _to_half(model)
        _PROCESSOR = Sam3Processor(model, confidence_threshold=0.0)
        if offload_lock is not None:
            swap.append(Swappable(model))

    logger.info("SAM3 ready. Starting server on %s:%d", host, port)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import tyro
    tyro.cli(main)
