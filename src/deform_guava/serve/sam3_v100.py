"""Run guava's SAM3 server on GPUs without bf16 (V100, RTX 2060): fp16 weights, fp16 autocast, no autograd.

Fits next to a Genesis scene on a 6 GB card.

    .venv-sam3/bin/python -m deform_guava.serve.sam3_v100 --port 8114
"""
import torch
import tyro

import deform_guava.serve.sam3 as server

_autocast = torch.autocast
_segment = server._do_segment


def _fp16_autocast(device_type, dtype=None, *a, **k):
    if device_type == "cuda" and dtype == torch.bfloat16:
        dtype = torch.float16
    return _autocast(device_type, dtype, *a, **k)


def _addmm_act_fp16(activation, linear, mat1):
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


def to_half(model):
    model = model.half()
    for m in model.modules():
        if any(True for _ in m.parameters(recurse=False)):
            m.register_forward_pre_hook(_cast_inputs, with_kwargs=True)
    return model


def _segment_no_grad(*a, **k):
    with torch.inference_mode():
        return _segment(*a, **k)


server.torch.autocast = _fp16_autocast
server._do_segment = _segment_no_grad

if __name__ == "__main__":
    import sam3.model.vitdet as vitdet
    import sam3.model_builder as builder

    vitdet.addmm_act = _addmm_act_fp16
    _build = builder.build_sam3_image_model
    builder.build_sam3_image_model = lambda *a, **k: to_half(_build(*a, **k))
    tyro.cli(server.main)
