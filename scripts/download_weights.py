"""Download the model weights eval.launch serves into .cache/hf/hub, where its offline model servers look for them:
the default guava checkpoint at its pinned revision and SAM3. SAM3 is gated: request access at
https://huggingface.co/facebook/sam3 and log in with `hf auth login` first.

    .venv-vlm/bin/python scripts/download_weights.py
    .venv-vlm/bin/python scripts/download_weights.py Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a

Extra arguments are further VLM checkpoints as repo or repo@revision.
"""
import os
import sys

from deform_guava import CACHE
from deform_guava.eval.launch import DEFAULT_MODEL, VLM_REVISION

os.environ["HF_HUB_CACHE"] = str(CACHE / "hf/hub")
from huggingface_hub import hf_hub_download, snapshot_download  # noqa: E402

for spec in [f"{DEFAULT_MODEL}@{VLM_REVISION}", *sys.argv[1:]]:
    repo, _, rev = spec.partition("@")
    print(spec, "->", snapshot_download(repo, revision=rev or None), flush=True)
for name in ("config.json", "sam3.pt"):
    print("facebook/sam3", name, "->", hf_hub_download("facebook/sam3", name), flush=True)
