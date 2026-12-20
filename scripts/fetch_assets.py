"""Download the rendering assets too large or too restricted to ship in the package (the interior HDRIs that
deform_guava.sim.backdrop draws around rendered scenes) into .cache/assets, from a private Hugging Face dataset at a
pinned revision. Log in with `hf auth login` as an account with access to it first.

    .venv/bin/python scripts/fetch_assets.py
"""
import sys

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError

from deform_guava import CACHE

REPO = "DeformGuava/deformguava-assets"
REVISION = "02f762b73a77b09d3038ea1b2c367c6a1a385f45"

try:
    path = snapshot_download(REPO, repo_type="dataset", revision=REVISION, local_dir=CACHE / "assets")
except (HfHubHTTPError, LocalTokenNotFoundError) as e:
    sys.exit(f"Cannot download {REPO}@{REVISION[:7]}: {type(e).__name__}. Log in with `hf auth login` as an account "
             "with access to it.")
print(REPO, "->", path)
