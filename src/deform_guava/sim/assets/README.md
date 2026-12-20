# Vendored assets

| path | what | source | license |
| --- | --- | --- | --- |
| `shirts/foldnet_tshirt_sp_0_w50.obj` | T-shirt mesh for `genesis_fold_tshirt`, remeshed (see `shirts/README.md`) | [FoldNet](https://huggingface.co/datasets/Bowie375/FoldNet) | CC-BY-4.0 |
| `textures/wooden_table_02_diff_2k.jpg` | 2k diffuse texture atlas of the `wooden_table_02` model, used for the table's planks | [Poly Haven](https://polyhaven.com/a/wooden_table_02) | CC0 1.0 |
| `yam/` | i2rt YAM arm model at commit `c78175e250ba36b0c131b8886bdce64eb77bb22a`, plus a URDF converted from it | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/i2rt_yam) | MIT |

The interior HDRIs drawn around rendered scenes are not vendored; `scripts/fetch_assets.py` downloads them into
`.cache/assets`.
