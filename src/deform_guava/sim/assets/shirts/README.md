# Shirt meshes

`foldnet_tshirt_sp_0.obj` is garment `mesh/tshirt_sp/0/mesh.obj` from the FoldNet dataset
(https://huggingface.co/datasets/Bowie375/FoldNet, CC-BY-4.0), with the seams merged, scaled to 0.42 m across the
sleeves, turned so the neck points along +x, and isotropically remeshed to 1.2 cm edges (1414 vertices, two layers):

```
python scripts/prep_foldnet_shirt.py <FoldNet>/mesh/tshirt_sp/0/mesh.obj src/deform_guava/sim/assets/shirts/foldnet_tshirt_sp_0.obj 0.42 0.012
```

`foldnet_tshirt_sp_0_w50.obj` (used by `genesis_fold_tshirt`) is the same garment scaled to 0.50 m across the sleeves
(1936 vertices):

```
python scripts/prep_foldnet_shirt.py <FoldNet>/mesh/tshirt_sp/0/mesh.obj src/deform_guava/sim/assets/shirts/foldnet_tshirt_sp_0_w50.obj 0.50 0.012
```
