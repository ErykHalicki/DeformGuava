import sys

import numpy as np
import pymeshlab
import trimesh

src, dst, width, edge = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
m = trimesh.load(src, force="mesh", process=False)
m.merge_vertices(merge_tex=True, merge_norm=True)
v = m.vertices - m.bounds.mean(0)
v *= width / m.extents[0]
v = v @ np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
ms = pymeshlab.MeshSet()
ms.add_mesh(pymeshlab.Mesh(v, m.faces))
ms.meshing_isotropic_explicit_remeshing(targetlen=pymeshlab.PureValue(edge), iterations=8)
ms.meshing_repair_non_manifold_edges()
ms.meshing_remove_unreferenced_vertices()
r = ms.current_mesh()
out = trimesh.Trimesh(r.vertex_matrix(), r.face_matrix(), process=True)
out.fix_normals()
out.vertices[:, 2] -= out.vertices[:, 2].min()
e = out.edges_unique_length
print("V", len(out.vertices), "F", len(out.faces), "extent", np.round(out.extents, 3), "edge mean/min",
      np.round([e.mean(), e.min()], 4), "parts", len(out.split(only_watertight=False)))
out.export(dst)
