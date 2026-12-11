"""Cut a surface into a packed 2D atlas while retaining vertex correspondence."""

import numpy as np


def unwrap_surface_atlas(mesh, *, resolution=2048, padding=8):
    """Use xatlas to flatten the surface into separate, packed UV charts.

    This changes display coordinates only. Every source face is retained, and
    seam duplicates carry the SAME source vertex index and scalar intensity.
    Both fields in a comparison must reuse this single returned atlas. UV units
    are arbitrary; area ratios quantify distortion and are not cell areas.
    """
    import xatlas

    vertices, faces = np.asarray(mesh.v), np.asarray(mesh.f)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("mesh.v must be finite XYZ coordinates, shape (N, 3)")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer)
            or not len(faces) or np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError("mesh.f must contain valid integer triangles")
    if resolution < 1 or padding < 0:
        raise ValueError("resolution must be positive and padding nonnegative")
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices.astype(np.float32), faces.astype(np.uint32))
    packing = xatlas.PackOptions()
    packing.resolution, packing.padding = int(resolution), int(padding)
    atlas.generate(pack_options=packing)
    vertex_ids, triangles, uv = atlas[0]
    vertex_ids, triangles = vertex_ids.astype(np.int64), triangles.astype(np.int64)
    if atlas.atlas_count != 1:
        raise ValueError("Expected a single atlas image")
    if not np.array_equal(vertex_ids[triangles], faces):
        raise ValueError("Atlas changed source triangle correspondence")
    _, chart_ids = atlas.get_mesh_vertex_assignment(0)
    chart_ids = chart_ids.astype(np.int64)
    if np.any(chart_ids[triangles] != chart_ids[triangles[:, :1]]):
        raise ValueError("An atlas triangle crosses chart boundaries")
    # Undo the unequal U/V normalization of a nonsquare packed image.
    uv = uv.astype(float) * np.array([atlas.width, atlas.height]) / max(atlas.width, atlas.height)
    p = uv[triangles]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    signed_area = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 2
    face_charts = chart_ids[triangles[:, 0]]
    for chart in np.unique(face_charts):
        area = signed_area[face_charts == chart]
        if np.any(area * np.sign(np.median(area)) <= 0):
            raise ValueError("Atlas contains flipped or collapsed triangles within a chart")
    source_triangles = vertices[faces]
    area3d = np.linalg.norm(np.cross(source_triangles[:, 1] - source_triangles[:, 0],
                                    source_triangles[:, 2] - source_triangles[:, 0]), axis=1) / 2
    if np.any(area3d <= 0):
        raise ValueError("Source mesh contains degenerate faces")
    area2d = np.abs(signed_area)
    area_ratio = (area2d / area2d.sum()) / (area3d / area3d.sum())
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]],
                                    triangles[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    diagnostics = dict(method="xatlas", version=xatlas.__version__,
                       chart_count=int(atlas.get_mesh_chart_count(0)),
                       source_vertices=len(vertices), atlas_vertices=len(uv),
                       source_faces=len(faces), atlas_faces=len(triangles),
                       width=int(atlas.width), height=int(atlas.height),
                       utilization=float(atlas.utilization),
                       flipped_or_collapsed_faces=0,
                       relative_area_ratio_p05_p50_p95=np.percentile(area_ratio, [5, 50, 95]).tolist())
    return dict(uv=uv, faces=triangles, vertex_ids=vertex_ids, chart_ids=chart_ids,
                boundary_edges=edges[counts == 1], area_ratio=area_ratio, diagnostics=diagnostics)
