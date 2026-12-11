"""Plane intersections of the original triangle mesh (no surface projection)."""

import numpy as np


def mesh_plane_segments(vertices, faces, *, axis, position):
    """Return (N, 2, 3) line segments where a mesh intersects an axis plane.

    ``axis`` is 0/1/2 for X/Y/Z. ``position`` and returned points use the input
    vertex coordinate frame. No centering, scaling, smoothing or alignment is
    performed. VTK handles triangle/plane intersections and vertex degeneracy.
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("vertices must be finite XYZ coordinates with shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (M, 3)")
    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("faces contain out-of-bounds indices")
    if axis not in (0, 1, 2) or not np.isfinite(position):
        raise ValueError("axis must be 0, 1 or 2 and position must be finite")
    if len(faces) == 0:
        return np.empty((0, 2, 3))

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(np.arange(len(faces) + 1, dtype=np.int64) * 3, deep=True),
        numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces.ravel()), deep=True),
    )
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    plane = vtk.vtkPlane()
    normal = np.eye(3)[axis]
    plane.SetNormal(normal)
    plane.SetOrigin(normal * position)
    cutter = vtk.vtkCutter()
    cutter.SetInputData(poly)
    cutter.SetCutFunction(plane)
    cutter.Update()
    cut = cutter.GetOutput()
    if cut.GetNumberOfLines() == 0:
        return np.empty((0, 2, 3))
    xyz = vtk_to_numpy(cut.GetPoints().GetData())
    offsets = vtk_to_numpy(cut.GetLines().GetOffsetsArray())
    ids = vtk_to_numpy(cut.GetLines().GetConnectivityArray())
    edges = [np.column_stack((ids[start:stop - 1], ids[start + 1:stop]))
             for start, stop in zip(offsets[:-1], offsets[1:]) if stop - start >= 2]
    return xyz[np.concatenate(edges)] if edges else np.empty((0, 2, 3))
