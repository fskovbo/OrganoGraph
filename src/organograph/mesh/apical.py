"""Build a closed lumen surface in physical XYZ from a ZYX tissue label."""
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi

from organograph.projection.volume import _outward_mesh


def _lumen(labels, label_id):
    """Crop the largest 6-connected cavity, excluding every exterior component."""
    if labels.ndim != 3 or label_id <= 0:
        raise ValueError("Expected a ZYX volume and a positive tissue label")
    components, n = ndi.label(labels != label_id)
    exterior = {0}
    for axis in range(3):
        view = np.moveaxis(components, axis, 0)
        for plane in (view[0], view[-1]):
            exterior.update(np.unique(plane))
    boxes = ndi.find_objects(components, max_label=n)
    sizes = {k: np.count_nonzero(components[box] == k)
             for k, box in enumerate(boxes, 1) if k not in exterior}
    if not sizes:
        raise ValueError("No enclosed lumen. Check the tissue label and crop boundaries.")
    main = max(sizes, key=sizes.get)
    box = boxes[main-1]
    return components[box] == main, np.array([s.start for s in box]), sizes


def _largest(mask):
    components, n = ndi.label(mask)
    if not n:
        raise ValueError("Cleanup removed the lumen. Reduce the opening or smoothing radius.")
    return ndi.binary_fill_holes(components == 1 + np.argmax(np.bincount(components.ravel())[1:]))


def _contour(field, origin, step, target):
    """The VTK x index runs fastest, as in a C-contiguous ZYX volume."""
    import igl
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D

    image = vtkImageData()
    image.SetDimensions(*field.shape[::-1])
    image.SetSpacing(step, step, step)
    image.SetOrigin(*origin)
    image.GetPointData().SetScalars(numpy_to_vtk(field.ravel()))
    contour = vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.SetValue(0, .5)
    contour.ComputeNormalsOff()
    contour.Update()
    dense = contour.GetOutput()
    if not dense.GetNumberOfPoints():
        raise ValueError("No lumen contour")
    dense_v = vtk_to_numpy(dense.GetPoints().GetData()).astype(float)
    dense_f = vtk_to_numpy(dense.GetPolys().GetConnectivityArray()).reshape(-1, 3).astype(np.int64)
    if len(dense_v) > target:
        v, f, _, _ = igl.decimate(dense_v, dense_f.astype(np.int32), 2*target-4, True)
    else:
        v, f = dense_v, dense_f
    if not igl.is_vertex_manifold(f).all():
        raise ValueError("Lumen contour has non-manifold vertices")
    # Relax the short edges and return to the original smooth contour each time.
    adjacency = igl.adjacency_matrix(f).tocsr()
    degree = adjacency.sum(axis=1).A1[:, None]
    for _ in range(3):
        v = .5 * (v + (adjacency @ v) / degree)
        v = igl.point_mesh_squared_distance(v, dense_v, dense_f)[2]
    mesh, normals = _outward_mesh(SimpleNamespace(v=v, f=f))
    a, b, c = v[mesh.f].transpose(1, 0, 2)
    if np.any(np.einsum('ij,ij->i', np.cross(b-a, c-a), normals[mesh.f].mean(1)) <= 0):
        raise ValueError("Folded lumen triangles. Increase the target resolution.")
    return mesh


def apical_mesh(labels, label_id, *, spacing_zyx, origin_xyz=(0., 0., 0.),
                target_vertices=5000, grid_um=.5, opening_um=1., sigma_um=.85):
    """Remove narrow protrusions and smooth in physical units. Return mesh and QC."""
    spacing = np.asarray(spacing_zyx, float)
    origin = np.asarray(origin_xyz, float)
    if (origin.shape != (3,) or spacing.shape != (3,) or np.any(spacing <= 0)
            or not np.isfinite([*origin, *spacing, grid_um, opening_um, sigma_um]).all()
            or grid_um <= 0 or opening_um < 0 or sigma_um < 0 or target_vertices < 4):
        raise ValueError("Invalid spatial calibration or lumen cleanup parameters")
    raw, start, sizes = _lumen(labels, label_id)
    padding = int(np.ceil((opening_um + 4*sigma_um)/grid_um)) + 2
    shape = np.ceil((np.array(raw.shape)-1)*spacing/grid_um).astype(int) + 1 + 2*padding
    step = grid_um / spacing
    grid_origin = origin + (start * spacing)[::-1] - padding * grid_um
    field = ndi.affine_transform(raw, np.diag(step), offset=-padding*step,
                                 output_shape=shape, order=1, mode='grid-constant', output=np.float32)
    mask = field >= .5
    if opening_um:
        r = int(np.ceil(opening_um/grid_um))
        sphere = (np.indices((2*r+1,)*3)-r)**2
        mask = ndi.binary_opening(mask, structure=sphere.sum(axis=0) <= (opening_um/grid_um)**2)
    field = ndi.gaussian_filter(_largest(mask).astype(np.float32), sigma_um/grid_um)
    # Keep subvoxel contour interpolation while eliminating isolated islands/voids.
    keep = _largest(field >= .5)
    field[(field >= .5) & ~keep] = 0.
    field[(field < .5) & keep] = 1.
    mesh = _contour(field, grid_origin, grid_um, target_vertices)

    import igl
    q = np.argwhere(raw & ~ndi.binary_erosion(raw))
    wall = origin + ((q+start)*spacing)[:, ::-1]
    distances = np.sqrt(igl.point_mesh_squared_distance(wall, mesh.v, mesh.f)[0])
    # Opening can sever a narrow neck and remove an entire lobe.
    if np.mean(distances > 3.) > .01:
        import warnings
        warnings.warn("Over 1% of raw lumen wall voxels lie >3 µm from the mesh. "
                      "Check for lost lobes and reduce opening or smoothing.", stacklevel=2)
    a, b, c = mesh.v[mesh.f].transpose(1, 0, 2)
    volume = np.einsum('ij,ij->', a, np.cross(b, c))/6.
    raw_volume = raw.sum()*spacing.prod()
    info = dict(vertices=len(mesh.v), faces=len(mesh.f), euler=len(mesh.v)-len(mesh.f)//2,
                cavities=len(sizes), raw_volume_um3=float(raw_volume), volume_um3=float(volume),
                wall_p50_um=float(np.median(distances)), wall_p95_um=float(np.percentile(distances, 95)),
                wall_max_um=float(distances.max()), volume_fraction=float(volume/raw_volume))
    return mesh, info
