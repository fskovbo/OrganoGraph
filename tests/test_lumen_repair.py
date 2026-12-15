"""Recovery and tracking checks without organoid IDs or experimental images."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from organograph.mesh.apical import apical_mesh
from organograph.mesh.lumen_repair import corrected_tissue, crypt_axes, restore_lumen
from organograph.projection.layer_flow import pair_flow
from organograph.projection.tracked_bands import SearchParameters, build_tracks, select_bands
from organograph.segmentation.bcat import SurfaceGraph
from test_projection_study import plane


def _stack():
    z, y, x = np.indices((60, 60, 116)) * .5
    main = (x-45)**2 + (y-15)**2 + (z-15)**2 < 7**2
    bulb = (x-15)**2 + (y-15)**2 + (z-15)**2 < 6**2
    labels = np.zeros(x.shape, dtype=np.uint16)
    labels[3:-3,3:-3,3:-3] = 17
    labels[main] = 0
    signal = np.full(x.shape, 200., np.float32)
    signal[main | bulb] = 25.
    axis = np.column_stack((np.linspace(4., 45., 19), np.full((19, 2), 15.)))
    return labels, signal, bulb, axis


def test_recover_only_with_axis_and_image_evidence():
    labels, signal, bulb, axis = _stack()
    initial = labels.copy()
    origin = np.array([3., 10., 2.])
    axes = [axis+origin]
    kwargs = dict(spacing_zyx=(.5,)*3, origin_xyz=origin)
    source, paths, log = restore_lumen(labels, 17, signal, signal, axes, **kwargs)
    assert log[0]['status'] == 'Recovered'
    assert len(paths) == 1 and (source[bulb] == 2).mean() > .75
    assert (source == 3).any() and ndi.label(source > 0)[1] == 1
    corrected = corrected_tissue(labels, 17, source, kwargs['spacing_zyx'])
    np.testing.assert_array_equal(labels, initial)
    assert corrected[30,30,30] == 0
    mesh, qc = apical_mesh(corrected, 17, target_vertices=900, **kwargs)
    assert qc['euler'] == 2 and qc['cavities'] == 1
    assert mesh.v[:,0].min() < 11.+origin[0]
    flat = np.ones_like(signal)
    blank, paths, log = restore_lumen(labels, 17, flat, flat, axes, **kwargs)
    assert log[0]['status'] == 'No dark bulb' and not paths
    np.testing.assert_array_equal(corrected_tissue(labels, 17, blank, (.5,)*3), labels)
    assert restore_lumen(labels, 17, signal, signal, [], **kwargs)[0].max() == 1


def test_disjoint_cavities_choose_dark_route_and_preserve_tissue_exterior():
    labels, signal, bulb, axis = _stack()
    labels[bulb] = 0
    # Block the shortest straight route in both channels.
    signal[25:36,25:36,55:64] = 2000.
    source, paths, log = restore_lumen(labels, 17, signal, signal, [axis], spacing_zyx=(.5,)*3)
    assert log[0]['status'] == 'Supplied' and not (source == 2).any()
    assert len(paths) == 1 and ndi.label(source > 0)[1] == 1
    indices = np.rint(paths[0][:, ::-1]/.5).astype(int)
    assert signal[tuple(indices.T)].max() < 1000.
    assert (labels[source == 3] == 17).all()
    # A thin existing connection would be cut by opening without reinforcement.
    labels[30,30,30:91] = 0
    source, paths, _ = restore_lumen(labels, 17, signal, signal, [], spacing_zyx=(.5,)*3)
    assert len(paths) == 1
    assert ndi.label(ndi.binary_erosion(source > 0, iterations=2))[1] == 1


def test_crypt_coordinate_order_and_registration_are_checked():
    vertices = np.column_stack((np.arange(100), np.zeros((100, 2))))
    distances = np.linspace(0., 1.6, len(vertices))[None, :]
    axis, = crypt_axes(vertices, distances)
    assert np.all(np.diff(axis[:,0]) > 0)
    with pytest.raises(ValueError, match='original basal'):
        crypt_axes(vertices[1:], distances)
    labels, signal, _, axis = _stack()
    with pytest.raises(ValueError, match='registration'):
        restore_lumen(labels, 17, signal, signal, [axis + 200], spacing_zyx=(.5,)*3)


def test_offset_tracking_starts_at_first_slab_and_falls_back_to_one():
    mesh = plane(9)
    surface = SurfaceGraph(mesh)
    n = np.tile([0.,0.,-1.], (len(mesh.v),1))
    z, y, x = np.indices((34, 63, 63))
    depths = np.arange(0.,8.25,.25)

    def signal(x,z):
        return 200. + 1200.*np.exp(-.5*((x-6.-.4*(z-.75))/.55)**2)

    data = dict(mesh=mesh, image=signal(.2*x,.25*z), labels=np.ones_like(x), label_id=1,
                normals=n, offsets=depths, profiles=signal(mesh.v[:,0,None],depths),
                origin_xyz=[0.,0.,0.], spacing_zyx=[.25,.2,.2])
    starts = np.arange(.5,4.01,.5)
    flow = pair_flow(**data, depth_range_um=(.5,8.))
    bank = build_tracks(surface, data, flow, 0., starts=starts)
    np.testing.assert_allclose(bank['displacement'][40,0,:4,0], [0.,.2,.4,.6], atol=.06)
    reject = np.full(bank['raw'].shape[:2], np.nan)
    candidate = dict(score=reject, confidence=reject, mean=reject, size=reject,
                     tracked=np.zeros_like(reject, bool), partial=np.zeros_like(reject, bool))
    p = SearchParameters(adaptive_width=False)
    result = select_bands(surface, {2.:candidate}, np.full(len(mesh.v), 42.), p,
                          starts=starts, fallback_start=1.)
    assert result['fallback'].all() and (result['mean'] == 42.).all()
    assert (result['start'] == 1.).all() and (result['used_um'] == 2.).all()
