from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch as mock_patch
import json
import numpy as np
from scipy.spatial.transform import Rotation
from organograph.crypt_morphology import (CapBasis, ScalarField, cut_geometric_tilt, extract_patch,
    fit_representation, fit_scalar_fields, opening_frame, parameterize_patch, prepare_boundary_family,
    synthetic_crypt, truncate_coefficients, save_representation, load_representation)
from organograph.crypt_morphology.export import ExportConfig, _fields, _one_family, boundary_distances


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A capped, straight cylinder: d from the ring is exactly axial distance.
        nr, ns = 24, 48
        q, f = CapBasis.build(1).reference_mesh(nr, ns)
        u, phi = q[:, 0]/(np.pi/2), q[:, 1]
        radius = np.minimum(6*u, 1.)
        v = np.column_stack([radius*np.cos(phi), radius*np.sin(phi), 3*u])
        ids = np.arange(1+18*ns)
        cls.v, cls.f, cls.ids = v, f, ids
        cls.family = prepare_boundary_family(v, f, ids, max_displacement=.5, collar_width=.7)

    def test_zero_tilt_preserves_original_and_actual_cylinder_angle(self):
        family = self.family
        zero, _ = cut_geometric_tilt(family, 0)
        np.testing.assert_allclose(zero.patch.vertices, family.original.vertices[zero.patch.source_vertex_ids], atol=1e-14)
        for direction in [0, 90, 180, 270]:
            with self.subTest(direction=direction):
                cut, info = cut_geometric_tilt(family, 10, direction)
                self.assertAlmostEqual(info['measured_plane_angle_degrees'], 10, places=8)
                np.testing.assert_allclose(cut.interpolation @ self.v, cut.patch.vertices, atol=1e-14)
                self.assertLess(info['max_rim_displacement'], .5)
        warped = self.v.copy()
        warped[:, 2] += .08*warped[:, 0]*warped[:, 1]
        nonplanar = prepare_boundary_family(warped, self.f, self.ids, max_displacement=.5, collar_width=.7)
        self.assertGreater(opening_frame(nonplanar.original).plane_rms, .01)
        zero, _ = cut_geometric_tilt(nonplanar, 0)
        np.testing.assert_allclose(zero.patch.vertices, warped[zero.patch.source_vertex_ids], atol=1e-14)
        self.assertEqual(len(zero.patch.faces), len(nonplanar.original.faces))

    def test_tilt_is_equivariant_under_rigid_motion(self):
        rotation = Rotation.from_rotvec([.7, -.3, .2]).as_matrix()
        v = self.v @ rotation.T+[3, 4, 5]
        moved = prepare_boundary_family(v, self.f, self.ids, max_displacement=.5, collar_width=.7)
        a, _ = cut_geometric_tilt(self.family, 8, 45)
        b, _ = cut_geometric_tilt(moved, 8, 45)
        np.testing.assert_allclose(a.patch.vertices @ rotation.T+[3, 4, 5], b.patch.vertices, atol=1e-12)
        self.assertEqual(len(a.patch.faces), len(b.patch.faces))

    def test_tilt_bound_and_boundary_distances(self):
        tight = replace(self.family, max_displacement=.02)
        with self.assertRaisesRegex(ValueError, 'displacement'):
            cut_geometric_tilt(tight, 10)
        distance = boundary_distances(self.family.original)
        np.testing.assert_allclose(distance[self.family.original.boundary], 0)
        self.assertTrue(np.isfinite(distance).all())
        self.assertGreater(distance[0], 1.)

    def test_truncation_matches_modes_not_prefix(self):
        small, large = CapBasis.build(5), CapBasis.build(16)
        rng = np.random.default_rng(1)
        c = rng.normal(size=(large.n_modes, 3))
        keep = {(m[0], m[1], m[2], m[3]) for m in small.modes}
        c[[i for i, m in enumerate(large.modes) if m[:4] not in keep]] = 0
        lower = truncate_coefficients(c, large, small)
        q, _ = small.reference_mesh(8, 32)
        np.testing.assert_allclose(small.evaluate(q) @ lower, large.evaluate(q) @ c, atol=1e-12)
        with self.assertRaises(ValueError):
            truncate_coefficients(lower, small, large)

    def test_two_fields_missing_values_and_serialization(self):
        v, f = synthetic_crypt(n_rings=12, n_sectors=32)
        patch = extract_patch(v, f)
        mapping, basis = parameterize_patch(patch), CapBasis.build(5)
        constant = np.full(len(v), 7.)
        fields = {'constant': ScalarField(constant, 'a.u.'), 'height': ScalarField(v[:, 2], 'source_mesh_units'),
                  'missing': ScalarField(np.full(len(v), np.nan))}
        values, c, info = fit_scalar_fields(patch, mapping, basis, fields)
        np.testing.assert_allclose(basis.evaluate(mapping.theta_phi) @ c[:, 0], 7., atol=1e-10)
        self.assertTrue(np.isnan(c[:, 2]).all())
        self.assertEqual(info[2]['status'], 'insufficient_observations')
        rep = fit_representation(patch, mapping, basis)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'sample.npz'
            save_representation(path, rep, patch=patch, mapping=mapping,
                                extra_arrays={'field_values': values, 'field_coefficients': c})
            loaded = load_representation(path, basis)
            np.testing.assert_array_equal(loaded.coefficients, rep.coefficients)
            with np.load(path, allow_pickle=False) as z:
                np.testing.assert_array_equal(z['field_values'], values)
            with self.assertRaises(ValueError):
                save_representation(path, rep, extra_arrays={'coefficients': c})

    def test_family_export_transfers_fields_and_checks_resume_sources(self):
        from dataclasses import asdict
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            mesh_path, segmentation_path = root/'mesh.dat', root/'segmentation.dat'
            mesh_path.write_bytes(b'source geometry')
            segmentation_path.write_bytes(b'source membership')
            record = dict(dataset='example', label_uid='sample', timepoint='day4', day=4.,
                          crypt_index=0, mesh_path=str(mesh_path), segmentation_path=str(segmentation_path))
            metadata = dict(record, mesh_geometry_sha256='fixture_geometry', coordinate_units='source_mesh_units')
            field_path = root/'fields.npz'
            np.savez(field_path, vertices=self.v, faces=self.f, height=self.v[:, 2], constant=np.ones(len(self.v))*3)
            field_config = root/'fields.json'
            field_config.write_text(json.dumps(dict(path_template=str(field_path), fields={
                'height': dict(units='source_mesh_units'), 'constant': dict(units='a.u.')})))
            config = ExportConfig(degree=5, offsets=(.05,), tilt_angles=(5.,), tilt_directions=(0.,),
                                  fields_config=str(field_config))
            arguments = (record, str(root), str(root/'output'), asdict(config), 'fixture_signature')
            parent = (self.v, self.f, self.ids, np.empty(0, int), metadata)
            with mock_patch('organograph.crypt_morphology.export.load_hks_parent', return_value=parent):
                rows, cached = _one_family(arguments)
            self.assertFalse(cached)
            self.assertEqual([r['status'] for r in rows], ['ok']*3)
            for row in rows:
                with np.load(root/'output'/row['path'], allow_pickle=False) as z:
                    np.testing.assert_allclose(z['field_values'][:, 0], z['source_vertices'][:, 2], atol=1e-13)
                    np.testing.assert_allclose(z['field_values'][:, 1], 3., atol=1e-13)
                    self.assertEqual(z['field_coefficients'].shape, (CapBasis.build(5).n_modes, 2))
            self.assertTrue(_one_family(arguments)[1])
            reused_args = (record, str(root), str(root/'copied'), asdict(config), 'new_signature', str(root/'output'))
            with mock_patch('organograph.crypt_morphology.export.load_hks_parent', side_effect=AssertionError('Must reuse unchanged geometry')):
                reused, cached = _one_family(reused_args)
            self.assertTrue(cached)
            self.assertEqual(reused, rows)
            for row in rows:
                self.assertEqual((root/'copied'/row['path']).read_bytes(), (root/'output'/row['path']).read_bytes())
            mesh_path.write_bytes(b'changed source geometry')
            with self.assertRaisesRegex(ValueError, 'Source files changed'):
                _one_family(arguments)

    def test_vtp_marker_adapter_preserves_fields_and_verifies_geometry(self):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            points = vtk.vtkPoints(); points.SetData(numpy_to_vtk(self.v, deep=True))
            cells = vtk.vtkCellArray()
            packed = np.column_stack([np.full(len(self.f), 3), self.f]).astype(np.int64).ravel()
            cells.SetCells(len(self.f), numpy_to_vtkIdTypeArray(packed, deep=True))
            poly = vtk.vtkPolyData(); poly.SetPoints(points); poly.SetPolys(cells)
            values = self.v[:, 2].copy(); values[0] = np.nan
            array = numpy_to_vtk(values, deep=True); array.SetName('marker_test')
            poly.GetPointData().AddArray(array)
            path = root/'markers.vtp'
            writer = vtk.vtkXMLPolyDataWriter(); writer.SetFileName(str(path)); writer.SetInputData(poly)
            self.assertEqual(writer.Write(), 1)
            config = root/'fields.json'
            config.write_text(json.dumps(dict(path_template=str(path), fields={'marker': dict(key='marker_test', units='a.u.')})))
            fields = _fields(config, {}, self.v, self.f, {}, root)
            np.testing.assert_array_equal(fields['marker'].values, values)
            self.assertEqual(fields['marker'].units, 'a.u.')
            with self.assertRaisesRegex(ValueError, 'coordinates mismatch'):
                _fields(config, {}, self.v+1, self.f, {}, root)


if __name__ == '__main__':
    unittest.main()
