import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from organograph.crypt_morphology.mesh_repair import MeshRepairConfig, defect_candidates, repair_mesh


class MeshRepairTests(unittest.TestCase):
    def example(self):
        return np.array([[-1., 0, 0], [1, 0, 0], [0, -.001, .01], [0, 1, 0]]), np.array([[0, 1, 2], [1, 0, 3]])

    def test_sliver_retriangulation_preserves_vertices_boundary_and_winding(self):
        v, f = self.example(); original = f.copy()
        fixed, audit = repair_mesh(v, f)
        self.assertEqual(audit['n_repairs'], 1)
        self.assertEqual(audit['n_unresolved'], 0)
        np.testing.assert_array_equal(f, original)
        np.testing.assert_array_equal(v, self.example()[0])
        def boundary(faces):
            edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
            return {tuple(e) for e in edges if not np.any(np.all(edges == e[::-1], axis=1))}
        self.assertEqual(boundary(fixed), boundary(f))
        self.assertLess(audit['max_sampled_surface_change'], .01)
        again, second = repair_mesh(v, fixed)
        np.testing.assert_array_equal(again, fixed)
        self.assertEqual(second['n_repairs'], 0)

    def test_thin_but_planar_triangles_and_resolved_creases_are_preserved(self):
        v, f = self.example(); v[:, 2] = 0
        fixed, audit = repair_mesh(v, f)
        np.testing.assert_array_equal(fixed, f); self.assertEqual(audit['n_repairs'], 0)
        v[2] = [0, -1, 1]
        fixed, audit = repair_mesh(v, f)
        np.testing.assert_array_equal(fixed, f); self.assertEqual(audit['n_repairs'], 0)

    def test_moderate_sliver_normal_outlier_is_also_repaired(self):
        # The initial 60-degree cutoff missed real isolated slivers at ~49 degrees.
        v, f = self.example(); v[2, 2] = .0012
        candidate = defect_candidates(v, f)[0]
        self.assertGreater(candidate['normal_cosine'], .5)
        fixed, audit = repair_mesh(v, f)
        self.assertEqual(audit['n_repairs'], 1)
        self.assertEqual(audit['n_unresolved'], 0)

    def test_strict_surface_limit_reports_unresolved_instead_of_deleting(self):
        v, f = self.example()
        fixed, audit = repair_mesh(v, f, MeshRepairConfig(max_surface_change_edge_fraction=1e-6))
        np.testing.assert_array_equal(fixed, f)
        self.assertEqual(audit['n_unresolved'], 1)
        self.assertIn('surface_displacement', audit['rejected_attempts'][0]['reasons'])

    def test_rotation_and_physical_scale_do_not_change_repair(self):
        v, f = self.example()
        expected, _ = repair_mesh(v, f)
        rotation = np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]])
        for scale in [.01, 100.]:
            result, audit = repair_mesh(scale*v @ rotation+np.array([12., -4, 8]), f)
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(audit['n_repairs'], 1)

    def test_vtp_snapshot_preserves_point_labels_and_rejects_changed_source(self):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
        from organograph.crypt_morphology.mesh_repair_export import _repair_one
        v, f = self.example()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); path = root/'original.vtp'
            poly = vtk.vtkPolyData(); points = vtk.vtkPoints(); points.SetData(numpy_to_vtk(v, deep=True)); poly.SetPoints(points)
            cells = vtk.vtkCellArray(); cells.SetCells(len(f), numpy_to_vtkIdTypeArray(np.c_[np.full(len(f), 3), f].ravel(), deep=True)); poly.SetPolys(cells)
            labels = numpy_to_vtk(np.arange(len(v)), deep=True); labels.SetName('marker'); poly.GetPointData().AddArray(labels)
            writer = vtk.vtkXMLPolyDataWriter(); writer.SetFileName(str(path)); writer.SetInputData(poly); writer.Write()
            before = path.read_bytes(); record = dict(dataset='a', label_uid='b', mesh_path=str(path))
            args = (record, str(root/'repairs'), MeshRepairConfig(), 'test')
            result = _repair_one(args)
            self.assertEqual(result['n_repairs'], 1)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(_repair_one(args), result)
            reader = vtk.vtkXMLPolyDataReader(); reader.SetFileName(result['mesh_path']); reader.Update()
            np.testing.assert_array_equal(vtk_to_numpy(reader.GetOutput().GetPoints().GetData()), v)
            np.testing.assert_array_equal(vtk_to_numpy(reader.GetOutput().GetPointData().GetArray('marker')), np.arange(len(v)))
            from organograph.crypt_morphology.conditions import verify_condition_mesh
            metadata = dict(mesh_path_relative_to_data_root=str(Path(result['mesh_path']).relative_to(root)), mesh_repair=result)
            self.assertEqual(verify_condition_mesh(metadata, path, root), Path(result['mesh_path']))
            invalid = dict(metadata, mesh_repair=dict(result, vertex_positions_unchanged=False))
            with self.assertRaises(ValueError): verify_condition_mesh(invalid, path, root)
            path.write_bytes(before+b'changed')
            with self.assertRaises(ValueError): _repair_one(args)


if __name__ == '__main__': unittest.main()
