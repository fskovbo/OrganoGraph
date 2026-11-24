from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from organograph.crypt_morphology.basis import CapBasis
from organograph.crypt_morphology.patches import extract_patch
from organograph.crypt_morphology.radial_export import (
    RadialExportConfig, fit_export_sample, radial_source_path, read_blacklist,
)
from organograph.crypt_morphology.radial_representation import load_radial_representation, reconstruct_radial


class RadialExportTests(unittest.TestCase):
    def test_source_roundtrip_and_scalar_channel(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); output=root/'radial'; output.mkdir()
            q,f=CapBasis.build(3).reference_mesh(20,64);theta,phi=q.T
            v=np.column_stack([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)])
            patch=extract_patch(v,f)
            meta=dict(metadata=dict(scalar_fields=[dict(name='constant',units='a.u.')]))
            source=root/'source.npz'
            np.savez_compressed(source,source_vertices=patch.vertices,source_faces=patch.faces,
                source_vertex_ids=patch.source_vertex_ids,source_face_ids=patch.source_face_ids,
                boundary=patch.boundary,signed_distance_to_baseline_boundary=-v[:,2],
                field_values=np.full((len(v),1),2.),metadata_json=json.dumps(meta))
            row=fit_export_sample(dict(path=source.name,sample_id='a/baseline',family_id='a',variant='baseline'),
                                  root,output,RadialExportConfig(degree=6))
            self.assertEqual(row['status'],'ok')
            self.assertEqual(radial_source_path(output/row['path'],verify=True),source)
            rep=load_radial_representation(output/row['path'])
            vertices,faces=reconstruct_radial(rep)
            self.assertTrue(np.isfinite(vertices).all())
            with np.load(output/row['path'],allow_pickle=False) as z:
                self.assertNotIn('source_vertices',z.files)
                self.assertEqual(z['field_coefficients'].shape,(rep.basis.n_modes,1))
                matrix=rep.basis.evaluate(rep.basis.reference_mesh(8,32)[0])
                np.testing.assert_allclose(matrix@z['field_coefficients'],2.,atol=1e-7)
            with source.open('ab') as handle:handle.write(b'changed')
            with self.assertRaises(ValueError):radial_source_path(output/row['path'],verify=True)

    def test_blacklist_requires_auditable_reasons(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'blacklist.json'
            path.write_text(json.dumps(dict(families=[dict(family_id='a',reason='reviewed source issue')])))
            self.assertEqual(read_blacklist(path)['families']['a']['reason'],'reviewed source issue')
            path.write_text(json.dumps(dict(families=[dict(family_id='a')])))
            with self.assertRaises(ValueError):read_blacklist(path)
        with self.assertRaises(ValueError):RadialExportConfig(max_surface_rms_relative=-1.)


if __name__=='__main__':unittest.main()
