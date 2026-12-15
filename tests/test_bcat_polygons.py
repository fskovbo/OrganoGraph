"""Straightness on the surface and missing-boundary recovery, independent of nuclei."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial import Voronoi
from organograph.segmentation.bcat import SurfaceGraph
from organograph.segmentation.bcat_polygons import (
    PolygonParameters,SurfaceGeometry,PolygonNetwork,LocalChart,ChartError,
    split_proposal,merge_proposal,improve_topology,describe_network,_signed_area,_basis,
)


def plane(n=65,step=.5,curved=False):
    y,x=np.indices((n,n));x=x.ravel()*step;y=y.ravel()*step
    z=.015*x*x+.01*y*y if curved else np.zeros(len(x))
    v=np.column_stack([x,y,z]);a=np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    f=np.r_[np.c_[a,a+1,a+n+1],np.c_[a,a+n+1,a+n]]
    return SimpleNamespace(v=v,f=f)


def honeycomb(outer_ring=False):
    mesh=plane(n=89 if outer_ring else 65);surface=SurfaceGraph(mesh);geometry=SurfaceGeometry(surface)
    centers=np.array([(x+(3 if j%2 else 0),y) for j,y in enumerate(np.arange(-6,40,3*np.sqrt(3))) for x in np.arange(-6,40,6)])
    vor=Voronoi(centers);network=PolygonNetwork(geometry,np.zeros(len(mesh.v)),np.ones(len(mesh.v)),
        PolygonParameters(topology_rounds=1,max_changes_per_round=1,proposals_to_refine=3))
    if outer_ring:
        vor.vertices[:] += 6.
    mapping={}
    for i,point in enumerate(centers):
        region=vor.regions[vor.point_region[i]]
        if not region or -1 in region:continue
        xy=vor.vertices[region]
        if np.any(xy<1) or np.any(xy>mesh.v[:,0].max()-1):continue
        for k in region:
            if k not in mapping:mapping[k]=network.add_corner(np.r_[vor.vertices[k],0.])
        cycle=tuple(mapping[k] for k in region)
        if _signed_area(xy)<0:cycle=cycle[::-1]
        network.cells[i]=cycle;network.cell_normals[i]=np.array([0.,0.,1.]);network.source_cells[i]=(i,)
    evidence=np.zeros(len(mesh.v))
    for edge in network.edges():
        a,b=(network.xyz[k] for k in edge);d=b-a
        t=np.clip((mesh.v-a)@d/(d@d),0,1)
        distance=np.linalg.norm(mesh.v-(a+t[:,None]*d),axis=1)
        evidence=np.maximum(evidence,np.exp(-distance**2/(2*.4**2)))
    network.evidence=evidence
    return network


class TestSurfacePolygons(unittest.TestCase):
    def test_curved_edges_are_straight_in_chart_and_on_original_faces(self):
        surface=SurfaceGraph(plane(curved=True));geometry=SurfaceGeometry(surface)
        center=surface.centres[len(surface.f)//3]
        chart=geometry.chart(center,9.)
        points=chart.lift([[-2.,-1.],[2.,1.]])
        segments,faces=chart.line(*points)
        uv=(segments.reshape(-1,3)-chart.origin)@chart.basis
        direction=uv[-1]-uv[0]
        cross=(uv[:,0]-uv[0,0])*direction[1]-(uv[:,1]-uv[0,1])*direction[0]
        np.testing.assert_allclose(cross,0,atol=1e-9)
        triangles=surface.v[surface.f[faces]];normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        np.testing.assert_allclose(np.einsum('nij,nj->ni',segments-triangles[:,0,None],normals),0,atol=1e-9)
        self.assertGreater(np.linalg.norm(segments[:,1]-segments[:,0],axis=1).sum(),np.linalg.norm(points[1]-points[0]))
        with self.assertRaises(ChartError):chart.line(points[0],points[1]+[50,0,0])

    def test_fixed_connectivity_and_shared_endpoints(self):
        network=honeycomb();cycles=network.cells.copy();edges=network.edges()
        before=network.objective();network.optimize(steps=(.2,))
        self.assertEqual(network.cells,cycles);self.assertEqual(network.edges(),edges)
        self.assertLessEqual(network.objective(),before+1e-8)
        result=describe_network(network)
        self.assertTrue(result['edges'].valid.all())
        for row in result['edges'].itertuples():
            lines=result['segments'][result['segment_edge']==row.edge_id]
            np.testing.assert_allclose(lines[0,0],network.xyz[row.corner_a],atol=1e-7)
            np.testing.assert_allclose(lines[-1,1],network.xyz[row.corner_b],atol=1e-7)

    def test_recovers_a_deliberately_deleted_membrane(self):
        truth=honeycomb();candidates=[]
        for edge,cells in truth.edges().items():
            if len(cells)==2 and all(len(truth.cells[c])==6 for c in cells):
                midpoint=np.mean([truth.xyz[k] for k in edge],axis=0)
                candidates.append((np.linalg.norm(midpoint[:2]-[16,16]),edge))
        edge=min(candidates)[1];a,b=(truth.xyz[k].copy() for k in edge)
        broken,info=merge_proposal(truth,edge)
        self.assertEqual(len(broken.cells[info['cell_a']]),8)
        # Erase only the interior of this membrane; neighbouring walls stay visible.
        points=truth.geometry.surface.v;d=b-a;t=(points-a)@d/(d@d)
        distance=np.linalg.norm(points-(a+t[:,None]*d),axis=1)
        erase=(distance<.75)&(t>.05)&(t<.95)
        broken.evidence=broken.evidence.copy();broken.evidence[erase]=0.
        before=broken.objective();recovered,log=improve_topology(broken)
        self.assertEqual(int(log.accepted.sum()),1,log[['reason','improvement']].to_string())
        self.assertEqual(log.loc[log.accepted,'kind'].iloc[0],'split')
        self.assertEqual(len(recovered.cells),len(truth.cells))
        self.assertLess(recovered.objective(),before)
        new_edge=next(iter(recovered.new_edges));endpoints=np.array([recovered.xyz[k] for k in new_edge])
        error=min(np.linalg.norm(endpoints-[a,b],axis=1).max(),np.linalg.norm(endpoints-[b,a],axis=1).max())
        self.assertLess(error,1.3)
        self.assertTrue(all(5<=len(recovered.cells[c])<=7 for c in recovered.edges()[new_edge]))

    def test_removes_unsupported_small_cell_split(self):
        truth=honeycomb();cell=min(truth.cells,key=lambda c:np.linalg.norm(np.mean([truth.xyz[k] for k in truth.cells[c]],axis=0)[:2]-[16,16]))
        split,info=split_proposal(truth,cell,0,3)
        p=split.p
        # Half of a regular cell is below the broad minimum cell area.
        self.assertTrue(any(split.cell_shape(c)['area']<p.min_area_um2 for c in (cell,info['cell_b'])))
        restored,log=improve_topology(split)
        self.assertGreater(int(log.accepted.sum()),0)
        self.assertIn('merge',log.loc[log.accepted,'kind'].tolist())
        self.assertEqual(len(restored.cells),len(truth.cells))
        self.assertTrue(all(len(cells)<=2 for cells in restored.edges().values()))

    def test_no_shape_invention_in_uniform_region(self):
        network=honeycomb();edge=next(e for e,c in network.edges().items() if len(c)==2)
        network,_=merge_proposal(network,edge);network.evidence=np.zeros_like(network.evidence)
        result,log=improve_topology(network)
        self.assertEqual(result.cells,network.cells);self.assertEqual(len(log),0)

    def test_parameter_validation(self):
        for kwargs in ({'min_sides':2},{'max_sides':4},{'edge_samples':1},{'corner_steps_um':(-.2,)},{'min_area_um2':300}):
            with self.assertRaises(ValueError):PolygonParameters(**kwargs)


if __name__=='__main__':unittest.main()
