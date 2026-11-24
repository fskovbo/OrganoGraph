import numpy as np
from scipy.sparse import csr_matrix
from organograph.crypt_morphology.lineage_fields import owner_probabilities,transfer_probabilities,sample_radial_field
from organograph.graph.lineages import LINEAGES


def test_noncontiguous_cell_ids_and_unassigned_are_not_missing():
    p,valid=owner_probabilities([12,3,99,-1],[3,12],[0,len(LINEAGES)-1])
    assert valid.tolist()==[True,True,False,False]
    assert p[0,-1]==1 and p[1,0]==1 and p[2:].sum()==0


def test_interpolation_and_missing_mass():
    parent=np.zeros((3,len(LINEAGES)));parent[0,0]=1;parent[1,-1]=1
    t=csr_matrix([[.5,.5,0],[.5,0,.5],[0,0,1]])
    p,a=transfer_probabilities(parent,t,np.array([[0,0,0],[1,0,0],[1.1,0,0]]))
    assert np.allclose(p.sum(1),1)
    assert p[0,0]==.5 and p[0,-1]==.5 and p[1,0]==1 and p[2,0]==1
    assert a['filled_vertex_fraction']==1/3


def test_constant_probability_field_survives_radial_projection(monkeypatch):
    import organograph.crypt_morphology.lineage_fields as module
    from types import SimpleNamespace
    monkeypatch.setattr(module,'reconstruct_radial',lambda rep,q:np.column_stack([np.full(len(q),.2),np.full(len(q),.3),np.zeros(len(q))]))
    vertices=np.array([[0.,0,0],[1,0,0],[0,1,0]]);faces=np.array([[0,1,2]])
    values=np.zeros((3,len(LINEAGES)));values[:,0]=.3;values[:,-1]=.7
    result,a=sample_radial_field(SimpleNamespace(frame=SimpleNamespace(scale=1)),vertices,faces,values,rings=3,sectors=8)
    assert result.shape==(3,8,len(LINEAGES)) and np.allclose(result[...,0],.3) and np.allclose(result[...,-1],.7)
    assert a['projection_max_relative']<1e-12
