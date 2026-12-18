"""Matched numerical controls for the Bcat kernels used by cell reconstruction."""
from time import perf_counter
import numpy as np
import pandas as pd
import tifffile

import run_bcat_signal as sig
from run_cell_apical import folder,io,NAMES


def projection(name,side):
    path = io.field_dir(name,side)
    if side=='apical':
        vol = sig.registered.two.volume(name)
        vol.update(labels=tifffile.memmap(sig.ap.previous.files(name)['labels'],mode='r'),
                   label_id=int(name.split('_')[-1]))
        with np.load(path/'tracks.npz') as z:
            bank = sig.dense.Paths.apical(z['adjusted'],z)
        with np.load(path/'level0.npz') as z:
            v,f = z['xyz'],z['faces']
    else:
        v,f,_,_,bank,vol,_ = sig.inputs(name,side)
    orig = f
    n = len(v)
    pieces = []
    for level in range(3):
        if level==0:
            ids = np.arange(n)[:,None]
            w = np.ones_like(ids)
        else:
            f,ids,w,edge = sig.dense.subdivide(f,n,level-1,orig)
            n += len(ids)
        for flag in (True,False):
            bank.sample(vol,ids[:100],w[:100],accelerated=flag)
        start = perf_counter()
        values = bank.sample(vol,ids,w)
        seconds = perf_counter()-start
        start = perf_counter()
        ref = bank.sample(vol,ids,w,accelerated=False)
        previous = perf_counter()-start
        with np.load(path/f'level{level}.npz') as z:
            saved = z['signal'][-len(ids):]
        finite = np.isfinite(ref)
        mask_errors = np.sum(finite!=np.isfinite(values))
        error = np.abs(ref-values)
        row = dict(name=name,side=side,level=level,sites=len(ids),seconds=seconds,previous=previous,
                   missing_changed=mask_errors,speedup=previous/seconds,
                   max_error=np.nanmax(error),mean_error=np.nanmean(error),
                   replay_mask=np.sum(np.isfinite(saved)!=finite),replay_max=np.nanmax(abs(saved-ref)))
        pieces.append(row)
        print(name,side,level,mask_errors,row['max_error'],row['replay_mask'],row['replay_max'],
              round(seconds,3),round(previous,3),flush=True)
    return pieces


def replay(name):
    """Check every optimized checkpoint against the frozen notebook 40 arrays."""
    import run_bcat_repairs as source
    from organograph.segmentation.membrane_splines import Splines
    from run_cell_apical import network,OUT
    start = perf_counter()
    r = source.rc
    mr = source.mr
    results = []
    def check(net,step,begin):
        end = perf_counter()
        dest = folder(name,'benchmark',step)
        network(dest,net)
        ref = source.OUT/name/'40'/step
        error = compare_network(dest,ref)
        row = dict(name=name,step=step,seconds=end-begin,cumulative=end-start,
                   identical=error==0,max_error_um=error)
        print(row,flush=True)
        results.append(row)
        pd.DataFrame(results).to_csv(folder(name,'benchmark')/'basal.csv',index=False)
    def resume(step):
        dest = folder(name,'benchmark',step)
        net = r.study.fit.restore(dest/'model.npz',source.OUT/name/'fine/partition.npz',r.fit.shape(name,'basal'))
        r.study.set_metric(net,name)
        net.evidence = r.field(name,clip=True)
        return r.study.load_curves(net,dest/'curves.npz')
    def smooth(net,step,**kwargs):
        begin = perf_counter()
        model = Splines(net,r.field(name))
        opt = model.solve(**kwargs)
        trial,_ = model.lift(opt.x)
        check(trial,step,begin)
        return trial
    net = r.resume(name,'fine','ends_arc')
    p = mr.Policy(spacing=.40,gain=.093,split=.429,merge=.222,expanded=True,guarded=True)
    model = mr.Review(net,r.field(name),source.projections(name),policy=p)
    net = model.interiors(net)
    check(net,'guard1',start)
    begin = perf_counter()
    net = model.pairs(net,level=1)
    check(net,'guard2',begin)
    smooth(resume('guard2'),'regular',stiffness=.33,anchor=.052,steps=55)
    net = resume('regular')
    begin = perf_counter()
    p = mr.Policy(spacing=.30,gain=.076,split=.421,merge=.19,expanded=True,guarded=True,late=True)
    field = r.field(name)
    field.values = np.clip(field.values,0.,1.5)**.64
    model = mr.Review(net,field,source.projections(name),policy=p)
    net = model.interiors(model.pairs(net,level=2),depth=2)
    check(net,'sensitive',begin)
    smooth(resume('sensitive'),'checked',stiffness=.36,anchor=.071,steps=72)
    root = OUT/name/'apical'
    for key in ('initial','splits','pairs','joint','faint','checked'):
        compare_network(root/'repeat'/key,root/'guard'/key)


def compare_network(new,old):
    edges = pd.read_csv(new/'edges.csv')
    pd.testing.assert_frame_equal(edges,pd.read_csv(old/'edges.csv')[edges.columns])
    with np.load(old/'network.npz') as a,np.load(new/'network.npz') as b:
        for key in ('segment_faces','segment_edge'):
            np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_allclose(a['segments'],b['segments'],atol=1.e-5,rtol=0.)
        return np.max(abs(a['segments']-b['segments']))


def registration(name):
    """Check the focal settings at interleaved fractions of the tissue thickness."""
    from run_cell_reconstruction import Study
    from run_cell_walls import EXTENDED
    rows = []
    for key in ('strong_fit12','side_soft12','side_joint12','side_main12','hybrid14','passive14','close16'):
        s = Study(name,key)
        s.model.check = np.array([.47,.635,.785,.935])
        before = s.report('straight')
        s.move(s.straight,EXTENDED['fine'],spacing=1.05)
        after = s.report('curved')
        area = s.apex.areas()[np.unique(s.seam.owners)]
        from organograph.segmentation.cell_geometry import cell_metrics
        stats = cell_metrics(s.base,s.apex,s.seam)
        q = stats['apical_perimeter_um']/np.sqrt(area)
        row = dict(name=name,run=key,straight=before['contrast'],curved=after['contrast'],
                   q90=np.quantile(q,.9),height=np.median(stats['height_um']),
                   outside=after['outside'],tiny=int((area<2.).sum()))
        rows.append(row)
        print(row)
        del s
    pd.DataFrame(rows).to_csv(folder(name,'map')/'depth_control.csv',index=False)


def matching(name):
    """Compare exact solves over one cached cloud with rebuilding the candidate geometry."""
    from run_cell_assignment import inputs,repairs,mono,POLICIES
    start = perf_counter()
    source = repairs.restore(name,'checked')
    t,cloud,roles = inputs(name)
    loaded = perf_counter()
    options = mono.Candidates(source,t,cloud,roles)
    built = perf_counter()
    policies = ('fewer_moves','base','flexible')
    for key in policies:
        fit = options.solve(POLICIES[key][0])
        ref = pd.read_csv(folder(name,'assignment',key)/'shuffle.csv',float_precision='round_trip')
        np.testing.assert_array_equal(fit.assigned_patch,ref.assigned_patch)
        np.testing.assert_allclose(fit[list('xyz')],ref[list('xyz')],atol=1.e-10)
    begin = perf_counter()
    for _ in range(4):
        for key in policies:
            options.solve(POLICIES[key][0])
    per = (perf_counter()-begin)/(len(policies)*4)
    row = dict(name=name,points=len(t),candidates=len(cloud),load=loaded-start,build=built-loaded,
               solve=per,three_separate=3*(built-loaded+per),three_reused=built-loaded+3*per)
    print(row)
    pd.DataFrame([row]).to_csv(folder(name,'benchmark')/'matching.csv',index=False)


def verify(name,replay):
    """Check isolated replay against the research output and immutable measurements."""
    from pathlib import Path
    import inspect_cells as data
    other = Path(replay)/name
    base = data.CLUSTER if (other/'assignment/balanced/vacancies.csv').exists() else data.OUT
    ref = base/name
    source = data.basal(name,step='reference')['nuclei']
    t = data.audit(name,base=base)
    p = data.cells(name,base=base)
    if base==data.CLUSTER:
        v = data.vacancies(name)
        assert set(p.loc[p.artificial,'patch_id'])==set(v.loc[v.eligible,'patch_id'])
        assert set(v.loc[~v.eligible,'neighbor'])<=set(p.loc[~p.artificial,'patch_id'])
        assert p.absorbed.sum()==(~v.eligible).sum()
        for f in ('vacancies.csv','vacancy_edges.csv'):
            pd.testing.assert_frame_equal(*(pd.read_csv(d/'assignment/balanced'/f)
                                            for d in (ref,other)),check_exact=True)
    raw = t.loc[~t.artificial]
    keys = ['cell_id','source_row','measured_x','measured_y','measured_z']
    pd.testing.assert_frame_equal(raw[keys].reset_index(drop=True),source[keys],check_exact=True)
    kept = t[t.active].sort_values('assigned_patch')
    np.testing.assert_array_equal(kept.assigned_patch,p.patch_id)
    np.testing.assert_array_equal(kept.containing_patch,p.patch_id)
    np.testing.assert_array_equal(kept.cell_id,p.cell_id)
    assert t.cell_id.is_unique and p.patch_id.is_unique and not p.vacant.any()
    assert p.occupancy.eq(1).all() and p.shift_um.max()<=5.+1.e-7
    assert t.loc[t.artificial,'inside_3d'].eq(True).all()
    pairs = t[t.paired_removed]
    retained = raw.set_index('cell_id').loc[pairs.partner_id]
    assert retained.active.all() and not pairs.active.any()
    assert (retained.projection_um.to_numpy()<pairs.projection_um.to_numpy()).all()
    roots = ref/'reconstruction',other/'reconstruction'
    for f in ('cells.csv','nuclei.csv','audit.csv','edges.csv'):
        pd.testing.assert_frame_equal(*(pd.read_csv(d/f) for d in roots),check_exact=True)
    for f in ('basal.npz','apical.npz','walls.npz'):
        with np.load(roots[0]/f) as a, np.load(roots[1]/f) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:
                np.testing.assert_array_equal(a[k],b[k])
    for key in ('final','apical/flexible/joint'):
        assert compare_network(other/key,ref/key)==0
    print(name,len(p),'cells,',len(raw),'original records, replay identical')


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='verify':
        for name in sys.argv[3:] or NAMES:
            verify(name,sys.argv[2])
        sys.exit(0)
    if len(sys.argv)>1 and sys.argv[1] in ('replay','matching','registration'):
        actions = dict(replay=replay,matching=matching,registration=registration)
        actions[sys.argv[1]](sys.argv[2])
        sys.exit(0)
    for name in NAMES:
        rows = [r for s in ('basal','apical') for r in projection(name,s)]
        pd.DataFrame(rows).to_csv(folder(name)/'projection_timings.csv',index=False)
