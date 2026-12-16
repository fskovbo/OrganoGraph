"""Inspection of basal conflicts, curved ribbons and tracked raw Bcat cross sections."""
import numpy as np
from . import local_review, two_surfaces as view
from ..segmentation import tissue_walls as walls


def _reference(result):
    h = result['walls']
    return h[h.test.eq('reference')].reset_index(drop=True)


def _path(result,index):
    paths = result['paths']
    def joined(field):
        a,b = (paths[k+'_'+field][index] for k in ('basal','apical'))
        return np.concatenate([a[:0:-1],b])
    xyz = joined('path')
    valid = np.isfinite(xyz).all(axis=1)
    return xyz[valid],joined('tangent')[valid],joined('rise')[valid]


def section(result,index,volume):
    """Show the raw, locally resliced volume with the tracked center overlaid."""
    import matplotlib.pyplot as plt
    row = _reference(result).iloc[index]
    xyz,tangent,rise = _path(result,index)
    if len(xyz)<2:
        fig,ax = plt.subplots(figsize=(8,2))
        ax.text(.5,.5,'Insufficient tissue for a cross section',ha='center')
        return fig
    depth = np.arange(len(xyz))*.75
    normal = walls.unit(np.cross(tangent,np.gradient(xyz,axis=0)))
    offsets = np.linspace(-5.,5.,81)
    raw = walls._sample(volume,xyz[:,None]+normal[:,None]*offsets[None,:,None])
    fig,(ax,plot) = plt.subplots(2,1,figsize=(10,4.2),sharex=True,height_ratios=[2.6,1.],
                                layout='constrained')
    finite = raw[np.isfinite(raw)]
    lo,hi = np.percentile(finite,[4,99.5]) if len(finite) else (0,1)
    ax.imshow(raw.T,aspect='auto',origin='lower',extent=[-.375,depth[-1]+.375,-5,5],
              cmap='magma',interpolation='bilinear',vmin=lo,vmax=hi)
    ax.axhline(0,color='#70ffe4',lw=.8,ls='--')
    ax.set_ylabel('Across wall (µm)')
    ax.set_title(f'{row.first_id}  /  {row.second_id}    ·    {row.verdict}')
    plot.axhline(.1,ls=':',lw=1,color='#48586c')
    plot.plot(depth,rise,color='#147c80',marker='.',lw=1.5)
    plot.fill_between(depth,0,rise,where=rise>.1,color='#59c5ae',alpha=.3)
    plot.set(xlabel='Basal  →  apical   ·   distance along guide (µm)',ylabel='Local rise')
    for axis in (ax,plot):
        axis.axvline(row.basal_length_um,ls='--',lw=1,color='#44aaff')
    fig.suptitle(result['final']['registration'].label,fontsize=10)
    return fig


def ribbon(result,index):
    """Cropped physical surfaces, the two unprojected nuclei and the tested separator."""
    import plotly.graph_objects as go
    row = _reference(result).iloc[index]
    rec = result['start']
    path,tangent,rise = _path(result,index)
    fig = go.Figure()
    for side,center in [('basal',path[0]),('apical',path[-1])]:
        mesh = rec[side]
        points = mesh['sample_xyz']
        f = mesh['sample_faces']
        dist = np.linalg.norm(points-center,axis=1)
        ids,inv = np.unique(f[(dist[f]<11.).all(axis=1)],return_inverse=True)
        tri = inv.reshape(-1,3)
        values = mesh['view_joint_filtered']
        lo,hi = view.surface_display_limits(values[ids] if len(ids) else values)
        args = dict(name=side.title(),legendgroup=side,showlegend=True)
        fig.add_trace(go.Mesh3d(x=points[ids,0],y=points[ids,1],z=points[ids,2],
             i=tri[:,0],j=tri[:,1],k=tri[:,2],intensity=values[ids],cmin=lo,cmax=hi,
             colorscale='Viridis',opacity=.78,showscale=False,hoverinfo='skip',**args))
        edges = mesh['segments']
        edges = edges[(np.linalg.norm(edges-center,axis=2)<11.).all(axis=1)]
        line = np.pad(edges,((0,0),(0,1),(0,0)),constant_values=np.nan).reshape(-1,3)
        fig.add_trace(go.Scatter3d(x=line[:,0],y=line[:,1],z=line[:,2],mode='lines',
                       line=dict(color='#202035',width=3),legendgroup=side,showlegend=False,hoverinfo='skip'))
    xyz = rec['apical']['nuclei_xyz'][[row.i,row.j]]
    fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',
                  text=[row.first_id,row.second_id],name='Measured nuclei',hovertemplate='%{text}<extra></extra>',
                  marker=dict(size=6,color=['#fe723a','#4985ff'])))
    if len(path)>1:
        sheet = path[:,None]+np.array([-1.6,1.6])[:,None]*tangent[:,None]
        fig.add_trace(go.Surface(x=sheet[:,:,0],y=sheet[:,:,1],z=sheet[:,:,2],showscale=True,
                      surfacecolor=np.repeat(rise[:,None],2,axis=1),cmin=0,cmax=.6,
                      colorscale=[[0,'#b3b6c0'],[.17,'#f8db71'],[1,'#089a89']],opacity=.83,
                      colorbar=dict(title='Rise',len=.55),name='Tested ribbon'))
    fig.add_trace(go.Scatter3d(x=path[:,0],y=path[:,1],z=path[:,2],name='Track',
                               mode='lines',line=dict(color='#1b2736',width=3)))
    fig.update_layout(scene=dict(aspectmode='data',**{k+'axis':dict(visible=False) for k in 'xyz'}),
        height=475,margin=dict(t=5,b=5,l=0,r=45),legend=dict(x=0,y=1))
    return fig


def wall_viewer(results,volume,initial):
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display
    name = w.Dropdown(options=list(results),value=initial)
    case = w.Dropdown(layout={'width':'590px'})
    text,output = w.HTML(),w.Output()
    state = {}
    def draw(change=None):
        if case.value is None or state.get('busy'):
            return
        r = results[name.value]
        row = _reference(r).iloc[case.value]
        if state.get('name')!=name.value:
            state.update(name=name.value,vol=volume(name.value))
        text.value = (f"<b>{r['final']['registration'].label}</b><br>"
                      f"{row.verdict} · basal {row.basal_status} ({row.basal_edge_um:.2f} µm to edge)"
                      f" · apical {row.apical_status} · coverage {row.basal_coverage:.0%} / {row.apical_coverage:.0%}")
        output.clear_output(wait=True)
        with output:
            display(ribbon(r,case.value))
            fig = section(r,case.value,state['vol'])
            display(fig)
            plt.close(fig)
    def options(change=None):
        state['busy'] = True
        rows = _reference(results[name.value])
        order = rows.assign(control=rows.patch.eq(-2)).sort_values(['control','verdict','patch'])
        case.options = [(f"{'Patch '+str(row.patch) if row.patch>=0 else 'Control' if row.patch==-2 else 'Pair'}"
                         f" · {row.first_id.split('_')[-1]} / {row.second_id.split('_')[-1]}"
                         f" · {row.verdict} · {row.basal_status}",row.Index) for row in order.itertuples()]
        if len(order):
            case.index = 0
        state['busy'] = False
        draw()
    case.observe(draw,names='value')
    name.observe(options,names='value')
    options()
    return w.VBox([w.HBox([name,case]),text,output]),dict(name=name,case=case,text=text)


def viewer(results,initial):
    """Keep the basal mesh, assignments, pair labels and patch diagnostics synchronized."""
    import ipywidgets as w
    from IPython.display import display
    import matplotlib.pyplot as plt
    stage = w.ToggleButtons(options=[('Notebook 30','start'),('Joint review','final')],value='final')
    case = w.Dropdown(layout={'width':'465px'})
    text,detail = w.HTML(),w.Output()
    def records():
        return {name:x[stage.value] for name,x in results.items()}
    panel,ctrl = view.basal_pairs_widget(records(),initial=initial)
    name = ctrl['name']
    state = {}

    def select(event=None):
        if state.get('busy'):
            return
        r = results[name.value]
        rec = r[stage.value]
        ctrl['focus'].index = 0
        local_review._zoom(ctrl['figure'],rec['basal'],case.value)
        text.value = f"<b>{rec['registration'].label}</b>"
        detail.clear_output()
        if case.value is not None:
            text.value += ' · '+state['notes'][case.value]
            with detail:
                fig = view.comparison(dict(r['final'],basal_before=r['start']['basal']),
                                      'basal',case.value,patch=True)
                display(fig)
                plt.close(fig)

    def options(change=None):
        r = results[name.value]
        b = r['final']['basal']
        notes = {}
        for v in b['vacancies'].query("test=='reference'").itertuples():
            notes[v.parent] = (f'{v.category} · area {v.area_ratio:.2f}× · '
                               f'weakest edge {v.weakest:.0%}')
        for d in b['decisions'].query("kind=='Split'").itertuples():
            notes[d.parent] = f'{d.reason} · area {d.area_ratio:.2f}× · {d.alternatives} alternatives'
        if len(b['replay']):
            for c,group in b['replay'].groupby('parent'):
                notes[c] = (f'Notebook 30 · {"split" if group.original_split.iloc[0] else "intact"}'
                            f' · reproduced {group.agrees.sum()}/{len(group)} times')
        state.update(busy=True,notes=notes)
        case.options = [('Overview',None)]+[(f'{c} · {notes[c]}',c) for c in sorted(notes)]
        case.index = 0
        state['busy'] = False
        select()
    def switch(event):
        ctrl['refresh'](records())
        select()
    def pairing(event):
        if ctrl['focus'].value is not None:
            state['busy'] = True
            case.index = 0
            state['busy'] = False
            detail.clear_output()
            rec = records()[name.value]
            text.value = rec['registration'].label
            if stage.value=='final':
                pair = rec['apical']['pairs'].loc[ctrl['focus'].value]
                text.value += f" · {pair.verdict} · pair selected {pair.selection_rate:.0%} of runs"
                if pair.conflicting:
                    text.value += " · <b>Conflicting orientation · review before use</b>"
    case.observe(select,names='value')
    ctrl['focus'].observe(pairing,names='value')
    name.observe(options,names='value')
    stage.observe(switch,names='value')
    options()
    ctrl.update(case=case,stage=stage,text=text)
    return w.VBox([stage,case,text,panel,detail]),ctrl


def diagnostics(tables):
    """Distinguish a nearby fitted side from correct localization and show area errors."""
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    control = tables['walls'].query("test=='reference' and patch==-2")
    x = np.arange(3)
    a = tables['areas'].query('donor')
    for name,g in a.groupby('organoid'):
        errors = [100*np.median(np.abs(g[k]/g.area-1.)) for k in ('old_target','reference','expected')]
        axes[0].plot(x,errors,'o-',label=name.split('day4p5_')[-1])
    axes[0].set(xticks=x,xticklabels=['Previous','4 rings','Geometry'],ylabel='Median absolute error (%)',
                title='Single-occupant areas')
    axes[0].legend(frameon=False,fontsize=8)
    for correct,col,label in [(True,'#157c77','Shared side'),(False,'#cd5136','Different side')]:
        g = control[control.basal_edge.eq(control.control_edge)==correct]
        axes[1].scatter(g.basal_edge_um,g.basal_alignment,s=15,alpha=.72,color=col,label=label)
    axes[1].axhline(.72,ls=':',color='gray')
    axes[1].axvline(1.25,ls=':',color='gray')
    axes[1].set(xlabel='Endpoint to edge (µm)',ylabel='Orientation agreement',title='Endpoint controls')
    axes[1].legend(frameon=False,fontsize=8)
    v = tables['vacancies'].copy()
    v['consistent'] = v.groupby(['organoid','parent']).category.transform('nunique')==1
    counts = v[v.test=='reference'].groupby(['category','consistent']).size().unstack(fill_value=0)
    y = np.arange(len(counts))
    total = counts.sum(axis=1)
    axes[2].barh(y,total,color='#becbd8',label='Changed with depth')
    axes[2].barh(y,counts.get(True,np.zeros(len(y))),color='#157c77',label='Same at all depths')
    axes[2].set(yticks=y,yticklabels=[s.replace('Possible ','').replace('Projected occupant, no owner',
                  'Unassigned occupant').replace('Check shared boundary','Check boundary') for s in counts.index],
                xlabel='Patches',title='Vacancy hypotheses')
    axes[2].legend(frameon=False,fontsize=8,loc='lower right',bbox_to_anchor=(1,.4))
    return fig


def vacancy_examples(results,table):
    """Fixed local tangent views of the depth-consistent boundary and fragment cases."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    cases = table[table.consistent & table.category.isin(['Check shared boundary','Possible fragment'])]
    if not len(cases):
        return
    cols = min(4,len(cases))
    rows = (len(cases)+cols-1)//cols
    fig,axes = plt.subplots(rows,cols,figsize=(3.45*cols,3.8*rows),squeeze=False,layout='constrained')
    for ax,r in zip(axes.flat,cases.itertuples()):
        b = results[r.organoid]['final']['basal']
        e = b['edges']
        around = (e.cell_a==r.parent)|(e.cell_b==r.parent)
        selected = around.to_numpy()[b['segment_edge']]
        weak = (around&((e.cell_a==r.neighbor)|(e.cell_b==r.neighbor))).to_numpy()[b['segment_edge']]
        xyz,faces = b['sample_xyz'],b['sample_faces']
        segments = b['segments']
        corners = np.unique(segments[selected].reshape(-1,3),axis=0)
        origin = corners.mean(0)
        normal = walls.unit(b['normals'][view.cKDTree(xyz).query(corners)[1]].mean(0))
        basis = view._basis(normal[None])[0].T
        radius = max(8.,1.4*np.linalg.norm(corners-origin,axis=1).max())
        keep = (np.linalg.norm(xyz-origin,axis=1)<1.65*radius)&((b['normals']@normal)>.3)
        visible = keep[faces].all(axis=1)
        ids,tri = np.unique(faces[visible],return_inverse=True)
        a = b['view_joint_filtered'][ids]
        lo,hi = view.surface_display_limits(a)
        ax.tripcolor(*((xyz[ids]-origin)@basis).T,tri.reshape(-1,3),np.nan_to_num(a),
                     cmap='viridis',vmin=lo,vmax=hi,shading='gouraud')
        for mask,color,width in [(visible[b['segment_faces']],'#15192a',1.),(selected,'white',1.8),
                                 (weak,'#ff8150',3.3)]:
            ax.add_collection(LineCollection((segments[mask]-origin)@basis,colors=color,linewidths=width))
        points = b['projected_xyz']
        local = points[np.linalg.norm(points-origin,axis=1)<1.6*radius]
        ax.scatter(*((local-origin)@basis).T,s=22,color='#ffd34d',edgecolors='#141933')
        ax.set(title=f"{r.organoid.split('day4p5_')[-1]} · {r.parent}   /   {r.neighbor}\n"
                     f"{r.category} · {r.area_ratio:.2f}×",
               aspect='equal',xticks=[],yticks=[],xlim=(-radius,radius),ylim=(-radius,radius))
        ax.plot([-radius+1,-radius+4],[-radius+1]*2,color='white',lw=3)
    for unused in list(axes.flat)[len(cases):]:
        unused.axis('off')
    fig.suptitle('White outline · vacant patch      Orange · weakest edge      Gold · projections      Bar · 3 µm')
    return fig

