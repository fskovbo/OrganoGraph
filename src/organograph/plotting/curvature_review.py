"""Aligned comparisons of continuous basal boundaries and wall tracks."""
import numpy as np
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
from ..segmentation import bcat_polygons as poly


def traces(net):
    """Fixed surface segments and incident polygons for any stage."""
    lines, faces, cells = [], [], []
    for edge, pair in net.edges().items():
        curve, ids = net.edge_line(edge)
        lines.extend(curve)
        faces.extend(ids)
        cells.extend([pair]*len(ids))
    return dict(segments=np.asarray(lines), segment_faces=np.asarray(faces), owners=np.asarray(cells))


class Comparison:
    def __init__(self, base, field, image, stages, nuclei=None):
        self.base, self.field, self.image = base,field,image
        self.vertex = cKDTree(base.geometry.surface.v)
        self.stages = stages
        self.nuclei = nuclei

    def chart(self, c):
        xyz = np.array([self.base.xyz[j] for j in self.base.cells[c]])
        center = xyz.mean(0)
        normal = self.base.cell_normals[c]
        v = self.vertex.query(center)[1]
        d = self.field['direction'][v]
        vertical = poly._unit(d-normal*(normal@d))
        basis = np.stack((np.cross(vertical,normal),vertical),1)
        radius = max(6., np.max(abs((xyz-center)@basis))+3.0)
        chart = self.base.geometry.chart(center,2*radius,normal)
        return center,basis,radius,chart

    def gallery(self, patches, stages=None, *, title=None, show_nuclei=True):
        """One fixed frame at physical scale per row. The negative direction is vertical."""
        import matplotlib.pyplot as plt
        if stages is None:
            stages = list(self.stages)
        fig,axes = plt.subplots(len(patches),len(stages)+1,figsize=(3.25*(len(stages)+1),3.25*len(patches)),
                                squeeze=False, layout='constrained')
        for i,c in enumerate(patches):
            center,basis,r,chart = self.chart(c)
            uv = (chart.xyz-center)@basis
            values = self.image[chart.vertex_ids]
            keep = np.isfinite(values[chart.triangles]).all(1)
            for ax,key in zip(axes[i],[None,*stages]):
                if keep.any():
                    ax.tripcolor(*uv.T,chart.triangles[keep],np.nan_to_num(values),
                                 vmin=0,vmax=1.1,cmap='viridis',shading='gouraud',rasterized=True)
                ax.set(aspect='equal',facecolor='#e5edf0',xlim=(-r,r),ylim=(-r,r),xticks=[],yticks=[])
                ax.plot([-r+.65,-r+3.65],[-r+.7]*2,color='white',lw=2.2)
                ax.set_title(f'Patch {c} · Bcat' if key is None else key,fontsize=10)
                if key is None:
                    continue
                stage = self.stages[key]
                mask = np.isin(stage['segment_faces'],chart.faces)
                path = (stage['segments'][mask]-center)@basis
                # Physical field of view is identical even if topology and IDs changed.
                ax.add_collection(LineCollection(path,colors='#10072a',lw=1.55,capstyle='round'))
                ax.add_collection(LineCollection(path,colors='#ffffff',lw=.75,capstyle='round'))
                if self.nuclei is not None and show_nuclei:
                    pos = self.nuclei-center
                    local = np.linalg.norm(pos,axis=1)<1.5*r
                    xy = pos[local]@chart.basis
                    local_ids = np.flatnonzero(local)
                    seen = local_ids[np.linalg.norm(chart.lift(xy)-self.nuclei[local],axis=1)<.05]
                    ax.scatter(*(pos[seen]@basis).T,s=21,c='#ffb526',edgecolors='#14132a',lw=.8,zorder=4)
        if title:
            fig.suptitle(title,fontsize=12)
        return fig


def wall_sections(folder, source, samples, methods=('fixed','balanced'), *, title=None):
    """View the raw through-wall cross section and independently estimated trajectories."""
    import matplotlib.pyplot as plt
    import pandas as pd
    fig,axes = plt.subplots(len(samples),2,figsize=(10,2.7*len(samples)),squeeze=False,
                            layout='constrained',gridspec_kw={'width_ratios':[1.6,1]})
    with np.load(folder/f'{source}_entered.npz') as data:
        raw = dict(data)
    paths = {}
    for method in methods:
        suffix = 'cycle' if method in ('narrow','smooth','interior','broad') else 'entered'
        with np.load(folder/f'{source}_{method}_{suffix}.npz') as data:
            paths[method] = dict(data)
    ids = pd.read_csv(folder/'pairs.csv')
    colors = ['#ffc44c','#22e1f3','#ff70ce','#7bed62']
    for (a,b),i in zip(axes,samples):
        n = int(raw['length'][i])+1
        slab = raw['slab'][i,:n,2].T
        x = raw['entry'][i]+.75*np.arange(n)
        limit = np.nanquantile(slab,.985)
        a.imshow(slab,origin='lower',extent=(x[0]-.375,x[-1]+.375,-6.2,6.2),cmap='gray',
                 vmin=0,vmax=limit,aspect='auto',interpolation='bilinear')
        a.axhline(0,color='#98a7be',lw=.8,ls=':')
        b.axhline(0,color='#87909c',lw=1,ls=':')
        for j,key in enumerate(methods):
            data = paths[key]
            shift = data['xyz'][i,:n]-raw['xyz'][i,:n]
            y = np.sum(shift*raw['n'][i,:n],1)
            a.plot(x,y,lw=1.6,color=colors[j],label=key)
            b.plot(x,data['gain'][i,:n].clip(-.35,1.),lw=1.45,label=key,color=['#a15e0a','#008597','#ae388f','#21835b'][j])
        a.set(title=f"{source.capitalize()} edge {ids.at[i,source]} · sample {i}",
              ylabel='Across wall (µm)',xlabel='Distance along tissue field (µm)')
        a.legend(loc='lower right',facecolor='black',labelcolor='white',ncol=2,fontsize=8)
        b.set(title='Interleaved ray contrast',xlabel='Distance along tissue field (µm)',
              ylabel='Fractional rise',ylim=(-.36,1.02))
        b.legend(fontsize=8,loc='upper right',ncol=2)
    if title:
        fig.suptitle(title,fontsize=12)
    return fig


def watershed_traces(surface,labels):
    """Trace dual segments across triangles separating watershed labels."""
    ids = labels[surface.f]
    f,side = np.nonzero(ids!=np.roll(ids,-1,axis=1))
    v = surface.v
    line = np.stack((surface.centres[f],.5*(v[surface.f[f,side]]+v[surface.f[f,(side+1)%3]])),1)
    return dict(segments=line,segment_faces=f)


def compare_widget(load_view, names, options, start, *, choices, show_nuclei=True):
    """Three synchronized stage selectors. A single physical chart fixes position and scale."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    name,patch = start
    sample = w.Dropdown(options=[(n.split('_',1)[-1],n) for n in names],value=name)
    region = w.Dropdown(description='Patch',layout={'width':'180px'})
    layer = w.Dropdown(options=['Optimized','1.5–3 µm','3–4.5 µm','4.5–6 µm','6.5–8 µm'],
                       description='Layer',layout={'width':'220px'})
    marks = w.Checkbox(value=show_nuclei,description='Reference projections',indent=False)
    stages = [w.Dropdown(options=options,value=key,layout={'width':'225px'}) for key in choices]
    output = w.Output()
    status = w.HTML()
    state = {}

    def redraw(change=None):
        if state.get('busy'):
            return
        keys = list(dict.fromkeys(w.value for w in stages))
        status.value = 'Reading saved curves…'
        view = load_view(sample.value,keys,layer.index)
        if state.get('name')!=sample.value:
            state['busy'] = True
            ids = sorted(view.base.cells)
            region.options = [(str(i),i) for i in ids]
            region.value = patch if sample.value==name and patch in ids else ids[0]
            state.update(name=sample.value,busy=False)
        with output:
            output.clear_output(wait=True)
            chart = view.gallery([region.value],keys,show_nuclei=marks.value)
            display(chart)
            plt.close(chart)
        center = np.mean([view.base.xyz[j] for j in view.base.cells[region.value]],0)
        K = view.field['k'][view.vertex.query(center)[1]].prod()
        status.value = (f'Notebook 31 patch <b>{region.value}</b> · K = {K:.5f} µm⁻² · '
                        'White scale bar 3 µm · vertical axis follows the smaller principal curvature')

    def row(*values):
        return w.HBox(values,layout={'flex_flow':'row wrap'})
    for control in [sample,region,layer,marks,*stages]:
        control.observe(redraw,names='value')
    redraw()
    return w.VBox([row(sample,region,layer,marks),row(*stages),status,output]),dict(
        sample=sample,region=region,layer=layer,stages=stages,status=status)


def assignment_widget(read, names, stages, initial, *, default):
    """Rotate a single scene across assignments. Zoom always refers to the reference."""
    from . import two_surfaces as view, local_review
    import ipywidgets as w
    reference = {name:read(name,stages[0]) for name in names}
    panel,ctrl = view.basal_pairs_widget(reference,initial=initial)
    stage = w.Dropdown(options=stages,value=default,description='Fit',layout={'width':'380px'})
    patch = w.Dropdown(description='31 patch',layout={'width':'210px'})
    status = w.HTML()
    state = {}

    def refresh(change=None):
        name = ctrl['name'].value
        if state.get('name')!=name:
            state.update(name=name,busy=True)
            p = reference[name]['basal']['patches']
            patch.options = [('Overview',None)]+[(str(k),k) for k in sorted(p.patch_id)]
            patch.index = 0
            state['busy'] = False
        if state.get('stage')!=stage.value:
            updated = reference if stage.index==0 else {n:read(n,stage.value) for n in names}
            ctrl['refresh'](updated)
            state.update(stage=stage.value)
        if not state.get('busy') and change and change.owner is patch:
            ctrl['focus'].index = 0
            local_review._zoom(ctrl['figure'],reference[name]['basal'],patch.value)
        t = reference[name]['basal']['nuclei']
        delta = t[[f'offset_{k}_um' for k in 'xyz']].iloc[0].to_numpy()
        status.value = (f'<b>Registration ON</b> · {name} · measured XYZ + {tuple(delta.round(3).tolist())} µm. '
                        'Use the notebook 31 patch menu for a fixed location across fits.')

    for x in (ctrl['name'],stage,patch):
        x.observe(refresh,names='value')
    refresh()
    return w.VBox([w.HBox([stage,patch]),status,panel]),dict(ctrl,stage=stage,patch=patch)


def path_view(surfaces,pair,paths,radius=13.):
    """Two cropped surfaces in the same XYZ frame, with the fitted path and reference sides."""
    import plotly.graph_objects as go
    fig = go.Figure()
    for side,rec in surfaces.items():
        vertices,faces = rec['sample_xyz'],rec['sample_faces']
        line = rec['segments'][rec['segment_edge']==pair[side]]
        center = line.reshape(-1,3).mean(0)
        use = np.linalg.norm(vertices-center,axis=1)<radius
        subset = faces[use[faces].all(1)]
        retain,idx = np.unique(subset,return_inverse=True)
        a,b,c = idx.reshape(-1,3).T
        values = rec['view_joint_filtered']
        low,high = np.nanquantile(values,[.10,.99])
        x,y,z = vertices[retain].T
        fig.add_trace(go.Mesh3d(x=x,y=y,z=z,i=a,j=b,k=c,opacity=.55,intensity=values[retain],
                  colorscale='Viridis',cmin=low,cmax=high,showscale=False,name=side.capitalize(),
                  hoverinfo='skip',showlegend=True))
        x,y,z = np.vstack((line[:,0],line[-1,1])).T
        fig.add_scatter3d(x=x,y=y,z=z,mode='lines',line=dict(color='#303048',width=7),
                          name=f'{side.capitalize()} edge {int(pair[side])}')
    for (key,points),color in zip(paths.items(),['#e37f00','#006cd0','#c32681']):
        fig.add_scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='lines+markers',
                          line=dict(color=color,width=5),marker=dict(size=2.2),name=key)
    fig.update_layout(height=470,margin=dict(l=0,t=0,b=0,r=0),
                      scene=dict(aspectmode='data',xaxis_title='X (µm)',yaxis_title='Y (µm)',
                                 zaxis_title='Z (µm)'),legend=dict(x=0,y=1))
    return fig


def track_widget(names,source_data,initial,sample_id=69):
    """Browse raw strips and local 3D geometry with no need to reopen TIFF volumes."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    import pandas as pd
    import plotly.graph_objects as go
    from IPython.display import display

    choice = w.Dropdown(options=[(n.split('_',1)[-1],n) for n in names],value=initial)
    side = w.ToggleButtons(options=['basal','apical'],description='Start')
    sample = w.IntSlider(min=0,max=119,value=sample_id,description='Sample',continuous_update=False)
    method = w.Dropdown(options=['interior','balanced','narrow','smooth','broad','fast_turn','wide','tilt'],
                         description='Route')
    status,strip = w.HTML(),w.Output()
    scene = go.FigureWidget()
    def redraw(change=None):
        folder,surfaces = source_data(choice.value)
        i = sample.value
        base = side.value
        row = pd.read_csv(folder/'pairs.csv').iloc[i]
        routes = {}
        labels = []
        for key in ('fixed',method.value):
            cycle = key in ('interior','smooth','narrow','broad')
            suffix = 'cycle' if cycle else 'entered'
            data = pd.read_csv(folder/('closure.csv' if cycle else 'entries.csv'))
            if not cycle:
                data = data[data.extended]
            r = data[(data.variant==key)&(data.source==base)&~data.omitted].iloc[i]
            labels.append(f'{key} gap {r.gap_um:.2f} µm · tangent {r.alignment:.2f}')
            with np.load(folder/f'{base}_{key}_{suffix}.npz') as z:
                routes[key] = z['xyz'][i,:z['length'][i]+1]
                if cycle:
                    routes['Return'] = z['reverse_xyz'][i,:z['reverse_steps'][i]+1]
                    labels.append(f'Return error {r.return_um:.2f} µm')
        fig = path_view(surfaces,row,routes)
        with scene.batch_update():
            scene.data = ()
            scene.add_traces(fig.data)
            scene.update_layout(fig.layout)
        status.value = (f'<b>{row["first"]} and {row["second"]}</b> · K = {row.K:.5f} µm⁻²<br>'+
                        ' &nbsp; | &nbsp; '.join(labels))
        with strip:
            strip.clear_output(wait=True)
            chart = wall_sections(folder,base,[i],methods=('fixed',method.value))
            display(chart)
            plt.close(chart)
    for control in (choice,side,sample,method):
        control.observe(redraw,names='value')
    redraw()
    return w.VBox([w.HBox([choice,side]),w.HBox([sample,method]),status,strip,scene]),dict(
        sample=sample,side=side,method=method,choice=choice,status=status,scene=scene)


def compression_plot(data):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(11,3.3),sharey=True,layout='constrained')
    for ax,(name,g) in zip(axes,data.query("model=='product' and scale==2").groupby('organoid')):
        sub = g[g.K<0].sort_values('K')
        k = np.sqrt(-sub.K)
        ax.scatter(k,sub.observed,c='#286a8e',s=14,alpha=.4,edgecolors='none')
        x = np.linspace(0,max(k),150)
        ax.plot(x,np.minimum(3,np.exp(x*sub.slope.iloc[0])),lw=2.2,color='#c44829')
        ax.axhline(1,lw=.8,color='#525861',ls='--')
        ax.set(title=name.split('_',1)[1],xlabel='√(−K)  (1/µm)',yscale='log',ylim=(.25,8))
        ax.set_yticks([.5,1,2,4,8],labels=['0.5','1','2','4','8'])
    axes[0].set_ylabel('Span ratio')
    fig.suptitle('Measured polygons and the prediction from the other two organoids',fontsize=12)
    return fig


def displacement_plot(data):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(11,3.25),layout='constrained')
    methods = sorted(data.variant.unique())
    for ax,k,title in zip(axes,['error_um','clean_um'],['Displaced mesh','Untouched mesh']):
        boxes = ax.boxplot([data.loc[data.variant==key,k] for key in methods],patch_artist=True,
                           showfliers=False,medianprops={'color':'#18232b','linewidth':1.7})
        for box in boxes['boxes']:
            box.set(facecolor='#a0d6ca',edgecolor='#195b5e')
        ax.set_xticks(np.arange(len(methods))+1,labels=methods,fontsize=9)
        ax.set(title=title,ylabel='Disagreement with initial side (µm)')
        ax.grid(axis='y',alpha=.15)
    return fig


def tracking_performance(t):
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,3.35),sharey=True,layout='constrained')
    group = t.groupby(['source','organoid','variant']).hit.mean().unstack()
    for ax,side,title in zip(axes,['basal','apical'],['Basal to apical','Apical to basal']):
        table = 100*group.loc[side]
        x = np.arange(len(table))
        for k,key in enumerate(('fixed','balanced','interior')):
            ax.bar(x+(k-1)*.23,table[key],.22,label=key,color=['#abafb7','#667ab1','#0d8273'][k])
        ax.set_xticks(x,labels=[name.split('_',1)[1] for name in table.index])
        ax.set(title=title,ylim=(0,85))
    axes[0].set_ylabel('Reference edge matches (%)')
    axes[1].legend(ncol=3,fontsize=8,loc='upper center')
    return fig


def tolerance_plot(t):
    """Show whether the alignment gain depends on one particular distance threshold."""
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,3,figsize=(11.5,5.6),layout='constrained',sharex=True)
    colors = {'reference':'#076c75','supported':'#bd5125'}
    for col,(name,g) in enumerate(t.groupby('organoid')):
        for row,layer in enumerate(('optimized','deep')):
            ax = axes[row,col]
            ax.axhline(0,color='#707782',lw=.8)
            for saddle in (False,True):
                group = g[(g.layer==layer)&(g.saddle==saddle)]
                table = group.pivot(index='tolerance',columns='variant',values='harmonic')
                for k,tag in [('reference','Preserved'),('supported','Checked')]:
                    y = table[k]-table['start']
                    ax.plot(y.index,y,marker='o',ms=3,linestyle='--' if saddle else '-',
                            lw=1.6,color=colors[k],label=tag+(' · saddles' if saddle else ' · all'))
            ax.grid(axis='y',alpha=.14)
            ax.set_xticks(table.index)
            if col==0:
                ax.set_ylabel(('Surface' if row==0 else 'Deep band')+' score change')
            if row==0:
                ax.set_title(name.split('_',1)[1])
            else:
                ax.set_xlabel('Tolerance (µm)')
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='outside upper center',frameon=False)
    return fig


def review_selector(ctrl, records):
    """Jump to a fixed location in compare_widget using either side of the comparison."""
    import ipywidgets as w
    preference = w.Dropdown(options=['Rebuild','Preserve'],description='Stronger fit')
    singles = w.Checkbox(value=True,description='Assigned saddle singles',indent=False)
    jump = w.Dropdown(description='Review',layout={'width':'290px'})
    def update(change=None):
        data = records[(records.organoid==ctrl['sample'].value)&(records.agreement==preference.value)]
        if singles.value:
            data = data[data.assigned&(data.occupancy==1)&(data.K<-.001)]
        key = preference.value.lower()+'_gain'
        opts = [('Select a patch',None)]
        opts.extend((f'{int(r.patch)} · ≥ {getattr(r,key):.3f} gain',int(r.patch))
                    for r in data.sort_values(key,ascending=False).itertuples())
        jump.value = None
        jump.options = opts
        jump.disabled = len(opts)==1
    def focus(change):
        if change.new is not None:
            ctrl['region'].value = change.new
    for control in (ctrl['sample'],preference,singles):
        control.observe(update,names='value')
    jump.observe(focus,names='value')
    update()
    return w.HBox([preference,singles,jump],layout={'flex_flow':'row wrap'})

