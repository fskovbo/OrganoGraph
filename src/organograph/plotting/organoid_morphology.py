"""Inspection figures for villus fitting and coefficient-only organoid assembly."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from organograph.organoid_morphology.study import default_output
from organograph.organoid_morphology.data import audit_cohort, load_organoid
from organograph.organoid_morphology.partition import partition_membrane
from organograph.organoid_morphology.assembly import (load_organoid_representation,reconstruct_organoid,
    sphere_with_openings,observed_direction_mask)
from organograph.organoid_morphology.villus import reconstruct_villus

COLORS=np.array(['#b5bdc7','#e7a33e','#4686c0','#b9659b','#4eaa8b','#ad6a42'])


def plot_degree_comparison(output=None):
    root=Path(output or default_output());d=pd.read_csv(root/'pilot_metrics.csv')
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    fields=['observed_radial_rms_relative','whole_symmetric_rms_relative','rim_adjustment_rms_relative']
    labels=['Observed villus radial RMS / villus RMS size (%)','Whole-surface distance RMS / organoid RMS size (%)','Shared-rim adjustment RMS / crypt RMS size (%)']
    for ax,field,label in zip(axes,fields,labels):
        for regularization,g in d.groupby('regularization'):
            q=g.groupby('degree')[field].quantile([.1,.5,.9]).unstack()*100
            ax.plot(q.index,q[.5],'o-',label=f'λ={regularization:g}')
            ax.fill_between(q.index,q[.1],q[.9],alpha=.15)
        ax.set(xticks=[8,12,16],xlabel='Spherical-harmonic degree',ylabel=label,yscale='log');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f'Training-only pilot: {d.organoid_id.nunique()} organoids; median and 10–90% range')
    return fig


def plot_audit(output=None):
    root=Path(output or default_output());d=pd.read_csv(root/'audit_metrics.csv');cohort=pd.read_csv(root/'cohort.csv')
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    counts=cohort.groupby(['n_crypts','eligible']).size().unstack(fill_value=0)
    counts.rename(columns={False:'Excluded before geometry',True:'Eligible for geometry'}).plot.bar(stacked=True,ax=axes[0,0],color=['.75','#4686c0'])
    axes[0,0].set(xlabel='Crypts per organoid',ylabel='Organoids');axes[0,0].tick_params(axis='x',rotation=0);axes[0,0].legend(fontsize=7)
    for split,g in d.groupby('split'):
        for ax,field in zip(axes[0,1:],['whole_symmetric_rms_relative','rim_adjustment_max_relative']):
            values=np.sort(g[field].dropna())*100
            if len(values):ax.plot(values,np.arange(1,len(values)+1)/len(values),label=split)
    axes[0,1].set(xlabel='Whole-surface RMS / organoid RMS size (%)',ylabel='Cumulative fraction')
    axes[0,2].set(xlabel='Largest rim adjustment / crypt RMS size (%)',ylabel='Cumulative fraction')
    for ax in axes[0,1:]:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fitted=d[d.status.ne('failed')]
    axes[1,0].scatter(fitted.origin_displacement_relative*100,fitted.whole_symmetric_rms_relative*100,s=10,alpha=.6)
    axes[1,0].set(xlabel='Origin adjustment / observed villus RMS size (%)',ylabel='Whole-surface RMS (%)')
    axes[1,1].hist(fitted.seam_angle_p95,bins=30,color='#4686c0')
    axes[1,1].set(xlabel='95th percentile seam-face normal angle (degrees)',ylabel='Organoids')
    counts=d.status.value_counts();axes[1,2].bar(counts.index,counts,color=['#4eaa8b','#e7a33e','#b65b65'][:len(counts)])
    for i,n in enumerate(counts):axes[1,2].text(i,n,str(n),ha='center',va='bottom')
    axes[1,2].set(ylabel='Attempted organoids',title='Finite-mesh geometry checks')
    fig.suptitle(f'{len(cohort)} parent organoids → {int(cohort.eligible.sum())} eligible → {len(d)} audited\n'
                 'Continuous errors include geometry warnings; failed fits stay in the status count')
    return fig


def plot_controls(output=None):
    root=Path(output or default_output());b=pd.read_csv(root/'boundary_sensitivity.csv');c=pd.read_csv(root/'completion_sensitivity.csv');r=pd.read_csv(root/'assembly_resolution.csv')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    variants=sorted(b.variant.dropna().unique())
    for k,(policy,label,color) in enumerate([('consistent_rule','Recompute geometric origin','#4686c0'),('fixed_baseline_origin','Baseline origin held fixed','#e7a33e')]):
        g=b[b.origin_policy.eq(policy)&b.status.eq('ok')]
        q=g.groupby('variant').core_drift_rms_relative.quantile([.1,.5,.9]).unstack().reindex(variants)*100
        x=np.arange(len(variants))+(k-.5)*.16
        axes[0].errorbar(x,q[.5],yerr=np.array([q[.5]-q[.1],q[.9]-q[.5]]),fmt='o',label=label,color=color,capsize=2)
    axes[0].set(xticks=range(len(variants)),xticklabels=variants,ylabel='Unchanged-core decoded drift / villus RMS size (%)',title=f'Boundary controls: {b.organoid_id.nunique()} organoids')
    axes[0].tick_params(axis='x',rotation=40);plt.setp(axes[0].get_xticklabels(),ha='right');axes[0].legend(fontsize=7)
    points=axes[1].scatter(c.observed_regularization_drift_rms_relative*100,c.hidden_regularization_drift_rms_relative*100,c=1-c.observed_solid_angle_fraction,cmap='viridis',s=25)
    fig.colorbar(points,ax=axes[1],label='Unobserved solid-angle fraction',shrink=.8)
    lim=max(c.observed_regularization_drift_rms_relative.max(),c.hidden_regularization_drift_rms_relative.max())*100
    axes[1].plot([0,lim],[0,lim],':',color='.5')
    axes[1].set(xlabel='Observed-region change (%)',ylabel='Unobserved-hole change (%)',title='λ changed from 10⁻⁵ to 10⁻⁴\nSensitivity, not error against truth')
    for name,g in r.groupby('organoid_id'):
        g=g.assign(order=np.where(~g.match_tangents,0,np.where(g.n_rings.eq(24),1,2))).sort_values('order')
        axes[2].plot(g.order,g.seam_angle_p95,'o-',alpha=.7)
    axes[2].set(xticks=[0,1,2],xticklabels=['Position only','Tangent match','Tangent match\n2× resolution'],ylabel='95th percentile seam normal angle (degrees)',title='Training stress cases; all mesh defects counted')
    for ax in axes:ax.grid(alpha=.2)
    return fig


def _mesh_axis(ax,v,f,component,center,radius):
    color=COLORS[np.asarray(component,int)%len(COLORS)]
    ax.add_collection3d(Poly3DCollection(v[f],facecolors=color,linewidths=0,antialiased=False,shade=True,lightsource=LightSource(azdeg=50,altdeg=40)))
    ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius))
    ax.set_box_aspect((1,1,1),zoom=1.6);ax.view_init(elev=22,azim=35);ax.set_axis_off()


def review_examples(output=None):
    """Explicitly selected typical and difficult validation examples, with IDs."""
    root=Path(output or default_output());settings=json.loads((root/'settings.json').read_text())
    d=pd.read_csv(root/'audit_metrics.csv');available=d[d.status.ne('failed')&d.split.eq('validation')]
    if available.empty:available=d[d.status.ne('failed')]
    median=available.whole_symmetric_rms_relative.median()
    selection=[('Typical error',available.iloc[np.argmin(abs(available.whole_symmetric_rms_relative-median))]),
               ('Largest surface error',available.loc[available.whole_symmetric_rms_relative.idxmax()]),
               ('Largest collar movement',available.loc[available.collar_movement_max_relative.idxmax()]),
               ('Largest origin adjustment',available.loc[available.origin_displacement_relative.idxmax()])]
    _,radial=audit_cohort(settings['export']);records=[];examples=[]
    for label,r in selection:
        if any(x['organoid_id']==r.organoid_id for x in records):continue
        loaded=load_organoid(settings['export'],radial[radial.organoid_id.eq(r.organoid_id)])
        parts,source=partition_membrane(loaded['vertices'],loaded['faces'],loaded['memberships'],json.loads((Path(settings['export'])/'settings.json').read_text())['config'])
        rep,cs,_=load_organoid_representation(root/r.representation_path)
        decoded=reconstruct_organoid(rep,cs,**settings['mesh_sampling'])
        records.append(dict(label=label,organoid_id=r.organoid_id,split=r.split,status=r.status,whole_symmetric_rms_relative=r.whole_symmetric_rms_relative,
            rim_adjustment_max_relative=r.rim_adjustment_max_relative,seam_angle_p95=r.seam_angle_p95))
        examples.append((r,parts,source,decoded,rep))
    pd.DataFrame(records).to_csv(root/'review_examples.csv',index=False)
    fig=plt.figure(figsize=(12,4.3*len(examples)),layout='constrained')
    for i,((r,parts,source,decoded,rep),record) in enumerate(zip(examples,records)):
        v=source['vertices'];low,high=v.min(0),v.max(0);center=(low+high)/2;radius=(high-low).max()/2*1.05
        for j,m in enumerate([source,decoded]):
            ax=fig.add_subplot(len(examples),2,i*2+j+1,projection='3d')
            _mesh_axis(ax,m['vertices'],m['faces'],m['component'],center,radius)
            title='Source partition' if j==0 else f'Coefficient-only reconstruction; RMS {100*r.whole_symmetric_rms_relative:.2f}%'
            ax.set_title(f'{record["label"]}: {r.organoid_id}\n{title}',fontsize=9)
    return fig,examples


def plot_completion(example):
    row,parts,source,decoded,rep=example
    d,f,_=sphere_with_openings([],n_points=4096);v=reconstruct_villus(rep,d)
    probes=d[f].mean(1);probes/=np.linalg.norm(probes,axis=1)[:,None]
    loops=[p['vertices'][p['boundary']]-rep.origin for p in parts[1:]]
    observed=observed_direction_mask(probes,loops)
    body=parts[0];points=np.concatenate([v,body['vertices']]);lo,hi=points.min(0),points.max(0);center=(lo+hi)/2;radius=(hi-lo).max()/2*1.05
    fig=plt.figure(figsize=(12,5),layout='constrained')
    a=fig.add_subplot(121,projection='3d');_mesh_axis(a,body['vertices'],body['faces'],0,center,radius)
    a.set_title('Observed villus: crypt openings remain holes')
    a=fig.add_subplot(122,projection='3d');_mesh_axis(a,v,f,np.where(observed,0,1),center,radius)
    a.set_title('Full radial field: orange regions are unobserved completion')
    fig.suptitle(row.organoid_id)
    return fig


def plot_failures(output=None):
    """Source examples for distinct failure types; never substitute a fitted mesh."""
    root=Path(output or default_output());settings=json.loads((root/'settings.json').read_text())
    d=pd.read_csv(root/'audit_metrics.csv');failed=d[d.status.eq('failed')].copy()
    failed['reason']=failed.error.str.split(':').str[:2].str.join(':')
    # Prefer validation cases when a failure type occurs in both splits.
    selected=failed.assign(validation=failed.split.eq('validation')).sort_values('validation',ascending=False).groupby('reason',sort=True).head(1)
    if selected.empty:return None
    _,radial=audit_cohort(settings['export'])
    config=json.loads((Path(settings['export'])/'settings.json').read_text())['config']
    fig=plt.figure(figsize=(12,4.3*len(selected)),layout='constrained')
    for i,r in enumerate(selected.itertuples()):
        loaded=load_organoid(settings['export'],radial[radial.organoid_id.eq(r.organoid_id)])
        v,f=loaded['vertices'],loaded['faces'];component=np.zeros(len(v),int)
        for k,ids in enumerate(loaded['memberships'],1):component[ids]=k
        lo,hi=v.min(0),v.max(0);center=(lo+hi)/2;radius=(hi-lo).max()/2*1.05
        ax=fig.add_subplot(len(selected),2,2*i+1,projection='3d')
        _mesh_axis(ax,v,f,np.max(component[f],axis=1),center,radius)
        ax.set_title(f'{r.organoid_id} ({r.split})\nRepaired parent; approximate HKS face colours',fontsize=9)
        ax=fig.add_subplot(len(selected),2,2*i+2,projection='3d')
        try:
            parts,_=partition_membrane(v,f,loaded['memberships'],config)
            body=parts[0];_mesh_axis(ax,body['vertices'],body['faces'],0,center,radius)
            for k,part in enumerate(parts[1:],1):
                rim=part['vertices'][part['boundary']];rim=np.vstack([rim,rim[:1]])
                ax.plot(*rim.T,color=COLORS[k%len(COLORS)],linewidth=1.5)
            ax.set_title('Observed villus; rejected before fitting\n'+r.reason,fontsize=8,wrap=True)
        except ValueError:
            ax.set_axis_off();ax.text2D(.02,.5,'Exact partition rejected:\n'+r.reason,transform=ax.transAxes,wrap=True)
    selected.drop(columns='validation').to_csv(root/'failure_examples.csv',index=False)
    return fig


def interactive_example(example):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    r,parts,source,decoded,rep=example
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'}]*2],subplot_titles=['Source partition','Decoded and joined'])
    for col,mesh in enumerate([source,decoded],1):
        v,f=mesh['vertices'],mesh['faces']
        for component in np.unique(mesh['component']):
            selected=f[mesh['component']==component]
            fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=selected[:,0],j=selected[:,1],k=selected[:,2],
                color=COLORS[component%len(COLORS)],name='Villus' if component==0 else f'Crypt {component}',showlegend=col==1),row=1,col=col)
    lo,hi=source['vertices'].min(0),source['vertices'].max(0)
    fig.update_scenes(aspectmode='data',xaxis=dict(range=[lo[0],hi[0]]),yaxis=dict(range=[lo[1],hi[1]]),zaxis=dict(range=[lo[2],hi[2]]))
    fig.update_layout(title=r.organoid_id,height=650,template='plotly_white')
    return fig


def save_figures(output=None):
    root=Path(output or default_output());directory=root/'figures';directory.mkdir(exist_ok=True)
    for name,function in [('degree_comparison',plot_degree_comparison),('audit',plot_audit),('controls',plot_controls)]:
        fig=function(root);fig.savefig(directory/(name+'.png'),dpi=145);plt.close(fig)
    fig,examples=review_examples(root);fig.savefig(directory/'roundtrip_examples.png',dpi=145);plt.close(fig)
    fig=plot_completion(examples[0]);fig.savefig(directory/'observed_and_completed.png',dpi=145);plt.close(fig)
    fig=plot_failures(root)
    if fig is not None:fig.savefig(directory/'failure_examples.png',dpi=145);plt.close(fig)
    for i,example in enumerate(examples):
        interactive_example(example).write_html(directory/f'organoid_{i+1}.html',include_plotlyjs=True)
    print('Saved static figures and',len(examples),'standalone interactive examples.',flush=True)


def plot_boundary_refinement(organoid_id, output=None, *, decoded=False):
    """Rotatable baseline/refinement comparison using existing mesh plotting.

    Left: repaired parent with HKS vertex colours and the baseline smoothed rims.
    Right: exact refined partition (or its coefficient reconstruction). Black
    dashed contours show the old cut; green contours show the refined source cut.
    Unresolved cases retain their source view and an explicit failure annotation.
    """
    from types import SimpleNamespace
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from organograph.plotting.meshes import plot_mesh_by_regions, plot_organoid_mesh
    from organograph.organoid_morphology.refinement_study import default_refinement_output
    root=Path(output or default_refinement_output());settings=json.loads((root/'settings.json').read_text())
    row=pd.read_csv(root/'metrics.csv').set_index('organoid_id').loc[organoid_id]
    radial=pd.read_csv(Path(settings['export'])/'radial_v1/manifest.csv').query("variant=='baseline'")
    loaded=load_organoid(settings['export'],radial[radial.organoid_id.eq(organoid_id)])
    parent=SimpleNamespace(v=loaded['vertices'],f=loaded['faces'])
    source=plot_mesh_by_regions(parent,loaded['memberships'],region_kind='vertex',backend='plotly',
        region_names=[f'Crypt {int(i)}' for i in loaded['rows'].crypt_index],
        colors=COLORS[1:].tolist(),baseline_color=COLORS[0],baseline_name='Villus')
    accepted=row.status in ['rescued','unchanged']
    right_title=('Reconstruction from refined coefficients' if decoded else 'Refined cuts on the unchanged source') if accepted else 'No accepted refinement'
    fig=make_subplots(rows=1,cols=2,specs=[[{'type':'scene'}]*2],
        subplot_titles=['Original HKS colours + baseline smoothed openings',right_title])
    for trace in source.data:fig.add_trace(trace,row=1,col=1)
    baseline_rims=[p.vertices[p.boundary] for p in loaded['patches']]
    if accepted:
        with np.load(root/row.review_path,allow_pickle=False) as z:
            prefix='decoded' if decoded else 'partition'
            after=plot_organoid_mesh(SimpleNamespace(v=z[prefix+'_vertices'],f=z[prefix+'_faces']),backend='plotly')
            after.data[0].update(color=None,facecolor=COLORS[z[prefix+'_component']%len(COLORS)].tolist())
            fig.add_trace(after.data[0],row=1,col=2)
            refined_rims=[z[f'refined_rim_{i}'].copy() for i in range(len(baseline_rims))]
    else:
        fig.add_trace(source.data[0],row=1,col=2)
        fig.add_annotation(text=f'{int(row.n_trials)} candidates tested; no accepted cut',
                           x=.8,y=.05,xref='paper',yref='paper',showarrow=False)
        refined_rims=[]
    for column in [1,2]:
        for i,rim in enumerate(baseline_rims):
            points=np.vstack([rim,rim[:1]])
            fig.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='lines',
                line=dict(color='black',width=5,dash='dash'),name='Baseline smoothed rim',
                legendgroup='baseline_rims',showlegend=column==1 and i==0),row=1,col=column)
    for i,rim in enumerate(refined_rims):
        points=np.vstack([rim,rim[:1]])
        fig.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='lines',
            line=dict(color='#14ae5c',width=6),name='Refined source rim',legendgroup='refined_rims',
            showlegend=i==0),row=1,col=2)
    lo,hi=parent.v.min(0),parent.v.max(0);pad=.05*(hi-lo)
    fig.update_scenes(aspectmode='data',dragmode='orbit',camera=source.layout.scene.camera,
        xaxis=dict(visible=False,range=[lo[0]-pad[0],hi[0]+pad[0]]),
        yaxis=dict(visible=False,range=[lo[1]-pad[1],hi[1]+pad[1]]),
        zaxis=dict(visible=False,range=[lo[2]-pad[2],hi[2]+pad[2]]))
    fig.update_layout(title=organoid_id,height=660,template='plotly_white',margin=dict(l=0,r=0,t=65,b=0))
    return fig


def boundary_refinement_viewer(output=None):
    """Interactive source/decoded review using existing Plotly mesh functions.

    Return the panel and controls so notebooks can display it and verify callbacks.
    Direct Output MIME assignment works with both live kernels and nbclient.
    """
    from html import escape
    import json
    import numpy as np
    import pandas as pd
    import ipywidgets as widgets
    from organograph.organoid_morphology.refinement_study import default_refinement_output
    OUTPUT = Path(output or default_refinement_output())
    results = pd.read_csv(OUTPUT/'metrics.csv').sort_values('organoid_id').reset_index(drop=True)
    status_filter = widgets.Dropdown(options=['all'] + sorted(results.status.unique().tolist()),
                                    description='Status:', layout=widgets.Layout(width='400px'))
    selector = widgets.Dropdown(description='Organoid:', layout=widgets.Layout(width='850px'))
    decoded = widgets.Checkbox(value=False, description='Show decoded mesh')
    previous = widgets.Button(description='Previous', icon='chevron-left')
    next_button = widgets.Button(description='Next', icon='chevron-right')
    position = widgets.HTML()
    details = widgets.HTML()
    viewer = widgets.Output()
    current = {}
    by_id = results.set_index('organoid_id')


    def draw_selected(change=None):
        current.clear(); viewer.outputs = ()
        if selector.value is None:
            previous.disabled = next_button.disabled = True
            position.value = 'No matching organoids'; details.value = ''
            return
        row = by_id.loc[selector.value]
        previous.disabled = selector.index == 0
        next_button.disabled = selector.index == len(selector.options)-1
        position.value = f'<b>{selector.index+1} / {len(selector.options)}</b>'
        message = f'<b>{escape(str(row.status))}</b> | {escape(str(row.split))} | {int(row.n_trials)} candidates'
        if row.status in ['rescued', 'unchanged']:
            if 'max_length_increase' in row and np.isfinite(row.max_length_increase):
                message += f'<br>Largest guarded crypt-length increase: {100*row.max_length_increase:.2f}%'
            message += (f'<br>Largest per-crypt RMS boundary movement: {100*row.boundary_rms_max_relative:.2f}% of crypt RMS size'
                        f'<br>Whole-surface RMS error: {100*row.whole_symmetric_rms_relative:.2f}% of organoid RMS size'
                        f'<br>Largest rim adjustment during assembly: {100*row.rim_adjustment_max_relative:.2f}% of crypt RMS size'
                        f'<pre style="white-space:pre-wrap">{escape(str(row.variants_json))}</pre>')
        else:
            message += f'<pre style="white-space:pre-wrap">{escape(str(row.get("last_error", row.get("error", ""))))}</pre>'
        details.value = message
        figure = plot_boundary_refinement(selector.value, OUTPUT, decoded=decoded.value)
        payload = json.loads(figure.to_json()); payload['config'] = {'scrollZoom':True, 'displaylogo':False}
        viewer.outputs = ({'output_type':'display_data', 'metadata':{},
                           'data':{'application/vnd.plotly.v1+json':payload}},)
        current.update(organoid_id=selector.value, figure=figure)


    def filter_cases(change=None):
        subset = results if status_filter.value == 'all' else results[results.status.eq(status_filter.value)]
        selector.unobserve(draw_selected, names='value')
        try:
            selector.options = [(f'{r.organoid_id} | {r.status}', r.organoid_id) for r in subset.itertuples()]
            selector.index = 0 if len(subset) else None
        finally:
            selector.observe(draw_selected, names='value')
        draw_selected()


    def move(step):
        if selector.index is not None:
            selector.index = max(0, min(len(selector.options)-1, selector.index+step))


    selector.observe(draw_selected, names='value')
    status_filter.observe(filter_cases, names='value')
    decoded.observe(draw_selected, names='value')
    previous.on_click(lambda button:move(-1)); next_button.on_click(lambda button:move(1))
    filter_cases()
    panel = widgets.VBox([status_filter, selector, widgets.HBox([previous,next_button,position,decoded]), details, viewer])
    return dict(panel=panel, status=status_filter, selector=selector, decoded=decoded, previous=previous,
                next=next_button, viewer=viewer, current=current)


def component_meshes(villus, crypts, *, joined=True, n_points=1024, n_rings=24, n_sectors=96):
    """Decode a supplied component set for inspection; expose assembly failures.

    The fallback shows separate components and is explicitly labelled. It is
    never treated as a valid welded organoid.
    """
    from organograph.organoid_morphology.measurements import villus_morphometrics
    from organograph.crypt_morphology.radial_representation import reconstruct_radial
    from organograph.crypt_morphology.mesh_quality import mesh_quality_metrics
    if joined:
        try:
            mesh=reconstruct_organoid(villus,crypts,n_points=n_points,n_rings=n_rings,n_sectors=n_sectors)
            quality=mesh_quality_metrics(mesh['vertices'],mesh['faces'])
            return mesh,{'joined':True,'valid':not quality['geometry_warning'],'error':'intersections/collapsed faces' if quality['geometry_warning'] else '',**quality}
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:reason=str(error)
    else:reason='Separate component display requested'
    _,v,f=villus_morphometrics(villus,n_points=n_points);vertices=[v];faces=[f];labels=[np.zeros(len(f),int)];count=len(v)
    for i,c in enumerate(crypts,1):
        v,f=reconstruct_radial(c,n_rings=n_rings,n_sectors=n_sectors);vertices.append(v);faces.append(f+count);labels.append(np.full(len(f),i));count+=len(v)
    return dict(vertices=np.concatenate(vertices),faces=np.concatenate(faces),component=np.concatenate(labels)),dict(joined=False,valid=False,error=reason)


def plot_component_comparison(component_sets,titles,*,columns=4,joined=True):
    """Physical, equally scaled panels for supplied coefficient-only components."""
    items=[component_meshes(v,c,joined=joined) for v,c in component_sets]
    points=np.concatenate([m['vertices'] for m,a in items]);lo,hi=points.min(0),points.max(0);center=(lo+hi)/2;radius=(hi-lo).max()/2*1.06
    rows=int(np.ceil(len(items)/columns));fig=plt.figure(figsize=(3.6*columns,3.8*rows),layout='constrained')
    for i,((mesh,audit),title) in enumerate(zip(items,titles)):
        ax=fig.add_subplot(rows,columns,i+1,projection='3d');_mesh_axis(ax,mesh['vertices'],mesh['faces'],mesh['component'],center,radius)
        state='joined; finite-mesh checks pass' if audit['valid'] else 'joined; geometry warning' if audit['joined'] else 'UNJOINED: '+audit['error'][:65]
        ax.set_title(title+'\n'+state,fontsize=8,color='black' if audit['valid'] else '#a53232')
    return fig,[a for _,a in items]


def interactive_components(component_sets,titles,*,joined=True):
    """Rotate supplied generated/reconstructed components with shared scale."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    items=[component_meshes(v,c,joined=joined) for v,c in component_sets]
    captions=[title+('<br>joined' if a['valid'] else '<br>GEOMETRY WARNING' if a['joined'] else '<br>UNJOINED COMPONENTS') for title,(_,a) in zip(titles,items)]
    fig=make_subplots(rows=1,cols=len(items),specs=[[{'type':'scene'}]*len(items)],subplot_titles=captions)
    for col,(mesh,audit) in enumerate(items,1):
        v,f=mesh['vertices'],mesh['faces']
        for part in np.unique(mesh['component']):
            faces=f[mesh['component']==part]
            fig.add_trace(go.Mesh3d(x=v[:,0],y=v[:,1],z=v[:,2],i=faces[:,0],j=faces[:,1],k=faces[:,2],color=COLORS[part%len(COLORS)],
                name='Villus' if part==0 else f'Crypt {part}',showlegend=col==1,opacity=.7 if part==0 and not audit['joined'] else 1.),row=1,col=col)
    points=np.concatenate([m['vertices'] for m,a in items]);low,high=points.min(0),points.max(0)
    fig.update_scenes(aspectmode='data',xaxis=dict(range=[low[0],high[0]]),yaxis=dict(range=[low[1],high[1]]),zaxis=dict(range=[low[2],high[2]]))
    fig.update_layout(height=600,template='plotly_white',margin=dict(l=5,r=5,t=70,b=5))
    return fig,[a for _,a in items]
