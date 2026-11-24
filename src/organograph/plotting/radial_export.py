"""Inspect radial sidecars against the source meshes, including rejected fits."""
from pathlib import Path
import numpy as np


def plot_radial_export_errors(table, *, surface_limit=.02, rim_limit=.05):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    fitted = table[table.status.isin(['ok', 'quality_rejected'])]
    for axis, field, label, limit in zip(axes,
            ['symmetric_surface_rms_relative', 'rim_rms_relative'],
            ['Symmetric surface RMS', 'Rim RMS'], [surface_limit, rim_limit]):
        for baseline, name in [(True, 'Baseline'), (False, 'Boundary variants')]:
            values = np.sort(fitted.loc[fitted.variant.eq('baseline') == baseline, field].dropna())*100
            if len(values):
                axis.plot(values, np.arange(1, len(values)+1)/len(values), label=f'{name} (n={len(values)})')
        axis.axvline(100*limit, color='black', ls=':', label='Export fidelity limit')
        axis.set(xlabel=label+' / source RMS radius (%)', ylabel='Fraction of fitted cuts', xscale='log')
        upper=max(10.,200*limit)
        values=fitted[field].dropna().to_numpy()*100
        beyond=int(np.sum(values>upper))
        axis.set_xlim(.02,upper)
        if beyond:
            axis.text(.98,.55,f'{beyond} fitted cuts above {upper:g}%\nMaximum: {values.max():.3g}%',
                transform=axis.transAxes,ha='right',fontsize=9,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
        axis.legend(fontsize=8); axis.grid(alpha=.2)
    figure.suptitle('All completed fits; axis zoomed with off-scale counts. Fit failures counted separately.',fontsize=11)
    return figure


def plot_radial_export_sample(dataset, row, *, n_rings=48, n_sectors=192):
    """Source and fitted surface in the same physical frame; never repair a fit."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from organograph.crypt_morphology.patches import surface_moments
    from organograph.crypt_morphology.radial_metrics import load_export_patch
    from organograph.crypt_morphology.radial_representation import load_radial_representation, reconstruct_radial
    dataset = Path(dataset)
    patch, _, _ = load_export_patch(dataset/row['source_path'])
    _, center, scale = surface_moments(patch.vertices, patch.faces)
    arrays = [(patch.vertices, patch.faces)]
    titles = ['Smoothed source cut']
    path = row.get('path')
    if isinstance(path, str) and path:
        rep = load_radial_representation(dataset/path)
        vertices, faces = reconstruct_radial(rep, n_rings=n_rings, n_sectors=n_sectors)
        arrays.append((vertices, faces)); titles.append('Radial fit: '+row['status'])
    arrays = [((v-center)/scale, f) for v, f in arrays]
    points = np.concatenate([v for v, _ in arrays]); lower, upper = points.min(0), points.max(0)
    figure = make_subplots(rows=1, cols=len(arrays), specs=[[{'type':'scene'}]*len(arrays)], subplot_titles=titles)
    for column, (v, f) in enumerate(arrays, 1):
        figure.add_trace(go.Mesh3d(x=v[:,0], y=v[:,1], z=v[:,2], i=f[:,0], j=f[:,1], k=f[:,2],
            color=['#b5bfc7', '#65a5c8'][column-1], showlegend=False), row=1, col=column)
    scene = dict(aspectmode='data', xaxis=dict(range=[lower[0],upper[0]],title='x/R'),
        yaxis=dict(range=[lower[1],upper[1]],title='y/R'), zaxis=dict(range=[lower[2],upper[2]],title='z/R'))
    figure.update_scenes(**scene)
    error = row.get('error', '')
    error = error if isinstance(error, str) else ''
    figure.update_layout(height=500, width=1000, template='plotly_white',
        title=dict(text=f"{row['sample_id']}<br><sup>{error}</sup>", font_size=13), margin=dict(l=0,r=0,t=80,b=0))
    return figure


def plot_radial_export_review_grid(dataset, rows):
    """Static source/fit previews; interactive figures retain the full meshes."""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import LightSource
    rows=list(rows)
    figure=plt.figure(figsize=(10,4*len(rows)),layout='constrained')
    for i,row in enumerate(rows):
        preview=plot_radial_export_sample(dataset,row,n_rings=32,n_sectors=128)
        meshes=[]
        for trace in preview.data:
            v=np.column_stack([trace.x,trace.y,trace.z]);f=np.column_stack([trace.i,trace.j,trace.k])
            meshes.append((v,f.astype(int)))
        points=np.concatenate([v for v,_ in meshes]);lower,upper=points.min(0),points.max(0)
        center=(lower+upper)/2;radius=(upper-lower).max()/2
        for j in range(2):
            axis=figure.add_subplot(len(rows),2,2*i+j+1,projection='3d')
            if j>=len(meshes):
                axis.text2D(.1,.5,'Fit failed; no reconstructed mesh',transform=axis.transAxes);axis.set_axis_off();continue
            v,f=meshes[j]
            axis.add_collection3d(Poly3DCollection(v[f],facecolors=['#b5bfc7','#65a5c8'][j],shade=True,
                lightsource=LightSource(azdeg=45,altdeg=40)))
            axis.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius))
            axis.set_box_aspect((1,1,1));axis.view_init(elev=18,azim=40);axis.set_axis_off()
            label='Source' if j==0 else 'Radial fit'
            axis.set_title(label+' — '+str(row['sample_id'])+'\n'+str(row['status']),fontsize=8)
    return figure
