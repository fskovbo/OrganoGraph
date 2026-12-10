"""Figures for expanded crypt descriptors, covariance and compute cost."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from organograph.crypt_morphology.shape_descriptors import DESCRIPTORS

LABELS=['Elongation','Global flatness','Hemisphere compactness','Relative opening size','Transverse RMS size',
        'Opening aspect ratio','Opening nonplanarity','Depth / opening diameter','Body / opening radius',
        'Body / neck-band radius','Widest position s','R(1/3) / opening','R(1/3) / R(2/3)',
        'Section aspect: median','Section aspect: SD','Lateral offset','Centroid bending',
        'Centroid tortuosity excess','Surface roughness','Curvature roughness']


def plot_matrix(output,kind='spearman',*,dataset=None):
    suffix='' if dataset is None else '_'+str(dataset)
    d=pd.read_csv(Path(output)/f'{kind}{suffix}.csv',index_col=0).reindex(index=DESCRIPTORS,columns=DESCRIPTORS)
    fig,ax=plt.subplots(figsize=(13,11),layout='constrained')
    if kind=='covariance':
        lim=float(np.nanmax(abs(d.to_numpy())));norm=SymLogNorm(linthresh=max(lim*1e-4,1e-12),vmin=-lim,vmax=lim)
        im=ax.imshow(d,cmap='coolwarm',norm=norm);label='Native-unit covariance (symmetric log colour scale)'
    else:
        im=ax.imshow(d,cmap='coolwarm',vmin=-1,vmax=1);label='Pearson r' if kind=='pearson' else 'Spearman ρ'
        for i,j in np.ndindex(d.shape):
            v=d.iloc[i,j]
            ax.text(j,i,'—' if not np.isfinite(v) else f'{v:.2f}',ha='center',va='center',fontsize=6.5,color='white' if abs(v)>.65 else 'black')
    ax.set(xticks=range(len(d)),xticklabels=LABELS,yticks=range(len(d)),yticklabels=LABELS,
           title=f'{kind.title()} — '+('pooled accepted baseline crypts' if dataset is None else f'dataset {dataset}'))
    plt.setp(ax.get_xticklabels(),rotation=55,ha='right');fig.colorbar(im,ax=ax,shrink=.78,label=label);return fig


def plot_timings(output):
    d=pd.read_csv(Path(output)/'timing_summary.csv').set_index('stage')
    names=['load_ms','decode_ms','compact_ms','opening_ms','profiles_ms','analytic_curvature_ms','roughness_filter_ms']
    labels=['Load radial fit','Decode mesh','Existing 5 metrics','Opening / offset','All section metrics','Analytic H','Both roughness filters']
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained');x=np.arange(len(names))
    for shift,key,label in [(-.18,'mean_ms','Mean'),(.18,'median_ms','Median')]:
        axes[0].bar(x+shift,d.loc[names,key],width=.36,label=label)
    axes[0].set(xticks=x,xticklabels=labels,ylabel='ms per crypt',title='Shared computation stages');axes[0].tick_params(axis='x',rotation=40);axes[0].legend()
    names=['total_compute_ms','end_to_end_ms'];labels=['Geometry + metrics','Including load / fingerprint']
    for shift,key,label in [(-.23,'mean_ms','Mean'),(0,'median_ms','Median'),(.23,'p95_ms','95th percentile')]:
        axes[1].bar(np.arange(2)+shift,d.loc[names,key],width=.23,label=label)
    axes[1].set(xticks=np.arange(2),xticklabels=labels,ylabel='ms per crypt',title='Serial single-CPU-thread latency',
                ylim=(0,1.35*d.loc[names,'p95_ms'].max()));axes[1].legend(loc='upper left')
    for ax in axes:ax.grid(axis='y',alpha=.2)
    return fig


def plot_profiles(output):
    output=Path(output);d=pd.read_csv(output/'measurements.csv');p=pd.read_csv(output/'profiles.csv');audit=pd.read_csv(output/'audit.csv').set_index('sample_id')
    valid=d[d.status.eq('ok')].sort_values('body_to_opening_radius')
    selected=valid.iloc[np.unique(np.linspace(0,len(valid)-1,4).astype(int))]
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for r in selected.itertuples():
        g=p[p.sample_id.eq(r.sample_id)].sort_values('s');radius=audit.loc[r.sample_id,'opening_radius']
        line,=axes[0].plot(np.r_[g.s,1],np.r_[g.radius/radius,1],'-o',ms=3,label=f'Body/opening={r.body_to_opening_radius:.2f}')
        axes[1].plot(g.s,g.closure_fraction,'-o',ms=3,color=line.get_color(),label=line.get_label())
    axes[0].axhline(1,color='k',ls='--',lw=1);axes[0].set(ylabel='Section radius / opening radius',title='Four real profiles spanning the width ratio')
    axes[1].set(ylabel='Contour length supplied by virtual closure',title='Closure contribution is retained as an audit',ylim=(-.02,1.02))
    for ax in axes:ax.set(xlabel='s: 0 = deep end, 1 = opening',xlim=(0,1));ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);return fig


def plot_synthetics(output):
    output=Path(output);p=pd.read_csv(output/'synthetic_profiles.csv');d=pd.read_csv(output/'synthetic.csv').set_index('shape')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name in ['Shallow bulge','Hemisphere','Necked bud']:
        group=p[p['shape'].eq(name)].sort_values('s');opening=group.radius.max()/d.loc[name,'body_to_opening_radius']
        axes[0].plot(np.r_[group.s,1],np.r_[group.radius/opening,1],'-o',ms=3,label=name)
    axes[0].set(xlabel='s: 0 = deep end, 1 = opening',ylabel='Section radius / opening radius',xlim=(0,1));axes[0].axhline(1,color='k',ls='--');axes[0].legend()
    group=d.loc[['Hemisphere','Straight lean','Bent']]
    axes[1].bar(np.arange(3)-.18,group.lateral_offset_relative,width=.36,label='Lateral offset')
    axes[1].bar(np.arange(3)+.18,group.centroid_bending_relative,width=.36,label='Centroid bending')
    axes[1].set(xticks=range(3),xticklabels=group.index,ylabel='Dimensionless measure',title='Straight leaning versus a curved trajectory');axes[1].legend()
    for ax in axes:ax.grid(alpha=.2)
    return fig


def plot_synthetic_meshes(output):
    with np.load(Path(output)/'synthetic_meshes.npz') as z:vertices=z['vertices'];faces=z['faces'];names=z['names'];rim=z['boundary']
    fig=plt.figure(figsize=(13,6.2),layout='constrained');lo=vertices.min((0,1));hi=vertices.max((0,1));center=(lo+hi)/2;radius=max(hi-lo)/2
    for i,(name,v) in enumerate(zip(names,vertices)):
        ax=fig.add_subplot(2,4,i+1,projection='3d')
        tri=v[faces];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-20)
        shade=.5+.4*np.maximum(normal@np.array([.3,-.5,.8]),0);colors=shade[:,None]*np.array([.45,.72,.88])[None]
        ax.add_collection3d(Poly3DCollection(tri,facecolors=colors,edgecolors='none'))
        edge=v[np.r_[rim,rim[0]]];ax.plot(*edge.T,color='darkred',lw=.8)
        ax.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),zlim=(center[2]-radius,center[2]+radius),title=name)
        ax.set_box_aspect((1,1,1));ax.view_init(elev=20,azim=-65);ax.set_axis_off()
    return fig


def plot_refinement(output):
    output=Path(output);r=pd.read_csv(output/'refinement.csv');d=pd.read_csv(output/'measurements.csv')
    # Scale absolute errors by cohort IQR; do not divide by near-zero individual values.
    iqr=d[list(DESCRIPTORS)].quantile(.75)-d[list(DESCRIPTORS)].quantile(.25)
    r['delta_iqr']=(r.fine-r.coarse).abs()/r.quantity.map(iqr).replace(0,np.nan)
    stats=r.groupby('quantity').delta_iqr.agg(['median','max']).reindex(DESCRIPTORS)
    fig,ax=plt.subplots(figsize=(12,6),layout='constrained');x=np.arange(len(stats))
    ax.bar(x-.18,stats['median'],width=.36,label='Median');ax.bar(x+.18,stats['max'],width=.36,label='Maximum')
    labels=LABELS.copy()
    for i,key in enumerate(DESCRIPTORS):
        if not np.isfinite(stats.loc[key,'median']):
            labels[i]+='*'
    ax.set(xticks=x,xticklabels=labels,ylabel='|48×192 − 24×96| / cohort IQR',
           title=f'Fixed {r.sample_id.nunique()}-crypt resolution check (not a full-cohort accuracy bound)')
    if np.any(~np.isfinite(stats['median'])):
        ax.text(.02,.96,'* Zero cohort IQR: normalized error is undefined; inspect raw changes.',
                transform=ax.transAxes,va='top',fontsize=9)
    ax.tick_params(axis='x',rotation=60);ax.legend();ax.grid(axis='y',alpha=.2);return fig


def save_study_figures(output):
    output=Path(output);folder=output/'figures';folder.mkdir(exist_ok=True)
    figures={kind:(lambda k=kind:plot_matrix(output,k)) for kind in ['covariance','pearson','spearman']}
    figures.update(timings=lambda:plot_timings(output),profiles=lambda:plot_profiles(output),
                   synthetics=lambda:plot_synthetics(output),synthetic_meshes=lambda:plot_synthetic_meshes(output))
    if (output/'refinement.csv').exists():figures['refinement']=lambda:plot_refinement(output)
    for name,fn in figures.items():
        fig=fn();fig.savefig(folder/f'{name}.png',dpi=140,bbox_inches='tight');plt.close(fig)
