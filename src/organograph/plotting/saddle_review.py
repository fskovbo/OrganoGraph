"""Aligned basal Bcat views of local junction and divider proposals."""
import numpy as np

from . import local_review, two_surfaces as view
from ..segmentation import saddle_refinement as saddle


def _categories(b,c,child):
    pairs = b['edges'].set_index('edge_id')[['cell_a','cell_b']]
    return pairs.isin([c,child]).sum(axis=1).loc[b['segment_edge']].to_numpy()


def _highlight(fig,b,c,row,visible):
    """Lift only the selected contour and the new shared side above the mesh."""
    for i,trace in enumerate(fig.data[-2:],1):
        trace.visible = visible and c is not None
        if not trace.visible:
            continue
        mask = _categories(b,c,row.child)==i
        v = b['sample_xyz'][b['sample_faces'][b['segment_faces'][mask]]]
        normal = np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
        normal /= np.linalg.norm(normal,axis=1,keepdims=True)
        line = b['segments'][mask]+.14*normal[:,None]
        points = np.pad(line,((0,0),(0,1),(0,0)),constant_values=np.nan)
        trace.x,trace.y,trace.z = points.reshape(-1,3).T
        if i==2:
            trace.line.color = '#ff8051' if row.stage=='Candidate' else '#54fffb'


class PatchViews:
    """Keep contrast, physical scale, chart and projected markers fixed within each row."""
    def __init__(self,result):
        self.result = result
        self.stages = list(result['records'].values())
        self.base = self.stages[0]['basal']
        self.net = saddle.local.restore(self.stages[0])
        self.geometry = result['tables']['geometry'].set_index('patch')
        self.log = result['tables']['decisions'].set_index('parent')
        self.charts = {}

    def _chart(self,c):
        if c not in self.charts:
            region = saddle.na.PatchRegion(self.net,c)
            origin = region.origin
            basis = saddle._coords(self.net,c,self.geometry,0.)[:,::-1]*[1,-1]
            radius = np.max(abs((region.boundary-origin)@basis))+3.
            chart = self.net.geometry.chart(origin,2*radius,self.net.cell_normals[c])
            self.charts[c] = origin,basis,radius,chart
        return self.charts[c]

    def _panel(self,ax,c,stage,band=None):
        from matplotlib.collections import LineCollection
        origin,basis,r,chart = self._chart(c)
        uv = (chart.xyz-origin)@basis
        values = self.net.basal_excess if band is None else self.result['bands'][:,band]
        values = values[chart.vertex_ids]
        valid = np.isfinite(values[chart.triangles]).all(axis=1)
        if valid.any():
            ax.tripcolor(*uv.T,chart.triangles[valid],np.nan_to_num(values),shading='gouraud',
                         cmap='viridis',vmin=0,vmax=1.1,rasterized=True)
        ax.set(aspect='equal',facecolor='#e4e9ef',xlim=(-r,r),ylim=(-r,r),xticks=[],yticks=[])
        ax.plot([-r+.65,-r+3.65],[-r+.7]*2,color='white',lw=2.4)
        if stage is None:
            return
        b = self.stages[stage]['basal']
        child = self.log.at[c,'child']
        local = np.isin(b['segment_faces'],chart.faces)
        line = (b['segments'][local]-origin)@basis
        category = _categories(b,c,child)[local]
        color = '#ff8051' if self.log.at[c,'stage']=='Candidate' else '#54fffb'
        for i,col,width in [(0,'#100d26',.65),(1,'white',1.),(2,'#14132a',3.),(2,color,1.8)]:
            ax.add_collection(LineCollection(line[category==i],colors=col,lw=width,capstyle='round'))
        t = self.base['nuclei']
        xyz = t[list('xyz')].to_numpy()-origin
        visible = np.linalg.norm(xyz,axis=1)<1.5*r
        chosen = t.containing_patch.eq(c).to_numpy()
        for sel,size,col in [(~chosen,10,'white'),(chosen,34,'#ffb526')]:
            ax.scatter(*(xyz[sel&visible]@basis).T,s=size,c=col,edgecolors='#14132a',lw=.8,zorder=4)

    def comparison(self,patches):
        """Draw the original field, original boundaries and the furthest reviewed fit."""
        import matplotlib.pyplot as plt
        fig,axes = plt.subplots(len(patches),3,figsize=(9.5,len(patches)*3.25),
                                layout='constrained',squeeze=False)
        for ax,c in zip(axes,patches):
            row = self.log.loc[c]
            label = {'Supported':'Split','Candidate':'Preview only','Refit':'Junction refit'}[row.stage]
            if row.child>=0:
                label += f' · {c} + {row.child}'
            for a,k,title in zip(ax,(None,0,3),(f'Patch {c} · Bcat','Notebook 31',label)):
                self._panel(a,c,k)
                a.set_title(title,fontsize=11)
        return fig

    def depths(self,c,stage=2):
        """Display the extra Bcat measurements in the same tangent chart."""
        import matplotlib.pyplot as plt
        fig,axes = plt.subplots(1,5,figsize=(13,2.85),layout='constrained')
        self._panel(axes[0],c,stage)
        axes[0].set_title(f'{c} · Optimized',fontsize=11)
        for i,(ax,(lo,hi)) in enumerate(zip(axes[1:],self.result['settings']['bands_um'])):
            self._panel(ax,c,stage,i)
            ax.set_title(f'{lo:g}–{hi:g} µm',fontsize=11)
        return fig


def viewer(views,initial=None):
    """Reuse the notebook 31 basal mesh viewer and keep its camera across fit stages."""
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    records = views.result['records']
    stages = list(records)
    name = views.base['name']
    panel,ctrl = view.basal_pairs_widget({name:records[stages[2]]},initial=name)
    stage = w.ToggleButtons(options=stages,value=stages[2],style={'button_width':'160px'})
    options = [('Whole organoid',None)]+[(f'{c} · {r.stage}',c) for c,r in views.log.iterrows()]
    patch = w.Dropdown(options=options,value=initial,description='Patch')
    highlight = w.Checkbox(value=True,description='Highlight patch and divider',indent=False)
    info,output = w.HTML(),w.Output()
    ctrl['multiple'].value = False
    ctrl['vacancies'].value = False
    ctrl['name'].disabled = True
    fig3d = ctrl['figure']
    for title,width in [('Selected patch',4),('New divider',6)]:
        fig3d.add_scatter3d(mode='lines',name=title,line=dict(color='white',width=width),
                            hoverinfo='skip',showlegend=False)

    def outline(event=None):
        c = patch.value
        with fig3d.batch_update():
            _highlight(fig3d,records[stage.value]['basal'],c,
                       views.log.loc[c] if c is not None else None,highlight.value)

    def redraw(event=None):
        c = patch.value
        if event and event.owner is stage:
            ctrl['refresh']({name:records[stage.value]})
        else:
            ctrl['focus'].index = 0
            local_review._zoom(ctrl['figure'],views.base,c)
        outline()
        note = records[stage.value]['registration'].label
        output.clear_output(wait=c is not None)
        if c is not None:
            r = views.log.loc[c]
            note += f'<br><b>Review of {c} · {r.stage}</b> · {r.reason}'
            if r.stage=='Supported':
                note += f' · {r.new_owner} → {r.child} · nearest side {r.margin_um:.2f} µm'
            with output:
                fig = views.depths(c,stages.index(stage.value))
                display(fig)
                plt.close(fig)
        if stage.value==stages[3]:
            note += '<br><b>Preview only · extra dividers do not assign any nuclei.</b>'
        info.value = note

    for control in (stage,patch):
        control.observe(redraw,names='value')
    highlight.observe(outline,names='value')
    redraw()
    return (w.VBox([stage,w.HBox([patch,highlight]),info,panel,output]),
            dict(ctrl,stage=stage,patch=patch,info=info,highlight=highlight))
