"""Original/corrected nucleus locations on the unsegmented processed Bcat field."""
from copy import deepcopy
import numpy as np
from .bcat_fitting import plot_bcat_nuclei_alignment

MODES={'both':'Both + shifts','original':'Original','corrected':'Corrected'}


def plot_nucleus_drift(record,*,mode='both',point_size=4.):
    import plotly.graph_objects as go
    n=record['nuclei'];r=record['drift'];valid=n['projected_vertex_ids']>=0
    fig=plot_bcat_nuclei_alignment(record['mesh'],record['intensity'],n['projected_vertex_ids'],
        n['projection_distance_um'],cell_ids=n['cell_id'],title=record['name'],
        color_limits=record['color_limits'],distance_limits=(0.,20.),point_size=point_size)
    if len(fig.data)==2:
        fig.add_trace(go.Scatter3d(x=[],y=[],z=[],mode='markers',name='Original nuclei',marker=dict(size=point_size)))
    original=fig.data[2];original.name='Original nuclei'
    custom=np.column_stack([n['cell_id'][valid],n['projection_distance_um'][valid],r['displacement_um'][valid],
                            r['reason'][valid],r['min_correlation'][valid],r['roundtrip_um'][valid]])
    original.customdata=custom
    hover=('Cell: %{customdata[0]}<br>Original projection: %{customdata[1]:.2f} µm'
           '<br>Applied shift: %{customdata[2]:.2f} µm<br>%{customdata[3]}'
           '<br>Minimum correlation: %{customdata[4]:.2f}<br>Return error: %{customdata[5]:.2f} µm<extra></extra>')
    original.hovertemplate=hover;original.marker.colorbar.title='Original projection (µm)'
    corrected=go.Scatter3d(original.to_plotly_json());xyz=r['corrected_xyz'][valid]
    corrected.update(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],name='Corrected nuclei (others unchanged)')
    fig.add_trace(corrected)
    changed=r['changed'];xyz=r['original_xyz'][changed]
    fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',
        marker=dict(size=point_size+1,color='#f5f5f5',symbol='circle-open',line=dict(color='black',width=1.)),
        name='Original locations of moved nuclei',hoverinfo='skip'))
    paths=r['path_xyz'][changed]
    if len(paths):
        # Display-only lift: saved point coordinates and trajectories stay on the surface.
        from scipy.spatial import cKDTree
        _,ids=cKDTree(record['mesh'].v).query(paths.reshape(-1,3))
        paths=paths+.03*record['normals'][ids].reshape(paths.shape)
    lines=np.concatenate([paths,np.full((len(paths),1,3),np.nan)],axis=1).reshape(-1,3)
    fig.add_trace(go.Scatter3d(x=lines[:,0],y=lines[:,1],z=lines[:,2],mode='lines',
        line=dict(color='#ff2db4',width=4),name='Applied surface shifts',hoverinfo='skip'))
    visibility={'both':[False,True,True,True],'original':[True,False,False,False],'corrected':[False,True,False,False]}
    for t,visible in zip(fig.data[2:],visibility[mode]):t.visible=visible
    buttons=[dict(label=label,method='restyle',args=[{'visible':visibility[key]},[2,3,4,5]]) for key,label in MODES.items()]
    sizes=[dict(label=label,method='restyle',args=[{'marker.size':size},[2,3,4]]) for label,size in [('Small',2.),('Medium',4.),('Large',6.)]]
    fig.layout.updatemenus=[]
    fig.update_layout(updatemenus=[dict(type='buttons',direction='right',x=0,y=1.05,buttons=buttons,active=list(MODES).index(mode)),
        dict(type='buttons',direction='right',x=.58,y=1.05,buttons=sizes,active=1)],
        title=dict(text=f"{record['name']} · Bcat only · {int(changed.sum())}/{int(valid.sum())} projections corrected",x=.02),
        uirevision='nucleus-drift',scene_uirevision='nucleus-drift')
    return fig


def nucleus_drift_widget(records,initial_organoid='day4p5_A06_31'):
    import ipywidgets as widgets
    import plotly.graph_objects as go
    organoid=widgets.Dropdown(options=list(records),value=initial_organoid,description='Organoid:')
    view=widgets.ToggleButtons(options=[(label,k) for k,label in MODES.items()],value='both',description='View:')
    size=widgets.FloatSlider(value=4.,min=1,max=8,step=.5,description='Point size:',continuous_update=False)
    figure=go.FigureWidget(plot_nucleus_drift(records[organoid.value]));figure.layout.updatemenus=[]
    def update(change=None):
        new=plot_nucleus_drift(records[organoid.value],mode=view.value,point_size=size.value)
        layout=new.layout.to_plotly_json();layout['updatemenus']=[]
        layout['scene']['camera']=deepcopy(figure.layout.scene.camera.to_plotly_json())
        with figure.batch_update():
            for old,t in zip(figure.data,new.data):
                data=t.to_plotly_json();data.setdefault('customdata',None);old.update(data,overwrite=True)
            figure.update_layout(layout)
    for control in (organoid,view,size):control.observe(update,names='value')
    return widgets.VBox([widgets.HBox([organoid,size]),view,figure]),dict(organoid=organoid,view=view,size=size,figure=figure)
