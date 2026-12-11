"""Plot every intermediate surface-segmentation stage without changing its data."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
from organograph.plotting.meshes import plot_organoid_mesh
from organograph.segmentation.bcat import boundary_network

STAGES = {
    'input': '1 · Processed Bcat',
    'background': '2 · Local background (before gain)',
    'evidence': '3 · Smoothed membrane evidence',
    'quality': '4 · Raw signal quality',
    'seeds': '5 · Cell-interior seeds',
    'watershed': '6 · Initial watershed patches',
    'merged': '7 · After weak-boundary merging',
    'fitted': '8 · Refined boundaries and corners',
    'confidence': '9 · Patch confidence',
    'baseline': '10 · Existing Voronoi fallback',
    'hybrid': '11 · Combined partition',
    'provenance': '12 · Bcat / transition / Voronoi',
}


def _lines(segments):
    x=np.full((len(segments),3,3),np.nan)
    x[:,:2]=segments
    return x.reshape(-1,3)


def plot_bcat_fit_stage(record, stage='fitted', *, fig_size=(1100,760)):
    """Continuous Bcat underneath exact shared boundary lines; no flat unwrap."""
    import plotly.graph_objects as go
    if stage not in STAGES:
        raise ValueError(f'Unknown stage: {stage}')
    fit,fields=record['fit'],record['fields']; s=fit['surface']
    limits=record['color_limits']; colorscale='Viridis'; title='Processed Bcat'
    values=fields['equalized']; labels=None; network=None
    if stage=='background':
        values=fields['local_low']; title='Background'; limits=tuple(np.nanpercentile(values,[1,99]))
    elif stage in ('evidence','seeds'):
        values=fit['evidence']['evidence']; limits=(0,1); title='Local membrane evidence'
    elif stage=='quality':
        values=fit['evidence']['quality']; limits=(0,1); title='Raw signal quality (heuristic)'
    elif stage in ('watershed','merged','fitted'):
        labels=fit[stage]
    elif stage=='baseline':
        labels=fit['baseline']
    elif stage in ('hybrid','provenance'):
        labels=fit['hybrid']['labels']; network=fit['hybrid_network']
        if stage=='provenance':
            values=fit['hybrid']['provenance']; limits=(0,2); title='Boundary source'
            colorscale=[[0,'#9b9b9b'],[.2499,'#9b9b9b'],[.25,'#25a89b'],[.7499,'#25a89b'],[.75,'#e5a331'],[1,'#e5a331']]
    elif stage=='confidence':
        values=np.full(len(s.v),np.nan); limits=(0,1); title='Patch confidence (heuristic)'
        for row in fit['patches'].itertuples(): values[fit['fitted']==row.patch_id]=row.confidence
        labels=fit['fitted']
    if labels is not None and network is None:
        network=fit['network'] if stage in ('fitted','confidence') else boundary_network(s,labels,fit['evidence']['evidence'],fit['evidence']['quality'],fit['parameters']['support_threshold'])
    observed=np.isfinite(values[s.f]).all(axis=1)
    fig=plot_organoid_mesh(SimpleNamespace(v=s.v,f=s.f[observed]),np.nan_to_num(values,nan=limits[0]),
        center_at_zero=False,colorscale=colorscale,vmin=limits[0],vmax=limits[1],fig_size=fig_size)
    lighting=dict(ambient=1,diffuse=0,specular=0,fresnel=0)
    fig.data[0].update(x=s.v[:,0].astype('float32'),y=s.v[:,1].astype('float32'),z=s.v[:,2].astype('float32'),
                       intensity=np.nan_to_num(values,nan=limits[0]).astype('float32'),lighting=lighting,
                       name=title,colorbar=dict(title=title,thickness=16),hovertemplate=title+': %{intensity:.3f}<extra></extra>')
    if stage=='provenance':
        fig.data[0].update(colorbar=dict(tickvals=[0,1,2],ticktext=['Voronoi','Bcat','Transition']))
    missing=s.f[~observed]
    fig.add_trace(go.Mesh3d(x=s.v[:,0],y=s.v[:,1],z=s.v[:,2],i=missing[:,0],j=missing[:,1],k=missing[:,2],
                           color='lightgray',lighting=lighting,showlegend=False,hovertemplate='Missing signal<extra></extra>'))
    # Fixed five-trace structure permits responsive widget updates.
    for mask,color,name,width in [(True,'#ff496c','Boundary supported by Bcat',3),
                                   (False,'#38d9ff','Inferred / weak boundary',3)]:
        segments=np.empty((0,2,3)) if network is None else network['segments'][network['supported']==mask]
        if stage=='baseline' and network is not None:
            segments=network['segments'] if mask else np.empty((0,2,3))
            color='#ffffff'; name='Voronoi boundary' if mask else 'Unused'
        if stage=='provenance': color='#252525' if mask else '#555555'
        xyz=_lines(segments)
        fig.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='lines',line=dict(color=color,width=width),
                                  name=name,showlegend=bool(len(segments)),hoverinfo='skip'))
    points=np.empty((0,3)); marker_name='Fitted junctions'
    if stage=='seeds': points=s.v[fit['seeds']]; marker_name='Interior seeds'
    elif stage=='fitted': points=fit['network']['corners']
    fig.add_trace(go.Scatter3d(x=points[:,0],y=points[:,1],z=points[:,2],mode='markers',
        marker=dict(color='white',size=3,line=dict(color='black',width=.5)),name=marker_name,
        showlegend=bool(len(points)),hovertemplate=marker_name+'<extra></extra>'))
    if labels is not None:
        fig.data[0].update(customdata=labels,hovertemplate='Patch: %{customdata}<br>'+title+': %{intensity:.3f}<extra></extra>')
    fig.update_layout(title=f"{record['name']} · {STAGES[stage]}",template='plotly_white',
        uirevision=record['name'],scene_uirevision=record['name'],margin=dict(l=0,r=155,t=65,b=0),
        legend=dict(x=0,y=.98,bgcolor='rgba(255,255,255,.75)'))
    return fig


def bcat_fit_widget(records, *, initial_organoid=None, initial_stage='fitted'):
    """One linked camera across all intermediate steps, for all supplied organs."""
    import ipywidgets as widgets
    import plotly.graph_objects as go
    name=initial_organoid or next(iter(records))
    organoid=widgets.Dropdown(options=list(records),value=name,description='Organoid:')
    stage=widgets.Dropdown(options=[(label,key) for key,label in STAGES.items()],value=initial_stage,
                           description='Step:',layout=widgets.Layout(width='440px'))
    figure=go.FigureWidget(plot_bcat_fit_stage(records[name],initial_stage))
    status=widgets.HTML()
    def update(change=None):
        record=records[organoid.value]; fit=record['fit']
        new=plot_bcat_fit_stage(record,stage.value)
        camera=deepcopy(figure.layout.scene.camera.to_plotly_json())
        with figure.batch_update():
            for old,trace in zip(figure.data,new.data):
                old.customdata = None
                old.update(trace.to_plotly_json(), overwrite=True)
            layout = new.layout.to_plotly_json()
            layout['scene']['camera'] = camera
            layout['scene']['uirevision'] = 'bcat-fit'
            layout['uirevision'] = 'bcat-fit'
            figure.update_layout(layout)
        status.value=(f"{len(fit['seeds'])} interior seeds · {len(fit['patches'])} candidate patches · "
                      f"{len(fit['hybrid']['accepted_patches'])} accepted Bcat patches. "
                      'Pink = supported boundary; cyan = inferred/weak. Confidence is not calibrated. '
                      'Patch IDs are geometric labels, not nucleus identities.')
    organoid.observe(update,names='value'); stage.observe(update,names='value'); update()
    return widgets.VBox([widgets.HBox([organoid,stage]),status,figure]),dict(figure=figure,organoid=organoid,stage=stage)


def plot_fit_diagnostics(records):
    """Per-organoid distributions and acceptance coverage, not accuracy estimates."""
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(records),4,figsize=(17,3.8*len(records)),squeeze=False,layout='constrained')
    for row,(name,record) in zip(axes,records.items()):
        fit=record['fit']; table=fit['patches']; s=fit['surface']
        if len(table):
            row[0].hist(table.area_um2,bins=35,color='#269d94'); row[0].set_xlim(0,min(table.area_um2.max(),500))
            row[1].hist(table.neighbors,bins=np.arange(-.5,max(12,table.neighbors.max())+1),color='#6579b5')
            row[2].scatter(table.boundary_support,table.confidence,c=np.where(table.used_in_hybrid,'#159b86','#b0b0b0'),s=12,alpha=.7)
        coverage=np.bincount(fit['hybrid']['provenance'],weights=s.area,minlength=3)/s.area.sum()*100
        row[3].bar(['Voronoi','Bcat','Transition'],coverage,color=['#9b9b9b','#25a89b','#e5a331']); row[3].set_ylim(0,100)
        for ax,xlabel in zip(row,['Candidate area (µm²)','Number of neighbours','Boundary support fraction','Surface coverage (%)']):
            ax.set_xlabel(xlabel); ax.grid(alpha=.15)
        row[0].set_title(name); row[2].set_xlim(0,1); row[2].set_ylim(0,1); row[2].set_ylabel('Heuristic confidence')
    return fig


def write_fit_html(record, path):
    """Standalone selector with shared mesh geometry, requiring no kernel/network."""
    import json
    import plotly.io as pio
    from plotly.utils import PlotlyJSONEncoder
    from pathlib import Path
    figures={key:plot_bcat_fit_stage(record,key) for key in STAGES}
    first=figures['input']; base=[t.to_plotly_json() for t in first.data]
    payload={}
    for key,fig in figures.items():
        traces=[]
        for i,trace in enumerate(fig.data):
            data=trace.to_plotly_json(); data.pop('type',None)
            if i < 2:
                for coord in ('x','y','z'): data.pop(coord,None)
                for index in ('i','j','k'):
                    if np.array_equal(data.get(index),base[i].get(index)): data.pop(index,None)
            traces.append(data)
        payload[key]=dict(title=fig.layout.title.to_plotly_json(),traces=traces)
    script = """
    const gd=document.getElementById('{plot_id}');
    const stages=__PAYLOAD__;
    const names=__NAMES__;
    const geometry=[0,1].map(i=>Object.fromEntries(['i','j','k'].map(k=>[k,gd.data[i][k]])));
    const selector=document.createElement('select');
    selector.style='font-size:16px;margin:12px;padding:8px;';
    Object.entries(names).forEach(([key,label])=>{const option=document.createElement('option');
        option.value=key;option.textContent=label;selector.appendChild(option);});
    gd.parentNode.insertBefore(selector,gd);
    selector.onchange=async()=>{
      const stage=stages[selector.value];
      for(let i=0;i<stage.traces.length;i++){
        const trace=Object.assign({},i<2?geometry[i]:{},stage.traces[i]);
        // Missing optional keys must clear the preceding stage's attributes.
        if(i===0 && !('customdata' in trace)) trace.customdata=null;
        await Plotly.restyle(gd,Object.fromEntries(Object.entries(trace).map(([k,v])=>[k,[v]])),[i]);
      }
      await Plotly.relayout(gd,{title:stage.title});
    };
    """
    def display_precision(value):
        # Display-only serialization; numerical NPZ exports retain full precision.
        if isinstance(value, np.ndarray):
            return np.round(value.astype(float), 5).tolist() if value.dtype.kind == 'f' else value.tolist()
        if isinstance(value, dict): return {k:display_precision(v) for k,v in value.items()}
        if isinstance(value, (tuple,list)): return [display_precision(v) for v in value]
        if isinstance(value, (float,np.floating)): return round(float(value),5)
        return value
    script=script.replace('__PAYLOAD__',json.dumps(display_precision(payload),cls=PlotlyJSONEncoder)).replace('__NAMES__',json.dumps(STAGES))
    pio.write_html(first,str(Path(path)),include_plotlyjs=True,full_html=True,post_script=script,
                   config=dict(displaylogo=False,scrollZoom=True))
