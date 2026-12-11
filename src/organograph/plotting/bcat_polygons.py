"""Inspect membrane-only initialization, straight fitting and topology proposals."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from organograph.plotting.bcat_segmentation import plot_bcat_fit_stage, _lines
from organograph.plotting.bcat_fitting import add_projected_nuclei_overlay

STAGES={
    'input':'1 · Processed Bcat',
    'background':'2 · Local background',
    'evidence':'3 · Membrane evidence',
    'quality':'4 · Raw signal quality',
    'seeds':'5 · Interior seeds',
    'watershed':'6 · Watershed',
    'merged':'7 · Weak-boundary merging',
    'fitted':'8 · Previous mesh-label refinement',
    'initial':'9 · Straight edges at initial junctions',
    'straight':'10 · Straight edges after junction fitting',
    'final':'11 · After split/merge proposals',
    'sides':'12 · Actual polygon side counts',
    'changes':'13 · Added and removed edges',
    'unresolved':'14 · Polygons needing further work',
    'long_edges':'15 · Unusually long edges',
    'shape_outliers':'16 · Large or elongated cells',
    'weak_candidates':'17 · Tested weak dividers',
    'refined':'18 · After local anomaly review',
    'review_changes':'19 · Local review: added and replaced edges',
    'remaining_anomalies':'20 · Remaining shape anomalies',
}


def _display_segments(record,result,mask):
    segments=result['segments'][mask].copy()
    faces=result['segment_faces'][mask]
    # Tiny display-only lift prevents depth-buffer flicker; exports stay exactly on the surface.
    s=record['fit']['surface'];tri=s.v[s.f[faces]]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-12)
    if np.sum(np.einsum('ij,ij->i',s.v[s.f[:,0]],np.cross(s.v[s.f[:,1]]-s.v[s.f[:,0]],s.v[s.f[:,2]]-s.v[s.f[:,0]])))<0:normal=-normal
    segments+=.025*normal[:,None]
    return _lines(segments)


def available_polygon_stages(record):
    review={'long_edges','shape_outliers','weak_candidates','refined','review_changes','remaining_anomalies'}
    return {k:v for k,v in STAGES.items() if k not in review or
            ('anomalies' in record and 'refined' in record['polygons'])}


def plot_polygon_stage(record,stage='straight',*,fig_size=(1150,780),show_nuclei=True,point_size=4.):
    """Overlay fixed nucleus projections on any available Bcat fitting stage."""
    if stage not in available_polygon_stages(record):
        raise ValueError(f'Stage {stage} is unavailable; enable anomaly review to inspect its stages')
    figure=_plot_polygon_stage_base(record,stage,fig_size=fig_size)
    if 'nuclei' in record:
        n=record['nuclei']
        trace=add_projected_nuclei_overlay(figure,record['fit']['surface'],
            n['projected_vertex_ids'],n['projection_distance_um'],cell_ids=n['cell_id'],
            distance_limits=n['distance_limits'],point_size=point_size,visible=show_nuclei)
        # Diagnostic stages need a third colorbar; keep all scales separately labelled.
        if figure.data[5].marker.showscale:
            figure.data[0].colorbar.update(y=.82,len=.28)
            figure.data[5].marker.colorbar.update(y=.49,len=.25)
            trace.marker.colorbar.update(y=.16,len=.28)
        else:
            figure.data[0].colorbar.update(y=.76,len=.40)
            trace.marker.colorbar.update(y=.25,len=.40)
    return figure


def _plot_polygon_stage_base(record,stage='straight',*,fig_size=(1150,780)):
    import plotly.graph_objects as go
    if stage not in STAGES:raise ValueError(f'Unknown stage {stage}')
    if stage in ('long_edges','shape_outliers','weak_candidates','review_changes','remaining_anomalies'):
        return _plot_anomaly_stage(record,stage,fig_size)
    base=stage if stage in ('input','background','evidence','quality','seeds','watershed','merged','fitted') else 'input'
    figure=plot_bcat_fit_stage(record,base,fig_size=fig_size)
    figure.add_trace(go.Scatter3d(x=[],y=[],z=[],mode='markers',name='Cell diagnostics',showlegend=False))
    figure.add_trace(go.Scatter3d(x=[],y=[],z=[],mode='lines',name='Removed edges',showlegend=False))
    if stage in ('initial','straight','final','refined','sides','changes','unresolved'):
        result=record['polygons'][stage if stage in ('initial','straight','final','refined') else 'final']
        edges=result['edges'];index=result['segment_edge'];p=record['polygons']['parameters']
        supported=edges.support.to_numpy()>=p['support_threshold']
        if stage=='changes':
            previous=record['polygons']['straight'];oldkeys=set(zip(previous['edges'].corner_a,previous['edges'].corner_b))
            keys=list(zip(edges.corner_a,edges.corner_b));added=np.array([k not in oldkeys for k in keys])
            selections=[(~added,'#999999','Unchanged edge'),(added,'#ffb000','Added or reconnected edge')]
            newkeys=set(keys);gone=np.array([k not in newkeys for k in zip(previous['edges'].corner_a,previous['edges'].corner_b)])
            xyz=_display_segments(record,previous,gone[previous['segment_edge']])
            figure.data[6].update(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],line=dict(color='#ef4892',width=3),
                                   name='Removed or replaced edge',showlegend=bool(len(xyz)),hoverinfo='skip')
        else:
            selections=[(supported,'#ff496c','Membrane-supported edge'),(~supported,'#38d9ff','Weak / inferred edge')]
        for trace,(selection,color,name) in zip(figure.data[2:4],selections):
            xyz=_display_segments(record,result,selection[index])
            trace.update(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],line=dict(color=color,width=3),name=name,
                         showlegend=bool(len(xyz)),hoverinfo='skip')
        xyz=result['corners']
        figure.data[4].update(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],name='Shared junctions',
            customdata=result['corner_ids'],showlegend=True,hovertemplate='Junction %{customdata}<extra></extra>')
        cells=result['cells'];by_id={int(i):x for i,x in zip(result['corner_ids'],result['corners'])}
        cell_ids=cells.cell_id.to_numpy(int)
        # Markers on an actual corner avoid floating centroid markers inside the organoid.
        points=np.array([by_id[result['cycles'][int(c)][0]] for c in cell_ids]).reshape(-1,3)
        if stage=='sides':
            values=cells.sides.to_numpy();selected=np.ones(len(cells),bool)
            marker=dict(size=4,color=values,colorscale='Turbo',cmin=3,cmax=9,showscale=True,
                        colorbar=dict(title='Polygon sides',tickvals=list(range(3,10)),x=1.02,y=.23,len=.35))
        elif stage=='unresolved':
            selected=(~cells.degree_ok.to_numpy())|(~cells.geometry_valid.to_numpy())|(cells.boundary_support.to_numpy()<.45)
            values=np.where(~cells.geometry_valid,2,np.where(~cells.degree_ok,1,0))
            marker=dict(size=5,color=values[selected],colorscale=[[0,'#e6b83b'],[.49,'#e6b83b'],[.5,'#df6e3a'],[.74,'#df6e3a'],[.75,'#bd3c7b'],[1,'#bd3c7b']],cmin=0,cmax=2,showscale=True,
                colorbar=dict(title='Needs inspection',tickvals=[0,1,2],ticktext=['Weak support','Outside 5–7','Geometry'],x=1.02,y=.23,len=.35))
        else:selected=np.zeros(len(cells),bool);marker=dict(size=3)
        custom=np.column_stack([cell_ids,cells.sides,cells.boundary_support,cells.inferred_edges])
        points=points[selected]
        figure.data[5].update(x=points[:,0],y=points[:,1],z=points[:,2],marker=marker,
            customdata=custom[selected],name='Polygon diagnostics',showlegend=bool(len(points)),
            hovertemplate='Patch %{customdata[0]}<br>Sides: %{customdata[1]}<br>Boundary support: %{customdata[2]:.2f}<br>New inferred edges: %{customdata[3]}<extra></extra>')
        if stage in ('sides','unresolved'):
            figure.data[0].colorbar.update(y=.76,len=.40)
    figure.update_layout(title=f"{record['name']} · {STAGES[stage]}",uirevision=record['name'])
    return figure


def _plot_anomaly_stage(record,stage,fig_size):
    final=stage in ('review_changes','remaining_anomalies')
    result=record['polygons']['refined' if final else 'final']
    figure=_plot_polygon_stage_base(record,'refined' if final else 'final',fig_size=fig_size)
    review=record['anomalies'];diag=review['after' if final else 'before']
    def line(trace,xyz,color,name,width=3):
        trace.update(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],line=dict(color=color,width=width),
                     name=name,showlegend=bool(len(xyz)),hoverinfo='skip')
    all_mask=np.ones(len(result['segments']),bool)
    line(figure.data[2],_display_segments(record,result,all_mask),'#999999','Current network',2)
    line(figure.data[3],np.empty((0,3)),'#ffb000','Flagged edges')
    figure.data[4].update(x=[],y=[],z=[],showlegend=False)
    if stage in ('long_edges','remaining_anomalies'):
        flagged=set(zip(diag['edges'].query('long_edge').corner_a,diag['edges'].query('long_edge').corner_b))
        mask=np.array([(r.corner_a,r.corner_b) in flagged for r in result['edges'].itertuples()])
        line(figure.data[3],_display_segments(record,result,mask[result['segment_edge']]),'#ffb000','Locally longest edge',5)
    elif stage=='weak_candidates':
        log=review['proposals'];accepted=set(log.loc[log.accepted,'proposal'])
        cr=dict(segments=review['candidate_segments'],segment_faces=review['candidate_faces'])
        good=np.isin(review['candidate_proposal'],list(accepted))
        line(figure.data[6],_display_segments(record,result,all_mask),'#777777','Before review',1)
        line(figure.data[2],_display_segments(record,cr,~good),'#e7aa3b','Rejected fitted candidate',3)
        line(figure.data[3],_display_segments(record,cr,good),'#42efb1','Accepted candidate',5)
    elif stage=='review_changes':
        previous=record['polygons']['final'];edges=result['edges']
        oldkeys=set(zip(previous['edges'].corner_a,previous['edges'].corner_b));newkeys=set(zip(edges.corner_a,edges.corner_b))
        added=np.array([k not in oldkeys for k in zip(edges.corner_a,edges.corner_b)])
        gone=np.array([k not in newkeys for k in zip(previous['edges'].corner_a,previous['edges'].corner_b)])
        line(figure.data[3],_display_segments(record,result,added[result['segment_edge']]),'#42efb1','Added / reconnected',4)
        line(figure.data[6],_display_segments(record,previous,gone[previous['segment_edge']]),'#f04b94','Removed / replaced',3)
    if stage in ('long_edges','shape_outliers','remaining_anomalies'):
        cells=diag['cells'];selected=cells.flagged if stage=='remaining_anomalies' else cells.long_edge if stage=='long_edges' else cells.large_area|cells.elongated
        cells=cells[selected];by_id=dict(zip(result['corner_ids'],result['corners']))
        xyz=np.array([by_id[result['cycles'][int(c)][0]] for c in cells.cell_id]).reshape(-1,3)
        p=review['parameters'];severity=np.maximum(cells.area_ratio/p['large_area_ratio'],cells.aspect_ratio/p['aspect_ratio'])
        custom=cells[['cell_id','flags','area_ratio','aspect_ratio','neighbor_count']].to_numpy()
        figure.data[5].update(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],customdata=custom,
            marker=dict(size=5,color=np.maximum(severity,1),colorscale='YlOrRd',cmin=1,cmax=2,showscale=True,
                colorbar=dict(title='Shape / threshold',x=1.02,y=.23,len=.35)),
            name='Flagged cell (corner marker)',showlegend=bool(len(xyz)),
            hovertemplate='Cell %{customdata[0]}: %{customdata[1]}<br>Area / neighbour median: %{customdata[2]:.2f}<br>Aspect ratio: %{customdata[3]:.2f}<br>Neighbours: %{customdata[4]}<extra></extra>')
        figure.data[0].colorbar.update(y=.76,len=.40)
    figure.update_layout(title=f"{record['name']} · {STAGES[stage]}")
    return figure


def plot_anomaly_diagnostics(records):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(records),3,figsize=(15,3.8*len(records)),squeeze=False,layout='constrained')
    for row,(name,record) in zip(axes,records.items()):
        review=record['anomalies'];labels=['Long edge','Large area','Elongated'];x=np.arange(3)
        for offset,stage,color in [(-.18,'before','#8b9cad'),(.18,'after','#7c45bb')]:
            c=review[stage]['cells'];row[0].bar(x+offset,[c.long_edge.sum(),c.large_area.sum(),c.elongated.sum()],.36,label=stage,color=color)
        row[0].set_xticks(x,labels);row[0].set_title(name+' · flagged cells');row[0].legend()
        log=review['proposals'];accepted=log[log.accepted]
        for kind,color in [('split','#df9f37'),('reconnect','#42b99a')]:
            a=accepted[accepted.kind==kind];row[1].scatter(a.base_gain,a.shape_gain,label=kind,color=color)
        row[1].axhline(0,color='#aaa',lw=.8);row[1].axvline(0,color='#aaa',lw=.8)
        row[1].set_xlabel('Base model improvement');row[1].set_ylabel('Local shape improvement');row[1].legend()
        row[2].hist(accepted.ridge_contrast,bins=np.linspace(0,1,21),color='#42b99a')
        row[2].axvline(review['parameters']['min_ridge_contrast'],color='#555',ls='--')
        row[2].set_xlabel('Accepted divider: ridge above flanks');row[2].set_ylabel('Count')
    return fig


def polygon_widget(records,*,initial_organoid=None,initial_stage='final',point_size=4.):
    import ipywidgets as widgets
    import plotly.graph_objects as go
    organoid=widgets.Dropdown(options=list(records),value=initial_organoid or next(iter(records)),description='Organoid:')
    available={k:v for k,v in STAGES.items() if all(k in available_polygon_stages(r) for r in records.values())}
    if initial_stage not in available:initial_stage='final'
    stage=widgets.Dropdown(options=[(label,key) for key,label in available.items()],value=initial_stage,
        description='Stage:',layout=widgets.Layout(width='470px'))
    has_nuclei=all('nuclei' in r for r in records.values())
    show=widgets.Checkbox(value=True,description='Show projected nuclei',indent=False)
    size=widgets.FloatSlider(value=point_size,min=1,max=8,step=.5,description='Point size:',continuous_update=False)
    figure=go.FigureWidget(plot_polygon_stage(records[organoid.value],stage.value,point_size=point_size));status=widgets.HTML()
    def update(change=None):
        record=records[organoid.value]
        visible=figure.data[-1].visible if has_nuclei else True
        point_size=figure.data[-1].marker.size if has_nuclei else 4.
        new=plot_polygon_stage(record,stage.value,show_nuclei=visible,point_size=point_size)
        layout=new.layout.to_plotly_json();layout['scene']['camera']=deepcopy(figure.layout.scene.camera.to_plotly_json())
        layout['scene']['uirevision']='bcat-polygons';layout['uirevision']='bcat-polygons'
        with figure.batch_update():
            for old,trace in zip(figure.data,new.data):
                data=trace.to_plotly_json()
                # Set a missing payload explicitly, without first clearing an
                # unchanged array: FigureWidget batches compare against the
                # pre-batch value and would otherwise drop fixed nucleus IDs.
                data.setdefault('customdata',None)
                old.update(data,overwrite=True)
            figure.update_layout(layout)
        result=record['polygons'];table=result.get('refined',result['final'])['cells'];log=result['proposals']
        extra=int(record['anomalies']['proposals'].accepted.sum()) if 'anomalies' in record else None
        text=(f"{len(table)} polygons · {int(table.degree_ok.sum())} with 5–7 sides · "
              f"{int(log.accepted.sum())} initial topology changes. ")
        text+=f'{extra} local-review changes. ' if extra is not None else 'Anomaly refinement disabled. '
        if has_nuclei:
            ids=record['nuclei']['projected_vertex_ids'];accepted=int(np.sum(ids>=0))
            text+=f'{accepted} projected nuclei ({len(ids)-accepted} rejected); color = projection distance in µm. '
        status.value=text+'Nuclei are an overlay; patch assignment and nucleus-guided fitting have not been performed.'
    def update_points(change=None):
        if has_nuclei:figure.data[-1].update(visible=show.value,marker_size=size.value)
    organoid.observe(update,names='value');stage.observe(update,names='value')
    show.observe(update_points,names='value');size.observe(update_points,names='value');update()
    children=[widgets.HBox([organoid,stage])]
    if has_nuclei:children.append(widgets.HBox([show,size]))
    return widgets.VBox(children+[status,figure]),dict(organoid=organoid,stage=stage,figure=figure,
        show_nuclei=show,point_size=size)


def plot_polygon_diagnostics(records):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(records),3,figsize=(15,3.8*len(records)),squeeze=False,layout='constrained')
    for row,(name,record) in zip(axes,records.items()):
        result=record['polygons']
        for stage,color in [('initial','#999999'),('straight','#459ccc'),('final','#c95340')]+([('refined','#7c45bb')] if 'refined' in result else []):
            cells=result[stage]['cells'];counts=cells.sides.value_counts().sort_index()
            row[0].plot(counts.index,counts.values,'o-',label=stage,color=color)
            row[1].hist(cells.boundary_support,bins=np.linspace(0,1,21),histtype='step',label=stage,color=color)
        row[0].axvspan(4.5,7.5,color='#b5e5bb',alpha=.3);row[0].set_title(name);row[0].set_xlabel('Actual polygon sides');row[0].legend()
        row[1].set_xlabel('Boundary support (heuristic)');row[1].legend()
        log=result['proposals'];accepted=log[log.accepted]
        row[2].bar(['Split','Merge'],[(accepted.kind=='split').sum(),(accepted.kind=='merge').sum()],color=['#df9f37','#cd5487'])
        row[2].set_title('Accepted topology changes')
        for ax in row:ax.grid(alpha=.15)
    return fig


def write_polygon_html(record,path,*,initial_stage="final"):
    """Self-contained stage dropdown, with shared mesh geometry and full overlays."""
    import plotly.io as pio
    from plotly.utils import PlotlyJSONEncoder
    available=available_polygon_stages(record)
    if initial_stage not in available:initial_stage='final'
    first=plot_polygon_stage(record,initial_stage);base=[t.to_plotly_json() for t in first.data];payload={}
    for key in available:
        fig=plot_polygon_stage(record,key);traces=[]
        for i,trace in enumerate(fig.data):
            data=trace.to_plotly_json();data.pop('type',None)
            if i<2:
                for name in ('x','y','z'):data.pop(name,None)
                for name in ('i','j','k'):
                    if np.array_equal(data.get(name),base[i].get(name)):data.pop(name,None)
            traces.append(data)
        payload[key]=dict(title=fig.layout.title.to_plotly_json(),traces=traces)
    def display_precision(value):
        if isinstance(value,np.ndarray):return np.round(value.astype(float),5).tolist() if value.dtype.kind=='f' else value.tolist()
        if isinstance(value,dict):return {k:display_precision(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [display_precision(v) for v in value]
        return value
    script="""
    const gd=document.getElementById('{plot_id}');
    const stages=__PAYLOAD__;
    const names=__NAMES__;
    const geometry=[0,1].map(i=>Object.fromEntries(['i','j','k'].map(k=>[k,gd.data[i][k]])));
    const selector=document.createElement('select');selector.style='font-size:16px;margin:12px;padding:8px;';
    Object.entries(names).forEach(([key,label])=>{const option=document.createElement('option');option.value=key;option.textContent=label;selector.appendChild(option);});
    selector.value=__INITIAL__;
    gd.parentNode.insertBefore(selector,gd);
    const nucleusIndex=gd.data.findIndex(t=>t.name==='Projected nuclei');
    if(nucleusIndex>=0){
      const label=document.createElement('label');label.style='margin:12px;';
      const show=document.createElement('input');show.type='checkbox';show.checked=true;
      label.append(show,document.createTextNode(' Show projected nuclei '));
      const size=document.createElement('input');size.type='range';size.min=1;size.max=8;size.step=.5;size.value=4;
      label.append(document.createTextNode(' Point size '),size);gd.parentNode.insertBefore(label,gd);
      show.onchange=()=>Plotly.restyle(gd,{visible:show.checked},[nucleusIndex]);
      size.oninput=()=>Plotly.restyle(gd,{'marker.size':Number(size.value)},[nucleusIndex]);
    }
    selector.onchange=async()=>{
      const stage=stages[selector.value];
      const nucleusVisible=nucleusIndex>=0?gd.data[nucleusIndex].visible:true;
      const nucleusSize=nucleusIndex>=0?gd.data[nucleusIndex].marker.size:4;
      for(let i=0;i<stage.traces.length;i++){
        const trace=Object.assign({},i<2?geometry[i]:{},stage.traces[i]);
        if(!('customdata' in trace))trace.customdata=null;
        if(i===nucleusIndex){trace.visible=nucleusVisible;trace.marker=Object.assign({},trace.marker,{size:nucleusSize});}
        await Plotly.restyle(gd,Object.fromEntries(Object.entries(trace).map(([k,v])=>[k,[v]])),[i]);
      }
      await Plotly.relayout(gd,{title:stage.title});
    };
    """
    script=script.replace('__PAYLOAD__',json.dumps(display_precision(payload),cls=PlotlyJSONEncoder)).replace('__NAMES__',json.dumps(available)).replace('__INITIAL__',json.dumps(initial_stage))
    pio.write_html(first,str(Path(path)),include_plotlyjs=True,full_html=True,post_script=script,config=dict(displaylogo=False,scrollZoom=True))
