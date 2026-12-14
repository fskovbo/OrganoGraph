"""Linked mesh comparison for the Bcat projection study, with lazy field loading."""
from functools import lru_cache, partial
import html
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .adaptive import _panel, projection_comparison_widget


MAIN = {'reference': '10 · Ridge tracked', 'fixed': 'Fixed 3–5 µm', 'ridge': '09 · Ridge straight',
        'old_prefix': '10 + short tracks', 'control': 'Depth first control', 'order': 'Track first',
        'coherent': '+ Coherence', 'partial': '+ Short tracks', 'thickness': '+ Variable width',
        'held_out': 'Held-out choice', 'pooled': 'Best pooled'}
FIELDS = {'equalized':'Processed Bcat', 'mean':'Raw mean', 'difference':'Change from 10',
          'relative':'Raw contrast (%)', 'start':'Starting depth', 'used_um':'Used thickness',
          'width':'Requested thickness', 'tracked':'Tracked', 'partial':'Short track',
          'fallback':'Depth fallback', 'gap':'Gap overlay', 'isolated':'Fragment overlay',
          'junction':'Junction evidence', 'bridge':'Bridge sites', 'peaks':'Local peak width'}
FLAGS = ('tracked','partial','fallback','bridge','gap','isolated')


class ProjectionFields:
    def __init__(self, path, aliases):
        self.path = path
        self.aliases = aliases

    @lru_cache(maxsize=8)
    def __getitem__(self, key):
        with np.load(self.path / f'{self.aliases.get(key,key)}.npz', allow_pickle=False) as z:
            return dict(z)


def load_study(folder):
    """Load mesh geometry once. Read individual projection arrays when selected."""
    folder = Path(folder)
    meta = json.loads((folder/'manifest.json').read_text())
    records = {}
    for name, info in meta['records'].items():
        with np.load(info['reference'], allow_pickle=False) as z:
            mesh = SimpleNamespace(v=z['vertices_xyz_um'], f=z['faces'])
        aliases = dict(held_out=info['held_out_choice'], pooled=meta['pooled_choice'])
        fields = ProjectionFields(folder/'models'/name, aliases)
        records[name] = dict(name=name, mesh=mesh, fields=fields, color_limits=info['color_limits'],
                             metadata=meta, aliases=aliases)
    return records


def _study_field(record, method, field):
    d = record['fields'][method]
    lo, hi = record['color_limits']
    if field in ('mean','equalized'):
        return d[field], lo, hi, 'Viridis', 'Intensity'
    if field == 'difference':
        limit = .2*(hi-lo)
        return d['mean']-record['fields']['reference']['mean'], -limit, limit, 'RdBu_r', 'Δ mean'
    if field == 'relative':
        return d[field], 0., 100., 'Cividis', '%'
    if field == 'start':
        return d[field], 1., 6., 'Plasma', 'µm'
    if field in ('width','used_um'):
        return d[field], 1., 4., 'Viridis', 'µm'
    if field == 'junction':
        return d[field], 0., .6, 'Inferno', 'Y'
    if field == 'peaks':
        # A two-edge display average makes the sparse peak measurements visible.
        if 'nearby' not in record:
            from scipy.sparse import csr_matrix
            f = record['mesh'].f
            links = csr_matrix((np.ones(f.size, bool), (f.ravel(),np.roll(f,1,axis=1).ravel())),
                               shape=(len(d['mean']),)*2)
            links = links + links.T
            links.setdiag(True)
            record['nearby'] = (links @ links).astype(np.float32)
        neighbors = record['nearby']
        count = neighbors @ np.isfinite(d['width_map']).astype(np.float32)
        width = np.divide(neighbors @ np.nan_to_num(d['width_map']), count,
                          out=np.full_like(count,np.nan), where=count>0)
        return width, .75, 2.5, 'Plasma', 'µm'
    if field in ('isolated','gap'):
        gray = np.clip((d['equalized']-lo)/(hi-lo), 0., 1.)
        color = '#ff9921' if field == 'isolated' else '#ff2657'
        return np.where(d[field], 1., gray*.49), 0., 1., [
            [0., '#0b1326'], [.49, '#e0e6ea'], [.6, '#e0e6ea'], [.601, color], [1., color]], ''
    if field in FLAGS:
        return d[field].astype(float), 0., 1., [
            [0., '#294560'], [.499, '#294560'], [.5, '#ffc35c'], [1., '#ffc35c']], ''
    raise ValueError(field)


def _study_panel(record, mode, field, side, *, labels):
    trace, missing, scene = _panel(record,mode,field,side,methods=labels,fields=FIELDS,get_field=_study_field)
    if field in FLAGS:
        trace.text = np.where(record['fields'][mode][field], 'Yes', 'No')
        trace.colorbar.update(tickmode='array',tickvals=[0,1],ticktext=['No','Yes'])
    return trace, missing, scene


def study_viewer(records, metrics, initial_organoid='day4p5_A06_31'):
    """Toggle all optimization trials and view method-specific measurements."""
    import ipywidgets as w
    meta = records[initial_organoid]['metadata']
    labels = dict(MAIN)
    labels.update({m:m for m in meta['methods'] if m not in labels})
    panel = partial(_study_panel, labels=labels)
    ui, state = projection_comparison_widget(records, initial_organoid, methods=MAIN,
                                             field_options=FIELDS, panel=panel)
    expand = w.Checkbox(value=False, description='Show all trials', indent=False)
    readout = w.HTML()
    indexed = metrics.set_index(['organoid','method'])

    def describe(change=None):
        name = state['organoid'].value
        rows = []
        for side, menu in zip(('Left', 'Right'), state['modes']):
            method = records[name]['aliases'].get(menu.value, menu.value)
            if method is None:
                return
            row = indexed.loc[name,method]
            numbers = ''.join(f'<td>{row[k]:.3f}</td>' for k in [
                'contrast_pct','width_um','continuity_pct','junction_pct','isolated_pct','tracked_pct'])
            rows.append(f'<tr><th>{side}</th><td>{html.escape(method)}</td>{numbers}</tr>')
        readout.value = ('<table><tr><th></th><th>Method ID</th><th>Contrast %</th><th>Width µm</th>'
                         '<th>Continuity %</th><th>Y score</th><th>Isolated %</th><th>Tracked %</th></tr>'
                         + ''.join(rows) + '</table>')

    def options(change):
        available = labels if expand.value else MAIN
        for menu, default in zip(state['modes'], ('reference','pooled')):
            old = menu.value
            menu.options = [(v,k) for k,v in available.items()]
            menu.value = old if old in available else default

    for control in [state['organoid'], *state['modes']]:
        control.observe(describe,names='value')
    for menu in state['modes']:
        menu.layout.width = '200px'
    expand.observe(options,names='value')
    state.update(expand=expand, readout=readout)
    describe()
    return w.VBox([expand,ui,readout]), state


def change_plot(table, methods):
    """Signed changes against notebook 10, with one marker per organoid."""
    import matplotlib.pyplot as plt
    columns = ['contrast_pct','width_um','continuity_pct','junction_pct','isolated_pct']
    headings = ['Contrast\npp','Peak width\nµm','Continuity\npp','Y evidence\nscore','Isolated area\npp']
    fig, axes = plt.subplots(1,len(columns),figsize=(12, 4.5),sharey=True,layout='constrained')
    indices = np.arange(len(methods))
    for j,(ax,col,title) in enumerate(zip(axes,columns,headings)):
        ax.axvline(0., color='#8c9aaa',lw=1,ls=':')
        for k,(name,group) in enumerate(table.groupby('organoid')):
            indexed = group.set_index('method')[col]
            change = indexed.loc[methods].values - indexed.loc['reference']
            ax.scatter(change, indices+.16*(k-1), color=['#047a82','#c2551c','#6a55a1'][k],
                       s=27, label=name.removeprefix('day4p5_'))
        ax.set_title(title,fontsize=10)
        ax.set_yticks(indices, [MAIN.get(m,m) for m in methods])
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.grid(axis='y',alpha=.14)
        ax.set_xlabel('Lower is better' if col in ('width_um','isolated_pct') else 'Higher is better',fontsize=9)
        ax.margins(x=.18)
    axes[0].invert_yaxis()
    axes[2].legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.14),frameon=False)
    return fig
