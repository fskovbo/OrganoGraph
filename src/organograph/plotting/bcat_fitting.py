"""Inspect projected nuclei against continuous Bcat before fitting cell boundaries."""

from types import SimpleNamespace

import numpy as np

from organograph.plotting.fluorescence import surface_display_limits
from organograph.plotting.meshes import add_mesh_overlay, plot_organoid_mesh



def add_projected_nuclei_overlay(figure, mesh, projected_vertex_ids, projection_distance_um,
                                 *, cell_ids=None, distance_limits=None, point_size=4., visible=True):
    """Append nuclei in source order, exactly at assigned vertices (including duplicates)."""
    import plotly.graph_objects as go
    vertices=np.asarray(mesh.v);ids=np.asarray(projected_vertex_ids)
    distance=np.asarray(projection_distance_um,dtype=float)
    if ids.ndim!=1 or not np.issubdtype(ids.dtype,np.integer) or distance.shape!=ids.shape:
        raise ValueError('vertex IDs and distances must be matching per-nucleus vectors')
    if np.any((ids < -1)|(ids >= len(vertices))):
        raise ValueError('projected vertex IDs must be -1 or valid mesh indices')
    accepted=ids>=0
    if not np.isfinite(distance[accepted]).all() or np.any(distance[accepted]<0):
        raise ValueError('accepted projection distances must be finite and nonnegative')
    labels=np.asarray(cell_ids if cell_ids is not None else np.arange(len(ids))).astype(str)
    if labels.shape!=ids.shape:raise ValueError('cell_ids must have one entry per nucleus')
    if distance_limits is None:
        distance_limits=(0.,max(1.,float(distance[accepted].max())) if accepted.any() else 1.)
    dlo,dhi=map(float,distance_limits)
    if not np.isfinite([dlo,dhi]).all() or not 0<=dlo<dhi:
        raise ValueError('distance_limits must be finite with 0 <= minimum < maximum')
    if not np.isfinite(point_size) or point_size<=0:raise ValueError('point_size must be positive')
    if not accepted.any():
        figure.add_trace(go.Scatter3d(x=[],y=[],z=[],mode='markers',name='Projected nuclei',
            marker=dict(size=point_size),visible=visible,showlegend=False))
        return figure.data[-1]
    add_mesh_overlay(figure, mesh, ids[accepted], backend="plotly", mode="points",
                     size=point_size, alpha=1., name="Projected nuclei")
    points = vertices[ids[accepted]]
    custom = np.column_stack([labels[accepted], ids[accepted], np.flatnonzero(accepted)])
    figure.data[-1].update(x=points[:, 0], y=points[:, 1], z=points[:, 2],
        customdata=custom, hoverinfo=None,
        marker=dict(size=point_size, color=distance[accepted], colorscale="Reds",
                    cmin=dlo, cmax=dhi, showscale=True, line=dict(color="black", width=.6),
                    colorbar=dict(title="Projection distance (µm)", x=1.01, y=.25, len=.44, thickness=15)),
        hovertemplate=("Cell: %{customdata[0]}<br>Bcat mesh vertex: %{customdata[1]}"
                       "<br>Nucleus → assigned vertex: %{marker.color:.2f} µm<extra></extra>"))
    figure.data[-1].visible=visible
    return figure.data[-1]


def plot_bcat_nuclei_alignment(mesh, intensity, projected_vertex_ids, projection_distance_um,
                               *, cell_ids=None, title="Bcat and projected nuclei",
                               color_limits=None, distance_limits=None, point_size=4.,
                               fig_size=(1100, 750)):
    """Overlay one point per accepted nucleus, exactly at its assigned vertex.

    Uses the existing mesh renderer and vertex-overlay helper. Restore the
    original nucleus order after the overlay helper's vertex deduplication so
    distances and cell IDs cannot become associated with the wrong points.
    Rejected IDs (-1) are excluded. Remaining duplicate assignments are retained
    as overlapping points, without displacing them away from their vertices.
    """
    import plotly.graph_objects as go

    vertices, faces = np.asarray(mesh.v), np.asarray(mesh.f)
    intensity = np.asarray(intensity, dtype=float)
    ids = np.asarray(projected_vertex_ids)
    distance = np.asarray(projection_distance_um, dtype=float)
    if intensity.shape != (len(vertices),):
        raise ValueError("intensity must have one value per mesh vertex")
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or distance.shape != ids.shape:
        raise ValueError("vertex IDs and distances must be matching per-nucleus vectors")
    if np.any((ids < -1) | (ids >= len(vertices))):
        raise ValueError("projected vertex IDs must be -1 or valid mesh indices")
    accepted = ids >= 0
    if not np.isfinite(distance[accepted]).all() or np.any(distance[accepted] < 0):
        raise ValueError("accepted projection distances must be finite and nonnegative")
    labels = np.asarray(cell_ids if cell_ids is not None else np.arange(len(ids))).astype(str)
    if labels.shape != ids.shape:
        raise ValueError("cell_ids must have one entry per nucleus")
    lo, hi = color_limits if color_limits is not None else surface_display_limits(intensity)
    if distance_limits is None:
        distance_limits = (0., max(1., float(np.max(distance[accepted]))) if accepted.any() else 1.)
    dlo, dhi = map(float, distance_limits)
    if not np.isfinite([dlo, dhi]).all() or not 0 <= dlo < dhi:
        raise ValueError("distance_limits must be finite with 0 <= minimum < maximum")

    observed_faces = np.isfinite(intensity[faces]).all(axis=1)
    observed_mesh = SimpleNamespace(v=vertices, f=faces[observed_faces])
    figure = plot_organoid_mesh(observed_mesh, np.nan_to_num(intensity, nan=lo),
        backend="plotly", center_at_zero=False, colorscale="Viridis", vmin=lo, vmax=hi,
        fig_size=fig_size)
    coordinates = dict(x=vertices[:, 0].astype(np.float32), y=vertices[:, 1].astype(np.float32),
                       z=vertices[:, 2].astype(np.float32))
    lighting = dict(ambient=1., diffuse=0., specular=0., fresnel=0.)
    figure.data[0].update(**coordinates, intensity=np.nan_to_num(intensity, nan=lo).astype(np.float32),
        lighting=lighting, name="Processed Bcat", showlegend=False,
        visible=bool(observed_faces.any()),
        colorbar=dict(title="Processed Bcat", x=1.01, y=.76, len=.44, thickness=15),
        hovertemplate="Processed Bcat: %{intensity:.1f}<extra></extra>")
    missing = faces[~observed_faces]
    figure.add_trace(go.Mesh3d(**coordinates, i=missing[:, 0], j=missing[:, 1], k=missing[:, 2],
        color="lightgray", lighting=lighting, visible=bool(len(missing)), showscale=False,
        showlegend=False, hovertemplate="Bcat unavailable<extra></extra>"))
    if accepted.any():
        add_projected_nuclei_overlay(figure, mesh, ids, distance, cell_ids=labels,
            distance_limits=(dlo,dhi), point_size=point_size)
        point_trace = len(figure.data) - 1
        figure.update_layout(updatemenus=[dict(type="buttons", direction="right", x=0., y=1.02,
            buttons=[dict(label=label, method="restyle", args=[{"marker.size": size}, [point_trace]])
                     for label, size in [("Small points", 2.), ("Medium points", 4.), ("Large points", 6.)]])])
    figure.update_layout(template="plotly_white", uirevision=title, scene_uirevision=title,
        margin=dict(l=5, r=180, t=115, b=10),
        title=dict(text=f"{title}<br><sup>{accepted.sum():,} projected nuclei · "
                        "points at assigned vertices · color = projection distance</sup>",
                   x=.02, font=dict(size=17)),
        legend=dict(x=0., y=.98, bgcolor="rgba(255,255,255,0.7)"))
    return figure


def bcat_nuclei_comparison_widget(records, *, method_labels, initial_organoid=None,
                                  initial_method=None, distance_limits=None,
                                  projection_description="Projection"):
    """Switch cached alignment views without recomputing either projection.

    Each record contains mesh, color_limits, and methods. Each method supplies
    intensity, projected_vertex_ids, distance and cell_ids. The explicit arrays
    allow the caller to keep either the field or the points fixed. Camera, point
    size and legend visibility are retained when changing the selected method.
    """
    from copy import deepcopy
    import ipywidgets as widgets
    import plotly.graph_objects as go

    if not records or not method_labels:
        raise ValueError("records and method_labels must be nonempty")
    names = list(records)
    method_keys = list(method_labels)
    name = initial_organoid or names[0]
    method = initial_method or method_keys[0]
    for record in records.values():
        if not set(method_keys).issubset(record['methods']):
            raise ValueError("every organoid must provide all comparison methods")
    if distance_limits is None:
        finite = [np.asarray(p['distance'])[np.asarray(p['projected_vertex_ids']) >= 0]
                  for record in records.values() for p in record['methods'].values()]
        distances = np.concatenate(finite)
        distance_limits = (0., max(1., float(np.max(distances))) if len(distances) else 1.)

    def make_figure(name, method, point_size=4.):
        record, p = records[name], records[name]['methods'][method]
        title = f"{name} · {projection_description}: {method_labels[method]}"
        result = plot_bcat_nuclei_alignment(record['mesh'], p['intensity'],
            p['projected_vertex_ids'], p['distance'], cell_ids=p['cell_ids'], title=title,
            color_limits=record['color_limits'], distance_limits=distance_limits, point_size=point_size)
        if len(result.data) == 2:
            result.add_trace(go.Scatter3d(x=[], y=[], z=[], mode='markers',
                marker=dict(size=point_size), name='Projected nuclei', showlegend=True))
        return result

    organoid = widgets.Dropdown(options=names, value=name, description='Organoid:')
    projection = widgets.ToggleButtons(options=[(label, key) for key, label in method_labels.items()],
        value=method, description=projection_description + ':',
        style={'description_width': 'initial', 'button_width': '200px'})
    status = widgets.HTML()
    figure = go.FigureWidget(make_figure(name, method))
    state = dict(organoid=name, method=method, figure=figure,
                 controls=dict(organoid=organoid, projection=projection))

    def update_status():
        p = records[state['organoid']]['methods'][state['method']]
        accepted = np.asarray(p['projected_vertex_ids']) >= 0
        missing = int(np.sum(~np.isfinite(p['intensity'])))
        status.value = (f"<b>{state['organoid']}</b> · {method_labels[state['method']]} · "
                        f"{accepted.sum():,} projected nuclei · {missing:,} vertices without Bcat. "
                        'One Bcat color scale per organoid; one nucleus-distance scale for the comparison. '
                        'Switching methods preserves the camera and point size.')

    def redraw(change=None):
        point_size = figure.data[2].marker.size
        visible = figure.data[2].visible
        camera = deepcopy(figure.layout.scene.camera.to_plotly_json())
        replacement = make_figure(organoid.value, projection.value, point_size=point_size)
        with figure.batch_update():
            for trace, new in zip(figure.data, replacement.data):
                trace.update(new.to_plotly_json())
            figure.data[2].visible = visible
            layout = replacement.layout.to_plotly_json()
            layout['scene']['camera'] = camera
            layout['uirevision'] = 'keep-alignment-camera'
            layout['scene']['uirevision'] = 'keep-alignment-camera'
            figure.update_layout(layout)
        state.update(organoid=organoid.value, method=projection.value)
        update_status()

    for control in (organoid, projection):
        control.observe(redraw, names='value')
    update_status()
    return widgets.VBox([organoid, projection, status, figure]), state


def plot_bcat_projection_comparison(record, *, method_labels, title="Bcat projection comparison",
                                    initial_method="normal", distance_limits=None):
    """Standalone Plotly comparison; change Bcat while keeping nuclei fixed."""
    first = record['methods'][initial_method]
    for p in record['methods'].values():
        if (not np.array_equal(p['projected_vertex_ids'], first['projected_vertex_ids'])
                or not np.array_equal(p['cell_ids'], first['cell_ids'])
                or not np.array_equal(p['distance'], first['distance'], equal_nan=True)):
            raise ValueError("Bcat comparison requires identical nuclei in every method")
    figure = plot_bcat_nuclei_alignment(record['mesh'], first['intensity'],
        first['projected_vertex_ids'], first['distance'], cell_ids=first['cell_ids'],
        title=f"{title} · {method_labels[initial_method]}", color_limits=record['color_limits'],
        distance_limits=distance_limits)
    faces = np.asarray(record['mesh'].f)
    buttons = []
    for method, label in method_labels.items():
        values = np.asarray(record['methods'][method]['intensity'])
        valid = np.isfinite(values[faces]).all(axis=1)
        good, bad = faces[valid], faces[~valid]
        update = dict(intensity=[np.nan_to_num(values, nan=record['color_limits'][0]).astype(np.float32), None],
                      i=[good[:, 0], bad[:, 0]], j=[good[:, 1], bad[:, 1]], k=[good[:, 2], bad[:, 2]],
                      visible=[bool(len(good)), bool(len(bad))])
        caption = (f"{title} · {label}<br><sup>Same nuclei and display limits · "
                   "points at assigned vertices · color = nucleus projection distance</sup>")
        buttons.append(dict(label=label, method="update", args=[update, {'title.text': caption}, [0, 1]]))
    menus = list(figure.layout.updatemenus)
    menus.append(dict(type='buttons', direction='right', x=.45, y=1.02,
                      active=list(method_labels).index(initial_method), buttons=buttons))
    figure.update_layout(updatemenus=menus, uirevision='keep-bcat-comparison-camera',
                         scene_uirevision='keep-bcat-comparison-camera')
    return figure
