"""Inspect ZYX fluorescence volumes and fields projected onto surface meshes."""

import numpy as np


def volume_display_limits(volume, percentiles=(1.0, 99.7), max_samples=500_000):
    """Estimate one display window for the whole stack from a strided sample.

    These limits affect display only. Using one window for all slices avoids
    making dim planes look as bright as bright planes through auto-contrast.
    """
    if volume.ndim != 3 or min(volume.shape) < 1:
        raise ValueError("volume must be a nonempty ZYX array")
    low, high = percentiles
    if not 0 <= low < high <= 100:
        raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    step = max(1, int(np.ceil((volume.size / max_samples) ** (1 / 3))))
    sample = volume[::step, ::step, ::step]
    lo, hi = np.nanpercentile(sample, (low, high))
    if not np.isfinite([lo, hi]).all():
        raise ValueError("volume has no finite sampled intensities")
    return float(lo), float(hi if hi > lo else lo + 1)


def _spacing(spacing_zyx):
    if spacing_zyx is None:
        return np.ones(3), "voxel", "auto"
    spacing = np.asarray(spacing_zyx, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing_zyx must contain three positive finite values in µm")
    return spacing, "µm", "equal"


def _draw_mesh_slice(ax, mesh, axis_zyx, index, spacing_zyx):
    """Draw an exact section of mesh.v/mesh.f, supplied in XYZ voxel coordinates."""
    from matplotlib.collections import LineCollection
    from organograph.mesh.slices import mesh_plane_segments

    segments = mesh_plane_segments(mesh.v, mesh.f, axis=2 - axis_zyx, position=index)
    row, col = [i for i in range(3) if i != axis_zyx]
    xy = segments[..., [2 - col, 2 - row]] * np.asarray(spacing_zyx)[[col, row]]
    # Short dashes keep the mask visible where the contours coincide.
    ax.add_collection(LineCollection(xy, colors="#00d7ff", linewidths=1.1,
                                    linestyles=(0, (4, 2)), label="Mesh section"))


def plot_fluorescence_slices(
    bcat, *, dapi=None, labels=None, label_id=None, index_zyx=None,
    channel="Bcat", bcat_limits=None, dapi_limits=None, gamma=1.0,
    spacing_zyx=None, show_labels=False, show_crosshairs=False, title="",
    mesh=None, show_mesh=False,
):
    """Plot three full-resolution orthogonal slices without projecting the field.

    Array order is explicitly ZYX. Voxel coordinates refer to pixel centers.
    With unknown spacing, panels fill their axes and do NOT show physical aspect.
    With spacing supplied in µm, physical aspect is preserved. Bcat/DAPI overlay
    uses green/magenta, with independent stack-wide contrast windows.
    Optional mesh.v/mesh.f must already be in XYZ voxel coordinates. Cyan dashed
    lines show actual triangle/plane intersections; registration is the caller's
    responsibility and is not fitted here.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    if bcat.ndim != 3 or min(bcat.shape) < 1:
        raise ValueError("bcat must be a nonempty ZYX array")
    for name, array in (("dapi", dapi), ("labels", labels)):
        if array is not None and array.shape != bcat.shape:
            raise ValueError(f"{name} must have the same ZYX shape as bcat")
    if channel not in ("Bcat", "DAPI", "Overlay"):
        raise ValueError("channel must be Bcat, DAPI, or Overlay")
    if channel != "Bcat" and dapi is None:
        raise ValueError("DAPI data are required for this channel")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive and finite")
    indices = np.asarray(bcat.shape) // 2 if index_zyx is None else np.asarray(index_zyx)
    if (indices.shape != (3,) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= bcat.shape)):
        raise ValueError("index_zyx must contain three in-bounds integer indices")
    spacing, unit, aspect = _spacing(spacing_zyx)
    bcat_limits = volume_display_limits(bcat) if bcat_limits is None else bcat_limits
    bnorm = PowerNorm(gamma, vmin=bcat_limits[0], vmax=bcat_limits[1], clip=True)
    if channel != "Bcat":
        dapi_limits = volume_display_limits(dapi) if dapi_limits is None else dapi_limits
        dnorm = PowerNorm(gamma, vmin=dapi_limits[0], vmax=dapi_limits[1], clip=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    names = "zyx"
    for axis, (ax, plane) in enumerate(zip(axes, ("XY", "XZ", "YZ"))):
        selection = [slice(None)] * 3
        selection[axis] = int(indices[axis])
        selection = tuple(selection)
        row, col = [i for i in range(3) if i != axis]
        height, width = bcat[selection].shape
        extent = (-0.5 * spacing[col], (width - 0.5) * spacing[col],
                  -0.5 * spacing[row], (height - 0.5) * spacing[row])
        if channel == "Overlay":
            b = bnorm(bcat[selection].astype(np.float32))
            d = dnorm(dapi[selection].astype(np.float32))
            rgb = np.stack((d, b, d), axis=-1)
            ax.imshow(rgb, origin="lower", extent=extent, aspect=aspect,
                      interpolation="nearest")
        else:
            data, norm = (bcat, bnorm) if channel == "Bcat" else (dapi, dnorm)
            im = ax.imshow(data[selection], origin="lower", extent=extent,
                           aspect=aspect, cmap="gray", norm=norm, interpolation="nearest")
        if show_labels and labels is not None:
            mask = labels[selection] != 0 if label_id is None else labels[selection] == label_id
            if mask.any() and not mask.all():
                ax.contour(np.arange(width) * spacing[col], np.arange(height) * spacing[row],
                           mask, levels=[0.5], colors=["#ffb833"], linewidths=0.8)
        if show_mesh and mesh is not None:
            _draw_mesh_slice(ax, mesh, axis, int(indices[axis]), spacing)
        if show_crosshairs:
            ax.axvline(indices[col] * spacing[col], color="cyan", alpha=0.5, lw=0.6)
            ax.axhline(indices[row] * spacing[row], color="cyan", alpha=0.5, lw=0.6)
        ax.set(xlabel=f"{names[col]} ({unit})", ylabel=f"{names[row]} ({unit})",
               title=f"{plane} · {names[axis]} index {indices[axis]}")
    if channel != "Overlay":
        fig.colorbar(im, ax=axes, shrink=0.8, label=f"{channel} raw intensity (display clipped)")
    aspect_note = "physical aspect" if spacing_zyx is not None else "voxel coordinates; panel aspect uncalibrated"
    subtitle = "Bcat green / DAPI magenta" if channel == "Overlay" else channel
    if show_labels and labels is not None:
        subtitle += " · supplied organoid label in amber"
    if show_mesh and mesh is not None:
        subtitle += " · mesh section in dashed cyan"
    fig.suptitle(f"{title}\n{subtitle} · {aspect_note}")
    return fig


def plot_fluorescence_depths(volume, *, indices=None, limits=None, gamma=1.0,
                             spacing_zyx=None, title="Bcat", labels=None, label_id=None,
                             mesh=None):
    """Eight XY slices spanning the stack, all with the same contrast window."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    limits = volume_display_limits(volume) if limits is None else limits
    spacing, unit, _ = _spacing(spacing_zyx)
    if indices is None:
        indices = np.linspace(0.08, 0.92, 8) * (volume.shape[0] - 1)
        indices = np.rint(indices).astype(int)
    indices = np.asarray(indices)
    if (indices.ndim != 1 or len(indices) == 0
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= volume.shape[0])):
        raise ValueError("indices must be in-bounds integer Z indices")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be positive and finite")
    fig, axes = plt.subplots(int(np.ceil(len(indices) / 4)), 4, figsize=(14, 8),
                             squeeze=False, layout="constrained")
    ny, nx = volume.shape[1:]
    extent = (-0.5 * spacing[2], (nx - 0.5) * spacing[2],
              -0.5 * spacing[1], (ny - 0.5) * spacing[1])
    norm = PowerNorm(gamma, vmin=limits[0], vmax=limits[1], clip=True)
    for ax, z in zip(axes.flat, indices):
        ax.imshow(volume[z], origin="lower", cmap="gray", norm=norm, extent=extent,
                  aspect="equal", interpolation="nearest")
        if labels is not None:
            mask = labels[z] != 0 if label_id is None else labels[z] == label_id
            if mask.any() and not mask.all():
                ax.contour(np.arange(nx) * spacing[2], np.arange(ny) * spacing[1],
                           mask, levels=[0.5], colors=["#ffb833"], linewidths=0.8)
        if mesh is not None:
            _draw_mesh_slice(ax, mesh, 0, int(z), spacing)
        ax.set(title=f"z index {z}", xlabel=f"x ({unit})", ylabel=f"y ({unit})")
    for ax in list(axes.flat)[len(indices):]:
        ax.set_visible(False)
    overlays = ""
    if labels is not None:
        overlays += " · mask amber"
    if mesh is not None:
        overlays += " · mesh dashed cyan"
    fig.suptitle(f"{title} · raw XY slices{overlays}\nshared display window [{limits[0]:.0f}, {limits[1]:.0f}]")
    return fig


def fluorescence_slice_viewer(samples, *, spacing_zyx=None, show_mesh=False):
    """Notebook controls for named samples containing bcat/dapi/labels/label_id.

    Arrays can remain memory-mapped. Only displayed planes are converted to
    colors; percentile estimates use small strided samples and are cached.
    """
    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from IPython.display import display

    if not samples:
        raise ValueError("samples must not be empty")
    sample_choice = widgets.Dropdown(options=list(samples), description="Organoid:")
    channel = widgets.Dropdown(options=["Bcat", "DAPI", "Overlay"], description="Channel:")
    first = samples[sample_choice.value]["bcat"]
    sliders = [widgets.IntSlider(description=f"{axis} index:", min=0, max=n - 1,
                                 value=n // 2, continuous_update=False)
               for axis, n in zip("zyx", first.shape)]
    contrast = widgets.FloatRangeSlider(value=(1, 99.7), min=0, max=100, step=0.1,
                                        description="Percentiles:", continuous_update=False,
                                        readout_format=".1f", layout=widgets.Layout(width="450px"))
    gamma = widgets.FloatSlider(value=1, min=0.2, max=2, step=0.1,
                                description="Gamma:", continuous_update=False)
    outline = widgets.Checkbox(value=False, description="Organoid label")
    crosshairs = widgets.Checkbox(value=False, description="Crosshairs")
    mesh_available = any(sample.get("mesh") is not None for sample in samples.values())
    mesh_control = widgets.Checkbox(value=show_mesh and mesh_available,
                                    disabled=not mesh_available, description="Mesh section")
    if show_mesh:
        outline.value = True
    output = widgets.Output()
    limit_cache = {}
    updating = False

    def redraw(_=None):
        if updating:
            return
        with output:
            output.clear_output(wait=True)
            if contrast.value[0] >= contrast.value[1]:
                print("Choose distinct lower and upper percentiles.")
                return
            sample = samples[sample_choice.value]
            limits = {}
            for name in ("bcat", "dapi"):
                if sample.get(name) is not None:
                    key = (sample_choice.value, name, contrast.value)
                    if key not in limit_cache:
                        limit_cache[key] = volume_display_limits(sample[name], contrast.value)
                    limits[f"{name}_limits"] = limit_cache[key]
            fig = plot_fluorescence_slices(
                **sample, **limits, channel=channel.value, gamma=gamma.value,
                index_zyx=tuple(s.value for s in sliders), spacing_zyx=spacing_zyx,
                show_labels=outline.value, show_crosshairs=crosshairs.value,
                show_mesh=mesh_control.value,
                title=sample_choice.value,
            )
            display(fig)
            plt.close(fig)

    def select_sample(_):
        nonlocal updating
        updating = True
        try:
            for slider, n in zip(sliders, samples[sample_choice.value]["bcat"].shape):
                slider.max = n - 1
                slider.value = n // 2
        finally:
            updating = False
        redraw()

    sample_choice.observe(select_sample, names="value")
    for control in [channel, *sliders, contrast, gamma, outline, crosshairs, mesh_control]:
        control.observe(redraw, names="value")
    panel = widgets.VBox([
        widgets.HBox([sample_choice, channel]), widgets.HBox(sliders),
        widgets.HBox([contrast, gamma]), widgets.HBox([outline, crosshairs, mesh_control]), output,
    ])
    redraw()
    return panel


def plot_surface_projection_layers(
    mesh, projection, *, title="Bcat surface projection", statistic="max",
    colorscale="Viridis", clip_percentiles=(1., 99.5), fig_size=(1500, 650),
):
    """Rotatable Plotly panels using the existing plot_organoid_mesh renderer.

    All depths share a color range for each statistic. The dropdown switches
    maximum, mean and observed-depth fraction while preserving camera state.
    Mesh faces touching unobserved vertices are shown in gray, not as zero signal.
    """
    from types import SimpleNamespace
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from organograph.plotting.meshes import plot_organoid_mesh

    if statistic not in ("max", "mean", "coverage"):
        raise ValueError("statistic must be max, mean or coverage")
    low, high = clip_percentiles
    if not 0 <= low < high <= 100:
        raise ValueError("clip_percentiles must satisfy 0 <= low < high <= 100")
    depths = np.asarray(projection["depths_um"])
    n = len(depths)
    if not n:
        raise ValueError("projection must contain at least one depth")
    ranges = {}
    for key in ("max", "mean"):
        values = np.asarray(projection[key])
        if values.shape != (n, len(mesh.v)):
            raise ValueError(f"{key} must have shape (number of depths, number of vertices)")
        finite = values[np.isfinite(values)]
        lo, hi = np.percentile(finite, clip_percentiles) if len(finite) else (0., 1.)
        ranges[key] = (float(lo), float(hi if hi > lo else lo + 1))
    ranges["coverage"] = (0., 1.)
    labels = {"max": "Maximum Bcat", "mean": "Mean Bcat", "coverage": "Observed depth fraction"}
    fig = make_subplots(rows=1, cols=n, specs=[[{"type": "scene"}] * n],
                         subplot_titles=[f"Outer 0–{d:g} µm" for d in depths], horizontal_spacing=0.01)
    field_traces = []
    for i, depth in enumerate(depths):
        valid = np.asarray(projection["sample_count"])[i] > 0
        faces_valid = valid[np.asarray(mesh.f)].all(axis=1)
        observed_mesh = SimpleNamespace(v=mesh.v, f=np.asarray(mesh.f)[faces_valid])
        lo, hi = ranges[statistic]
        values = np.where(valid, projection[statistic][i], lo)
        child = plot_organoid_mesh(observed_mesh, values, backend="plotly", center_at_zero=False,
                                   colorscale=colorscale, vmin=lo, vmax=hi)
        trace = child.data[0]
        trace.update(
            x=np.asarray(mesh.v[:, 0], dtype=np.float32),
            y=np.asarray(mesh.v[:, 1], dtype=np.float32),
            z=np.asarray(mesh.v[:, 2], dtype=np.float32),
            intensity=np.asarray(values, dtype=np.float32),
            coloraxis="coloraxis", showscale=False,
            customdata=np.column_stack([projection["valid_length_um"][i], projection["coverage"][i]]).astype(np.float32),
            lighting=dict(ambient=1., diffuse=0., specular=0., fresnel=0.),
        )
        field_traces.append(len(fig.data))
        fig.add_trace(trace, row=1, col=i + 1)
        if not faces_valid.all():
            missing = np.asarray(mesh.f)[~faces_valid]
            fig.add_trace(go.Mesh3d(x=np.asarray(mesh.v[:, 0], dtype=np.float32),
                                   y=np.asarray(mesh.v[:, 1], dtype=np.float32),
                                   z=np.asarray(mesh.v[:, 2], dtype=np.float32),
                                   i=missing[:, 0], j=missing[:, 1], k=missing[:, 2],
                                   color="lightgray", showscale=False,
                                   hovertemplate="No observed samples at one or more face vertices<extra></extra>",
                                   lighting=dict(ambient=1., diffuse=0., specular=0.)), row=1, col=i + 1)
        scene = child.layout.scene.to_plotly_json()
        scene["camera"]["eye"] = {key: value * 1.1 for key, value in scene["camera"]["eye"].items()}
        scene["uirevision"] = "keep-projection-camera"
        scene_name = "scene" if i == 0 else f"scene{i + 1}"
        fig.update_layout(**{scene_name: scene})

    def layout_for(key):
        lo, hi = ranges[key]
        return {"title.text": f"{title}<br><sup>{labels[key]} · shared scale across depths · provisional calibration</sup>",
                "coloraxis.cmin": lo, "coloraxis.cmax": hi,
                "coloraxis.colorscale": "Blues" if key == "coverage" else colorscale,
                "coloraxis.colorbar.title.text": "Fraction" if key == "coverage" else "Bcat intensity"}

    def hover_for(key):
        return (labels[key] + ": %{intensity:.3g}<br>Observed path: %{customdata[0]:.2f} µm"
                "<br>Depth coverage: %{customdata[1]:.0%}<extra></extra>")

    buttons = []
    for key in ("max", "mean", "coverage"):
        updates = {"intensity": [np.asarray(row, dtype=np.float32) for row in projection[key]],
                   "hovertemplate": [hover_for(key)] * n}
        buttons.append(dict(label=labels[key], method="update",
                            args=[updates, layout_for(key), field_traces]))
    for index in field_traces:
        fig.data[index].hovertemplate = hover_for(statistic)
    fig.update_layout(
        width=fig_size[0], height=fig_size[1], template="plotly_white",
        margin=dict(l=10, r=80, b=20, t=160), uirevision="keep-projection-camera",
        title=dict(x=0.015, y=0.96, xanchor="left", yanchor="top", font=dict(size=17)),
        coloraxis_colorbar=dict(len=0.9, y=0.5),
        updatemenus=[dict(buttons=buttons, active=("max", "mean", "coverage").index(statistic),
                          x=0., y=1.14, xanchor="left", yanchor="top")],
    )
    fig.update_layout(layout_for(statistic))
    return fig


def surface_display_limits(values, *, clip_percentiles=(1., 99.5)):
    """Finite-value display limits, shared by projection and binary viewers.

    Passing the full normal profiles reproduces the projection viewer's fixed
    contrast; passing the reduced field reproduces its selected-band auto mode.
    This function changes only display scaling, never numerical intensities.
    """
    if not 0 <= clip_percentiles[0] < clip_percentiles[1] <= 100:
        raise ValueError("clip_percentiles must satisfy 0 <= low < high <= 100")
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    lo, hi = np.percentile(finite, clip_percentiles) if len(finite) else (0., 1.)
    return float(lo), float(hi if hi > lo else lo + 1)


def surface_projection_band_widget(
    mesh, profiles, offsets_um, *, initial_band=(3., 5.),
    title="Bcat surface projection", step_um=0.25, statistic="mean",
    colorscale="Viridis", clip_percentiles=(1., 99.5), fig_size=(1000, 750),
):
    """Select an inward depth interval on a rotatable Plotly FigureWidget.

    Reuses cached normal profiles; changing controls never rereads the image or
    recomputes geometric sampling. Fixed contrast uses the same profile-derived
    limits for every band and both intensity statistics. Auto contrast rescales
    only the displayed field. Gray faces touch vertices with no observed samples.
    Requires a live notebook kernel, ipywidgets and (with Plotly 6) anywidget.
    """
    import ipywidgets as widgets
    import plotly.graph_objects as go
    from organograph.plotting.meshes import plot_organoid_mesh
    from organograph.projection.volume import reduce_surface_profiles

    profiles = np.asarray(profiles)
    offsets = np.asarray(offsets_um, dtype=float)
    faces = np.asarray(mesh.f)
    reduced = reduce_surface_profiles(profiles, offsets, min_depth_um=initial_band[0],
                                      max_depth_um=initial_band[1])
    if len(profiles) != len(mesh.v):
        raise ValueError("profiles must have one row per mesh vertex")
    if statistic not in ("max", "mean", "coverage"):
        raise ValueError("statistic must be max, mean or coverage")
    if not 0 <= clip_percentiles[0] < clip_percentiles[1] <= 100:
        raise ValueError("clip_percentiles must satisfy 0 <= low < high <= 100")
    if not np.isfinite(step_um) or not 0 < step_um <= initial_band[1] - initial_band[0]:
        raise ValueError("step_um must be positive and no larger than the initial band width")

    def limits(values):
        return surface_display_limits(values, clip_percentiles=clip_percentiles)

    fixed_limits = limits(profiles)
    slider_options = dict(step=step_um, continuous_update=False, readout_format=".2f",
                          style={"description_width": "105px"},
                          layout=widgets.Layout(width="440px"))
    minimum = widgets.FloatSlider(value=initial_band[0], min=float(offsets[0]),
                                  max=float(offsets[-1] - step_um),
                                  description="Min depth (µm)", **slider_options)
    maximum = widgets.FloatSlider(value=initial_band[1], min=float(offsets[0] + step_um),
                                  max=float(offsets[-1]),
                                  description="Max depth (µm)", **slider_options)
    labels = {"max": "Maximum Bcat", "mean": "Mean Bcat", "coverage": "Observed depth fraction"}
    choice = widgets.Dropdown(options=[(label, key) for key, label in labels.items()],
                              value=statistic, description="Field:",
                              layout=widgets.Layout(width="300px"))
    contrast = widgets.Checkbox(value=False, description="Auto contrast for selected band",
                                indent=False, layout=widgets.Layout(width="300px"))
    status = widgets.HTML()
    base = plot_organoid_mesh(mesh, reduced[statistic], backend="plotly", center_at_zero=False,
                              colorscale=colorscale, vmin=fixed_limits[0], vmax=fixed_limits[1],
                              fig_size=fig_size)
    coordinates = dict(x=np.asarray(mesh.v[:, 0], dtype=np.float32),
                       y=np.asarray(mesh.v[:, 1], dtype=np.float32),
                       z=np.asarray(mesh.v[:, 2], dtype=np.float32))
    lighting = dict(ambient=1., diffuse=0., specular=0., fresnel=0.)
    base.data[0].update(**coordinates, color=None, lighting=lighting,
                        intensity=np.nan_to_num(reduced[statistic], nan=fixed_limits[0]).astype(np.float32),
                        name="Projected Bcat", showscale=True)
    base.add_trace(go.Mesh3d(**coordinates, i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                            color="lightgray", lighting=lighting, showscale=False,
                            name="No observed samples", visible=False,
                            hovertemplate="No observed samples at one or more face vertices<extra></extra>"))
    base.update_layout(template="plotly_white", margin=dict(l=10, r=80, b=10, t=80),
                       title=dict(x=0.02, font=dict(size=17)),
                       uirevision="keep-band-camera", scene_uirevision="keep-band-camera")
    figure = go.FigureWidget(base)
    last_band = tuple(map(float, initial_band))
    adjusting = False

    def redraw(change=None):
        nonlocal reduced, last_band, adjusting
        if adjusting:
            return
        # Move the opposite endpoint when the sliders cross, keeping a valid band.
        adjusting = True
        try:
            if minimum.value >= maximum.value:
                if change is not None and change["owner"] is minimum:
                    maximum.value = min(float(offsets[-1]), minimum.value + step_um)
                else:
                    minimum.value = max(float(offsets[0]), maximum.value - step_um)
        finally:
            adjusting = False
        band = (minimum.value, maximum.value)
        if band != last_band:
            reduced = reduce_surface_profiles(profiles, offsets, min_depth_um=band[0],
                                              max_depth_um=band[1])
            last_band = band
        key = choice.value
        values = reduced[key]
        observed = reduced["sample_count"] > 0
        faces_valid = observed[faces].all(axis=1)
        lo, hi = ((0., 1.) if key == "coverage" else
                  limits(values) if contrast.value else fixed_limits)
        with figure.batch_update():
            for trace, selected in zip(figure.data, (faces_valid, ~faces_valid)):
                subset = faces[selected]
                trace.i, trace.j, trace.k = subset[:, 0], subset[:, 1], subset[:, 2]
                trace.visible = bool(len(subset))
            figure.data[0].update(
                intensity=np.where(observed, values, lo).astype(np.float32),
                cmin=lo, cmax=hi, colorscale="Blues" if key == "coverage" else colorscale,
                colorbar=dict(title="Fraction" if key == "coverage" else "Bcat intensity", len=0.9),
                customdata=np.column_stack([reduced["valid_length_um"], reduced["coverage"]]).astype(np.float32),
                hovertemplate=(labels[key] + ": %{intensity:.3g}<br>Observed path: %{customdata[0]:.2f} µm"
                               "<br>Band coverage: %{customdata[1]:.0%}<extra></extra>"),
            )
            figure.layout.title.text = f"{title}<br><sup>{labels[key]} · {band[0]:g}–{band[1]:g} µm inward</sup>"
        median_length = np.median(reduced["valid_length_um"])
        scale_note = ("Coverage scale: 0–1." if key == "coverage" else
                      "Color limits adjust with the selected band." if contrast.value else
                      "Color limits are fixed across bands and intensity statistics.")
        status.value = (f"<b>{band[0]:g}–{band[1]:g} µm</b> inward from the mesh · "
                        f"{observed.mean():.1%} of vertices observed · "
                        f"median observed path {median_length:.2f} / {band[1] - band[0]:g} µm."
                        f"<br>{scale_note} Gray faces contain missing samples.")

    for control in (minimum, maximum, choice, contrast):
        control.observe(redraw, names="value")
    redraw()
    return widgets.VBox([
        widgets.HBox([minimum, maximum], layout=widgets.Layout(flex_flow="row wrap")),
        widgets.HBox([choice, contrast], layout=widgets.Layout(flex_flow="row wrap")),
        status, figure,
    ])


def plot_surface_atlas_comparison(
    atlas, fields, labels, *, title="Surface projection comparison", cmap="viridis",
    clip_percentiles=(1., 99.5), color_limits=None, colorbar_label="Bcat intensity",
    show_chart_ids=True, figsize=(16, 9),
):
    """Plot vertex fields on the SAME cut atlas with one shared color scale.

    Missing faces are gray. Triangles interpolate the supplied vertex values;
    there is no smoothing or filling of missing data. Chart IDs and boundaries
    identify matching cut patches. Atlas coordinates are not physical lengths.
    """
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    if len(fields) != len(labels) or not len(fields):
        raise ValueError("Supply one label per field")
    if not 0 <= clip_percentiles[0] < clip_percentiles[1] <= 100:
        raise ValueError("clip_percentiles must satisfy 0 <= low < high <= 100")
    uv, faces = np.asarray(atlas["uv"]), np.asarray(atlas["faces"])
    vertex_ids = np.asarray(atlas["vertex_ids"])
    values = [np.asarray(field)[vertex_ids] for field in fields]
    if color_limits is None:
        # Determine contrast before seam duplication so chart boundaries do not
        # receive additional weight in the intensity histogram.
        finite = np.concatenate([np.asarray(field)[np.isfinite(field)] for field in fields])
        lo, hi = np.percentile(finite, clip_percentiles) if len(finite) else (0., 1.)
        color_limits = (lo, hi if hi > lo else lo + 1)
    norm = Normalize(*color_limits)
    fig, axes = plt.subplots(1, len(fields), figsize=figsize, squeeze=False, layout="constrained")
    for ax, field, label in zip(axes[0], values, labels):
        missing = ~np.isfinite(field[faces]).all(axis=1)
        ax.add_collection(PolyCollection(uv[faces[missing]], facecolors="lightgray", edgecolors="none"))
        if (~missing).any():
            triangulation = mtri.Triangulation(uv[:, 0], uv[:, 1], faces, mask=missing)
            ax.tripcolor(triangulation, np.nan_to_num(field, nan=0.), shading="gouraud", cmap=cmap, norm=norm,
                         rasterized=True)
        ax.add_collection(LineCollection(uv[atlas["boundary_edges"]], colors="0.25", linewidths=0.35))
        if show_chart_ids:
            centers = uv[faces].mean(axis=1)
            face_charts = atlas["chart_ids"][faces[:, 0]]
            for chart in np.unique(face_charts):
                candidates = centers[face_charts == chart]
                center = candidates[np.argmin(np.sum((candidates - candidates.mean(axis=0)) ** 2, axis=1))]
                ax.text(*center, str(chart + 1), ha="center", va="center", fontsize=8,
                         bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1))
        ax.set(xlim=(uv[:, 0].min() - .02, uv[:, 0].max() + .02),
               ylim=(uv[:, 1].min() - .02, uv[:, 1].max() + .02), aspect="equal", title=label)
        ax.axis("off")
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes[0].tolist(), shrink=.8,
                 label=colorbar_label, extend="both")
    fig.suptitle(title + "\nSame atlas and color scale · gray = missing samples · numbered patches meet at seams",
                  fontsize=13)
    return fig


def binarize_surface_patch(atlas, fields, *, patch_id):
    """Threshold each field at its own median on one numbered atlas patch.

    Medians count finite, unique SOURCE vertices in this patch, once each.
    Intensities strictly above the median become 1; ties and lower values
    become 0. Missing samples remain NaN. Neither input field is changed.
    Patch IDs start at 1, matching plot_surface_atlas_comparison labels.
    """
    if len(fields) != 2:
        raise ValueError("Supply exactly two fields to overlay")
    faces = np.asarray(atlas["faces"])
    chart_ids = np.asarray(atlas["chart_ids"])
    selected = chart_ids[faces[:, 0]] + 1 == patch_id
    if not selected.any():
        raise ValueError(f"Unknown patch ID: {patch_id}")
    faces = faces[selected]
    source_faces = np.asarray(atlas["vertex_ids"])[faces]
    source_ids, local_faces = np.unique(source_faces, return_inverse=True)
    local_faces = local_faces.reshape(faces.shape)
    binary = np.full((2, len(source_ids)), np.nan)
    medians = np.full(2, np.nan)
    for i, field in enumerate(fields):
        field = np.asarray(field)
        if field.ndim != 1:
            raise ValueError("Each field must be a one-dimensional array of vertex intensities")
        values = field[source_ids]
        valid = np.isfinite(values)
        if valid.any():
            medians[i] = np.median(values[valid])
            binary[i, valid] = values[valid] > medians[i]
    common = np.isfinite(binary).all(axis=0)
    categories = np.full(len(source_ids), 4, dtype=np.uint8)
    categories[common] = (binary[0, common] + 2 * binary[1, common]).astype(np.uint8)
    agreement = np.mean(binary[0, common] == binary[1, common]) if common.any() else np.nan
    return dict(patch_id=int(patch_id), faces=faces, local_faces=local_faces,
                source_vertex_ids=source_ids, binary=binary, medians=medians,
                categories=categories, common_vertices=int(common.sum()),
                agreement_fraction=float(agreement))


def plot_binary_patch_overlay(
    atlas, fields, *, patch_id=1, title="Bcat binary projection overlay",
    labels=("Normal", "Voxel"), figsize=(9, 8),
):
    """Overlay two median-thresholded fields on their shared 2D patch.

    Render flat categories in the region around each vertex (triangle corners
    split at edge midpoints and the centroid), avoiding interpolated colors or
    fractional binary values. Gray means missing in either projection. Agreement
    is computed on jointly observed unique vertices, not distorted UV area.
    Returns the figure and the exact binary masks/medians used for the display.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    if len(labels) != 2:
        raise ValueError("Supply one label for each of the two fields")
    result = binarize_surface_patch(atlas, fields, patch_id=patch_id)
    triangles = np.asarray(atlas["uv"])[result["faces"]]
    centers = triangles.mean(axis=1)
    polygons = np.concatenate([
        np.stack([triangles[:, i], (triangles[:, i] + triangles[:, (i + 1) % 3]) / 2,
                  centers, (triangles[:, i] + triangles[:, (i + 2) % 3]) / 2], axis=1)
        for i in range(3)
    ])
    category = np.concatenate([result["categories"][result["local_faces"][:, i]] for i in range(3)])
    colors = np.array(["#ffffff", "#00a6d6", "#cc3399", "#171717", "#bdbdbd"])
    legend = ["Both 0", f"{labels[0]} only = 1", f"{labels[1]} only = 1", "Both 1", "Missing"]
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.add_collection(PolyCollection(polygons, facecolors=colors[category], edgecolors="none",
                                     antialiaseds=False, rasterized=True))
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    margin = .03 * max(high - low)
    ax.set(xlim=(low[0] - margin, high[0] + margin), ylim=(low[1] - margin, high[1] + margin), aspect="equal")
    ax.axis("off")
    median_note = " · ".join(f"{label} median {median:.2f}" for label, median in zip(labels, result["medians"]))
    ax.set_title(f"{title} · patch {patch_id}\n{median_note}", fontsize=12)
    ax.legend(handles=[Patch(facecolor=color, edgecolor="0.5", label=label) for color, label in zip(colors, legend)],
               loc="upper center", bbox_to_anchor=(.5, -.01), ncol=3, frameon=False)
    return fig, result


def binary_patch_overlay_widget(
    atlas, projections, *, initial_patch=1, statistic="mean", title="Bcat binary overlay",
    labels=("Normal", "Voxel"),
):
    """Select a patch and mean/maximum field for a discrete binary overlay.

    The image is stored in widget state, so the initial selection remains visible
    when saved. Changing controls requires a live kernel. Projection arrays and
    atlas coordinates are reused; the TIFF is not reread or reprojected.
    """
    from io import BytesIO
    import ipywidgets as widgets
    import matplotlib.pyplot as plt

    if len(projections) != 2:
        raise ValueError("Supply exactly two projection dictionaries")
    patch_ids = np.unique(np.asarray(atlas["chart_ids"])) + 1
    patch = widgets.Dropdown(options=[(f"Patch {p}", int(p)) for p in patch_ids],
                             value=initial_patch, description="Patch:")
    field = widgets.Dropdown(options=[("Mean", "mean"), ("Maximum", "max")],
                             value=statistic, description="Projection:")
    status = widgets.HTML()
    picture = widgets.Image(format="png", layout=widgets.Layout(width="100%", max_width="1000px"))

    def redraw(change=None):
        fig, result = plot_binary_patch_overlay(
            atlas, [p[field.value] for p in projections], patch_id=patch.value,
            title=f"{title} · {field.label.lower()}", labels=labels,
        )
        try:
            buffer = BytesIO()
            fig.savefig(buffer, format="png", dpi=140)
            picture.value = buffer.getvalue()
        finally:
            plt.close(fig)
        agreement = result["agreement_fraction"]
        text = f"{agreement:.1%}" if np.isfinite(agreement) else "unavailable"
        status.value = (f"<b>Binary agreement: {text}</b> on {result['common_vertices']:,} jointly observed "
                        f"vertices / {len(result['source_vertex_ids']):,} in this patch. "
                        "Each projection uses its own patch median; values equal to the median are 0.")

    for control in (patch, field):
        control.observe(redraw, names="value")
    redraw()
    return widgets.VBox([widgets.HBox([patch, field]), status, picture])


def plot_signal_started_voxel_mean(
    mesh, projection, *, title="Bcat mean voxel projection", color_limits=None,
    clip_percentiles=(1., 99.5), fig_size=(1050, 780),
):
    """Rotatable voxel mean with diagnostic start-depth/count views."""
    return _plot_signal_started_mean(
        mesh, projection, sampling="voxel", title=title, color_limits=color_limits,
        clip_percentiles=clip_percentiles, fig_size=fig_size,
    )


def plot_signal_started_normal_mean(
    mesh, projection, *, title="Bcat mean normal projection", color_limits=None,
    clip_percentiles=(1., 99.5), fig_size=(1050, 780),
):
    """Rotatable normal mean with start-depth and observed-length coverage views.

    Gray faces touch vertices with no finite mean. Coverage is the observed
    integration length / requested length, not a biological confidence score.
    """
    return _plot_signal_started_mean(
        mesh, projection, sampling="normal", title=title, color_limits=color_limits,
        clip_percentiles=clip_percentiles, fig_size=fig_size,
    )


def _plot_signal_started_mean(
    mesh, projection, *, sampling, title, color_limits, clip_percentiles, fig_size,
):
    """Rotatable mean field with diagnostic start-depth/count views.

    Reuses plot_organoid_mesh. Mean is the only intensity aggregation offered;
    diagnostic dropdown states retain the camera and expose delayed starts.
    Gray faces touch vertices with no supported signal in the search range.
    """
    from types import SimpleNamespace
    import plotly.graph_objects as go
    from organograph.plotting.meshes import plot_organoid_mesh

    values = np.asarray(projection["mean"])
    valid = np.isfinite(values)
    faces = np.asarray(mesh.f)
    face_valid = valid[faces].all(axis=1)
    if color_limits is None:
        lo, hi = np.percentile(values[valid], clip_percentiles) if valid.any() else (0., 1.)
        color_limits = (lo, hi if hi > lo else lo + 1)
    lo, hi = color_limits
    child_mesh = SimpleNamespace(v=mesh.v, f=faces[face_valid])
    fig = plot_organoid_mesh(child_mesh, np.where(valid, values, lo), backend="plotly",
                             center_at_zero=False, colorscale="Viridis", vmin=lo, vmax=hi,
                             fig_size=fig_size)
    coordinates = dict(x=np.asarray(mesh.v[:, 0], dtype=np.float32),
                       y=np.asarray(mesh.v[:, 1], dtype=np.float32),
                       z=np.asarray(mesh.v[:, 2], dtype=np.float32))
    normal = sampling == "normal"
    count_key = "sample_count" if normal else "voxel_count"
    custom_fields = [values, projection["start_depth_um"], projection["end_depth_um"],
                     projection[count_key]]
    if normal:
        fallback = np.asarray(projection.get("fallback_used", np.zeros(len(values), dtype=bool)))
        custom_fields.extend([projection["valid_length_um"], projection["coverage"], fallback])
    custom = np.column_stack(custom_fields).astype(np.float32)
    custom[~np.isfinite(custom)] = np.nan
    lighting = dict(ambient=1., diffuse=0., specular=0., fresnel=0.)
    hover = ("Mean Bcat: %{customdata[0]:.1f}<br>Start: %{customdata[1]:.2f} µm"
             "<br>Requested end: %{customdata[2]:.2f} µm")
    hover += ("<br>Profile samples: %{customdata[3]:.0f}"
              "<br>Observed length: %{customdata[4]:.2f} µm<br>Coverage: %{customdata[5]:.0%}"
              "<br>Shallow fallback (1=yes): %{customdata[6]:.0f}"
              if normal else "<br>Contributing voxels: %{customdata[3]:.0f}")
    hover += "<extra></extra>"
    fig.data[0].update(**coordinates, intensity=values.astype(np.float32), customdata=custom,
                        visible=bool(face_valid.any()), lighting=lighting, hovertemplate=hover)
    missing = faces[~face_valid]
    if len(missing):
        fig.add_trace(go.Mesh3d(**coordinates, i=missing[:, 0], j=missing[:, 1], k=missing[:, 2],
                                color="lightgray", lighting=lighting, showscale=False,
                                hovertemplate="Face touches a vertex without a supported mean projection<extra></extra>"))
    start_min = float(projection["min_start_depth_um" if normal else "requested_start_depth_um"])
    start_max = float(projection["max_start_depth_um"])
    extent = float(projection["integration_depth_um" if normal else "inward_extent_um"])
    fields = [
        ("Mean Bcat", values, lo, hi, "Viridis", "Mean Bcat"),
        ("Selected start depth" if normal else "Detected start depth", np.where(valid, projection["start_depth_um"], np.nan),
         start_min, start_max if start_max > start_min else start_min + 1, "Plasma", "Start depth (µm)"),
    ]
    if normal:
        fields.append(("Observed integration coverage", np.where(valid, projection["coverage"], np.nan),
                       0., 1., "Blues", "Observed / requested length"))
        fields.append(("Shallow fallback", np.where(valid, fallback.astype(float), np.nan),
                       0., 1., "Greys", "Fallback (1=yes)"))
    else:
        fields.append(("Contributing voxel count", np.where(valid, projection[count_key], np.nan),
                       0., max(1., float(np.max(projection[count_key]))), "Blues", "Voxel count"))
    buttons = []
    band_note = f"{extent:g} µm mean band" if normal else f"{extent:g} µm after first supported signal"
    for label, field, low, high, colorscale, colorbar in fields:
        buttons.append(dict(label=label, method="update", args=[
            dict(intensity=[np.asarray(field, dtype=np.float32)], cmin=[low], cmax=[high],
                 colorscale=[colorscale], colorbar=[dict(title=colorbar)]),
            {"title.text": f"{title}<br><sup>{label} · {band_note}</sup>"},
            [0],
        ]))
    fig.data[0].colorbar = dict(title="Mean Bcat")
    fig.update_layout(
        template="plotly_white", margin=dict(l=10, r=80, b=15, t=135),
        title=dict(text=f"{title}<br><sup>Mean Bcat · {band_note}</sup>",
                   x=.02, y=.97, font=dict(size=17)),
        updatemenus=[dict(buttons=buttons, x=0., y=1.09, xanchor="left", yanchor="top")],
        uirevision=f"keep-signal-{sampling}-camera", scene_uirevision=f"keep-signal-{sampling}-camera",
    )
    fig.layout.scene.camera.eye = {key: value * 1.1 for key, value in fig.layout.scene.camera.eye.to_plotly_json().items()}
    return fig
