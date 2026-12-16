"""Area-weighted common-domain comparisons for the dense apical mesh."""
from types import SimpleNamespace
import numpy as np

from . import adaptive, boundary_quality as quality
from .contrast import equalize_surface_contrast


def limits(surface, values, *, spacing=3.):
    """Estimate P10/P90 on overlapping intrinsic 8 µm patches, then interpolate."""
    balls, spread = adaptive._neighborhoods(surface, adaptive.AdaptiveParameters(site_spacing_um=spacing))
    bounds = np.full((2, *values.shape), np.nan, np.float32)
    for start in range(0, values.shape[1], 6):
        x = values[:, start:start+6]
        sites = np.full((2, balls.shape[0], x.shape[1]), np.nan, np.float32)
        for i in range(len(balls.indptr)-1):
            sl = slice(*balls.indptr[i:i+2])
            a = x[balls.indices[sl]]
            w = balls.data[sl, None]
            order = a.argsort(axis=0)
            samples = np.take_along_axis(a, order, axis=0)
            cdf = np.take_along_axis(w*np.isfinite(a), order, axis=0).cumsum(axis=0)
            for k, q in enumerate((.1, .9)):
                j = (cdf >= q*cdf[-1]).argmax(axis=0)
                sites[k, i] = np.where(cdf[-1] >= .5*w.sum(), samples[j, np.arange(len(j))], np.nan)
        for k, data in enumerate(sites):
            mass = spread @ np.isfinite(data).astype(float)
            y = spread @ np.nan_to_num(data)
            bounds[k, :, start:start+x.shape[1]] = np.where(mass > 0, y/mass.clip(1.e-9), np.nan)
    return bounds


def probes(surface):
    # The reference angular probes check five hops on the original mesh.
    # Each edge is now two hops, so expand the adjacency for this test only.
    graph = surface.graph.astype(bool)
    graph.setdiag(True)
    return quality.angular_probes(SimpleNamespace(v=surface.v, graph=graph@graph), surface.n)


def evaluate(surface, fields, target, *, probe_bank=None):
    """All stages share the same sampling sites, probe locations and valid mask."""
    matrix = np.column_stack(list(fields.values()))
    common = np.isfinite(matrix).all(axis=1)
    low, high = limits(surface, matrix)
    common &= np.isfinite(low+high).all(axis=1)
    bank = probes(surface) if probe_bank is None else probe_bank
    metrics, equalized, relative = {}, {}, {}
    for j, (key, values) in enumerate(fields.items()):
        valid = np.where(common, values, np.nan)
        report, _ = quality.measure(surface, bank, valid, low[:, j], high[:, j], target*.25)
        metrics[key] = dict(report, common_pct=100*np.average(common, weights=surface.area),
                            measured_pct=100*np.average(np.isfinite(values), weights=surface.area))
        equalized[key] = equalize_surface_contrast(
            values, dict(local_low=low[:, j], local_high=high[:, j]), target_contrast=target
        )['equalized'].astype(np.float32)
        relative[key] = ((values-low[:, j])/np.maximum(high[:, j]-low[:, j], .25*target)).astype(np.float32)
    return metrics, equalized, relative

