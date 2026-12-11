"""Continuous local contrast equalization with an unchanged background baseline."""

import numpy as np


def surface_contrast_reference(statistics, *, percentile=75.):
    """Area-weighted reference for high-minus-background across supplied organs.

    `statistics` is an iterable of local_surface_statistics results. Missing and
    flat neighborhoods do not define a contrast reference. The reference is
    an intensity DIFFERENCE, not a signal/background ratio or a probability.
    """
    if not np.isfinite(percentile) or not 0 <= percentile <= 100:
        raise ValueError("percentile must be finite and in [0, 100]")
    contrasts, weights = [], []
    for stats in statistics:
        low, high, area = (np.asarray(stats[key], dtype=float)
                           for key in ('local_low', 'local_high', 'vertex_area_um2'))
        if low.ndim != 1 or high.shape != low.shape or area.shape != low.shape:
            raise ValueError("local percentiles and areas must have matching per-vertex shapes")
        span = high - low
        valid = (np.isfinite(low) & np.isfinite(high) & np.isfinite(area) & (area > 0)
                 & (span > 32 * np.finfo(float).eps * np.maximum(np.abs(low), np.abs(high))))
        contrasts.append(span[valid])
        weights.append(area[valid])
    if not contrasts or not sum(len(x) for x in contrasts):
        raise ValueError("no supported positive local contrast is available for a reference")
    values, area = np.concatenate(contrasts), np.concatenate(weights)
    order = np.argsort(values, kind='stable')
    values, area = values[order], area[order]
    cumulative = (np.cumsum(area) - .5 * area) / area.sum()
    return float(np.interp(percentile / 100., cumulative, values))


def equalize_surface_contrast(values, statistics, *, target_contrast,
                              strength=1., gain_limits=(.25, 4.)):
    """Gain on the continuous signal above background, preserving weak samples.

    At each vertex B=local_low, H=local_high and D=H-B. For supported nonflat
    neighborhoods, full gain is clip(target_contrast/D, gain_limits). Blend it
    with unity by `strength`, then apply

        equalized = I + (gain - 1) * max(I - B, 0).

    The estimated baseline B and every measurement I <= B are unchanged.
    Samples above B remain continuous; intensities are neither thresholded to
    classes nor clipped. Gain <1 attenuates contrast; gain >1 amplifies it.
    Noise above the estimated background can also be amplified. Gain bounds
    limit that effect and make equalization approximate in weak regions.

    Missing source samples remain NaN. Missing/flat local estimates use unity
    gain and retain the original measured value, with correction_eligible=False.
    Retain the original intensity for absolute fluorescence comparisons; this
    transform is intended for comparing/fitting local membrane contrast.
    """
    values = np.asarray(values, dtype=float)
    background, high = (np.asarray(statistics[key], dtype=float)
                         for key in ('local_low', 'local_high'))
    if values.ndim != 1 or background.shape != values.shape or high.shape != values.shape:
        raise ValueError("values and local percentiles must have matching per-vertex shapes")
    if any(np.isinf(x).any() or np.any(x < 0) for x in (values, background, high)):
        raise ValueError("intensities and local percentiles must be nonnegative and finite or NaN")
    if not np.isfinite(target_contrast) or target_contrast <= 0:
        raise ValueError("target_contrast must be positive and finite")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    limits = np.asarray(gain_limits, dtype=float)
    if limits.shape != (2,) or not np.isfinite(limits).all() or not 0 < limits[0] <= 1 <= limits[1]:
        raise ValueError("gain_limits must satisfy 0 < minimum <= 1 <= maximum")
    observed = np.isfinite(values)
    supported = observed & np.isfinite(background) & np.isfinite(high)
    if np.any(supported & (high < background)):
        raise ValueError("local high must not be less than local background")
    span = high - background
    eligible = supported & (span > 32 * np.finfo(float).eps * np.maximum(background, high))
    gain = np.where(observed, 1., np.nan)
    desired = np.full(values.shape, np.nan)
    desired[eligible] = float(target_contrast) / span[eligible]
    gain[eligible] = 1. + float(strength) * (np.clip(desired[eligible], *limits) - 1.)
    equalized = values.copy()
    above = eligible & (values > background)
    equalized[above] += (gain[above] - 1.) * (values[above] - background[above])
    limited = eligible & (strength > 0) & ((desired < limits[0]) | (desired > limits[1]))
    return dict(equalized=equalized, background=background.copy(), signal_reference=high.copy(),
                local_contrast=span, gain=gain, correction_eligible=eligible, gain_limited=limited,
                original_excess=values - background, equalized_excess=equalized - background,
                predicted_reference_contrast=gain * span, target_contrast=float(target_contrast),
                strength=float(strength), gain_limits=limits)
