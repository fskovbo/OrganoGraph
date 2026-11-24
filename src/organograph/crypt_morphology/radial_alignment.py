"""Azimuthal alignment of radial body and opening fields in a common basis."""
import numpy as np
from scipy.optimize import minimize_scalar
from .radial_representation import _field_grid, fourier_matrix


def field_features(rep):
    """Uniform cap-area samples; basis coefficient norms are not used."""
    _, phi, matrix = _field_grid(rep.degree, 20, 128)
    body = (matrix @ rep.coefficients).reshape(20, 128)
    opening = fourier_matrix(phi, (len(rep.opening_coefficients)-1)//2) @ rep.opening_coefficients
    return dict(body_fft=np.fft.fft(body, axis=1)/128,
        opening_fft=np.fft.fft(opening)/128,
        body_norm=float(np.mean(body**2)), opening_norm=float(np.mean(opening**2)),
        body_mean=float(body.mean()), scale=rep.frame.scale)


def field_distance(a, b):
    """One phase for BOTH fields, with fixed equal weights in log-field units.

    Joint RMS is sqrt(body RMS squared + opening RMS squared). This is an
    explicit diagnostic metric, not a calibrated biological distance. Pairwise
    phase optimization is an optimistic comparison, not a deployable alignment.
    """
    body_cross = np.mean(np.conj(a['body_fft'])*b['body_fft'], axis=0)
    opening_cross = np.conj(a['opening_fft'])*b['opening_fft']
    cross = body_cross+opening_cross
    n = len(cross)
    frequencies = np.fft.fftfreq(n)*n
    best = np.argmax(np.fft.ifft(cross).real)*2*np.pi/n
    step = 2*np.pi/n
    objective = lambda angle: -float(np.real(cross @ np.exp(1j*frequencies*angle)))
    phase = float(minimize_scalar(objective, bounds=(best-step, best+step), method='bounded').x)
    rotation = np.exp(1j*frequencies*phase)
    body2 = max(0., a['body_norm']+b['body_norm']-2*np.real(body_cross @ rotation))
    opening2 = max(0., a['opening_norm']+b['opening_norm']-2*np.real(opening_cross @ rotation))
    log_size = float(np.log(b['scale']/a['scale']))
    physical2 = max(0., body2+2*log_size*(b['body_mean']-a['body_mean'])+log_size**2)
    unaligned = max(0., a['body_norm']+b['body_norm']+a['opening_norm']+b['opening_norm']-2*cross.real.sum())
    return dict(phase_radians=phase, body_log_field_rms=float(np.sqrt(body2)),
        opening_log_field_rms=float(np.sqrt(opening2)), joint_log_field_rms=float(np.sqrt(body2+opening2)),
        physical_body_log_field_rms=float(np.sqrt(physical2)),
        physical_joint_log_field_rms=float(np.sqrt(physical2+opening2)),
        unaligned_joint_log_field_rms=float(np.sqrt(unaligned)), log_size_change=log_size)


