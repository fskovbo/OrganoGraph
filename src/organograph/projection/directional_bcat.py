"""Estimate directional blur and correct measured Bcat on a fixed surface.

The direction model uses transverse half-height widths of supported ridges.
Nuclei, polygons and cell aspect ratios are not inputs.
"""
from dataclasses import dataclass

import numpy as np
from .lateral import unit, dot
from .membrane_tracking import _basis


def ramp(x, low, high):
    return np.clip((x-low)/(high-low), 0., 1.)


def lift(x, edges):
    """Piecewise-linear interpolation, preserving the original vertex prefix."""
    for e in edges:
        x = np.concatenate((x, .5*(x[e[:,0]]+x[e[:,1]])))
    return x


def widths(y, step=.25):
    """Two-sided FWHM using the weaker prominence above either local valley.

    Rows are ordered from left to right with the nominal peak in the middle.
    A profile with insufficient prominence has no usable width.
    """
    k = y.shape[1]//2
    sides = np.stack((y[:, k::-1], y[:, k:]), axis=1)
    peak = y[:, k]
    contrast = peak-np.max(np.min(sides[:,:,2:], axis=2), axis=1)
    half = peak-.5*contrast
    below = sides <= half[:,None,None]
    index = np.maximum(1, below.argmax(axis=2))
    down = np.take_along_axis(sides,index[:,:,None],axis=2)[:,:,0]
    up = np.take_along_axis(sides,(index-1)[:,:,None],axis=2)[:,:,0]
    crossing = index-1+np.clip((up-half[:,None])/(up-down).clip(1.e-6),0.,1.)
    good = below.any(axis=2).all(axis=1)&(contrast>.07)
    return np.where(good,step*crossing.sum(axis=1),np.nan), contrast


def probes(profiles, images, ids, scale=1.):
    """Estimate the local line orientation, width and signs of short interruptions.

    Images contain the complete mean and its two depth halves on one fixed
    contrast scale. Restrict angular probes to the same connected sheet.
    """
    v = profiles.normals[ids]
    u,w = _basis(v).transpose(1,0,2)
    angles = np.arange(8)*np.pi/8
    directions = u[:,None]*np.cos(angles)[:,None]+w[:,None]*np.sin(angles)[:,None]
    rings = profiles.sample(ids,directions,scale*np.array([.50,.85,1.20]),images[:,:1])[...,0]
    opposed = np.minimum(rings[:,:,0],rings[:,:,1])
    arms = .6*opposed[:,:,:2].mean(2)+.4*opposed[:,:,2]
    flank = np.roll(rings[:,:,:,1:].mean(3).max(2),4,axis=1)
    votes = np.nan_to_num((arms-flank).clip(0,1.4),nan=0.)**2
    c,s = (votes @ np.stack((np.cos(2*angles),np.sin(2*angles)),1)).T
    phi = .5*np.arctan2(s,c)
    coherence = np.hypot(c,s)/votes.sum(1).clip(.01)
    tangent = u*np.cos(phi[:,None])+w*np.sin(phi[:,None])
    axis = np.cross(v,tangent)
    offsets = .25*scale*np.arange(1,9)
    transverse = profiles.sample(ids,axis[:,None],offsets,images)[:,0]
    y = np.concatenate((transverse[:,0,::-1],images[ids,None],transverse[:,1]),axis=1)
    width,prominence = widths(y,.25*scale)
    side = profiles.sample(ids,tangent[:,None],scale*np.array([.35,.60,.90,1.20]),images)[:,0]
    a = side[:,:,:3].mean(2).min(1)
    outer = side[:,:,2:].mean(2).min(1)
    base = transverse[:,:,3:6].mean(2).max(1)
    arm_rise = np.minimum(a,outer+.14)-base
    good = np.isfinite(y).all((1,2))&np.isfinite(side).all((1,2,3))
    support = (ramp(coherence,.30,.78)*ramp(arm_rise[:,0],.025,.32)
               *ramp(a[:,0],.24,.58)*ramp(votes.max(1),.01,.10))
    persistence = ramp(arm_rise[:,1:].min(1),-.04,.24)
    center = images[ids]
    top = center[:,0]>=np.maximum(y[:,7,0],y[:,9,0])
    peak = (good & top & (center[:,0]>.43) & (prominence[:,0]>.20)
            & (support>.22) & (width[:,0]>.35*scale) & (width[:,0]<3.*scale))
    gap = (good & (support>.30) & (center[:,0]<.46) & (a[:,0]>.49)
           & (a[:,0]-center[:,0]>.12))
    # A true gap in all depths, a crossing and a missing sample must be protected.
    rise = center-base
    confirmed = (ramp(rise[:,1:].max(1),.08,.32)*ramp(rise[:,1:].min(1),-.10,.06)
                 *ramp(center[:,1:].max(1),.20,.50)*persistence)
    valley = np.maximum(0.,np.minimum(a[:,0],outer[:,0]+.12)-center[:,0])
    fill = np.minimum(.35,valley)*support*confirmed*ramp(valley,.06,.22)
    valid = good & np.isfinite(support+persistence)
    return dict(axis=axis, support=np.where(valid,support,0.), persist=np.where(valid,persistence,0.),
                width=width, peak=peak, gap=gap, flank=base[:,0], arm=a[:,0], rise=rise,
                fill=np.where(valid,fill,0.), valid=valid, cross=y[:,:,0])


def scan(profiles, images, scale=1., batch=24576):
    output = {}
    for first in range(0,len(images),batch):
        ids = np.arange(first,min(first+batch,len(images)))
        for key,x in probes(profiles,images,ids,scale).items():
            if key not in output:
                dtype = bool if x.dtype==bool else np.float32
                output[key] = np.empty((len(images),*x.shape[1:]), dtype)
            output[key][ids] = x
    return output


def _fit(theta, widths, weights):
    """Robust log-width model with a 180°-periodic orientation term."""
    X = np.column_stack((np.ones(len(theta)), np.cos(2*theta), np.sin(2*theta)))
    y = np.log(widths)
    penalty = np.diag([1.e-8, .035, .035])*weights.sum()
    w = weights
    for _ in range(3):
        design = X.T*w
        info = design@X
        coeff = np.linalg.solve(info+penalty,design@y)
        err = y-X@coeff
        w = weights*np.minimum(1.,.18/np.abs(err[:,0]).clip(.01))
    # Coverage vanishes for a single preferred line orientation.
    spread = info[1:,1:]-np.outer(info[1:,0],info[0,1:])/info[0,0]
    coverage = np.linalg.eigvalsh(spread)[0]/info[0,0]
    return coeff, coverage, np.average(abs(err[:,0]), weights=w)


def regions(surface, original_normals, xyz, normals, edges, data, radius, exclude=None):
    """Fit overlapping geodesic neighborhoods without mixing disconnected folds.

    Project each line's transverse axis into a common tangent frame by the
    shortest rotation of the normals. Fit two additional direction models
    to test persistence across the two halves of the selected band.
    """
    from .adaptive import AdaptiveParameters, _neighborhoods
    spacing = radius*.36
    balls, spread = _neighborhoods(surface,AdaptiveParameters(radius_um=radius,site_spacing_um=spacing))
    _, sites = np.unique(np.floor(surface.v/spacing),axis=0,return_index=True)
    # Associate refined vertices with an ancestor on the same triangle.
    owner = np.arange(len(surface.v),dtype=np.int32)
    for e in edges:
        left,right = owner[e].T
        x = xyz[len(owner):len(owner)+len(e)]
        use = dot(surface.v[right]-surface.v[left],x-.5*(surface.v[right]+surface.v[left]))>0
        owner = np.r_[owner,np.where(use,right,left)]
    take = data['peak']&np.isfinite(data['width']).all(1)&(data['width'].min(1)>.25)
    if exclude is not None:
        take &= ~exclude
    loc = np.flatnonzero(take)
    matrix = balls[:,owner[loc]].tocsr()
    axes = _basis(original_normals[sites].astype(float))
    tensors = np.zeros((len(sites),3,3))
    stats = np.zeros((len(sites),6))
    for j,k in enumerate(sites):
        sl = slice(matrix.indptr[j],matrix.indptr[j+1])
        ids = loc[matrix.indices[sl]]
        normal = original_normals[k]
        align = normals[ids]@normal
        wt = (matrix.data[sl]*data['support'][ids]*(.25+.75*data['persist'][ids])
              *ramp(align,.2,.7))
        if (wt>0).sum()<10:
            continue
        u,w = axes[j]
        d = data['axis'][ids]
        d = d-((d@normal)/(1+align).clip(.1))[:,None]*(normals[ids]+normal)
        theta = np.arctan2(d@w,d@u)
        coef, coverage, error = _fit(theta,data['width'][ids],wt)
        length = np.linalg.norm(coef[1:],axis=0)
        agree = (coef[1:,1]@coef[1:,2])/max(.001,length[1]*length[2])
        eff = wt.sum()**2/(wt@wt)
        confidence = (ramp(coverage,.05,.22)*ramp(eff,12,48)*ramp(agree,.1,.8)
                      *ramp(length[0],.035,.13)*ramp(.30-error,0.,.15))
        tensors[j] = (coef[1,0]*(np.outer(u,u)-np.outer(w,w))
                      +coef[2,0]*(np.outer(u,w)+np.outer(w,u)))
        stats[j] = coef[0,0],confidence,agree,coverage,error,eff
    good = stats[:,5]>0
    mass = (spread@good.astype(float)).clip(1.e-7)
    average = (spread@stats)/mass[:,None]
    tensor = (spread@tensors.reshape(-1,9))/mass[:,None]
    # Spread the sign-free tensor, not a signed eigenvector.
    return dict(model=average.astype('f'),tensor=tensor.astype('f'),sites=sites,
                stats=stats.astype('f'),radius=radius)


def direction(model, normals, axis, edges):
    """Evaluate the directional model on the signal vertices."""
    values = lift(model['model'][:,:3],edges)
    tensor = lift(model['tensor'],edges).reshape(-1,3,3)
    u,w = _basis(normals.astype(float)).astype('f').transpose(1,0,2)
    tu,tw = (np.einsum('ijk,ik->ij',tensor,x) for x in (u,w))
    a,b = .5*(dot(u,tu)-dot(w,tw)),dot(u,tw)
    phi = .5*np.arctan2(b,a)
    broad = np.cos(phi)[:,None]*u+np.sin(phi)[:,None]*w
    magnitude = np.hypot(a,b).clip(0,.5)
    component = (2*dot(axis,broad)**2-1).clip(-1,1)*magnitude
    avg, confidence, agreement = values.T
    return dict(axis=broad,ratio=np.exp(2*magnitude),confidence=confidence*ramp(magnitude,.025,.10),
                agreement=agreement,expected=np.exp(avg+component),narrow=np.exp(avg-magnitude),
                isotropic=np.exp(avg))



@dataclass(frozen=True)
class Correction:
    """Dimensionless gains on the local contrast scale, lengths in profile units."""
    gain: float = .85
    regularization: float = .22
    sigma_limit: float = .50
    peak_limit: float = .25
    bridge: float = .75


def inverse_update(profiles, sigma, step, regularization=.22):
    """Bounded-bandwidth inverse of a Gaussian along a transverse profile.

    Fit Hy + H delta to y with a penalty on the second difference of delta.
    Apply only the central update. Truncate the symmetric impulse response to
    available samples and remove its DC term exactly. Sigma is in physical units.
    """
    if step <= 0 or regularization <= 0 or profiles.shape[1]%2 != 1:
        raise ValueError('Expected positive spacing and penalty and odd profile length')
    k = profiles.shape[1]//2
    length = max(64,4*profiles.shape[1])
    freq = 2*np.pi*np.fft.rfftfreq(length)
    # Tabulate at 1/16-sample intervals, then interpolate scalar updates.
    bins = np.arange(50)/16
    h = np.exp(-.5*(bins[:,None]*freq)**2)
    filt = h*(1.-h)/(h*h+regularization*(2.-2.*np.cos(freq))**2)
    weights = np.fft.irfft(filt,n=length)[:,1:k+1].astype('f')
    sigma = np.broadcast_to(np.asarray(sigma), (len(profiles),))
    if not np.isfinite(sigma).all() or np.any(sigma<0):
        raise ValueError('Expected finite nonnegative blur widths')
    q = np.clip(sigma/step*16,0.,len(bins)-1.001)
    i = np.floor(q).astype(int)
    s = profiles[:,:k][:,::-1]+profiles[:,k+1:]-2*profiles[:,k,None]
    a = np.einsum('ij,ij->i',s,weights[i])
    b = np.einsum('ij,ij->i',s,weights[i+1])
    return a+(b-a)*(q-i).astype('f')


def correct(data, model, config=Correction(), isotropic=False):
    """Return separate signed sharpening and positive continuity increments.

    A broad transverse profile receives more correction than a narrow one.
    Orientation is estimated over the neighborhood, evidence for a ridge or
    an interrupted line is required at the actual sample. No recursive fill.
    """
    factor = float(data['factor'])
    y = data['cross']
    center = y[:,y.shape[1]//2]
    strength = data['support']*data['persist']
    if isotropic:
        # Comparison using one direction-independent intermediate width.
        expected = model['isotropic']
    else:
        expected = model['expected']
    variance = np.maximum(0., expected**2-model['narrow']**2)/2.355**2
    sigma = np.minimum(np.sqrt(variance),config.sigma_limit*factor)
    active = (data['valid'] & (strength>0) & (model['confidence']>0)
              & (sigma>0) & (center>.10))
    update = np.zeros_like(center)
    z = center[active]
    amount = inverse_update(y[active],sigma[active],.25*factor,config.regularization)
    gain = config.gain*np.sqrt(strength[active])*model['confidence'][active]
    # Do not darken existing dips, subtract below the local floor, or
    # sharpen faint texture without transverse contrast.
    rise = z-data['flank'][active]
    max_loss = np.minimum(.35*np.maximum(0.,rise),config.peak_limit)
    gain *= ramp(rise,.0,.20)
    update[active] = gain*np.clip(amount,-max_loss,config.peak_limit)
    # The arm and two depth tests were made on the original data. The local
    # direction of an interruption is the ridge tangent, independent of blur.
    bridge = config.bridge*data['fill']
    bridge = np.where(data['valid'],np.minimum(bridge,np.maximum(0.,data['arm']-center-update)),0.)
    return update, bridge



def axis_filter(probe, images, data, model, config=Correction(), batch=32768):
    """Filter along the estimated broad axis, including membrane shoulders.

    Check support on the same line rather than demanding two bright arms at
    the foot of a peak. Keep the bounded signed update only where both depth
    halves support its sign. Protect background and newly detected gaps.
    """
    factor = float(data['factor'])
    step = .25*factor
    delta = np.zeros(len(images),np.float32)
    center = images[:,0]
    strong = data['support']*data['persist']*ramp(center-data['flank'],.07,.27)
    values = np.column_stack((images,np.where(data['valid'],strong,0.)))
    mask = data['valid'] & (center>.10) & (model['confidence']>.03)
    active = np.flatnonzero(mask)
    for begin in range(0,len(active),batch):
        ids = active[begin:begin+batch]
        side = probe.sample(ids,model['axis'][ids,None],step*np.arange(1,9),values)[:,0]
        cross = np.concatenate((side[:,0,::-1],values[ids,None],side[:,1]),axis=1)
        valid = np.isfinite(cross).all((1,2))
        ids,cross = ids[valid],cross[valid]
        width = model['narrow'][ids]
        ratio = model['ratio'][ids]
        sigma = width*np.sqrt(np.maximum(0.,ratio**2-1.))/2.355
        sigma = np.minimum(sigma,config.sigma_limit*factor)
        raw,early,late = (inverse_update(cross[:,:,k],sigma,step,config.regularization)
                          for k in range(3))
        # A small tolerance covers interpolation noise near zero.
        agreement = np.minimum(early*np.sign(raw),late*np.sign(raw))
        support = np.max(cross[:,3:14,3],axis=1)
        gain = config.gain*np.sqrt(support)*model['confidence'][ids]*ramp(agreement,-.01,.04)
        x = center[ids]
        floor = np.maximum(.10,np.min(cross[:,2:15,0],axis=1))
        loss = .36*np.maximum(0.,x-floor)
        loss[data['fill'][ids]>.02] = 0.
        delta[ids] = gain*np.clip(raw,-np.minimum(.18,loss),config.peak_limit)
    return delta


def along_filter(probe, images, data, batch=32768):
    """One short, symmetric pass along supported ridges to suppress ripples.

    A sample between two arms is nudged toward their mean only for a local
    dip or spike. No propagation across a slope, a missing layer or a junction
    without a coherent direction. Both arms must have depth support.
    """
    scale = float(data['factor'])
    strength = data['support']*data['persist']
    active = np.flatnonzero(data['valid'] & (strength>.1))
    delta = np.zeros(len(images),np.float32)
    for begin in range(0,len(active),batch):
        ids = active[begin:begin+batch]
        tangent = np.cross(probe.normals[ids],data['axis'][ids])
        side = probe.sample(ids,tangent[:,None],scale*np.array([.22,.42,.62]),images)[:,0]
        valid = np.isfinite(side).all((1,2,3))
        ids,side = ids[valid],side[valid]
        arms = .4*side[:,:,0]+.4*side[:,:,1]+.2*side[:,:,2]
        center = images[ids]
        a,b = (arms-center[:,None]).transpose(1,0,2)
        same = (a*b>0)
        change = np.where(same,.5*(a+b),0.)
        # For a valley require the original depth and arm evidence. Spikes
        # are suppressed only when present in both halves of the band.
        decrease = np.minimum(0.,np.max(change,axis=1))
        increase = np.minimum(np.maximum(0.,change[:,0]),data['fill'][ids])
        delta[ids] = .65*(np.maximum(-.18,decrease)*strength[ids]+increase)
    return delta



def fringe_filter(probe, images, scale=1., batch=16384):
    """Estimate fine-scale ripples along local isophotes (including shoulders).

    Use directions of least variation on an outer ring. Sample on a shorter
    stencil to reduce rapid alternating residuals without following the
    texture of individual pixels. Avoid isolated ends or unsupported dips.
    """
    change = np.zeros(len(images),np.float32)
    direction = np.zeros_like(images)
    strength = np.zeros(len(images),np.float32)
    angles = np.arange(8)*np.pi/8
    phase = np.stack((np.cos(2*angles),np.sin(2*angles)),1)
    active = np.flatnonzero((images[:,0]>.12)&(images[:,1:].min(1)>.04))
    for start in range(0,len(active),batch):
        ids = active[start:start+batch]
        u,v = _basis(probe.normals[ids]).transpose(1,0,2)
        axes = u[:,None]*np.cos(angles)[:,None]+v[:,None]*np.sin(angles)[:,None]
        samples = probe.sample(ids,axes,scale*np.array([.22,.44,.68]),images[:,:1])[...,0]
        center = images[ids,0]
        mean = .5*(samples[:,:,:,0].mean((1,2))+center)
        loss = np.mean((samples[:,:,:,1:]-mean[:,None,None,None])**2,(2,3))
        # A small offset prevents noise in flat regions from defining a line.
        c,s = (-np.nan_to_num(loss,nan=0.)@phase).T
        coherence = np.hypot(c,s)/(loss.sum(1)+.05)
        phi = .5*np.arctan2(s,c)
        tangent = u*np.cos(phi[:,None])+v*np.sin(phi[:,None])
        side = probe.sample(ids,tangent[:,None],scale*np.array([.15,.30,.48]),images)[:,0]
        arms = .42*side[:,:,0]+.36*side[:,:,1]+.22*side[:,:,2]
        imbalance = abs(arms[:,0,0]-arms[:,1,0])
        delta = arms.mean(1)-images[ids]
        # Smooth only where the ridge continues on both sides, the two halves
        # are locally compatible, and no strong slope runs along the line.
        weight = (ramp(coherence,.10,.35)*ramp(arms[:,:,0].min(1),.10,.32)
                  *ramp(.55-imbalance,0.,.40)*ramp(.45-abs(delta[:,1]-delta[:,2]),0.,.32))
        good = np.isfinite(weight+delta[:,0])
        strength[ids[good]] = weight[good]
        change[ids[good]] = weight[good]*np.clip(delta[good,0],-.19,.19)
        direction[ids[good]] = tangent[good]
    return change,direction,strength



def restore(probe, images, data, model, config=Correction(), *, sharpen=True, bridge=True):
    """Apply the conservative correction to the dense normalized mean.

    The two corrections are independent and optional. A supported interruption
    receives at most the larger of the two proposed increases, never their sum.
    The second return value preserves the signed components for inspection.
    """
    raw = axis_filter(probe,images,data,model,config) if sharpen else np.zeros(len(images),np.float32)
    cap = .065+.15*data['support']*data['persist']
    guarded = np.minimum(raw,cap)
    add = continuity(images,data,config) if bridge else np.zeros_like(raw)
    smooth = regularize_update(probe,data,guarded) if sharpen else guarded
    smooth = np.minimum(smooth,cap)
    smooth = np.where(smooth<0,np.maximum(smooth,np.minimum(0.,.10-images[:,0])),smooth)
    delta = np.where(add>0,np.maximum(smooth,add),smooth)
    return images[:,0]+delta, dict(axis=raw,guarded=guarded,regularized=smooth,bridge=add,selected=delta)


def continuity(images, data, config=Correction()):
    """Only raise dips with two-sided, depth-supported evidence. Taper on bright lines."""
    # Retain a large *relative* dip even on a bright ridge.
    relative = (data['arm']-images[:,0])/data['arm'].clip(.20)
    keep = np.maximum(1-ramp(images[:,0],.46,.75),ramp(relative,.20,.43))
    add = config.bridge*data['fill']*keep
    return np.where(data['valid'],np.minimum(add,np.maximum(0.,data['arm']-images[:,0])),0.)



def regularize_update(probe, data, update):
    """Damp isolated changes along supported lines, leaving raw intensities alone."""
    ids = np.flatnonzero(data['valid'] & (data['support']>.05) & (update!=0))
    tangent = np.cross(probe.normals[ids],data['axis'][ids])
    d = float(data['factor'])*np.array([.22,.44,.66])
    side = probe.sample(ids,tangent[:,None],d,update[:,None])[:,0,:,:,0]
    target = np.mean(side@np.array([.50,.34,.16]),axis=1)
    result = update.copy()
    # Do not reverse the sign, introduce a change at an inactive sample or
    # propagate a large correction along an entire line.
    value = update[ids]
    target = np.sign(value)*np.minimum(abs(value)+.035,np.maximum(0.,np.sign(value)*target))
    gain = .82*np.sqrt(data['support'][ids]*data['persist'][ids])
    result[ids] = value+np.where(np.isfinite(target),gain*(target-value),0.)
    return result
