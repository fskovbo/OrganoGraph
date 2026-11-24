#!/usr/bin/env python3
"""Validate and time curvature of existing radial fits; no encoder training."""
import argparse
from pathlib import Path
import json
import time
import platform
import hashlib
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch

from organograph.crypt_morphology.basis import CapBasis
from organograph.crypt_morphology.radial_representation import directions_from_cap
from organograph.crypt_morphology.radial_curvature import RadialCurvature, curvature_mse


def numpy_surface(p, spec, q):
    n = spec['body_modes']
    r = np.exp(CapBasis.build(spec['degree']).evaluate(q)@p[:n])*spec['global_scale']*np.exp(p[-1])
    return r[:, None]*directions_from_cap(q, p[n:-1])


def relative_rms(a, b, w):
    return np.sqrt(np.sum(w*(a-b)**2, axis=-1)/np.maximum(np.sum(w*b*b, axis=-1), 1e-30))


def audit_samples(parameters, table, spec, output, device):
    op64 = RadialCurvature.from_spec(spec).to(device=device)
    op32 = RadialCurvature.from_spec(spec).to(device=device, dtype=torch.float32)
    rows = []
    with torch.no_grad():
        for first in range(0, len(table), 64):
            p = torch.as_tensor(parameters[first:first+64], dtype=torch.float64, device=device)
            a, b = op64(p), op32(p.float())
            weight = a['area_weights']
            stats = {}
            for name in ['mean', 'gaussian']:
                diff = b[name].double()-a[name]
                stats[name+'_float32_relative_rms'] = ((weight*diff.square()).sum(-1)/(weight*a[name].square()).sum(-1).clamp_min(1e-30)).sqrt().cpu().numpy()
                stats[name+'_rms_physical'] = ((weight*a[name].square()).sum(-1)/weight.sum(-1)).sqrt().cpu().numpy()
            stats['valid_float64'] = a['valid'].all(-1).cpu().numpy()
            stats['valid_float32'] = b['valid'].all(-1).cpu().numpy()
            stats['area'] = weight.sum(-1).cpu().numpy()
            stats['integral_gaussian'] = (weight*a['gaussian']).sum(-1).cpu().numpy()
            frame = table.iloc[first:first+len(p)][['sample_id','family_id','variant','split']].copy()
            for name, value in stats.items(): frame[name] = value
            rows.extend(frame.to_dict('records'))
            if first % 4096 == 0: print('Precision audit:', first, '/', len(table), flush=True)
    pd.DataFrame(rows).to_csv(output/'precision.csv', index=False)
    return pd.DataFrame(rows)


def real_geometry_checks(parameters, table, spec, output):
    import igl
    from organograph.mesh.curvature_mean import compute_mean_curvature_lbo, compute_gaussian_curvature_angle_defect
    base = table[table.variant.eq('baseline')]
    sizes = base.sort_values('rms_radius')
    selected = list(sizes.iloc[np.linspace(0, len(sizes)-1, 3).astype(int)].index)
    selected += [base.symmetric_surface_rms_relative.idxmax(), base.opening_angle_rms_degrees.idxmax()]
    selected = list(dict.fromkeys(selected))
    table.loc[selected].to_csv(output/'selected_samples.csv', index=False)
    convergence, quadrature, gradients = [], [], []
    for i in selected:
        p = np.asarray(parameters[i], float)
        for rings in [16, 32, 64]:
            q, faces = CapBasis.build(spec['degree']).reference_mesh(rings, 4*rings)
            vertices = numpy_surface(p, spec, q)
            mesh = SimpleNamespace(v=vertices, f=faces,
                laplacian=-igl.cotmatrix(vertices, faces),
                mass_matrix=igl.massmatrix(vertices, faces, igl.MASSMATRIX_TYPE_VORONOI))
            H = compute_mean_curvature_lbo(mesh, outward_normals=False)
            K = compute_gaussian_curvature_angle_defect(mesh)
            keep = (q[:, 0] >= .15) & (q[:, 0] <= 1.4)
            op = RadialCurvature.from_spec(spec, theta_phi=q[keep])
            with torch.no_grad(): result = op(torch.tensor(p))
            weight = result['area_jacobian'].numpy()
            for name, field in [('mean', H), ('gaussian', K)]:
                convergence.append(dict(sample_id=table.iloc[i].sample_id, rings=rings, sectors=4*rings,
                    field=name, relative_rms=float(relative_rms(field[keep], result[name].numpy(), weight)),
                    comparison_domain='fixed 0.15 <= reference theta <= 1.4; pole and cut boundary excluded'))
        for rings in [16, 24, 48, 96]:
            op = RadialCurvature.from_spec(spec, n_rings=rings, n_sectors=4*rings)
            x = torch.tensor(p)
            perturbed = x.clone(); perturbed[0] += .01; perturbed[1] += .003; perturbed[op.body_modes+1] += .003
            with torch.no_grad():
                target, prediction = op(x), op(perturbed)
                losses = curvature_mse(prediction, target, mean_scale=1/spec['global_scale'], gaussian_scale=1/spec['global_scale']**2)
            weight = target['area_weights']
            quadrature.append(dict(sample_id=table.iloc[i].sample_id, rings=rings, sectors=4*rings,
                area=float(weight.sum()), mean_squared=float((weight*target['mean'].square()).sum()/weight.sum()),
                gaussian_squared=float((weight*target['gaussian'].square()).sum()/weight.sum()),
                mean_loss=float(losses['mean']), gaussian_loss=float(losses['gaussian'])))
        grads = []
        for dtype in [torch.float64, torch.float32]:
            op = RadialCurvature.from_spec(spec).to(dtype=dtype)
            x = torch.tensor(p, dtype=dtype)
            with torch.no_grad(): target = op(x)
            x[0] += .01; x[1] += .003; x[op.body_modes+1] += .003; x.requires_grad_()
            losses = curvature_mse(op(x), target, mean_scale=1/spec['global_scale'], gaussian_scale=1/spec['global_scale']**2)
            (losses['mean']+losses['gaussian']).backward(); grads.append(x.grad.double().numpy())
        gradients.append(dict(sample_id=table.iloc[i].sample_id,
            float32_gradient_relative_l2=float(np.linalg.norm(grads[1]-grads[0])/np.linalg.norm(grads[0])),
            finite=bool(np.isfinite(grads).all())))
        print('Geometry checks:', table.iloc[i].sample_id, flush=True)
    pd.DataFrame(convergence).to_csv(output/'mesh_convergence.csv', index=False)
    pd.DataFrame(quadrature).to_csv(output/'quadrature_convergence.csv', index=False)
    pd.DataFrame(gradients).to_csv(output/'gradient_precision.csv', index=False)
    return selected


def pole_audit(parameters, table, spec, selected, output):
    rows = []
    examples = [(table.iloc[i].sample_id, parameters[i]) for i in selected]
    synthetic = np.zeros_like(parameters[0]); synthetic[1] = .1
    examples.append(('synthetic_round_opening', synthetic.copy()))
    synthetic[spec['body_modes']+3] = .25
    examples.append(('synthetic_nonround_opening', synthetic.copy()))
    for name, p in examples:
        for theta in [.1, .03, .01, .003, .001, .0003]:
            phi = np.arange(128)*2*np.pi/128
            q = np.column_stack([np.full(len(phi), theta), phi])
            op = RadialCurvature.from_spec(spec, theta_phi=q)
            with torch.no_grad(): result = op(torch.tensor(p, dtype=torch.float64))
            # Multiplying by physical scale makes the diagnostic readable across sizes;
            # the operator and its training loss still use physical curvatures.
            size = spec['global_scale']*np.exp(p[-1])
            h = result['mean'].numpy()*size; k = result['gaussian'].numpy()*size**2
            rows.append(dict(sample_id=name, theta=theta, mean_min=h.min(), mean_max=h.max(),
                mean_spread=np.ptp(h), gaussian_spread=np.ptp(k)))
    pd.DataFrame(rows).to_csv(output/'pole_audit.csv', index=False)


def measure_time(function, device, repeats=20, warmup=5):
    for _ in range(warmup): function()
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(); start_memory = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        if cuda: torch.cuda.synchronize()
        start = time.perf_counter(); function()
        if cuda: torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(times)), p10_ms=float(np.quantile(times,.1)),
        p90_ms=float(np.quantile(times,.9)), repeats=repeats,
        peak_increment_mib=(torch.cuda.max_memory_allocated()-start_memory)/2**20 if cuda else None)


def benchmarks(parameters, features, inverse, spec, output, device):
    rows = []
    configurations = [(16,64),(24,96),(48,192)] if device.type=='cuda' else [(16,64),(24,96)]
    batches = [1,64,256] if device.type=='cuda' else [1,32]
    for rings, sectors in configurations:
        for batch in batches:
            for dtype in [torch.float32,torch.float64]:
                op = RadialCurvature.from_spec(spec,n_rings=rings,n_sectors=sectors).to(device=device,dtype=dtype)
                x = torch.as_tensor(parameters[:batch],device=device,dtype=dtype)
                with torch.no_grad(): target = op(x)
                x = x.clone(); x[:, 0] += .01; x.requires_grad_()
                def forward():
                    with torch.no_grad(): op(x)
                def forward_backward():
                    x.grad = None
                    loss = curvature_mse(op(x),target,mean_scale=1/spec['global_scale'],gaussian_scale=1/spec['global_scale']**2)
                    (loss['mean']+loss['gaussian']).mean().backward()
                for name, function in [('forward',forward),('forward_loss_backward',forward_backward)]:
                    timing = measure_time(function,device)
                    rows.append(dict(device=str(device),implementation='eager',dtype=str(dtype),batch=batch,
                        points=op.n_points,rings=rings,sectors=sectors,operation=name,**timing))
                print('Benchmark:',device,batch,rings,sectors,dtype,rows[-1]['median_ms'],'ms',flush=True)
    pd.DataFrame(rows).to_csv(output/f'timings_{device.type}.csv',index=False)
    # Context: same frozen input batch and random VAE architecture, no optimizer.
    # This is a runtime comparison, not a training/reconstruction experiment.
    if device.type=='cuda':
        from cryptencoding.models import RadialVAE
        batch=256; x=torch.as_tensor(features[:batch],device=device)
        model=RadialVAE(features.mean(0),inverse,spec['global_scale'],latent_dim=8,hidden=512).to(device)
        op=RadialCurvature.from_spec(spec).to(device=device,dtype=torch.float32)
        with torch.no_grad():target=op(torch.as_tensor(parameters[:batch],device=device))
        def step(curvature):
            model.zero_grad(set_to_none=True)
            pred,mu,lv=model(x,sample=False)
            loss=(pred-x).square().sum(-1).mean()+.001*.5*(mu.square()+lv.exp()-1-lv).mean()
            if curvature:
                result=op(pred@model.metric_inverse.T)
                extra=curvature_mse(result,target,mean_scale=1/spec['global_scale'],gaussian_scale=1/spec['global_scale']**2)
                loss=loss+extra['mean'].mean()+extra['gaussian'].mean()
            loss.backward()
        context=[]
        for use_curvature in [False,True]:
            context.append(dict(curvature=use_curvature,batch=batch,points=op.n_points,**measure_time(lambda:step(use_curvature),device)))
        pd.DataFrame(context).to_csv(output/'vae_step_timings.csv',index=False)


def compiled_benchmarks(parameters, features, inverse, spec, output, device):
    if device.type != 'cuda': raise ValueError('Compiled benchmark requires CUDA')
    rows, checks = [], []
    for rings in [24,48]:
        op=RadialCurvature.from_spec(spec,n_rings=rings,n_sectors=4*rings).to(device=device,dtype=torch.float32)
        x=torch.as_tensor(parameters[:256],device=device)
        with torch.no_grad():target=op(x)
        x=x.clone();x[:,0]+=.01;x.requires_grad_()
        def loss_function(x,h,k,w):
            y=op(x);weight=w/w.sum(-1,keepdim=True)
            return (weight*((y['mean']-h)*spec['global_scale']).square()).sum(-1).mean()+(weight*((y['gaussian']-k)*spec['global_scale']**2).square()).sum(-1).mean()
        start=time.perf_counter();compiled=torch.compile(loss_function,fullgraph=True)
        eager=loss_function(x,target['mean'],target['gaussian'],target['area_weights'])
        eg=torch.autograd.grad(eager,x)[0]
        actual=compiled(x,target['mean'],target['gaussian'],target['area_weights'])
        ag=torch.autograd.grad(actual,x)[0]
        torch.cuda.synchronize()
        check=dict(rings=rings,loss_relative_error=float((abs(actual-eager)/eager).detach()),
            gradient_relative_l2=float(((ag-eg).norm()/eg.norm()).detach()),first_forward_backward_seconds=time.perf_counter()-start)
        if check['gradient_relative_l2']>1e-3 or check['loss_relative_error']>1e-3:
            raise ValueError('Compiled curvature failed parity check')
        checks.append(check)
        def compiled_step():
            x.grad=None;compiled(x,target['mean'],target['gaussian'],target['area_weights']).backward()
        rows.append(dict(device=str(device),implementation='compiled',dtype='torch.float32',batch=256,
            points=op.n_points,rings=rings,sectors=4*rings,operation='forward_loss_backward',**measure_time(compiled_step,device)))
        print('Compiled curvature:',rings,rows[-1]['median_ms'],'ms',flush=True)
    timing_path=output/'timings_cuda.csv'
    old=pd.read_csv(timing_path) if timing_path.exists() else pd.DataFrame(columns=['implementation'])
    old=old[old.implementation.ne('compiled')]
    pd.concat([old,pd.DataFrame(rows)],ignore_index=True).to_csv(timing_path,index=False)
    (output/'compile_check.json').write_text(json.dumps(checks,indent=2)+'\n')
    from cryptencoding.models import RadialVAE
    torch.manual_seed(2026)
    model=RadialVAE(features.mean(0),inverse,spec['global_scale'],latent_dim=8,hidden=512).to(device)
    x=torch.as_tensor(features[:256],device=device)
    op=RadialCurvature.from_spec(spec).to(device=device,dtype=torch.float32)
    with torch.no_grad():target=op(torch.as_tensor(parameters[:256],device=device))
    context=[]
    for enabled in [False,True]:
        def full_loss(x,h,k,w):
            pred,mu,lv=model(x,sample=False)
            loss=(pred-x).square().sum(-1).mean()+.001*.5*(mu.square()+lv.exp()-1-lv).mean()
            if enabled:
                y=op(pred@model.metric_inverse.T);weights=w/w.sum(-1,keepdim=True)
                loss=loss+(weights*((y['mean']-h)*spec['global_scale']).square()).sum(-1).mean()+(weights*((y['gaussian']-k)*spec['global_scale']**2).square()).sum(-1).mean()
            return loss
        compiled=torch.compile(full_loss,fullgraph=True)
        # No optimizer updates: model stays fixed during timing.
        def step():
            model.zero_grad(set_to_none=True)
            compiled(x,target['mean'],target['gaussian'],target['area_weights']).backward()
        start=time.perf_counter();step();torch.cuda.synchronize();startup=time.perf_counter()-start
        context.append(dict(curvature=enabled,batch=256,points=op.n_points,implementation='compiled',
            first_forward_backward_seconds=startup,**measure_time(step,device)))
        print('Compiled VAE step, curvature',enabled,context[-1]['median_ms'],'ms',flush=True)
    path=output/'vae_step_timings.csv'
    old=pd.read_csv(path) if path.exists() else pd.DataFrame(columns=['implementation'])
    if 'implementation' not in old:old['implementation']='eager'
    pd.concat([old[old.implementation.eq('eager')],pd.DataFrame(context)],ignore_index=True).to_csv(path,index=False)


def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,default=root.parent/'CryptEncoding/artifacts/datasets/physical_repaired_v1')
    parser.add_argument('--output',type=Path,default=root/'exports/radial_curvature_repaired_v1')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--stage',choices=['validate','benchmark','compiled','all'],default='all')
    parser.add_argument('--compile',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    device=torch.device(args.device)
    torch.set_num_threads(4);torch.set_float32_matmul_precision('highest');torch.manual_seed(2026)
    if device.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    table=pd.read_csv(args.prepared/'samples.csv')
    spec=json.loads((args.prepared/'radial_spec.json').read_text())
    with np.load(args.prepared/'prepared.npz') as z:
        parameters=z['coefficients'].copy();features=z['features'].copy();inverse=z['metric_inverse'].copy()
    metadata=dict(device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
        torch=torch.__version__,cpu_threads=torch.get_num_threads(),platform=platform.platform(),
        float32_matmul_precision=torch.get_float32_matmul_precision(),prepared=str(args.prepared),
        samples=len(table),spec=spec,targets='Curvature of the continuous radial fit, not source-mesh curvature',
        timing='Synchronized wall time; warmup excluded; fixed target cache; no data transfer or setup; forward/backward includes curvature MSE',
        parameter_storage='Existing prepared coefficients are float32; float64 checks promote those same coefficients',
        pole='Existing opening warp generally C1, not C2 at pole. Exact pole excluded; no warp or export change.')
    identity = dict(prepared=str(args.prepared.resolve()),
                    prepared_sha256=hashlib.sha256((args.prepared/'prepared.npz').read_bytes()).hexdigest())
    guard = args.output/'dataset.json'
    if guard.exists() and json.loads(guard.read_text()) != identity:
        raise ValueError('Curvature audit uses different prepared data; choose a new output directory')
    if not guard.exists() and any(args.output.glob('settings_*.json')):
        raise ValueError('Existing curvature audit has no dataset guard; choose a new output directory')
    guard.write_text(json.dumps(identity,indent=2)+'\n')
    (args.output/f'settings_{device.type}.json').write_text(json.dumps(metadata,indent=2)+'\n')
    # Scientific provenance is cheap compared with validation; include the exact
    # prepared arrays, split table and code used for this invocation.
    sources = [Path(__file__), root/'src/organograph/crypt_morphology/radial_curvature.py',
               root/'tests/crypt_morphology/test_radial_curvature.py',
               args.prepared/'prepared.npz', args.prepared/'samples.csv', args.prepared/'radial_spec.json']
    hashes = {}
    for path in sources:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''): digest.update(chunk)
        hashes[str(path.resolve())] = digest.hexdigest()
    provenance = dict(stage=args.stage, device=args.device, sha256=hashes)
    (args.output/f'provenance_{args.device}_{args.stage}.json').write_text(json.dumps(provenance,indent=2)+'\n')
    if args.stage in ['all','validate']:
        audit_samples(parameters,table,spec,args.output,device)
        selected=real_geometry_checks(parameters,table,spec,args.output)
        pole_audit(parameters,table,spec,selected,args.output)
    if args.stage in ['all','benchmark']:
        benchmarks(parameters,features,inverse,spec,args.output,device)
    if args.stage=='compiled' or (args.compile and args.stage in ['all','benchmark']):
        compiled_benchmarks(parameters,features,inverse,spec,args.output,device)
    print('Saved',args.output,flush=True)


if __name__=='__main__':main()
