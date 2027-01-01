"""Train a batch of independent PINN runs together, with resumable checkpoints.

One batch = runs that share a PDE, a point set (split seed), hyperparameters and a
per-run update cap; they differ only in init seed. All members are trained in one
vectorised computation (the GPU angle of the study). Every member is trained to the
full cap even after it succeeds, exactly as in the grokking study.
"""
import csv
import hashlib
import json
import math
import os
import platform
import time
import traceback
from dataclasses import asdict
from pathlib import Path

# Must precede CUDA initialization for deterministic matrix multiplication.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from .model import EnsembleMLP
from .pde import make_problem
from .protocol import PinnDetector
from .sampling import reference_points, sample_points, to_tensors

TRACE_FIELDS = ['run_id', 'step', 'train_loss', 'residual_loss', 'initial_loss', 'boundary_loss',
                'test_residual', 'rel_l2']
WEIGHT_FIELDS = ['run_id', 'step', 'collocation_mean', 'collocation_max', 'initial_mean', 'initial_max',
                 'boundary_mean', 'boundary_max']
# Fields that may differ between sessions without changing the science.
RUNTIME_FIELDS = ('max_updates', 'device', 'cpu_threads', 'checkpoint_every')


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def signature(config):
    core = {k: v for k, v in config.items() if k not in RUNTIME_FIELDS}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def configure(cpu_threads=4):
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def device_for(request):
    if request == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if request == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent device change.')
    return request


def device_name(device):
    if device == 'cuda':
        return torch.cuda.get_device_name()
    return platform.processor() or platform.machine() or 'cpu'


def _finite(v):
    return None if not np.isfinite(v) else float(v)


def pinn_losses(problem, model, pts, weights=None):
    """Per-member (residual, initial, boundary) mean-squared losses, each of shape (E,).

    With `weights` (see self_adaptive_weights) every squared collocation, initial and boundary error is
    multiplied by the square of its own weight before averaging."""
    E = model.members
    X = pts['collocation'].expand(E, -1, -1).clone().requires_grad_(True)
    residual = problem.residual(model, X) ** 2
    xi = pts['initial_x']
    Xi = torch.stack((xi, torch.full_like(xi, problem.lower[1])), -1).expand(E, -1, -1)
    initial = (model(Xi) - pts['initial_u']) ** 2
    if weights is not None:
        residual = weights['collocation'] ** 2 * residual
        initial = weights['initial'] ** 2 * initial
    tb = pts['boundary_t'].expand(E, -1)
    if weights is None:
        boundary = problem.boundary_loss(model, tb)
    else:
        boundary = (weights['boundary'] ** 2 * problem.boundary_terms(model, tb)).mean(-1)
    return residual.mean(-1), initial.mean(-1), boundary


def self_adaptive_weights(config, members, dtype, device):
    """Self-adaptive loss weights (McClenny and Braga-Neto, 2023, J. Comput. Phys. 474, 111722).

    One weight per member and per collocation, initial or boundary point, all starting at 1, so the first update of
    a run is that of equal weighting. The network minimises the weighted loss while the weights maximise
    it, both from the same gradient evaluation. Returns (weights, optimiser), or (None, None) for the
    default equal weighting. The weights depend only on a run's own past updates, never on its cap, so a
    shorter run stays an exact prefix of a longer one.
    """
    kind = config.get('loss_weighting', 'equal')
    if kind == 'equal':
        return None, None
    if kind != 'self_adaptive':
        raise ValueError(f'Unknown loss_weighting {kind!r}')
    if config['pde'] not in ('advection', 'reaction'):
        raise ValueError('Self-adaptive weights need pointwise boundary errors, which only the periodic problems provide.')
    if config.get('resample_every'):
        raise ValueError('Self-adaptive weights belong to fixed points; they cannot be combined with resampling.')
    weights = {name: torch.ones(members, config[f'n_{name}'], dtype=dtype, device=device, requires_grad=True)
               for name in ('collocation', 'initial', 'boundary')}
    optimizer = torch.optim.Adam(list(weights.values()), lr=config['sa_lr'], betas=tuple(config['sa_betas']),
                                 eps=config['sa_eps'], maximize=True, foreach=False)
    return weights, optimizer


def evaluate(problem, model, pts, ref_X, ref_U):
    E = model.members
    residual, initial, boundary = (v.detach() for v in pinn_losses(problem, model, pts))
    Xt = pts['test'].expand(E, -1, -1).clone().requires_grad_(True)
    test_residual = (problem.residual(model, Xt) ** 2).mean(-1).detach()
    with torch.no_grad():
        u = model(ref_X.expand(E, -1, -1))
        rel = torch.linalg.vector_norm(u - ref_U, dim=-1) / torch.linalg.vector_norm(ref_U)
    out = dict(train_loss=residual + initial + boundary, residual_loss=residual, initial_loss=initial,
               boundary_loss=boundary, test_residual=test_residual, rel_l2=rel)
    return {k: v.double().cpu().numpy() for k, v in out.items()}


def learning_rate(config, step):
    """Learning rate for update number `step` (1-based).

    'constant' (default, the original study) keeps config['learning_rate'] fixed, so the first n
    updates of a run do not depend on its cap. 'cosine' (addendum) anneals from config['learning_rate']
    to 0 over config['lr_horizon'] updates, i.e. each run's schedule is fitted to its own cap.
    'exponential' (robustness study) multiplies the rate by config['lr_decay_rate'] every
    config['lr_decay_every'] updates (smoothly). It depends on the step only, not on the cap, so the
    prefix property holds as for a constant rate.
    """
    schedule = config.get('lr_schedule', 'constant')
    if schedule == 'constant':
        return config['learning_rate']
    if schedule == 'cosine':
        return 0.5 * config['learning_rate'] * (1 + math.cos(math.pi * (step - 1) / config['lr_horizon']))
    if schedule == 'exponential':
        return config['learning_rate'] * config['lr_decay_rate'] ** ((step - 1) / config['lr_decay_every'])
    raise ValueError(f'Unknown lr_schedule {schedule!r}')


CAP_DEPENDENT_SCHEDULES = ('cosine',)


def dtype_of(config):
    """Floating-point type of a batch: float32 unless config['dtype'] says otherwise (robustness study)."""
    return {'float32': torch.float32, 'float64': torch.float64}[config.get('dtype', 'float32')]


def collocation_at(problem, config, epoch, device, dtype):
    """Collocation points for resampling epoch `epoch` (epoch 0 is the fixed set of the split)."""
    from .sampling import resampled_collocation
    pts = resampled_collocation(problem, config['split_seed'], config['n_collocation'], epoch)
    return torch.as_tensor(pts, dtype=dtype, device=device)


def train_batch(config, directory, resume=True, stop_after=None):
    """Train every member in `config['members']` to `config['max_updates']` updates."""
    if config.get('lr_schedule', 'constant') in CAP_DEPENDENT_SCHEDULES and config.get('lr_horizon') != config['max_updates']:
        raise ValueError('A scheduled learning rate needs lr_horizon == max_updates (runs cannot be extended).')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config_file = directory / 'config.json'
    if config_file.exists():
        previous = json.loads(config_file.read_text(encoding='utf-8'))
        if signature(previous) != signature(config):
            raise ValueError(f'Configuration collision at {directory}')
        if config['max_updates'] < previous['max_updates']:
            raise ValueError('Cannot shrink an existing batch budget; use a distinct batch ID.')
    summary_file = directory / 'summary.json'
    old = json.loads(summary_file.read_text(encoding='utf-8')) if summary_file.exists() else {}
    device = device_for(config.get('device', 'auto'))
    if resume and old.get('status') == 'completed' and old.get('completed_updates', 0) >= config['max_updates']:
        if old['device'] != device:
            raise ValueError('Cached batch used a different device type; use a distinct data directory.')
        return old
    atomic_json(config_file, config)
    members = config['members']
    run_ids = [m['run_id'] for m in members]
    E = len(members)
    started = time.perf_counter()
    elapsed_before, completed, trace = 0.0, 0, []
    devices_used = []
    detectors = [PinnDetector(config['success_threshold'], config['fit_threshold'], config['consecutive'])
                 for _ in members]
    nonfinite = [None] * E
    try:
        configure(config.get('cpu_threads', 4))
        problem = make_problem(config)
        dtype = dtype_of(config)
        pts = to_tensors(sample_points(problem, config['split_seed'], config['n_collocation'], config['n_initial'],
                                       config['n_boundary'], config['n_test_residual']), device, dtype)
        ref_X, ref_U = reference_points(problem)
        ref_X = torch.as_tensor(ref_X, dtype=dtype, device=device)
        ref_U = torch.as_tensor(ref_U, dtype=dtype, device=device)
        model = EnsembleMLP([m['init_seed'] for m in members], config['width'], config['depth'],
                            problem.lower, problem.upper)
        model = model.to(device) if dtype == torch.float32 else model.to(device=device, dtype=dtype)
        resample_every = config.get('resample_every')  # None: fixed collocation points (all earlier stages)
        epoch = [0]
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], betas=tuple(config['betas']),
                                      weight_decay=config['weight_decay'], foreach=False)
        weights, weight_optimizer = self_adaptive_weights(config, E, dtype, device)
        weight_log = []
        ckpt_path = directory / 'checkpoint.pt'
        if resume and ckpt_path.exists():
            state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            if state['signature'] != signature(config) or state['device'] != device:
                raise ValueError('Resume requires the same configuration and device type.')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            if weights is not None:
                with torch.no_grad():
                    for name, w in weights.items():
                        w.copy_(state['weights'][name])
                weight_optimizer.load_state_dict(state['weight_optimizer'])
                weight_log = state['weight_log']
            completed, trace = state['step'], state['trace']
            detectors = [PinnDetector(**d) for d in state['detectors']]
            nonfinite = state['nonfinite']
            elapsed_before = state['elapsed_seconds']
            devices_used = state['devices_used']
        this_device = dict(device=device, name=device_name(device), torch=torch.__version__, from_step=completed)
        devices_used = devices_used + [this_device]

        def elapsed():
            if device == 'cuda':
                torch.cuda.synchronize()
            return elapsed_before + time.perf_counter() - started

        def record(step):
            m = evaluate(problem, model, pts, ref_X, ref_U)
            for e in range(E):
                values = {k: float(m[k][e]) for k in m}
                if nonfinite[e] is None and not all(np.isfinite(list(values.values()))):
                    nonfinite[e] = step
                trace.append([run_ids[e], step] + [_finite(values[k]) for k in TRACE_FIELDS[2:]])
                detectors[e].observe(step, values['train_loss'], values['rel_l2'])

        def record_weights(step):
            stats = [f(weights[name].detach(), -1).double().cpu().numpy() for name in ('collocation', 'initial', 'boundary')
                     for f in (torch.mean, torch.amax)]
            weight_log.extend([run_ids[e], step] + [_finite(v[e]) for v in stats] for e in range(E))

        def checkpoint():
            state = dict(signature=signature(config), device=device, step=completed, model=model.state_dict(),
                         optimizer=optimizer.state_dict(), trace=trace, detectors=[asdict(d) for d in detectors],
                         nonfinite=nonfinite, elapsed_seconds=elapsed(), devices_used=devices_used)
            if weights is not None:
                state.update(weights={k: v.detach() for k, v in weights.items()},
                             weight_optimizer=weight_optimizer.state_dict(), weight_log=weight_log)
                with (directory / 'weights.tmp').open('w', newline='', encoding='utf-8') as f:
                    w = csv.writer(f)
                    w.writerow(WEIGHT_FIELDS)
                    w.writerows(weight_log)
                (directory / 'weights.tmp').replace(directory / 'weights.csv')
            torch.save(state, directory / 'checkpoint.tmp')
            (directory / 'checkpoint.tmp').replace(ckpt_path)
            with (directory / 'trace.tmp').open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(TRACE_FIELDS)
                w.writerows(trace)
            (directory / 'trace.tmp').replace(directory / 'trace.csv')
            atomic_json(directory / 'progress.json', dict(step=completed, cap=config['max_updates'],
                        successes=sum(d.success_time is not None for d in detectors), members=E,
                        elapsed_seconds=state['elapsed_seconds']))

        if resample_every and completed:  # resume: the points of the epoch the last update used
            epoch[0] = (completed - 1) // resample_every
            pts['collocation'] = collocation_at(problem, config, epoch[0], device, dtype)
        if not trace:
            record(0)
        limit = min(config['max_updates'], stop_after) if stop_after is not None else config['max_updates']
        scheduled = config.get('lr_schedule', 'constant') != 'constant'
        for step in range(completed + 1, limit + 1):
            if scheduled:
                for group in optimizer.param_groups:
                    group['lr'] = learning_rate(config, step)
            if resample_every and (step - 1) // resample_every != epoch[0]:
                epoch[0] = (step - 1) // resample_every
                pts['collocation'] = collocation_at(problem, config, epoch[0], device, dtype)
            optimizer.zero_grad(set_to_none=True)
            if weights is not None:
                weight_optimizer.zero_grad(set_to_none=True)
            residual, initial, boundary = pinn_losses(problem, model, pts, weights)
            (residual + initial + boundary).sum().backward()
            optimizer.step()
            if weights is not None:
                weight_optimizer.step()
                if step % config['sa_log_every'] == 0:
                    record_weights(step)
            completed = step
            if step % config['eval_every'] == 0:
                record(step)
            if step % config['checkpoint_every'] == 0:
                checkpoint()
        checkpoint()
        seconds = elapsed()
        last = {row[0]: row for row in trace}  # final row per run (trace is in step order)
        best = {}
        for row in trace:
            if row[-1] is not None:
                best[row[0]] = min(best.get(row[0], float('inf')), row[-1])
        runs = []
        for e, member in enumerate(members):
            d, row = detectors[e], last[run_ids[e]]
            runs.append(dict(run_id=member['run_id'], init_seed=member['init_seed'], completed_updates=completed,
                             success_time=d.success_time, fit_time=d.fit_time, success_event=d.success_time is not None,
                             fit_event=d.fit_time is not None, relapsed=d.relapsed, nonfinite_step=nonfinite[e],
                             final_train_loss=row[2], final_test_residual=row[6], final_rel_l2=row[7],
                             min_rel_l2=best.get(run_ids[e])))
        summary = dict(batch_id=config['batch_id'], stage=config['stage'], status='completed' if completed == config['max_updates'] else 'paused',
                       error='', pde=config['pde'], beta=config.get('beta'), split_seed=config['split_seed'],
                       weight_decay=config['weight_decay'], n_collocation=config['n_collocation'], members=E,
                       max_updates=config['max_updates'], completed_updates=completed, device=device,
                       device_name=device_name(device), devices_used=devices_used, torch_version=torch.__version__,
                       cuda_version=torch.version.cuda, elapsed_seconds=seconds,
                       member_updates_per_second=E * completed / seconds if seconds > 0 else None, runs=runs)
        atomic_json(summary_file, summary)
        return summary
    except Exception as exc:
        atomic_json(summary_file, dict(batch_id=config['batch_id'], stage=config['stage'], status='failed', error=str(exc),
                                       members=E, max_updates=config['max_updates'], completed_updates=completed,
                                       device=device, elapsed_seconds=time.perf_counter() - started + elapsed_before))
        (directory / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
