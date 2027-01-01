"""Adam -> L-BFGS follow-up: does one long run still beat restarts when an L-BFGS stage follows Adam?

Specified on 10 Dec 2026, after the first addendum's results were known (docs/PINN_LBFGS.md).
Settings: configs/pinn_lbfgs.json on top of configs/pinn_study.json. Data goes to $PINN_DATA/lbfgs.

Every run: Adam exactly as in the main study for `adam_steps` updates (all members of a batch
vectorised, pinn.ensemble.train_batch), then PyTorch's own torch.optim.LBFGS (strong Wolfe line
search) for one network at a time until the run's budget is used up.

Budget unit: one evaluation of the training loss and its gradient. One Adam update is one
evaluation; every L-BFGS closure call, line-search trials included, is one evaluation. The last
L-BFGS iteration of a run may pass the cap by a few evaluations (its line search is not cut
short); the exact count is recorded as completed_updates. Checks (held-out error) are made after
the first L-BFGS iteration that reaches each multiple of eval_every evaluations, and at the end.

Because the Adam phase has a fixed length and L-BFGS is deterministic, a run capped at n
evaluations is the prefix of the same run with a larger cap (tested), as in the main study.

Stages:
  pilot   30 runs (10 per split) to 20,000 evaluations; chooses nothing automatically, it is read
          by hand before the grid is run (calibration, as in the main study)
  lbfgs       B=8,000 evaluations (budget rule) split into k in {1, 2, 4} runs, 30 attempts x 3 splits
  lbfgs7200   the same at B=7,200 (second budget, chosen after the pilot)

    python -m pinn.lbfgs run pilot [--parallel]     (or: run lbfgs lbfgs7200)
    python -m pinn.lbfgs pilot-report
    python -m pinn.lbfgs export
    python -m pinn.lbfgs smoke
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .ensemble import (TRACE_FIELDS, _finite, atomic_json, configure, device_for, device_name, evaluate, pinn_losses,
                       dtype_of, signature, train_batch)
from .model import EnsembleMLP
from .pde import make_problem
from .protocol import PinnDetector, endpoints, number
from .sampling import reference_points, sample_points, to_tensors
from .study import BATCH_KEYS, ROOT, data_dir, git_state, now, read_csv, sha, sha_json, write_csv

CONFIG = Path(os.environ.get('PINN_LBFGS_CONFIG', ROOT / 'configs' / 'pinn_lbfgs.json'))
STAGES = ('pilot', 'lbfgs', 'lbfgs7200')
PREFIX = {'pilot': 'pil', 'lbfgs': 'lbf', 'lbfgs7200': 'l72'}
CODE_FILES = ('pinn/ensemble.py', 'pinn/model.py', 'pinn/pde.py', 'pinn/protocol.py', 'pinn/sampling.py',
              'pinn/study.py', 'pinn/lbfgs.py')
FIELDS = ['run_id', 'stage', 'split_seed', 'init_seed', 'max_updates', 'total_budget', 'k', 'attempt', 'component',
          'batch_id']
RESULT_FIELDS = ['status', 'completed_updates', 'success_time', 'success_event', 'fit_time', 'fit_event', 'relapsed',
                 'nonfinite_step', 'stalled', 'lbfgs_iterations', 'lbfgs_resets', 'final_rel_l2', 'min_rel_l2',
                 'final_train_loss', 'final_test_residual', 'seconds', 'device_name']


def root():
    return data_dir() / 'lbfgs'


def base_config():
    return json.loads((ROOT / 'configs' / 'pinn_study.json').read_text(encoding='utf-8'))


def lbfgs_config():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


# ---------------------------------------------------------------- plan

def plan(name, c=None, a=None):
    c, a = c or base_config(), a or lbfgs_config()
    s = a['stages'][name]
    seed, rows = s['seed_start'], []

    def add(**kw):
        nonlocal seed
        row = dict(stage=name, total_budget='', k='', attempt='', component='', init_seed=seed)
        row.update(kw)
        seed += 1
        rows.append(row)

    for split in c['split_seeds']:
        if 'policies' in s:
            B = s['budget']
            for k in s['policies']:
                if B % (k * c['eval_every']) or B // k <= a['adam_steps']:
                    raise ValueError(f'{name}: budget {B} cannot be split into {k} runs longer than the Adam phase')
                for attempt in range(s['attempts_per_cell']):
                    for j in range(k):
                        add(run_id=f'{PREFIX[name]}_s{split}_b{B}_k{k}_a{attempt:02d}_j{j}', split_seed=split,
                            max_updates=B // k, total_budget=B, k=k, attempt=attempt, component=j)
        else:
            for r in range(s['runs_per_split']):
                add(run_id=f'{PREFIX[name]}_s{split}_r{r:02d}', split_seed=split, max_updates=s['cap'])
    if len({r['run_id'] for r in rows}) != len(rows):
        raise AssertionError('Duplicate run IDs')
    groups = {}
    for r in rows:
        groups.setdefault((r['split_seed'], r['max_updates']), []).append(r)
    for (split, cap), g in groups.items():
        size = max(1, a['batch_evals'] // cap)  # small batches: the L-BFGS phase trains one network at a time
        for chunk in range(0, len(g), size):
            for r in g[chunk:chunk + size]:
                r['batch_id'] = f'{name}_s{split}_u{cap}_c{chunk // size:02d}'
    return rows


def all_seeds_disjoint(c=None, a=None):
    """Seeds must not overlap each other, the first addendum or the original study."""
    from . import addendum
    c, a = c or base_config(), a or lbfgs_config()
    seen = set()
    for name in STAGES:
        seeds = {r['init_seed'] for r in plan(name, c, a)}
        if seen & seeds:
            raise AssertionError(f'{name}: init seeds overlap another stage')
        seen |= seeds
    for name in addendum.STAGES:
        if seen & {r['init_seed'] for r in addendum.plan(name)}:
            raise AssertionError(f'Seeds overlap addendum stage {name}')
    if min(seen) < max(c['seed_starts'].values()) + 2000:
        raise AssertionError('Seeds overlap the original study')
    return True


def batches(rows):
    out = {}
    for r in rows:
        out.setdefault(r['batch_id'], []).append(r)
    return out


def batch_config(name, g, c=None, a=None):
    c, a = c or base_config(), a or lbfgs_config()
    r0 = g[0]
    cfg = {k: c[k] for k in BATCH_KEYS}
    cfg.update(device=os.environ.get('PINN_DEVICE', c['device']), cpu_threads=int(os.environ.get('PINN_CPU_THREADS', 1)),
               version=a['version'], batch_id=r0['batch_id'], stage=name, pde='advection', beta=a['beta'],
               split_seed=r0['split_seed'], weight_decay=0.0, n_collocation=c['n_collocation'],
               max_updates=r0['max_updates'], adam_steps=a['adam_steps'], lbfgs=a['lbfgs'],
               members=[dict(run_id=r['run_id'], init_seed=r['init_seed']) for r in g])
    return cfg


def batch_dir(name, batch_id):
    return root() / 'runs' / name / batch_id


# ---------------------------------------------------------------- training

def _flat(tensors):
    return torch.cat([t.reshape(-1) for t in tensors])


def counting_closure(problem, model, pts, start=0):
    """L-BFGS closure that counts loss+gradient evaluations.

    torch.optim.LBFGS re-evaluates the current point at the start of every step() call. Points it has
    already evaluated are answered from a cache without counting, so calling step() once per
    iteration (to check the held-out error between iterations) costs exactly what one long step()
    call would (tested).
    """
    params = list(model.parameters())
    cache = deque(maxlen=64)
    counter = dict(evals=start)

    def closure():
        x = _flat([p.detach() for p in params])
        for cx, cg, cl in cache:
            if torch.equal(x, cx):
                i = 0
                for p in params:
                    n = p.numel()
                    p.grad = cg[i:i + n].view_as(p).clone()
                    i += n
                return cl.clone()
        for p in params:
            p.grad = None
        residual, initial, boundary = pinn_losses(problem, model, pts)
        loss = (residual + initial + boundary).sum()
        loss.backward()
        counter['evals'] += 1
        cache.append((x.clone(), _flat([p.grad for p in params]).clone(), loss.detach().clone()))
        return loss

    return closure, counter


def make_lbfgs(model, o):
    return torch.optim.LBFGS(model.parameters(), lr=o['lr'], max_iter=1, max_eval=10 ** 9,
                             tolerance_grad=o['tolerance_grad'], tolerance_change=o['tolerance_change'],
                             history_size=o['history_size'], line_search_fn=o['line_search_fn'])


def lbfgs_member(cfg, problem, pts, ref_X, ref_U, model, run_id, detector, start, nonfinite):
    """Continue one run with L-BFGS from `start` evaluations to its cap; returns (trace rows, info)."""
    cap, every = cfg['max_updates'], cfg['eval_every']
    params = list(model.parameters())
    opt = make_lbfgs(model, cfg['lbfgs'])
    closure, counter = counting_closure(problem, model, pts, start)
    rows, iterations, resets, stalled, empty = [], 0, 0, False, 0
    if nonfinite is not None:  # diverged during Adam: nothing to continue
        return rows, dict(completed_updates=start, lbfgs_iterations=0, lbfgs_resets=0, stalled=False,
                          nonfinite_step=nonfinite)
    last = [start]  # the Adam phase already checked step `start`

    def record():
        m = evaluate(problem, model, pts, ref_X, ref_U)
        values = {k: float(m[k][0]) for k in m}
        rows.append([run_id, counter['evals']] + [_finite(values[k]) for k in TRACE_FIELDS[2:]])
        detector.observe(counter['evals'], values['train_loss'], values['rel_l2'])
        last[0] = counter['evals']

    next_check = (start // every + 1) * every
    while nonfinite is None and counter['evals'] < cap:
        before = counter['evals']
        opt.step(closure)
        iterations += 1
        if counter['evals'] == before:
            # No line search was run: the L-BFGS direction was not a descent direction. Clear the
            # memory once (steepest descent next); a second empty iteration in a row means a stall.
            empty += 1
            if empty >= 2:
                stalled = True
                break
            opt.state.clear()
            resets += 1
            continue
        empty = 0
        if not bool(torch.isfinite(_flat([p.detach() for p in params])).all()):
            nonfinite = counter['evals']
            break
        if counter['evals'] >= next_check or counter['evals'] >= cap:
            record()
            next_check = (counter['evals'] // every + 1) * every
    if last[0] != counter['evals']:
        record()
    if nonfinite is None and rows and not all(v is not None for v in rows[-1][2:]):
        nonfinite = counter['evals']
    return rows, dict(completed_updates=counter['evals'], lbfgs_iterations=iterations, lbfgs_resets=resets,
                      stalled=stalled, nonfinite_step=nonfinite)


def _member_model(state, e, seed, cfg, problem, device):
    model = EnsembleMLP([seed], cfg['width'], cfg['depth'], problem.lower, problem.upper)
    dtype = dtype_of(cfg)
    if dtype != torch.float32:  # cast before loading, so float64 Adam weights are not rounded to float32
        model = model.to(dtype=dtype)
    sd = {k: (v[e:e + 1].clone() if k.startswith(('weights.', 'biases.')) else v) for k, v in state['model'].items()}
    model.load_state_dict(sd)
    return model.to(device)


def train_lbfgs_batch(cfg, directory):
    """Adam for cfg['adam_steps'] updates (vectorised), then L-BFGS per member to cfg['max_updates']."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    summary_file = directory / 'summary.json'
    if summary_file.exists():
        old = json.loads(summary_file.read_text(encoding='utf-8'))
        if old.get('status') == 'completed':
            if old['signature'] != signature(cfg) or old['max_updates'] != cfg['max_updates']:
                raise ValueError(f'Configuration collision at {directory}')
            return old
    S, cap = cfg['adam_steps'], cfg['max_updates']
    if not 0 < S < cap or S % cfg['eval_every']:
        raise ValueError('Need 0 < adam_steps < max_updates, on the evaluation grid')
    if cfg.get('resample_every') or cfg.get('lr_schedule', 'constant') != 'constant':
        raise ValueError('The L-BFGS stage supports fixed points and a constant Adam learning rate only')
    if cfg.get('loss_weighting', 'equal') != 'equal':
        raise ValueError('The L-BFGS stage supports equal loss weights only')
    device = device_for(cfg.get('device', 'auto'))
    atomic_json(directory / 'config.json', cfg)
    try:
        adam = train_batch(cfg, directory / 'adam', stop_after=S)
        state = torch.load(directory / 'adam' / 'checkpoint.pt', map_location='cpu', weights_only=False)
        if state['step'] != S:
            raise AssertionError(f'Adam phase ended at {state["step"]}, expected {S}')
        configure(cfg.get('cpu_threads', 4))
        problem = make_problem(cfg)
        dtype = dtype_of(cfg)
        pts = to_tensors(sample_points(problem, cfg['split_seed'], cfg['n_collocation'], cfg['n_initial'],
                                       cfg['n_boundary'], cfg['n_test_residual']), device, dtype)
        ref_X, ref_U = reference_points(problem)
        ref_X = torch.as_tensor(ref_X, dtype=dtype, device=device)
        ref_U = torch.as_tensor(ref_U, dtype=dtype, device=device)
        out = directory / 'lbfgs'
        out.mkdir(exist_ok=True)
        results = []
        for e, member in enumerate(cfg['members']):
            path = out / f"{member['run_id']}.json"
            if path.exists():
                results.append(json.loads(path.read_text(encoding='utf-8')))
                continue
            t0 = time.perf_counter()
            model = _member_model(state, e, member['init_seed'], cfg, problem, device)
            detector = PinnDetector(**state['detectors'][e])
            rows, info = lbfgs_member(cfg, problem, pts, ref_X, ref_U, model, member['run_id'], detector, S,
                                      state['nonfinite'][e])
            if device == 'cuda':
                torch.cuda.synchronize()
            trace = [r for r in state['trace'] if r[0] == member['run_id']] + rows
            errors = [r[-1] for r in trace if r[-1] is not None]
            res = dict(run_id=member['run_id'], init_seed=member['init_seed'], adam_steps=S,
                       success_time=detector.success_time, fit_time=detector.fit_time,
                       success_event=detector.success_time is not None, fit_event=detector.fit_time is not None,
                       relapsed=detector.relapsed, final_train_loss=trace[-1][2], final_test_residual=trace[-1][6],
                       final_rel_l2=trace[-1][7], min_rel_l2=min(errors) if errors else None,
                       seconds=time.perf_counter() - t0, **info, trace=trace)
            atomic_json(path, res)
            results.append(res)
        trace = [row for r in results for row in r['trace']]
        write_csv(directory / 'trace.csv', [dict(zip(TRACE_FIELDS, row)) for row in trace], TRACE_FIELDS)
        runs = [{k: v for k, v in r.items() if k != 'trace'} for r in results]
        lbfgs_seconds = sum(r['seconds'] for r in runs)
        summary = dict(batch_id=cfg['batch_id'], stage=cfg['stage'], status='completed', signature=signature(cfg),
                       pde=cfg['pde'], beta=cfg['beta'], split_seed=cfg['split_seed'], members=len(runs),
                       max_updates=cap, adam_steps=S, lbfgs=cfg['lbfgs'], device=device,
                       device_name=device_name(device), torch_version=torch.__version__,
                       adam_seconds=adam['elapsed_seconds'], lbfgs_seconds=lbfgs_seconds,
                       elapsed_seconds=adam['elapsed_seconds'] + lbfgs_seconds,
                       evaluations=sum(r['completed_updates'] for r in runs), runs=runs)
        atomic_json(summary_file, summary)
        return summary
    except Exception:
        (directory / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise


# ---------------------------------------------------------------- driver

def batch_done(name, batch_id):
    path = batch_dir(name, batch_id) / 'summary.json'
    return path.exists() and json.loads(path.read_text(encoding='utf-8')).get('status') == 'completed'


def record_protocol(name):
    """First start of a stage records config and code hashes; a later resume must match."""
    a = lbfgs_config()
    hashes = dict(lbfgs_config=sha_json(a), base_config=sha_json(base_config()),
                  **{f: sha(ROOT / f) for f in CODE_FILES})
    path = root() / 'protocol' / f'{name}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old['hashes'] != hashes:
            changed = sorted(k for k in hashes if old['hashes'].get(k) != hashes[k])
            raise ValueError(f'{name} started under different config/code: {changed}')
        return
    atomic_json(path, dict(stage=name, started_at_utc=now(), hashes=hashes, config=a, torch=torch.__version__,
                           device=device_name(device_for(os.environ.get('PINN_DEVICE', 'auto'))),
                           cpu_count=os.cpu_count(), **git_state()))


def pending_batches(names):
    out = []
    for name in names:
        for batch_id, g in batches(plan(name)).items():
            if not batch_done(name, batch_id):
                out.append((name, batch_id, g))
    return out


def claim(batch_id):
    locks = root() / 'locks'
    locks.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(locks / f'{batch_id}.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f'{os.getpid()} {now()}'.encode())
    os.close(fd)
    return True


def run(names, worker=0, workers=1):
    work = sorted(pending_batches(names), key=lambda w: (-len(w[2]) * w[2][0]['max_updates'], w[1]))
    print(f'WORKER {worker}/{workers}: {len(work)} pending batches', flush=True)
    started, done = time.monotonic(), 0
    for name, batch_id, g in work:
        if workers > 1 and not claim(batch_id):
            continue
        s = train_lbfgs_batch(batch_config(name, g), batch_dir(name, batch_id))
        done += 1
        ok = sum(r['success_event'] for r in s['runs'])
        print(f'[w{worker}] DONE {batch_id}: {ok}/{len(g)} succeeded; {s["elapsed_seconds"]:.0f}s; '
              f'{s["evaluations"] / max(s["elapsed_seconds"], 1e-9):.0f} evals/s '
              f'({done} by this worker; {time.monotonic() - started:.0f}s elapsed)', flush=True)


def run_all(names, parallel=False):
    for name in names:
        record_protocol(name)
    n = int(os.environ.get('PINN_WORKERS', os.cpu_count() or 1)) if parallel else 1
    if n <= 1:
        run(names)
    else:
        locks = root() / 'locks'
        if locks.exists():  # claims from an interrupted session; finished batches are skipped anyway
            for f in locks.glob('*.lock'):
                f.unlink()
        gpus = torch.cuda.device_count() if os.environ.get('PINN_DEVICE') == 'cuda' else 0
        print(f'Sharing {len(pending_batches(names))} pending batches between {n} workers', flush=True)
        procs = []
        for i in range(n):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % gpus) if gpus else '')
            procs.append(subprocess.Popen([sys.executable, '-m', 'pinn.lbfgs', 'worker', '--worker', str(i),
                                           '--workers', str(n), *names], env=env, cwd=str(ROOT)))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f'Worker exit codes {codes}')
    export()


def export(verify=True):
    """Merge batch summaries into lbfgs/run_summary.csv and lbfgs/attempt_summary.csv."""
    c = base_config()
    rows_out, attempts = [], []
    for name in STAGES:
        for batch_id, g in batches(plan(name)).items():
            directory = batch_dir(name, batch_id)
            path = directory / 'summary.json'
            summary = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
            runs = {r['run_id']: r for r in summary['runs']} if summary else {}
            traces = {}
            if verify and summary:
                for t in read_csv(directory / 'trace.csv'):
                    traces.setdefault(t['run_id'], []).append(t)
            for row in g:
                row = dict(row)
                result = runs.get(row['run_id'])
                if result is None:
                    row['status'] = 'pending'
                else:
                    row.update({k: result[k] for k in RESULT_FIELDS if k in result})
                    row.update(status='completed', device_name=summary['device_name'])
                    if traces:
                        again = endpoints(traces[row['run_id']], c['success_threshold'], c['fit_threshold'],
                                          c['consecutive'])
                        if again != (result['success_time'], result['fit_time'], result['relapsed']):
                            raise AssertionError(f"{row['run_id']}: detector differs from saved trace {again}")
                rows_out.append(row)
    for r in rows_out:
        for k in RESULT_FIELDS:
            v = r.get(k)
            r[k] = '' if v is None else str(v) if isinstance(v, bool) else v
    write_csv(root() / 'run_summary.csv', rows_out, FIELDS + RESULT_FIELDS)
    groups = {}
    for r in rows_out:
        if r['k'] != '':
            groups.setdefault((r['stage'], r['split_seed'], r['total_budget'], r['k'], r['attempt']), []).append(r)
    for (name, split, budget, k, attempt), g in groups.items():
        complete = len(g) == k and all(r['status'] == 'completed' for r in g)
        attempts.append(dict(stage=name, split_seed=split, total_budget=budget, k=k, attempt=attempt,
                             status='completed' if complete else 'pending',
                             success=str(any(r['success_event'] == 'True' for r in g)) if complete else '',
                             run_ids=';'.join(r['run_id'] for r in g)))
    if attempts:
        write_csv(root() / 'attempt_summary.csv', attempts, list(attempts[0]))
    status = dict(updated_at_utc=now())
    for name in STAGES:
        g = [r for r in rows_out if r['stage'] == name]
        status[name] = dict(planned=len(g), completed=sum(r['status'] == 'completed' for r in g),
                            successes=sum(r.get('success_event') == 'True' for r in g))
    atomic_json(root() / 'status.json', status)
    print(json.dumps(status, indent=1))
    return rows_out


# ---------------------------------------------------------------- pilot

def success_within(trace_steps, success_time, cap):
    """Would this run, stopped at `cap`, have succeeded? Its last check is the first one at or after cap."""
    if success_time is None:
        return False
    last = next((s for s in trace_steps if s >= cap), trace_steps[-1])
    return success_time <= last


def pilot_report(budgets=(4000, 8000, 12000, 20000), policies=(1, 2, 4)):
    """Single-run success curve from the pilot and the restart predictions it implies (prefix property)."""
    runs = []
    for batch_id, g in batches(plan('pilot')).items():
        directory = batch_dir('pilot', batch_id)
        s = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
        steps = {}
        for t in read_csv(directory / 'trace.csv'):
            steps.setdefault(t['run_id'], []).append(int(t['step']))
        for r in s['runs']:
            runs.append(dict(r, steps=sorted(steps[r['run_id']])))
    n = len(runs)

    def F(t):
        return sum(success_within(r['steps'], r['success_time'], t) for r in runs) / n

    grid = list(range(1000, 20001, 1000))
    curve = {t: F(t) for t in grid}
    hazard = {}
    for a, b in zip(grid[:-1], grid[1:]):
        hazard[f'{a}-{b}'] = (curve[b] - curve[a]) / (1 - curve[a]) if curve[a] < 1 else None
    pred = {B: {k: 1 - (1 - F(B // k)) ** k for k in policies} for B in budgets}
    finals = sorted(number(r['final_rel_l2']) if r['final_rel_l2'] is not None else math.inf for r in runs)
    report = dict(runs=n, successes=sum(r['success_event'] for r in runs),
                  stalled=sum(r['stalled'] for r in runs), nonfinite=sum(r['nonfinite_step'] is not None for r in runs),
                  success_times=sorted(r['success_time'] for r in runs if r['success_time'] is not None),
                  median_final_rel_l2=float(np.median(finals)), curve=curve, hazard_per_1000=hazard,
                  predicted_attempt_success=pred,
                  evals_per_second=sum(r['completed_updates'] - r['adam_steps'] for r in runs)
                  / sum(r['seconds'] for r in runs))
    atomic_json(root() / 'pilot_report.json', {k: ({str(a): b for a, b in v.items()} if isinstance(v, dict) else v)
                                               for k, v in report.items()})
    print(f"pilot: {report['successes']}/{n} succeeded by 20,000; stalled {report['stalled']}; "
          f"non-finite {report['nonfinite']}; median final error {report['median_final_rel_l2']:.4f}; "
          f"{report['evals_per_second']:.0f} L-BFGS evals/s per worker")
    print('success times:', report['success_times'])
    print('F(t):', {t: round(v, 3) for t, v in curve.items()})
    print('hazard per 1,000 evaluations:', {k: None if v is None else round(v, 3) for k, v in hazard.items()})
    for B, p in pred.items():
        print(f'B={B}: predicted attempt success', {k: round(v, 3) for k, v in p.items()})
    return report


# ---------------------------------------------------------------- smoke test

def smoke():
    """Tiny end-to-end run of both stages on the CPU in a throwaway directory."""
    global CONFIG
    a = lbfgs_config()
    a['adam_steps'] = 100
    a['stages']['pilot'].update(cap=600, runs_per_split=2)
    a['stages']['lbfgs'].update(budget=1200, attempts_per_cell=1)
    a['stages']['lbfgs7200'].update(budget=1200, attempts_per_cell=1)
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / 'lbfgs.json'
        cfg_path.write_text(json.dumps(a), encoding='utf-8')
        old_cfg, old_data = CONFIG, os.environ.get('PINN_DATA')
        CONFIG = cfg_path
        os.environ.update(PINN_DATA=str(Path(tmp) / 'data'), PINN_DEVICE='cpu')
        try:
            for name in STAGES:
                for batch_id, g in list(batches(plan(name)).items())[:2]:
                    s = train_lbfgs_batch(batch_config(name, g), batch_dir(name, batch_id))
                    print(f"{batch_id}: {s['status']}, {s['evaluations']} evaluations, final rel L2 "
                          f"{[round(r['final_rel_l2'], 3) for r in s['runs']]}")
        finally:
            CONFIG = old_cfg
            if old_data is None:
                os.environ.pop('PINN_DATA', None)
            else:
                os.environ['PINN_DATA'] = old_data
    print('L-BFGS smoke test passed.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'worker', 'export', 'plan', 'smoke', 'pilot-report'])
    p.add_argument('stages', nargs='*', default=['lbfgs'])
    p.add_argument('--parallel', action='store_true', help='one worker process per CPU core (PINN_WORKERS)')
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    bad = [s for s in a.stages if s not in STAGES]
    if bad:
        p.error(f'unknown stages {bad}')
    if a.command == 'run':
        run_all(a.stages, a.parallel)
    elif a.command == 'worker':
        run(a.stages, a.worker, a.workers)
    elif a.command == 'export':
        export()
    elif a.command == 'pilot-report':
        pilot_report()
    elif a.command == 'plan':
        all_seeds_disjoint()
        for name in a.stages:
            rows = plan(name)
            g = batches(rows)
            print(f'{name}: {len(rows)} runs in {len(g)} batches, '
                  f'{sum(int(r["max_updates"]) for r in rows):,} evaluations, seeds '
                  f'{rows[0]["init_seed"]}-{rows[-1]["init_seed"]}')
    else:
        smoke()


if __name__ == '__main__':
    main()
