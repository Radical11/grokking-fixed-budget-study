"""Resumable PINN fixed-budget restart study.

Stages, in order:
  explore    beta sweep on split 1 (pre-registered candidates, 20 runs each, calibration cap)
  choose     apply the pre-registered rule to pick beta and the two budgets (--write saves it)
  calibrate  30 runs per split at the chosen beta, trained to the calibration cap
  freeze     freeze completion curves and predicted policy success 1-(1-F(B/k))^k
  validate   budgets x k in {1,2,4} x 30 attempts x 3 splits; attempt succeeds if any run does
  grok       weight decay x collocation count sweep with long caps (delayed-generalisation check)
  benchmark  vectorised ensemble throughput vs ensemble size (GPU timing arm)
  export / status / smoke

Data goes to $PINN_DATA (default data/pinn) so Colab can write to Google Drive.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from .ensemble import atomic_json, configure, device_for, device_name, pinn_losses, train_batch
from .protocol import endpoints

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'pinn_study.json'
CODE_FILES = ('pinn/ensemble.py', 'pinn/model.py', 'pinn/pde.py', 'pinn/protocol.py', 'pinn/sampling.py', 'pinn/study.py')
COHORTS = ('explore', 'calibration', 'validation', 'grok')
FIELDS = ['run_id', 'cohort', 'split_seed', 'beta', 'weight_decay', 'n_collocation', 'init_seed', 'max_updates',
          'total_budget', 'k', 'attempt', 'component', 'batch_id']
RESULT_FIELDS = ['status', 'completed_updates', 'success_time', 'success_event', 'fit_time', 'fit_event', 'delay',
                 'relapsed', 'nonfinite_step', 'final_rel_l2', 'min_rel_l2', 'final_train_loss', 'final_test_residual',
                 'batch_members', 'batch_elapsed_seconds', 'device_name']
BATCH_KEYS = ('pde', 'nu', 'n_initial', 'n_boundary', 'n_test_residual', 'width', 'depth', 'learning_rate', 'betas',
              'eval_every', 'checkpoint_every', 'success_threshold', 'fit_threshold', 'consecutive', 'device', 'cpu_threads')
RUNTIME_KEYS = ('device', 'cpu_threads')


def now():
    return datetime.now(timezone.utc).isoformat()


def data_dir():
    return Path(os.environ.get('PINN_DATA', ROOT / 'data' / 'pinn'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def git_state():
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(['git', 'status', '--porcelain', '--', 'pinn', 'configs'], cwd=ROOT, text=True).strip())
        return dict(git_commit=commit, uncommitted_changes=dirty)
    except (OSError, subprocess.CalledProcessError):
        return dict(git_commit='unknown', uncommitted_changes=None)


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- configuration

def load():
    """Repository config plus the beta/budget choice saved by `choose --write` (if any)."""
    c = json.loads(CONFIG.read_text(encoding='utf-8'))
    chosen = data_dir() / 'chosen.json'
    if chosen.exists():
        ch = json.loads(chosen.read_text(encoding='utf-8'))
        for key in ('beta', 'budgets'):
            if c[key] is not None and c[key] != ch[key]:
                raise ValueError(f'configs/pinn_study.json {key}={c[key]} conflicts with {chosen}: {ch[key]}')
            c[key] = ch[key]
    return c


def require_chosen(c):
    if c['beta'] is None or c['budgets'] is None:
        raise ValueError('beta and budgets are not chosen yet: run explore, then `choose --write`.')
    step = math.lcm(*c['policies']) * c['eval_every']
    for budget in c['budgets']:
        if budget % step or budget > c['calibration_cap']:
            raise ValueError(f'Budget {budget} must be a multiple of {step} and <= the calibration cap.')


def protocol_hashes(c):
    science = {k: v for k, v in c.items() if k not in RUNTIME_KEYS}
    return dict(config=sha_json(science), **{name: sha(ROOT / name) for name in CODE_FILES})


def record_protocol(c, cohort, allow_change=False):
    """First start of a stage records config/code hashes; later resumes must match."""
    path = data_dir() / 'protocol' / f'{cohort}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    hashes = protocol_hashes(c)
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old['hashes'] != hashes:
            changed = sorted(k for k in hashes if old['hashes'].get(k) != hashes[k])
            if not allow_change:
                raise ValueError(f'{cohort} started under different config/code ({changed}). '
                                 'Use --allow-change only for documented technical fixes.')
            old.setdefault('changes', []).append(dict(at_utc=now(), changed=changed, hashes=hashes, **git_state()))
            atomic_json(path, old)
    else:
        atomic_json(path, dict(stage=cohort, started_at_utc=now(), hashes=hashes, config=c, **git_state()))


# ---------------------------------------------------------------- seed manifest

def plan(c, cohort):
    rows, seed = [], c['seed_starts'][cohort]

    def add(**kw):
        nonlocal seed
        row = dict(cohort=cohort, weight_decay=c['weight_decay'], n_collocation=c['n_collocation'],
                   total_budget='', k='', attempt='', component='')
        row.update(kw)
        row['init_seed'] = seed
        seed += 1
        rows.append(row)

    first = c['split_seeds'][0]
    if cohort == 'explore':
        for beta in c['beta_candidates']:
            for r in range(c['explore_per_beta']):
                add(run_id=f'exp_b{beta:g}_r{r:02d}', split_seed=first, beta=beta, max_updates=c['calibration_cap'])
    else:
        require_chosen(c)
        beta = c['beta']
        if cohort == 'calibration':
            for split in c['split_seeds']:
                for r in range(c['calibration_per_split']):
                    add(run_id=f'cal_s{split}_r{r:02d}', split_seed=split, beta=beta, max_updates=c['calibration_cap'])
        elif cohort == 'validation':
            for split in c['split_seeds']:
                for budget in c['budgets']:
                    for k in c['policies']:
                        for attempt in range(c['attempts_per_cell']):
                            for j in range(k):
                                add(run_id=f'val_s{split}_b{budget}_k{k}_a{attempt:02d}_j{j}', split_seed=split, beta=beta,
                                    max_updates=budget // k, total_budget=budget, k=k, attempt=attempt, component=j)
        elif cohort == 'grok':
            for ncol in c['grok_collocation']:
                for wd in c['grok_weight_decays']:
                    for r in range(c['grok_seeds_per_cell']):
                        add(run_id=f'grok_n{ncol}_w{wd:g}_r{r:02d}', split_seed=first, beta=beta, weight_decay=wd,
                            n_collocation=ncol, max_updates=c['grok_cap'])
        else:
            raise ValueError(cohort)
    if len({r['run_id'] for r in rows}) != len(rows):
        raise AssertionError('Duplicate run IDs')
    # Batch runs that differ only by init seed, in manifest order, up to max_members_per_batch.
    groups = {}
    for r in rows:
        groups.setdefault((r['split_seed'], r['beta'], r['weight_decay'], r['n_collocation'], r['max_updates']), []).append(r)
    for (split, beta, wd, ncol, cap), g in groups.items():
        size = c['max_members_per_batch']
        for chunk in range(0, len(g), size):
            for r in g[chunk:chunk + size]:
                r['batch_id'] = f'{cohort}_s{split}_b{beta:g}_w{wd:g}_n{ncol}_u{cap}_c{chunk // size}'
    return rows


def batches(rows):
    out = {}
    for r in rows:
        out.setdefault(r['batch_id'], []).append(r)
    return out


def batch_config(c, rows):
    r0 = rows[0]
    cfg = {k: c[k] for k in BATCH_KEYS}
    cfg.update(version=c['version'], batch_id=r0['batch_id'], stage=r0['cohort'], beta=r0['beta'],
               split_seed=r0['split_seed'], weight_decay=r0['weight_decay'], n_collocation=r0['n_collocation'],
               max_updates=r0['max_updates'], members=[dict(run_id=r['run_id'], init_seed=r['init_seed']) for r in rows])
    return cfg


def batch_dir(cohort, batch_id):
    return data_dir() / 'runs' / cohort / batch_id


def batch_done(cohort, batch_id, cap):
    path = batch_dir(cohort, batch_id) / 'summary.json'
    if not path.exists():
        return False
    s = json.loads(path.read_text(encoding='utf-8'))
    return s.get('status') == 'completed' and s.get('completed_updates', 0) >= cap


# ---------------------------------------------------------------- stages

def run_stage(cohort, max_batches=None, allow_change=False):
    c = load()
    rows = plan(c, cohort)
    if cohort == 'validation':
        verify_freeze(c)
    record_protocol(c, cohort, allow_change)
    groups = batches(rows)
    pending = [(b, g) for b, g in groups.items() if not batch_done(cohort, b, g[0]['max_updates'])]
    device = device_for(c['device'])
    print(f'STAGE {cohort}: {len(rows)} runs, {len(groups)} batches, {len(pending)} pending, '
          f'{sum(len(g) * g[0]["max_updates"] for _, g in pending):,} run-updates to do on {device_name(device)}', flush=True)
    started = time.monotonic()
    for i, (batch_id, g) in enumerate(pending[:max_batches]):
        s = train_batch(batch_config(c, g), batch_dir(cohort, batch_id))
        ok = sum(r['success_event'] for r in s['runs'])
        print(f'DONE {batch_id}: {ok}/{len(g)} succeeded; {s["elapsed_seconds"]:.0f}s; '
              f'{s["member_updates_per_second"]:.0f} run-updates/s ({i + 1}/{len(pending)}; '
              f'{time.monotonic() - started:.0f}s elapsed)', flush=True)
    aggregate()


def explore_table(c, rows):
    table = []
    for beta in c['beta_candidates']:
        g = [r for r in rows if float(r['beta']) == float(beta)]
        times = sorted(int(r['success_time']) for r in g if r['success_event'] == 'True')
        table.append(dict(beta=beta, n=len(g), successes=len(times), success_fraction=len(times) / len(g),
                          median_success_time=times[len(times) // 2] if times else None))
    return table


def choose(write=False):
    """Pre-registered rule: the largest candidate beta whose explore success fraction by the
    calibration cap is >= choose_min_success; budgets are cap/2 and cap (rounded down to a
    multiple of lcm(policies) * eval_every)."""
    c = json.loads(CONFIG.read_text(encoding='utf-8'))
    rows = [r for r in aggregate() if r['cohort'] == 'explore']
    if not rows or any(r['status'] != 'completed' for r in rows):
        raise ValueError('Finish the explore stage first.')
    table = explore_table(c, rows)
    for t in table:
        print(f"beta={t['beta']:>5g}: {t['successes']:>2}/{t['n']} succeeded by {c['calibration_cap']} updates; "
              f"median success time {t['median_success_time']}")
    eligible = [t for t in table if t['success_fraction'] >= c['choose_min_success']]
    pick = max(eligible, key=lambda t: t['beta']) if eligible else min(table, key=lambda t: t['beta'])
    step = math.lcm(*c['policies']) * c['eval_every']
    cap = c['calibration_cap']
    budgets = [cap // 2 // step * step, cap // step * step]
    print(f"CHOICE beta={pick['beta']:g} (explore success {pick['success_fraction']:.2f}); budgets={budgets}")
    if not eligible:
        print('WARNING: no candidate reached the minimum success fraction; add easier betas or raise the cap.')
    if pick['success_fraction'] > 0.9:
        print('WARNING: chosen beta almost always succeeds; restarts cannot be compared. Add harder betas.')
    if write:
        path = data_dir() / 'chosen.json'
        if path.exists():
            old = json.loads(path.read_text(encoding='utf-8'))
            if (old['beta'], old['budgets']) != (pick['beta'], budgets):
                raise ValueError(f'{path} already records a different choice.')
        else:
            atomic_json(path, dict(beta=pick['beta'], budgets=budgets, chosen_at_utc=now(), rule=choose.__doc__.strip(),
                                   explore_table=table, **git_state()))
            print(f'Wrote {path}')
    return pick['beta'], budgets


def calibration_inputs(c):
    rows = [r for r in aggregate() if r['cohort'] == 'calibration']
    expected = len(c['split_seeds']) * c['calibration_per_split']
    if len(rows) != expected or any(r['status'] != 'completed' for r in rows):
        raise ValueError(f'Finish all {expected} calibration runs before freezing.')
    return rows


def predictions(c, rows):
    out = []
    for split in c['split_seeds']:
        g = [r for r in rows if int(r['split_seed']) == split]
        for budget in c['budgets']:
            for k in c['policies']:
                per_run = budget // k
                hits = sum(r['success_event'] == 'True' and int(r['success_time']) <= per_run for r in g)
                f = hits / len(g)
                out.append(dict(split_seed=split, total_budget=budget, k=k, per_run_budget=per_run, calibration_n=len(g),
                                single_successes=hits, single_probability=f, predicted_success=1 - (1 - f) ** k))
    return out


def freeze():
    c = load()
    require_chosen(c)
    rows = calibration_inputs(c)
    preds = predictions(c, rows)
    record, csv_path = data_dir() / 'calibration_freeze.json', data_dir() / 'frozen_predictions.csv'
    traces = {f'runs/calibration/{b}/trace.csv': sha(batch_dir('calibration', b) / 'trace.csv') for b in batches(rows)}
    if record.exists():
        verify_freeze(c)
        return record
    if (data_dir() / 'runs' / 'validation').exists():
        raise ValueError('Validation already started without a prediction freeze.')
    write_csv(csv_path, preds, list(preds[0]))
    atomic_json(record, dict(frozen_at_utc=now(), predictions_sha256=sha(csv_path), protocol=protocol_hashes(c),
                             calibration_traces=traces, **git_state()))
    print(f'Froze {len(preds)} predictions in {csv_path}')
    return record


def verify_freeze(c):
    record, csv_path = data_dir() / 'calibration_freeze.json', data_dir() / 'frozen_predictions.csv'
    if not record.exists():
        raise ValueError('Run `freeze` after calibration and before validation.')
    r = json.loads(record.read_text(encoding='utf-8'))
    if sha(csv_path) != r['predictions_sha256']:
        raise ValueError('Frozen predictions changed.')
    if r['protocol']['config'] != protocol_hashes(c)['config']:
        raise ValueError('Study config changed after the freeze.')
    for name, digest in r['calibration_traces'].items():
        if sha(data_dir() / name) != digest:
            raise ValueError(f'Calibration trace changed after the freeze: {name}')


# ---------------------------------------------------------------- aggregation

def aggregate(verify=True):
    """Merge batch summaries into data/pinn/run_summary.csv and attempt_summary.csv."""
    c = load()
    chosen = c['beta'] is not None and c['budgets'] is not None
    all_rows = []
    for cohort in COHORTS:
        if cohort != 'explore' and not chosen:
            continue
        rows = plan(c, cohort)
        for batch_id, g in batches(rows).items():
            directory = batch_dir(cohort, batch_id)
            summary = json.loads((directory / 'summary.json').read_text(encoding='utf-8')) if (directory / 'summary.json').exists() else None
            runs = {r['run_id']: r for r in summary.get('runs', [])} if summary else {}
            traces = {}
            if verify and summary and summary.get('status') == 'completed':
                for t in read_csv(directory / 'trace.csv'):
                    traces.setdefault(t['run_id'], []).append(t)
            for row in g:
                result = runs.get(row['run_id'])
                if summary is None:
                    row.update(status='pending')
                elif result is None:
                    row.update(status=summary.get('status', 'failed'), completed_updates=summary.get('completed_updates', 0))
                else:
                    row.update({k: result[k] for k in ('completed_updates', 'success_time', 'success_event', 'fit_time',
                                                       'fit_event', 'relapsed', 'nonfinite_step', 'final_rel_l2',
                                                       'min_rel_l2', 'final_train_loss', 'final_test_residual')})
                    row.update(status=summary['status'], batch_members=summary['members'],
                               batch_elapsed_seconds=summary['elapsed_seconds'], device_name=summary['device_name'])
                    if row['success_time'] is not None and row['fit_time'] is not None:
                        row['delay'] = row['success_time'] - row['fit_time']
                    if traces:
                        again = endpoints(traces[row['run_id']], c['success_threshold'], c['fit_threshold'], c['consecutive'])
                        if again != (result['success_time'], result['fit_time'], result['relapsed']):
                            raise AssertionError(f"{row['run_id']}: detector differs from saved trace {again}")
                all_rows.append(row)
    for r in all_rows:  # CSV-friendly booleans/blanks, same convention as the grokking study
        for k in RESULT_FIELDS:
            v = r.get(k)
            r[k] = '' if v is None else str(v) if isinstance(v, bool) else v
    write_csv(data_dir() / 'run_summary.csv', all_rows, FIELDS + RESULT_FIELDS)
    attempts = []
    groups = {}
    for r in all_rows:
        if r['cohort'] == 'validation':
            groups.setdefault((r['split_seed'], r['total_budget'], r['k'], r['attempt']), []).append(r)
    for (split, budget, k, attempt), g in groups.items():
        complete = len(g) == k and all(r['status'] == 'completed' for r in g)
        attempts.append(dict(split_seed=split, total_budget=budget, k=k, attempt=attempt,
                             status='completed' if complete else 'pending',
                             allocated_updates=sum(int(r['max_updates']) for r in g),
                             completed_updates=sum(int(r.get('completed_updates') or 0) for r in g),
                             success=str(any(r['success_event'] == 'True' for r in g)) if complete else '',
                             best_final_rel_l2=min((float(r['final_rel_l2']) for r in g if r['final_rel_l2'] != ''), default='') if complete else '',
                             run_ids=';'.join(r['run_id'] for r in g)))
    if attempts:
        write_csv(data_dir() / 'attempt_summary.csv', attempts, list(attempts[0]))
    status = dict(updated_at_utc=now(), beta=c['beta'], budgets=c['budgets'])
    for cohort in COHORTS:
        g = [r for r in all_rows if r['cohort'] == cohort]
        status[cohort] = dict(planned=len(g), completed=sum(r['status'] == 'completed' for r in g),
                              successes=sum(r.get('success_event') == 'True' for r in g))
    status['validation_attempts'] = dict(planned=len(attempts), completed=sum(a['status'] == 'completed' for a in attempts))
    atomic_json(data_dir() / 'status.json', status)
    return all_rows


def status():
    aggregate(verify=False)
    print((data_dir() / 'status.json').read_text(encoding='utf-8'))
    for p in sorted((data_dir() / 'runs').glob('*/*/progress.json')):
        s = p.with_name('summary.json')
        if not s.exists() or json.loads(s.read_text(encoding='utf-8')).get('status') != 'completed':
            print(p.parent.name, p.read_text(encoding='utf-8'))


# ---------------------------------------------------------------- GPU timing and smoke test

def benchmark(steps=None, sizes=None):
    """Run-updates per second for one vectorised ensemble of E independent PINNs."""
    import torch
    from .model import EnsembleMLP
    from .pde import Advection
    from .sampling import sample_points, to_tensors
    c = load()
    device = device_for(c['device'])
    configure(c['cpu_threads'])
    steps = steps or c['benchmark_steps']
    problem = Advection(c['beta'] or c['beta_candidates'][-1])
    pts = to_tensors(sample_points(problem, c['split_seeds'][0], c['n_collocation'], c['n_initial'],
                                   c['n_boundary'], c['n_test_residual']), device)
    rows = []
    for E in sizes or c['benchmark_sizes']:
        model = EnsembleMLP(range(E), c['width'], c['depth'], problem.lower, problem.upper).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'], betas=tuple(c['betas']), weight_decay=0.0, foreach=False)

        def step():
            opt.zero_grad(set_to_none=True)
            res, ic, bc = pinn_losses(problem, model, pts)
            (res + ic + bc).sum().backward()
            opt.step()

        for _ in range(10):
            step()
        if device == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            step()
        if device == 'cuda':
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        rows.append(dict(device=device, device_name=device_name(device), torch_version=torch.__version__, members=E,
                         steps=steps, seconds=seconds, seconds_per_step=seconds / steps,
                         member_updates_per_second=E * steps / seconds))
        print(f"E={E:>4}: {seconds / steps * 1e3:8.2f} ms/step, {E * steps / seconds:10.0f} run-updates/s", flush=True)
    base = next((r for r in rows if r['members'] == 1), rows[0])
    for r in rows:
        r['speedup_vs_one_at_a_time'] = r['member_updates_per_second'] / base['member_updates_per_second']
    path = data_dir() / f'benchmark_{device}.csv'
    write_csv(path, rows, list(rows[0]))
    print(f'Wrote {path}')
    return rows


def smoke(device=None):
    """Tiny end-to-end check (both PDEs, resume, detector) in a throwaway directory."""
    c = load()
    with tempfile.TemporaryDirectory() as tmp:
        for pde in ('advection', 'burgers'):
            cfg = {k: c[k] for k in BATCH_KEYS}
            cfg.update(pde=pde, device=device or c['device'], version='smoke', batch_id=f'smoke_{pde}', stage='smoke',
                       beta=10, split_seed=c['split_seeds'][0], weight_decay=0.0, n_collocation=500, max_updates=300,
                       eval_every=50, checkpoint_every=100, members=[dict(run_id=f'{pde}_{i}', init_seed=i) for i in range(3)])
            t0 = time.perf_counter()
            train_batch(cfg, Path(tmp) / pde, stop_after=200)
            s = train_batch(cfg, Path(tmp) / pde)
            print(f"{pde}: {s['status']} on {s['device_name']} in {time.perf_counter() - t0:.1f}s; "
                  f"final rel L2 {[round(r['final_rel_l2'], 3) for r in s['runs']]}", flush=True)
    print('Smoke test passed.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['explore', 'choose', 'calibrate', 'freeze', 'validate', 'grok', 'benchmark',
                                     'export', 'status', 'smoke', 'all'])
    p.add_argument('--write', action='store_true', help='choose: save the choice to $PINN_DATA/chosen.json')
    p.add_argument('--max-batches', type=int, default=None)
    p.add_argument('--steps', type=int, default=None, help='benchmark: timed steps per ensemble size')
    p.add_argument('--allow-change', action='store_true', help='resume a stage after a documented code fix')
    a = p.parse_args()
    stage = {'calibrate': 'calibration', 'validate': 'validation'}.get(a.stage, a.stage)
    if stage in COHORTS:
        run_stage(stage, a.max_batches, a.allow_change)
    elif stage == 'choose':
        choose(a.write)
    elif stage == 'freeze':
        freeze()
    elif stage == 'benchmark':
        benchmark(a.steps)
    elif stage == 'export':
        aggregate()
    elif stage == 'status':
        status()
    elif stage == 'smoke':
        smoke()
    else:
        run_stage('explore')
        choose(write=True)
        run_stage('calibration')
        freeze()
        run_stage('validation')
        run_stage('grok')
        benchmark()


if __name__ == '__main__':
    main()
