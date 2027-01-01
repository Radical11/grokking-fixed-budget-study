"""Exploratory follow-up experiments (addendum to the pre-specified PINN study).

Specified on 9 Dec 2026, after the validation results were known (docs/PINN_ADDENDUM.md).
Settings: configs/pinn_addendum.json on top of configs/pinn_study.json. Data goes to
$PINN_DATA/addendum so the original, frozen study data is never touched.

Stages:
  decay      advection beta=20, cosine learning-rate decay fitted to each run's cap,
             B=20,000, k in {1,2,4}, 30 attempts x 3 splits
  budget40k  advection beta=20, constant learning rate, B=40,000, k in {1,2,4}, 30 attempts x 3 splits
  burgers    viscous Burgers (nu=0.01/pi), 10,000 collocation points, constant learning rate,
             30 runs x 3 splits to 40,000 updates;
             restart policies are evaluated from the completion curve (prefix property)

    python -m pinn.addendum run decay budget40k burgers [--parallel-gpus]
    python -m pinn.addendum export
    python -m pinn.addendum smoke
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .ensemble import atomic_json, device_for, device_name, train_batch
from .protocol import endpoints
from .study import BATCH_KEYS, ROOT, data_dir, git_state, now, read_csv, sha, sha_json, write_csv

ADDENDUM_CONFIG = Path(os.environ.get('PINN_ADDENDUM_CONFIG', ROOT / 'configs' / 'pinn_addendum.json'))
STAGES = ('decay', 'budget40k', 'burgers')
PREFIX = {'decay': 'dec', 'budget40k': 'b40', 'burgers': 'bur'}
CODE_FILES = ('pinn/ensemble.py', 'pinn/model.py', 'pinn/pde.py', 'pinn/protocol.py', 'pinn/sampling.py',
              'pinn/study.py', 'pinn/addendum.py')
FIELDS = ['run_id', 'stage', 'pde', 'lr_schedule', 'split_seed', 'init_seed', 'max_updates', 'total_budget', 'k',
          'attempt', 'component', 'batch_id']
RESULT_FIELDS = ['status', 'completed_updates', 'success_time', 'success_event', 'fit_time', 'fit_event', 'relapsed',
                 'nonfinite_step', 'final_rel_l2', 'min_rel_l2', 'final_train_loss', 'final_test_residual',
                 'batch_members', 'batch_elapsed_seconds', 'device_name']
# Relative cost of one update (Burgers needs a second derivative); used only to balance GPUs.
COST = {'advection': 1.0, 'burgers': 8.0}  # Burgers: second derivative and 10x the collocation points


def root():
    return data_dir() / 'addendum'


def base_config():
    return json.loads((ROOT / 'configs' / 'pinn_study.json').read_text(encoding='utf-8'))


def addendum_config():
    return json.loads(ADDENDUM_CONFIG.read_text(encoding='utf-8'))


def plan(name, c=None, a=None):
    c, a = c or base_config(), a or addendum_config()
    s = a['stages'][name]
    seed, rows = s['seed_start'], []

    def add(**kw):
        nonlocal seed
        row = dict(stage=name, pde=s['pde'], lr_schedule=s['lr_schedule'], total_budget='', k='', attempt='',
                   component='', init_seed=seed)
        row.update(kw)
        seed += 1
        rows.append(row)

    for split in c['split_seeds']:
        if 'policies' in s:
            B = s['budget']
            for k in s['policies']:
                if B % (k * c['eval_every']):
                    raise ValueError(f'{name}: budget {B} is not divisible into {k} runs on the evaluation grid')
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
    size = c['max_members_per_batch']
    for (split, cap), g in groups.items():
        for chunk in range(0, len(g), size):
            for r in g[chunk:chunk + size]:
                r['batch_id'] = f'{name}_s{split}_u{cap}_c{chunk // size}'
    return rows


def all_seeds_disjoint(c=None, a=None):
    """Addendum seeds must not overlap each other or the original study's seed ranges."""
    c, a = c or base_config(), a or addendum_config()
    seen = set()
    for name in STAGES:
        seeds = {r['init_seed'] for r in plan(name, c, a)}
        if seen & seeds:
            raise AssertionError(f'{name}: init seeds overlap another addendum stage')
        seen |= seeds
    original_max = max(c['seed_starts'].values()) + 2000  # grok stage used 600000-600079
    if min(seen) < original_max:
        raise AssertionError('Addendum seeds overlap the original study')
    return True


def batches(rows):
    out = {}
    for r in rows:
        out.setdefault(r['batch_id'], []).append(r)
    return out


def batch_config(name, g, c=None, a=None):
    c, a = c or base_config(), a or addendum_config()
    s = a['stages'][name]
    r0 = g[0]
    cfg = {k: c[k] for k in BATCH_KEYS}
    cfg.update(device=os.environ.get('PINN_DEVICE', c['device']), version=a['version'], batch_id=r0['batch_id'],
               stage=name, pde=s['pde'], beta=a['beta'] if s['pde'] == 'advection' else None,
               split_seed=r0['split_seed'], weight_decay=0.0, n_collocation=s.get('n_collocation', c['n_collocation']),
               max_updates=r0['max_updates'], members=[dict(run_id=r['run_id'], init_seed=r['init_seed']) for r in g])
    if s['pde'] == 'burgers':
        cfg['nu'] = s['nu']
    if s['lr_schedule'] != 'constant':
        cfg.update(lr_schedule=s['lr_schedule'], lr_horizon=r0['max_updates'])
    return cfg


def batch_dir(name, batch_id):
    return root() / 'runs' / name / batch_id


def batch_done(name, batch_id, cap):
    path = batch_dir(name, batch_id) / 'summary.json'
    if not path.exists():
        return False
    s = json.loads(path.read_text(encoding='utf-8'))
    return s.get('status') == 'completed' and s.get('completed_updates', 0) >= cap


def record_protocol(name):
    """First start of a stage records the config and code hashes; a later resume must match."""
    a = addendum_config()
    hashes = dict(addendum_config=sha_json(a), base_config=sha_json(base_config()),
                  **{f: sha(ROOT / f) for f in CODE_FILES})
    path = root() / 'protocol' / f'{name}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old['hashes'] != hashes:
            changed = sorted(k for k in hashes if old['hashes'].get(k) != hashes[k])
            raise ValueError(f'{name} started under different config/code: {changed}')
        return
    import torch
    atomic_json(path, dict(stage=name, started_at_utc=now(), hashes=hashes, addendum=a, torch=torch.__version__,
                           cuda=torch.version.cuda, device=device_name(device_for(os.environ.get('PINN_DEVICE', 'auto'))),
                           **git_state()))


def pending_batches(names):
    out = []
    for name in names:
        for batch_id, g in batches(plan(name)).items():
            if not batch_done(name, batch_id, g[0]['max_updates']):
                out.append((name, batch_id, g))
    return out


def cost(g):
    return len(g) * g[0]['max_updates'] * COST[g[0]['pde']]


def claim(batch_id):
    """Atomically claim a batch for this worker (dynamic queue shared by the GPU workers)."""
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
    """Train pending batches, most expensive first. With several workers each batch is claimed once."""
    work = sorted(pending_batches(names), key=lambda w: (-cost(w[2]), w[1]))
    device = device_for(os.environ.get('PINN_DEVICE', 'auto'))
    print(f'WORKER {worker}/{workers} on {device_name(device)}: {len(work)} pending batches in the queue', flush=True)
    started, done = time.monotonic(), 0
    for name, batch_id, g in work:
        if workers > 1 and not claim(batch_id):
            continue
        s = train_batch(batch_config(name, g), batch_dir(name, batch_id))
        done += 1
        ok = sum(r['success_event'] for r in s['runs'])
        print(f'[w{worker}] DONE {batch_id}: {ok}/{len(g)} succeeded; {s["elapsed_seconds"]:.0f}s; '
              f'{s["member_updates_per_second"]:.0f} run-updates/s ({done} by this worker; '
              f'{time.monotonic() - started:.0f}s elapsed)', flush=True)


def run_all(names, parallel_gpus=False):
    for name in names:
        record_protocol(name)
    import torch
    n = int(os.environ.get('PINN_WORKERS', torch.cuda.device_count())) if parallel_gpus else 1
    if n <= 1:
        run(names)
    else:
        work = pending_batches(names)
        locks = root() / 'locks'
        if locks.exists():  # claims from an interrupted session; finished batches are skipped anyway
            for f in locks.glob('*.lock'):
                f.unlink()
        print(f'Sharing {len(work)} pending batches between {n} GPU workers', flush=True)
        procs = []
        for i in range(n):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
            procs.append(subprocess.Popen([sys.executable, '-m', 'pinn.addendum', 'worker', '--worker', str(i),
                                           '--workers', str(n), *names], env=env, cwd=str(ROOT)))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f'Worker exit codes {codes}')
    export()


def export(verify=True):
    """Merge batch summaries into addendum/run_summary.csv and addendum/attempt_summary.csv."""
    c = base_config()
    rows_out, attempts = [], []
    for name in STAGES:
        for batch_id, g in batches(plan(name)).items():
            directory = batch_dir(name, batch_id)
            path = directory / 'summary.json'
            summary = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
            runs = {r['run_id']: r for r in summary.get('runs', [])} if summary else {}
            traces = {}
            if verify and summary and summary.get('status') == 'completed':
                for t in read_csv(directory / 'trace.csv'):
                    traces.setdefault(t['run_id'], []).append(t)
            for row in g:
                result = runs.get(row['run_id'])
                if summary is None:
                    row['status'] = 'pending'
                elif result is None:
                    row.update(status=summary.get('status', 'failed'))
                else:
                    row.update({k: result[k] for k in RESULT_FIELDS if k in result})
                    row.update(status=summary['status'], batch_members=summary['members'],
                               batch_elapsed_seconds=summary['elapsed_seconds'], device_name=summary['device_name'])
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


def smoke():
    """Tiny end-to-end run of every addendum stage on the CPU in a throwaway directory."""
    global ADDENDUM_CONFIG
    a = addendum_config()
    for s in a['stages'].values():
        if 'policies' in s:
            s.update(budget=800, attempts_per_cell=1)
        else:
            s.update(cap=800, runs_per_split=2)
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / 'addendum.json'
        cfg_path.write_text(json.dumps(a), encoding='utf-8')
        old_cfg, old_data = ADDENDUM_CONFIG, os.environ.get('PINN_DATA')
        ADDENDUM_CONFIG = cfg_path
        os.environ.update(PINN_DATA=str(Path(tmp) / 'data'), PINN_DEVICE='cpu')
        try:
            for name in STAGES:
                for batch_id, g in list(batches(plan(name)).items())[:2]:
                    cfg = batch_config(name, g)
                    cfg.update(eval_every=100, checkpoint_every=400)
                    s = train_batch(cfg, batch_dir(name, batch_id))
                    print(f"{batch_id}: {s['status']}, final rel L2 {[round(r['final_rel_l2'], 3) for r in s['runs']]}")
        finally:
            ADDENDUM_CONFIG = old_cfg
            if old_data is None:
                os.environ.pop('PINN_DATA', None)
            else:
                os.environ['PINN_DATA'] = old_data
    print('Addendum smoke test passed.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'worker', 'export', 'plan', 'smoke'])
    p.add_argument('stages', nargs='*', default=list(STAGES))
    p.add_argument('--parallel-gpus', action='store_true', help='one worker process per visible GPU')
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    bad = [s for s in a.stages if s not in STAGES]
    if bad:
        p.error(f'unknown stages {bad}')
    if a.command == 'run':
        run_all(a.stages, a.parallel_gpus)
    elif a.command == 'worker':
        run(a.stages, a.worker, a.workers)
    elif a.command == 'export':
        export()
    elif a.command == 'plan':
        all_seeds_disjoint()
        for name in a.stages:
            rows = plan(name)
            g = batches(rows)
            print(f'{name}: {len(rows)} runs in {len(g)} batches, '
                  f'{sum(int(r["max_updates"]) for r in rows):,} run-updates, seeds '
                  f'{rows[0]["init_seed"]}-{rows[-1]["init_seed"]}')
            for b, rs in g.items():
                print(f'   {b}: {len(rs)} members x {rs[0]["max_updates"]}')
    else:
        smoke()


if __name__ == '__main__':
    main()
