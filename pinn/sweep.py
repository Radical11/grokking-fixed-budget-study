"""Difficulty sweep: time to success across PDE families and difficulty parameters.

Specified on 11 Dec 2026 (docs/PINN_SWEEP.md), after the restart study and its follow-ups were known,
so everything here is exploratory. Settings: configs/pinn_sweep.json on top of configs/pinn_study.json.
Data goes to $PINN_DATA/sweep.

Every stage trains long runs only (one per seed, constant learning rate). Because the first n updates
of a run do not depend on its cap, any restart policy (k runs of B/k) can be evaluated afterwards
from the completion curve.

Stages (families x difficulty values):
  adv_adam      advection, beta in 5..50, Adam
  rea_adam      reaction, rho in 1..8, Adam
  wav_adam      wave, c in 0.5..2, Adam
  hel_adam      Helmholtz, a2 in 1..4, Adam
  adv_lbfgs_*   advection, 1,000 Adam updates then L-BFGS (as in pinn/lbfgs.py)
  rea_lbfgs     reaction, 1,000 Adam updates then L-BFGS

A wall-clock deadline (PINN_DEADLINE, Unix seconds) stops workers cleanly so that a Kaggle session
never hits its 12-hour limit: Adam batches are trained in chunks and an unfinished batch is left
'paused' with its trace saved (its runs are then censored at the last completed update).

    python -m pinn.sweep plan
    python -m pinn.sweep run adv_adam rea_adam [--parallel]
    python -m pinn.sweep export
    python -m pinn.sweep smoke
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
from .study import BATCH_KEYS, ROOT, data_dir, git_state, now, sha, sha_json, write_csv

SWEEP_CONFIG = ROOT / os.environ.get('PINN_SWEEP_CONFIG', 'configs/pinn_sweep.json')  # relative to the repo
CODE_FILES = ('pinn/ensemble.py', 'pinn/model.py', 'pinn/pde.py', 'pinn/protocol.py', 'pinn/sampling.py',
              'pinn/study.py', 'pinn/lbfgs.py', 'pinn/sweep.py')
FIELDS = ['run_id', 'stage', 'pde', 'param', 'value', 'optimizer', 'n_collocation', 'split_seed', 'init_seed',
          'max_updates', 'batch_id']
RESULT_FIELDS = ['status', 'completed_updates', 'success_time', 'success_event', 'fit_time', 'fit_event', 'relapsed',
                 'nonfinite_step', 'final_rel_l2', 'min_rel_l2', 'final_train_loss', 'final_test_residual',
                 'stop_reason', 'batch_members', 'batch_elapsed_seconds', 'device_name']
# Relative cost of one update on a GPU, used only to order and balance work.
COST = {'advection': 1.0, 'reaction': 1.2, 'wave': 6.0, 'helmholtz': 6.0}
ADAM_MARGIN, LBFGS_MARGIN = 300, 2700  # seconds kept free before the deadline


def root():
    return data_dir() / sweep_config().get('data_subdir', 'sweep')


def base_config():
    return json.loads((ROOT / 'configs' / 'pinn_study.json').read_text(encoding='utf-8'))


def sweep_config():
    return json.loads(SWEEP_CONFIG.read_text(encoding='utf-8'))


def stages(a=None):
    return list((a or sweep_config())['stages'])


def tag(value):
    return f'{value:g}'.replace('.', 'p')


def split_seeds(name, c=None, a=None):
    """Point sets of a stage: the study's three unless the stage lists its own."""
    c, a = c or base_config(), a or sweep_config()
    return a['stages'][name].get('split_seeds', c['split_seeds'])


def plan(name, c=None, a=None):
    c, a = c or base_config(), a or sweep_config()
    s = a['stages'][name]
    caps = s.get('caps') or [s['cap']] * len(s['values'])
    if len(caps) != len(s['values']):
        raise ValueError(f'{name}: one cap per value')
    seed, rows = s['seed_start'], []
    per = s.get('members_per_batch') or (a['lbfgs_members_per_batch'] if s['optimizer'] == 'lbfgs' else s['runs_per_split'])
    for value, cap in zip(s['values'], caps):
        if cap % c['eval_every']:
            raise ValueError(f'{name}: cap {cap} is not on the evaluation grid')
        for split in split_seeds(name, c, a):
            for r in range(s['runs_per_split']):
                rows.append(dict(run_id=f'{name}_{s["param"]}{tag(value)}_s{split}_r{r:02d}', stage=name, pde=s['pde'],
                                 param=s['param'], value=value, optimizer=s['optimizer'],
                                 n_collocation=value if s['param'] == 'n_collocation' else s['n_collocation'],
                                 split_seed=split, init_seed=seed, max_updates=cap,
                                 batch_id=f'{name}_{s["param"]}{tag(value)}_s{split}_c{r // per}'))
                seed += 1
    if len({r['run_id'] for r in rows}) != len(rows):
        raise AssertionError('Duplicate run IDs')
    return rows


def all_seeds_disjoint(c=None, a=None):
    """Seeds must not overlap each other or any earlier part of the study. The study and its follow-ups
    used seeds below 1,000,000 and the difficulty sweep 1,000,000-1,999,999; a later config sets a
    higher seed_floor and seed_ceiling for itself."""
    c, a = c or base_config(), a or sweep_config()
    seen = set()
    for name in stages(a):
        seeds = {r['init_seed'] for r in plan(name, c, a)}
        if seen & seeds:
            raise AssertionError(f'{name}: init seeds overlap another stage')
        seen |= seeds
    if min(seen) < a.get('seed_floor', 1_000_000) or max(seen) >= a.get('seed_ceiling', 2_000_000):
        raise AssertionError('Seeds fall outside this config\'s range (overlap with an earlier part of the study)')
    return True


def batches(rows):
    out = {}
    for r in rows:
        out.setdefault(r['batch_id'], []).append(r)
    return out


def batch_config(name, g, c=None, a=None):
    c, a = c or base_config(), a or sweep_config()
    s = a['stages'][name]
    r0 = g[0]
    cfg = {k: c[k] for k in BATCH_KEYS}
    cfg.update(device=os.environ.get('PINN_DEVICE', c['device']), version=a['version'], batch_id=r0['batch_id'],
               stage=name, pde=s['pde'], beta=None, split_seed=r0['split_seed'], weight_decay=0.0,
               n_collocation=s['n_collocation'], max_updates=r0['max_updates'],
               members=[dict(run_id=r['run_id'], init_seed=r['init_seed']) for r in g])
    if s['optimizer'] == 'lbfgs':
        from .lbfgs import lbfgs_config
        lb = lbfgs_config()
        cfg.update(cpu_threads=int(os.environ.get('PINN_CPU_THREADS', 1)), adam_steps=lb['adam_steps'],
                   lbfgs=lb['lbfgs'])
    elif 'PINN_CPU_THREADS' in os.environ:
        cfg['cpu_threads'] = int(os.environ['PINN_CPU_THREADS'])
    cfg.update(s.get('fixed', {}))  # settings a stage holds fixed (robustness study), e.g. beta or dtype
    cfg[s['param']] = r0['value']
    return cfg


def batch_dir(name, batch_id):
    return root() / 'runs' / name / batch_id


def batch_state(name, batch_id):
    path = batch_dir(name, batch_id) / 'summary.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def batch_done(name, batch_id):
    return batch_state(name, batch_id).get('status') == 'completed'


def record_protocol(name):
    """First start of a stage records the config and code hashes; a later resume must match."""
    a = sweep_config()
    hashes = dict(sweep_config=sha_json(a), base_config=sha_json(base_config()),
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
    atomic_json(path, dict(stage=name, started_at_utc=now(), hashes=hashes, stage_config=a['stages'][name],
                           torch=torch.__version__, cuda=torch.version.cuda, cpu_count=os.cpu_count(),
                           device=device_name(device_for(os.environ.get('PINN_DEVICE', 'auto'))), **git_state()))


def cost(g):
    return len(g) * g[0]['max_updates'] * COST[g[0]['pde']]


def pending_batches(names):
    """Unfinished batches, ordered so that an early stop leaves every difficulty value covered:
    first split of everything, then the second, then the third; dearest first within a split."""
    out = []
    for name in names:
        splits = split_seeds(name)
        for batch_id, g in batches(plan(name)).items():
            if not batch_done(name, batch_id):
                out.append((splits.index(g[0]['split_seed']), name, batch_id, g))
    return [w[1:] for w in sorted(out, key=lambda w: (w[0], -cost(w[3]), w[2]))]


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


def deadline():
    return float(os.environ.get('PINN_DEADLINE', 'inf'))


def train_adam_chunked(cfg, directory, chunk):
    """train_batch in chunks of `chunk` updates, stopping early at the deadline (the batch is then 'paused')."""
    s = {}
    while True:
        state = json.loads((directory / 'summary.json').read_text(encoding='utf-8')) if (directory / 'summary.json').exists() else {}
        done = state.get('completed_updates', 0) if state.get('status') in ('paused', 'completed') else 0
        if state.get('status') == 'completed' and done >= cfg['max_updates']:
            return state
        if time.time() > deadline() - ADAM_MARGIN:
            return state or dict(status='not started')
        s = train_batch(cfg, directory, stop_after=min(cfg['max_updates'], (done // chunk + 1) * chunk))
        if s['status'] == 'completed':
            return s


def run(names, worker=0, workers=1):
    a = sweep_config()
    work = pending_batches(names)
    device = device_for(os.environ.get('PINN_DEVICE', 'auto'))
    print(f'WORKER {worker}/{workers} on {device_name(device)}: {len(work)} pending batches', flush=True)
    started, done = time.monotonic(), 0
    for name, batch_id, g in work:
        optimizer = a['stages'][name]['optimizer']
        margin = LBFGS_MARGIN if optimizer == 'lbfgs' else ADAM_MARGIN
        if time.time() > deadline() - margin:
            print(f'[w{worker}] DEADLINE: stopping before {batch_id}', flush=True)
            break
        if workers > 1 and not claim(batch_id):
            continue
        cfg = batch_config(name, g, a=a)
        t0 = time.monotonic()
        if optimizer == 'lbfgs':
            from .lbfgs import train_lbfgs_batch
            s = train_lbfgs_batch(cfg, batch_dir(name, batch_id))
        else:
            s = train_adam_chunked(cfg, batch_dir(name, batch_id), a['adam_chunk'])
        done += 1
        ok = sum(bool(r.get('success_event')) for r in s.get('runs', []))
        print(f'[w{worker}] {s.get("status", "?").upper()} {batch_id}: {ok}/{len(g)} succeeded; '
              f'{s.get("completed_updates", "")} updates; {time.monotonic() - t0:.0f}s '
              f'({done} by this worker; {time.monotonic() - started:.0f}s elapsed)', flush=True)


def run_all(names, parallel=False):
    for name in names:
        record_protocol(name)
    import torch
    gpu = device_for(os.environ.get('PINN_DEVICE', 'auto')) == 'cuda'
    if parallel:
        n = int(os.environ.get('PINN_WORKERS', torch.cuda.device_count() if gpu else os.cpu_count() or 1))
    else:
        n = 1
    if n <= 1:
        run(names)
    else:
        locks = root() / 'locks'
        if locks.exists():  # claims from an interrupted session; finished batches are skipped anyway
            for f in locks.glob('*.lock'):
                f.unlink()
        print(f'Sharing {len(pending_batches(names))} pending batches between {n} workers', flush=True)
        procs = []
        for i in range(n):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i) if gpu else '')
            procs.append(subprocess.Popen([sys.executable, '-m', 'pinn.sweep', 'worker', '--worker', str(i),
                                           '--workers', str(n), *names], env=env, cwd=str(ROOT)))
        codes = [p.wait() for p in procs]
        if any(codes):
            print(f'WARNING: worker exit codes {codes}; exporting what finished', flush=True)
    export()
    prune()


def _member_results(name, batch_id):
    """Per-run results of a batch: from summary.json, or from per-member files of an unfinished L-BFGS batch."""
    d = batch_dir(name, batch_id)
    s = batch_state(name, batch_id)
    if s.get('runs'):
        return s, {r['run_id']: r for r in s['runs']}
    out = {}
    if (d / 'lbfgs').exists():
        for p in (d / 'lbfgs').glob('*.json'):
            r = json.loads(p.read_text(encoding='utf-8'))
            r.pop('trace', None)
            out[r['run_id']] = r
    return s, out


def export():
    """Merge batch results into sweep/run_summary.csv; unfinished runs are marked by status."""
    rows_out = []
    for name in stages():
        for batch_id, g in batches(plan(name)).items():
            s, runs = _member_results(name, batch_id)
            for row in g:
                r = runs.get(row['run_id'])
                if r is None:
                    row['status'] = 'pending'
                else:
                    row.update({k: r[k] for k in RESULT_FIELDS if k in r})
                    row.update(status=s.get('status') or 'completed', batch_members=len(g),
                               batch_elapsed_seconds=s.get('elapsed_seconds', ''), device_name=s.get('device_name', ''))
                rows_out.append(row)
    for r in rows_out:
        for k in RESULT_FIELDS:
            v = r.get(k)
            r[k] = '' if v is None else str(v) if isinstance(v, bool) else v
    root().mkdir(parents=True, exist_ok=True)
    write_csv(root() / 'run_summary.csv', rows_out, FIELDS + RESULT_FIELDS)
    status = dict(updated_at_utc=now())
    for name in stages():
        g = [r for r in rows_out if r['stage'] == name]
        status[name] = dict(planned=len(g), completed=sum(r['status'] == 'completed' for r in g),
                            paused=sum(r['status'] == 'paused' for r in g),
                            successes=sum(r.get('success_event') == 'True' for r in g))
    atomic_json(root() / 'status.json', status)
    print(json.dumps(status, indent=1), flush=True)
    return rows_out


def prune():
    """Delete model checkpoints of finished batches (their traces stay), to keep the download small."""
    freed = 0
    for name in stages():
        for batch_id in batches(plan(name)):
            if batch_done(name, batch_id):
                for p in (batch_dir(name, batch_id).glob('**/checkpoint.pt')):
                    freed += p.stat().st_size
                    p.unlink()
    print(f'Pruned {freed / 2 ** 20:.0f} MiB of checkpoints', flush=True)


def smoke():
    """Tiny end-to-end run of every stage on the CPU in a throwaway directory, including a deadline stop."""
    global SWEEP_CONFIG
    a = sweep_config()
    for s in a['stages'].values():
        s.update(values=s['values'][:1], runs_per_split=2)
        if 'split_seeds' in s:
            s['split_seeds'] = s['split_seeds'][:2]
        s.pop('caps', None)
        s['cap'] = 1500 if s['optimizer'] == 'lbfgs' else 600
    a['adam_chunk'] = 200
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / 'sweep.json'
        cfg_path.write_text(json.dumps(a), encoding='utf-8')
        old_cfg, old_env = SWEEP_CONFIG, {k: os.environ.get(k) for k in ('PINN_DATA', 'PINN_DEVICE', 'PINN_DEADLINE')}
        SWEEP_CONFIG = cfg_path
        os.environ.update(PINN_DATA=str(Path(tmp) / 'data'), PINN_DEVICE='cpu')
        try:
            names = stages(a)
            for name in names:
                record_protocol(name)
            run(names)
            rows = export()
            bad = [r['run_id'] for r in rows if r['status'] != 'completed']
            if bad:
                raise AssertionError(f'unfinished runs in smoke test: {bad}')
            # a deadline in the past must stop work before anything new starts
            os.environ['PINN_DEADLINE'] = str(time.time() - 1)
            s = train_adam_chunked(dict(max_updates=10), Path(tmp) / 'never', 5)
            if s.get('status') != 'not started':
                raise AssertionError('deadline did not stop training')
            prune()
        finally:
            SWEEP_CONFIG = old_cfg
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    print('Sweep smoke test passed.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['run', 'worker', 'export', 'plan', 'smoke', 'prune'])
    p.add_argument('stages', nargs='*')
    p.add_argument('--parallel', action='store_true', help='one worker per GPU (CUDA) or per CPU core')
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    a = p.parse_args()
    names = a.stages or stages()
    bad = [s for s in names if s not in stages()]
    if bad:
        p.error(f'unknown stages {bad}')
    if a.command == 'run':
        run_all(names, a.parallel)
    elif a.command == 'worker':
        run(names, a.worker, a.workers)
    elif a.command == 'export':
        export()
    elif a.command == 'prune':
        prune()
    elif a.command == 'plan':
        all_seeds_disjoint()
        total = 0
        for name in names:
            rows = plan(name)
            g = batches(rows)
            w = sum(cost(x) for x in g.values())
            total += w
            print(f'{name}: {len(rows)} runs in {len(g)} batches, {sum(r["max_updates"] for r in rows):,} run-updates '
                  f'(cost {w / 1e6:.1f}M advection-equivalent), seeds {rows[0]["init_seed"]}-{rows[-1]["init_seed"]}')
        print(f'total cost {total / 1e6:.1f}M advection-equivalent run-updates')
    else:
        smoke()


if __name__ == '__main__':
    main()
