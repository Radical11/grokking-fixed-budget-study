"""Download the difficulty-sweep kernels' outputs from Kaggle, merge them and run the analysis.

    python scripts/collect_sweep.py --user radical1 [--sweep 2|adaptive] [--skip-download]

Each kernel writes pinn_data/sweep/{runs/<stage>/..., protocol/<stage>.json, build_info_<slug>.json}.
The stages of different kernels are disjoint, so merging is a copy into $PINN_DATA/sweep. Batches that
already exist locally are replaced only if the download has more completed updates.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUGS = ('pinn-sweep-gpu-a', 'pinn-sweep-gpu-b', 'pinn-sweep-cpu-hi', 'pinn-sweep-cpu-lo', 'pinn-sweep-cpu-rea')
# --sweep value: (data subdirectory, kernels, config or None for the default)
SWEEPS = {'1': ('sweep', SLUGS, None),
          '2': ('sweep2', tuple(f'pinn-sweep2-{k}' for k in ('gpu-a', 'gpu-b', 'gpu-c', 'cpu-a', 'cpu-b')),
                'configs/pinn_sweep2.json'),
          'adaptive': ('adaptive', ('pinn-adaptive-gpu',), 'configs/pinn_adaptive.json')}


def progress(batch):
    s = batch / 'summary.json'
    if s.exists():
        d = json.loads(s.read_text(encoding='utf-8'))
        return (d.get('status') == 'completed', d.get('completed_updates', 0))
    return (False, len(list(batch.glob('lbfgs/*.json'))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--user', required=True)
    p.add_argument('--skip-download', action='store_true')
    p.add_argument('--sweep', choices=sorted(SWEEPS), default='1',
                   help='1: first sweep; 2: docs/PINN_SWEEP2.md; adaptive: docs/PINN_ADAPTIVE.md')
    a = p.parse_args()
    sub, slugs, config = SWEEPS[a.sweep]
    data = Path(os.environ.get('PINN_DATA', ROOT / 'data' / 'pinn')) / sub
    kaggle = Path(sys.executable).with_name('kaggle.exe' if os.name == 'nt' else 'kaggle')
    for slug in slugs:
        dest = ROOT / 'output' / 'pinn' / f'kaggle_output_{slug}'
        if not a.skip_download:
            status = subprocess.run([str(kaggle), 'kernels', 'status', f'{a.user}/{slug}'], capture_output=True, text=True)
            print(status.stdout.strip() or status.stderr.strip())
            if 'COMPLETE' not in status.stdout and 'ERROR' not in status.stdout:
                print(f'  {slug}: not finished; skipping download')
                continue
            dest.mkdir(parents=True, exist_ok=True)
            for attempt in range(5):  # kaggleusercontent drops connections on long downloads
                r = subprocess.run([str(kaggle), 'kernels', 'output', f'{a.user}/{slug}', '-p', str(dest), '-o'],
                                   capture_output=True, text=True, encoding='utf-8', errors='replace')
                if r.returncode == 0:
                    break
                print(f'  {slug}: download attempt {attempt + 1} failed: {r.stdout.strip().splitlines()[-1:]}')
            else:
                raise SystemExit(f'{slug}: download failed 5 times')
        src = dest / 'pinn_data' / sub
        if not src.exists():
            print(f'  {slug}: no sweep data in {dest}')
            continue
        for f in list(src.glob('protocol/*.json')) + list(src.glob('build_info_*.json')):
            target = data / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
        copied = kept = 0
        for batch in sorted(src.glob('runs/*/*')):
            target = data / batch.relative_to(src)
            if target.exists() and progress(target) >= progress(batch):
                kept += 1
                continue
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(batch, target)
            copied += 1
        print(f'  {slug}: {copied} batches copied, {kept} already up to date')
    env = dict(os.environ, PINN_DATA=str(data.parent))
    env.pop('PINN_SWEEP_CONFIG', None)
    if config:
        env['PINN_SWEEP_CONFIG'] = config
    subprocess.run([sys.executable, '-m', 'pinn.sweep', 'export'], cwd=ROOT, env=env, check=True)
    module = 'pinn.adaptive_analysis' if a.sweep == 'adaptive' else 'pinn.sweep_analysis'
    subprocess.run([sys.executable, '-m', module, '--out', f'output/pinn/{sub}'], cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
