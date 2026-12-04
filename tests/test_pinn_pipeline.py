"""End-to-end run of every study stage and the analysis on a tiny configuration."""
import json

import pytest

from pinn import analysis, study

TINY = dict(beta_candidates=[1, 2], explore_per_beta=3, split_seeds=[11, 12, 13], n_collocation=100, n_initial=32,
            n_boundary=32, n_test_residual=50, width=10, depth=2, learning_rate=0.01, calibration_cap=400,
            calibration_per_split=4, attempts_per_cell=3, eval_every=20, checkpoint_every=100, success_threshold=0.5,
            choose_min_success=0.0, grok_collocation=[50, 100], grok_weight_decays=[0.0, 0.01], grok_seeds_per_cell=2,
            grok_cap=200, max_members_per_batch=8, device='cpu', cpu_threads=2, bootstrap_resamples=200,
            benchmark_sizes=[1, 2], benchmark_steps=5)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    c = json.loads(study.CONFIG.read_text())
    c.update(TINY)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(c))
    monkeypatch.setattr(study, 'CONFIG', path)
    monkeypatch.setenv('PINN_DATA', str(tmp_path / 'data'))
    return tmp_path


def test_full_pipeline(tiny):
    data = tiny / 'data'
    study.run_stage('explore')
    beta, budgets = study.choose(write=True)
    assert beta == 2 and budgets == [160, 400]
    study.run_stage('calibration')
    with pytest.raises(ValueError, match='freeze'):
        study.run_stage('validation')
    study.freeze()
    study.run_stage('validation')
    study.run_stage('grok')
    study.benchmark()
    rows = study.aggregate()
    assert all(r['status'] == 'completed' for r in rows)
    status = json.loads((data / 'status.json').read_text())
    assert status['validation_attempts'] == dict(planned=3 * 2 * 3 * 3, completed=54)
    attempts = study.read_csv(data / 'attempt_summary.csv')
    assert all(int(a['completed_updates']) == int(a['total_budget']) for a in attempts)
    # A resumed stage with unchanged protocol has nothing left to do.
    study.run_stage('validation')
    # Changing the science after a stage started is refused.
    c = json.loads(study.CONFIG.read_text())
    c['learning_rate'] = 0.02
    study.CONFIG.write_text(json.dumps(c))
    with pytest.raises(ValueError):
        study.run_stage('grok')
    c['learning_rate'] = 0.01
    study.CONFIG.write_text(json.dumps(c))
    out = tiny / 'analysis'
    analysis.analyze(out)
    for name in ('explore.csv', 'calibration_statistics.csv', 'policy_statistics.csv', 'risk_differences.csv',
                 'grok_cells.csv', 'benchmark.csv', 'validation_device_seconds.csv', 'policy_validation.png',
                 'completion_curves.png', 'example_traces.png', 'grok_delays.png', 'grok_residual_gap.png', 'gpu_benchmark.png',
                 'solution_snapshots.png', 'threshold_sensitivity.csv', 'threshold_sensitivity.png', 'analysis_report.txt'):
        assert (out / name).exists(), name
    risks = study.read_csv(out / 'risk_differences.csv')
    assert len(risks) == 3 * 2 * 2 and all(0 <= float(r['p_holm']) <= 1 for r in risks)


def test_frozen_predictions_are_protected(tiny):
    study.run_stage('explore')
    study.choose(write=True)
    study.run_stage('calibration')
    study.freeze()
    path = tiny / 'data' / 'frozen_predictions.csv'
    path.write_text(path.read_text().replace('0.', '0.9', 1))
    with pytest.raises(ValueError, match='Frozen predictions changed'):
        study.run_stage('validation')
