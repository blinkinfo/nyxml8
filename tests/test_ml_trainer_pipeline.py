import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as cfg
from ml import model_store, trainer


def test_build_strict_walk_forward_splits_has_time_order_and_gap():
    splits = trainer.build_strict_walk_forward_splits(1000)
    assert splits
    for split in splits:
        assert split['train_start'] == 0
        assert split['train_end'] <= split['val_start'] - split['gap_rows']
        assert split['val_end'] <= split['test_start'] - split['gap_rows']
        assert split['train_end'] < split['val_start'] < split['val_end'] < split['test_start'] < split['test_end']


def test_calibrate_probabilities_improves_extreme_inputs_shape():
    train_probs = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9] * 20, dtype=float)
    y_train = np.array([0, 0, 0, 1, 1, 1] * 20, dtype=int)
    apply_probs = np.array([0.15, 0.25, 0.75, 0.85], dtype=float)
    calibrated, info = trainer.calibrate_probabilities(train_probs, y_train, apply_probs)
    assert info['fitted'] is True
    assert info['method'] == 'platt_logit'
    assert calibrated.shape == apply_probs.shape
    assert np.all(calibrated > 0.0)
    assert np.all(calibrated < 1.0)
    assert calibrated[0] < calibrated[-1]


def test_calibrate_probabilities_falls_back_when_too_small():
    apply_probs = np.array([0.2, 0.8], dtype=float)
    calibrated, info = trainer.calibrate_probabilities(np.array([0.2, 0.8]), np.array([0, 1]), apply_probs)
    assert info['fitted'] is False
    np.testing.assert_allclose(calibrated, apply_probs)


def test_sweep_threshold_uses_ev_with_payout():
    probs = np.array([0.51] * 60 + [0.79] * 40 + [0.20] * 40, dtype=float)
    y = np.array([1] * 34 + [0] * 26 + [1] * 28 + [0] * 12 + [0] * 40, dtype=int)
    threshold, metrics = trainer.sweep_threshold(probs, y, lo=0.50, hi=0.80, payout=0.89)
    low_metrics = trainer.evaluate_side_at_threshold(probs, y, threshold=0.50, payout=0.89)
    high_metrics = trainer.evaluate_side_at_threshold(probs, y, threshold=0.79, payout=0.89)
    assert low_metrics['ev_per_day'] > high_metrics['ev_per_day']
    assert abs(threshold - 0.50) < 1e-9
    assert metrics['ev_per_day'] == low_metrics['ev_per_day']


def test_evaluate_side_at_threshold_reports_ev_diagnostics_and_coverage():
    probs = np.array([0.9, 0.7, 0.2, 0.8, 0.1], dtype=float)
    y = np.array([1, 1, 0, 0, 0], dtype=int)
    metrics = trainer.evaluate_side_at_threshold(probs, y, threshold=0.7, payout=0.89)
    assert metrics['trades'] == 3
    assert metrics['selected_count'] == 3
    assert abs(metrics['coverage'] - (3 / 5)) < 1e-12
    assert abs(metrics['wr'] - (2 / 3)) < 1e-12
    assert 'diagnostics' in metrics
    assert 'brier_score' in metrics['diagnostics']
    assert metrics['ev_per_trade'] > 0


def test_probability_diagnostics_include_bins_and_ece():
    probs = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1], dtype=int)
    diagnostics = trainer.summarize_probability_diagnostics(y, probs)
    assert diagnostics['samples'] == 6
    assert diagnostics['ece'] >= 0
    assert diagnostics['calibration_bins']


def test_deployment_gate_requires_wr_ev_and_coverage():
    passed = trainer.evaluate_deployment_gate({'wr': 0.60, 'ev_per_day': 0.25, 'trades_per_day': 0.75})
    assert passed['passed'] is True
    failed = trainer.evaluate_deployment_gate({'wr': 0.60, 'ev_per_day': -0.01, 'trades_per_day': 0.75})
    assert failed['passed'] is False
    assert 'ev_per_day' in failed['failed_checks']
    failed_cov = trainer.evaluate_deployment_gate({'wr': 0.60, 'ev_per_day': 0.01, 'trades_per_day': 0.40})
    assert failed_cov['passed'] is False
    assert 'trades_per_day' in failed_cov['failed_checks']


def test_candidate_warning_reason_reports_failed_checks():
    summary = trainer.build_deployment_summary(
        {'wr': 0.57, 'ev_per_day': 0.10, 'trades_per_day': 0.80},
        {'wr': 0.60, 'ev_per_day': 0.10, 'trades_per_day': 0.80},
    )
    msg = trainer.candidate_warning_reason(summary)
    assert msg is not None
    assert 'wr' in msg


def test_model_store_promotion_preserves_candidate_and_marks_current(tmp_path, monkeypatch):
    monkeypatch.setattr(model_store, 'MODEL_DIR', str(tmp_path))
    model_store._ensure_dir()
    (tmp_path / 'model_candidate.lgb').write_text('candidate-bytes')
    candidate_meta = {
        'slot': 'candidate',
        'train_date': '2026-04-23T00:00:00',
        'promotable': True,
        'deployment_gate': {'promotable': True},
    }
    current_meta = {
        'slot': 'current',
        'train_date': '2026-04-22T00:00:00',
        'promoted_at': '2026-04-22T01:00:00',
    }
    (tmp_path / 'model_candidate_meta.json').write_text(json.dumps(candidate_meta))
    (tmp_path / 'model_current_meta.json').write_text(json.dumps(current_meta))
    promoted = model_store.promote_candidate()
    assert (tmp_path / 'model_candidate.lgb').exists()
    assert (tmp_path / 'model_current.lgb').read_text() == 'candidate-bytes'
    current_disk = json.loads((tmp_path / 'model_current_meta.json').read_text())
    assert promoted['promotion_state'] == 'current'
    assert current_disk['promoted_from'] == 'candidate'
    assert current_disk['slot'] == 'current'
    assert current_disk['previous_current_train_date'] == '2026-04-22T00:00:00'
    assert current_disk['promotion_history']


def test_run_training_default_slot_is_candidate():
    run_training = Path(ROOT, 'run_training.py').read_text()
    assert "slot='candidate'" in run_training


def test_config_uses_updated_payout_default():
    assert cfg.ML_PAYOUT_RATIO == 0.89
