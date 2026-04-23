import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
    calibrated, info = trainer.calibrate_probabilities(
        train_probs,
        y_train,
        apply_probs,
        validation_probs=apply_probs,
        y_validation=np.array([0, 0, 1, 1], dtype=int),
    )
    assert info['fitted'] is True
    assert info['method'] in {'platt_logit', 'beta_logit'}
    assert info['selection_basis'] == 'tail_gap_then_tail_wr_then_ece'
    assert calibrated.shape == apply_probs.shape
    assert np.all(calibrated > 0.0)
    assert np.all(calibrated < 1.0)
    assert calibrated[0] < calibrated[-1]
    assert info['candidate_methods']


def test_calibrate_probabilities_falls_back_when_too_small():
    apply_probs = np.array([0.2, 0.8], dtype=float)
    calibrated, info = trainer.calibrate_probabilities(np.array([0.2, 0.8]), np.array([0, 1]), apply_probs)
    assert info['fitted'] is False
    assert info['method'] == 'identity'
    np.testing.assert_allclose(calibrated, apply_probs)


def test_sweep_threshold_prioritizes_gate_feasible_wr_before_ev():
    probs = np.array([0.80] * 30 + [0.60] * 80 + [0.10] * 40, dtype=float)
    y = np.array([1] * 18 + [0] * 12 + [1] * 44 + [0] * 36 + [0] * 40, dtype=int)
    threshold, metrics, diagnostics = trainer.sweep_threshold(probs, y, lo=0.50, hi=0.80, payout=0.89)
    low_metrics = trainer.evaluate_side_at_threshold(probs, y, threshold=0.50, payout=0.89)
    high_metrics = trainer.evaluate_side_at_threshold(probs, y, threshold=0.80, payout=0.89)
    assert low_metrics['ev_per_day'] > high_metrics['ev_per_day']
    assert low_metrics['wr'] < trainer.MIN_WR_FOR_SELECTION
    assert high_metrics['wr'] >= trainer.MIN_WR_FOR_SELECTION
    assert abs(threshold - 0.80) < 1e-9
    assert metrics['wr'] == high_metrics['wr']
    assert diagnostics['selection_policy'] == 'gate_feasible_wr_first_then_ev_then_gap_then_coverage'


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
    assert 'tail_focus' in metrics['diagnostics']
    assert metrics['ev_per_trade'] > 0


def test_probability_diagnostics_include_bins_and_ece():
    probs = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9], dtype=float)
    y = np.array([0, 0, 0, 1, 1, 1], dtype=int)
    diagnostics = trainer.summarize_probability_diagnostics(y, probs)
    assert diagnostics['samples'] == 6
    assert diagnostics['ece'] >= 0
    assert diagnostics['calibration_bins']
    assert diagnostics['tail_focus']['threshold'] == trainer.TAIL_FOCUS_THRESHOLD


def test_deployment_gate_requires_wr_ev_and_coverage():
    passed = trainer.evaluate_deployment_gate({'wr': 0.60, 'ev_per_day': 0.25, 'trades_per_day': 0.75})
    assert passed['passed'] is True
    failed = trainer.evaluate_deployment_gate({'wr': 0.60, 'ev_per_day': -0.01, 'trades_per_day': 0.75})
    assert failed['passed'] is False
    assert 'ev_per_day' in failed['failed_checks']
    failed_cov = trainer.evaluate_deployment_gate({'wr': 0.60, 'ev_per_day': 0.01, 'trades_per_day': 0.40})
    assert failed_cov['passed'] is False
    assert 'trades_per_day' in failed_cov['failed_checks']


def test_build_deployment_summary_uses_explicit_long_only_policy_when_down_fails():
    summary = trainer.build_deployment_summary(
        {'threshold': 0.61, 'wr': 0.60, 'ev_per_day': 0.10, 'trades_per_day': 0.80, 'trades': 50, 'days': 10, 'coverage': 0.2},
        {'threshold': 0.64, 'wr': 0.55, 'ev_per_day': 0.01, 'trades_per_day': 0.80, 'trades': 50, 'days': 10, 'coverage': 0.2},
    )
    assert summary['promotion_eligible'] is True
    assert summary['final_decision']['final_action'] == 'promote_candidate_replace_current'
    assert summary['final_decision']['rollout_mode'] == 'long_only'
    assert summary['final_decision']['live_side_enabled'] == {'up': True, 'down': False}
    assert summary['side_policy']['down']['eligible'] is False


def test_candidate_warning_reason_reports_up_gate_failure_reason():
    summary = trainer.build_deployment_summary(
        {'wr': 0.57, 'ev_per_day': 0.10, 'trades_per_day': 0.80},
        {'wr': 0.60, 'ev_per_day': 0.10, 'trades_per_day': 0.80},
    )
    msg = trainer.candidate_warning_reason(summary)
    assert msg is not None
    assert 'UP gate failed' in msg


def test_effective_metrics_respect_enabled_sides_only():
    summary = trainer.build_deployment_summary(
        {'threshold': 0.6, 'wr': 0.60, 'ev_per_day': 0.20, 'trades_per_day': 0.80, 'trades': 24, 'days': 30.0, 'coverage': 0.3},
        {'threshold': 0.65, 'wr': 0.55, 'ev_per_day': -0.01, 'trades_per_day': 0.70, 'trades': 21, 'days': 30.0, 'coverage': 0.25},
    )
    effective = trainer._build_effective_metrics(
        up_metrics={'threshold': 0.6, 'wr': 0.60, 'ev_per_day': 0.20, 'trades_per_day': 0.80, 'trades': 24, 'days': 30.0, 'coverage': 0.3},
        down_metrics={'threshold': 0.65, 'wr': 0.55, 'ev_per_day': -0.01, 'trades_per_day': 0.70, 'trades': 21, 'days': 30.0, 'coverage': 0.25},
        deployment_summary=summary,
    )
    assert effective['active_sides'] == ['up']
    assert effective['metrics_by_side']['down'] is None
    assert effective['combined']['trades'] == 24
    assert effective['combined']['ev_per_day'] == 0.20


def test_report_generation_preserves_provenance_without_cleanup_overwrite():
    report = trainer._build_report_generation({'path': 'models/reports/report.xlsx', 'trade_rows': 12, 'hourly_rows': 24, 'datasets': ['val', 'test']}, None)
    cleanup = trainer._build_artifact_cleanup(report)
    assert report['succeeded'] is True
    assert report['path'] == 'models/reports/report.xlsx'
    assert cleanup['report_removed'] is False
    assert cleanup['preserved_generation_path'] == 'models/reports/report.xlsx'
    assert cleanup['reason'] is None


def test_aggregate_wf_thresholds_uses_gate_feasible_quantile_and_rationale():
    wf_results = {
        'fold_results': [
            {'fold': 1, 'up_threshold': 0.58, 'down_threshold': 0.62, 'up_test_metrics': {'wr': 0.59, 'ev_per_day': 0.01, 'trades_per_day': 0.7}, 'down_test_metrics': {'wr': 0.57, 'ev_per_day': 0.02, 'trades_per_day': 0.8}, 'up_gate': {'passed': True}, 'down_gate': {'passed': False}},
            {'fold': 2, 'up_threshold': 0.64, 'down_threshold': 0.66, 'up_test_metrics': {'wr': 0.61, 'ev_per_day': 0.02, 'trades_per_day': 0.8}, 'down_test_metrics': {'wr': 0.59, 'ev_per_day': 0.01, 'trades_per_day': 0.8}, 'up_gate': {'passed': True}, 'down_gate': {'passed': True}},
            {'fold': 3, 'up_threshold': 0.76, 'down_threshold': 0.70, 'up_test_metrics': {'wr': 0.55, 'ev_per_day': 0.03, 'trades_per_day': 0.8}, 'down_test_metrics': {'wr': 0.54, 'ev_per_day': 0.01, 'trades_per_day': 0.7}, 'up_gate': {'passed': False}, 'down_gate': {'passed': False}},
        ]
    }
    up, down, rationale = trainer.aggregate_wf_thresholds(wf_results)
    assert up >= 0.62
    assert down >= 0.65
    assert rationale['policy'] == 'walk_forward_gate_feasible_quantile_with_safety_margin'
    assert rationale['per_side']['up']['gate_feasible_fold_count'] == 2


def test_training_metadata_contains_normalized_decision_metrics_and_artifacts(monkeypatch):
    candidate_created_at = '2026-04-23T00:00:00'
    deployment_summary = trainer.build_deployment_summary(
        {'threshold': 0.61, 'wr': 0.60, 'ev_per_day': 0.15, 'trades_per_day': 0.75, 'trades': 45, 'days': 20.0, 'coverage': 0.25},
        {'threshold': 0.67, 'wr': 0.56, 'ev_per_day': 0.01, 'trades_per_day': 0.75, 'trades': 45, 'days': 20.0, 'coverage': 0.22},
    )

    class DummyModel:
        best_iteration = 17

    monkeypatch.setattr(model_store, 'get_model_path', lambda slot: f'/tmp/model_{slot}.lgb')
    monkeypatch.setattr(model_store, 'get_meta_path', lambda slot: f'/tmp/model_{slot}_meta.json')
    metadata = trainer._build_training_metadata(
        slot='candidate',
        candidate_created_at=candidate_created_at,
        n=500,
        model=DummyModel(),
        data_start='2026-01-01T00:00:00',
        data_end='2026-04-01T00:00:00',
        X_train=np.zeros((100, 3)),
        X_val=np.zeros((20, 3)),
        X_test=np.zeros((25, 3)),
        up_threshold=0.61,
        down_threshold=0.67,
        deployment_summary=deployment_summary,
        up_val_reference={'threshold': 0.61, 'wr': 0.61, 'ev_per_day': 0.16, 'trades_per_day': 0.80, 'trades': 16, 'days': 20.0, 'coverage': 0.2},
        down_val_reference={'threshold': 0.67, 'wr': 0.55, 'ev_per_day': -0.01, 'trades_per_day': 0.60, 'trades': 12, 'days': 20.0, 'coverage': 0.15},
        up_test_metrics={'threshold': 0.61, 'wr': 0.60, 'ev_per_day': 0.15, 'trades_per_day': 0.75, 'trades': 15, 'days': 20.0, 'coverage': 0.18},
        down_test_metrics={'threshold': 0.67, 'wr': 0.56, 'ev_per_day': 0.01, 'trades_per_day': 0.75, 'trades': 15, 'days': 20.0, 'coverage': 0.16},
        val_risk={'max_drawdown': 0.1},
        test_risk={'max_drawdown': 0.2},
        down_val_risk={'max_drawdown': 0.3},
        down_test_risk={'max_drawdown': 0.4},
        wf_results={'avg_up_wr': 0.6, 'std_up_wr': 0.01, 'avg_down_wr': 0.55, 'std_down_wr': 0.02},
        calibration_info={'method': 'platt_logit', 'fitted': True},
        val_probability_diagnostics={'samples': 20},
        test_probability_diagnostics={'samples': 25},
        regime_vol_p5=1.0,
        regime_vol_p95=2.0,
        training_feature_stats={'foo': 'bar'},
        report_generation={'schema_version': 'artifact_manifest_v2', 'attempted': True, 'succeeded': True, 'path': 'models/reports/report.xlsx', 'trade_rows': 12, 'hourly_rows': 24, 'datasets': ['val', 'test'], 'error': None},
        threshold_selection={'walk_forward': {'policy': 'walk_forward_gate_feasible_quantile_with_safety_margin'}},
        model_selection={'selected_iteration': 17, 'selection_policy': 'gate_feasible_wr_first_then_ev_then_gap_then_coverage'},
    )
    assert metadata['metadata_schema_version'] == 'trainer_metadata_v3'
    assert metadata['promotion_eligible'] is True
    assert metadata['rollout_mode'] == 'long_only'
    assert metadata['live_side_enabled'] == {'up': True, 'down': False}
    assert metadata['effective_metrics']['test']['active_sides'] == ['up']
    assert metadata['side_metrics']['validation']['down']['threshold'] == 0.67
    assert metadata['report_generation']['path'] == 'models/reports/report.xlsx'
    assert metadata['artifact_cleanup']['preserved_generation_path'] == 'models/reports/report.xlsx'
    assert metadata['artifact_state']['model_path'] == '/tmp/model_candidate.lgb'
    assert metadata['lifecycle_state']['review_state'] == 'candidate_ready_for_review'
    assert metadata['threshold_selection']['walk_forward']['policy'] == 'walk_forward_gate_feasible_quantile_with_safety_margin'
    assert metadata['model_selection']['selected_iteration'] == 17
    assert metadata['threshold_source'] == 'walk_forward_gate_feasible_quantile_side_aware'


def test_model_store_policy_clean_promotion_records_clean_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(model_store, 'MODEL_DIR', str(tmp_path))
    model_store._ensure_dir()
    (tmp_path / 'model_candidate.lgb').write_text('candidate-bytes')
    candidate_meta = {
        'slot': 'candidate',
        'train_date': '2026-04-23T00:00:00',
        'saved_at': '2026-04-23T00:10:00',
        'promotion_eligible': True,
        'deployment_gate': {'final_decision': {'final_action': 'promote_candidate_replace_current', 'rollout_mode': 'long_only', 'promotion_eligible': True, 'promotion_blocked': False, 'reason_code': 'promote_long_only_down_disabled'}},
        'report_generation': {'path': 'models/reports/report.xlsx', 'attempted': True, 'succeeded': True},
        'artifact_cleanup': {'report_removed': False, 'reason': None},
        'lifecycle_state': {'slot_state': 'candidate', 'review_state': 'candidate_ready_for_review'},
    }
    current_meta = {
        'slot': 'current',
        'train_date': '2026-04-22T00:00:00',
        'promoted_at': '2026-04-22T01:00:00',
    }
    (tmp_path / 'model_candidate_meta.json').write_text(json.dumps(candidate_meta))
    (tmp_path / 'model_current_meta.json').write_text(json.dumps(current_meta))
    promoted = model_store.promote_candidate()
    current_disk = json.loads((tmp_path / 'model_current_meta.json').read_text())
    assert promoted['promotion_state'] == 'current'
    assert current_disk['promoted_from'] == 'candidate'
    assert current_disk['slot'] == 'current'
    assert current_disk['source_candidate_train_date'] == '2026-04-23T00:00:00'
    assert current_disk['source_candidate_saved_at'] == '2026-04-23T00:10:00'
    assert current_disk['previous_current_train_date'] == '2026-04-22T00:00:00'
    assert current_disk['promotion_history']
    assert current_disk['artifact_state']['model_path'].endswith('model_current.lgb')
    assert current_disk['lifecycle_state']['review_state'] == 'promoted_current'
    assert current_disk['promotion_event']['decision_origin'] == 'policy_clean'
    assert current_disk['promotion_event']['forced_promotion'] is False
    assert current_disk['candidate_review_decision']['policy_decision_snapshot']['reason_code'] == 'promote_long_only_down_disabled'


def test_model_store_forced_promotion_preserves_blocked_policy_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(model_store, 'MODEL_DIR', str(tmp_path))
    model_store._ensure_dir()
    (tmp_path / 'model_candidate.lgb').write_text('candidate-bytes')
    candidate_meta = {
        'slot': 'candidate',
        'train_date': '2026-04-23T00:00:00',
        'saved_at': '2026-04-23T00:10:00',
        'promotion_eligible': False,
        'deployment_gate': {'final_decision': {'final_action': 'retain_current_keep_candidate', 'rollout_mode': 'none', 'promotion_eligible': False, 'promotion_blocked': True, 'reason_code': 'candidate_failed_up_gate', 'reason': 'Candidate retained only; UP gate failed (wr).'}},
        'lifecycle_state': {'slot_state': 'candidate', 'review_state': 'candidate_ready_for_review'},
    }
    current_meta = {'slot': 'current', 'train_date': '2026-04-22T00:00:00'}
    (tmp_path / 'model_candidate_meta.json').write_text(json.dumps(candidate_meta))
    (tmp_path / 'model_current_meta.json').write_text(json.dumps(current_meta))
    promoted = model_store.promote_candidate(
        promotion_kind='forced_manual',
        promotion_context={
            'policy_decision_snapshot': candidate_meta['deployment_gate']['final_decision'],
            'forced_reason_code': 'candidate_failed_up_gate',
            'decision_reason': candidate_meta['deployment_gate']['final_decision']['reason'],
            'operator_action': 'force_promote_latest_candidate_replace_current',
            'promoted_via': 'telegram_callback',
        },
    )
    current_disk = json.loads((tmp_path / 'model_current_meta.json').read_text())
    assert promoted['promotion_event']['decision_origin'] == 'forced_manual'
    assert promoted['promotion_event']['forced_promotion'] is True
    assert promoted['promotion_event']['forced_reason_code'] == 'candidate_failed_up_gate'
    assert current_disk['promotion_event']['policy_decision_snapshot']['final_action'] == 'retain_current_keep_candidate'
    assert current_disk['candidate_review_decision']['policy_decision_snapshot']['promotion_blocked'] is True
    assert current_disk['candidate_review_decision']['operator_action'] == 'force_promote_latest_candidate_replace_current'
    assert current_disk['candidate_review_decision']['promoted_via'] == 'telegram_callback'
    assert current_disk['candidate_review_decision']['decision']['final_action'] == 'promote_candidate_replace_current'


def test_model_store_policy_clean_promotion_rejects_blocked_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(model_store, 'MODEL_DIR', str(tmp_path))
    model_store._ensure_dir()
    (tmp_path / 'model_candidate.lgb').write_text('candidate-bytes')
    candidate_meta = {
        'slot': 'candidate',
        'deployment_gate': {'final_decision': {'promotion_eligible': False, 'promotion_blocked': True, 'reason_code': 'candidate_failed_up_gate'}},
    }
    (tmp_path / 'model_candidate_meta.json').write_text(json.dumps(candidate_meta))
    with pytest.raises(ValueError, match='explicit forced promotion workflow'):
        model_store.promote_candidate()


def test_patch_metadata_deep_merges_nested_structures(tmp_path, monkeypatch):
    monkeypatch.setattr(model_store, 'MODEL_DIR', str(tmp_path))
    meta_path = tmp_path / 'model_candidate_meta.json'
    tmp_path.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({
        'deployment_gate': {'final_decision': {'rollout_mode': 'long_only', 'reason_code': 'old_reason'}},
        'artifact_cleanup': {'report_removed': False, 'reason': None},
        'report_generation': {'attempted': True, 'succeeded': True, 'path': 'x'},
        'lifecycle_state': {'slot_state': 'candidate'},
    }))
    model_store.patch_metadata('candidate', {'deployment_gate': {'final_decision': {'reason_code': 'new_reason'}}})
    patched = json.loads(meta_path.read_text())
    assert patched['deployment_gate']['final_decision']['rollout_mode'] == 'long_only'
    assert patched['deployment_gate']['final_decision']['reason_code'] == 'new_reason'
    assert patched['artifact_state']['metadata_path'].endswith('model_candidate_meta.json')


def test_run_training_default_slot_is_candidate_and_reports_decision_fields():
    run_training = Path(ROOT, 'run_training.py').read_text()
    assert "slot='candidate'" in run_training
    assert 'Rollout decision:' in run_training
    assert 'effective_test_metrics' in run_training


def test_config_uses_updated_payout_default():
    assert cfg.ML_PAYOUT_RATIO == 0.89


def test_train_persists_normalized_current_review_metadata(monkeypatch):
    class _FakeDataset:
        def __init__(self, data, label=None, feature_name=None, reference=None):
            self.data = data
            self.label = label
            self.feature_name = feature_name
            self.reference = reference

    class _FakeBooster:
        best_iteration = 5

        def predict(self, X, num_iteration=None):
            return np.linspace(0.2, 0.8, len(X))

        def feature_importance(self, importance_type='gain'):
            return np.ones(len(trainer.FEATURE_COLS))

    df = pd.DataFrame({col: np.linspace(0.0, 1.0, 260) for col in trainer.FEATURE_COLS})
    df['target'] = np.array(([0, 1] * 130)[:260], dtype=int)
    df['timestamp'] = pd.date_range('2026-01-01', periods=260, freq='5min', tz='UTC')
    fake_model = _FakeBooster()
    current_meta = {'slot': 'current', 'train_date': '2026-04-22T00:00:00'}
    saved = {}

    def fake_save_model(model, slot, metadata):
        saved['candidate'] = metadata

    def fake_patch_metadata(slot, updates):
        saved['current'] = updates

    monkeypatch.setattr(trainer, 'walk_forward_validation', lambda *args, **kwargs: {'folds': [], 'avg_up_wr': 0.60, 'std_up_wr': 0.01, 'avg_down_wr': 0.52, 'std_down_wr': 0.01, 'fold_count': 0})
    monkeypatch.setattr(trainer, 'aggregate_wf_thresholds', lambda wf: (0.61, 0.67, {'policy': 'test'}))
    monkeypatch.setattr(trainer.lgb, 'Dataset', _FakeDataset)
    monkeypatch.setattr(trainer.lgb, 'train', lambda *args, **kwargs: fake_model)
    monkeypatch.setattr(trainer, '_choose_best_iteration', lambda *args, **kwargs: {'selected_iteration': 5, 'selection_policy': 'test'})
    monkeypatch.setattr(trainer, 'calibrate_probabilities', lambda *args, **kwargs: (np.asarray(args[2], dtype=float), {'calibrator': 'identity'}))
    monkeypatch.setattr(trainer, 'sweep_threshold', lambda *args, **kwargs: (0.61, {}, {'book': 'ok'}))
    threshold_results = iter([
        {'threshold': 0.61, 'wr': 0.60, 'ev_per_day': 0.10, 'trades_per_day': 1.2, 'coverage': 0.3, 'total_trades': 10, 'active_sides': ['up']},
        {'threshold': 0.67, 'wr': 0.55, 'ev_per_day': -0.01, 'trades_per_day': 0.4, 'coverage': 0.2, 'total_trades': 8, 'active_sides': []},
        {'threshold': 0.61, 'wr': 0.57, 'ev_per_day': -0.05, 'trades_per_day': 0.3, 'coverage': 0.1, 'total_trades': 6, 'active_sides': []},
        {'threshold': 0.67, 'wr': 0.49, 'ev_per_day': -0.10, 'trades_per_day': 0.2, 'coverage': 0.1, 'total_trades': 5, 'active_sides': []},
    ])
    monkeypatch.setattr(trainer, 'evaluate_side_at_threshold', lambda *args, **kwargs: next(threshold_results))
    monkeypatch.setattr(trainer, 'compute_risk_metrics', lambda *args, **kwargs: {'max_drawdown': 0.1})
    monkeypatch.setattr(trainer, 'summarize_probability_diagnostics', lambda *args, **kwargs: {'samples': 10})
    monkeypatch.setattr(model_store, 'save_model', fake_save_model)
    monkeypatch.setattr(model_store, 'has_model', lambda slot: slot == 'current')
    monkeypatch.setattr(model_store, 'load_metadata', lambda slot: current_meta if slot == 'current' else None)
    monkeypatch.setattr(model_store, 'normalize_metadata', model_store.normalize_metadata)
    monkeypatch.setattr(model_store, 'patch_metadata', fake_patch_metadata)

    meta = trainer.train(df, slot='candidate')

    assert meta['slot'] == 'candidate'
    assert 'current' in saved
    assert saved['current']['slot'] == 'current'
    assert saved['current']['metadata_schema_version'] == 'trainer_metadata_v3'
    assert saved['current']['artifact_state']['slot'] == 'current'
    assert saved['current']['lifecycle_state']['review_state'] == 'retained_current_after_candidate_review'
    assert saved['current']['candidate_review_decision']['policy_decision_snapshot']['final_action'] == 'retain_current_keep_candidate'
    assert saved['current']['metadata_completeness']['normalized_under_current_schema'] is True


def test_normalize_current_metadata_adds_artifact_and_lifecycle_state(tmp_path, monkeypatch):
    monkeypatch.setattr(model_store, 'MODEL_DIR', str(tmp_path))
    tmp_path.mkdir(parents=True, exist_ok=True)
    legacy = {
        'slot': 'current',
        'train_date': '2026-04-22T00:00:00',
        'report_path': 'models/reports/old_report.xlsx',
        'report_error': 'legacy_error',
    }
    normalized = model_store.normalize_metadata('current', legacy, review_context={
        'reviewed_at': '2026-04-23T00:00:00+00:00',
        'review_state': 'retained_current_after_candidate_review',
        'promoted_to_current': False,
        'reviewed_candidate_train_date': '2026-04-23T00:10:00',
        'decision': {'final_action': 'retain_current_keep_candidate', 'promotion_eligible': False},
    })
    assert normalized['artifact_state']['model_path'].endswith('model_current.lgb')
    assert normalized['lifecycle_state']['review_state'] == 'retained_current_after_candidate_review'
    assert normalized['candidate_review_decision']['promoted_to_current'] is False
    assert normalized['metadata_completeness']['normalized_under_current_schema'] is True
    assert normalized['artifact_cleanup']['superseded_legacy_report_path'] == 'models/reports/old_report.xlsx'
