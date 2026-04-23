"""LightGBM trainer for the strict BTCUSDT 5m next-candle binary pipeline.

Contract:
- Each dataset row is keyed by signal candle N.
- Features are computed strictly from data through candle N-1.
- The target is candle N+1 direction.
- Doji N+1 rows are excluded upstream in feature construction.
- EV uses payout +0.89 / -1.00.
- Thresholding and deployment are side-aware.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score

from ml import model_store
from ml.evaluator import compute_risk_metrics
from ml.features import FEATURE_COLS
from config import ML_PAYOUT_RATIO

try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
except Exception:  # pragma: no cover
    Workbook = None
    Alignment = Font = PatternFill = None
    get_column_letter = None

log = logging.getLogger(__name__)

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "verbose": -1,
    "n_jobs": 1,
}

NUM_BOOST_ROUND = 2000
EARLY_STOPPING_ROUNDS = 100
MODEL_SELECTION_PATIENCE = 120
MODEL_SELECTION_MIN_ROUNDS = 25
MODEL_SELECTION_STEP = 10

WF_FOLDS = 5
WF_INITIAL_TRAIN_PCT = 0.50
WF_VAL_PCT = 0.10
WF_TEST_PCT = 0.08
WF_GAP_ROWS = 2

MIN_TRADES = 30
MIN_WR_FOR_SELECTION = 0.58
MIN_DEPLOYMENT_WR = 0.58
MIN_DEPLOYMENT_EV_PER_DAY = 0.0
MIN_DEPLOYMENT_TRADES_PER_DAY = 0.5
THRESHOLD_LO = 0.50
THRESHOLD_HI = 0.80
THRESHOLD_STEP_COARSE = 0.02
THRESHOLD_STEP_FINE = 0.005
CALIBRATION_MIN_SAMPLES = 50
TAIL_FOCUS_THRESHOLD = 0.70
CALIBRATION_TAIL_MIN_SAMPLES = 20
THRESHOLD_AGGREGATION_QUANTILE = 0.75
THRESHOLD_SAFETY_MARGIN = 0.005
ROLLOUT_POLICY_VERSION = 'strict_next_candle_v3_long_only_if_down_fails'
METADATA_SCHEMA_VERSION = 'trainer_metadata_v3'
ARTIFACT_SCHEMA_VERSION = 'artifact_manifest_v2'
LIFECYCLE_SCHEMA_VERSION = 'model_lifecycle_v2'
PROMOTION_POLICY_NAME = 'replace_current_when_up_gate_passes'


class DeploymentBlockedError(Exception):
    """Raised when a candidate fails hard deployment gates."""


def _coerce_utc_timestamp(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _period_days(n_rows: int, minutes_per_row: int = 5) -> float:
    return float(n_rows * minutes_per_row / 1440.0)


def _ev_per_trade(wr: float, payout: float) -> float:
    return float(wr * (1.0 + payout) - 1.0)


def _ev_per_day(wr: float, tpd: float, payout: float) -> float:
    return float(_ev_per_trade(wr, payout) * tpd)


def _ensure_binary_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    return np.clip(arr, 1e-6, 1.0 - 1e-6)


def _clone_metrics(metrics: dict | None) -> dict:
    return dict(metrics or {})


def _make_gate_check(name: str, actual: float, minimum: float) -> dict:
    return {
        'name': name,
        'actual': float(actual),
        'minimum': float(minimum),
        'passed': bool(actual >= minimum),
        'shortfall': float(minimum - actual) if actual < minimum else 0.0,
    }


def evaluate_deployment_gate(metrics: dict) -> dict:
    checks = [
        _make_gate_check('wr', metrics.get('wr', 0.0), MIN_DEPLOYMENT_WR),
        _make_gate_check('ev_per_day', metrics.get('ev_per_day', 0.0), MIN_DEPLOYMENT_EV_PER_DAY),
        _make_gate_check('trades_per_day', metrics.get('trades_per_day', 0.0), MIN_DEPLOYMENT_TRADES_PER_DAY),
    ]
    passed = all(check['passed'] for check in checks)
    failed_checks = [check['name'] for check in checks if not check['passed']]
    return {
        'passed': passed,
        'checks': checks,
        'failed_checks': failed_checks,
        'reason': None if passed else f"failed: {', '.join(failed_checks)}",
    }


def _compose_reason_text(reason_code: str, up_gate: dict, down_gate: dict, live_side_enabled: dict) -> str:
    if reason_code == 'candidate_failed_up_gate':
        failed = up_gate.get('failed_checks') or []
        failed_text = ', '.join(failed) if failed else 'unknown'
        return f'Candidate retained only; UP gate failed ({failed_text}).'
    if reason_code == 'promote_two_sided':
        return 'Candidate is eligible for full two-sided rollout and should replace current.'
    if reason_code == 'promote_long_only_down_disabled':
        failed = down_gate.get('failed_checks') or []
        failed_text = ', '.join(failed) if failed else 'unknown'
        return (
            'Candidate is eligible for promotion with explicit long-only rollout; '
            f'DOWN side disabled because it failed deployment checks ({failed_text}).'
        )
    enabled = ', '.join(side for side, is_enabled in live_side_enabled.items() if is_enabled) or 'none'
    return f'Candidate decision computed with enabled live sides: {enabled}.'


def build_deployment_summary(up_metrics: dict, down_metrics: dict) -> dict:
    up_gate = evaluate_deployment_gate(up_metrics)
    down_gate = evaluate_deployment_gate(down_metrics)
    side_policy = {
        'up': {
            'side': 'up',
            'threshold': float(up_metrics.get('threshold', 0.0)),
            'eligible': bool(up_gate['passed']),
            'enabled': bool(up_gate['passed']),
            'gate': up_gate,
            'metrics': _clone_metrics(up_metrics),
        },
        'down': {
            'side': 'down',
            'threshold': float(down_metrics.get('threshold', 0.0)),
            'eligible': bool(down_gate['passed']),
            'enabled': bool(down_gate['passed']),
            'gate': down_gate,
            'metrics': _clone_metrics(down_metrics),
        },
    }
    live_side_enabled = {side: bool(policy['enabled']) for side, policy in side_policy.items()}
    if not side_policy['up']['eligible']:
        final_action = 'retain_current_keep_candidate'
        reason_code = 'candidate_failed_up_gate'
        promotion_eligible = False
        rollout_mode = 'none'
    elif side_policy['down']['eligible']:
        final_action = 'promote_candidate_replace_current'
        reason_code = 'promote_two_sided'
        promotion_eligible = True
        rollout_mode = 'two_sided'
    else:
        final_action = 'promote_candidate_replace_current'
        reason_code = 'promote_long_only_down_disabled'
        promotion_eligible = True
        rollout_mode = 'long_only'
    reason = _compose_reason_text(reason_code, up_gate, down_gate, live_side_enabled)
    final_decision = {
        'policy_name': PROMOTION_POLICY_NAME,
        'policy_version': ROLLOUT_POLICY_VERSION,
        'promotion_eligible': bool(promotion_eligible),
        'promotion_blocked': not bool(promotion_eligible),
        'final_action': final_action,
        'rollout_mode': rollout_mode,
        'reason_code': reason_code,
        'reason': reason,
        'retained_current': final_action != 'promote_candidate_replace_current',
        'candidate_retained': True,
        'replace_stale_current': bool(promotion_eligible),
        'live_side_enabled': live_side_enabled,
        'enabled_live_sides': [side for side, is_enabled in live_side_enabled.items() if is_enabled],
        'disabled_live_sides': [side for side, is_enabled in live_side_enabled.items() if not is_enabled],
    }
    return {
        'gate_version': ROLLOUT_POLICY_VERSION,
        'schema_version': METADATA_SCHEMA_VERSION,
        'policy_name': PROMOTION_POLICY_NAME,
        'payout': float(ML_PAYOUT_RATIO),
        'minimums': {
            'wr': float(MIN_DEPLOYMENT_WR),
            'ev_per_day': float(MIN_DEPLOYMENT_EV_PER_DAY),
            'trades_per_day': float(MIN_DEPLOYMENT_TRADES_PER_DAY),
        },
        'side_policy': side_policy,
        'up': up_gate,
        'down': down_gate,
        'promotion_eligible': bool(promotion_eligible),
        'promotion_blocked': not bool(promotion_eligible),
        'promotable': bool(promotion_eligible),
        'down_enabled': bool(side_policy['down']['enabled']),
        'live_side_enabled': live_side_enabled,
        'final_decision': final_decision,
    }


def candidate_warning_reason(deployment_summary: dict) -> str | None:
    final_decision = deployment_summary.get('final_decision', {})
    if final_decision.get('promotion_eligible'):
        return None
    return final_decision.get('reason') or 'Candidate failed deployment policy.'


def _tail_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = TAIL_FOCUS_THRESHOLD) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probs = _ensure_binary_probs(probs)
    mask = probs >= threshold
    count = int(mask.sum())
    if count == 0:
        return {
            'threshold': float(threshold),
            'samples': 0,
            'wr': 0.0,
            'mean_probability': 0.0,
            'probability_gap': 0.0,
            'ece': 0.0,
        }
    selected_probs = probs[mask]
    selected_y = y_true[mask]
    mean_probability = float(np.mean(selected_probs))
    wr = float(np.mean(selected_y))
    probability_gap = float(abs(mean_probability - wr))
    return {
        'threshold': float(threshold),
        'samples': count,
        'wr': wr,
        'mean_probability': mean_probability,
        'probability_gap': probability_gap,
        'ece': probability_gap,
    }


def _fit_platt_calibrator(train_probs: np.ndarray, y_train: np.ndarray) -> dict | None:
    try:
        from sklearn.linear_model import LogisticRegression
        logits = np.log(train_probs / (1.0 - train_probs)).reshape(-1, 1)
        clf = LogisticRegression(solver='lbfgs')
        clf.fit(logits, y_train)
        return {
            'name': 'platt_logit',
            'coef': float(clf.coef_[0][0]),
            'intercept': float(clf.intercept_[0]),
            'apply': lambda probs: clf.predict_proba(np.log(_ensure_binary_probs(probs) / (1.0 - _ensure_binary_probs(probs))).reshape(-1, 1))[:, 1],
        }
    except Exception as exc:
        log.warning('platt calibration unavailable: %s', exc)
        return None


def _fit_beta_calibrator(train_probs: np.ndarray, y_train: np.ndarray) -> dict | None:
    try:
        from sklearn.linear_model import LogisticRegression
        probs = _ensure_binary_probs(train_probs)
        X_beta = np.column_stack([np.log(probs), np.log(1.0 - probs)])
        clf = LogisticRegression(solver='lbfgs')
        clf.fit(X_beta, y_train)
        return {
            'name': 'beta_logit',
            'coef': [float(v) for v in clf.coef_[0].tolist()],
            'intercept': float(clf.intercept_[0]),
            'apply': lambda probs: clf.predict_proba(np.column_stack([
                np.log(_ensure_binary_probs(probs)),
                np.log(1.0 - _ensure_binary_probs(probs)),
            ]))[:, 1],
        }
    except Exception as exc:
        log.warning('beta calibration unavailable: %s', exc)
        return None


def calibrate_probabilities(train_probs: np.ndarray, y_train: np.ndarray, apply_probs: np.ndarray, validation_probs: np.ndarray | None = None, y_validation: np.ndarray | None = None, side: str = 'up') -> tuple[np.ndarray, dict]:
    train_probs = _ensure_binary_probs(train_probs)
    apply_probs = _ensure_binary_probs(apply_probs)
    y_train = np.asarray(y_train, dtype=int)
    info = {
        'method': 'identity',
        'fitted': False,
        'samples': int(len(y_train)),
        'class_balance': float(np.mean(y_train)) if len(y_train) else None,
        'coef': None,
        'intercept': None,
        'side': side,
        'selection_basis': 'identity_fallback',
        'candidate_methods': [],
        'tail_focus_threshold': float(TAIL_FOCUS_THRESHOLD),
    }
    if len(y_train) < CALIBRATION_MIN_SAMPLES or len(np.unique(y_train)) < 2:
        return apply_probs.copy(), info

    candidates: list[tuple[str, np.ndarray, dict]] = [('identity', validation_probs if validation_probs is not None else train_probs, {'name': 'identity'})]
    platt = _fit_platt_calibrator(train_probs, y_train)
    if platt is not None:
        target_probs = validation_probs if validation_probs is not None else apply_probs
        candidates.append((platt['name'], _ensure_binary_probs(platt['apply'](target_probs)), platt))
    beta = _fit_beta_calibrator(train_probs, y_train)
    if beta is not None:
        target_probs = validation_probs if validation_probs is not None else apply_probs
        candidates.append((beta['name'], _ensure_binary_probs(beta['apply'](target_probs)), beta))

    chosen_name = 'identity'
    chosen_fitter: dict | None = None
    if validation_probs is not None and y_validation is not None:
        y_validation = np.asarray(y_validation, dtype=int)
        scored = []
        for name, candidate_probs, fitter in candidates:
            diagnostics = summarize_probability_diagnostics(y_validation, candidate_probs)
            tail = _tail_metrics(y_validation, candidate_probs)
            score_row = {
                'method': name,
                'ece': float(diagnostics['ece']),
                'log_loss': float(diagnostics['log_loss']),
                'tail_wr': float(tail['wr']),
                'tail_gap': float(tail['probability_gap']),
                'tail_samples': int(tail['samples']),
                'mean_probability': float(diagnostics['mean_probability']),
            }
            score_row['selection_rank'] = (
                score_row['tail_gap'] if score_row['tail_samples'] >= CALIBRATION_TAIL_MIN_SAMPLES else 999.0,
                -score_row['tail_wr'] if score_row['tail_samples'] >= CALIBRATION_TAIL_MIN_SAMPLES else 0.0,
                score_row['ece'],
                score_row['log_loss'],
                0 if name != 'identity' else 1,
            )
            scored.append(score_row)
        info['candidate_methods'] = scored
        best = min(scored, key=lambda row: row['selection_rank'])
        chosen_name = best['method']
        chosen_fitter = next((fitter for name, _, fitter in candidates if name == chosen_name), None)
        info['selection_basis'] = 'tail_gap_then_tail_wr_then_ece'
        info['selected_validation_metrics'] = {k: v for k, v in best.items() if k != 'selection_rank'}
    elif platt is not None:
        chosen_name = 'platt_logit'
        chosen_fitter = platt
        info['selection_basis'] = 'platt_default_without_validation'

    if chosen_name == 'identity' or chosen_fitter is None:
        return apply_probs.copy(), info

    calibrated = _ensure_binary_probs(chosen_fitter['apply'](apply_probs))
    info.update({
        'method': chosen_name,
        'fitted': True,
        'coef': chosen_fitter.get('coef'),
        'intercept': chosen_fitter.get('intercept'),
    })
    return calibrated, info


def summarize_probability_diagnostics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probs = _ensure_binary_probs(probs)
    if len(y_true) == 0:
        return {
            'samples': 0,
            'brier_score': 0.0,
            'log_loss': 0.0,
            'mean_probability': 0.0,
            'base_rate': 0.0,
            'ece': 0.0,
            'calibration_bins': [],
        }
    from sklearn.metrics import log_loss
    bins = np.linspace(0.0, 1.0, 11)
    bin_rows = []
    ece = 0.0
    for left, right in zip(bins[:-1], bins[1:]):
        mask = (probs >= left) & (probs < right) if right < 1.0 else (probs >= left) & (probs <= right)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_prob = float(np.mean(probs[mask]))
        obs_rate = float(np.mean(y_true[mask]))
        gap = abs(avg_prob - obs_rate)
        ece += gap * count / len(y_true)
        bin_rows.append({
            'bin_left': float(left),
            'bin_right': float(right),
            'count': count,
            'avg_prob': avg_prob,
            'observed_rate': obs_rate,
            'gap': float(gap),
        })
    return {
        'samples': int(len(y_true)),
        'brier_score': float(np.mean((probs - y_true) ** 2)),
        'log_loss': float(log_loss(y_true, probs, labels=[0, 1])),
        'mean_probability': float(np.mean(probs)),
        'base_rate': float(np.mean(y_true)),
        'ece': float(ece),
        'calibration_bins': bin_rows,
        'tail_focus': _tail_metrics(y_true, probs),
    }


def evaluate_side_at_threshold(probs: np.ndarray, y_true: np.ndarray, threshold: float, payout: float = ML_PAYOUT_RATIO) -> dict:
    probs = _ensure_binary_probs(probs)
    y_true = np.asarray(y_true, dtype=int)
    mask = probs >= threshold
    trades = int(mask.sum())
    days = _period_days(len(probs))
    trades_per_day = float(trades / days) if days > 0 else 0.0
    diagnostics = summarize_probability_diagnostics(y_true, probs)
    if trades == 0:
        return {
            'threshold': float(threshold),
            'trades': 0,
            'trades_per_day': 0.0,
            'wr': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'ev_per_trade': 0.0,
            'ev_per_day': 0.0,
            'selected_mean_probability': 0.0,
            'selected_base_rate': 0.0,
            'coverage': 0.0,
            'selected_count': 0,
            'days': days,
            'diagnostics': diagnostics,
        }
    y_pred = mask.astype(int)
    y_sel = y_true[mask]
    wr = float(np.mean(y_sel))
    return {
        'threshold': float(threshold),
        'trades': trades,
        'trades_per_day': trades_per_day,
        'wr': wr,
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'ev_per_trade': _ev_per_trade(wr, payout),
        'ev_per_day': _ev_per_day(wr, trades_per_day, payout),
        'selected_mean_probability': float(np.mean(probs[mask])),
        'selected_base_rate': wr,
        'coverage': float(trades / len(probs)) if len(probs) else 0.0,
        'selected_count': trades,
        'days': days,
        'probability_gap': float(abs(float(np.mean(probs[mask])) - wr)),
        'diagnostics': diagnostics,
    }


def _threshold_candidates(probs: np.ndarray, y_true: np.ndarray, lo: float = THRESHOLD_LO, hi: float = THRESHOLD_HI, step: float = THRESHOLD_STEP_COARSE, payout: float = ML_PAYOUT_RATIO) -> list[dict]:
    candidates: list[dict] = []
    t = lo
    while t <= hi + 1e-9:
        metrics = evaluate_side_at_threshold(probs, y_true, round(t, 4), payout=payout)
        if metrics['trades'] >= MIN_TRADES:
            candidates.append(metrics)
        t = round(t + step, 4)
    return candidates


def _threshold_rank_tuple(candidate: dict) -> tuple:
    gate_feasible = int(
        candidate['wr'] >= MIN_WR_FOR_SELECTION and
        candidate['ev_per_day'] >= MIN_DEPLOYMENT_EV_PER_DAY and
        candidate['trades_per_day'] >= MIN_DEPLOYMENT_TRADES_PER_DAY
    )
    return (
        gate_feasible,
        candidate['wr'],
        candidate['ev_per_day'],
        -candidate.get('probability_gap', abs(candidate.get('selected_mean_probability', 0.0) - candidate.get('selected_base_rate', 0.0))),
        candidate['trades_per_day'],
        candidate['threshold'],
    )


def _build_threshold_diagnostics(side: str, coarse: list[dict], fine: list[dict], best: dict, stage: str) -> dict:
    merged = coarse + [row for row in fine if row['threshold'] not in {c['threshold'] for c in coarse}]
    ranked = sorted(
        merged,
        key=lambda row: _threshold_rank_tuple(row),
        reverse=True,
    )
    top_ranked = []
    for row in ranked[:10]:
        top_ranked.append({
            'threshold': float(row['threshold']),
            'wr': float(row['wr']),
            'ev_per_day': float(row['ev_per_day']),
            'trades_per_day': float(row['trades_per_day']),
            'trades': int(row['trades']),
            'coverage': float(row['coverage']),
            'probability_gap': float(row.get('probability_gap', 0.0)),
            'gate_feasible': bool(
                row['wr'] >= MIN_WR_FOR_SELECTION and
                row['ev_per_day'] >= MIN_DEPLOYMENT_EV_PER_DAY and
                row['trades_per_day'] >= MIN_DEPLOYMENT_TRADES_PER_DAY
            ),
        })
    return {
        'side': side,
        'selection_stage': stage,
        'selection_policy': 'gate_feasible_wr_first_then_ev_then_gap_then_coverage',
        'selected_threshold': float(best['threshold']),
        'selected_metrics': {
            'wr': float(best['wr']),
            'ev_per_day': float(best['ev_per_day']),
            'trades_per_day': float(best['trades_per_day']),
            'trades': int(best['trades']),
            'coverage': float(best['coverage']),
            'probability_gap': float(best.get('probability_gap', 0.0)),
        },
        'candidate_count': int(len(merged)),
        'coarse_thresholds': [float(row['threshold']) for row in coarse],
        'fine_thresholds': [float(row['threshold']) for row in fine],
        'top_ranked_thresholds': top_ranked,
        'selection_reason': (
            f"Selected {best['threshold']:.3f} for {side} using gate-feasible WR-first ranking; "
            f"selected WR={best['wr']:.4f}, EV/day={best['ev_per_day']:+.4f}, trades/day={best['trades_per_day']:.3f}, gap={best.get('probability_gap', 0.0):.4f}."
        ),
    }


def sweep_threshold(probs: np.ndarray, y_true: np.ndarray, lo: float = THRESHOLD_LO, hi: float = THRESHOLD_HI, step_coarse: float = THRESHOLD_STEP_COARSE, payout: float = ML_PAYOUT_RATIO, side: str = 'up') -> tuple[float, dict, dict]:
    coarse = _threshold_candidates(probs, y_true, lo=lo, hi=hi, step=step_coarse, payout=payout)
    if not coarse:
        fallback = evaluate_side_at_threshold(probs, y_true, lo, payout=payout)
        diagnostics = _build_threshold_diagnostics(side, [], [fallback], fallback, 'fallback_no_candidate')
        return float(lo), fallback, diagnostics
    best_coarse = max(coarse, key=_threshold_rank_tuple)
    fine_lo = max(lo, round(best_coarse['threshold'] - 0.02, 4))
    fine_hi = min(hi, round(best_coarse['threshold'] + 0.02, 4))
    fine = _threshold_candidates(probs, y_true, lo=fine_lo, hi=fine_hi, step=THRESHOLD_STEP_FINE, payout=payout)
    best = max(fine or [best_coarse], key=_threshold_rank_tuple)
    diagnostics = _build_threshold_diagnostics(side, coarse, fine, best, 'coarse_plus_fine')
    return float(best['threshold']), best, diagnostics


def build_strict_walk_forward_splits(n_samples: int, folds: int = WF_FOLDS, initial_train_pct: float = WF_INITIAL_TRAIN_PCT, val_pct: float = WF_VAL_PCT, test_pct: float = WF_TEST_PCT, gap_rows: int = WF_GAP_ROWS) -> list[dict]:
    if n_samples <= 0:
        return []
    train_end = max(int(n_samples * initial_train_pct), 1)
    test_size = max(int(n_samples * test_pct), 1)
    val_size = max(int(n_samples * val_pct), 1)
    remaining_growth = max(n_samples - train_end - folds * (test_size + 2 * gap_rows), 0)
    growth_step = int(remaining_growth / max(folds - 1, 1)) if folds > 1 else 0
    splits: list[dict] = []
    for fold in range(folds):
        fold_train_end = min(train_end + fold * growth_step, n_samples)
        val_start = fold_train_end + gap_rows
        val_end = min(val_start + val_size, n_samples)
        test_start = val_end + gap_rows
        test_end = min(test_start + test_size, n_samples) if fold < folds - 1 else n_samples
        if val_start >= val_end or test_start >= test_end:
            continue
        splits.append({
            'fold': fold + 1,
            'train_start': 0,
            'train_end': fold_train_end,
            'val_start': val_start,
            'val_end': val_end,
            'test_start': test_start,
            'test_end': test_end,
            'gap_rows': gap_rows,
        })
    return splits


def _choose_best_iteration(model: lgb.Booster, X_val: np.ndarray, y_val: np.ndarray, payout: float) -> dict:
    upper = int(model.best_iteration or model.current_iteration() or NUM_BOOST_ROUND)
    if upper <= 0:
        upper = NUM_BOOST_ROUND
    start = min(max(MODEL_SELECTION_MIN_ROUNDS, 1), upper)
    iterations = list(range(start, upper + 1, MODEL_SELECTION_STEP))
    if iterations[-1] != upper:
        iterations.append(upper)
    candidates = []
    for iteration in iterations:
        probs = _ensure_binary_probs(model.predict(X_val, num_iteration=iteration))
        threshold, metrics, diagnostics = sweep_threshold(probs, y_val, payout=payout, side='up')
        gate = evaluate_deployment_gate(metrics)
        row = {
            'iteration': int(iteration),
            'threshold': float(threshold),
            'metrics': metrics,
            'gate': gate,
            'diagnostics': diagnostics,
        }
        row['rank'] = (
            int(gate['passed']),
            float(metrics['wr']),
            float(metrics['ev_per_day']),
            -float(metrics.get('probability_gap', 0.0)),
            float(metrics['trades_per_day']),
            -int(iteration),
        )
        candidates.append(row)
    best = max(candidates, key=lambda row: row['rank'])
    top_rows = []
    for row in sorted(candidates, key=lambda r: r['rank'], reverse=True)[:10]:
        top_rows.append({
            'iteration': int(row['iteration']),
            'threshold': float(row['threshold']),
            'gate_passed': bool(row['gate']['passed']),
            'wr': float(row['metrics']['wr']),
            'ev_per_day': float(row['metrics']['ev_per_day']),
            'trades_per_day': float(row['metrics']['trades_per_day']),
            'probability_gap': float(row['metrics'].get('probability_gap', 0.0)),
        })
    return {
        'selected_iteration': int(best['iteration']),
        'selected_threshold': float(best['threshold']),
        'selected_metrics': _clone_metrics(best['metrics']),
        'selected_gate': best['gate'],
        'selection_policy': 'gate_feasible_wr_first_then_ev_then_gap_then_coverage',
        'top_iterations': top_rows,
    }


def walk_forward_validation(X: np.ndarray, y: np.ndarray, payout: float = ML_PAYOUT_RATIO) -> dict:
    splits = build_strict_walk_forward_splits(len(y))
    fold_results: list[dict] = []
    for split in splits:
        X_train = X[split['train_start']:split['train_end']]
        y_train = y[split['train_start']:split['train_end']]
        X_val = X[split['val_start']:split['val_end']]
        y_val = y[split['val_start']:split['val_end']]
        X_test = X[split['test_start']:split['test_end']]
        y_test = y[split['test_start']:split['test_end']]
        if len(X_train) < 50 or len(X_val) < 20 or len(X_test) < 20 or len(np.unique(y_train)) < 2:
            continue
        train_data = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_COLS)
        val_data = lgb.Dataset(X_val, label=y_val, feature_name=FEATURE_COLS, reference=train_data)
        model = lgb.train(
            LGBM_PARAMS,
            train_data,
            num_boost_round=NUM_BOOST_ROUND,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), lgb.log_evaluation(period=0)],
        )
        best_iteration_info = _choose_best_iteration(model, X_val, y_val, payout)
        selected_iteration = best_iteration_info['selected_iteration']
        raw_train_probs = _ensure_binary_probs(model.predict(X_train, num_iteration=selected_iteration))
        raw_val_probs = _ensure_binary_probs(model.predict(X_val, num_iteration=selected_iteration))
        raw_test_probs = _ensure_binary_probs(model.predict(X_test, num_iteration=selected_iteration))
        val_probs, calibration = calibrate_probabilities(raw_train_probs, y_train, raw_val_probs, validation_probs=raw_val_probs, y_validation=y_val, side='up')
        test_probs, _ = calibrate_probabilities(raw_train_probs, y_train, raw_test_probs, validation_probs=raw_val_probs, y_validation=y_val, side='up')
        up_threshold, up_val_metrics, up_threshold_diagnostics = sweep_threshold(val_probs, y_val, payout=payout, side='up')
        down_threshold, down_val_metrics, down_threshold_diagnostics = sweep_threshold(1.0 - val_probs, 1 - y_val, payout=payout, side='down')
        up_test_metrics = evaluate_side_at_threshold(test_probs, y_test, up_threshold, payout=payout)
        down_test_metrics = evaluate_side_at_threshold(1.0 - test_probs, 1 - y_test, down_threshold, payout=payout)
        fold_results.append({
            'fold': split['fold'],
            'train_size': int(len(X_train)),
            'val_size': int(len(X_val)),
            'test_size': int(len(X_test)),
            'gap_rows': int(split['gap_rows']),
            'selected_iteration': int(selected_iteration),
            'best_iteration_search': best_iteration_info,
            'up_threshold': up_threshold,
            'down_threshold': down_threshold,
            'up_val_metrics': up_val_metrics,
            'down_val_metrics': down_val_metrics,
            'up_test_metrics': up_test_metrics,
            'down_test_metrics': down_test_metrics,
            'up_gate': evaluate_deployment_gate(up_test_metrics),
            'down_gate': evaluate_deployment_gate(down_test_metrics),
            'calibration': calibration,
            'up_threshold_diagnostics': up_threshold_diagnostics,
            'down_threshold_diagnostics': down_threshold_diagnostics,
            'val_probability_diagnostics': summarize_probability_diagnostics(y_val, val_probs),
            'test_probability_diagnostics': summarize_probability_diagnostics(y_test, test_probs),
            'boundaries': split,
        })
    if fold_results:
        up_wrs = [r['up_test_metrics']['wr'] for r in fold_results]
        down_wrs = [r['down_test_metrics']['wr'] for r in fold_results]
    else:
        up_wrs = []
        down_wrs = []
    return {
        'fold_results': fold_results,
        'config': {
            'folds': WF_FOLDS,
            'initial_train_pct': WF_INITIAL_TRAIN_PCT,
            'val_pct': WF_VAL_PCT,
            'test_pct': WF_TEST_PCT,
            'gap_rows': WF_GAP_ROWS,
        },
        'avg_up_wr': float(np.mean(up_wrs)) if up_wrs else 0.0,
        'std_up_wr': float(np.std(up_wrs)) if up_wrs else 0.0,
        'min_up_wr': float(np.min(up_wrs)) if up_wrs else 0.0,
        'max_up_wr': float(np.max(up_wrs)) if up_wrs else 0.0,
        'avg_down_wr': float(np.mean(down_wrs)) if down_wrs else 0.0,
        'std_down_wr': float(np.std(down_wrs)) if down_wrs else 0.0,
        'min_down_wr': float(np.min(down_wrs)) if down_wrs else 0.0,
        'max_down_wr': float(np.max(down_wrs)) if down_wrs else 0.0,
    }


def aggregate_wf_thresholds(wf_results: dict) -> tuple[float, float, dict]:
    fold_results = wf_results.get('fold_results', [])
    if not fold_results:
        fallback = {
            'policy': 'walk_forward_gate_feasible_quantile_with_safety_margin',
            'selected': {'up': 0.5, 'down': 0.5},
            'reason': 'No walk-forward folds available; falling back to neutral thresholds.',
            'per_side': {},
        }
        return 0.5, 0.5, fallback

    def _aggregate_side(side: str) -> tuple[float, dict]:
        threshold_key = f'{side}_threshold'
        metric_key = f'{side}_test_metrics'
        gate_key = f'{side}_gate'
        rows = []
        for fold in fold_results:
            metrics = fold.get(metric_key, {})
            gate = fold.get(gate_key, evaluate_deployment_gate(metrics))
            rows.append({
                'fold': int(fold['fold']),
                'threshold': float(fold[threshold_key]),
                'wr': float(metrics.get('wr', 0.0)),
                'ev_per_day': float(metrics.get('ev_per_day', 0.0)),
                'trades_per_day': float(metrics.get('trades_per_day', 0.0)),
                'gate_passed': bool(gate.get('passed')),
                'probability_gap': float(metrics.get('probability_gap', abs(metrics.get('selected_mean_probability', 0.0) - metrics.get('selected_base_rate', 0.0)))),
            })
        gate_feasible = [row for row in rows if row['gate_passed']]
        source_rows = gate_feasible or rows
        raw_quantile = float(np.quantile([row['threshold'] for row in source_rows], THRESHOLD_AGGREGATION_QUANTILE))
        if side == 'up':
            selected = min(THRESHOLD_HI, max(THRESHOLD_LO, raw_quantile + THRESHOLD_SAFETY_MARGIN))
        else:
            selected = min(THRESHOLD_HI, max(THRESHOLD_LO, raw_quantile))
        selected = round(float(selected), 4)
        diagnostics = {
            'side': side,
            'aggregation_policy': 'gate_feasible_quantile_with_up_safety_margin',
            'quantile': float(THRESHOLD_AGGREGATION_QUANTILE),
            'safety_margin': float(THRESHOLD_SAFETY_MARGIN if side == 'up' else 0.0),
            'fold_rows': rows,
            'gate_feasible_fold_count': int(len(gate_feasible)),
            'selected_threshold': selected,
            'reason': (
                f"Selected {side} threshold {selected:.3f} from walk-forward "
                f"{THRESHOLD_AGGREGATION_QUANTILE:.2f} quantile"
                + (' plus UP safety margin.' if side == 'up' else '.')
            ),
        }
        return selected, diagnostics

    up_threshold, up_diag = _aggregate_side('up')
    down_threshold, down_diag = _aggregate_side('down')
    rationale = {
        'policy': 'walk_forward_gate_feasible_quantile_with_safety_margin',
        'selected': {'up': up_threshold, 'down': down_threshold},
        'reason': 'Walk-forward thresholds aggregated conservatively from gate-feasible folds, prioritizing promotable WR before EV.',
        'per_side': {'up': up_diag, 'down': down_diag},
    }
    return up_threshold, down_threshold, rationale


def _build_trade_report_rows(dataset: str, timestamps: pd.Series, probs: np.ndarray, y_true: np.ndarray, up_threshold: float, down_threshold: float) -> list[dict]:
    rows: list[dict] = []
    for raw_ts, p_up, actual_up in zip(timestamps.tolist(), probs.tolist(), y_true.tolist()):
        feature_ts = _coerce_utc_timestamp(raw_ts)
        trade_start = feature_ts + timedelta(minutes=5)
        trade_end = feature_ts + timedelta(minutes=10)
        trade_slot_label = f"{trade_start.strftime('%H:%M')}-{trade_end.strftime('%H:%M')}"
        p_up = float(p_up)
        p_down = float(1.0 - p_up)
        actual_up = int(actual_up)
        actual_down = 1 - actual_up
        actual_result_label = 'UP' if actual_up == 1 else 'DOWN'
        if p_up >= up_threshold:
            rows.append({'dataset': dataset, 'side': 'UP', 'feature_timestamp_utc': feature_ts.tz_localize(None).to_pydatetime(), 'trade_start_utc': trade_start.tz_localize(None).to_pydatetime(), 'trade_end_utc': trade_end.tz_localize(None).to_pydatetime(), 'trade_slot_utc_label': trade_slot_label, 'signal': 'UP', 'probability': p_up, 'threshold': float(up_threshold), 'actual_result': actual_result_label, 'is_win': bool(actual_up == 1), 'p_up': p_up, 'p_down': p_down})
        if p_down >= down_threshold:
            rows.append({'dataset': dataset, 'side': 'DOWN', 'feature_timestamp_utc': feature_ts.tz_localize(None).to_pydatetime(), 'trade_start_utc': trade_start.tz_localize(None).to_pydatetime(), 'trade_end_utc': trade_end.tz_localize(None).to_pydatetime(), 'trade_slot_utc_label': trade_slot_label, 'signal': 'DOWN', 'probability': p_down, 'threshold': float(down_threshold), 'actual_result': actual_result_label, 'is_win': bool(actual_down == 1), 'p_up': p_up, 'p_down': p_down})
    rows.sort(key=lambda row: (row['feature_timestamp_utc'], row['side']))
    return rows


def _build_hourly_trade_stats(trade_rows: list[dict]) -> list[dict]:
    stats_rows: list[dict] = []
    df = pd.DataFrame(trade_rows)
    datasets = sorted(df['dataset'].dropna().unique().tolist()) if not df.empty else ['val', 'test']
    for dataset in datasets:
        dataset_df = df[df['dataset'] == dataset].copy() if not df.empty else df
        if not dataset_df.empty:
            dataset_df['utc_hour'] = pd.to_datetime(dataset_df['trade_start_utc'], utc=True).dt.hour
            grouped = dataset_df.groupby('utc_hour', dropna=False)
            hourly_map = {int(hour): {'total_trades': int(len(group)), 'up_trades': int((group['side'] == 'UP').sum()), 'down_trades': int((group['side'] == 'DOWN').sum()), 'wins': int(group['is_win'].sum()), 'losses': int((~group['is_win'].astype(bool)).sum())} for hour, group in grouped}
        else:
            hourly_map = {}
        for hour in range(24):
            bucket = hourly_map.get(hour, {'total_trades': 0, 'up_trades': 0, 'down_trades': 0, 'wins': 0, 'losses': 0})
            total_trades = bucket['total_trades']
            wr_pct = (bucket['wins'] / total_trades) if total_trades else 0.0
            stats_rows.append({'dataset': dataset, 'utc_hour': hour, 'total_trades': total_trades, 'up_trades': bucket['up_trades'], 'down_trades': bucket['down_trades'], 'wins': bucket['wins'], 'losses': bucket['losses'], 'wr_pct': wr_pct})
    return stats_rows


def _append_threshold_report_sheet(workbook: Workbook, threshold_report: dict | None) -> None:
    if Workbook is None or not threshold_report:
        return
    ws = workbook.create_sheet(title='threshold_selection')
    columns = ['scope', 'side', 'stage', 'threshold', 'wr', 'ev_per_day', 'trades_per_day', 'trades', 'coverage', 'probability_gap', 'gate_feasible', 'note']
    ws.append(columns)
    for scope, scope_payload in threshold_report.items():
        per_side = scope_payload.get('per_side', {}) if isinstance(scope_payload, dict) else {}
        for side, side_payload in per_side.items():
            top_rows = side_payload.get('top_ranked_thresholds') or side_payload.get('fold_rows') or []
            if not top_rows:
                ws.append([scope, side, side_payload.get('selection_stage') or side_payload.get('aggregation_policy'), side_payload.get('selected_threshold'), None, None, None, None, None, None, None, side_payload.get('reason') or side_payload.get('selection_reason')])
                continue
            for idx, row in enumerate(top_rows):
                ws.append([
                    scope,
                    side,
                    side_payload.get('selection_stage') or side_payload.get('aggregation_policy'),
                    row.get('threshold'),
                    row.get('wr'),
                    row.get('ev_per_day'),
                    row.get('trades_per_day'),
                    row.get('trades'),
                    row.get('coverage'),
                    row.get('probability_gap'),
                    row.get('gate_feasible'),
                    side_payload.get('selection_reason') if idx == 0 else None,
                ])


def _apply_excel_formatting(workbook: Workbook) -> None:
    if Workbook is None:
        return
    header_fill = PatternFill(fill_type='solid', fgColor='1F4E78')
    header_font = Font(color='FFFFFF', bold=True)
    header_alignment = Alignment(horizontal='center', vertical='center')
    datetime_formats = {'feature_timestamp_utc', 'trade_start_utc', 'trade_end_utc'}
    percent_formats = {'probability', 'threshold', 'p_up', 'p_down', 'wr_pct', 'wr', 'coverage'}
    for ws in workbook.worksheets:
        ws.freeze_panes = 'A2'
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = True
        ws.row_dimensions[1].height = 22
        headers = [cell.value for cell in ws[1]]
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_alignment
        for col_idx, header in enumerate(headers, start=1):
            letter = get_column_letter(col_idx)
            max_len = len(str(header or ''))
            for cell in ws[letter]:
                if cell.row == 1:
                    continue
                if header in datetime_formats and cell.value:
                    cell.number_format = 'yyyy-mm-dd hh:mm:ss'
                elif header in percent_formats and cell.value is not None:
                    cell.number_format = '0.00%'
                elif header in {'is_win', 'utc_hour', 'total_trades', 'up_trades', 'down_trades', 'wins', 'losses', 'trades', 'gate_feasible'}:
                    cell.number_format = '0'
                elif header in {'ev_per_day', 'trades_per_day', 'probability_gap'} and cell.value is not None:
                    cell.number_format = '0.0000'
                text_value = '' if cell.value is None else str(cell.value)
                max_len = max(max_len, len(text_value))
            ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 36)


def generate_trade_report(*, timestamps_val: pd.Series, timestamps_test: pd.Series, val_probs: np.ndarray, test_probs: np.ndarray, y_val: np.ndarray, y_test: np.ndarray, up_threshold: float, down_threshold: float, slot: str, threshold_report: dict | None = None, output_dir: str | Path | None = None) -> dict:
    if Workbook is None:
        raise RuntimeError('openpyxl is unavailable')
    out_dir = Path(output_dir or (Path('models') / 'reports'))
    out_dir.mkdir(parents=True, exist_ok=True)
    trade_rows = []
    trade_rows.extend(_build_trade_report_rows('val', timestamps_val, val_probs, y_val, up_threshold, down_threshold))
    trade_rows.extend(_build_trade_report_rows('test', timestamps_test, test_probs, y_test, up_threshold, down_threshold))
    hourly_rows = _build_hourly_trade_stats(trade_rows)
    trade_columns = ['dataset', 'side', 'feature_timestamp_utc', 'trade_start_utc', 'trade_end_utc', 'trade_slot_utc_label', 'signal', 'probability', 'threshold', 'actual_result', 'is_win', 'p_up', 'p_down']
    hourly_columns = ['dataset', 'utc_hour', 'total_trades', 'up_trades', 'down_trades', 'wins', 'losses', 'wr_pct']
    trade_df = pd.DataFrame(trade_rows, columns=trade_columns)
    hourly_df = pd.DataFrame(hourly_rows, columns=hourly_columns)
    workbook = Workbook()
    ws_trades = workbook.active
    ws_trades.title = 'trade_ledger'
    ws_trades.append(trade_columns)
    for row in trade_df.itertuples(index=False, name=None):
        ws_trades.append(list(row))
    ws_hourly = workbook.create_sheet(title='hourly_utc_stats')
    ws_hourly.append(hourly_columns)
    for row in hourly_df.itertuples(index=False, name=None):
        ws_hourly.append(list(row))
    _append_threshold_report_sheet(workbook, threshold_report)
    _apply_excel_formatting(workbook)
    timestamp_now = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    report_path = out_dir / f'retrain_trade_report_{slot}_{timestamp_now}.xlsx'
    workbook.save(report_path)
    return {'path': str(report_path), 'trade_rows': int(len(trade_df)), 'hourly_rows': int(len(hourly_df)), 'datasets': sorted(trade_df['dataset'].unique().tolist()) if not trade_df.empty else ['val', 'test']}


def _build_effective_metrics(*, up_metrics: dict, down_metrics: dict, deployment_summary: dict) -> dict:
    live_side_enabled = deployment_summary.get('final_decision', {}).get('live_side_enabled', {})
    active_sides = [side for side, enabled in live_side_enabled.items() if enabled]
    active_metrics = {
        'up': _clone_metrics(up_metrics) if live_side_enabled.get('up') else None,
        'down': _clone_metrics(down_metrics) if live_side_enabled.get('down') else None,
    }
    total_trades = sum((metrics or {}).get('trades', 0) for metrics in active_metrics.values())
    total_days = max(((metrics or {}).get('days', 0.0) for metrics in active_metrics.values() if metrics), default=0.0)
    total_trades_per_day = sum((metrics or {}).get('trades_per_day', 0.0) for metrics in active_metrics.values() if metrics)
    weighted_wr_numerator = sum(((metrics or {}).get('wr', 0.0) * (metrics or {}).get('trades', 0)) for metrics in active_metrics.values() if metrics)
    combined_wr = float(weighted_wr_numerator / total_trades) if total_trades else 0.0
    combined_coverage = sum((metrics or {}).get('coverage', 0.0) for metrics in active_metrics.values() if metrics)
    return {
        'active_sides': active_sides,
        'rollout_mode': deployment_summary.get('final_decision', {}).get('rollout_mode'),
        'metrics_by_side': active_metrics,
        'combined': {
            'trades': int(total_trades),
            'days': float(total_days),
            'trades_per_day': float(total_trades_per_day),
            'wr': combined_wr,
            'ev_per_day': float(sum((metrics or {}).get('ev_per_day', 0.0) for metrics in active_metrics.values() if metrics)),
            'ev_per_trade': _ev_per_trade(combined_wr, ML_PAYOUT_RATIO) if total_trades else 0.0,
            'coverage': float(combined_coverage),
        },
    }


def _build_report_generation(report_info: dict | None, report_error: str | None) -> dict:
    return {
        'schema_version': ARTIFACT_SCHEMA_VERSION,
        'attempted': True,
        'succeeded': bool(report_info),
        'path': report_info['path'] if report_info else None,
        'trade_rows': int(report_info['trade_rows']) if report_info else 0,
        'hourly_rows': int(report_info['hourly_rows']) if report_info else 0,
        'datasets': report_info.get('datasets', []) if report_info else [],
        'error': report_error,
    }


def _build_artifact_cleanup(report_generation: dict) -> dict:
    return {
        'report_removed': False,
        'reason': None,
        'preserved_generation_path': report_generation.get('path'),
    }


def _build_training_metadata(*, slot: str, candidate_created_at: str, n: int, model: lgb.Booster, data_start: str | None, data_end: str | None, X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray, up_threshold: float, down_threshold: float, deployment_summary: dict, up_val_reference: dict, down_val_reference: dict, up_test_metrics: dict, down_test_metrics: dict, val_risk: dict, test_risk: dict, down_val_risk: dict, down_test_risk: dict, wf_results: dict, calibration_info: dict, val_probability_diagnostics: dict, test_probability_diagnostics: dict, regime_vol_p5: float | None, regime_vol_p95: float | None, training_feature_stats: dict, report_generation: dict, threshold_selection: dict, model_selection: dict) -> dict:
    effective_val_metrics = _build_effective_metrics(up_metrics=up_val_reference, down_metrics=down_val_reference, deployment_summary=deployment_summary)
    effective_test_metrics = _build_effective_metrics(up_metrics=up_test_metrics, down_metrics=down_test_metrics, deployment_summary=deployment_summary)
    lifecycle_state = {
        'schema_version': LIFECYCLE_SCHEMA_VERSION,
        'slot_state': slot,
        'review_state': 'candidate_ready_for_review' if slot == 'candidate' else 'active_current',
        'active_model': slot == 'current',
        'retained_as_candidate': slot == 'candidate',
        'retained_current': slot == 'current',
        'promoted_to_current': slot == 'current',
        'candidate_created_at': candidate_created_at,
        'saved_at': candidate_created_at,
        'reviewed_at': None,
        'promoted_at': None,
        'source_candidate_train_date': candidate_created_at if slot == 'candidate' else None,
    }
    report_cleanup = _build_artifact_cleanup(report_generation)
    return {
        'metadata_schema_version': METADATA_SCHEMA_VERSION,
        'artifact_schema_version': ARTIFACT_SCHEMA_VERSION,
        'lifecycle_schema_version': LIFECYCLE_SCHEMA_VERSION,
        'train_date': candidate_created_at,
        'candidate_created_at': candidate_created_at,
        'slot': slot,
        'task_contract': 'features_through_N_minus_1_predict_N_plus_1_doji_dropped',
        'data_start': data_start,
        'data_end': data_end,
        'sample_count': int(n),
        'train_size': int(len(X_train)),
        'val_size': int(len(X_val)),
        'test_size': int(len(X_test)),
        'best_iteration': int(model.best_iteration or 0),
        'feature_cols': FEATURE_COLS,
        'payout': ML_PAYOUT_RATIO,
        'threshold_source': 'walk_forward_gate_feasible_quantile_side_aware',
        'threshold_source_legacy': 'walk_forward_validation_median_side_aware',
        'thresholds': {
            'up': float(up_threshold),
            'down': float(down_threshold),
        },
        'threshold': float(up_threshold),
        'down_threshold': float(down_threshold),
        'threshold_selection': threshold_selection,
        'model_selection': model_selection,
        'deployment_gate': deployment_summary,
        'side_metrics': {
            'validation': {
                'up': _clone_metrics(up_val_reference),
                'down': _clone_metrics(down_val_reference),
            },
            'test': {
                'up': _clone_metrics(up_test_metrics),
                'down': _clone_metrics(down_test_metrics),
            },
        },
        'effective_metrics': {
            'validation': effective_val_metrics,
            'test': effective_test_metrics,
        },
        'promotion_eligible': bool(deployment_summary['final_decision']['promotion_eligible']),
        'promotion_blocked': bool(deployment_summary['final_decision']['promotion_blocked']),
        'promotable': bool(deployment_summary['final_decision']['promotion_eligible']),
        'blocked': bool(deployment_summary['final_decision']['promotion_blocked']),
        'final_action': deployment_summary['final_decision']['final_action'],
        'reason_code': deployment_summary['final_decision']['reason_code'],
        'reason': deployment_summary['final_decision']['reason'],
        'live_side_enabled': deployment_summary['final_decision']['live_side_enabled'],
        'enabled_live_sides': deployment_summary['final_decision']['enabled_live_sides'],
        'disabled_live_sides': deployment_summary['final_decision']['disabled_live_sides'],
        'rollout_mode': deployment_summary['final_decision']['rollout_mode'],
        'down_enabled': bool(deployment_summary['final_decision']['live_side_enabled'].get('down')),
        'promotion_state': 'candidate' if slot == 'candidate' else 'current',
        'up_val_metrics': up_val_reference,
        'down_val_metrics': down_val_reference,
        'test_metrics': up_test_metrics,
        'down_test_metrics': down_test_metrics,
        'val_wr': up_val_reference['wr'],
        'test_wr': up_test_metrics['wr'],
        'val_trades_per_day': up_val_reference['trades_per_day'],
        'test_trades_per_day': up_test_metrics['trades_per_day'],
        'val_coverage': up_val_reference['coverage'],
        'test_coverage': up_test_metrics['coverage'],
        'down_val_wr': down_val_reference['wr'],
        'down_test_wr': down_test_metrics['wr'],
        'down_val_tpd': down_val_reference['trades_per_day'],
        'down_test_tpd': down_test_metrics['trades_per_day'],
        'down_val_coverage': down_val_reference['coverage'],
        'down_test_coverage': down_test_metrics['coverage'],
        'val_risk': val_risk,
        'test_risk': test_risk,
        'down_val_risk': down_val_risk,
        'down_test_risk': down_test_risk,
        'wf_results': wf_results,
        'wf_avg_wr': wf_results['avg_up_wr'],
        'wf_std_wr': wf_results['std_up_wr'],
        'wf_avg_down_wr': wf_results['avg_down_wr'],
        'wf_std_down_wr': wf_results['std_down_wr'],
        'calibration': calibration_info,
        'val_probability_diagnostics': val_probability_diagnostics,
        'test_probability_diagnostics': test_probability_diagnostics,
        'regime_vol_p5': regime_vol_p5,
        'regime_vol_p95': regime_vol_p95,
        'training_feature_stats': training_feature_stats,
        'report_path': report_generation['path'],
        'report_trade_rows': report_generation['trade_rows'],
        'report_hourly_rows': report_generation['hourly_rows'],
        'report_error': report_generation['error'],
        'report_generation': report_generation,
        'artifact_cleanup': report_cleanup,
        'artifact_state': {
            'schema_version': ARTIFACT_SCHEMA_VERSION,
            'slot': slot,
            'slot_state': slot,
            'model_path': model_store.get_model_path(slot),
            'metadata_path': model_store.get_meta_path(slot),
            'report': report_generation,
            'artifact_cleanup': report_cleanup,
            'lifecycle_state': lifecycle_state,
        },
        'lifecycle_state': lifecycle_state,
    }


def train(df_features: pd.DataFrame, slot: str = 'candidate') -> dict:
    n = len(df_features)
    if n < 220:
        raise ValueError(f'Too few samples to train: {n} (minimum 220 required)')
    X = df_features[FEATURE_COLS].values
    y = df_features['target'].values
    _vol_regime_idx = FEATURE_COLS.index('vol_regime')
    _vol_regime_vals = X[:, _vol_regime_idx]
    _vol_regime_vals = _vol_regime_vals[~np.isnan(_vol_regime_vals)]
    if len(_vol_regime_vals) >= 10:
        _regime_vol_p5 = float(np.percentile(_vol_regime_vals, 5))
        _regime_vol_p95 = float(np.percentile(_vol_regime_vals, 95))
    else:
        _regime_vol_p5 = None
        _regime_vol_p95 = None
    wf_results = walk_forward_validation(X, y, payout=ML_PAYOUT_RATIO)
    final_up_threshold, final_down_threshold, wf_threshold_rationale = aggregate_wf_thresholds(wf_results)
    split_boundary = int(n * 0.80)
    val_start = int(split_boundary * 0.80)
    from ml.evaluator import compute_training_feature_stats
    _training_feature_stats = compute_training_feature_stats(X[:split_boundary], FEATURE_COLS)
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:split_boundary], y[val_start:split_boundary]
    X_test, y_test = X[split_boundary:], y[split_boundary:]
    ts_all = df_features['timestamp'] if 'timestamp' in df_features.columns else pd.Series(df_features.index, index=df_features.index)
    ts_val = ts_all.iloc[val_start:split_boundary].reset_index(drop=True)
    ts_test = ts_all.iloc[split_boundary:].reset_index(drop=True)
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_COLS)
    val_data = lgb.Dataset(X_val, label=y_val, feature_name=FEATURE_COLS, reference=train_data)
    model = lgb.train(LGBM_PARAMS, train_data, num_boost_round=NUM_BOOST_ROUND, valid_sets=[val_data], callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False), lgb.log_evaluation(period=50)])
    model_selection = _choose_best_iteration(model, X_val, y_val, ML_PAYOUT_RATIO)
    selected_iteration = model_selection['selected_iteration']
    raw_train_probs = _ensure_binary_probs(model.predict(X_train, num_iteration=selected_iteration))
    raw_val_probs = _ensure_binary_probs(model.predict(X_val, num_iteration=selected_iteration))
    raw_test_probs = _ensure_binary_probs(model.predict(X_test, num_iteration=selected_iteration))
    val_probs, calibration_info = calibrate_probabilities(raw_train_probs, y_train, raw_val_probs, validation_probs=raw_val_probs, y_validation=y_val, side='up')
    test_probs, _ = calibrate_probabilities(raw_train_probs, y_train, raw_test_probs, validation_probs=raw_val_probs, y_validation=y_val, side='up')
    up_val_reference = evaluate_side_at_threshold(val_probs, y_val, final_up_threshold, payout=ML_PAYOUT_RATIO)
    down_val_reference = evaluate_side_at_threshold(1.0 - val_probs, 1 - y_val, final_down_threshold, payout=ML_PAYOUT_RATIO)
    up_test_metrics = evaluate_side_at_threshold(test_probs, y_test, final_up_threshold, payout=ML_PAYOUT_RATIO)
    down_test_metrics = evaluate_side_at_threshold(1.0 - test_probs, 1 - y_test, final_down_threshold, payout=ML_PAYOUT_RATIO)
    deployment_summary = build_deployment_summary(up_test_metrics, down_test_metrics)
    blocked = deployment_summary['final_decision']['promotion_blocked']
    down_enabled = deployment_summary['final_decision']['live_side_enabled']['down']
    _ts_col = df_features['timestamp'] if 'timestamp' in df_features.columns else None
    if _ts_col is not None and len(_ts_col) > 0:
        _data_start = pd.Timestamp(_ts_col.iloc[0]).isoformat()
        _data_end = pd.Timestamp(_ts_col.iloc[-1]).isoformat()
    else:
        _data_start = None
        _data_end = None
    _val_risk = compute_risk_metrics(y_val, val_probs, final_up_threshold, ML_PAYOUT_RATIO)
    _test_risk = compute_risk_metrics(y_test, test_probs, final_up_threshold, ML_PAYOUT_RATIO)
    _down_val_risk = compute_risk_metrics(1 - y_val, 1.0 - val_probs, final_down_threshold, ML_PAYOUT_RATIO)
    _down_test_risk = compute_risk_metrics(1 - y_test, 1.0 - test_probs, final_down_threshold, ML_PAYOUT_RATIO)
    up_threshold_selected, _, up_threshold_diag = sweep_threshold(val_probs, y_val, payout=ML_PAYOUT_RATIO, side='up')
    down_threshold_selected, _, down_threshold_diag = sweep_threshold(1.0 - val_probs, 1 - y_val, payout=ML_PAYOUT_RATIO, side='down')
    threshold_selection = {
        'walk_forward': wf_threshold_rationale,
        'validation_threshold_book': {
            'policy': 'gate_feasible_wr_first_then_ev_then_gap_then_coverage',
            'selected': {'up': float(up_threshold_selected), 'down': float(down_threshold_selected)},
            'per_side': {'up': up_threshold_diag, 'down': down_threshold_diag},
            'reason': 'Validation threshold search diagnostics retained for audit; final live thresholds come from walk-forward aggregation above.',
        },
    }
    report_info = None
    report_error = None
    try:
        report_info = generate_trade_report(timestamps_val=ts_val, timestamps_test=ts_test, val_probs=val_probs, test_probs=test_probs, y_val=y_val, y_test=y_test, up_threshold=final_up_threshold, down_threshold=final_down_threshold, slot=slot, threshold_report=threshold_selection)
    except Exception as report_exc:
        report_error = str(report_exc)
        log.exception('train: failed to generate Excel trade report (non-fatal)')
    candidate_created_at = datetime.utcnow().isoformat()
    report_generation = _build_report_generation(report_info, report_error)
    metadata = _build_training_metadata(
        slot=slot,
        candidate_created_at=candidate_created_at,
        n=n,
        model=model,
        data_start=_data_start,
        data_end=_data_end,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        up_threshold=final_up_threshold,
        down_threshold=final_down_threshold,
        deployment_summary=deployment_summary,
        up_val_reference=up_val_reference,
        down_val_reference=down_val_reference,
        up_test_metrics=up_test_metrics,
        down_test_metrics=down_test_metrics,
        val_risk=_val_risk,
        test_risk=_test_risk,
        down_val_risk=_down_val_risk,
        down_test_risk=_down_test_risk,
        wf_results=wf_results,
        calibration_info=calibration_info,
        val_probability_diagnostics=summarize_probability_diagnostics(y_val, val_probs),
        test_probability_diagnostics=summarize_probability_diagnostics(y_test, test_probs),
        regime_vol_p5=_regime_vol_p5,
        regime_vol_p95=_regime_vol_p95,
        training_feature_stats=_training_feature_stats,
        report_generation=report_generation,
        threshold_selection=threshold_selection,
        model_selection=model_selection,
    )
    model_store.save_model(model, slot, metadata)
    if slot == 'candidate' and model_store.has_model('current'):
        decision = deployment_summary['final_decision']
        current_meta = model_store.load_metadata('current') or {}
        normalized_current = model_store.normalize_metadata(
            'current',
            current_meta,
            review_context={
                'reviewed_at': model_store._now_utc_iso(),
                'review_state': 'retained_current_after_candidate_review',
                'promoted_to_current': False,
                'reviewed_candidate_train_date': candidate_created_at,
                'decision': deepcopy(decision),
                'source_slot': 'candidate',
                'decision_origin': 'policy_clean',
                'forced_promotion': False,
                'policy_decision_snapshot': deepcopy(decision),
                'operator_action': 'candidate_review_no_promotion',
                'promoted_via': 'trainer_candidate_evaluation',
            },
        )
        model_store.patch_metadata('current', normalized_current)
    return {
        'model': model,
        'slot': slot,
        'threshold': final_up_threshold,
        'down_threshold': final_down_threshold,
        'thresholds': metadata['thresholds'],
        'threshold_selection': metadata['threshold_selection'],
        'model_selection': metadata['model_selection'],
        'down_enabled': down_enabled,
        'live_side_enabled': metadata['live_side_enabled'],
        'deployment_gate': deployment_summary,
        'decision': deployment_summary['final_decision'],
        'test_metrics': up_test_metrics,
        'down_test_metrics': down_test_metrics,
        'effective_test_metrics': metadata['effective_metrics']['test'],
        'val_wr': up_val_reference['wr'],
        'val_trades': up_val_reference['trades_per_day'],
        'best_iteration': selected_iteration,
        'blocked': blocked,
        'promotable': deployment_summary['final_decision']['promotion_eligible'],
        'wf_results': wf_results,
        'report_info': report_info,
        'report_error': report_error,
        'report_generation': report_generation,
        'calibration': calibration_info,
        'warning_reason': candidate_warning_reason(deployment_summary),
    }