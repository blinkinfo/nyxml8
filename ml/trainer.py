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


class DeploymentBlockedError(Exception):
    """Raised when a candidate fails hard deployment gates."""


def _coerce_utc_timestamp(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        if pd.isna(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def _period_days(n_rows: int, minutes_per_row: int = 5) -> float:
    return float(n_rows * minutes_per_row / 1440.0)


def _ev_per_trade(wr: float, payout: float) -> float:
    return float(wr * (1.0 + payout) - 1.0)


def _ev_per_day(wr: float, tpd: float, payout: float) -> float:
    return float(_ev_per_trade(wr, payout) * tpd)


def _ensure_binary_probs(probs: np.ndarray) -> np.ndarray:
    arr = np.asarray(probs, dtype=float)
    return np.clip(arr, 1e-6, 1.0 - 1e-6)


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


def build_deployment_summary(up_metrics: dict, down_metrics: dict) -> dict:
    up_gate = evaluate_deployment_gate(up_metrics)
    down_gate = evaluate_deployment_gate(down_metrics)
    return {
        'gate_version': 'strict_next_candle_v2_ev_wr_coverage',
        'payout': float(ML_PAYOUT_RATIO),
        'minimums': {
            'wr': float(MIN_DEPLOYMENT_WR),
            'ev_per_day': float(MIN_DEPLOYMENT_EV_PER_DAY),
            'trades_per_day': float(MIN_DEPLOYMENT_TRADES_PER_DAY),
        },
        'up': up_gate,
        'down': down_gate,
        'promotable': bool(up_gate['passed']),
        'down_enabled': bool(down_gate['passed']),
    }


def candidate_warning_reason(deployment_summary: dict) -> str | None:
    if deployment_summary.get('promotable'):
        return None
    failed = deployment_summary.get('up', {}).get('failed_checks', [])
    if not failed:
        return 'Candidate failed deployment gate.'
    return 'Candidate saved but not promotable; failed UP gate checks: ' + ', '.join(failed)


def calibrate_probabilities(train_probs: np.ndarray, y_train: np.ndarray, apply_probs: np.ndarray) -> tuple[np.ndarray, dict]:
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
    }
    if len(y_train) < CALIBRATION_MIN_SAMPLES or len(np.unique(y_train)) < 2:
        return apply_probs.copy(), info
    try:
        from sklearn.linear_model import LogisticRegression
        logits = np.log(train_probs / (1.0 - train_probs)).reshape(-1, 1)
        clf = LogisticRegression(solver='lbfgs')
        clf.fit(logits, y_train)
        apply_logits = np.log(apply_probs / (1.0 - apply_probs)).reshape(-1, 1)
        calibrated = clf.predict_proba(apply_logits)[:, 1]
        info.update({
            'method': 'platt_logit',
            'fitted': True,
            'coef': float(clf.coef_[0][0]),
            'intercept': float(clf.intercept_[0]),
        })
        return _ensure_binary_probs(calibrated), info
    except Exception as exc:
        log.warning('calibrate_probabilities: fallback to identity due to error: %s', exc)
        info['error'] = str(exc)
        return apply_probs.copy(), info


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


def sweep_threshold(probs: np.ndarray, y_true: np.ndarray, lo: float = THRESHOLD_LO, hi: float = THRESHOLD_HI, step_coarse: float = THRESHOLD_STEP_COARSE, payout: float = ML_PAYOUT_RATIO) -> tuple[float, dict]:
    coarse = _threshold_candidates(probs, y_true, lo=lo, hi=hi, step=step_coarse, payout=payout)
    if not coarse:
        fallback = evaluate_side_at_threshold(probs, y_true, lo, payout=payout)
        return float(lo), fallback
    eligible_coarse = [c for c in coarse if c['wr'] >= MIN_WR_FOR_SELECTION]
    best_coarse = max(eligible_coarse or coarse, key=lambda c: (c['ev_per_day'], c['wr'], c['trades_per_day'], -c['threshold']))
    fine_lo = max(lo, round(best_coarse['threshold'] - 0.02, 4))
    fine_hi = min(hi, round(best_coarse['threshold'] + 0.02, 4))
    fine = _threshold_candidates(probs, y_true, lo=fine_lo, hi=fine_hi, step=THRESHOLD_STEP_FINE, payout=payout)
    eligible_fine = [c for c in fine if c['wr'] >= MIN_WR_FOR_SELECTION]
    best = max(eligible_fine or fine or [best_coarse], key=lambda c: (c['ev_per_day'], c['wr'], c['trades_per_day'], -c['threshold']))
    return float(best['threshold']), best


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
        raw_train_probs = _ensure_binary_probs(model.predict(X_train))
        raw_val_probs = _ensure_binary_probs(model.predict(X_val))
        raw_test_probs = _ensure_binary_probs(model.predict(X_test))
        val_probs, calibration = calibrate_probabilities(raw_train_probs, y_train, raw_val_probs)
        test_probs, _ = calibrate_probabilities(raw_train_probs, y_train, raw_test_probs)
        up_threshold, up_val_metrics = sweep_threshold(val_probs, y_val, payout=payout)
        down_threshold, down_val_metrics = sweep_threshold(1.0 - val_probs, 1 - y_val, payout=payout)
        up_test_metrics = evaluate_side_at_threshold(test_probs, y_test, up_threshold, payout=payout)
        down_test_metrics = evaluate_side_at_threshold(1.0 - test_probs, 1 - y_test, down_threshold, payout=payout)
        fold_results.append({
            'fold': split['fold'],
            'train_size': int(len(X_train)),
            'val_size': int(len(X_val)),
            'test_size': int(len(X_test)),
            'gap_rows': int(split['gap_rows']),
            'up_threshold': up_threshold,
            'down_threshold': down_threshold,
            'up_val_metrics': up_val_metrics,
            'down_val_metrics': down_val_metrics,
            'up_test_metrics': up_test_metrics,
            'down_test_metrics': down_test_metrics,
            'up_gate': evaluate_deployment_gate(up_test_metrics),
            'down_gate': evaluate_deployment_gate(down_test_metrics),
            'calibration': calibration,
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


def aggregate_wf_thresholds(wf_results: dict) -> tuple[float, float]:
    fold_results = wf_results.get('fold_results', [])
    if not fold_results:
        return 0.5, 0.5
    up_threshold = float(np.median([r['up_threshold'] for r in fold_results]))
    down_threshold = float(np.median([r['down_threshold'] for r in fold_results]))
    return up_threshold, down_threshold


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


def _apply_excel_formatting(workbook: Workbook) -> None:
    if Workbook is None:
        return
    header_fill = PatternFill(fill_type='solid', fgColor='1F4E78')
    header_font = Font(color='FFFFFF', bold=True)
    header_alignment = Alignment(horizontal='center', vertical='center')
    datetime_formats = {'feature_timestamp_utc', 'trade_start_utc', 'trade_end_utc'}
    percent_formats = {'probability', 'threshold', 'p_up', 'p_down', 'wr_pct'}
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
                elif header in {'is_win', 'utc_hour', 'total_trades', 'up_trades', 'down_trades', 'wins', 'losses'}:
                    cell.number_format = '0'
                text_value = '' if cell.value is None else str(cell.value)
                max_len = max(max_len, len(text_value))
            ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 28)


def generate_trade_report(*, timestamps_val: pd.Series, timestamps_test: pd.Series, val_probs: np.ndarray, test_probs: np.ndarray, y_val: np.ndarray, y_test: np.ndarray, up_threshold: float, down_threshold: float, slot: str, output_dir: str | Path | None = None) -> dict:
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
    _apply_excel_formatting(workbook)
    timestamp_now = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    report_path = out_dir / f'retrain_trade_report_{slot}_{timestamp_now}.xlsx'
    workbook.save(report_path)
    return {'path': str(report_path), 'trade_rows': int(len(trade_df)), 'hourly_rows': int(len(hourly_df)), 'datasets': sorted(trade_df['dataset'].unique().tolist()) if not trade_df.empty else ['val', 'test']}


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
    final_up_threshold, final_down_threshold = aggregate_wf_thresholds(wf_results)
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
    raw_train_probs = _ensure_binary_probs(model.predict(X_train))
    raw_val_probs = _ensure_binary_probs(model.predict(X_val))
    raw_test_probs = _ensure_binary_probs(model.predict(X_test))
    val_probs, calibration_info = calibrate_probabilities(raw_train_probs, y_train, raw_val_probs)
    test_probs, _ = calibrate_probabilities(raw_train_probs, y_train, raw_test_probs)
    up_val_reference = evaluate_side_at_threshold(val_probs, y_val, final_up_threshold, payout=ML_PAYOUT_RATIO)
    down_val_reference = evaluate_side_at_threshold(1.0 - val_probs, 1 - y_val, final_down_threshold, payout=ML_PAYOUT_RATIO)
    up_test_metrics = evaluate_side_at_threshold(test_probs, y_test, final_up_threshold, payout=ML_PAYOUT_RATIO)
    down_test_metrics = evaluate_side_at_threshold(1.0 - test_probs, 1 - y_test, final_down_threshold, payout=ML_PAYOUT_RATIO)
    deployment_summary = build_deployment_summary(up_test_metrics, down_test_metrics)
    blocked = not deployment_summary['promotable']
    down_enabled = deployment_summary['down_enabled']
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
    report_info = None
    report_error = None
    try:
        report_info = generate_trade_report(timestamps_val=ts_val, timestamps_test=ts_test, val_probs=val_probs, test_probs=test_probs, y_val=y_val, y_test=y_test, up_threshold=final_up_threshold, down_threshold=final_down_threshold, slot=slot)
    except Exception as report_exc:
        report_error = str(report_exc)
        log.exception('train: failed to generate Excel trade report (non-fatal)')
    candidate_created_at = datetime.utcnow().isoformat()
    metadata = {
        'train_date': candidate_created_at,
        'candidate_created_at': candidate_created_at,
        'slot': slot,
        'task_contract': 'features_through_N_minus_1_predict_N_plus_1_doji_dropped',
        'data_start': _data_start,
        'data_end': _data_end,
        'sample_count': int(n),
        'train_size': int(len(X_train)),
        'val_size': int(len(X_val)),
        'test_size': int(len(X_test)),
        'best_iteration': int(model.best_iteration or 0),
        'feature_cols': FEATURE_COLS,
        'payout': ML_PAYOUT_RATIO,
        'threshold_source': 'walk_forward_validation_median_side_aware',
        'threshold': final_up_threshold,
        'down_threshold': final_down_threshold,
        'down_enabled': bool(down_enabled),
        'blocked': bool(blocked),
        'promotable': bool(deployment_summary['promotable']),
        'promotion_state': 'candidate' if slot == 'candidate' else 'current',
        'deployment_gate': deployment_summary,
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
        'val_risk': _val_risk,
        'test_risk': _test_risk,
        'down_val_risk': _down_val_risk,
        'down_test_risk': _down_test_risk,
        'wf_results': wf_results,
        'wf_avg_wr': wf_results['avg_up_wr'],
        'wf_std_wr': wf_results['std_up_wr'],
        'wf_avg_down_wr': wf_results['avg_down_wr'],
        'wf_std_down_wr': wf_results['std_down_wr'],
        'calibration': calibration_info,
        'val_probability_diagnostics': summarize_probability_diagnostics(y_val, val_probs),
        'test_probability_diagnostics': summarize_probability_diagnostics(y_test, test_probs),
        'regime_vol_p5': _regime_vol_p5,
        'regime_vol_p95': _regime_vol_p95,
        'training_feature_stats': _training_feature_stats,
        'report_path': report_info['path'] if report_info else None,
        'report_trade_rows': report_info['trade_rows'] if report_info else 0,
        'report_hourly_rows': report_info['hourly_rows'] if report_info else 0,
        'report_error': report_error,
    }
    model_store.save_model(model, slot, metadata)
    return {
        'model': model,
        'slot': slot,
        'threshold': final_up_threshold,
        'down_threshold': final_down_threshold,
        'down_enabled': down_enabled,
        'deployment_gate': deployment_summary,
        'test_metrics': up_test_metrics,
        'down_test_metrics': down_test_metrics,
        'val_wr': up_val_reference['wr'],
        'val_trades': up_val_reference['trades_per_day'],
        'best_iteration': model.best_iteration,
        'blocked': blocked,
        'promotable': deployment_summary['promotable'],
        'wf_results': wf_results,
        'report_info': report_info,
        'report_error': report_error,
        'calibration': calibration_info,
        'warning_reason': candidate_warning_reason(deployment_summary),
    }
