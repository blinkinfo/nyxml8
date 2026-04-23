"""Feature engineering for the BTCUSDT 5m next-candle binary pipeline.

Dataset contract
----------------
Each returned row is indexed by signal candle N, the candle that is still forming
when the signal is generated. Every feature for row N is computed strictly from
data through candle N-1. Candle N itself is excluded from feature construction.
The label for row N is the direction of candle N+1, and rows whose N+1 candle is
a doji are dropped.

Target semantics
----------------
Target = 1 when candle N+1 closes above its own open, and 0 when candle N+1
closes below its own open. Doji candle N+1 rows are excluded entirely.

36 features total: candle shape (7), volume (2), funding (2), OHLCV pressure (5),
time-of-day cyclical (4), volatility regime (2), momentum (4: rsi14,
candle_streak, price_in_range, ema_cross_5m), structure (3: body_vs_range5,
range_expansion, vwap_dist_20), Gate.io CVD taker flow (7: cvd_ratio,
cvd_delta_norm, cvd_cumulative_5, cvd_cumulative_20, cvd_trend_slope,
cvd_divergence, oi_change_5bar).
"""

from __future__ import annotations

import logging
from collections import deque

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature column order — MUST match exactly (36 features)
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "body_ratio_n1", "body_ratio_n2", "body_ratio_n3",
    "upper_wick_n1", "upper_wick_n2",
    "lower_wick_n1", "lower_wick_n2",
    "volume_ratio_n1", "volume_ratio_n2",
    "funding_rate", "funding_zscore",
    "body_ratio", "upper_wick_ratio", "lower_wick_ratio", "vol_zscore", "vol_trend",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "atr_percentile_24h", "vol_regime",
    "rsi14", "candle_streak", "price_in_range", "ema_cross_5m",
    "body_vs_range5", "range_expansion", "vwap_dist_20",
    "cvd_ratio", "cvd_delta_norm",
    "cvd_cumulative_5", "cvd_cumulative_20", "cvd_trend_slope",
    "cvd_divergence", "oi_change_5bar",
]


def compute_atr14(df: pd.DataFrame) -> pd.Series:
    """ATR14 using EWM (BLUEPRINT spec)."""
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()


def _asof_backward(left_ts: pd.Series, right: pd.DataFrame, right_cols: list[str]) -> pd.DataFrame:
    """
    Backward-fill lookup: for each timestamp in left_ts, find the last row in
    right where right['timestamp'] <= left_ts.  Uses pd.merge_asof (vectorized,
    C-level) instead of a Python row loop — identical semantics, ~100x faster.

    left_ts  : Series of tz-aware timestamps (may contain NaT), any name.
    right    : sorted DataFrame with a 'timestamp' column + right_cols.
    Returns  : DataFrame indexed 0..len(left_ts)-1 with right_cols,
               NaN where no prior right row exists or left_ts is NaT.
    """
    n = len(left_ts)
    left_df = pd.DataFrame({"_left_ts": left_ts.values, "_pos": np.arange(n)})

    col = left_df["_left_ts"]
    if col.dt.tz is None:
        col = col.dt.tz_localize("UTC")
    left_df["_left_ts"] = col.astype("datetime64[ms, UTC]")
    right = right.copy()
    ts_col = right["timestamp"]
    if ts_col.dt.tz is None:
        ts_col = ts_col.dt.tz_localize("UTC")
    right["timestamp"] = ts_col.astype("datetime64[ms, UTC]")

    valid_mask = left_df["_left_ts"].notna()
    left_valid = left_df[valid_mask].reset_index(drop=True)

    if left_valid.empty:
        return pd.DataFrame(np.nan, index=np.arange(n), columns=right_cols)

    merged = pd.merge_asof(
        left_valid,
        right[["timestamp"] + right_cols],
        left_on="_left_ts",
        right_on="timestamp",
        direction="backward",
    )

    result = (
        merged[["_pos"] + right_cols]
        .set_index("_pos")
        .reindex(np.arange(n))
    )
    return result.reset_index(drop=True)


def build_features(
    df5: pd.DataFrame,
    funding: pd.DataFrame,
    cvd: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the canonical training dataset.

    Returned rows are keyed by signal candle N. Features use only data through
    N-1, the target is the direction of N+1, and rows with doji N+1 candles are
    removed.
    """

    df5 = df5.copy().reset_index(drop=True)
    funding = funding.copy().reset_index(drop=True)

    df5 = df5.sort_values("timestamp").reset_index(drop=True)
    funding = funding.sort_values("timestamp").reset_index(drop=True)

    for df in [df5, funding]:
        df["timestamp"] = df["timestamp"].astype("datetime64[ms, UTC]")

    atr5 = compute_atr14(df5)

    df5["body_ratio_n1"] = (df5["close"].shift(1) - df5["open"].shift(1)) / atr5.shift(1)
    df5["body_ratio_n2"] = (df5["close"].shift(2) - df5["open"].shift(2)) / atr5.shift(2)
    df5["body_ratio_n3"] = (df5["close"].shift(3) - df5["open"].shift(3)) / atr5.shift(3)

    df5["upper_wick_n1"] = (
        df5["high"].shift(1) - df5[["open", "close"]].shift(1).max(axis=1)
    ) / atr5.shift(1)
    df5["upper_wick_n2"] = (
        df5["high"].shift(2) - df5[["open", "close"]].shift(2).max(axis=1)
    ) / atr5.shift(2)

    df5["lower_wick_n1"] = (
        df5[["open", "close"]].shift(1).min(axis=1) - df5["low"].shift(1)
    ) / atr5.shift(1)
    df5["lower_wick_n2"] = (
        df5[["open", "close"]].shift(2).min(axis=1) - df5["low"].shift(2)
    ) / atr5.shift(2)

    vol_mean_n1 = df5["volume"].shift(2).rolling(20).mean()
    df5["volume_ratio_n1"] = df5["volume"].shift(1) / vol_mean_n1
    vol_mean_n2 = df5["volume"].shift(3).rolling(20).mean()
    df5["volume_ratio_n2"] = df5["volume"].shift(2) / vol_mean_n2

    ts_n1 = df5["timestamp"].shift(1)

    funding["funding_zscore"] = (
        funding["funding_rate"] - funding["funding_rate"].rolling(24, min_periods=2).mean()
    ) / funding["funding_rate"].rolling(24, min_periods=2).std()
    funding.loc[funding["funding_rate"].rolling(24, min_periods=2).std() == 0, "funding_zscore"] = np.nan

    rf = _asof_backward(ts_n1, funding, ["funding_rate", "funding_zscore"])
    df5["funding_rate"] = rf["funding_rate"].values
    df5["funding_zscore"] = rf["funding_zscore"].values

    hl_range = (df5["high"] - df5["low"]).clip(lower=1e-9)
    body = df5["close"] - df5["open"]

    df5["body_ratio"] = (body / hl_range).clip(-1.0, 1.0).shift(1)
    upper_wick = df5["high"] - df5[["open", "close"]].max(axis=1)
    df5["upper_wick_ratio"] = (upper_wick / hl_range).clip(0.0, 1.0).shift(1)
    lower_wick = df5[["open", "close"]].min(axis=1) - df5["low"]
    df5["lower_wick_ratio"] = (lower_wick / hl_range).clip(0.0, 1.0).shift(1)

    vol_mean20 = df5["volume"].rolling(20).mean()
    vol_std20 = df5["volume"].rolling(20).std(ddof=1).clip(lower=1e-8)
    df5["vol_zscore"] = ((df5["volume"] - vol_mean20) / vol_std20).shift(1)

    vol_ma5 = df5["volume"].rolling(5).mean()
    vol_ma20 = df5["volume"].rolling(20).mean().clip(lower=1e-8)
    df5["vol_trend"] = (vol_ma5 / vol_ma20).shift(1)

    ts_n1_series = df5["timestamp"].shift(1)
    hour_raw = ts_n1_series.dt.hour
    dow_raw = ts_n1_series.dt.dayofweek
    df5["hour_sin"] = np.sin(2 * np.pi * hour_raw / 24)
    df5["hour_cos"] = np.cos(2 * np.pi * hour_raw / 24)
    df5["dow_sin"] = np.sin(2 * np.pi * dow_raw / 7)
    df5["dow_cos"] = np.cos(2 * np.pi * dow_raw / 7)

    _ATR_WINDOW = 288
    atr_shifted = atr5.shift(1)

    def _rolling_percentile(s: pd.Series, w: int) -> pd.Series:
        def _pct(x: np.ndarray) -> float:
            x = x[~np.isnan(x)]
            if len(x) < 2:
                return np.nan
            return float(np.sum(x[:-1] < x[-1])) / max(len(x) - 1, 1)
        return s.rolling(w, min_periods=14).apply(_pct, raw=True)

    df5["atr_percentile_24h"] = _rolling_percentile(atr_shifted, _ATR_WINDOW)
    roll = atr_shifted.rolling(_ATR_WINDOW, min_periods=14)
    atr_roll_mean = roll.mean()
    atr_roll_std = roll.std()
    df5["vol_regime"] = (atr_shifted - atr_roll_mean) / atr_roll_std.clip(lower=1e-10)

    _delta = df5["close"].diff()
    _gain = _delta.clip(lower=0)
    _loss = (-_delta).clip(lower=0)
    _avg_gain = _gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    _avg_loss = _loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    _rs = _avg_gain / _avg_loss.clip(lower=1e-10)
    _rsi = 100.0 - (100.0 / (1.0 + _rs))
    df5["rsi14"] = _rsi.shift(1)

    _direction = np.sign(df5["close"] - df5["open"])
    _same_as_prev = (_direction == _direction.shift(1)) & (_direction != 0)
    _streak = _same_as_prev.groupby((~_same_as_prev).cumsum()).cumsum()
    _streak = _streak.where(_direction != 0, 0).astype(float)
    df5["candle_streak"] = _streak.shift(1)

    _rolling_high = df5["high"].shift(1).rolling(20, min_periods=5).max()
    _rolling_low = df5["low"].shift(1).rolling(20, min_periods=5).min()
    _rng = (_rolling_high - _rolling_low).clip(lower=1e-10)
    df5["price_in_range"] = (df5["close"].shift(1) - _rolling_low) / _rng

    _ema9_5m = df5["close"].ewm(span=9, adjust=False).mean()
    _ema21_5m = df5["close"].ewm(span=21, adjust=False).mean()
    df5["ema_cross_5m"] = np.sign(_ema9_5m - _ema21_5m).shift(1)

    _5bar_high = df5["high"].shift(1).rolling(5, min_periods=2).max()
    _5bar_low = df5["low"].shift(1).rolling(5, min_periods=2).min()
    _5bar_range = (_5bar_high - _5bar_low).clip(lower=1e-9)
    df5["body_vs_range5"] = (df5["close"].shift(1) - df5["open"].shift(1)).abs() / _5bar_range

    _prior_high = df5["high"].shift(6).rolling(5, min_periods=2).max()
    _prior_low = df5["low"].shift(6).rolling(5, min_periods=2).min()
    _prior_range = (_prior_high - _prior_low).clip(lower=1e-9)
    df5["range_expansion"] = _5bar_range / _prior_range

    _cv_20 = (df5["close"].shift(1) * df5["volume"].shift(1)).rolling(20, min_periods=5).sum()
    _v_20 = df5["volume"].shift(1).rolling(20, min_periods=5).sum().clip(lower=1e-9)
    _vwap20 = _cv_20 / _v_20
    df5["vwap_dist_20"] = (df5["close"].shift(1) - _vwap20) / atr5.shift(1).clip(lower=1e-9)

    cvd_available = (
        cvd is not None
        and not cvd.empty
        and "long_taker_size" in cvd.columns
        and "short_taker_size" in cvd.columns
    )

    if cvd_available:
        cvd_clean = cvd.copy().reset_index(drop=True)
        cvd_clean["timestamp"] = cvd_clean["timestamp"].astype("datetime64[ms, UTC]")
        cvd_clean = cvd_clean.sort_values("timestamp").reset_index(drop=True)

        _total = (cvd_clean["long_taker_size"] + cvd_clean["short_taker_size"]).clip(lower=1e-9)
        cvd_clean["cvd_ratio"] = (cvd_clean["long_taker_size"] / _total).clip(0.0, 1.0)
        cvd_clean["cvd_delta"] = cvd_clean["long_taker_size"] - cvd_clean["short_taker_size"]

        _df5_atr = pd.DataFrame({
            "timestamp": df5["timestamp"].values,
            "atr5_for_cvd": atr5.values,
        })
        _atr_merged = _asof_backward(cvd_clean["timestamp"], _df5_atr, ["atr5_for_cvd"])
        _cvd_atr = _atr_merged["atr5_for_cvd"].clip(lower=1e-9)
        _atr_s1 = _cvd_atr.shift(1)

        cvd_clean["cvd_cumulative_5"] = (
            cvd_clean["cvd_delta"].rolling(5, min_periods=2).sum().shift(1)
            / _atr_s1.clip(lower=1e-9)
        )
        cvd_clean["cvd_cumulative_20"] = (
            cvd_clean["cvd_delta"].rolling(20, min_periods=5).sum().shift(1)
            / _atr_s1.clip(lower=1e-9)
        )

        def _slope(vals: np.ndarray) -> float:
            v = vals[~np.isnan(vals)]
            if len(v) < 3:
                return np.nan
            x = np.arange(len(v), dtype=np.float64)
            try:
                return float(np.polyfit(x, v, 1)[0])
            except Exception:
                return np.nan

        cvd_clean["cvd_trend_slope"] = (
            cvd_clean["cvd_delta"]
            .rolling(10, min_periods=3)
            .apply(_slope, raw=True)
            .shift(1)
            / _atr_s1.clip(lower=1e-9)
        )

        _df5_body = pd.DataFrame({
            "timestamp": df5["timestamp"].values,
            "body5_sum": (df5["close"] - df5["open"]).rolling(5, min_periods=2).sum().shift(1).values,
        })
        _body_merged = _asof_backward(cvd_clean["timestamp"], _df5_body, ["body5_sum"])
        _price_dir_5 = np.sign(_body_merged["body5_sum"].values)
        _cvd_dir_5 = np.sign(cvd_clean["cvd_delta"].rolling(5, min_periods=2).sum().shift(1).values)
        _div_raw = np.where(
            (_price_dir_5 == 0) | (_cvd_dir_5 == 0),
            0.0,
            np.where(_price_dir_5 != _cvd_dir_5, 1.0, -1.0),
        )
        cvd_clean["cvd_divergence"] = _div_raw

        _oi_col = "open_interest"
        if _oi_col in cvd_clean.columns:
            _oi_s1 = cvd_clean[_oi_col].shift(1)
            _oi_s6 = cvd_clean[_oi_col].shift(6)
            cvd_clean["oi_change_5bar"] = ((_oi_s1 - _oi_s6) / _oi_s6.abs().clip(lower=1e-9))
        else:
            cvd_clean["oi_change_5bar"] = 0.0

        _cvd_cols = [
            "cvd_ratio", "cvd_delta",
            "cvd_cumulative_5", "cvd_cumulative_20", "cvd_trend_slope",
            "cvd_divergence", "oi_change_5bar",
        ]
        rcvd = _asof_backward(ts_n1, cvd_clean, _cvd_cols)
        df5["cvd_ratio"] = rcvd["cvd_ratio"].values
        df5["cvd_delta_norm"] = rcvd["cvd_delta"].values / atr5.shift(1).clip(lower=1e-9).values
        df5["cvd_cumulative_5"] = rcvd["cvd_cumulative_5"].values
        df5["cvd_cumulative_20"] = rcvd["cvd_cumulative_20"].values
        df5["cvd_trend_slope"] = rcvd["cvd_trend_slope"].values
        df5["cvd_divergence"] = rcvd["cvd_divergence"].values
        df5["oi_change_5bar"] = rcvd["oi_change_5bar"].values
    else:
        log.warning(
            "build_features: CVD data not provided or empty — using neutral defaults "
            "(cvd_ratio=0.5, cvd_delta_norm=0.0, cvd_cumulative_5=0.0, "
            "cvd_cumulative_20=0.0, cvd_trend_slope=0.0, cvd_divergence=0.0, "
            "oi_change_5bar=0.0)"
        )
        df5["cvd_ratio"] = 0.5
        df5["cvd_delta_norm"] = 0.0
        df5["cvd_cumulative_5"] = 0.0
        df5["cvd_cumulative_20"] = 0.0
        df5["cvd_trend_slope"] = 0.0
        df5["cvd_divergence"] = 0.0
        df5["oi_change_5bar"] = 0.0

    next_open = df5["open"].shift(-1)
    next_close = df5["close"].shift(-1)
    next_body = next_close - next_open
    df5["target"] = np.where(next_body > 0, 1.0, np.where(next_body < 0, 0.0, np.nan))

    all_cols = FEATURE_COLS + ["target"]
    df_out = df5[["timestamp"] + all_cols].dropna(subset=all_cols).copy()
    df_out["target"] = df_out["target"].astype(int)
    log.info(
        "build_features: %d rows after strict N-1 feature / N+1 target filtering (started with %d)",
        len(df_out),
        len(df5),
    )
    return df_out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Live feature computation
# ---------------------------------------------------------------------------

def _validate_live_inputs(df5_live: pd.DataFrame) -> tuple[bool, str | None]:
    """Basic structural validation before canonical live feature construction."""
    required_ohlcv = {"timestamp", "open", "high", "low", "close", "volume"}
    if df5_live is None or df5_live.empty:
        return False, "df5_live is empty"
    missing = sorted(required_ohlcv - set(df5_live.columns))
    if missing:
        return False, f"df5_live missing columns: {', '.join(missing)}"
    return True, None


def _build_live_funding_frame(
    df5_live: pd.DataFrame,
    funding_rate_float: float | None,
    funding_records: deque,
) -> pd.DataFrame:
    """Materialize a live funding frame using real settlement timestamps."""
    timestamped_records: list[dict[str, object]] = []
    bare_rates: list[float] = []

    for item in funding_records:
        if isinstance(item, dict) and "timestamp" in item and "funding_rate" in item:
            ts = pd.to_datetime(item["timestamp"], utc=True)
            rate = float(item["funding_rate"])
            if pd.notna(ts) and pd.notna(rate):
                timestamped_records.append({"timestamp": ts, "funding_rate": rate})
        else:
            try:
                rate = float(item)
            except (TypeError, ValueError):
                continue
            if pd.notna(rate):
                bare_rates.append(rate)

    if timestamped_records:
        funding_df = pd.DataFrame(timestamped_records)
        funding_df = funding_df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
        return funding_df

    if bare_rates:
        anchor_idx = -2 if len(df5_live) >= 2 else -1
        last_ts = pd.Timestamp(df5_live["timestamp"].iloc[anchor_idx])
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        else:
            last_ts = last_ts.tz_convert("UTC")
        settlement_hour = (last_ts.hour // 8) * 8
        last_settlement = last_ts.replace(hour=settlement_hour, minute=0, second=0, microsecond=0)
        timestamps = pd.date_range(end=last_settlement, periods=len(bare_rates), freq="8h", tz="UTC")
        return pd.DataFrame({"timestamp": timestamps, "funding_rate": bare_rates})

    if funding_rate_float is not None and pd.notna(funding_rate_float):
        anchor_idx = -2 if len(df5_live) >= 2 else -1
        last_ts = pd.Timestamp(df5_live["timestamp"].iloc[anchor_idx])
        if last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        else:
            last_ts = last_ts.tz_convert("UTC")
        settlement_hour = (last_ts.hour // 8) * 8
        last_settlement = last_ts.replace(hour=settlement_hour, minute=0, second=0, microsecond=0)
        return pd.DataFrame({"timestamp": [last_settlement], "funding_rate": [float(funding_rate_float)]})

    return pd.DataFrame(columns=["timestamp", "funding_rate"])


def build_live_features(
    df5_live: pd.DataFrame,
    funding_rate_float: float | None,
    funding_records: deque,
    cvd_live: pd.DataFrame | None = None,
) -> "tuple[np.ndarray, list[str]] | tuple[None, list[str]]":
    """Build the live feature row for the current signal candle N.

    The incoming live frame may include the still-forming candle N. That row is
    explicitly excluded before feature selection so the returned feature vector is
    aligned to signal candle N and uses only candles through N-1.
    """
    ok, validation_error = _validate_live_inputs(df5_live)
    if not ok:
        log.warning("build_live_features: %s", validation_error)
        return None, []

    try:
        df5 = df5_live.copy().reset_index(drop=True)
        df5["timestamp"] = pd.to_datetime(df5["timestamp"], utc=True).astype("datetime64[ms, UTC]")
        df5.sort_values("timestamp", inplace=True)
        df5.reset_index(drop=True, inplace=True)
        if df5["timestamp"].duplicated().any():
            dupes = int(df5["timestamp"].duplicated().sum())
            log.warning(
                "build_live_features: df5 contains %d duplicate timestamps; keeping last occurrence",
                dupes,
            )
            df5.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
            df5.reset_index(drop=True, inplace=True)

        funding_df = _build_live_funding_frame(df5, funding_rate_float, funding_records)

        cvd_df = None
        if cvd_live is not None and not cvd_live.empty:
            cvd_df = cvd_live.copy().reset_index(drop=True)
            if "timestamp" in cvd_df.columns:
                cvd_df["timestamp"] = pd.to_datetime(cvd_df["timestamp"], utc=True).astype("datetime64[ms, UTC]")
                cvd_df.sort_values("timestamp", inplace=True)
                cvd_df.drop_duplicates(subset=["timestamp"], keep="last", inplace=True)
                cvd_df.reset_index(drop=True, inplace=True)

        feat_df = build_features(df5, funding_df, cvd_df)
        if feat_df.empty:
            log.warning("build_live_features: canonical build_features() returned no usable rows")
            return None, []

        signal_ts = df5["timestamp"].iloc[-1]
        feat_df = feat_df[feat_df["timestamp"] < signal_ts].reset_index(drop=True)
        if feat_df.empty:
            log.warning("build_live_features: no canonical feature row remained after excluding the current candle")
            return None, []

        latest = feat_df.iloc[-1]
        row = latest[FEATURE_COLS].to_numpy(dtype=np.float64, copy=True).reshape(1, -1)
        nan_features = [FEATURE_COLS[i] for i, value in enumerate(row[0]) if np.isnan(value)]
        if nan_features:
            log.warning("build_live_features: NaN in canonical feature row, skipping inference. NaN features: %s", nan_features)
            return None, nan_features

        return row, []

    except Exception:
        log.exception("build_live_features: canonical live feature construction failed")
        return None, []
