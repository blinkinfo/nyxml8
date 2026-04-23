import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.features import compute_atr14, FEATURE_COLS
import config as cfg


def make_ohlcv(n=100, seed=42):
    rng = np.random.default_rng(seed)
    close = 50000 + np.cumsum(rng.normal(0, 100, n))
    open_ = close + rng.normal(0, 50, n)
    high = np.maximum(close, open_) + rng.uniform(0, 100, n)
    low = np.minimum(close, open_) - rng.uniform(0, 100, n)
    vol = rng.uniform(10, 100, n)
    ts = pd.date_range('2025-01-01', periods=n, freq='5min', tz='UTC')
    return pd.DataFrame({'timestamp': ts, 'open': open_, 'high': high, 'low': low, 'close': close, 'volume': vol})


def test_feature_count():
    assert len(FEATURE_COLS) == 36


def test_feature_order():
    expected = ['body_ratio_n1', 'body_ratio_n2', 'body_ratio_n3',
                'upper_wick_n1', 'upper_wick_n2', 'lower_wick_n1', 'lower_wick_n2',
                'volume_ratio_n1', 'volume_ratio_n2',
                'funding_rate', 'funding_zscore',
                'body_ratio', 'upper_wick_ratio', 'lower_wick_ratio', 'vol_zscore', 'vol_trend',
                'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
                'atr_percentile_24h', 'vol_regime',
                'rsi14', 'candle_streak', 'price_in_range', 'ema_cross_5m',
                'body_vs_range5', 'range_expansion', 'vwap_dist_20',
                'cvd_ratio', 'cvd_delta_norm',
                'cvd_cumulative_5', 'cvd_cumulative_20', 'cvd_trend_slope',
                'cvd_divergence', 'oi_change_5bar']
    assert FEATURE_COLS == expected


def test_atr14_formula():
    df = make_ohlcv(50)
    atr = compute_atr14(df)
    assert (atr.dropna() > 0).all()
    assert atr.iloc[:13].isna().all()
    assert not pd.isna(atr.iloc[14])


def test_no_lookahead_body_ratio_n1():
    df = make_ohlcv(50)
    atr = compute_atr14(df)
    expected = (df['close'].iloc[19] - df['open'].iloc[19]) / atr.iloc[19]
    br_series = (df['close'].shift(1) - df['open'].shift(1)) / atr.shift(1)
    assert abs(br_series.iloc[20] - expected) < 1e-10


def test_train_val_test_split():
    n = 1000
    train_end = int(n * 0.75)
    val_start = int(train_end * 0.80)
    assert train_end == 750
    assert val_start == 600
    assert n - train_end == 250
    assert train_end - val_start == 150


def test_default_threshold_matches_blueprint():
    assert cfg.ML_DEFAULT_THRESHOLD == 0.535, (
        f"ML_DEFAULT_THRESHOLD is {cfg.ML_DEFAULT_THRESHOLD}, expected 0.535 "
        "(Blueprint Section 9 recommended threshold)"
    )


def test_asof_backward_vectorized_matches_searchsorted():
    from ml.features import _asof_backward

    rng = np.random.default_rng(0)
    n_left = 200
    n_right = 50
    right_ts = pd.date_range('2025-01-01', periods=n_right, freq='15min', tz='UTC')
    right = pd.DataFrame({
        'timestamp': right_ts,
        'val_a': rng.uniform(0, 1, n_right),
        'val_b': rng.uniform(100, 200, n_right),
    })
    left_ts = pd.date_range('2024-12-31 23:00', periods=n_left, freq='5min', tz='UTC')
    left_series = pd.Series(left_ts)
    result = _asof_backward(left_series, right, ['val_a', 'val_b'])

    right_ts_us = right['timestamp'].values.view(np.int64)
    expected_a = np.full(n_left, np.nan)
    expected_b = np.full(n_left, np.nan)
    for i, ts in enumerate(left_series):
        if pd.isna(ts):
            continue
        ts_us = pd.Timestamp(ts).value // 1000
        idx = np.searchsorted(right_ts_us, ts_us, side='right') - 1
        if idx >= 0 and right_ts_us[idx] <= ts_us:
            expected_a[i] = right['val_a'].iloc[idx]
            expected_b[i] = right['val_b'].iloc[idx]

    got_a = result['val_a'].values
    got_b = result['val_b'].values
    nan_mask_a = np.isnan(expected_a)
    nan_mask_b = np.isnan(expected_b)
    assert np.array_equal(nan_mask_a, np.isnan(got_a))
    assert np.array_equal(nan_mask_b, np.isnan(got_b))
    np.testing.assert_array_equal(got_a[~nan_mask_a], expected_a[~nan_mask_a])
    np.testing.assert_array_equal(got_b[~nan_mask_b], expected_b[~nan_mask_b])


def test_asof_backward_nat_handling():
    from ml.features import _asof_backward

    n_right = 20
    right_ts = pd.date_range('2025-01-01', periods=n_right, freq='15min', tz='UTC')
    right = pd.DataFrame({
        'timestamp': right_ts,
        'val_a': np.arange(n_right, dtype=float),
    })
    valid_ts = pd.date_range('2025-01-01 00:05', periods=9, freq='5min', tz='UTC')
    left_with_nat = pd.Series([pd.NaT] + list(valid_ts), dtype='datetime64[ns, UTC]')
    result = _asof_backward(left_with_nat, right, ['val_a'])

    assert len(result) == 10
    assert pd.isna(result['val_a'].iloc[0])
    assert result['val_a'].iloc[1:].notna().any()


def test_live_features_match_training_for_latest_closed_5m_row():
    from collections import deque
    from ml.features import build_features, build_live_features

    rng = np.random.default_rng(7)
    n5 = 450
    ts_5m = pd.date_range('2026-01-01', periods=n5, freq='5min', tz='UTC')
    close = 50000 + np.cumsum(rng.normal(0, 20, n5))
    open_ = close + rng.normal(0, 5, n5)
    high = np.maximum(open_, close) + rng.uniform(0, 8, n5)
    low = np.minimum(open_, close) - rng.uniform(0, 8, n5)
    vol = rng.uniform(50, 200, n5)
    df5 = pd.DataFrame({'timestamp': ts_5m, 'open': open_, 'high': high, 'low': low, 'close': close, 'volume': vol})

    funding_ts = pd.date_range(ts_5m.min() - pd.Timedelta('16h'), ts_5m.max() + pd.Timedelta('1h'), freq='8h', tz='UTC')
    funding = pd.DataFrame({'timestamp': funding_ts, 'funding_rate': rng.normal(0, 0.0001, len(funding_ts))})

    train_feat = build_features(df5, funding)
    expected = train_feat[FEATURE_COLS].iloc[-1].to_numpy()
    assert train_feat['timestamp'].iloc[-1] == df5['timestamp'].iloc[-2]
    live_funding_records = deque(
        funding.tail(24).to_dict('records'),
        maxlen=24,
    )
    live_row, nan_features = build_live_features(
        df5.copy(),
        float(funding['funding_rate'].iloc[-1]),
        live_funding_records,
    )

    assert live_row is not None, f"build_live_features returned None; nan_features={nan_features}"
    assert nan_features == [], f"Unexpected NaN features: {nan_features}"
    np.testing.assert_allclose(live_row[0], expected, rtol=0.0, atol=1e-12)


def test_fetch_funding_mock():
    from unittest.mock import patch, MagicMock
    import ml.data_fetcher as df_module
    from ml.data_fetcher import fetch_funding

    now_ms = 1_700_000_000_000
    start_ms = now_ms - 10 * 24 * 3600 * 1000
    end_ms = now_ms

    ccxt_ts_1 = end_ms - 3 * 8 * 3600 * 1000
    ccxt_ts_2 = end_ms - 2 * 8 * 3600 * 1000
    ccxt_ts_3 = end_ms - 1 * 8 * 3600 * 1000
    ccxt_page1 = [
        {"timestamp": ccxt_ts_1, "fundingRate": 0.0001},
        {"timestamp": ccxt_ts_2, "fundingRate": 0.0002},
        {"timestamp": ccxt_ts_3, "fundingRate": 0.0003},
    ]
    ccxt_page2 = [{"timestamp": ccxt_ts_3, "fundingRate": 0.0003}]

    mock_exchange = MagicMock()
    mock_exchange.fetch_funding_rate_history.side_effect = [ccxt_page1, ccxt_page2]

    interval_ms = 8 * 3600 * 1000

    def make_rest_items(ts_list):
        return [{"settleTime": str(ts), "fundingRate": str(round(0.0001 * (i + 1), 6))}
                for i, ts in enumerate(ts_list)]

    rest_page1_ts = [end_ms - i * interval_ms for i in range(1, 6)]
    rest_page1_items = make_rest_items(rest_page1_ts)
    rest_page2_ts = [end_ms - i * interval_ms for i in range(5, 11)]
    rest_page2_ts.append(start_ms - interval_ms)
    rest_page2_ts.append(rest_page1_ts[-1])
    rest_page2_items = make_rest_items(rest_page2_ts)
    rest_page3_items = []

    def mock_httpx_get(url, params=None, **kwargs):
        page = int((params or {}).get("page_num", 1))
        if page == 1:
            items = rest_page1_items
        elif page == 2:
            items = rest_page2_items
        else:
            items = rest_page3_items
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"data": {"resultList": items}}
        mock_resp.raise_for_status.return_value = None
        return mock_resp

    with patch.object(df_module.ccxt, "mexc", return_value=mock_exchange), \
         patch("ml.data_fetcher.httpx.Client") as mock_client_cls, \
         patch("ml.data_fetcher.time.sleep"):
        mock_client_instance = MagicMock()
        mock_client_instance.__enter__ = MagicMock(return_value=mock_client_instance)
        mock_client_instance.__exit__ = MagicMock(return_value=False)
        mock_client_instance.get.side_effect = mock_httpx_get
        mock_client_cls.return_value = mock_client_instance
        result = fetch_funding(start_ms, end_ms)

    assert mock_exchange.fetch_funding_rate_history.call_count == 2
    assert mock_client_instance.get.call_count >= 2
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["timestamp", "funding_rate"]
    assert result["timestamp"].duplicated().sum() == 0
    start_dt = pd.Timestamp(start_ms, unit="ms", tz="UTC")
    end_dt = pd.Timestamp(end_ms, unit="ms", tz="UTC")
    assert (result["timestamp"] >= start_dt).all()
    assert (result["timestamp"] < end_dt).all()
    assert result["timestamp"].is_monotonic_increasing
    assert result["funding_rate"].dtype == float


def test_volume_ratio_n1_excludes_self_from_mean():
    df = make_ohlcv(60)
    vol_mean_train = df['volume'].shift(2).rolling(20).mean()
    ratio_train = df['volume'].shift(1) / vol_mean_train
    vol = df['volume'].values
    live_mean = np.mean(vol[38:58])
    live_ratio = vol[58] / live_mean
    train_ratio_last = ratio_train.iloc[59]
    assert abs(train_ratio_last - live_ratio) < 1e-10


def make_aligned_data(n=500, seed=99):
    rng = np.random.default_rng(seed)
    ts = pd.date_range('2026-01-01', periods=n, freq='5min', tz='UTC')
    close = 50000 + np.cumsum(rng.normal(0, 20, n))
    open_ = close + rng.normal(0, 5, n)
    high = np.maximum(open_, close) + rng.uniform(0, 8, n)
    low = np.minimum(open_, close) - rng.uniform(0, 8, n)
    vol = rng.uniform(50, 200, n)
    df5 = pd.DataFrame({'timestamp': ts, 'open': open_, 'high': high, 'low': low, 'close': close, 'volume': vol})
    fts = pd.date_range(ts.min()-pd.Timedelta('16h'), ts.max()+pd.Timedelta('1h'), freq='8h', tz='UTC')
    funding = pd.DataFrame({'timestamp': fts, 'funding_rate': rng.normal(0, 0.0001, len(fts))})
    from collections import deque
    funding_buf = deque(rng.normal(0, 0.0001, 24).tolist(), maxlen=24)
    funding_rate = float(rng.normal(0, 0.0001))
    return df5, funding, funding_buf, funding_rate


def test_cvd_ratio_parity():
    from ml.features import build_features, build_live_features, FEATURE_COLS

    df5, funding, fbuf, fr = make_aligned_data(seed=11)
    rng = np.random.default_rng(42)
    cvd_ts = df5['timestamp'].copy()
    long_vol = rng.uniform(100, 1000, len(cvd_ts))
    short_vol = rng.uniform(100, 1000, len(cvd_ts))
    cvd = pd.DataFrame({'timestamp': cvd_ts, 'long_taker_size': long_vol, 'short_taker_size': short_vol})

    train_feat = build_features(df5, funding, cvd)
    live_row, nan_feats = build_live_features(df5.copy(), fr, fbuf, cvd.copy())

    assert live_row is not None
    assert nan_feats == []
    idx_ratio = FEATURE_COLS.index('cvd_ratio')
    train_val = float(train_feat['cvd_ratio'].iloc[-1])
    live_val = float(live_row[0][idx_ratio])
    assert 0.0 <= train_val <= 1.0
    assert 0.0 <= live_val <= 1.0
    np.testing.assert_allclose(live_val, train_val, atol=1e-9)


def test_body_vs_range5_parity():
    from ml.features import build_features, build_live_features, FEATURE_COLS

    df5, funding, fbuf, fr = make_aligned_data(seed=22)
    train_feat = build_features(df5, funding)
    live_row, nan_feats = build_live_features(df5.copy(), fr, fbuf)

    assert live_row is not None
    idx = FEATURE_COLS.index('body_vs_range5')
    train_val = float(train_feat['body_vs_range5'].iloc[-1])
    live_val = float(live_row[0][idx])
    np.testing.assert_allclose(live_val, train_val, atol=1e-12)

    H_ref = df5['high'].values
    L_ref = df5['low'].values
    C_ref = df5['close'].values
    O_ref = df5['open'].values
    signal_idx = len(df5) - 2
    _n5_high_ref = H_ref[max(0, signal_idx-5):signal_idx]
    _n5_low_ref = L_ref[max(0, signal_idx-5):signal_idx]
    _5bar_range_ref = max(float(np.max(_n5_high_ref)) - float(np.min(_n5_low_ref)), 1e-9)
    _body_n1_abs_ref = abs(float(C_ref[signal_idx-1]) - float(O_ref[signal_idx-1]))
    ref = _body_n1_abs_ref / _5bar_range_ref
    np.testing.assert_allclose(live_val, ref, atol=1e-9)
    assert train_val >= 0


def test_range_expansion_parity():
    from ml.features import build_features, build_live_features, FEATURE_COLS

    df5, funding, fbuf, fr = make_aligned_data(seed=33)
    train_feat = build_features(df5, funding)
    live_row, nan_feats = build_live_features(df5.copy(), fr, fbuf)

    assert live_row is not None
    idx = FEATURE_COLS.index('range_expansion')
    train_val = float(train_feat['range_expansion'].iloc[-1])
    live_val = float(live_row[0][idx])
    np.testing.assert_allclose(live_val, train_val, atol=1e-12)
    assert train_val > 0
    assert np.isfinite(train_val)

    H_ref = df5['high'].values
    L_ref = df5['low'].values
    signal_idx = len(df5) - 2
    _n5_hi_ref = H_ref[max(0, signal_idx-5):signal_idx]
    _n5_lo_ref = L_ref[max(0, signal_idx-5):signal_idx]
    _pr_hi_ref = H_ref[max(0, signal_idx-10):max(0, signal_idx-5)]
    _pr_lo_ref = L_ref[max(0, signal_idx-10):max(0, signal_idx-5)]
    cur_rng = max(float(np.max(_n5_hi_ref) - np.min(_n5_lo_ref)), 1e-9)
    pri_rng = max(float(np.max(_pr_hi_ref) - np.min(_pr_lo_ref)), 1e-9)
    ref = cur_rng / pri_rng
    np.testing.assert_allclose(live_val, ref, atol=1e-9)


def test_vwap_dist_20_parity():
    from ml.features import build_features, build_live_features, FEATURE_COLS, compute_atr14

    df5, funding, fbuf, fr = make_aligned_data(seed=44)
    train_feat = build_features(df5, funding)
    live_row, nan_feats = build_live_features(df5.copy(), fr, fbuf)

    assert live_row is not None
    idx = FEATURE_COLS.index('vwap_dist_20')
    train_val = float(train_feat['vwap_dist_20'].iloc[-1])
    live_val = float(live_row[0][idx])
    np.testing.assert_allclose(live_val, train_val, atol=1e-9)
    assert np.isfinite(train_val)

    signal_idx = len(df5) - 2
    atr5_ref = compute_atr14(df5)
    atr_n1_ref = float(atr5_ref.iloc[signal_idx-1])
    cv_ref = (df5['close'] * df5['volume']).values
    v_ref = df5['volume'].values
    _cv_win_ref = cv_ref[max(0, signal_idx-20):signal_idx]
    _v_win_ref = v_ref[max(0, signal_idx-20):signal_idx]
    vwap20_ref = float(np.sum(_cv_win_ref)) / max(float(np.sum(_v_win_ref)), 1e-9)
    close_n1_ref = float(df5['close'].iloc[signal_idx-1])
    ref = (close_n1_ref - vwap20_ref) / max(atr_n1_ref, 1e-9)
    np.testing.assert_allclose(live_val, ref, atol=1e-9)


def test_structure_features_no_nan_in_normal_conditions():
    from ml.features import build_features, build_live_features, FEATURE_COLS

    df5, funding, fbuf, fr = make_aligned_data(n=500, seed=55)
    train_feat = build_features(df5, funding)

    struct_feats = ['body_vs_range5', 'range_expansion', 'vwap_dist_20',
                    'cvd_ratio', 'cvd_delta_norm']
    for feat in struct_feats:
        nan_count = train_feat[feat].isna().sum()
        total = len(train_feat)
        assert nan_count / total < 0.02

    live_row, nan_feats = build_live_features(df5.copy(), fr, fbuf)
    assert live_row is not None
    for feat in struct_feats:
        i = FEATURE_COLS.index(feat)
        assert not np.isnan(live_row[0][i])


def test_cvd_delta_norm_parity():
    from ml.features import build_features, build_live_features, FEATURE_COLS

    df5, funding, fbuf, fr = make_aligned_data(seed=77)
    rng = np.random.default_rng(99)
    cvd_ts = df5['timestamp'].copy()
    long_vol = rng.uniform(500, 2000, len(cvd_ts))
    short_vol = rng.uniform(300, 1800, len(cvd_ts))
    cvd = pd.DataFrame({'timestamp': cvd_ts, 'long_taker_size': long_vol, 'short_taker_size': short_vol})

    train_feat = build_features(df5, funding, cvd)
    live_row, nan_feats = build_live_features(df5.copy(), fr, fbuf, cvd.copy())

    assert live_row is not None
    assert nan_feats == []
    idx_norm = FEATURE_COLS.index('cvd_delta_norm')
    train_val = float(train_feat['cvd_delta_norm'].iloc[-1])
    live_val = float(live_row[0][idx_norm])
    assert np.isfinite(train_val)
    assert np.isfinite(live_val)
    np.testing.assert_allclose(live_val, train_val, atol=1e-9)


def test_build_features_targets_signal_candle_n_and_drops_doji_n_plus_1():
    from ml.features import build_features

    ts = pd.date_range('2026-01-01', periods=400, freq='5min', tz='UTC')
    base = np.arange(400, dtype=float)
    df5 = pd.DataFrame({
        'timestamp': ts,
        'open': 100.0 + base,
        'high': 101.5 + base,
        'low': 99.5 + base,
        'close': 100.8 + base,
        'volume': 50.0 + base,
    })
    df5.loc[320, ['open', 'close']] = [420.0, 421.0]
    df5.loc[321, ['open', 'close']] = [500.0, 500.0]
    df5.loc[322, ['open', 'close']] = [422.0, 421.0]
    funding_ts = pd.date_range(ts.min() - pd.Timedelta('24h'), ts.max() + pd.Timedelta('8h'), freq='8h', tz='UTC')
    funding = pd.DataFrame({'timestamp': funding_ts, 'funding_rate': np.linspace(-0.0002, 0.0002, len(funding_ts))})

    feat = build_features(df5, funding)

    assert ts[320] not in set(feat['timestamp'])
    assert ts[321] in set(feat['timestamp'])
    row_321 = feat.loc[feat['timestamp'] == ts[321]].iloc[0]
    assert row_321['target'] == 0


def test_build_live_features_excludes_current_candle_n_and_matches_signal_row():
    from collections import deque
    from ml.features import build_features, build_live_features

    rng = np.random.default_rng(123)
    n5 = 450
    ts_5m = pd.date_range('2026-02-01', periods=n5, freq='5min', tz='UTC')
    close = 50000 + np.cumsum(rng.normal(0, 20, n5))
    open_ = close + rng.normal(0, 5, n5)
    high = np.maximum(open_, close) + rng.uniform(0, 8, n5)
    low = np.minimum(open_, close) - rng.uniform(0, 8, n5)
    vol = rng.uniform(50, 200, n5)
    df5 = pd.DataFrame({'timestamp': ts_5m, 'open': open_, 'high': high, 'low': low, 'close': close, 'volume': vol})
    funding_ts = pd.date_range(ts_5m.min() - pd.Timedelta('16h'), ts_5m.max() + pd.Timedelta('8h'), freq='8h', tz='UTC')
    funding = pd.DataFrame({'timestamp': funding_ts, 'funding_rate': rng.normal(0, 0.0001, len(funding_ts))})

    train_feat = build_features(df5, funding)
    expected = train_feat.loc[train_feat['timestamp'] == df5['timestamp'].iloc[-2], FEATURE_COLS].iloc[0].to_numpy()
    live_funding_records = deque(
        funding.tail(24).to_dict('records'),
        maxlen=24,
    )
    live_row, nan_features = build_live_features(
        df5.copy(),
        float(funding['funding_rate'].iloc[-1]),
        live_funding_records,
    )

    assert live_row is not None
    assert nan_features == []
    np.testing.assert_allclose(live_row[0], expected, rtol=0.0, atol=1e-12)
