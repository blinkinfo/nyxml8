"""ML strategy for BTCUSDT 5m next-candle binary prediction.

Signals are generated while candle N is forming, using features built only from
candles through N-1 to predict the direction of candle N+1. Returns the same
signal dict schema as PatternStrategy.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from core.strategies.base import BaseStrategy
from ml import data_fetcher
from ml import features as feat_eng
from ml import model_store
from ml import inference_logger
from db import queries
from polymarket.markets import get_next_slot_info, get_slot_prices
import config as cfg

log = logging.getLogger(__name__)

FEATURE_COLS = feat_eng.FEATURE_COLS  # 36 features in exact order

# Module-level reload flag so cmd_promote_model can signal a reload
_RELOAD_REQUESTED = False

# Module-level preloaded model — injected at startup via set_model()
_PRELOADED_MODEL = None


def set_model(model) -> None:
    """Inject a pre-loaded model instance at startup (or after retrain/promote).

    Called from main.py post_init after loading the model from DB or disk.
    The injected model is consumed by _load_model() on the next MLStrategy
    instantiation or reload cycle.
    """
    global _PRELOADED_MODEL
    _PRELOADED_MODEL = model


def request_model_reload() -> None:
    """Signal that the model should be reloaded on the next check_signal call."""
    global _RELOAD_REQUESTED
    _RELOAD_REQUESTED = True


class MLStrategy(BaseStrategy):
    """LightGBM-based signal strategy. Replaces PatternStrategy as the default."""

    def __init__(self):
        self._model = None
        self._funding_buffer: deque = deque(maxlen=24)
        self._funding_records: deque = deque(maxlen=24)
        self._model_slot = "current"
        # Track the last funding settlement timestamp that was appended to the
        # buffer.  MEXC settles funding every 8h (00:00, 08:00, 16:00 UTC).
        # We only append to the buffer when a new settlement period has started,
        # matching the training data semantics where each buffer entry represents
        # one distinct 8h settlement — not a repeated 5m snapshot of the same rate.
        self._last_funding_settlement: datetime | None = None
        # Each step is individually guarded so a failure in one never prevents
        # the other from running, and a constructor crash can never propagate
        # up to _get_strategy() / the scheduler.
        try:
            self._load_model()
        except Exception:
            log.exception(
                "MLStrategy.__init__: _load_model failed — model will be None; "
                "signals will be skipped until a model is loaded via set_model() or /retrain"
            )
        try:
            self._seed_funding_buffer()
        except Exception:
            log.exception(
                "MLStrategy.__init__: _seed_funding_buffer failed — "
                "funding zscore will be undefined for the first live periods; "
                "inference will continue with an empty buffer"
            )

    def _seed_funding_buffer(self) -> None:
        """Seed funding runtime state with historical records on startup.

        The live feature path now prefers timestamped funding settlements for
        parity with training, but we also keep the float-only buffer populated
        because other callers and diagnostics still inspect it directly.
        """
        try:
            history = data_fetcher.fetch_live_funding_history(n_periods=24)
            if history is None or history.empty:
                log.warning("MLStrategy: could not seed funding state — no historical data returned")
                return

            seeded = 0
            for row in history.itertuples(index=False):
                rate = float(row.funding_rate)
                ts = pd.Timestamp(row.timestamp)
                if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
                else:
                    ts = ts.tz_convert("UTC")
                self._funding_buffer.append(rate)
                self._funding_records.append({"timestamp": ts, "funding_rate": rate})
                seeded += 1

            if seeded:
                self._last_funding_settlement = pd.Timestamp(self._funding_records[-1]["timestamp"]).to_pydatetime()
                log.info("MLStrategy: seeded funding state with %d historical records", seeded)
            else:
                log.warning("MLStrategy: funding history fetch returned no usable rows")
        except Exception as exc:
            log.warning("MLStrategy: funding_buffer seed failed: %s", exc)

    @staticmethod
    def _current_funding_settlement() -> datetime:
        """Return the most recent MEXC funding settlement timestamp (UTC).

        MEXC settles funding at 00:00, 08:00, and 16:00 UTC every day.
        This returns the floor of utcnow() to the nearest 8h boundary,
        giving a stable, deterministic key for deduplication.
        """
        now = datetime.now(timezone.utc)
        # Hours since midnight, floored to 8h block: 0, 8, or 16
        settlement_hour = (now.hour // 8) * 8
        return now.replace(hour=settlement_hour, minute=0, second=0, microsecond=0)

    def _load_model(self) -> None:
        """Load the current model — use preloaded model if available, else load from disk."""
        global _RELOAD_REQUESTED, _PRELOADED_MODEL
        if _PRELOADED_MODEL is not None:
            self._model = _PRELOADED_MODEL
            _PRELOADED_MODEL = None
            _RELOAD_REQUESTED = False
            log.info("MLStrategy: model set from preloaded instance")
        else:
            self._model = model_store.load_model("current")
            _RELOAD_REQUESTED = False
            if self._model is None:
                log.warning("MLStrategy: no trained model found at models/model_current.lgb")
            else:
                log.info("MLStrategy: model loaded successfully")

    def _get_runtime_metadata(self) -> dict[str, Any]:
        try:
            return model_store.load_metadata(self._model_slot) or {}
        except Exception:
            return {}

    async def _get_threshold(self, meta: dict[str, Any] | None = None) -> float:
        """Read UP threshold from current model metadata, then DB overrides, then defaults."""
        meta = meta or self._get_runtime_metadata()
        thresholds = meta.get("thresholds") or {}
        for candidate in (thresholds.get("up"), meta.get("threshold")):
            if candidate is not None:
                try:
                    return float(candidate)
                except Exception:
                    pass
        try:
            val = await queries.get_ml_threshold()
            if val is not None:
                return float(val)
        except Exception:
            pass
        try:
            val = await queries.get_setting("ml_threshold")
            if val is not None:
                return float(val)
        except Exception:
            pass
        return cfg.ML_DEFAULT_THRESHOLD

    async def _get_down_threshold(self, up_threshold: float, meta: dict[str, Any] | None = None) -> float:
        """Read DOWN threshold from current model metadata, then DB overrides, then fallback."""
        meta = meta or self._get_runtime_metadata()
        thresholds = meta.get("thresholds") or {}
        for candidate in (thresholds.get("down"), meta.get("down_threshold")):
            if candidate is not None:
                try:
                    return float(candidate)
                except Exception:
                    pass
        try:
            val = await queries.get_ml_down_threshold()
            if val is not None:
                return float(val)
        except Exception:
            pass
        return round(1.0 - up_threshold, 4)

    def _get_down_enabled(self, meta: dict[str, Any] | None = None) -> bool:
        """Read DOWN enablement from canonical rollout metadata with legacy fallbacks."""
        meta = meta or self._get_runtime_metadata()
        if meta.get("down_override", False):
            return True
        decision = ((meta.get("deployment_gate") or {}).get("final_decision") or {})
        live_side_enabled = decision.get("live_side_enabled") or meta.get("live_side_enabled") or {}
        if "down" in live_side_enabled:
            return bool(live_side_enabled.get("down"))
        if "down_enabled" in meta:
            return bool(meta.get("down_enabled"))
        return False

    async def check_signal(self) -> dict[str, Any] | None:
        """Generate an ML-based signal for slot N+1.

        Called while candle N is still forming. The canonical live feature path
        excludes candle N from analysis and uses only candles through N-1.

        Returns the same signal dict schema as PatternStrategy:
          - skipped=True dict when no trade (below threshold or data issues)
          - skipped=False dict with full trade fields when model fires
          - None on hard failure
        """
        global _RELOAD_REQUESTED

        # Reload model if requested (e.g., after promote_model)
        if _RELOAD_REQUESTED:
            self._load_model()

        # Get next slot info — identical pattern to PatternStrategy
        slot_n1 = get_next_slot_info()
        slug = slot_n1["slug"]
        slot_ts = slot_n1["slot_start_ts"]
        slot_start_str = slot_n1["slot_start_str"]
        slot_end_str = slot_n1["slot_end_str"]

        # Standard base fields used in all return dicts (matches PatternStrategy exactly)
        base_fields: dict[str, Any] = {
            "skipped": True,
            "pattern": None,
            "candles_used": 400,
            "slot_n1_start_full": slot_n1["slot_start_full"],
            "slot_n1_end_full":   slot_n1["slot_end_full"],
            "slot_n1_start_str":  slot_start_str,
            "slot_n1_end_str":    slot_end_str,
            "slot_n1_ts":         slot_ts,
            "slot_n1_slug":       slug,
        }

        if self._model is None:
            self._load_model()
            if self._model is None:
                log.error("MLStrategy: no model loaded, skipping slot %s", slug)
                inference_logger.log_skipped_data(
                    slot_slug=slug,
                    slot_ts=slot_ts,
                    slot_start_str=slot_start_str,
                    slot_end_str=slot_end_str,
                    skip_reason="No model loaded",
                )
                return {**base_fields, "reason": "No model loaded"}

        try:
            # Compute the canonical slot-aligned data window for feature parity
            # with the training path. All live fetchers use the same end_ms
            # boundary so the 5m, funding, and CVD inputs match training.
            slot_end_ms = (int(slot_ts) * 1000) if isinstance(slot_ts, (int, float)) else int(slot_ts.timestamp() * 1000)  # exclusive boundary — slot_ts is seconds from scheduler, so multiply by 1000
            # Look-back: enough for the model's full context (400 candles) plus
            # extra 5m warmup history for rolling features. 450 * 5min = 37.5h,
            # which safely covers the full training lookback.
            data_start_ms = slot_end_ms - (450 * 5 * 60 * 1000)

            log.info(
                "MLStrategy: canonical data window [%d, %d) for slot %s",
                data_start_ms, slot_end_ms, slug,
            )

            # Fetch live data with time-range anchored fetchers.
            # fetch_live_5m       → canonical pagination path (start_ms, end_ms)
            # fetch_live_gate_cvd → anchored to the same slot_end_ms
            loop = asyncio.get_running_loop()
            df5 = await loop.run_in_executor(
                None,
                lambda: data_fetcher.fetch_live_5m(
                    400, start_ms=data_start_ms, end_ms=slot_end_ms,
                ),
            )

            funding_rate, cvd_live = await asyncio.gather(
                loop.run_in_executor(None, data_fetcher.fetch_live_funding),
                loop.run_in_executor(
                    None,
                    lambda: data_fetcher.fetch_live_gate_cvd(400, end_ms=slot_end_ms),
                ),
            )

            # --- Data quality snapshot on the raw live pull ---
            df5_rows_raw  = len(df5)      if df5      is not None else 0
            cvd_rows_raw  = len(cvd_live) if cvd_live is not None and not cvd_live.empty else 0

            # The raw live pull may include the still-forming candle N as the last row.
            # build_live_features keeps that row only as the timestamp anchor for the
            # signal candle, then explicitly excludes it from feature selection. The
            # returned feature vector therefore uses only candles through N-1 and is
            # aligned to a signal generated during candle N for settlement on N+1.
            #

            # Row counts (what the model actually sees)
            df5_rows  = len(df5)
            cvd_rows  = len(cvd_live) if cvd_live is not None and not cvd_live.empty else 0

            # N-1 candle metadata for the log
            candle_n1_ts    = None
            candle_n1_close = None
            candle_n1_vol   = None
            if df5_rows >= 2:
                try:
                    import pandas as _pd
                    # df5[-1] is the still-forming candle N; df5[-2] is the last
                    # fully-closed candle N-1 — that is what we log as "candle_n1".
                    n1 = df5.iloc[-2]
                    ts_raw = n1["timestamp"]
                    if isinstance(ts_raw, _pd.Timestamp):
                        candle_n1_ts = str(ts_raw.tz_localize("UTC").isoformat() if ts_raw.tzinfo is None else ts_raw.isoformat())
                    elif ts_raw is not None:
                        candle_n1_ts = str(_pd.Timestamp(int(ts_raw), unit="ms", tz="UTC").isoformat())
                    else:
                        candle_n1_ts = None
                    candle_n1_close = float(n1["close"])
                    candle_n1_vol   = float(n1["volume"])
                except Exception as _e:
                    log.debug("inference_logger: candle_n1 extraction failed: %s", _e)

            # Rebuild the funding settlement history against the current 5m frame
            # before feature construction. This prevents process-local cache drift
            # from changing funding_zscore across long uptimes, restarts, or
            # settlement-boundary timing differences.
            funding_feature_records = self._funding_records
            try:
                funding_frame_end = pd.Timestamp(df5["timestamp"].max())
                if funding_frame_end.tzinfo is None:
                    funding_frame_end = funding_frame_end.tz_localize("UTC")
                else:
                    funding_frame_end = funding_frame_end.tz_convert("UTC")
                canonical_funding_hist = data_fetcher.fetch_live_funding_history(
                    n_periods=24,
                    end_ts=funding_frame_end,
                )
                if canonical_funding_hist is not None and not canonical_funding_hist.empty:
                    refreshed_records: deque = deque(maxlen=24)
                    for row in canonical_funding_hist.itertuples(index=False):
                        ts = pd.Timestamp(row.timestamp)
                        if ts.tzinfo is None:
                            ts = ts.tz_localize("UTC")
                        else:
                            ts = ts.tz_convert("UTC")
                        rate = float(row.funding_rate)
                        refreshed_records.append({"timestamp": ts, "funding_rate": rate})
                    funding_feature_records = refreshed_records
                    self._funding_records = deque(refreshed_records, maxlen=24)
                    self._funding_buffer = deque((float(item["funding_rate"]) for item in refreshed_records), maxlen=24)
                    self._last_funding_settlement = pd.Timestamp(refreshed_records[-1]["timestamp"]).to_pydatetime()
                    if funding_rate is None:
                        funding_rate = float(refreshed_records[-1]["funding_rate"])
            except Exception as funding_refresh_exc:
                log.warning(
                    "MLStrategy: canonical funding history refresh failed; using cached records: %s",
                    funding_refresh_exc,
                )

            # Update funding rolling buffer — only append when a new 8h settlement
            # has occurred, matching training data semantics (one entry per settlement
            # period, not one entry per 5m check_signal call).
            if funding_rate is not None:
                current_settlement = self._current_funding_settlement()
                if self._last_funding_settlement != current_settlement:
                    self._funding_buffer.append(funding_rate)
                    self._funding_records.append({"timestamp": pd.Timestamp(current_settlement), "funding_rate": float(funding_rate)})
                    funding_feature_records = self._funding_records
                    self._last_funding_settlement = current_settlement
                    log.debug(
                        "MLStrategy: funding_buffer updated for settlement=%s rate=%.6f buffer_len=%d",
                        current_settlement.isoformat(), funding_rate, len(self._funding_buffer),
                    )

            funding_buf_len = len(funding_feature_records)

            # Build feature row — returns (row, nan_features) 2-tuple
            feature_row, nan_features = feat_eng.build_live_features(
                df5, funding_rate, funding_feature_records, cvd_live
            )
            if feature_row is None:
                log.warning("MLStrategy: insufficient data for features, skipping")
                inference_logger.log_inference(
                    slot_slug=slug,
                    slot_ts=slot_ts,
                    slot_start_str=slot_start_str,
                    slot_end_str=slot_end_str,
                    df5_rows=df5_rows,
                    cvd_rows=cvd_rows,
                    funding_buf_len=funding_buf_len,
                    candle_n1_ts=candle_n1_ts,
                    candle_n1_close=candle_n1_close,
                    candle_n1_vol=candle_n1_vol,
                    feature_names=FEATURE_COLS,
                    feature_row=None,
                    nan_features=nan_features,
                    p_up=None,
                    p_down=None,
                    up_threshold=None,
                    down_threshold=None,
                    down_enabled=False,
                    fired=False,
                    side=None,
                    skip_reason="Insufficient data for features"
                    + (f" (NaN: {nan_features})" if nan_features else ""),
                )
                return {**base_fields, "reason": "Insufficient data for features"}

            # Model inference — P(UP) as a single float in [0, 1]
            prob = float(self._model.predict(feature_row)[0])
            runtime_meta = self._get_runtime_metadata()
            up_threshold   = await self._get_threshold(runtime_meta)
            down_threshold = await self._get_down_threshold(up_threshold, runtime_meta)

            # P(DOWN) = 1 - P(UP)
            prob_down = round(1.0 - prob, 6)

            up_qualifies = prob >= up_threshold

            # DOWN gate: only fire if the model's DOWN side was independently
            # validated (down_enabled=True in metadata). If the model was trained
            # before Option B or failed the DOWN sweep, down_enabled=False and
            # no DOWN trade ever fires regardless of prob_down.
            down_enabled = self._get_down_enabled(runtime_meta)

            # ------------------------------------------------------------------
            # Regime gate -- covariate shift guard (Blueprint Option 1).
            #
            # At training time, trainer.py records the 5th and 95th percentile
            # of vol_regime across the full training dataset and stores them as
            # "regime_vol_p5" / "regime_vol_p95" in the model metadata JSON.
            #
            # Here we compare the live vol_regime value against those bounds.
            # If the live regime falls OUTSIDE [p5, p95], the model is operating
            # in a volatility environment it rarely saw during training -- its
            # probability estimates are less calibrated and the signal is suppressed.
            #
            # Design decisions:
            #   - Gate fires AFTER model.predict() so the log always contains the
            #     full p_up/p_down values. This lets you audit "what the model
            #     wanted to do" vs "what the gate blocked" -- invaluable for tuning.
            #   - If metadata is missing or the keys are absent (e.g. older model
            #     trained before this feature), the gate is silently skipped.
            #     This guarantees full backwards compatibility with no config change.
            #   - If either bound is None (degenerate training set < 10 samples),
            #     the gate is skipped -- not the live bot's fault, don't punish it.
            #   - The gate itself is wrapped in try/except so a metadata read error
            #     never crashes inference -- the model fires normally if gate errors.
            # ------------------------------------------------------------------
            regime_gate_enabled = True
            try:
                regime_gate_enabled = await queries.get_ml_volatility_gate_enabled()
            except Exception as _gate_setting_exc:
                log.warning(
                    "MLStrategy: volatility gate setting read failed; defaulting enabled: %s",
                    _gate_setting_exc,
                )
                regime_gate_enabled = True

            if regime_gate_enabled:
                try:
                    _meta = model_store.load_metadata(self._model_slot)
                    if _meta is not None:
                        _regime_p5  = _meta.get("regime_vol_p5")
                        _regime_p95 = _meta.get("regime_vol_p95")
                        if _regime_p5 is not None and _regime_p95 is not None:
                            _vol_regime_idx = FEATURE_COLS.index("vol_regime")
                            _live_regime = float(feature_row[0, _vol_regime_idx])
                            if not (_regime_p5 <= _live_regime <= _regime_p95):
                                _regime_skip_reason = (
                                    f"Regime gate: vol_regime={_live_regime:.4f} outside training "
                                    f"distribution [{_regime_p5:.4f}, {_regime_p95:.4f}] -- "
                                    f"signal suppressed (covariate shift guard)"
                                )
                                log.warning("MLStrategy: %s", _regime_skip_reason)
                                inference_logger.log_inference(
                                    slot_slug=slug,
                                    slot_ts=slot_ts,
                                    slot_start_str=slot_start_str,
                                    slot_end_str=slot_end_str,
                                    df5_rows=df5_rows,
                                    cvd_rows=cvd_rows,
                                    funding_buf_len=funding_buf_len,
                                    candle_n1_ts=candle_n1_ts,
                                    candle_n1_close=candle_n1_close,
                                    candle_n1_vol=candle_n1_vol,
                                    feature_names=FEATURE_COLS,
                                    feature_row=feature_row,
                                    nan_features=[],
                                    p_up=prob,
                                    p_down=prob_down,
                                    up_threshold=up_threshold,
                                    down_threshold=down_threshold,
                                    down_enabled=down_enabled,
                                    fired=False,
                                    side=None,
                                    skip_reason=_regime_skip_reason,
                                )
                                return {
                                    **base_fields,
                                    "pattern": f"p={prob:.4f} [regime_gate]",
                                    "reason": _regime_skip_reason,
                                    "ml_p_up":           prob,
                                    "ml_p_down":         prob_down,
                                    "ml_up_threshold":   up_threshold,
                                    "ml_down_threshold": down_threshold,
                                    "ml_down_enabled":   down_enabled,
                                }
                except Exception as _rge:
                    # Never let the regime gate itself crash inference.
                    # Log and continue -- the model fires normally if the gate errors.
                    log.warning(
                        "MLStrategy: regime gate check failed (non-fatal, continuing): %s", _rge
                    )

            # ------------------------------------------------------------------
            # Blocked threshold ranges -- suppress signals when P(UP) or P(DOWN)
            # falls inside a configured blocked probability band.
            #
            # Ranges are stored in ml_config (hot-reconfigurable via /set_blocked_ranges)
            # with a fallback to cfg.BLOCKED_THRESHOLD_RANGES from env.
            # Each range is inclusive: low <= prob <= high → block.
            # Designed identically to the regime gate: fires post-inference so the
            # log always contains what the model produced, audit-friendly.
            # ------------------------------------------------------------------
            _blocked_ranges = await queries.get_blocked_threshold_ranges()
            _range_hit = None
            for _lo, _hi in _blocked_ranges:
                if _lo <= prob <= _hi:
                    _range_hit = _lo, _hi, "UP"
                    break
                if _lo <= prob_down <= _hi:
                    _range_hit = _lo, _hi, "DOWN"
                    break

            if _range_hit is not None:
                _r_lo, _r_hi, _r_dir = _range_hit
                _blocked_skip_reason = (
                    f"Threshold blocked: p_{_r_dir.lower()}={prob if _r_dir == 'UP' else prob_down:.4f} "
                    f"in blocked range [{_r_lo:.2f}, {_r_hi:.2f}] — signal suppressed"
                )
                log.warning("MLStrategy: %s", _blocked_skip_reason)
                inference_logger.log_inference(
                    slot_slug=slug,
                    slot_ts=slot_ts,
                    slot_start_str=slot_start_str,
                    slot_end_str=slot_end_str,
                    df5_rows=df5_rows,
                    cvd_rows=cvd_rows,
                    funding_buf_len=funding_buf_len,
                    candle_n1_ts=candle_n1_ts,
                    candle_n1_close=candle_n1_close,
                    candle_n1_vol=candle_n1_vol,
                    feature_names=FEATURE_COLS,
                    feature_row=feature_row,
                    nan_features=[],
                    p_up=prob,
                    p_down=prob_down,
                    up_threshold=up_threshold,
                    down_threshold=down_threshold,
                    down_enabled=down_enabled,
                    fired=False,
                    side=None,
                    skip_reason=_blocked_skip_reason,
                )
                return {
                    **base_fields,
                    "pattern": f"p={prob:.4f} [threshold_blocked:{_r_lo:.2f}-{_r_hi:.2f}]",
                    "reason": _blocked_skip_reason,
                    "ml_p_up":           prob,
                    "ml_p_down":         prob_down,
                    "ml_up_threshold":   up_threshold,
                    "ml_down_threshold": down_threshold,
                    "ml_down_enabled":   down_enabled,
                }

            down_qualifies = down_enabled and (prob_down >= down_threshold)

            # Determine direction:
            #   - Both qualify  → pick the one with the larger margin over its threshold.
            #     With independently validated thresholds this is extremely rare
            #     (would require p_up >= up_thr AND 1-p_up >= down_thr simultaneously)
            #     but we handle it cleanly rather than crashing.
            #   - Only one      → pick that one
            #   - Neither       → skip
            if up_qualifies and down_qualifies:
                up_margin   = prob      - up_threshold
                down_margin = prob_down - down_threshold
                side = "Up" if up_margin >= down_margin else "Down"
                log.info(
                    "MLStrategy: BOTH qualify — up_margin=%.4f down_margin=%.4f → side=%s",
                    up_margin, down_margin, side,
                )
            elif up_qualifies:
                side = "Up"
            elif down_qualifies:
                side = "Down"
            else:
                # Build skip reason — include DOWN gate status so logs are clear
                if not down_enabled:
                    down_reason = "DOWN disabled (not validated)"
                else:
                    down_reason = f"p_down={prob_down:.4f}<{down_threshold:.3f}"
                skip_reason = (
                    f"Below threshold (p_up={prob:.4f}<{up_threshold:.3f}, {down_reason})"
                )
                inference_logger.log_inference(
                    slot_slug=slug,
                    slot_ts=slot_ts,
                    slot_start_str=slot_start_str,
                    slot_end_str=slot_end_str,
                    df5_rows=df5_rows,
                    cvd_rows=cvd_rows,
                    funding_buf_len=funding_buf_len,
                    candle_n1_ts=candle_n1_ts,
                    candle_n1_close=candle_n1_close,
                    candle_n1_vol=candle_n1_vol,
                    feature_names=FEATURE_COLS,
                    feature_row=feature_row,
                    nan_features=[],
                    p_up=prob,
                    p_down=prob_down,
                    up_threshold=up_threshold,
                    down_threshold=down_threshold,
                    down_enabled=down_enabled,
                    fired=False,
                    side=None,
                    skip_reason=skip_reason,
                )
                return {
                    **base_fields,
                    "pattern": f"p={prob:.4f}<{up_threshold:.3f}",
                    "reason": skip_reason,
                    # Structured ML fields for rich Telegram formatting
                    "ml_p_up": prob,
                    "ml_p_down": prob_down,
                    "ml_up_threshold": up_threshold,
                    "ml_down_threshold": down_threshold,
                    "ml_down_enabled": down_enabled,
                }

            log.info(
                "MLStrategy: side=%s p_up=%.4f p_down=%.4f up_thr=%.3f down_thr=%.3f "
                "down_enabled=%s slot=%s",
                side, prob, prob_down, up_threshold, down_threshold,
                down_enabled, slug,
            )

            # Fetch Polymarket prices — identical to PatternStrategy
            prices = await get_slot_prices(slug)
            if prices is None:
                log.warning(
                    "MLStrategy: no Polymarket prices for slug=%s, skipping", slug
                )
                inference_logger.log_inference(
                    slot_slug=slug,
                    slot_ts=slot_ts,
                    slot_start_str=slot_start_str,
                    slot_end_str=slot_end_str,
                    df5_rows=df5_rows,
                    cvd_rows=cvd_rows,
                    funding_buf_len=funding_buf_len,
                    candle_n1_ts=candle_n1_ts,
                    candle_n1_close=candle_n1_close,
                    candle_n1_vol=candle_n1_vol,
                    feature_names=FEATURE_COLS,
                    feature_row=feature_row,
                    nan_features=[],
                    p_up=prob,
                    p_down=prob_down,
                    up_threshold=up_threshold,
                    down_threshold=down_threshold,
                    down_enabled=down_enabled,
                    fired=False,
                    side=side,
                    skip_reason="Market data unavailable (no Polymarket prices)",
                )
                return {
                    **base_fields,
                    "pattern": f"p={prob:.4f}",
                    "reason": "Market data unavailable",
                    # ML inference already completed — include structured fields so
                    # the scheduler can render the rich ML skip card instead of
                    # falling back to the generic format_skip() card.
                    "ml_p_up":           prob,
                    "ml_p_down":         prob_down,
                    "ml_up_threshold":   up_threshold,
                    "ml_down_threshold": down_threshold,
                    "ml_down_enabled":   down_enabled,
                }

            entry_price    = prices["up_price"]    if side == "Up" else prices["down_price"]
            opposite_price = prices["down_price"]  if side == "Up" else prices["up_price"]
            token_id          = prices["up_token_id"] if side == "Up" else prices["down_token_id"]
            opposite_token_id = prices["down_token_id"] if side == "Up" else prices["up_token_id"]

            # Log the fired inference record
            inference_logger.log_inference(
                slot_slug=slug,
                slot_ts=slot_ts,
                slot_start_str=slot_start_str,
                slot_end_str=slot_end_str,
                df5_rows=df5_rows,
                cvd_rows=cvd_rows,
                funding_buf_len=funding_buf_len,
                candle_n1_ts=candle_n1_ts,
                candle_n1_close=candle_n1_close,
                candle_n1_vol=candle_n1_vol,
                feature_names=FEATURE_COLS,
                feature_row=feature_row,
                nan_features=[],
                p_up=prob,
                p_down=prob_down,
                up_threshold=up_threshold,
                down_threshold=down_threshold,
                down_enabled=down_enabled,
                fired=True,
                side=side,
                skip_reason=None,
            )

            return {
                **base_fields,
                "skipped":           False,
                "side":              side,
                "entry_price":       entry_price,
                "opposite_price":    opposite_price,
                "token_id":          token_id,
                "opposite_token_id": opposite_token_id,
                "pattern":        f"p_up={prob:.4f},p_down={prob_down:.4f}",
                # Structured ML fields for rich Telegram formatting
                "ml_p_up":          prob,
                "ml_p_down":        prob_down,
                "ml_up_threshold":  up_threshold,
                "ml_down_threshold": down_threshold,
                "ml_down_enabled":  down_enabled,
            }

        except Exception as exc:
            log.exception("MLStrategy.check_signal failed: %s", exc)
            return None
