"""AutoPoly configuration — loads from environment variables with sensible defaults."""

import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Polymarket
# ---------------------------------------------------------------------------
POLYMARKET_PRIVATE_KEY: str | None = os.getenv("POLYMARKET_PRIVATE_KEY")
POLYMARKET_FUNDER_ADDRESS: str | None = os.getenv("POLYMARKET_FUNDER_ADDRESS")
POLYMARKET_SIGNATURE_TYPE: int = int(os.getenv("POLYMARKET_SIGNATURE_TYPE", "2"))

CLOB_HOST: str = "https://clob.polymarket.com"
GAMMA_API_HOST: str = "https://gamma-api.polymarket.com"
CHAIN_ID: int = 137

# ---------------------------------------------------------------------------
# Polygon RPC (required for on-chain redemptions via web3.py)
# ---------------------------------------------------------------------------
POLYGON_RPC_URL: str = os.getenv(
    "POLYGON_RPC_URL",
    "https://polygon-rpc.com",  # public fallback — consider Alchemy/Infura for production
)

# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN: str | None = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID: str | None = os.getenv("TELEGRAM_CHAT_ID")

# ---------------------------------------------------------------------------
# Trading
# ---------------------------------------------------------------------------
TRADE_AMOUNT_USDC: float = float(os.getenv("TRADE_AMOUNT_USDC", "1.0"))
TRADE_MODE: str = os.getenv("TRADE_MODE", "fixed")  # "fixed" or "pct"
TRADE_PCT: float = float(os.getenv("TRADE_PCT", "5.0"))

# ---------------------------------------------------------------------------
# FOK Retry Settings
# ---------------------------------------------------------------------------
FOK_MAX_RETRIES: int = int(os.getenv("FOK_MAX_RETRIES", "3"))
FOK_RETRY_DELAY_BASE: float = float(os.getenv("FOK_RETRY_DELAY_BASE", "2.0"))
FOK_RETRY_DELAY_MAX: float = float(os.getenv("FOK_RETRY_DELAY_MAX", "5.0"))
FOK_SLOT_CUTOFF_SECONDS: int = int(os.getenv("FOK_SLOT_CUTOFF_SECONDS", "30"))

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
DB_PATH: str = os.getenv("DB_PATH", "autopoly.db")

# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------
STRATEGY_NAME: str = os.getenv("STRATEGY_NAME", "ml")  # active strategy
COINBASE_CANDLE_URL: str = "https://api.exchange.coinbase.com/products/BTC-USD/candles"

# ---------------------------------------------------------------------------
# ML Strategy
# ---------------------------------------------------------------------------
ML_MODEL_DIR: str = os.path.join(os.path.dirname(__file__), "models")
ML_DEFAULT_THRESHOLD: float = 0.535  # Legacy fallback only; training now derives side-aware thresholds from strict walk-forward validation.
MEXC_CVD_URL: str = "https://contract.mexc.com/api/v1/contract/kline/BTC_USDT"

# Training/backtest payout assumption used by the ML threshold sweep.
# This remains a configurable EV approximation for model selection.
# Live and demo resolution PnL is computed separately from entry price,
# shares, and fees when the market resolves.
# Override via ML_PAYOUT_RATIO env var if your research payout assumption changes.
ML_PAYOUT_RATIO: float = float(os.getenv("ML_PAYOUT_RATIO", "0.89"))

# ---------------------------------------------------------------------------
# Inference Debug Logging
# ---------------------------------------------------------------------------
# Path where per-inference structured JSONL logs are written.
# Each line is a self-contained JSON record for one check_signal() call.
# Outcome (win/loss) is back-filled when the slot resolves.
# Set to "" or "none" to disable (not recommended in production).
INFERENCE_LOG_PATH: str = os.getenv("INFERENCE_LOG_PATH", "inference_log.jsonl")

# ---------------------------------------------------------------------------
# Signal Timing
# ---------------------------------------------------------------------------
SIGNAL_LEAD_TIME: int = 85  # seconds before slot end to check signal

# ---------------------------------------------------------------------------
# Auto-Redeem
# ---------------------------------------------------------------------------
# Scheduler interval (minutes) between automatic redemption scans.
AUTO_REDEEM_INTERVAL_MINUTES: int = int(os.getenv("AUTO_REDEEM_INTERVAL_MINUTES", "5"))

# ---------------------------------------------------------------------------
# Hour Filter
# ---------------------------------------------------------------------------
# UTC hours during which trading is blocked (0-23). Comma-separated in env.
# Default: 3 and 17 (03:XX UTC and 17:XX UTC).
# To change without redeploying, set BLOCKED_TRADE_HOURS_UTC=3,17 in env vars.
BLOCKED_TRADE_HOURS_UTC: frozenset[int] = frozenset(
    int(h.strip())
    for h in os.getenv("BLOCKED_TRADE_HOURS_UTC", "3,17").split(",")
    if h.strip().isdigit()
)

# ---------------------------------------------------------------------------
# Blocked Threshold Ranges
# ---------------------------------------------------------------------------
# Probability ranges during which signals are suppressed.
# Comma-separated <low>-<high> pairs in env.
# Default: 0.20-0.22 blocks P(UP) in [0.20, 0.22].
# Each range is inclusive on both ends: low <= prob <= high → block.
# Set to empty string to disable (no ranges blocked).
# Parsed as list of (low, high) tuples.


def _parse_blocked_ranges(raw: str) -> list[tuple[float, float]]:
    """Parse '0.20-0.22,0.40-0.42' → [(0.20, 0.22), (0.40, 0.42)]."""
    ranges: list[tuple[float, float]] = []
    if not raw or not raw.strip():
        return ranges
    for part in raw.split(","):
        part = part.strip()
        if "-" not in part:
            continue
        lo_str, _, hi_str = part.partition("-")
        try:
            lo = float(lo_str.strip())
            hi = float(hi_str.strip())
        except ValueError:
            continue
        if lo > hi:
            lo, hi = hi, lo
        ranges.append((lo, hi))
    return ranges


BLOCKED_THRESHOLD_RANGES: list[tuple[float, float]] = _parse_blocked_ranges(
    os.getenv("BLOCKED_THRESHOLD_RANGES", "0.20-0.22")
)
