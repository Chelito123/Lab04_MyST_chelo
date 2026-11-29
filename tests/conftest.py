import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))


@pytest.fixture
def ohlc_frame():
    """Serie horaria sintética (GBM, sigma=0.006/h, 2,000 barras) con OHLC coherente."""
    rng = np.random.default_rng(0)
    n = 2000
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    idx = pd.date_range("2020-01-01", periods=n, freq="h", name="ts")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(1, 10, n), "volume_usdt": rng.uniform(1e2, 1e3, n),
                         "gap_h": 1}, index=idx)


def frame_from(ohlc_frame):
    """Frame de entorno: copia del OHLC con sigma=0.006 y FEATURES N(0,1) recortadas a ±5 (semilla fija)."""
    from data import FEATURES
    rng = np.random.default_rng(1)
    f = ohlc_frame[["open", "high", "low", "close", "gap_h"]].copy()
    f["sigma"] = 0.006
    for c in FEATURES:
        f[c] = np.clip(rng.normal(size=len(f)), -5, 5)
    return f
