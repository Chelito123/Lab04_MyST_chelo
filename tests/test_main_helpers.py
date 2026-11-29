import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main  # noqa: E402


def _scene():
    idx = pd.date_range("2023-01-01", periods=240, freq="h")
    close = pd.Series(100 + np.arange(240.0), index=idx)
    trades = pd.DataFrame({"algo": ["dqn"], "seed": ["0"], "side": ["long"], "duration_h": [12], "entry_time": [idx[1]],
                           "exit_time": [idx[13]], "entry_price": [101.0], "exit_price": [113.0]})
    equity = pd.Series(10_000.0 + np.arange(240.0), index=idx)
    curves = {f"{a} {n}": equity for a in ("DQN", "PPO") for n in ("semilla 0", "semilla 1", "media")}
    sel = {a: {"runs": {"0": {}, "1": {}}} for a in ("dqn", "ppo")}
    return close, trades, curves, sel


def test_seed_without_trades_counts_as_flat_and_does_not_crash():
    close, trades, curves, sel = _scene()
    rows = pd.DataFrame(main._exposure_rows(1, trades, curves, close.to_frame("close"), sel)).set_index("strategy")
    assert rows.loc["DQN semilla 1", "pct_flat"] == 100.0 and rows.loc["PPO semilla 0", "pct_flat"] == 100.0
    assert rows.loc["DQN media", "pct_long"] == rows.loc["DQN semilla 0", "pct_long"] / 2


def test_drawdown_figure_with_a_seed_that_never_trades(tmp_path, monkeypatch):
    close, trades, curves, sel = _scene()
    monkeypatch.setattr(main, "ART", tmp_path)
    metrics = {f"dqn_seed{s}": {"sharpe": 0.0, "max_dd": 0.0} for s in ("0", "1")}
    main._drawdown_figure({1: (trades, curves, metrics)}, {1: {"test": close.to_frame("close")}}, {"1": sel})
    assert (tmp_path / "drawdown_episode.png").exists()
