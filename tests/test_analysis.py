import numpy as np
import pandas as pd
import pytest

import analysis


def test_max_drawdown_window():
    eq = pd.Series([1, 3, 2, 1.5, 4, 3.5], pd.date_range("2023-01-01", periods=6, freq="h"))
    assert analysis.max_drawdown_window(eq) == (eq.index[1], eq.index[3])


def test_break_even_cost():
    trades = pd.DataFrame({"gross_pnl": [10.0, 10.0], "notional_usdt": [1000.0, 1000.0], "qty_btc": [1.0, 1.0],
                           "exit_price": [1000.0, 1000.0]})
    assert analysis.break_even_cost(trades) == pytest.approx(0.005)
    assert pd.isna(analysis.break_even_cost(trades.assign(gross_pnl=-1.0)))


def test_exposure_sums_to_100():
    t = pd.DataFrame({"side": ["long", "short"], "duration_h": [20, 30]})
    assert analysis.exposure(t, 100) == {"pct_long": 20.0, "pct_short": 30.0, "pct_flat": 50.0}


def _worst_fixture():
    ts = pd.date_range("2023-01-01", periods=6, freq="h")
    row = lambda seed, pnl, e, x, reason: {"fold": 1, "seed": seed, "decision_time": ts[0], "entry_time": e, "exit_time": x,
                                           "reason": reason, "side": "long", "entry_price": 100.0, "net_pnl": pnl,
                                           "equity_before": 10_000.0, "equity_after": 10_000.0 + pnl}
    logs = pd.DataFrame([row(0, -5.0, ts[2], ts[5], "cierre"), row(1, -9.0, ts[2], ts[5], "cierre"), row(0, -1.0, ts[3], ts[4], "stop")])
    raw = pd.DataFrame(0.0, index=ts, columns=__import__("data").FEATURES)
    close = pd.Series([100, 100, 100, 105, 110, 90.0], index=ts)
    return logs, raw, close


def test_worst_trades_dedupes_same_entry_across_seeds():
    logs, raw, close = _worst_fixture()
    w = analysis.worst_trades(logs, raw, 3, close, 24)
    assert list(w["net_pnl"]) == [-9.0, -1.0] and (w["state_position"] == 0).all()


def test_worst_trades_state_before_agent_close():
    logs, raw, close = _worst_fixture()
    w = analysis.worst_trades(logs, raw, 3, close, 24).iloc[0]
    assert w["state_close_time"] == close.index[4] and w["state_close_position"] == 1.0
    assert w["state_close_float_pnl"] == pytest.approx(10 * np.log(1.1))
    assert w["state_close_time_frac"] == pytest.approx(3 / 24)      # barras 2, 3 y 4 en posición


def test_worst_trades_two_seeds_concat_has_no_row_multiplication():
    logs, raw, close = _worst_fixture()
    s0, s1 = logs[logs["seed"] == 0], logs[logs["seed"] == 1].assign(entry_time=close.index[1], exit_time=close.index[5], net_pnl=-20.0)
    both = pd.concat([s0, s1])                                     # índices repetidos 0, 1 y 0
    w = analysis.worst_trades(both, raw, 5, close, 24)
    assert len(w) == 3 and w["net_pnl"].is_unique
    row = w[w["net_pnl"] == -20.0].iloc[0]                         # entrada en la barra 1, cierre en la 5 (época: barra 4)
    assert row["state_close_time"] == close.index[4] and row["state_close_time_frac"] == pytest.approx(4 / 24)
    stop = w[w["reason"] == "stop"].iloc[0]
    assert pd.isna(stop["state_close_position"])


def test_window_return_is_relative_to_window_start():
    eq = pd.Series([10_000, 12_000, 13_200, 9_000], pd.date_range("2023-01-01", periods=4, freq="D"))
    assert analysis.window_return(eq, eq.index[1], eq.index[2]) == pytest.approx(0.10)


def test_mirror_negates_log_returns_and_keeps_ohlc_valid(ohlc_frame):
    test = ohlc_frame.iloc[100:200]
    m = analysis.mirror_ohlcv(test, 100.0)
    np.testing.assert_allclose(np.log(m["close"]).diff().dropna(), -np.log(test["close"]).diff().dropna(), atol=1e-12)
    assert (m["high"] >= m[["open", "close"]].max(axis=1)).all() and (m["low"] <= m[["open", "close"]].min(axis=1)).all()
    one = analysis.mirror_ohlcv(test.iloc[:1].assign(close=110.0), 100.0)
    assert np.log(one["close"].iloc[0] / 100.0) == pytest.approx(-np.log(1.1))
    assert (m["volume"] == test["volume"]).all() and (m["gap_h"] == test["gap_h"]).all()


def test_sharpe_se_matches_lo_formula():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.004] * 20)
    sr, se = analysis.sharpe_se(r)
    d = r.mean() / r.std()
    assert sr == pytest.approx(d * np.sqrt(365)) and se == pytest.approx(np.sqrt((1 + 0.5 * d ** 2) / 100) * np.sqrt(365))


def test_block_bootstrap_ci_excludes_zero_only_for_a_real_edge():
    rng = np.random.default_rng(1)
    noise = pd.Series(rng.normal(0, 0.01, 300))
    noise = noise - noise.mean() + 0.0002                                  # media casi 0: el IC debe contener 0
    _, lo, hi = analysis.block_bootstrap_ci(noise)
    assert lo < 0 < hi
    _, lo, hi = analysis.block_bootstrap_ci(noise + 0.02)
    assert lo > 0
    assert analysis.block_bootstrap_ci(noise) == analysis.block_bootstrap_ci(noise)       # semilla fija
