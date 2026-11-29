import numpy as np
import pandas as pd
import pytest
from conftest import frame_from

import env
import evaluate

COLS = ["net_pnl", "duration_h", "notional_usdt", "qty_btc", "exit_price"]


def test_metrics_calendar_days():
    idx = pd.date_range("2023-01-02", "2024-01-01", freq="D")       # ancla 2023-01-01: 365 días
    eq = pd.Series(np.linspace(1e4, 2e4, len(idx)), idx).drop(idx[10:13])   # huecos
    m = evaluate.metrics(eq, pd.DataFrame(columns=COLS), {})
    assert m["total_return"] == pytest.approx(1.0) and m["ann_return"] == pytest.approx(1.0)


def test_drawdown_and_hit_rate():
    eq = pd.Series([10000, 12000, 9000, 13000.0], pd.date_range("2023-01-01", periods=4, freq="D"))
    tr = pd.DataFrame({"net_pnl": [1, -1, 2], "duration_h": [2, 4, 6], "notional_usdt": [100] * 3,
                       "qty_btc": [1] * 3, "exit_price": [100] * 3})
    m = evaluate.metrics(eq, tr, {})
    assert m["max_dd"] == pytest.approx(-0.25) and m["hit_rate"] == pytest.approx(2 / 3) and m["avg_duration_h"] == 4


def test_random_policy_loses_with_costs(ohlc_frame):
    f = frame_from(ohlc_frame)
    finals = [evaluate.run_policy(f, evaluate.make_random(s), {"mode": "eval"})[1].iloc[-1] for s in range(20)]
    assert np.mean(finals) < env.CAPITAL


def test_flat_equity_and_no_trades_are_nan_not_errors():
    eq = pd.Series(env.CAPITAL, pd.date_range("2023-01-01", periods=10, freq="D"))
    m = evaluate.metrics(eq, pd.DataFrame(columns=COLS), {})
    assert np.isnan(m["sharpe"]) and np.isnan(m["sortino"]) and np.isnan(m["calmar"])
    assert np.isnan(m["hit_rate"]) and np.isnan(m["avg_duration_h"]) and m["turnover"] == 0 and m["n_trades"] == 0


def test_alpha_uses_same_calendar_span():
    idx = pd.date_range("2023-01-02", "2024-01-01", freq="D")
    eq = pd.Series(np.linspace(1e4, 2e4, len(idx)), idx)
    c0 = env.CAPITAL * (1 - env.COST)
    bench = pd.Series(np.linspace(c0, 1.5e4, len(idx)), idx)            # curva de capital desde CAPITAL*(1-COST)
    m = evaluate.metrics(eq, pd.DataFrame(columns=COLS), {"x": bench})
    assert m["alpha_x"] == pytest.approx(1.0 - (bench.loc["2024-01-01"] / 1e4 - 1))
    with pytest.raises(ValueError):
        evaluate.metrics(eq, pd.DataFrame(columns=COLS), {"x": bench * 0.005})   # precios crudos


def test_alpha_guard_uses_raw_first_value_not_first_day_close():
    idx = pd.date_range("2023-01-01", periods=48, freq="h")
    c0 = env.CAPITAL * (1 - env.COST)
    hourly = pd.Series(np.linspace(c0, c0 * 1.04, 48), idx)               # el primer día sube ~4%: el cierre diario ya no es c0
    eq = pd.Series(np.linspace(1e4, 1.02e4, 48), idx)
    assert "alpha_x" in evaluate.metrics(eq, pd.DataFrame(columns=COLS), {"x": hourly})
    with pytest.raises(ValueError):
        evaluate.metrics(eq, pd.DataFrame(columns=COLS), {"x": hourly * 0.005})


def test_buy_and_hold_costs_both_sides():
    idx = pd.date_range("2023-01-01", periods=3, freq="h")
    close = pd.Series([100.0, 110.0, 120.0], idx)
    bh = evaluate.buy_and_hold(close, pd.Series([100.0, 100.0, 110.0], idx), cost=0.01)
    assert bh.iloc[0] == pytest.approx(10_000 * 0.99)
    assert bh.iloc[-1] == pytest.approx(10_000 * 0.99 / 100 * 120 * 0.99)


def test_run_policy_flat_has_trade_columns_and_constant_equity(ohlc_frame):
    tr, eq = evaluate.run_policy(frame_from(ohlc_frame), evaluate.always_flat, {"mode": "eval"})
    assert tr.empty and set(COLS) <= set(tr.columns) and (eq == env.CAPITAL).all()


def test_aggregate_mean_std():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [1.0, 3.0, 5.0]})
    out = evaluate.aggregate(df, ["g"])
    assert out.loc["a", ("v", "mean")] == 2.0 and out.loc["a", ("v", "std")] == pytest.approx(np.sqrt(2))


def test_alpha_strategy_starts_on_sunday_benchmark_weekdays_only():
    idx = pd.date_range("2023-01-01", "2023-01-29", freq="D")           # domingo a domingo; ancla 2022-12-31
    eq = pd.Series(np.linspace(1e4, 1.1e4, len(idx)), idx)
    wk = pd.bdate_range("2022-12-20", "2023-01-27")
    c0, after = env.CAPITAL * (1 - env.COST), wk > "2022-12-30"          # curva plana hasta el viernes previo, luego sube
    bench = pd.Series(c0, wk)
    bench[after] = np.linspace(c0, 1.2e4, after.sum())
    m = evaluate.metrics(eq, pd.DataFrame(columns=COLS), {"x": bench})
    days = 29                                                           # ancla -> 2023-01-29
    assert m["alpha_x"] == pytest.approx((1.1 ** (365 / days) - 1) - ((bench.loc["2023-01-27"] / 1e4) ** (365 / days) - 1))


def test_spx_equity_starts_from_last_close_before_start():
    wk = pd.bdate_range("2022-12-26", "2023-01-06")
    close = pd.Series(np.arange(100.0, 100.0 + len(wk)), wk)
    eq = evaluate.spx_equity(close, "2023-01-01", "2023-01-08", cost=0.0)
    assert eq.index[0] == pd.Timestamp("2023-01-01") and eq.index[-1] == pd.Timestamp("2023-01-08")
    assert eq.iloc[0] == pytest.approx(10_000.0) and eq.iloc[-1] == pytest.approx(10_000 * close.iloc[-1] / close.loc["2022-12-30"])


def test_sharpe_sortino_numeric():
    eq = pd.Series([10000.0, 11000.0, 9900.0, 10890.0], pd.date_range("2023-01-01", periods=4, freq="D"))
    m = evaluate.metrics(eq, pd.DataFrame(columns=COLS), {})
    r = np.array([0.0, 0.10, -0.10, 0.10])                              # primer día = ancla -> cierre del día 1
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(365))
    assert m["sortino"] == pytest.approx(r.mean() * 365 / (np.sqrt(np.mean(np.minimum(r, 0) ** 2)) * np.sqrt(365)))


def test_turnover_two_trades():
    idx = pd.date_range("2023-01-01", periods=365, freq="D")            # ancla + 365 días = 366
    eq = pd.Series(env.CAPITAL, idx)
    tr = pd.DataFrame({"net_pnl": [1.0, -1.0], "duration_h": [1, 1], "notional_usdt": [100.0, 300.0],
                       "qty_btc": [1.0, 2.0], "exit_price": [100.0, 50.0]})
    assert evaluate.metrics(eq, tr, {})["turnover"] == pytest.approx(600 / env.CAPITAL * 365 / 365)


def test_buy_and_hold_flat_price_loses_both_costs():
    idx = pd.date_range("2023-01-01", periods=72, freq="h")
    flat = pd.Series(100.0, idx)
    bh = evaluate.buy_and_hold(flat, flat, cost=0.01)
    m = evaluate.metrics(bh, pd.DataFrame(columns=COLS), {})
    assert m["total_return"] == pytest.approx(0.99 ** 2 - 1)


def test_strategy_gain_on_first_day_is_reported():
    eq = pd.Series([10100.0, 10100.0], pd.date_range("2023-01-01", periods=2, freq="D"))
    assert evaluate.metrics(eq, pd.DataFrame(columns=COLS), {})["total_return"] == pytest.approx(0.01)
