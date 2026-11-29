"""Operación de referencia calculada a mano y contribución."""
import math

import numpy as np
import pytest

import env
import reward

BASE = [[99.8, 100.2, 99.6, 100.0], [100.0, 101.0, 99.5, 100.5]]  # barra 0 = decisión, barra 1 = entrada


def run(bars, side, tp_first=False, H=4):
    ex = env.simulate_trade(np.array(BASE + bars), i=1, side=side, H=H, sl=0.02, tp=0.03, tp_first=tp_first)
    return ex, reward.trade_pnl(10_000, side, 100.0, ex.price, 0.00125)


def test_reference_trades():
    ex, p = run([[100.5, 103.5, 100.2, 103.2]], +1)                      # take-profit en la barra 2
    assert (ex.j, ex.price, ex.reason, ex.ambiguous) == (2, 103.0, "take_profit", False)
    assert ex.mae == pytest.approx(0.005) and p["net"] == pytest.approx(274.625)
    ex, p = run([[100.5, 103.5, 97.5, 101.0]], +1)                       # ambigua: gana el stop
    assert (ex.price, ex.reason, ex.ambiguous) == (98.0, "stop", True) and p["net"] == pytest.approx(-224.75)
    ex, _ = run([[100.5, 103.5, 97.5, 101.0]], +1, tp_first=True)
    assert (ex.price, ex.reason) == (103.0, "take_profit")
    ex, p = run([[100.5, 101.5, 99.5, 100.7], [100.7, 101.2, 99.9, 100.9], [100.9, 101.8, 100.1, 101.0]], +1)
    assert (ex.j, ex.price, ex.reason) == (4, 101.0, "horizon") and p["net"] == pytest.approx(74.875)
    ex, p = run([[102.5, 103.0, 101.0, 102.0]], -1)                      # corto: abre sobre el stop → llena al open
    assert (ex.j, ex.price, ex.reason) == (2, 102.5, "stop")
    assert ex.mae == pytest.approx(0.025) and p["net"] == pytest.approx(-275.3125)


def test_gap_through_target_and_short_symmetry():
    ex, _ = run([[104.0, 105.0, 103.0, 104.5]], +1)                      # largo: abre sobre el objetivo
    assert (ex.j, ex.price, ex.reason) == (2, 104.0, "take_profit")
    ex, _ = run([[96.0, 97.0, 95.0, 96.5]], -1)                          # corto: abre bajo el objetivo
    assert (ex.j, ex.price, ex.reason) == (2, 96.0, "take_profit")
    ex, _ = run([[100.5, 102.5, 96.5, 101.0]], -1)                       # corto ambigua: gana el stop
    assert (ex.price, ex.reason, ex.ambiguous) == (102.0, "stop", True)


def test_contribution():
    assert reward.contribution(10_000, 10_274.625, 0.005, 0.0) == pytest.approx(100 * math.log(1.0274625))
    assert reward.contribution(10_000, 10_000, 0.02, 0.5) == pytest.approx(-1.0)


def test_entry_bar_target_and_mae_cases():
    entry_hit = np.array([[99.8, 100.2, 99.6, 100.0], [100.0, 103.5, 100.2, 103.2]])
    ex = env.simulate_trade(entry_hit, i=1, side=1, H=4, sl=0.02, tp=0.03)
    assert (ex.j, ex.price, ex.reason, ex.mae) == (1, 103.0, "take_profit", 0.0)    # toca el objetivo al entrar
    ambiguous = np.array([[99.8, 100.2, 99.6, 100.0], [100.0, 103.5, 97.5, 101.0]])
    ex = env.simulate_trade(ambiguous, i=1, side=1, H=4, sl=0.02, tp=0.03, tp_first=True)
    assert (ex.price, ex.reason, ex.ambiguous, ex.mae) == (103.0, "take_profit", True, pytest.approx(0.025))
    ex, _ = run([[100.5, 103.5, 97.5, 101.0]], +1)
    assert ex.mae == pytest.approx(0.02)                                 # stop al nivel: MAE = distancia al stop
    ex, _ = run([[100.5, 101.5, 99.5, 100.7], [100.7, 101.2, 99.9, 100.9], [100.9, 101.8, 100.1, 101.0]], +1)
    assert ex.mae == pytest.approx(0.005)                                # horizonte: peor low = 99.5
    ex, _ = run([[100.5, 103.5, 99.0, 103.2]], +1)                       # la barra de salida se hunde bajo la entrada
    assert (ex.reason, ex.mae) == ("take_profit", pytest.approx(0.01))


def test_exit_native_types():
    ex, _ = run([[100.5, 103.5, 97.5, 101.0]], +1)
    assert isinstance(ex.ambiguous, bool) and isinstance(ex.price, float) and isinstance(ex.mae, float)


def test_until_returns_none_without_exit_and_matches_full_run():
    bars = np.array(BASE + [[100.5, 101.5, 99.5, 100.7], [100.7, 101.2, 99.9, 100.9], [100.9, 101.8, 100.1, 101.0]])
    assert env.simulate_trade(bars, 1, +1, 4, 0.02, 0.03, until=3) is None
    assert env.simulate_trade(bars, 1, +1, 4, 0.02, 0.03, until=4) == env.simulate_trade(bars, 1, +1, 4, 0.02, 0.03)
