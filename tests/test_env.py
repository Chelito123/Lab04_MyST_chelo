import warnings

import numpy as np
import pandas as pd
import pytest
from conftest import frame_from
from stable_baselines3.common.env_checker import check_env

import data
import env


def test_check_env_no_warnings(ohlc_frame):
    for e in (env.BTCTradingEnv(frame_from(ohlc_frame)), env.BarControlEnv(frame_from(ohlc_frame))):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            check_env(e)


def test_accounting_identity(ohlc_frame):
    e = env.BTCTradingEnv(frame_from(ohlc_frame), mode="eval"); e.reset(seed=0)
    rng, done = np.random.default_rng(0), False
    while not done:
        _, _, term, trunc, info = e.step(int(rng.integers(4))); done = term or trunc
    assert info["equity"] == pytest.approx(env.CAPITAL + sum(t["net_pnl"] for t in e.trades), abs=1e-6)
    assert len(e.trades) > 5


def test_bar_control_identity(ohlc_frame):
    e = env.BarControlEnv(frame_from(ohlc_frame), mode="eval"); e.reset(seed=0)
    rng, done, k = np.random.default_rng(0), False, 0
    while not done:
        k += 1                                              # la última decisión deja una posición abierta
        _, _, term, trunc, info = e.step(1 if k >= len(ohlc_frame) - 1 else int(rng.integers(3)))
        done = term or trunc
    assert info["equity"] == pytest.approx(env.CAPITAL + sum(t["net_pnl"] for t in e.trades), abs=1e-6)
    assert e.pos == 0 and e.trades[-1]["exit_time"] == e.ts[-1]
    assert len(e.trades) > 5


def test_gap_blocks_open_and_wait_tau(ohlc_frame):
    f = frame_from(ohlc_frame); f.iloc[50, f.columns.get_loc("gap_h")] = 5      # faltan 4 h antes de la barra 50
    e = env.BTCTradingEnv(f, H=24, mode="eval"); e.reset(seed=0); e.t = 30
    _, _, _, _, info = e.step(1)
    assert info["invalid"] and not e.trades                                     # la operación cruzaría el hueco
    e.t = 49; _, _, _, _, info = e.step(0)
    assert info["tau"] == 5


def test_no_trade_crosses_segment_end(ohlc_frame):
    e = env.BTCTradingEnv(frame_from(ohlc_frame), H=24, mode="eval"); e.reset(seed=0)
    e.t = len(ohlc_frame) - 10
    _, _, _, _, info = e.step(1)
    assert info["invalid"] and not e.trades


def _gap_frame(ohlc_frame, gap):
    """Frame sin la barra 50 (un hueco real) con gap_h=gap en la nueva barra 50."""
    f = frame_from(ohlc_frame).drop(ohlc_frame.index[50])
    f.iloc[50, f.columns.get_loc("gap_h")] = gap
    return f


def test_single_hour_gap_is_crossed(ohlc_frame):
    f = _gap_frame(ohlc_frame, 2)
    e = env.BTCTradingEnv(f, H=24, k_sl=100, k_tp=100, k_review=24, mode="eval"); e.reset(seed=0); e.t = 30
    _, _, _, _, info = e.step(1)                                         # horizonte en la barra 54
    assert not info["invalid"] and info["tau"] == 25 == (f.index[54] - f.index[30]) // env.HOUR
    assert e.trades[0]["duration_h"] == 25


def test_long_gap_blocks_and_no_overblocking(ohlc_frame):
    e = env.BTCTradingEnv(_gap_frame(ohlc_frame, 3), H=24, mode="eval"); e.reset(seed=0); e.t = 30
    _, _, _, _, info = e.step(1)
    assert info["invalid"] and not e.trades
    e = env.BTCTradingEnv(_gap_frame(ohlc_frame, 5), H=24, k_review=24, mode="eval"); e.reset(seed=0); e.t = 25
    _, _, _, _, info = e.step(1)                                         # t+H = 49 < 50: el hueco queda fuera
    assert not info["invalid"] and len(e.trades) == 1


def test_end_boundary(ohlc_frame):
    n = len(ohlc_frame)
    e = env.BTCTradingEnv(frame_from(ohlc_frame), H=24, k_review=24, mode="eval"); e.reset(seed=0); e.t = n - 25
    _, _, _, trunc, info = e.step(1)
    assert not info["invalid"] and trunc                                 # cabe una operación, y ya no caben más
    e = env.BTCTradingEnv(frame_from(ohlc_frame), H=24, mode="eval"); e.reset(seed=0); e.t = n - 24
    _, _, _, trunc, info = e.step(1)
    assert info["invalid"] and trunc


def test_rewards_telescope_and_path(ohlc_frame):
    e = env.BTCTradingEnv(frame_from(ohlc_frame), mode="eval", lam=0.0); e.reset(seed=0)
    rng, done, total, taus = np.random.default_rng(3), False, 0.0, 0
    while not done:
        _, r, term, trunc, info = e.step(int(rng.integers(4))); taus += info["tau"]; total += r; done = term or trunc
    assert total == pytest.approx(100 * np.log(info["equity"] / env.CAPITAL))
    ts = [p[0] for p in e.equity_path]
    assert len(ts) == e.t + 1 and all(b > a for a, b in zip(ts, ts[1:]))
    assert taus == (e.ts[e.t] - e.ts[0]) // env.HOUR                     # los tau suman horas de reloj


def test_invalid_mode(ohlc_frame):
    with pytest.raises(ValueError):
        env.BTCTradingEnv(frame_from(ohlc_frame), mode="test")


def test_observation_with_data_up_to_i_equals_full_series():
    val = data.build_fold(data.load_ohlcv(), 1)["val"]
    for i in (100, 2500, 6000):
        obs = []
        for frame in (val, val.iloc[: i + 1]):                           # serie completa vs datos hasta i
            e = env.BTCTradingEnv(frame, mode="eval"); e.reset(seed=0); e.t = i
            obs.append(e._obs())
        assert np.array_equal(obs[0], obs[1])


def test_env_reproduces_hand_trade():
    bars = [[99.8, 100.2, 99.6, 100.0], [100.0, 101.0, 99.5, 100.5], [100.5, 103.5, 100.2, 103.2]] + [[103.2] * 4] * 6
    f = pd.DataFrame(bars, columns=["open", "high", "low", "close"],
                     index=pd.date_range("2020-01-01", periods=len(bars), freq="h"))
    f["gap_h"], f["sigma"] = 1, 0.01                                     # k_sl*sigma*sqrt(4) = 0.02, k_tp = 0.03
    for c in data.FEATURES:
        f[c] = 0.0
    e = env.BTCTradingEnv(f, H=4, mode="eval"); e.reset(seed=0)
    _, reward, _, _, info = e.step(1)
    tr = e.trades[0]
    assert (tr["reason"], tr["exit_price"], tr["entry_price"], tr["duration_h"]) == ("take_profit", 103.0, 100.0, 2)
    assert tr["net_pnl"] == pytest.approx(274.625) and info["tau"] == 2
    assert reward == pytest.approx(100 * np.log(10274.625 / 10000))


HAND = [[99.8, 100.2, 99.6, 100.0], [100.0, 101.0, 99.5, 100.5], [100.5, 101.5, 100.2, 101.0],
        [102.0, 103.0, 101.5, 102.5]] + [[102.5] * 4] * 6


def _hand_env(bars=HAND, sigma=0.5, k_review=1):
    """Frame a mano; sigma=0.5 deja stop y objetivo lejanos, sigma=0.01 con H=4 da stop 2% y objetivo 3%."""
    bars = bars + [[bars[-1][3]] * 4] * 6
    f = pd.DataFrame(bars, columns=["open", "high", "low", "close"],
                     index=pd.date_range("2020-01-01", periods=len(bars), freq="h"))
    f["gap_h"], f["sigma"] = 1, sigma
    for c in data.FEATURES:
        f[c] = 0.0
    e = env.BTCTradingEnv(f, H=4, k_review=k_review, mode="eval"); e.reset(seed=0)
    return e


def test_hold_then_close_exits_at_next_open():
    e = _hand_env()
    obs, r, _, _, info = e.step(1)                                       # abre en open[1]=100; época al close de la barra 1
    assert r == 0 and info["tau"] == 1 and e.pos == 1
    np.testing.assert_allclose(obs[-3:], [1, 10 * np.log(100.5 / 100.0), 0.25], atol=1e-6)
    obs, r, _, _, info = e.step(0)                                       # mantiene: época al close de la barra 2
    np.testing.assert_allclose(obs[-3:], [1, 10 * np.log(101.0 / 100.0), 0.5], atol=1e-6)
    assert r == 0 and info["tau"] == 1 and not e.trades
    _, r, _, _, info = e.step(3)                                         # cierra al open[3] = 102
    tr = e.trades[0]
    assert (tr["reason"], tr["exit_price"], tr["duration_h"], info["tau"]) == ("cierre", 102.0, 2, 1)
    assert tr["net_pnl"] == pytest.approx(174.75) and tr["mae"] == pytest.approx(0.005)    # MAE a mano: peor low de las barras 1-2 = 99.5 (acarreado entre épocas), 1 - 99.5/100
    assert r == pytest.approx(100 * np.log(10174.75 / 10000)) and e.pos == 0


def test_invalid_actions_in_both_states():
    e = _hand_env()
    assert e.step(3)[4]["invalid"]                                       # sin posición, cerrar es inválido
    e.t = 0; e.step(1)
    assert e.step(2)[4]["invalid"] and e.step(1)[4]["invalid"] and e.pos == 1    # abrir/invertir con posición
    assert not e.step(0)[4]["invalid"]


def test_k_review_epochs_inside_a_trade(ohlc_frame):
    for k, expected in ((1, 24), (6, 4)):
        e = env.BTCTradingEnv(frame_from(ohlc_frame), H=24, k_sl=100, k_tp=100, k_review=k, mode="eval")
        e.reset(seed=0); steps = 1; e.step(1)
        while not e.trades:
            e.step(0); steps += 1
        assert steps == expected and e.trades[0]["reason"] == "horizon"


def test_exit_inside_review_segment():
    pre = [[99.8, 100.2, 99.6, 100.0], [100.0, 100.5, 99.5, 100.2]]
    stop = _hand_env(pre + [[100.2, 100.4, 97.5, 98.0], [98.0, 99.0, 97.0, 98.5]], 0.01, k_review=3)
    _, r, _, _, info = stop.step(1)                                      # el stop se toca en la barra 2 < until=3
    tr = stop.trades[0]
    assert (tr["reason"], tr["exit_price"], tr["duration_h"], info["tau"]) == ("stop", 98.0, 2, 2)
    assert tr["mae"] == pytest.approx(0.02) and tr["net_pnl"] == pytest.approx(-224.75)
    tp = _hand_env(pre + [[100.2, 103.5, 100.1, 103.2], [103.2, 104.0, 103.0, 103.5]], 0.01, k_review=3)
    tp.step(1)
    tr = tp.trades[0]
    assert (tr["reason"], tr["exit_price"]) == ("take_profit", 103.0)
    assert tr["mae"] == pytest.approx(0.005) and tr["net_pnl"] == pytest.approx(274.625)


@pytest.mark.parametrize("open2, reason", [(97.0, "stop"), (104.0, "take_profit"), (100.5, "cierre")])
def test_close_when_open_already_crossed_level(open2, reason):
    e = _hand_env([[99.8, 100.2, 99.6, 100.0], [100.0, 100.5, 99.5, 100.2], [open2, open2 + 1, open2 - 1, open2]],
                  0.01)
    e.step(1); e.step(3)
    assert (e.trades[0]["reason"], e.trades[0]["exit_price"]) == (reason, open2)


def test_k_review_must_be_positive(ohlc_frame):
    with pytest.raises(ValueError):
        env.BTCTradingEnv(frame_from(ohlc_frame), k_review=0)


def test_incremental_review_matches_single_shot():
    val = data.build_fold(data.load_ohlcv(), 1)["val"].iloc[:3000]
    logs = []
    for k in (24, 1, 6):                                                 # k=24=H simula la operación de una vez
        e = env.BTCTradingEnv(val, H=24, k_review=k, mode="eval"); e.reset(seed=0); done = False
        while not done:
            _, _, te, tr, _ = e.step(0 if e.pos else 1 + e.t % 2); done = te or tr
        logs.append(e.trades)
    assert len(logs[0]) > 50 and logs[0] == logs[1] == logs[2]


def test_always_long_matches_across_review_frequencies():
    val = data.build_fold(data.load_ohlcv(), 1)["val"].iloc[:3000]
    out = []
    for k in (24, 1):
        e = env.BTCTradingEnv(val, H=24, k_review=k, mode="eval"); e.reset(seed=0); done = False
        while not done:
            _, _, te, tr, _ = e.step(0 if e.pos else 1); done = te or tr
        out.append((e.trades, e.equity_path[-1]))
    assert out[0] == out[1]
