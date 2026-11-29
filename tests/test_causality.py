import numpy as np
import pandas as pd
import pytest

import data


@pytest.mark.parametrize("i", [400, 2_000, 5_000])
def test_features_are_causal(i):
    df = data.load_ohlcv().iloc[:6_000]
    full = data.make_features(df, q=1e-9)
    upto = data.make_features(df.iloc[: i + 1], q=1e-9)
    np.testing.assert_allclose(upto.iloc[-1].to_numpy(), full.iloc[i].to_numpy(), equal_nan=True)


def test_normalizer_uses_train_only():
    f = data.build_fold(data.load_ohlcv(), 1)
    train_raw = f["raw"].loc[f["train"].index, data.FEATURES]
    pd.testing.assert_frame_equal(f["stats"], data.fit_normalizer(train_raw))


def test_fold_fit_ignores_future_bars():
    df = data.load_ohlcv()
    rng = np.random.default_rng(0)
    after = df.index > data.segment(df, 1, "train").index[-1]
    pert = df.copy()
    k = np.exp(rng.normal(0, 0.05, (after.sum(), 1)))
    pert.loc[after, ["open", "high", "low", "close"]] *= k
    pert.loc[after, "volume"] *= rng.uniform(0.1, 10, after.sum())
    a, b = data.build_fold(df, 1), data.build_fold(pert, 1)
    assert a["q"] == b["q"]
    pd.testing.assert_frame_equal(a["stats"], b["stats"])
    pd.testing.assert_frame_equal(a["train"], b["train"])
    assert not np.allclose(a["val"][data.FEATURES], b["val"][data.FEATURES])


def test_flat_bars_after_warmup_raise():
    df = data.load_ohlcv().copy()
    seg = df.index[20_000:20_030]
    for c in ("open", "high", "low"):
        df.loc[seg, c] = df.loc[seg, "close"]
    df.loc[seg, "close"] = df["close"].iloc[20_000]
    df.loc[seg, ["open", "high", "low"]] = df["close"].iloc[20_000]
    df.loc[seg, "volume"] = 1.0
    with pytest.raises(ValueError):
        data.build_fold(df, 1)


def test_ret_1h_scaled_by_gap(ohlc_frame):
    df = ohlc_frame.copy()
    df.iloc[100, df.columns.get_loc("gap_h")] = 2
    f = data.make_features(df, q=1e-9)
    expected = np.log(df["close"].iloc[100] / df["close"].iloc[99]) / np.sqrt(2)
    assert f["ret_1h"].iloc[100] == pytest.approx(expected)
