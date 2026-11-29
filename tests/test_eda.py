import numpy as np
import pandas as pd

import eda


def test_unit_root_tests():
    rng = np.random.default_rng(0); noise = rng.normal(size=3_000); walk = noise.cumsum()
    assert eda.adf(noise)[1] < 0.01 and eda.adf(walk)[1] > 0.10
    assert eda.kpss(noise)[0] < 0.463 and eda.kpss(walk)[0] > 0.739


def test_regimes_20pct_rule():
    path = np.r_[np.linspace(100, 150, 50), np.linspace(150, 105, 50), np.linspace(105, 147, 50)]
    r = eda.regimes(pd.Series(path, pd.date_range("2020-01-01", periods=150, freq="D")))
    assert list(r["kind"]) == ["bull", "bear", "bull"]


def test_acf_ljung_box():
    x = np.random.default_rng(1).normal(size=2_000)
    a = eda.acf(x, 5)
    assert a[0] == 1 and len(a) == 6 and abs(a[1:]).max() < 0.1
    assert eda.ljung_box(x, 10)[1] > 0.01


def test_regimes_threshold_param():
    path = np.r_[np.linspace(100, 150, 50), np.linspace(150, 105, 50), np.linspace(105, 147, 50)]
    r = eda.regimes(pd.Series(path, pd.date_range("2020-01-01", periods=150, freq="D")), threshold=0.5)
    assert list(r["kind"]) == ["bull"]
