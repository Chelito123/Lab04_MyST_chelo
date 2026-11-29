import pytest

import analysis


def test_expected_max_sharpe_grows_with_n():
    assert analysis.expected_max_sharpe(96, 1.0) > analysis.expected_max_sharpe(16, 1.0) > 0


def test_psr_in_unit_interval_and_monotone():
    lo, hi = analysis.psr(0.5, 1.0, 365), analysis.psr(2.0, 1.0, 365)
    assert 0 <= lo < hi <= 1
    assert analysis.psr(1.0, 1.0, 365) == pytest.approx(0.5)


def test_reentry_cost_is_bh_minus_always_long():
    assert analysis.reentry_cost(1.549784, -0.095681) == pytest.approx(1.645465)
