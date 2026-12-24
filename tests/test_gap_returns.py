import pandas as pd
import pytest

from a_share_multifactor.data_loader import fetch_hs300_benchmark
from a_share_multifactor.factors import compute_momentum


def test_missing_close_is_not_a_zero_return_or_a_bridge():
    dates = pd.date_range("2026-01-05", periods=5)
    prices = pd.Series([100.0, 102.0, None, 110.0, 121.0])
    momentum = compute_momentum(prices, window=1)
    assert momentum.iloc[2:4].isna().all()
    assert momentum.iloc[-1] == pytest.approx(0.1)
    result = fetch_hs300_benchmark(
        "2026-01-05",
        "2026-01-09",
        fetch_fn=lambda *_: pd.DataFrame({"date": dates, "close": prices}),
    )
    assert list(result.date) == [dates[1], dates[4]]
    assert list(result.benchmark_return) == pytest.approx([0.02, 0.1])
