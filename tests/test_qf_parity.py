"""Wave 3: multifactor compute_factors must match quant_factors for shared ids."""

from __future__ import annotations

import numpy as np
import pandas as pd
from quant_factors.core import compute_factors as qf_compute

from a_share_multifactor.factors import SHARED_QF_FACTORS, compute_factors, quant_factors_version


def _panel(n_days: int = 1261, n_symbols: int = 12) -> pd.DataFrame:
    """Include a full 1,260-day window and the inputs for the extended catalog."""
    rows = []
    rng = np.random.default_rng(42)
    for i, sym in enumerate([f"S{i:03d}" for i in range(n_symbols)]):
        close = 10 + i + np.cumsum(rng.normal(0, 0.02, n_days))
        for d in range(n_days):
            rows.append(
                {
                    "date": pd.Timestamp("2024-01-02") + pd.Timedelta(days=d),
                    "symbol": sym,
                    "open": close[d],
                    "high": close[d] * 1.01,
                    "low": close[d] * 0.99,
                    "close": close[d],
                    "volume": 1_000_000 + 1000 * d,
                    "volume_unit": "shares",
                    "share_basis": "raw",
                    "free_float_shares": 100_000_000,
                    "amount": (1_000_000 + 1000 * d) * close[d],
                    "amount_unit": "currency",
                    "currency": "CNY",
                    "return_close": close[d],
                    "pe_ratio": 10.0 + i,
                    "pb_ratio": 1.5 + i / 10,
                    "market_cap": 1.0e10 + i * 1.0e8,
                    "net_profit_parent_ttm": 1.0e9 if i % 2 == 0 else -2.0e8,
                    "net_profit_parent_ttm_prior_year": 5.0e8,
                    "book_equity": 5.0e9,
                    "gross_profit": 2.0e9,
                    "total_assets": 2.0e10 + d,
                    "total_assets_prior_year": 1.8e10,
                    "cash_dividend_ttm": 1e6 + 1000 * i,
                    "operating_cashflow_ttm": 2e8 + 1000 * d,
                    "total_debt": 4e8 + 1000 * i,
                    "revenue_ttm": 3e9 + 1000 * d,
                    "revenue_ttm_prior_year": 2e9,
                    "analyst_revision": 0.01 * (i - 5),
                    "expected_growth": 0.1 + 0.001 * i,
                    "forward_net_profit": 1e8 + 1000 * i,
                    "industry": f"Group{i % 3}",
                    "statement_currency": "CNY",
                    "market_return": 0.001 * ((d % 7) - 3),
                }
            )
    return pd.DataFrame(rows)


def test_quant_factors_version_pinned() -> None:
    assert quant_factors_version() == "0.3.0"


def test_shared_factors_numeric_parity() -> None:
    panel = _panel()
    names = list(SHARED_QF_FACTORS)
    via_asm = compute_factors(panel, factor_names=names)
    via_qf = qf_compute(panel, factors=names)
    for name in names:
        a = via_asm[name].to_numpy(dtype=float)
        b = via_qf[name].to_numpy(dtype=float)
        assert np.isfinite(a).any(), f"{name} produced no finite values"
        # Warm-up and missing observations must agree as well as numeric values.
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=name)
