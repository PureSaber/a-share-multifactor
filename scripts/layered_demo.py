"""Write a deterministic synthetic Studio cache in a new directory, without network access."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def build(root, *, simulate_etf=False):
    root.mkdir(parents=True)
    dates = pd.bdate_range("2023-11-01", periods=137)
    symbols = [f"S{i:03d}" for i in range(10)]
    rng = np.random.default_rng(32)

    def write(frame, name):
        path = root / "cn_a" / (name + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    prices, facts, forecasts, flows = [], [], [], []
    for i, symbol in enumerate(symbols):
        closes = ((10 + i) * np.exp(rng.normal(0.0003, 0.008, len(dates)).cumsum())).round(2)
        for n, (d, price) in enumerate(zip(dates, closes, strict=True)):
            prices.append(
                {
                    "symbol": symbol,
                    "date": d,
                    "open": price,
                    "close": price,
                    "high": price + 0.1,
                    "low": price - 0.1,
                    "volume": 1000000,
                    "is_st": False,
                    "industry": f"sector{i % 3}",
                    "source": "synthetic",
                    "adjustment": "none",
                }
            )
            flows.append({"symbol": symbol, "date": d, "northbound_hold_ratio": 2 + 0.01 * i * n})
            if n % 50 == 0:
                facts.append(
                    {
                        "symbol": symbol,
                        "date": d,
                        "available_at": d,
                        "market_cap": 1e9 * (i + 1),
                        "pe_ratio": 10 + i,
                        "pb_ratio": 1 + 0.1 * i,
                    }
                )
                forecasts.append(
                    {"symbol": symbol, "effective_date": d, "forecast_score": (i + n) % 4}
                )
    frame = pd.DataFrame(prices)
    write(frame, "daily/prices")
    write(frame[["symbol", "date"]].assign(in_universe=1), "universe/hs300_membership")
    write(pd.DataFrame(facts), "fundamentals")
    write(pd.DataFrame(forecasts), "alt/earnings_forecast")
    write(pd.DataFrame(flows), "alt/northbound_holdings")
    write(
        pd.DataFrame(
            [
                {"date": d, "industry": f"sector{i}", "industry_return": 0.001 * (i + 1)}
                for d in dates
                for i in range(3)
            ]
        ),
        "alt/industry_returns",
    )
    write(
        pd.DataFrame(
            {
                "date": dates,
                "benchmark_return": 0.001,
                "benchmark_kind": "total_return",
                "benchmark_symbol": "H00300",
            }
        ),
        "benchmark/hs300_index",
    )
    # A second, marked sleeve holds a synthetic ETF and cash. No orders are sent for that sleeve.
    peer_nav = 50000 * np.exp(rng.normal(0, 0.004, len(dates)).cumsum())
    momentum = (
        frame.pivot(index="date", columns="symbol", values="close")
        .pct_change(20)
        .fillna(0)
        .mul(10)
        .clip(-1, 1)
    )
    context = {
        "evidence_kind": "synthetic",
        "shocks": {
            "small_cap": {"market": -0.06, "factors": {"size": 0.14}},
            "sector": {"market": -0.04, "industries": {"sector0": -0.16}},
            "momentum_reversal": {"market": -0.06, "factors": {"momentum": -0.12}},
            "liquidity": {"market": -0.08, "symbols": {"S001": -0.14}},
            "overlap": {"market": -0.05, "symbols": {"S000": -0.15, "S001": -0.15}},
        },
        "budget_shares": {"ashare": 0.7, "fund": 0.3},
        "dynamic_budget": {"window": 10, "volatility_floor": 0.003},
        "lookthrough": {"funds": ["DEMO-ETF"], "base_currency": "CNY", "max_age_days": 365},
        "disclosures": [
            {
                "disclosure_id": "demo",
                "fund_id": "DEMO-ETF",
                "holding_date": "2023-10-20",
                "available_at": "2023-10-23T00:00:00Z",
                "instrument_id": s,
                "asset_type": "security",
                "currency": "CNY",
                "weight": 0.5,
                "source": "synthetic",
                "evidence_id": "demo",
            }
            for s in symbols[:2]
        ],
        "sessions": {
            d.date().isoformat(): {
                "available_at": d.date().isoformat() + "T07:00:00Z",
                "companions": {"fund": {"nav": round(nav, 2), "weights": {"DEMO-ETF": 0.20}}},
                "classifications": {s: f"sector{i % 3}" for i, s in enumerate(symbols)},
                "adv": {"DEMO-ETF": 5000000},
                "trading": {"DEMO-ETF": "both"},
                "exposures": {
                    s: {"size": (i - 4.5) / 5, "momentum": float(momentum.loc[d, s])}
                    for i, s in enumerate(symbols)
                },
            }
            for d, nav in zip(dates, peer_nav, strict=True)
        },
    }
    if simulate_etf:
        simulate_fund(root, frame, context)
    (root / "layered_risk.json").write_text(json.dumps(context, indent=2), encoding="utf-8")


def simulate_fund(root, frame, context):
    from a_share_multifactor.companion import attach_sleeve
    from a_share_multifactor.config import AppConfig
    from a_share_multifactor.run_contract import _replay, _write_certified_v2

    # Synthetic equal-weight, daily rebalanced basket. Only the execution rules use a fixture ID.
    stocks = frame.pivot(index="date", columns="symbol", values="close")[["S000", "S001"]]
    price = (4 * (1 + stocks.pct_change().fillna(0).mean(axis=1)).cumprod()).round(3)
    # Start both accounts after the template's 60-day listing warm-up.
    price = price.iloc[59:]
    context["sessions"] = {str(d.date()): context["sessions"][str(d.date())] for d in price.index}
    panel = pd.DataFrame(
        {
            "date": price.index,
            "symbol": "510300",
            "open": price,
            "high": price + 0.01,
            "low": price - 0.01,
            "close": price,
            "volume": 1000000,
            "composite_score": 1.0,
            "source": "synthetic",
        }
    ).reset_index(drop=True)
    config = AppConfig()
    config.costs.initial_capital = 50000
    # End the sleeve's close at the bar timestamp. A single bar per day suffices.
    target = {
        d.date(): {"510300": 2000 if i % 2 == 0 else 3000} for i, d in enumerate(price.index[::15])
    }
    directory = root / "etf-ledger"
    directory.mkdir()
    replay = _replay(
        panel,
        config,
        directory.name,
        account_id="fund-account",
        strategy_id="fund",
        target_schedule=target,
    )
    _write_certified_v2(directory, panel, config, None, replay=replay)
    context["lookthrough"]["funds"] = ["510300"]
    for disclosure in context["disclosures"]:
        disclosure["fund_id"] = "510300"
    for day, row in context["sessions"].items():
        row["companions"] = {}
        row["trading"] = {"510300": "both"}
        row["adv"] = {"510300": float(price.loc[day]) * 1000000}
    attach_sleeve(context, "fund", directory)


if __name__ == "__main__":
    build(Path(sys.argv[1]), simulate_etf="--simulate-etf" in sys.argv)
