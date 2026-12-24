import json

import pandas as pd
import pytest

from a_share_multifactor.config import AppConfig
from a_share_multifactor.layered_risk import bind_context, publish_review, session_context
from a_share_multifactor.run_contract import _replay


def replay_case(tmp_path, *, cap=0.6, closed=False, joint=False, adaptive=False, liquidity=False):
    dates = pd.bdate_range("2024-03-04", periods=5)
    panel = pd.DataFrame(
        {
            "date": dates,
            "symbol": "000001",
            "open": 10.0,
            "close": [10.0, 10.0, 10.5, 10.5, 10.5],
            "low": 9.99,
            "high": 10.51,
            "volume": 1_000_000,
            "composite_score": 1.0,
        }
    )
    settings = {
        "mode": "joint" if joint else "single",
        "limits": {"max_single_weight": cap},
        "account_limits": {"max_single_weight": 0.3 if joint else 1.0},
        "max_stress_loss": 0.2,
        "market_drop": 0.1,
    }
    if adaptive:
        settings["response"] = "adaptive"
    if liquidity:
        settings["liquidity"] = {"participation": 0.001, "max_days": 2}
    config = AppConfig(layered_risk=settings)
    if closed:
        panel.loc[0, "volume"] = 0
    if joint:
        context = {
            "budget_shares": {"ashare": 0.5, "fund": 0.5},
            "dynamic_budget": {"window": 2, "volatility_floor": 0.003},
            "lookthrough": {"funds": ["ETF"], "base_currency": "CNY", "max_age_days": 30},
            "disclosures": [
                {
                    "disclosure_id": "demo",
                    "fund_id": "ETF",
                    "holding_date": "2024-03-01",
                    "available_at": "2024-03-01T08:00:00Z",
                    "instrument_id": "000001",
                    "asset_type": "security",
                    "currency": "CNY",
                    "weight": 1,
                    "source": "synthetic",
                    "evidence_id": "fixture",
                }
            ],
            "sessions": {
                str(d.date()): {
                    "available_at": str(d.date()) + "T07:00:00Z",
                    "companions": {"fund": {"nav": 100000, "weights": {"ETF": 0.2}}},
                }
                for d in dates
            },
        }
        (tmp_path / "layered_risk.json").write_text(json.dumps(context))
        bind_context(config, tmp_path)
    replay = _replay(panel, config, "layered", target_schedule={dates[0].date(): {"000001": 5000}})
    publish_review(replay, tmp_path, settings)
    return replay, json.loads((tmp_path / "layered-risk.json").read_text())


def test_realized_holdings_latch_after_price_drift(tmp_path):
    replay, report = replay_case(tmp_path, cap=0.501)
    assert report["fills"] == 1
    assert report["halted_since"] == "2024-03-06"
    assert report["sessions"] == 5
    assert report["realized_breaches"] == 3
    assert report["alerts"][0]["details"]["layer"] == "L3"
    assert replay.risk_checks[-1]["halt_reason"] == "exposure_breach"


def test_halted_bar_cannot_admit_order(tmp_path):
    _, report = replay_case(tmp_path, closed=True)
    assert report["blocked"] == 1 and report["orders"] == 0
    assert report["alerts"][0]["rule"] == "market.blocked"


def test_drift_reduces_and_recovers_without_repeated_lot_sales(tmp_path):
    replay, report = replay_case(tmp_path, cap=0.501, adaptive=True)
    assert [t["state"] for t in report["transitions"]] == ["reduce_only", "cooldown", "recovering"]
    assert replay.frames["fills"].side.tolist() == ["buy", "sell"]
    assert report["realized_breaches"] == 1
    assert report["halted_since"] is None


def test_joint_solver_leaves_room_for_etf(tmp_path):
    replay, report = replay_case(tmp_path, joint=True, adaptive=True)
    assert 0 < replay.frames["fills"].quantity_units.iloc[0] <= 4000
    assert report["blocked"] == 0
    assert report["adjustments"] > 0


def test_liquidation_horizon_constrains_lots(tmp_path):
    replay, report = replay_case(tmp_path, adaptive=True, liquidity=True)
    assert replay.frames["fills"].quantity_units.iloc[0] <= 2000
    assert report["adjustments"] >= 1
    assert report["exit_capacity"]["000001"]["days"] <= 2


def test_joint_lookthrough_blocks_overlap_before_submission(tmp_path):
    replay, report = replay_case(tmp_path, joint=True)
    assert report["orders"] == report["fills"] == 0
    assert report["blocked"] == 1
    alert = report["alerts"][0]["details"]
    assert alert["layer"] == "L4" and alert["actual"] == pytest.approx(0.35)
    assert report["allocation"] == "inverse_volatility"
    assert [
        c["layered"]["metrics"]["allocation"]["observations"] for c in replay.risk_checks[:4]
    ] == [0, 0, 1, 2]


def test_identity_at_close_rejects_future_sleeve():
    at = pd.Timestamp("2024-03-04T07:00:00Z")
    settings = {
        "mode": "joint",
        "context": {"sessions": {"2024-03-04": {"available_at": "2024-03-04T07:01:00Z"}}},
    }
    with pytest.raises(ValueError, match="unavailable"):
        session_context(settings, at.date(), at)
