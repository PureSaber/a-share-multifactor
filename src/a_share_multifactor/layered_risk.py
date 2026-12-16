"""Map the A-share replay's closing marks and held quantities to the shared risk engine."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
from quant_risk_monitor import check_layered_portfolio


def bind_context(config, data_dir: Path):
    """Freeze the optional companion account inputs in this run's config."""
    settings = config.layered_risk
    if settings and settings.get("mode") == "joint":
        path = data_dir / "layered_risk.json"
        settings["context"] = json.loads(path.read_text(encoding="utf-8"))
        return path
    return None


def session_context(settings, day, at):
    if settings["mode"] == "single":
        return {}
    if settings["mode"] != "joint":
        raise ValueError("layered_risk.mode must be off, single or joint")
    row = settings["context"]["sessions"][day.isoformat()]
    available = pd.Timestamp(row["available_at"])
    if pd.isna(available) or available.tzinfo is None or available > at:
        raise ValueError(f"Companion portfolio unavailable at close on {day}")
    return row


def _nav_shares(values):
    total = sum(values.values())
    if min(values.values()) <= 0:
        raise ValueError("positive sleeve NAV required")
    weights = {name: value / total for name, value in values.items()}
    weights[max(weights, key=weights.get)] += 1 - sum(weights.values())
    return weights


def review(strategy, event, nav, current, target, classifications, cost):
    settings = strategy.layered_risk
    at = pd.Timestamp(event.available_at)
    day = event.trading_day
    row = session_context(settings, day, at)
    context = settings.get("context", {}) if settings["mode"] == "joint" else {}
    strategies = {
        "ashare": {
            "current_weights": current,
            "target_weights": target,
            "estimated_cost_rate": cost,
            "limits": settings["limits"],
            "factor_bounds": settings.get("factor_bounds", {}),
        }
    }
    values = {"ashare": nav}
    for name, peer in row.get("companions", {}).items():
        if name == "ashare":
            raise ValueError("ashare is reserved for the replayed strategy")
        values[name] = Decimal(str(peer["nav"]))
        strategies[name] = {
            "current_weights": peer["weights"],
            "target_weights": peer["weights"],
            "limits": {},
            "factor_bounds": {},
            "estimated_cost_rate": 0,
        }
    trading = {}
    states = strategy.risk_gate.capture_state()["states"]
    for symbol in current.keys() | target.keys():
        status = getattr(states.get(symbol), "status", "open")
        active = strategy._liquid_dates.get(symbol) == day and status in {
            "open",
            "trading",
            "normal",
        }
        trading[symbol] = row.get("trading", {}).get(symbol, "both") if active else "halted"
    instruments = set(current) | set(target)
    for item in strategies.values():
        instruments.update(item["target_weights"])
    for disclosure in context.get("disclosures", []):
        instruments.add(disclosure["instrument_id"])
    policy = {
        "nav_weights": _nav_shares(values),
        "limits": settings["account_limits"],
        "max_stress_loss": settings["max_stress_loss"],
        "scenarios": {
            "market_fall": {s: -settings["market_drop"] for s in instruments or {"cash"}}
        },
        "budget_shares": context.get("budget_shares", {"ashare": 1}),
        "lookthrough": context.get("lookthrough"),
        "dynamic_budget": context.get("dynamic_budget"),
    }
    stamp = at.isoformat()
    observation = {"as_of": stamp, "nav": {k: str(v) for k, v in values.items()}}
    # Use only completed closing observations. A target on the same close is not a new return.
    history = [observation]
    if policy["dynamic_budget"]:
        for check in reversed(strategy._risk_checks):
            if check.get("stage") == "realized" and check["session"] < day.isoformat():
                history.append(check["layered"]["observation"])
                if len(history) > policy["dynamic_budget"]["window"]:
                    break
    snapshot = {
        "as_of": stamp,
        "effective_at": stamp,
        "available_at": stamp,
        "strategies": strategies,
        "trading": trading,
        "nav_history": history[::-1],
        "classifications": {**classifications, **row.get("classifications", {})},
        "exposures": row.get("exposures", {}),
        "disclosures": context.get("disclosures", []),
    }
    result = check_layered_portfolio(policy=policy, snapshot=snapshot)
    return {"observation": observation, **result.to_dict()}


def publish_review(replay, run_dir, settings):
    checks = [item for item in replay.risk_checks if "layered" in item]
    if not checks:
        return
    realized = [c for c in checks if c["stage"] == "realized"]
    proposals = [c for c in checks if c["stage"] == "target"]
    last = realized[-1]
    metrics = last["layered"]["metrics"]
    account = metrics["account"]
    weights = account.get("underlying_weights", account["projected_weights"])
    halt = next((c for c in replay.risk_checks if c.get("halt_reason")), None)
    report = {
        "mode": settings["mode"],
        "evidence_kind": settings.get("context", {}).get("evidence_kind", "simulation"),
        "halted_since": halt["session"] if halt else None,
        "market_drop": settings["market_drop"],
        "stress_limit": account["stress_limit"],
        "top_weights": dict(sorted(weights.items(), key=lambda pair: -pair[1])[:5]),
        "schema": "asm.layered-risk/v1",
        "sessions": len(realized),
        "targets": len(proposals),
        "blocked": sum(not c["target_admitted"] for c in proposals),
        "realized_breaches": sum(c["has_critical"] for c in realized),
        "orders": len(replay.frames["orders"]),
        "fills": len(replay.frames["fills"]),
        "as_of": last["session"],
        "nav": float(last["layered"]["observation"]["nav"]["ashare"]),
        "allocation": metrics["allocation"]["method"],
        "stress_budget": metrics["strategies"]["ashare"]["stress_budget"],
        "stress_return": metrics["account"]["scenario_returns"]["market_fall"],
        "funds": sorted(metrics.get("fund_constituents", {})),
        "alerts": [
            {
                "session": item["session"],
                "stage": item["stage"],
                "rule": a["rule_id"],
                "details": a.get("details", {}),
            }
            for item in checks
            for a in item["alerts"]
        ],
    }
    (run_dir / "layered-risk.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
