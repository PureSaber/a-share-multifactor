"""Translate close-time risk limits into the existing quant-portfolio target solver."""

import numpy as np
import pandas as pd
from quant_portfolio.optimization import OptimizationConstraints
from quant_portfolio.solver import OptimizationError, constraint_residuals, solve_portfolio
from quant_risk_monitor import advance_risk


def liquidity_history(panel, settings):
    if not settings or not settings.get("liquidity"):
        return {}
    bars = panel.sort_values(["symbol", "date"])
    amount = bars.close.astype(float) * bars.volume.astype(float)
    adv = amount.groupby(bars.symbol).transform(
        lambda x: x.rolling(settings.get("adv_window", 20), min_periods=1).mean()
    )
    return dict(
        zip(zip(pd.to_datetime(bars.date).dt.date, bars.symbol, strict=True), adv, strict=True)
    )


def shocks(settings, row, instruments):
    scenarios = {"market_fall": {s: -settings["market_drop"] for s in instruments or {"cash"}}}
    for name, spec in settings.get("shocks", {}).items():

        def shock(symbol, spec=spec):
            value = spec.get("market", 0)
            industry = row.get("classifications", {}).get(symbol)
            value += spec.get("industries", {}).get(industry, 0)
            for factor, change in spec.get("factors", {}).items():
                value += row["exposures"][symbol][factor] * change
            return max(-1.0, value + spec.get("symbols", {}).get(symbol, 0))

        scenarios[name] = {s: shock(s) for s in instruments} or {"cash": 0}
    return scenarios


def trading_mode(strategy, states, day, row, symbol):
    status = getattr(states.get(symbol), "status", "open")
    if strategy._liquid_dates.get(symbol) != day or status not in {"open", "trading", "normal"}:
        return "halted"
    return row.get("trading", {}).get(symbol, "both")


def on_close(strategy, nav, compliant):
    settings = strategy.layered_risk
    if not settings or settings.get("response") != "adaptive":
        return compliant
    check = strategy._risk_checks[-1]
    if "layered" not in check:
        return compliant
    result = check["layered"]
    metrics = result["metrics"]
    sleeve = metrics["strategies"]["ashare"]
    worst = max(0, -min(sleeve["account_scenario_contribution"].values()))
    usage = worst / max(sleeve["stress_budget"], 1e-12)
    previous = next(
        (r["control"] for r in reversed(strategy._risk_checks[:-1]) if "control" in r), None
    )
    total = sum(float(v) for v in result["observation"]["nav"].values())
    peak = max(total, previous["account_peak"] if previous else total)
    check["control"] = advance_risk(
        previous,
        session=check["session"],
        breach=result["has_critical"],
        drawdown=max(1 - nav / strategy._peak_nav, 1 - total / peak),
        utilization=usage,
        **settings.get("recovery", {}),
    )
    check["control"].update(account_peak=peak, account_drawdown=1 - total / peak)
    # Only the new review can be remediated here. Existing hard stops retain priority.
    return not any(
        a["severity"] == "critical" for a in check["alerts"] if a not in result["alerts"]
    )


def adjust_target(strategy, event, current, target, nav, scheduled):
    from a_share_multifactor.layered_risk import session_context
    from a_share_multifactor.run_contract import _decimal

    if not strategy.layered_risk or strategy.layered_risk.get("response") != "adaptive":
        return target, scheduled
    check = strategy._risk_checks[-1]
    control = check["control"]
    if control["state"] == "paused":
        strategy._deferred_targets = {}
        strategy._target_active = False
        return {}, False
    if control["state"] == "reduce_only":
        target = current.copy()
        scheduled = True
    if not scheduled and not target:
        return target, scheduled
    names = sorted(s for s in set(current) | set(target) if current.get(s) or target.get(s))
    if not names:
        return target, scheduled
    settings = strategy.layered_risk
    row = session_context(settings, event.trading_day, pd.Timestamp(event.available_at))
    metrics = check["layered"]["metrics"]
    account = metrics["account"]
    own = metrics["strategies"]["ashare"]
    share = own["nav_weight"]
    # The traded sleeve contains direct equities. ETF overlap in other sleeves is fixed.
    total = account.get("underlying_weights", account["projected_weights"])
    peer = {s: w - own["account_weights"].get(s, 0) for s, w in total.items()}
    price = np.array([float(_decimal(strategy._closing_prices[s])) for s in names])
    unit = price / float(nav)
    before = unit * np.array([current.get(s, 0) for s in names])
    desired = unit * np.array([target.get(s, 0) for s in names])
    desired = (
        np.minimum(desired, before) + np.maximum(desired - before, 0) * control["buy_fraction"]
    )
    policy = settings["limits"]
    combined = settings["account_limits"]
    upper = np.minimum(desired, policy.get("max_single_weight", 1))
    lower = np.zeros(len(names))
    modes = strategy.risk_gate.capture_state()["states"]
    for i, s in enumerate(names):
        upper[i] = min(
            upper[i], max(0, (combined.get("max_single_weight", 1) - peer.get(s, 0)) / share)
        )
        mode = trading_mode(strategy, modes, event.trading_day, row, s)
        if settings.get("liquidity"):
            limits = settings["liquidity"]
            daily = (
                strategy.adv.get((event.trading_day, s), 0) * limits["participation"] / float(nav)
            )
            upper[i] = min(upper[i], max(0, daily * limits["max_days"] - peer.get(s, 0) / share))
        if mode not in ("buy", "both"):
            upper[i] = min(upper[i], before[i])
        if mode not in ("sell", "both"):
            lower[i] = upper[i] = before[i]
    axes = {}
    bounds = {}

    def add_axis(name, vector, low, high):
        axes[name] = [*vector, 0.0]
        bounds[name] = (low, high)

    for factor, (low, high) in settings.get("factor_bounds", {}).items():
        add_axis("factor:" + factor, [row["exposures"][s][factor] for s in names], low, high)
    if "max_industry_weight" in policy or "max_industry_weight" in combined:
        groups = row["classifications"]
        for g in sorted({groups[s] for s in names}):
            other = sum(w for s, w in peer.items() if groups.get(s) == g)
            cap = min(
                policy.get("max_industry_weight", 1),
                (combined.get("max_industry_weight", 1) - other) / share,
            )
            add_axis("industry:" + g, [float(groups[s] == g) for s in names], 0, max(0, cap))
    for label, scenario in shocks(settings, row, set(names)).items():
        peer_pnl = account["scenario_returns"][label] - own["account_scenario_contribution"][label]
        allowed = min(own["stress_budget"], account["stress_limit"] + peer_pnl) / share
        add_axis(
            "stress:" + label,
            [scenario[s] for s in names],
            -max(0, allowed),
            max(1, max(scenario.values())),
        )
    # Cash is an explicit residual. No projection can increase an individual signal.
    check["projection"] = {"requested": {s: q for s, q in target.items() if q}}
    constraints = OptimizationConstraints(max_turnover=2)
    initial = np.r_[before, 1 - min(1, before.sum())]
    inputs = {
        "assets": [*names, "CASH"],
        "lower": np.r_[
            lower, max(policy.get("min_cash_weight", 0), 1 - policy.get("max_gross_weight", 1))
        ],
        "upper": np.r_[upper, 1.0],
        "factor_exposures": np.array(list(axes.values())).T,
        "factor_bounds": bounds,
    }
    # Exact feasible targets avoid solver tolerances causing a repeated one-lot sale.
    weights = np.r_[desired, max(0, 1 - desired.sum())]
    residuals = constraint_residuals(weights, initial, constraints, **inputs)
    try:
        if max(residuals.values()) > 1e-10:
            weights = solve_portfolio(
                np.zeros(len(names) + 1),
                None,
                initial,
                constraints,
                kind="target",
                target=weights,
                **inputs,
            ).weights
    except OptimizationError as exc:
        check["projection"]["failure"] = exc.status
        strategy._deferred_targets = {}
        strategy._target_active = False
        return {}, False
    lots = strategy.catalog.set_index("symbol")["lot_size"]
    result = {}
    for i, s in enumerate(names):
        lot = int(lots[s])
        # Snap solver dust to the nearest bounds before rounding buys down to board lots.
        weight = weights[i]
        if abs(weight - upper[i]) < 1e-6:
            weight = upper[i]
        quantity = int((weight / unit[i] + 1e-6) // lot) * lot
        if lower[i] > 0 or abs(weight - before[i]) < 1e-6:
            quantity = current.get(s, 0)
        if quantity > 0:
            result[s] = quantity
    check["projection"]["adjusted"] = result.copy()
    return result, scheduled
