"""Paired QExec experiments on one frozen signal panel and an ex-ante calendar split."""

import json
from copy import deepcopy
from dataclasses import replace

import pandas as pd
from quant_risk_monitor.paired import paired_study


def variants(settings):
    yield "baseline", None
    isolated = dict(
        settings,
        limits={},
        account_limits={},
        shocks={},
        market_drop=0,
        factor_bounds={},
        liquidity=None,
        response="adaptive",
    )
    yield (
        "single_name",
        dict(isolated, limits={"max_single_weight": settings["limits"]["max_single_weight"]}),
    )
    yield (
        "industry",
        dict(isolated, limits={"max_industry_weight": settings["limits"]["max_industry_weight"]}),
    )
    yield "factor", dict(isolated, factor_bounds=settings["factor_bounds"])
    yield "liquidity", dict(isolated, liquidity=settings["liquidity"])
    for method in ("fixed", "inverse_volatility", "covariance"):
        policy = deepcopy(settings)
        context = policy["context"]
        if method == "fixed":
            context.pop("dynamic_budget", None)
        else:
            context.setdefault("dynamic_budget", {"window": 20, "volatility_floor": 0.001})[
                "method"
            ] = method
        yield method, policy
    for name, multiplier in [("tight", 0.8), ("loose", 1.2)]:
        yield name, dict(settings, max_stress_loss=min(1, settings["max_stress_loss"] * multiplier))


def daily_path(replay, config, benchmark):
    from a_share_multifactor.run_contract import replay_results

    nav = (
        replay_results(replay, config).cumulative_returns.iloc[:, 0] * config.costs.initial_capital
    )
    df = nav.to_frame("nav")
    df["benchmark"] = benchmark.reindex(nav.index)
    df.iloc[0, df.columns.get_loc("benchmark")] = 0.0

    def grouped(table, key, price=False):
        frame = replay.frames[table]
        if frame.empty:
            return 0.0

        def amounts(field):
            return frame[field + "_units"].astype(float) * 10.0 ** (
                -frame[field + "_scale"].astype(float)
            )

        value = amounts(key)
        if price:
            value *= amounts("price")
        days = (
            pd.to_datetime(frame.event_time, utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.tz_localize(None)
            .dt.normalize()
        )
        return value.groupby(days).sum().reindex(nav.index, fill_value=0.0)

    df["fees"] = grouped("costs", "amount")
    df["notional"] = grouped("fills", "quantity", True)
    df["submitted"] = grouped("orders", "quantity")
    # Attribute completed quantities to the submitted order's cohort, even across a split.
    df["filled"] = grouped("orders", "filled_quantity")
    return df


def run_study(run_dir, panel, config, main, catalog):
    from a_share_multifactor.run_contract import _canonical_frame_sha256, _replay, _target_schedule

    settings = config.layered_risk
    benchmark = pd.Series(settings["daily_benchmark"])
    benchmark.index = pd.to_datetime(benchmark.index)
    schedule = _target_schedule(panel, config, catalog_path=catalog)
    paths = {}
    metadata = {}
    for name, policy in [("selected", settings), *variants(settings)]:
        # Reuse identical policies, including the selected run, without resimulating them.
        if name != "selected" and settings == policy:
            paths[name] = paths["selected"]
            metadata[name] = dict(metadata["selected"], source="selected")
            continue
        other = replace(config, layered_risk=policy)
        replay = (
            main
            if name == "selected"
            else _replay(
                panel,
                other,
                run_dir.name + "-" + name,
                catalog_path=catalog,
                target_schedule=schedule,
            )
        )
        folder = run_dir / "risk-study" / name
        folder.mkdir(parents=True, exist_ok=True)
        path = daily_path(replay, other, benchmark)
        path.to_csv(folder / "daily.csv")
        paths[name] = path
        for key in ("orders", "fills", "costs", "portfolio_snapshots"):
            replay.frames[key].to_parquet(folder / (key + ".parquet"), index=False)
        checks = replay.risk_checks
        timeline = []
        for c in checks:
            if c.get("stage") != "realized":
                continue
            m = c["layered"]["metrics"]
            timeline.append(
                {
                    "date": c["session"],
                    "breach": c["has_critical"],
                    "state": c.get("control", {}).get("state", "review"),
                    "budget": m["strategies"]["ashare"]["stress_budget"],
                    "account_nav": sum(
                        float(v) for v in c["layered"]["observation"]["nav"].values()
                    ),
                    "sleeve_loss": max(
                        0, -min(m["strategies"]["ashare"]["account_scenario_contribution"].values())
                    ),
                    "allocation": m["allocation"]["method"],
                    "worst_loss": max(0, -min(m["account"]["scenario_returns"].values())),
                }
            )
        metadata[name] = {
            "source": name,
            "timeline": timeline,
            "fills": len(replay.frames["fills"]),
            "blocked": sum(
                c.get("target_admitted") is False for c in checks if c.get("stage") == "target"
            ),
            "breaches": sum(c["breach"] for c in timeline),
            "infeasible": sum("failure" in c.get("projection", {}) for c in checks),
            "stress_limit": policy["max_stress_loss"] if policy else None,
        }
    index = paths["baseline"].index
    cutoff = settings.get("holdout_start") or index[int(len(index) * 0.7)]
    study = paired_study(
        paths, initial_nav=config.costs.initial_capital, holdout_start=pd.Timestamp(cutoff)
    )
    for key, item in study["cases"].items():
        item.update(metadata[key])
    study.update(
        schema="asm.risk-study/v1",
        panel_sha256=_canonical_frame_sha256(panel),
        sessions=len(index),
        initial_nav=config.costs.initial_capital,
        evidence_kind=settings["context"].get("evidence_kind", "simulation"),
    )
    (run_dir / "risk-study.json").write_text(json.dumps(study, allow_nan=False), encoding="utf-8")
