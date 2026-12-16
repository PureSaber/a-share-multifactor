"""One configured QExec replay for account facts and user-facing result views."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import subprocess
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from quant_data_kit import (
    AssetClass,
    BarEvent,
    CorporateActionEvent,
    FixedPoint,
    InstrumentSpec,
    StatusEvent,
    SymbolMapping,
)
from quant_data_kit.exceptions import ValidationError as DataValidationError
from quant_execution import (
    DeterministicBroker,
    DeterministicRunEngine,
    ExactAccountLedger,
    OrderIntent,
    OrderType,
    Side,
    StrategyContext,
    TimeInForce,
)
from quant_lab import load_and_validate_standard_run, write_standard_run_v2
from quant_lab.contracts import RunManifest
from quant_risk_monitor import DecisionPortfolioLimits, check_decision_portfolio

from a_share_multifactor.calendar import rebalance_dates
from a_share_multifactor.config import AppConfig
from a_share_multifactor.execution_models import (
    ConfiguredAShareRiskGate,
    ConfiguredBarMatchingModel,
)
from a_share_multifactor.performance import return_statistics
from a_share_multifactor.quantile_backtest import BacktestResult, _assign_quantiles
from a_share_multifactor.risk_response import adjust_target, liquidity_history, on_close

_CATALOG_PATH = Path(__file__).resolve().parent / "data" / "a_share_instrument_catalog_v1.csv"
_STRATEGY_ID = "a-share-multifactor-qexec"
_ACCOUNT_ID = "a-share-multifactor-account"
_MONEY_SCALE = 8
_DEPENDENCIES = {
    "quant-data-kit": "v0.8.1",
    "quant-execution": "v0.5.1",
    "quant-lab": "v0.3.1",
    "quant-factors": "v0.3.0",
    "quant-portfolio": "v0.4.2",
    "quant-risk-monitor": "v0.4.0",
}
_V2_COLUMNS = {
    "returns": [
        "event_time",
        "strategy_id",
        "gross_return",
        "net_return",
        "nav_units",
        "nav_scale",
        "base_currency",
    ],
    "positions": [
        "event_time",
        "account_id",
        "strategy_id",
        "instrument_id",
        "quantity_units",
        "quantity_scale",
        "mark_price_units",
        "mark_price_scale",
        "market_value_units",
        "market_value_scale",
        "currency",
        "fx_rate_units",
        "fx_rate_scale",
        "fx_snapshot_id",
        "base_market_value_units",
        "base_market_value_scale",
    ],
    "portfolio_snapshots": [
        "event_time",
        "account_id",
        "base_currency",
        "nav_units",
        "nav_scale",
        "cash_value_units",
        "cash_value_scale",
        "market_value_units",
        "market_value_scale",
        "unrealized_pnl_units",
        "unrealized_pnl_scale",
        "realized_pnl_units",
        "realized_pnl_scale",
        "margin_used_units",
        "margin_used_scale",
    ],
    "exposures": [
        "event_time",
        "account_id",
        "strategy_id",
        "exposure_type",
        "name",
        "value",
        "unit",
    ],
    "orders": [
        "event_time",
        "order_id",
        "idempotency_key",
        "account_id",
        "strategy_id",
        "instrument_id",
        "side",
        "quantity_units",
        "quantity_scale",
        "order_type",
        "limit_price_units",
        "limit_price_scale",
        "stop_price_units",
        "stop_price_scale",
        "time_in_force",
        "reduce_only",
        "status",
        "filled_quantity_units",
        "filled_quantity_scale",
        "version",
    ],
    "order_events": [
        "event_time",
        "event_id",
        "order_id",
        "event_sequence",
        "from_status",
        "to_status",
        "fill_quantity_units",
        "fill_quantity_scale",
        "reason",
    ],
    "fills": [
        "event_time",
        "fill_id",
        "order_id",
        "account_id",
        "strategy_id",
        "instrument_id",
        "side",
        "quantity_units",
        "quantity_scale",
        "price_units",
        "price_scale",
        "currency",
        "liquidity_role",
        "venue_trade_id",
    ],
    "costs": [
        "event_time",
        "cost_id",
        "account_id",
        "strategy_id",
        "instrument_id",
        "fill_id",
        "cost_type",
        "amount_units",
        "amount_scale",
        "currency",
    ],
    "cash_ledger": [
        "event_time",
        "transaction_id",
        "idempotency_key",
        "event_type",
        "reference_id",
        "posting_index",
        "ledger_account",
        "account_id",
        "currency",
        "amount_units",
        "amount_scale",
        "instrument_id",
        "quantity_delta_units",
        "quantity_delta_scale",
    ],
    "margin": [
        "event_time",
        "account_id",
        "instrument_id",
        "initial_margin_units",
        "maintenance_margin_units",
        "margin_scale",
        "currency",
    ],
}


def _code_version(repo_root: Path) -> str:
    """Return the base revision; executed source bytes are recorded separately."""
    if not (repo_root / ".git").exists():
        distribution = importlib.metadata.distribution("a-share-multifactor")
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
        revision = direct.get("vcs_info", {}).get("commit_id", "")
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise RuntimeError("installed strategy requires immutable VCS provenance")
        return revision
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()


def _source_identity() -> dict[str, dict[str, str]]:
    """Fingerprint installed Python sources, including local and untracked edits."""
    identity = {}
    for name in ("a-share-multifactor", *_DEPENDENCIES):
        package = importlib.import_module(name.replace("-", "_"))
        root = Path(package.__file__).resolve().parent
        identity[name] = {
            path.relative_to(root).as_posix(): _file_sha256(path)
            for path in sorted(root.rglob("*.py"))
        }
    return identity


def _installed_internal_dependencies() -> dict[str, str]:
    revisions = {}
    for name in _DEPENDENCIES:
        package = importlib.import_module(name.replace("-", "_"))
        root = Path(package.__file__).resolve().parents[2]
        if (root / ".git").exists():
            revisions[name] = _code_version(root)
        else:
            distribution = importlib.metadata.distribution(name)
            direct = json.loads(distribution.read_text("direct_url.json") or "{}")
            revisions[name] = (
                direct.get("vcs_info", {}).get("commit_id") or f"v{distribution.version}"
            )
    return revisions


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_value(value: Any) -> Any:
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        stamp = pd.Timestamp(value)
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        return {"type": "datetime", "value": stamp.isoformat()}
    if isinstance(value, date):
        return {"type": "date", "value": value.isoformat()}
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return {"type": "integer", "value": str(int(value))}
    if isinstance(value, (np.floating, float)):
        return {"type": "float", "value": float(value).hex()}
    if isinstance(value, Decimal):
        return {"type": "decimal", "value": str(value)}
    if isinstance(value, dict):
        return {str(key): _canonical_value(item) for key, item in sorted(value.items(), key=str)}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    return {"type": "string", "value": str(value)}


def _canonical_frame_sha256(frame: pd.DataFrame) -> str:
    """Hash frame values independently of row, column, index, and dtype ordering."""
    columns = sorted(str(column) for column in frame.columns)
    if len(columns) != len(set(columns)):
        raise ValueError("canonical frame hashing requires unique column names")
    canonical_rows = []
    for row in frame.rename(columns=str)[columns].itertuples(index=False, name=None):
        record = {column: _canonical_value(value) for column, value in zip(columns, row)}
        canonical_rows.append(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
    payload = "[" + ",".join(sorted(canonical_rows)) + "]"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _utc(value: object) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _fixed(value: object, scale: int) -> FixedPoint:
    amount = Decimal(str(value)).quantize(Decimal(1).scaleb(-scale), rounding=ROUND_HALF_UP)
    return FixedPoint(int(amount.scaleb(scale)), scale)


def _decimal(value: FixedPoint) -> Decimal:
    return Decimal(value.units).scaleb(-value.scale)


def load_fixture_catalog(path: Path = _CATALOG_PATH) -> pd.DataFrame:
    """Load the explicit, versioned fixture catalog; never infer by symbol pattern."""
    catalog = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {
        "symbol",
        "asset_class",
        "product_type",
        "venue",
        "price_scale",
        "price_tick",
        "quantity_step",
        "lot_size",
        "commission_rate",
        "stamp_duty_rate",
        "effective_from",
        "effective_to",
        "available_at",
    }
    missing = required - set(catalog.columns)
    if missing:
        raise ValueError(f"fixture catalog is missing columns: {sorted(missing)}")
    if catalog["symbol"].duplicated().any():
        raise ValueError("fixture catalog contains duplicate symbols")
    return catalog


def _daily_bar_window(value: object, sequence: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    day = pd.Timestamp(value).date()
    start = _utc(day) + pd.Timedelta(hours=1, minutes=30)
    end = _utc(day) + pd.Timedelta(hours=7, microseconds=sequence)
    return start, end


def build_instrument_master(
    panel: pd.DataFrame,
    *,
    catalog_path: Path = _CATALOG_PATH,
    symbols: list[str] | None = None,
) -> tuple[dict[str, InstrumentSpec], tuple[SymbolMapping, ...]]:
    """Build PIT InstrumentSpec and SymbolMapping objects from the catalog."""
    catalog = load_fixture_catalog(catalog_path).set_index("symbol")
    symbols = sorted(panel["symbol"].astype(str).unique()) if symbols is None else sorted(symbols)
    missing = sorted(set(symbols) - set(catalog.index))
    if missing:
        raise ValueError(
            f"certified replay requires explicit fixture catalog entries; missing={missing}"
        )
    specs: dict[str, InstrumentSpec] = {}
    mappings: list[SymbolMapping] = []
    ordered = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    for symbol in symbols:
        row = catalog.loc[symbol]
        effective_from = _utc(row["effective_from"]).to_pydatetime()
        effective_to = _utc(row["effective_to"]).to_pydatetime()
        windows = [
            _daily_bar_window(value, int(index))
            for index, value in ordered.loc[
                ordered["symbol"].astype(str).eq(symbol), "date"
            ].items()
        ]
        if windows and (
            min(start for start, _ in windows) < effective_from
            or max(end for _, end in windows) >= effective_to
        ):
            raise ValueError(f"panel dates for {symbol} fall outside fixture validity window")
        price_scale = int(row["price_scale"])
        specs[symbol] = InstrumentSpec(
            instrument_id=symbol,
            asset_class=AssetClass(row["asset_class"]),
            product_type=row["product_type"],
            venue=row["venue"],
            native_symbol=symbol,
            settlement_currency="CNY",
            price_tick=_fixed(row["price_tick"], price_scale),
            quantity_step=_fixed(row["quantity_step"], 0),
            contract_multiplier=_fixed("1", 0),
            calendar_id="CN-A-SHARE",
            effective_from=effective_from,
            effective_to=effective_to,
            available_at=_utc(row["available_at"]).to_pydatetime(),
            base_currency="CNY",
            quote_currency="CNY",
            metadata={
                "lot_size": row["lot_size"],
                "commission_rate": row["commission_rate"],
                "stamp_duty_rate": row["stamp_duty_rate"],
                "fee_fields_scope": row.get("fee_fields_scope", "catalog-declared"),
                "catalog_scope": (
                    "fixture-certified-not-listing-history"
                    if catalog_path == _CATALOG_PATH
                    else "declared-watchlist-rules-not-listing-history"
                ),
            },
        )
        mappings.append(
            SymbolMapping(
                source="fixture-certified"
                if catalog_path == _CATALOG_PATH
                else "declared-watchlist",
                provider_symbol=symbol,
                instrument_id=symbol,
                effective_from=effective_from,
                effective_to=effective_to,
                available_at=_utc(row["available_at"]).to_pydatetime(),
            )
        )
    return specs, tuple(mappings)


def _build_events(panel: pd.DataFrame, specs: dict[str, InstrumentSpec]) -> tuple[BarEvent, ...]:
    ordered = panel.sort_values(["date", "symbol"]).reset_index(drop=True)
    if ordered.duplicated(["date", "symbol"]).any():
        raise ValueError("certified replay requires one bar per symbol and trading day")
    events: list[BarEvent] = []
    for index, row in ordered.iterrows():
        symbol = str(row["symbol"])
        scale = specs[symbol].price_tick.scale
        day = pd.Timestamp(row["date"]).date()
        timestamp, bar_end = _daily_bar_window(row["date"], int(index))
        volume = max(0, int(Decimal(str(row.get("volume", 0))).to_integral_value()))
        events.append(
            BarEvent(
                event_id=f"daily-bar:{day.isoformat()}:{symbol}",
                instrument_id=symbol,
                event_time=bar_end.to_pydatetime(),
                received_at=bar_end.to_pydatetime(),
                available_at=bar_end.to_pydatetime(),
                source=str(row.get("source", "fixture-certified")),
                trading_day=day,
                session_id=f"CN-A-SHARE:{day.isoformat()}",
                sequence=index,
                bar_start=timestamp.to_pydatetime(),
                bar_end=bar_end.to_pydatetime(),
                open_price=_fixed(row["open"], scale),
                high_price=_fixed(row["high"], scale),
                low_price=_fixed(row["low"], scale),
                close_price=_fixed(row["close"], scale),
                volume=FixedPoint(volume, 0),
                is_complete=True,
            )
        )
    return tuple(events)


def _target_schedule(
    panel: pd.DataFrame, config: AppConfig, *, catalog_path: Path = _CATALOG_PATH
) -> dict[date, dict[str, int]]:
    catalog = load_fixture_catalog(catalog_path).set_index("symbol")
    schedule: dict[date, dict[str, int]] = {}
    for rebalance_date in rebalance_dates(panel["date"], config.rebalance_freq):
        day = panel[pd.to_datetime(panel["date"]) == pd.Timestamp(rebalance_date)].copy()
        if day.empty:
            continue
        day["composite_score"] = pd.to_numeric(day["composite_score"], errors="coerce")
        day["quantile"] = _assign_quantiles(day["composite_score"], config.quantiles)
        selected = day[day["quantile"] == float(config.quantiles)]
        selected = selected.dropna(subset=["close", "composite_score"])
        if config.costs.max_holdings > 0:
            selected = selected.nlargest(config.costs.max_holdings, "composite_score")
        allocation = (
            Decimal(str(config.costs.initial_capital))
            * min(
                Decimal(str(1 - config.costs.cash_buffer)) / len(selected),
                Decimal(str(config.costs.max_position_weight)),
            )
            if len(selected)
            else Decimal(0)
        )
        target: dict[str, int] = {}
        for _, row in selected.sort_values("symbol").iterrows():
            symbol = str(row["symbol"])
            lot = int(catalog.loc[symbol, "lot_size"])
            budget = max(Decimal(0), allocation - Decimal(str(config.costs.min_commission)))
            unit_cost = Decimal(str(row["close"])) * Decimal(
                str((1 + config.costs.slippage) * (1 + config.costs.commission))
            )
            shares = int((budget / unit_cost) // lot) * lot
            if shares > 0:
                target[symbol] = shares
        if target:
            schedule[pd.Timestamp(rebalance_date).date()] = target
    return schedule


class _TargetWeightStrategy:
    """Emit only QExec OrderIntent objects; it never mutates positions."""

    sends_live_orders = False

    def __init__(
        self,
        schedule: dict[date, dict[str, int]],
        ledger=None,
        trigger_symbols=None,
        risk_limits=None,
        blocked_dates=None,
        initial_capital=0,
        allocation_schedule=None,
        catalog=None,
        costs=None,
        broker=None,
        execution_policy=None,
        risk_schedule=None,
        risk_gate=None,
        layered_risk=None,
    ) -> None:
        self.schedule = schedule
        self.ledger = ledger
        self.trigger_symbols = trigger_symbols or {}
        self.risk_limits = risk_limits or {}
        self.blocked_dates = blocked_dates or set()
        self.initial_capital = initial_capital
        self.allocation_schedule = allocation_schedule
        self.catalog = catalog
        self.costs = costs
        self.broker = broker
        self.execution_policy = execution_policy
        self.risk_schedule = risk_schedule or {}
        self.risk_gate = risk_gate
        self.layered_risk = layered_risk
        self.reset()

    def reset(self) -> None:
        self._deferred_targets = {}
        self._target_active = False
        self._peak_nav = float(self.initial_capital)
        self._closing_prices = {}
        self._closing_dates = {}
        self._liquid_dates = {}
        self._risk_halted = False
        self._risk_halt_reason = None
        self._risk_checks = []
        self._allocation_decisions = []
        self._retry_diagnostics = []
        self._attempts = {}
        self._target_revision = 0

    def capture_state(self):
        return {
            "deferred_targets": self._deferred_targets.copy(),
            "target_active": self._target_active,
            "peak_nav": self._peak_nav,
            "closing_prices": self._closing_prices.copy(),
            "closing_dates": self._closing_dates.copy(),
            "liquid_dates": self._liquid_dates.copy(),
            "risk_halted": self._risk_halted,
            "risk_halt_reason": self._risk_halt_reason,
            "risk_checks": list(self._risk_checks),
            "allocation_decisions": list(self._allocation_decisions),
            "retry_diagnostics": list(self._retry_diagnostics),
            "attempts": self._attempts.copy(),
            "target_revision": self._target_revision,
        }

    def restore_state(self, state):
        self._deferred_targets = state["deferred_targets"].copy()
        self._target_active = state["target_active"]
        self._peak_nav = state["peak_nav"]
        self._closing_prices = state["closing_prices"].copy()
        self._closing_dates = state.get("closing_dates", {}).copy()
        self._liquid_dates = state.get("liquid_dates", {}).copy()
        self._risk_halted = state["risk_halted"]
        self._risk_halt_reason = state["risk_halt_reason"]
        self._risk_checks = list(state["risk_checks"])
        self._allocation_decisions = list(state["allocation_decisions"])
        self._retry_diagnostics = list(state["retry_diagnostics"])
        self._attempts = state["attempts"].copy()
        self._target_revision = state["target_revision"]

    @property
    def risk_checks(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._risk_checks)

    @property
    def allocation_decisions(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._allocation_decisions)

    @property
    def retry_diagnostics(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._retry_diagnostics)

    def _allocation_target(self, day: date, snapshot, nav: Decimal) -> dict[str, int]:
        from quant_portfolio import (
            AllocationInputError,
            research_allocation_weights,
            validate_research_allocation,
        )

        plan = self.allocation_schedule[day]
        if "initial_max_turnover" in plan:
            initial = plan["initial_max_turnover"]
            if (
                isinstance(initial, bool)
                or not isinstance(initial, (int, float))
                or not 0 <= initial <= 2
            ):
                raise ValueError("initial_max_turnover must be between zero and two")
            previously_allocated = any(
                decision.get("targets") for decision in self._allocation_decisions
            )
            if not previously_allocated and not any(q.units for q in snapshot.positions.values()):
                plan = {**plan, "allocation": {**plan["allocation"], "max_turnover": initial}}
        scores = plan["scores"]
        settings = validate_research_allocation(plan["allocation"])
        diagnostics = {}
        held = {
            str(symbol): _decimal(quantity)
            for symbol, quantity in snapshot.positions.items()
            if _decimal(quantity) != 0
        }
        missing_current_marks = sorted(set(held) - set(self._closing_prices))
        if missing_current_marks:
            raise AllocationInputError(
                "Current-NAV allocation is missing a close for held positions: "
                f"{missing_current_marks}",
                reason="missing_held_mark",
                assets=missing_current_marks,
            )
        current_weights = pd.Series(
            {
                symbol: float(quantity * _decimal(self._closing_prices[symbol]) / nav)
                for symbol, quantity in held.items()
            },
            dtype=float,
        )
        if scores.empty or plan["invested_limit"] <= 0:
            if float(current_weights.abs().sum()) > float(settings["max_turnover"]) + 1e-10:
                from quant_portfolio import OptimizationError

                raise OptimizationError(
                    "infeasible",
                    "allocation.max_turnover is infeasible for liquidation",
                    {
                        "stage": "continuous",
                        "required_turnover": float(current_weights.abs().sum()),
                    },
                )
            weights = pd.Series(dtype=float)
            target = {}
        elif settings.get("protocol_version") == 2 or plan.get("risk_snapshot") is not None:
            from a_share_multifactor.allocation_execution import executable_allocation

            weights, target, diagnostics = executable_allocation(self, plan, snapshot, nav)
        else:
            weights = research_allocation_weights(
                scores,
                plan["trailing_returns"],
                current_weights,
                plan["linear_costs"],
                invested_limit=plan["invested_limit"],
                max_weight=plan["max_weight"],
                config=settings,
                **{
                    key: plan[key]
                    for key in ("factor_exposures", "factor_bounds", "covariance_override")
                    if key in plan
                },
            )
            target = {}
            catalog = self.catalog.set_index("symbol")
            for symbol, weight in weights.sort_index().items():
                if symbol not in self._closing_prices:
                    raise ValueError(f"Current-NAV allocation is missing a close for {symbol}")
                lot = int(catalog.loc[symbol, "lot_size"])
                budget = max(
                    Decimal(0),
                    nav * Decimal(str(weight)) - Decimal(str(self.costs.min_commission)),
                )
                unit_cost = _decimal(self._closing_prices[symbol]) * Decimal(
                    str((1 + self.costs.slippage) * (1 + self.costs.commission))
                )
                shares = int((budget / unit_cost) // lot) * lot
                if shares > 0:
                    target[str(symbol)] = shares
        self._allocation_decisions.append(
            {
                "session": day.isoformat(),
                "nav": float(nav),
                "mode": plan["allocation"]["mode"],
                "weights": {str(key): float(value) for key, value in weights.items()},
                "current_weights": current_weights.to_dict(),
                "targets": target.copy(),
                "published": True,
                "diagnostics": diagnostics or weights.attrs.get("allocation_diagnostics", {}),
            }
        )
        return target

    def _portfolio_check(self, *, target, current, nav: Decimal, event, stage="target") -> bool:
        symbols = set(target) | set(current)
        missing_marks = sorted(symbol for symbol in symbols if symbol not in self._closing_prices)
        if missing_marks:
            payload = {
                "alerts": [
                    {
                        "rule_id": "portfolio.missing_mark",
                        "severity": "critical",
                        "message": "a current close is required for every portfolio position",
                        "details": {"symbols": missing_marks},
                    }
                ],
                "count": 1,
                "has_critical": True,
                "metrics": {},
            }
        else:
            target_weights = {
                symbol: Decimal(quantity) * _decimal(self._closing_prices[symbol]) / nav
                for symbol, quantity in target.items()
                if quantity != 0
            }
            current_weights = {
                symbol: Decimal(quantity) * _decimal(self._closing_prices[symbol]) / nav
                for symbol, quantity in current.items()
                if quantity > 0
            }
            turnover = sum(
                abs(
                    target_weights.get(symbol, Decimal(0)) - current_weights.get(symbol, Decimal(0))
                )
                for symbol in set(target_weights) | set(current_weights)
            )
            cost_per_turnover = self.risk_limits.get("estimated_cost_rate_per_turnover")
            classifications = self.risk_schedule.get(event.trading_day, {}).get(
                "classifications", self.risk_limits.get("classifications", {})
            )
            cost = None if cost_per_turnover is None else turnover * Decimal(str(cost_per_turnover))
            result = check_decision_portfolio(
                target_weights=target_weights,
                current_weights=current_weights,
                classifications=classifications,
                limits=DecisionPortfolioLimits.from_mapping(
                    {
                        key: value
                        for key, value in self.risk_limits.items()
                        if key
                        not in {
                            "max_drawdown",
                            "drawdown_action",
                            "exposure_breach_action",
                            "estimated_cost_rate_per_turnover",
                            "classifications",
                            "industry_field",
                        }
                    }
                ),
                estimated_cost_rate=cost,
            )
            payload = result.to_dict()
            if self.layered_risk:
                from a_share_multifactor.layered_risk import review

                layered = review(
                    self, event, nav, current_weights, target_weights, classifications, cost
                )
                payload["layered"] = layered
                payload["alerts"].extend(layered["alerts"])
                payload["count"] = len(payload["alerts"])
                payload["has_critical"] |= layered["has_critical"]
            payload["cost_forecast"] = {
                "nav": str(nav),
                "turnover": str(turnover),
                "estimated_cost_amount": (
                    None
                    if cost_per_turnover is None
                    else str(nav * turnover * Decimal(str(cost_per_turnover)))
                ),
                "rate_per_turnover": cost_per_turnover,
                "basis": "configured comprehensive turnover-cost budget, not fees-only",
            }
            if self.risk_schedule:
                from a_share_multifactor.research_risk import check_model_target

                item = self.risk_schedule[event.trading_day]
                cash_policy_reason = None
                if not target_weights:
                    cash_policy_reason = (
                        "full_cash_exit"
                        if stage == "target" and current_weights
                        else "full_cash_state"
                    )
                report, alerts = check_model_target(
                    item,
                    target_weights,
                    cash_policy_reason=cash_policy_reason,
                )
                payload["factor_risk"] = report
                payload["alerts"].extend(alerts)
                payload["count"] = len(payload["alerts"])
                payload["has_critical"] = any(
                    alert.get("severity") == "critical" for alert in payload["alerts"]
                )
        self._risk_checks.append(
            {
                "session": event.trading_day.isoformat(),
                "checked_at": pd.Timestamp(event.available_at).isoformat(),
                "stage": stage,
                # Preserve the executable target after the portfolio gate. A
                # rejected proposal is not an order or a zero-position target.
                **(
                    {
                        "execution_target": dict(current if payload["has_critical"] else target),
                        "target_admitted": not payload["has_critical"],
                    }
                    if stage == "target"
                    else {}
                ),
                **payload,
            }
        )
        return not payload["has_critical"]

    def on_event(self, context: StrategyContext, event: BarEvent) -> tuple[OrderIntent, ...]:
        if self.ledger is None:
            return ()
        if isinstance(event, CorporateActionEvent) and (
            event.ratio is not None or event.share_entitlement is not None
        ):
            # Pre-event share targets cannot survive a change in the share unit.
            if self.broker is not None:
                for order in tuple(self.broker.open_orders):
                    if order.intent.instrument_id == event.instrument_id:
                        self.broker.cancel(
                            order.order_id,
                            idempotency_key=f"unit-event:{event.event_id}:{order.order_id}",
                            created_at=event.available_at,
                        )
                        self.risk_gate.release_order(order)
            self._deferred_targets = {}
            self._target_active = False
            if event.ratio and event.instrument_id in self._closing_prices:
                price = _decimal(self._closing_prices[event.instrument_id]) / _decimal(event.ratio)
                self._closing_prices[event.instrument_id] = _fixed(price, _MONEY_SCALE)
            return ()
        if isinstance(event, StatusEvent):
            if event.status.lower() == "closed":
                snapshot = self.ledger.snapshot(event.available_at)
                position = snapshot.positions.get(event.instrument_id)
                if position is not None and position.units:
                    raise ValueError(
                        "Held unlisted position requires explicit supported disposition evidence; "
                        "universe exit is not disposition evidence"
                    )
            return ()
        if not hasattr(event, "close_price"):
            return ()
        self._closing_prices[event.instrument_id] = event.close_price
        self._closing_dates[event.instrument_id] = event.trading_day
        if self.layered_risk and event.volume.units > 0:
            self._liquid_dates[event.instrument_id] = event.trading_day
        return self._after_close(context, event)

    def _after_close(self, context, event):
        # Wait until ALL symbols' bars and outstanding fills for this session
        # have reached the ledger. Per-symbol early snapshots double-counted
        # still-pending buys when daily rebalancing coincided with their fills.
        if event.instrument_id != self.trigger_symbols.get(event.trading_day):
            return ()
        snapshot = self.ledger.snapshot(event.available_at)
        nav_decimal = _decimal(snapshot.nav)
        nav = float(nav_decimal)
        self._peak_nav = max(self._peak_nav, nav)
        if nav <= 0:
            return ()
        current = {
            symbol: int(_decimal(quantity)) for symbol, quantity in snapshot.positions.items()
        }
        if self.risk_schedule or self.risk_limits or self.layered_risk:
            self._portfolio_check(
                target=current, current=current, nav=nav_decimal, event=event, stage="realized"
            )
            compliant = on_close(self, nav)
            if (
                not compliant
                and self._risk_halt_reason != "optimizer_failure_holdings"
                and any(current.values())
                and (
                    not self._risk_halted
                    or self.risk_limits.get("exposure_breach_action", "halt") == "liquidate"
                )
            ):
                self._risk_halted = True
                self._risk_halt_reason = "exposure_breach"
        if self._peak_nav and 1 - nav / self._peak_nav > self.risk_limits.get("max_drawdown", 1):
            if self._risk_halt_reason != "optimizer_failure_holdings" and (
                not self._risk_halted
                or self.risk_limits.get("drawdown_action", "halt") == "liquidate"
            ):
                self._risk_halt_reason = "drawdown"
            self._risk_halted = True
        if self._risk_halted:
            self._deferred_targets = {}
            self._target_active = False
            if self.broker is not None:
                for order in tuple(self.broker.open_orders):
                    self.broker.cancel(
                        order.order_id,
                        idempotency_key=f"risk-halt:{order.order_id}",
                        created_at=event.available_at,
                    )
                    self.risk_gate.release_order(order)
            action_field = (
                "drawdown_action"
                if self._risk_halt_reason == "drawdown"
                else "exposure_breach_action"
            )
            action = self.risk_limits.get(action_field, "halt")
            if self._risk_halt_reason == "optimizer_failure_holdings":
                action = "halt"
            self._risk_checks.append(
                {
                    "session": event.trading_day.isoformat(),
                    "checked_at": pd.Timestamp(event.available_at).isoformat(),
                    action_field: action,
                    "halt_reason": self._risk_halt_reason,
                    "execution_target": dict(current) if action == "halt" else {},
                    "target_admitted": action == "liquidate",
                    "drawdown": 1 - nav / self._peak_nav,
                    "has_critical": True,
                    "alerts": [
                        {
                            "rule_id": "portfolio." + self._risk_halt_reason,
                            "severity": "critical",
                            "message": "Risk kill switch is latched",
                        }
                    ],
                }
            )
            if action == "halt":
                return ()
            # A kill switch liquidates through the same broker and exact ledger;
            # ordinary turnover/cash/active-risk targets must not forbid exits.
            return tuple(
                OrderIntent(
                    idempotency_key=f"risk-halt:{event.trading_day}:{symbol}",
                    account_id=context.account_id,
                    strategy_id=context.strategy_id,
                    instrument_id=symbol,
                    side=Side.SELL,
                    quantity=quantity,
                    order_type=OrderType.MARKET,
                    time_in_force=TimeInForce.IOC,
                    reduce_only=True,
                    created_at=event.available_at,
                )
                for symbol, quantity in snapshot.positions.items()
                if quantity.units > 0
            )
        if event.trading_day in self.blocked_dates:
            return ()
        new_target = False
        if self.allocation_schedule is not None and event.trading_day in self.allocation_schedule:
            from quant_portfolio.solver import OptimizationError

            try:
                target = self._allocation_target(event.trading_day, snapshot, nav_decimal)
            except OptimizationError as exc:
                status = exc.status
                diagnostics = exc.serializable_diagnostics()
                from quant_portfolio.retained_holdings import audit_retained_holdings

                held_weights = {
                    a: float(Decimal(q) * _decimal(self._closing_prices[a]) / nav_decimal)
                    for a, q in current.items()
                    if q and a in self._closing_prices
                }
                states = {} if self.risk_gate is None else self.risk_gate.capture_state()["states"]
                known = all(
                    a in states
                    and self._closing_dates.get(a) == event.trading_day
                    and states[a].status in {"open", "trading", "normal", "suspended", "halted"}
                    for a, q in current.items()
                    if q
                )
                held_review = audit_retained_holdings(
                    diagnostics.get("problem"),
                    held_weights,
                    cash=float(_decimal(snapshot.cash_balances["CNY"])),
                    tradability_known=known,
                )
                if not self._portfolio_check(
                    target=current,
                    current=current,
                    nav=nav_decimal,
                    event=event,
                    stage="optimizer_failure_holdings",
                ):
                    held_review.update(
                        status="noncompliant",
                        hold_permitted=False,
                        reason="current_risk_limits_fail",
                    )
                if not held_review["hold_permitted"]:
                    self._risk_halted = True
                    self._risk_halt_reason = "optimizer_failure_holdings"
                diagnostics["retained_holdings"] = held_review
                from quant_data_kit.failure_policy import assess_fault

                diagnostics["failure_assessment"] = assess_fault(
                    "optimizer_infeasible_reported"
                    if status == "infeasible"
                    else "optimizer_search_failed",
                    holding_review=held_review,
                )
                if self.broker is not None:
                    for order in tuple(self.broker.open_orders):
                        self.broker.cancel(
                            order.order_id,
                            idempotency_key=f"optimizer-failure:{order.order_id}",
                            created_at=event.available_at,
                        )
                        self.risk_gate.release_order(order)
                self._deferred_targets = {}
                self._target_active = False
                self._allocation_decisions.append(
                    {
                        "session": event.trading_day.isoformat(),
                        "nav": nav,
                        "mode": self.allocation_schedule[event.trading_day]["allocation"]["mode"],
                        "status": status,
                        "diagnostics": diagnostics,
                        "error": str(exc),
                        "published": False,
                    }
                )
                self._risk_checks.append(
                    {
                        "session": event.trading_day.isoformat(),
                        "stage": "allocation",
                        "has_critical": True,
                        "alerts": [
                            {
                                "rule_id": "portfolio.optimizer_" + status,
                                "severity": "critical",
                                "message": str(exc),
                                "details": diagnostics,
                            }
                        ],
                    }
                )
                return ()
            new_target = True
        else:
            target = self.schedule.get(
                event.trading_day,
                (
                    self._deferred_targets
                    if self.execution_policy is None or self._target_active
                    else {}
                ),
            )
            new_target = event.trading_day in self.schedule
            target, new_target = adjust_target(
                self, event, current, target, nav_decimal, new_target
            )
        if not target and not new_target and not self._target_active:
            return ()
        if not self._portfolio_check(target=target, current=current, nav=nav_decimal, event=event):
            self._deferred_targets = {}
            self._target_active = False
            return ()
        if self.execution_policy is not None:
            if new_target:
                self._deferred_targets = dict(target)
                self._target_active = True
                self._target_revision += 1
                self._attempts = {}
            target = self._deferred_targets
            projected = current.copy()
            for order in self.broker.open_orders:
                remaining = order.intent.quantity.units - order.filled_quantity.units
                direction = 1 if order.intent.side is Side.BUY else -1
                projected[order.intent.instrument_id] = (
                    projected.get(order.intent.instrument_id, 0) + direction * remaining
                )
            delta = {
                symbol: target.get(symbol, 0) - projected.get(symbol, 0)
                for symbol in sorted(set(target) | set(projected))
            }
        else:
            delta = {
                symbol: target.get(symbol, 0) - current.get(symbol, 0)
                for symbol in sorted(set(target) | set(current))
            }
        sells = {symbol: quantity for symbol, quantity in delta.items() if quantity < 0}
        if self.execution_policy is None:
            self._deferred_targets = dict(target) if sells else {}
        elif sells:
            self._deferred_targets = dict(target)
        trades = sells or {symbol: quantity for symbol, quantity in delta.items() if quantity > 0}
        if self.execution_policy is not None:
            if not trades and not self.broker.open_orders:
                self._deferred_targets = {}
                self._target_active = False
                return ()
            admitted = {}
            max_attempts = 1 + int(self.execution_policy["max_retry_sessions"])
            for symbol, quantity in trades.items():
                side = "buy" if quantity > 0 else "sell"
                key = (self._target_revision, symbol, side)
                attempts = self._attempts.get(key, 0)
                if attempts >= max_attempts:
                    diagnostic = {
                        "target_revision": self._target_revision,
                        "session": event.trading_day.isoformat(),
                        "symbol": symbol,
                        "side": side,
                        "attempts": attempts,
                        "reason": "max_retry_sessions_exhausted",
                    }
                    if not any(
                        item["target_revision"] == self._target_revision
                        and item["symbol"] == symbol
                        and item["side"] == side
                        for item in self._retry_diagnostics
                    ):
                        self._retry_diagnostics.append(diagnostic)
                    continue
                self._attempts[key] = attempts + 1
                admitted[symbol] = quantity
            trades = admitted
        return tuple(
            OrderIntent(
                idempotency_key=(
                    f"{context.strategy_id}:{event.trading_day}:{symbol}:"
                    f"{'buy' if quantity > 0 else 'sell'}"
                    + (
                        f":r{self._attempts.get((self._target_revision, symbol, 'buy' if quantity > 0 else 'sell'), 0)}"
                        if self.execution_policy is not None
                        else ""
                    )
                ),
                account_id=context.account_id,
                strategy_id=context.strategy_id,
                instrument_id=symbol,
                side=Side.BUY if quantity > 0 else Side.SELL,
                quantity=FixedPoint(abs(quantity), 0),
                order_type=OrderType.MARKET,
                time_in_force=TimeInForce.IOC,
                reduce_only=quantity < 0,
                created_at=event.available_at,
            )
            for symbol, quantity in trades.items()
        )


class ReplayInputError(ValueError):
    """An evidenced event the exact account cannot process; the run is rolled back."""

    def __init__(self, event, reason, diagnostics=None, *, failure_kind=None):
        self.occurred_at = event.available_at
        self.instrument_id = event.instrument_id
        self.diagnostics = diagnostics or {"stage": "execution_input", "reason": str(reason)}
        from quant_data_kit.failure_policy import assess_fault

        kind = failure_kind or (
            "entitlement_unresolved"
            if isinstance(event, CorporateActionEvent)
            else "held_price_unknown"
        )
        self.diagnostics = {
            **self.diagnostics,
            "failure_assessment": assess_fault(kind, assets=[event.instrument_id]),
        }
        super().__init__(f"{event.instrument_id} at {event.available_at.isoformat()}: {reason}")


def _replay_with_input_errors(callback, *args, **kwargs):
    try:
        return callback(*args, **kwargs)
    except Exception as exc:
        # QExec has already restored its checkpoint before wrapping this error.
        # Preserve the typed evidence without bypassing its atomic rollback.
        cause = exc.__cause__
        if isinstance(cause, ReplayInputError):
            raise cause from exc
        raise


class _RecordingLedger(ExactAccountLedger):
    """Capture snapshots from the exact ledger instance used by QExec."""

    def __init__(
        self,
        *args: Any,
        recording_times=None,
        cache_risk_views=False,
        share_rules=None,
        **kwargs: Any,
    ) -> None:
        self._recording_times = recording_times
        self._cache_risk_views = cache_risk_views
        self._read_views = {}
        self._view_mutation_depth = 0
        self._share_rules = share_rules or {}
        self._resolved_share_events = {}
        self._recorded_snapshots: dict[datetime, Any] = {}
        super().__init__(*args, **kwargs)

    def reset(self, *, opened_at: datetime | None = None) -> None:
        self._read_views.clear()
        self._resolved_share_events.clear()
        super().reset(opened_at=opened_at)
        self._read_views.clear()
        self._recorded_snapshots = {}

    def capture_state(self) -> dict[str, object]:
        state = super().capture_state()
        state["recorded_snapshots"] = self._recorded_snapshots.copy()
        state["resolved_share_events"] = self._resolved_share_events.copy()
        return state

    def restore_state(self, state: dict[str, object]) -> None:
        self._read_views.clear()
        base_state = dict(state)
        recorded_snapshots = base_state.pop("recorded_snapshots")
        resolved = base_state.pop("resolved_share_events")
        super().restore_state(base_state)
        self._read_views.clear()
        self._recorded_snapshots = recorded_snapshots.copy()
        self._resolved_share_events = resolved.copy()

    def _read_view(self, kind, at, callback):
        if not self._cache_risk_views or self._view_mutation_depth:
            return callback(at)
        key = (kind, at)
        if key not in self._read_views:
            self._read_views[key] = callback(at)
        return self._read_views[key]

    def snapshot(self, event_time=None):
        return self._read_view("account", event_time, super().snapshot)

    def portfolio_risk_snapshot(self, event_time):
        return self._read_view("portfolio", event_time, super().portfolio_risk_snapshot)

    def _mutate_views(self, callback, *args, **kwargs):
        self._read_views.clear()
        self._view_mutation_depth += 1
        try:
            return callback(*args, **kwargs)
        finally:
            self._view_mutation_depth -= 1
            self._read_views.clear()

    def set_fx_rate(self, *args, **kwargs):
        return self._mutate_views(super().set_fx_rate, *args, **kwargs)

    def book_external_cash(self, *args, **kwargs):
        return self._mutate_views(super().book_external_cash, *args, **kwargs)

    def book_opening_position(self, *args, **kwargs):
        return self._mutate_views(super().book_opening_position, *args, **kwargs)

    def apply_dividend_lifecycle(self, *args, **kwargs):
        return self._mutate_views(super().apply_dividend_lifecycle, *args, **kwargs)

    def apply_corporate_action(self, *args, **kwargs):
        return self._mutate_views(super().apply_corporate_action, *args, **kwargs)

    def _record(self, event_time: datetime) -> None:
        if self._recording_times is not None and event_time not in self._recording_times:
            return
        snapshot = self.snapshot(event_time)
        self._recorded_snapshots[snapshot.event_time] = snapshot

    def observe_market(self, event: Any, **kwargs: Any) -> Any:
        if event.event_id.startswith("research-input-guard:"):
            quantity = self.snapshot().positions.get(event.instrument_id)
            if quantity is not None and quantity.units:
                raise ReplayInputError(event, event.reason)
        result = self._mutate_event(super().observe_market, event, **kwargs)
        self._record(event.available_at)
        return result

    def _mutate_event(self, callback, event, **kwargs):
        try:
            return self._mutate_views(callback, event, **kwargs)
        except (ValueError, DataValidationError) as exc:
            # The invariant applies to every ledger event, not just distributions.
            unbalanced = str(exc).startswith("ledger transaction is unbalanced:")
            if isinstance(event, CorporateActionEvent) or unbalanced:
                raise ReplayInputError(
                    event,
                    str(exc),
                    getattr(exc, "diagnostics", None),
                    failure_kind="ledger_mismatch" if unbalanced else None,
                ) from exc
            raise

    def apply(self, event: Any, **kwargs: Any) -> Any:
        if isinstance(event, CorporateActionEvent) and event.event_id in self._share_rules:
            from a_share_multifactor.corporate_actions import resolve_share_event

            original = event
            try:
                event = resolve_share_event(
                    event,
                    self._share_rules[event.event_id],
                    account_id=self.account_id,
                    recorded_snapshots=(*self.recorded_snapshots, self.snapshot()),
                )
            except ValueError as exc:
                raise ReplayInputError(
                    original, str(exc), getattr(exc, "diagnostics", None)
                ) from exc
        result = self._mutate_event(super().apply, event, **kwargs)
        if isinstance(event, CorporateActionEvent) and event.share_entitlement is not None:
            self._resolved_share_events[event.event_id] = event
        self._record(event.event_time)
        return result

    def apply_with_trading_day(self, event: Any, **kwargs: Any) -> Any:
        result = self._mutate_event(super().apply_with_trading_day, event, **kwargs)
        self._record(event.event_time)
        return result

    @property
    def recorded_snapshots(self) -> tuple[Any, ...]:
        return tuple(self._recorded_snapshots[key] for key in sorted(self._recorded_snapshots))


@dataclass(frozen=True)
class CertifiedReplay:
    result: Any
    events: tuple[BarEvent, ...]
    instruments: dict[str, InstrumentSpec]
    mappings: tuple[SymbolMapping, ...]
    ledger: _RecordingLedger
    frames: dict[str, pd.DataFrame]
    account_id: str
    strategy_id: str
    risk_checks: tuple[dict[str, Any], ...]
    allocation_decisions: tuple[dict[str, Any], ...] = ()
    retry_diagnostics: tuple[dict[str, Any], ...] = ()
    runtime_risk_events: tuple[str, ...] = ()


def _frame(name: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=_V2_COLUMNS[name])


def execution_catalog(config: AppConfig) -> Path:
    return Path(config.instrument_catalog) if config.instrument_catalog else _CATALOG_PATH


def validate_execution_profile(panel: pd.DataFrame, config: AppConfig) -> None:
    """Shared static guards, without creating an account or invoking a broker."""
    import math

    if config.costs.retail_mode:
        raise ValueError(
            "QExec replay does not support retail early-exit/min-holding rules; "
            "use the explicit daily/weekly decision profile (retail_mode=false)"
        )
    if "adjustment" in panel and not panel["adjustment"].eq("none").all():
        raise ValueError("Execution requires unadjusted traded prices (adjustment=none)")
    costs = config.costs
    values = (
        costs.commission,
        costs.min_commission,
        costs.stamp_tax,
        costs.slippage,
        costs.cash_buffer,
        costs.max_position_weight,
        costs.initial_capital,
        costs.participation_rate,
    )
    if (
        not all(math.isfinite(value) for value in values)
        or min(costs.commission, costs.min_commission, costs.stamp_tax, costs.slippage) < 0
        or not 0 <= costs.cash_buffer < 1
        or not 0 < costs.max_position_weight <= 1
        or not 0 <= costs.participation_rate <= 1
        or costs.initial_capital <= 0
    ):
        raise ValueError("Invalid execution costs or allocation limits")


def _replay(
    scored_panel: pd.DataFrame,
    config: AppConfig,
    run_id: str,
    *,
    catalog_path: Path = _CATALOG_PATH,
    risk_limits: dict | None = None,
    risk_schedule: dict | None = None,
    corporate_actions: tuple = (),
    target_schedule: dict | None = None,
    allocation_schedule: dict | None = None,
    status_events: tuple = (),
    execution_policy: dict | None = None,
    account_id: str = _ACCOUNT_ID,
    strategy_id: str = _STRATEGY_ID,
    segment_starts: tuple = (),
    snapshot_frequency: str = "event",
    input_guards: tuple = (),
    cache_risk_views: bool = False,
    share_rules: dict | None = None,
) -> CertifiedReplay:
    if not account_id.strip() or not strategy_id.strip():
        raise ValueError("account_id and strategy_id must be non-empty")
    if snapshot_frequency not in {"event", "daily"}:
        raise ValueError("snapshot_frequency must be event or daily")
    validate_execution_profile(scored_panel, config)
    costs = config.costs
    replay_symbols = sorted(
        set(scored_panel["symbol"].astype(str)) | {event.instrument_id for event in status_events}
    )
    instruments, mappings = build_instrument_master(
        scored_panel,
        catalog_path=catalog_path,
        symbols=replay_symbols,
    )
    instruments = {
        symbol: replace(
            spec,
            metadata={
                **spec.metadata,
                "commission_rate": str(costs.commission),
                "stamp_duty_rate": str(
                    costs.stamp_tax if spec.asset_class is AssetClass.EQUITY else 0
                ),
                "statutory_stamp_tax": "true" if costs.statutory_stamp_tax else "false",
                "min_commission": str(costs.min_commission),
                "execution_fee_source": "configured-strategy-cost-assumption",
            },
        )
        for symbol, spec in instruments.items()
    }
    bars = _build_events(scored_panel, instruments)
    guard_events = []
    for guard in input_guards:
        at = pd.Timestamp(guard["available_at"])
        if at.tzinfo is None or guard["asset"] not in instruments or not guard["reason"]:
            raise ValueError("invalid evidenced research input guard")
        at = at.tz_convert("UTC")
        day = at.tz_convert("Asia/Shanghai").date()
        guard_events.append(
            StatusEvent(
                event_id=f"research-input-guard:{guard['asset']}:{day}",
                instrument_id=guard["asset"],
                event_time=at.to_pydatetime(),
                available_at=at.to_pydatetime(),
                received_at=at.to_pydatetime(),
                source=guard["source"],
                trading_day=day,
                session_id=f"CN-A-SHARE:{day}",
                sequence=0,
                status="research_input_unverified",
                reason=guard["reason"],
            )
        )
    events = tuple(
        sorted(
            (*bars, *status_events, *corporate_actions, *guard_events),
            key=lambda e: (e.available_at, e.instrument_id),
        )
    )
    last_daily_event = {}
    for event in events:
        last_daily_event[event.trading_day] = event.available_at
    ledger = _RecordingLedger(
        account_id=account_id,
        base_currency="CNY",
        instruments=instruments,
        initial_cash={"CNY": _fixed(config.costs.initial_capital, 2)},
        money_scale=_MONEY_SCALE,
        recording_times=set(last_daily_event.values()) if snapshot_frequency == "daily" else None,
        cache_risk_views=cache_risk_views,
        share_rules=share_rules,
    )
    broker = DeterministicBroker()
    from quant_risk_monitor.cross_asset import (
        CrossAssetRiskLimits,
        CrossAssetRiskPolicy,
        PITRiskInputs,
        PriceObservation,
    )

    limits = risk_limits or {}
    policy = CrossAssetRiskPolicy(
        instruments=instruments,
        limits=CrossAssetRiskLimits(
            max_gross_leverage=limits.get("max_gross_weight"),
            max_instrument_concentration=limits.get("max_single_weight"),
        ),
        inputs=PITRiskInputs(
            prices=tuple(
                PriceObservation(
                    instrument_id=event.instrument_id,
                    price=event.close_price,
                    observed_at=event.available_at,
                    available_at=event.available_at,
                )
                for event in bars
            )
        ),
    )
    risk_gate = ConfiguredAShareRiskGate(instruments=instruments, ledger=ledger, policies=(policy,))
    strategy = _TargetWeightStrategy(
        _target_schedule(scored_panel, config, catalog_path=catalog_path)
        if target_schedule is None
        else target_schedule,
        ledger=ledger,
        trigger_symbols={event.trading_day: event.instrument_id for event in bars},
        risk_limits=risk_limits,
        initial_capital=costs.initial_capital,
        allocation_schedule=allocation_schedule,
        catalog=load_fixture_catalog(catalog_path),
        costs=costs,
        broker=broker,
        execution_policy=execution_policy,
        risk_schedule=risk_schedule,
        risk_gate=risk_gate,
        layered_risk=config.layered_risk
        if (config.layered_risk or {}).get("mode", "off") != "off"
        else None,
        blocked_dates=set(
            pd.to_datetime(
                scored_panel.loc[~scored_panel["decision_allowed"].astype(bool), "date"]
            ).dt.date
        )
        if "decision_allowed" in scored_panel
        else set(),
    )
    strategy.adv = liquidity_history(scored_panel, strategy.layered_risk)
    engine = DeterministicRunEngine(
        run_id=run_id,
        account_id=account_id,
        strategy_id=strategy_id,
        strategy=strategy,
        broker=broker,
        risk_gate=risk_gate,
        matching_model=ConfiguredBarMatchingModel(
            instruments, slippage=costs.slippage, participation_rate=costs.participation_rate
        ),
        ledger=ledger,
    )
    if segment_starts:
        boundaries = tuple(pd.Timestamp(day).date() for day in segment_starts)
        if tuple(sorted(set(boundaries))) != boundaries:
            raise ValueError("continuous segment starts must be unique and ordered")
        segments = [
            tuple(
                event
                for event in events
                if start <= event.trading_day
                and (index + 1 == len(boundaries) or event.trading_day < boundaries[index + 1])
            )
            for index, start in enumerate(boundaries)
        ]
        if sum(map(len, segments)) != len(events):
            raise ValueError("continuous boundaries do not cover every market event")
        result = _replay_with_input_errors(engine.replay_segments, segments, seed=0)
    else:
        result = _replay_with_input_errors(engine.replay, events, seed=0)
    artifacts = engine.artifacts
    if artifacts is None:
        raise RuntimeError("QExec replay did not produce artifacts")
    snapshots = ledger.recorded_snapshots
    snapshot_times = {snapshot.event_time for snapshot in snapshots}
    mark_by_time: dict[datetime, dict[str, FixedPoint]] = {}
    current_marks: dict[str, FixedPoint] = {}
    resolved_events = {
        (e.instrument_id, e.available_at): e for e in ledger._resolved_share_events.values()
    }
    for event in events:
        if isinstance(event, CorporateActionEvent):
            event = resolved_events.get((event.instrument_id, event.available_at), event)
        if isinstance(event, BarEvent):
            current_marks[event.instrument_id] = event.close_price
        elif (
            isinstance(event, CorporateActionEvent)
            and event.share_entitlement is not None
            and event.share_entitlement.reference_price is not None
        ):
            current_marks[event.instrument_id] = event.share_entitlement.reference_price
        elif getattr(event, "ratio", None) and event.instrument_id in current_marks:
            current_marks[event.instrument_id] = _fixed(
                _decimal(current_marks[event.instrument_id]) / _decimal(event.ratio), _MONEY_SCALE
            )
        if event.available_at in snapshot_times:
            mark_by_time[event.available_at] = current_marks.copy()
    snapshot_rows: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    margin_rows: list[dict[str, Any]] = []
    return_rows: list[dict[str, Any]] = []
    previous_nav = Decimal(str(config.costs.initial_capital))
    previous_gross_nav = previous_nav
    fee_by_time: dict[datetime, Decimal] = {}
    for fee in artifacts.fees:
        fee_by_time[fee.event_time] = fee_by_time.get(fee.event_time, Decimal(0)) + _decimal(
            fee.amount
        )
    cumulative_fees = Decimal(0)
    fee_times = iter(sorted(fee_by_time.items()))
    next_fee = next(fee_times, None)
    for snapshot in snapshots:
        event_time = snapshot.event_time
        cash_value = sum((_decimal(value) for value in snapshot.cash_balances.values()), Decimal(0))
        market_value = Decimal(0)
        unrealized = sum(
            (_decimal(value) for value in snapshot.unrealized_pnl.values()), Decimal(0)
        )
        realized = sum((_decimal(value) for value in snapshot.realized_pnl.values()), Decimal(0))
        for instrument_id, quantity in snapshot.positions.items():
            spec = instruments[instrument_id]
            mark = mark_by_time.get(event_time, {}).get(instrument_id)
            if mark is None:
                raise ValueError(f"Missing market mark for open position: {instrument_id}")
            notional = _decimal(quantity) * _decimal(mark) * _decimal(spec.contract_multiplier)
            market_value += notional
            base_value = _fixed(notional, _MONEY_SCALE)
            position_rows.append(
                {
                    "event_time": event_time,
                    "account_id": snapshot.account_id,
                    "strategy_id": strategy_id,
                    "instrument_id": instrument_id,
                    "quantity_units": quantity.units,
                    "quantity_scale": quantity.scale,
                    "mark_price_units": mark.units,
                    "mark_price_scale": mark.scale,
                    "market_value_units": base_value.units,
                    "market_value_scale": base_value.scale,
                    "currency": spec.settlement_currency,
                    "fx_rate_units": 1,
                    "fx_rate_scale": 0,
                    "fx_snapshot_id": "fx:CNY:1",
                    "base_market_value_units": base_value.units,
                    "base_market_value_scale": base_value.scale,
                }
            )
        nav = _decimal(snapshot.nav)
        net_return = float(nav / previous_nav - 1) if previous_nav else 0.0
        previous_nav = nav
        while next_fee is not None and next_fee[0] <= event_time:
            cumulative_fees += next_fee[1]
            next_fee = next(fee_times, None)
        gross_nav = nav + cumulative_fees
        gross_return = float(gross_nav / previous_gross_nav - 1) if previous_gross_nav else 0.0
        previous_gross_nav = gross_nav
        snapshot_rows.append(
            {
                "event_time": event_time,
                "account_id": snapshot.account_id,
                "base_currency": snapshot.base_currency,
                "nav_units": snapshot.nav.units,
                "nav_scale": snapshot.nav.scale,
                "cash_value_units": _fixed(cash_value, _MONEY_SCALE).units,
                "cash_value_scale": _MONEY_SCALE,
                "market_value_units": _fixed(market_value, _MONEY_SCALE).units,
                "market_value_scale": _MONEY_SCALE,
                "unrealized_pnl_units": _fixed(unrealized, _MONEY_SCALE).units,
                "unrealized_pnl_scale": _MONEY_SCALE,
                "realized_pnl_units": _fixed(realized, _MONEY_SCALE).units,
                "realized_pnl_scale": _MONEY_SCALE,
                "margin_used_units": snapshot.initial_margin.units,
                "margin_used_scale": snapshot.initial_margin.scale,
            }
        )
        return_rows.append(
            {
                "event_time": event_time,
                "strategy_id": strategy_id,
                "gross_return": gross_return,
                "net_return": net_return,
                "nav_units": snapshot.nav.units,
                "nav_scale": snapshot.nav.scale,
                "base_currency": snapshot.base_currency,
            }
        )
        for instrument_id, spec in sorted(instruments.items()):
            if snapshot.initial_margin.units != 0 or snapshot.maintenance_margin.units != 0:
                raise ValueError("A-share/ETF certification requires zero margin")
            margin_rows.append(
                {
                    "event_time": event_time,
                    "account_id": snapshot.account_id,
                    "instrument_id": instrument_id,
                    "initial_margin_units": 0,
                    "maintenance_margin_units": 0,
                    "margin_scale": snapshot.initial_margin.scale,
                    "currency": spec.settlement_currency,
                }
            )
    order_rows = []
    for order in artifacts.orders:
        intent = order.intent
        order_rows.append(
            {
                "event_time": intent.created_at,
                "order_id": order.order_id,
                "idempotency_key": intent.idempotency_key,
                "account_id": intent.account_id,
                "strategy_id": intent.strategy_id,
                "instrument_id": intent.instrument_id,
                "side": intent.side.value,
                "quantity_units": intent.quantity.units,
                "quantity_scale": intent.quantity.scale,
                "order_type": intent.order_type.value,
                "limit_price_units": None,
                "limit_price_scale": None,
                "stop_price_units": None,
                "stop_price_scale": None,
                "time_in_force": intent.time_in_force.value,
                "reduce_only": intent.reduce_only,
                "status": order.status.value,
                "filled_quantity_units": order.filled_quantity.units,
                "filled_quantity_scale": order.filled_quantity.scale,
                "version": order.version,
            }
        )
    order_event_rows = [
        {
            "event_time": item.event_time,
            "event_id": item.event_id,
            "order_id": item.order_id,
            "event_sequence": item.sequence,
            "from_status": item.from_status.value,
            "to_status": item.to_status.value,
            "fill_quantity_units": item.fill_quantity.units if item.fill_quantity else None,
            "fill_quantity_scale": item.fill_quantity.scale if item.fill_quantity else None,
            "reason": item.reason,
        }
        for item in artifacts.order_events
    ]
    fill_rows = [
        {
            "event_time": item.event_time,
            "fill_id": item.fill_id,
            "order_id": item.order_id,
            "account_id": item.account_id,
            "strategy_id": item.strategy_id,
            "instrument_id": item.instrument_id,
            "side": item.side.value,
            "quantity_units": item.quantity.units,
            "quantity_scale": item.quantity.scale,
            "price_units": item.price.units,
            "price_scale": item.price.scale,
            "currency": instruments[item.instrument_id].settlement_currency,
            "liquidity_role": item.liquidity_role.value,
            "venue_trade_id": item.venue_trade_id,
        }
        for item in artifacts.fills
    ]
    fills_by_id = {fill.fill_id: fill for fill in artifacts.fills}
    # QExec v0.5.1 exposes one unified Fee per non-futures fill.  Preserve its
    # native maker/taker taxonomy; the adapter must not manufacture a second
    # commission/stamp-duty fee model or relabel the certified artifact.
    cost_rows = [
        {
            "event_time": fee.event_time,
            "cost_id": fee.fee_id,
            "account_id": fee.account_id,
            "strategy_id": strategy_id,
            "instrument_id": fills_by_id[fee.fill_id].instrument_id,
            "fill_id": fee.fill_id,
            "cost_type": fee.fee_type,
            "amount_units": fee.amount.units,
            "amount_scale": fee.amount.scale,
            "currency": fee.currency,
        }
        for fee in artifacts.fees
    ]
    cash_rows = []
    for transaction in artifacts.ledger_transactions:
        for posting_index, posting in enumerate(transaction.postings):
            cash_rows.append(
                {
                    "event_time": transaction.event_time,
                    "transaction_id": transaction.transaction_id,
                    "idempotency_key": transaction.idempotency_key,
                    "event_type": transaction.event_type.value,
                    "reference_id": transaction.reference_id,
                    "posting_index": posting_index,
                    "ledger_account": posting.ledger_account,
                    "account_id": account_id,
                    "currency": posting.currency,
                    "amount_units": posting.amount.units,
                    "amount_scale": posting.amount.scale,
                    "instrument_id": posting.instrument_id,
                    "quantity_delta_units": posting.quantity_delta.units
                    if posting.quantity_delta
                    else None,
                    "quantity_delta_scale": posting.quantity_delta.scale
                    if posting.quantity_delta
                    else None,
                }
            )
    exposure_rows: list[dict[str, Any]] = []
    factor_cols = [factor for factor in config.factors if factor in scored_panel.columns]
    for rebalance_date in sorted(_target_schedule(scored_panel, config, catalog_path=catalog_path)):
        day = scored_panel[pd.to_datetime(scored_panel["date"]).dt.date == rebalance_date]
        event_time = next(
            event.available_at for event in events if event.trading_day == rebalance_date
        )
        for factor in factor_cols:
            value = pd.to_numeric(day[factor], errors="coerce").mean()
            if pd.notna(value):
                exposure_rows.append(
                    {
                        "event_time": event_time,
                        "account_id": account_id,
                        "strategy_id": strategy_id,
                        "exposure_type": "factor",
                        "name": factor,
                        "value": float(value),
                        "unit": "score",
                    }
                )
    frames = {
        "returns": _frame("returns", sorted(return_rows, key=lambda row: row["event_time"])),
        "positions": _frame("positions", sorted(position_rows, key=lambda row: row["event_time"])),
        "portfolio_snapshots": _frame(
            "portfolio_snapshots", sorted(snapshot_rows, key=lambda row: row["event_time"])
        ),
        "exposures": _frame("exposures", sorted(exposure_rows, key=lambda row: row["event_time"])),
        "orders": _frame("orders", sorted(order_rows, key=lambda row: row["event_time"])),
        "order_events": _frame(
            "order_events", sorted(order_event_rows, key=lambda row: row["event_time"])
        ),
        "fills": _frame("fills", sorted(fill_rows, key=lambda row: row["event_time"])),
        "costs": _frame("costs", sorted(cost_rows, key=lambda row: row["event_time"])),
        "cash_ledger": _frame(
            "cash_ledger",
            sorted(
                cash_rows,
                key=lambda row: (row["event_time"], row["transaction_id"], row["posting_index"]),
            ),
        ),
        "margin": _frame("margin", sorted(margin_rows, key=lambda row: row["event_time"])),
    }
    # Portfolio snapshots retain every event; returns have one observation per
    # completed trading day so downstream consumers do not annualize symbols as
    # if they were separate days. Both come from the same recorded ledger.
    returns = frames["returns"]
    if not returns.empty:
        days = (
            pd.to_datetime(returns["event_time"], utc=True)
            .dt.tz_convert("Asia/Shanghai")
            .dt.normalize()
        )
        daily = returns.groupby(days, sort=True).tail(1).copy()
        for column in ("net_return", "gross_return"):
            compounded = (1 + returns[column]).groupby(days, sort=True).prod() - 1
            daily[column] = compounded.to_numpy()
        frames["returns"] = daily.reset_index(drop=True)
    return CertifiedReplay(
        result,
        events,
        instruments,
        mappings,
        ledger,
        frames,
        account_id,
        strategy_id,
        strategy.risk_checks,
        strategy.allocation_decisions,
        strategy.retry_diagnostics,
        artifacts.risk_events,
    )


def _write_certified_v2(
    run_dir: Path,
    scored_panel: pd.DataFrame,
    config: AppConfig,
    dataset_snapshots: dict[str, str] | None,
    *,
    replay: CertifiedReplay | None = None,
    catalog_path: Path = _CATALOG_PATH,
    research_metrics: dict | None = None,
    internal_dependencies: dict[str, str] | None = None,
) -> Any:
    replay = replay or _replay(scored_panel, config, run_dir.name, catalog_path=catalog_path)
    snapshots = dict(dataset_snapshots or {})
    catalog_sha256 = _file_sha256(catalog_path)
    catalog_key = (
        "fixture-catalog-v1" if catalog_path == _CATALOG_PATH else "watchlist-rule-assumptions-v1"
    )
    certified_snapshots = {
        catalog_key: f"sha256:{catalog_sha256}",
        "scored-panel-v1": f"sha256:{_canonical_frame_sha256(scored_panel)}",
    }
    for name, digest in certified_snapshots.items():
        existing = snapshots.get(name)
        if existing is not None and existing != digest:
            raise ValueError(f"dataset snapshot conflict for {name}")
        snapshots[name] = digest
    certified_inputs = [f"dataset:{catalog_key}", "dataset:scored-panel-v1"]
    lineage = {
        "config": certified_inputs,
        "metrics": certified_inputs,
        "returns": ["portfolio_snapshots", *certified_inputs],
        "positions": ["portfolio_snapshots", *certified_inputs],
        "portfolio_snapshots": ["cash_ledger", *certified_inputs],
        "exposures": certified_inputs,
        "orders": certified_inputs,
        "order_events": ["orders"],
        "fills": ["orders", *certified_inputs],
        "costs": ["fills"],
        "cash_ledger": ["fills", *certified_inputs],
        "margin": ["portfolio_snapshots"],
    }
    config_payload = asdict(config)
    config_payload["source_identity"] = _source_identity()
    config_payload["certification"] = {
        "path": "qexec-deterministic-replay",
        "legacy_modules": ["trading_costs", "trade_ledger"],
        "legacy_modules_are": "research-only",
        "margin_policy": "AShareRule cash account: zero initial and maintenance margin; no aggregate margin replication",
        "fee_classification": (
            f"QExec {_DEPENDENCIES['quant-execution']} unified maker/taker; "
            "commission/stamp classification unavailable"
        ),
        "cost_policy": "configured proportional commission plus per-order minimum, sell stamp tax, adverse slippage",
        "evidence_scope": "deterministic simulation; not historical market-data or investment certification",
    }
    write_standard_run_v2(
        run_dir,
        project="a-share-multifactor",
        run_id=run_dir.name,
        strategy_ids=[replay.strategy_id],
        profile="backtest-ledger",
        frames=replay.frames,
        metrics={
            "qexec_run": asdict(replay.result),
            "orders": len(replay.frames["orders"]),
            "fills": len(replay.frames["fills"]),
            **({"portfolio_risk_checks": list(replay.risk_checks)} if config.layered_risk else {}),
            "certification": "single DeterministicRunEngine -> RuleBookRiskGate -> ExactAccountLedger replay",
            "backtest_stats": json.loads(
                replay_results(replay, config).stats.to_json(orient="records")
            ),
            **(research_metrics or {}),
        },
        config=config_payload,
        code_version=_code_version(Path(__file__).resolve().parents[2]),
        internal_dependencies=internal_dependencies or _installed_internal_dependencies(),
        random_seed=0,
        dataset_snapshots=snapshots,
        instrument_master_version=(f"a-share-explicit-catalog@sha256:{catalog_sha256[:12]}"),
        execution_model_version="a-share-configured-qexec-next-bar-v2",
        base_currency="CNY",
        lineage=lineage,
        capabilities=["backtest", "deterministic-replay", "t-plus-one"],
        tags={
            "asset_class": "cn-a-share-and-etf",
            "certification": "qexec",
            "research_type": "multifactor",
        },
    )
    return load_and_validate_standard_run(run_dir)


def replay_results(replay: CertifiedReplay, config: AppConfig) -> BacktestResult:
    """Daily marks and every performance number come from the same exact ledger."""
    frame = replay.frames["returns"].sort_values("event_time").copy()
    frame["date"] = (
        pd.to_datetime(frame["event_time"], utc=True)
        .dt.tz_convert("Asia/Shanghai")
        .dt.tz_localize(None)
        .dt.normalize()
    )
    closes = frame.groupby("date", sort=True).tail(1).set_index("date")
    nav = pd.Series(
        [
            float(Decimal(int(row.nav_units)).scaleb(-int(row.nav_scale)))
            for row in closes.itertuples()
        ],
        index=closes.index,
        dtype=float,
    )
    returns = nav.pct_change(fill_method=None)
    if len(nav):
        returns.iloc[0] = nav.iloc[0] / config.costs.initial_capital - 1
    name = f"Q{config.quantiles}"
    return BacktestResult(
        quantile_returns=pd.DataFrame({name: returns}),
        cumulative_returns=pd.DataFrame({name: nav / config.costs.initial_capital}),
        long_short=pd.Series(dtype=float),
        # The first observed close is the account's opening anchor, not a
        # completed return interval. Keep it in NAV exports but not annualization.
        stats=pd.DataFrame([{"portfolio": name, **return_statistics(returns.iloc[1:], 252)}]),
    )


def _returns_frame(results: BacktestResult, config: AppConfig) -> pd.DataFrame:
    rows: list[dict] = []
    turnover = (
        results.turnover["turnover"]
        if not results.turnover.empty and "turnover" in results.turnover
        else pd.Series(dtype=float)
    )
    cost_rate = 2 * (config.costs.commission + config.costs.slippage)
    for strategy in results.quantile_returns.columns:
        net = results.quantile_returns[strategy].dropna()
        nav = results.cumulative_returns[strategy].reindex(net.index)
        benchmark = results.benchmark_returns.reindex(net.index)
        for item_date, net_return in net.items():
            estimated_cost = float(turnover.get(item_date, 0.0)) * cost_rate
            rows.append(
                {
                    "date": item_date,
                    "strategy": strategy,
                    "gross_return": float(net_return) + estimated_cost,
                    "net_return": float(net_return),
                    "nav": float(nav.get(item_date, np.nan)),
                    "benchmark_return": float(benchmark.get(item_date, np.nan)),
                }
            )
    return pd.DataFrame(rows)


def _position_and_order_frames(
    panel: pd.DataFrame, config: AppConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    positions: list[dict] = []
    orders: list[dict] = []
    exposures: list[dict] = []
    previous: dict[str, float] = {}
    strategy = f"Q{config.quantiles}"
    factor_cols = [factor for factor in config.factors if factor in panel.columns]
    for item_date in rebalance_dates(panel["date"], config.rebalance_freq):
        day = panel[panel["date"] == item_date].copy()
        if day.empty:
            continue
        day["quantile"] = _assign_quantiles(day["composite_score"], config.quantiles)
        selected = day[day["quantile"] == float(config.quantiles)].copy()
        if selected.empty:
            continue
        weight = 1.0 / len(selected)
        current = {str(symbol): weight for symbol in selected["symbol"]}
        for symbol, target_weight in current.items():
            positions.append(
                {
                    "date": item_date,
                    "strategy": strategy,
                    "symbol": symbol,
                    "quantity": np.nan,
                    "market_value": np.nan,
                    "weight": target_weight,
                    "side": "long",
                }
            )
        for symbol in sorted(set(previous) | set(current)):
            delta = current.get(symbol, 0.0) - previous.get(symbol, 0.0)
            if abs(delta) > 1e-12:
                orders.append(
                    {
                        "timestamp": item_date,
                        "strategy": strategy,
                        "symbol": symbol,
                        "side": "buy" if delta > 0 else "sell",
                        "quantity": np.nan,
                        "target_weight": current.get(symbol, 0.0),
                        "order_type": "rebalance_target",
                        "status": "simulated_filled",
                    }
                )
        for factor in factor_cols:
            exposures.append(
                {
                    "date": item_date,
                    "strategy": strategy,
                    "exposure_type": "factor",
                    "name": factor,
                    "value": float(pd.to_numeric(selected[factor], errors="coerce").mean()),
                }
            )
        previous = current
    return pd.DataFrame(positions), pd.DataFrame(orders), pd.DataFrame(exposures)


def write_equity_standard_run(
    run_dir: Path,
    results: BacktestResult,
    scored_panel: pd.DataFrame,
    config: AppConfig,
    *,
    dataset_snapshots: dict[str, str] | None = None,
) -> RunManifest | Any:
    """Publish one execution result; all user-facing views use its daily NAV.

    Legacy multi-quantile calculations remain research helpers, but no longer
    produce a contradictory standard/v1 account beside the exact v2 ledger.
    """
    import shutil

    from a_share_multifactor.report import write_html_report

    catalog_path = execution_catalog(config)
    replay = _replay(scored_panel, config, run_dir.name, catalog_path=catalog_path)
    research_metrics = {}
    for name in ("ic_summary", "ic_decay"):
        path = run_dir / f"{name}.csv"
        if path.exists():
            research_metrics[name] = json.loads(pd.read_csv(path).to_json(orient="records"))
    manifest = _write_certified_v2(
        run_dir,
        scored_panel,
        config,
        dataset_snapshots,
        replay=replay,
        research_metrics=research_metrics,
        catalog_path=catalog_path,
    )
    canonical = replay_results(replay, config)
    results.__dict__.update(canonical.__dict__)
    results.quantile_returns.to_csv(run_dir / "quantile_returns.csv")
    results.cumulative_returns.to_csv(run_dir / "cumulative_returns.csv")
    results.stats.to_csv(run_dir / "backtest_stats.csv", index=False)
    # Preserve legacy research views explicitly, not as the account's returns.
    for name in ("long_short.csv", "excess_returns.csv", "turnover.csv"):
        old = run_dir / name
        if old.exists():
            old.rename(run_dir / f"legacy_research_{name}")
    ic = pd.DataFrame(research_metrics.get("ic_summary", []))
    write_html_report(
        results,
        ic,
        run_dir / "report.html",
        "QExec configured next-bar simulation; daily ledger NAV; research only",
    )
    latest = run_dir.parent / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    from a_share_multifactor.layered_risk import publish_review

    publish_review(replay, run_dir, config.layered_risk)
    if (config.layered_risk or {}).get("study") == "paired":
        from a_share_multifactor.risk_study import run_study

        run_study(run_dir, scored_panel, config, replay, catalog_path)
        shutil.copy2(run_dir / "risk-study.json", latest / "risk-study.json")
    else:
        (latest / "risk-study.json").unlink(missing_ok=True)
    (latest / "layered-risk.json").unlink(missing_ok=True)
    if (run_dir / "layered-risk.json").exists():
        shutil.copy2(run_dir / "layered-risk.json", latest / "layered-risk.json")
    for name in ("long_short.csv", "excess_returns.csv", "turnover.csv"):
        legacy_view = latest / name
        if legacy_view.exists():
            legacy_view.unlink()  # Current run's research copy is preserved above.
    for name in (
        "quantile_returns.csv",
        "cumulative_returns.csv",
        "backtest_stats.csv",
        "report.html",
    ):
        shutil.copy2(run_dir / name, latest / name)
    return manifest
