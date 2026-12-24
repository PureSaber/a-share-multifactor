"""Import completed CNY QExec closes from a validated, independent paper account."""

from decimal import Decimal

import pandas as pd
from quant_lab import load_and_validate_standard_run


def attach_sleeve(context, name, directory):
    """Freeze dated marks for the account policy without mutating either ledger."""
    load_and_validate_standard_run(directory)
    folder = directory / "standard/v2"
    nav = pd.read_parquet(folder / "portfolio_snapshots.parquet").sort_values("event_time")
    if nav.account_id.nunique() != 1 or set(nav.base_currency) != {"CNY"}:
        raise ValueError("one CNY account per sleeve required")
    closes = nav.groupby(nav.event_time.dt.tz_convert("Asia/Shanghai").dt.date).tail(1)
    positions = pd.read_parquet(folder / "positions.parquet")
    by_time = {stamp: group for stamp, group in positions.groupby("event_time")}

    def amount(row, field):
        return Decimal(int(getattr(row, field + "_units"))).scaleb(
            -int(getattr(row, field + "_scale"))
        )

    sources = context.setdefault("ledger_sources", {})
    account = nav.account_id.iloc[0]
    if (
        name == "ashare"
        or account == "a-share-multifactor-account"
        or any(s["account"] == account for s in sources.values())
    ):
        raise ValueError("duplicate account in joint review")
    sources[name] = {
        "account": account,
        "manifest": (folder / "run_manifest.sha256").read_text().strip(),
    }
    for snapshot in closes.itertuples():
        at = snapshot.event_time
        day = str(at.tz_convert("Asia/Shanghai").date())
        session = context["sessions"][day]
        shares = {}
        value = amount(snapshot, "nav")
        if at in by_time:
            for holding in by_time[at].itertuples():
                shares[holding.instrument_id] = amount(holding, "base_market_value")
        if sum(shares.values()) != amount(snapshot, "market_value"):
            raise ValueError(f"{name} holdings do not reconcile on {day}")
        session["available_at"] = max(pd.Timestamp(session["available_at"]), at).isoformat()
        session.setdefault("companions", {})[name] = {
            "nav": str(value),
            "weights": {s: str(m / value) for s, m in shares.items() if m},
        }
