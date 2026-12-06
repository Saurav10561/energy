"""
projection.py - month-by-month consumption and bill projections, plus a back-test of the method.

All numbers are calculated here (no AI). The back-test replays the method on months you already have:
it hides each recent month, projects it from the earlier months only, and compares with the actual bill.
"""
import io
import numpy as np
import pandas as pd

METHOD_LABEL = {"same_month": "Same month in the bills", "average": "Average of loaded months",
                "scenario": "Scenario (little history)"}
GOOD, FAIR = 10.0, 20.0     # rule-of-thumb average-error limits in %, not a standard


def _tables(u):
    t = u[u["units"] > 0].copy().sort_values("month")
    t["d"] = t["units"] / t["days"]
    return t, t[t["cost"].notna()]


def project_one(t, p, month, change_pct=0.0, band_pct=10.0):
    tp = pd.Period(str(month), freq="M")
    days, b = tp.days_in_month, band_pct / 100
    same = t[t["month"].str[5:7] == f"{tp.month:02d}"]
    ref = ""
    if len(same):
        key, mid, ref = "same_month", float(same.iloc[-1]["d"]), same.iloc[-1]["month"]
        lo, hi = mid * (1 - b), mid * (1 + b)
    elif len(t) >= 3:
        key, mid, lo, hi = "average", float(t["d"].mean()), float(t["d"].min()), float(t["d"].max())
    else:
        key, mid = "scenario", float(t.iloc[-1]["d"])
        lo, hi = mid * (1 - b), mid * (1 + b)
    g = 1 + change_pct / 100
    units = [x * days * g for x in (lo, mid, hi)]
    cost, fixed, var = [np.nan] * 3, 0.0, np.nan
    if len(p):
        last = p.iloc[-1]
        fixed = sum(float(last[c]) for c in ("fixed_charge", "demand_charge") if c in last.index and pd.notna(last[c]))
        var = (float(last["cost"]) - fixed) / float(last["units"])
        cost = [fixed + x * var for x in units]
    return {"month": str(tp), "method": key, "ref": ref, "n_months": len(t),
            "units_low": units[0], "units_mid": units[1], "units_high": units[2],
            "bill_low": cost[0], "bill_mid": cost[1], "bill_high": cost[2],
            "fixed_held": fixed, "var_per_unit": var}


def project_series(res, horizon, change_pct=0.0, band_pct=10.0):
    """Next `horizon` (1 to 12) months after the latest bill month."""
    horizon = int(max(1, min(12, horizon)))
    t, p = _tables(res["usage"])
    if t.empty:
        return pd.DataFrame()
    start = pd.Period(t["month"].iloc[-1], freq="M")
    return pd.DataFrame([project_one(t, p, start + i, change_pct, band_pct) for i in range(1, horizon + 1)])


def backtest(res, max_tests=6, band_pct=10.0):
    """Replay the method on the last months: project each from earlier months only, compare with actual."""
    t, p = _tables(res["usage"])
    rows = []
    for i in range(len(t) - 1, 1, -1):
        if len(rows) >= max_tests:
            break
        m = t.iloc[i]["month"]
        r = project_one(t.iloc[:i], p[p["month"] < m], m, 0.0, band_pct)
        act_u = float(t.iloc[i]["units"])
        act_c = float(t.iloc[i]["cost"]) if pd.notna(t.iloc[i]["cost"]) else np.nan
        rows.append({"month": m, "method": r["method"], "predicted_units": r["units_mid"], "actual_units": act_u,
                     "units_error_pct": (r["units_mid"] - act_u) / act_u * 100,
                     "in_range": bool(r["units_low"] <= act_u <= r["units_high"]),
                     "predicted_bill": r["bill_mid"], "actual_bill": act_c,
                     "bill_error_pct": (r["bill_mid"] - act_c) / act_c * 100 if pd.notna(act_c) and act_c else np.nan})
    if not rows:
        return {"n_tests": 0, "rows": pd.DataFrame(),
                "note": "Back-test needs at least 3 months of bills (2 to project from, 1 to check against)."}
    d = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)
    mu = float(d["units_error_pct"].abs().mean())
    mb = float(d["bill_error_pct"].abs().mean()) if d["bill_error_pct"].notna().any() else np.nan
    worst = mb if pd.notna(mb) else mu
    grade = "Good" if worst <= GOOD else "Fair" if worst <= FAIR else "Weak"
    note = (f"Tested on {len(d)} past month(s), projecting each from the months before it. "
            "With under 13 months of history the same-month method cannot be tested, so this checks the "
            "average-of-months method. Grade is a rule of thumb: average error up to "
            f"{GOOD:.0f}% good, up to {FAIR:.0f}% fair, above that weak.")
    return {"n_tests": len(d), "rows": d, "mape_units": mu, "mape_bill": mb,
            "in_range_pct": float(d["in_range"].mean() * 100), "grade": grade, "note": note}


def method_summary(proj):
    if proj is None or proj.empty:
        return ""
    ms = proj["method"].map(METHOD_LABEL).unique().tolist()
    return "; ".join(ms)


def make_projection_chart(res, proj, unit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t, _ = _tables(res["usage"])
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.bar(t["month"], t["units"], color="#1f4e79", label="Actual")
    ax.plot(proj["month"], proj["units_mid"], marker="o", color="#c0504d", label="Projected")
    ax.fill_between(proj["month"], proj["units_low"], proj["units_high"], color="#c0504d", alpha=0.2, label="Range")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_ylabel(unit, fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf
