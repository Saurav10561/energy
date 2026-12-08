"""
projection.py - month-by-month consumption and bill projections, plus a back-test of the method.

All numbers are calculated here (no AI). Several simple methods are replayed on the months you
already have (hide a month, project it from the earlier months, compare with the actual); the one
with the lowest average error is used for the projection. Because it is picked on the same months
it is scored on, the reported error is slightly optimistic, and the report says so.
"""
import io
import numpy as np
import pandas as pd

METHOD_LABEL = {"same_month": "Same month in the bills (seasonal)", "average": "Average of all loaded months",
                "recent": "Average of the last 3 months", "latest": "Latest month repeated",
                "scenario": "Scenario (little history)"}
PREFER = ["recent", "latest", "average", "same_month"]      # tie-break order
GOOD, FAIR = 10.0, 20.0                                      # rule-of-thumb average-error limits in %


def _tables(u):
    t = u[u["units"] > 0].copy().sort_values("month")
    t["d"] = t["units"] / t["days"]
    return t, t[t["cost"].notna()]


SEASONAL_SWING = 1.25     # highest / lowest daily use that counts as a seasonal pattern
MIN_BACKTESTS = 2         # rank_methods() needs at least this many replayed months per method
SAME_MONTH_MIN_MONTHS = 12 + MIN_BACKTESTS   # same-month needs a full year behind each test month: 14 months for 2 tests


def seasonal_applies(t):
    """12 months covering every calendar month with a clear swing: repeat each month's own level."""
    if len(t) < 12 or t["month"].str[5:7].nunique() < 12:
        return False
    lo = float(t["d"].min())
    return lo > 0 and float(t["d"].max()) / lo >= SEASONAL_SWING


def _level(t, tp, method, band):
    """(mid, lo, hi, ref) of DAILY use for `method`, or None if the method cannot be applied."""
    b = band / 100
    if method == "same_month":
        same = t[t["month"].str[5:7] == f"{tp.month:02d}"]
        if not len(same):
            return None
        mid = float(same.iloc[-1]["d"])
        return mid, mid * (1 - b), mid * (1 + b), same.iloc[-1]["month"]
    if method == "average":
        return float(t["d"].mean()), float(t["d"].min()), float(t["d"].max()), ""
    if method == "recent":
        r = t["d"].iloc[-3:]
        if len(r) < 3:
            return None
        return float(r.mean()), float(r.min()), float(r.max()), ""
    mid = float(t.iloc[-1]["d"])                              # latest
    return mid, mid * (1 - b), mid * (1 + b), ""


def _replay(t, p, method, band, max_tests):
    rows = []
    for i in range(len(t) - 1, 1, -1):
        if len(rows) >= max_tests:
            break
        m = t.iloc[i]["month"]
        r = project_one(t.iloc[:i], p[p["month"] < m], m, 0.0, band, method=method, _strict=True)
        if r is None:
            continue
        act_u = float(t.iloc[i]["units"])
        act_c = float(t.iloc[i]["cost"]) if pd.notna(t.iloc[i]["cost"]) else np.nan
        rows.append({"month": m, "method": method, "predicted_units": r["units_mid"], "actual_units": act_u,
                     "units_error_pct": (r["units_mid"] - act_u) / act_u * 100,
                     "in_range": bool(r["units_low"] <= act_u <= r["units_high"]),
                     "predicted_bill": r["bill_mid"], "actual_bill": act_c,
                     "bill_error_pct": (r["bill_mid"] - act_c) / act_c * 100 if pd.notna(act_c) and act_c else np.nan})
    return rows


def rank_methods(t, p, band=10.0, max_tests=6):
    """-> list of (method, average units error %, tests), best first. Empty if fewer than 3 months."""
    if len(t) < 3:
        return []
    out = []
    for m in PREFER:
        rows = _replay(t, p, m, band, max_tests)
        if len(rows) >= MIN_BACKTESTS:
            out.append((m, float(np.mean([abs(r["units_error_pct"]) for r in rows])), len(rows)))
    return sorted(out, key=lambda x: (round(x[1], 6), PREFER.index(x[0])))


def project_one(t, p, month, change_pct=0.0, band_pct=10.0, method=None, ranking=None, _strict=False):
    tp = pd.Period(str(month), freq="M")
    days = tp.days_in_month
    lev, key = None, method
    if method is None:                                        # pick the best method that applies to this month
        ranking = ranking if ranking is not None else rank_methods(t, p, band_pct)
        for m in [r[0] for r in ranking] + ["recent", "latest"]:
            lev = _level(t, tp, m, band_pct)
            if lev:
                key = m
                break
    else:
        lev = _level(t, tp, method, band_pct)
    if lev is None:
        if _strict:
            return None
        key, lev = "latest", _level(t, tp, "latest", band_pct)
    if len(t) < 3:
        key = "scenario"
    mid, lo, hi, ref = lev
    g = 1 + change_pct / 100
    units = [x * days * g for x in (lo, mid, hi)]
    cost, fixed, var = [np.nan] * 3, 0.0, np.nan
    if len(p):
        last = p.iloc[-1]
        fixed = sum(float(last[c]) for c in ("fixed_charge", "demand_charge") if c in last.index and pd.notna(last[c]))
        var = (float(last["cost"]) - fixed) / float(last["units"])
        same = p[p["month"].str[5:7] == f"{tp.month:02d}"]
        if key == "same_month" and len(same) and "demand_charge" in same.columns and pd.notna(same.iloc[-1]["demand_charge"]):
            old = last.get("demand_charge")
            fixed += float(same.iloc[-1]["demand_charge"]) - (float(old) if pd.notna(old) else 0.0)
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
    ranking = rank_methods(t, p, band_pct)
    if seasonal_applies(t):        # use the same month of the year, not a flat repeat of the latest month
        ranking = [("same_month", 0.0, 0)] + ranking
    start = pd.Period(t["month"].iloc[-1], freq="M")
    return pd.DataFrame([project_one(t, p, start + i, change_pct, band_pct, ranking=ranking)
                         for i in range(1, horizon + 1)])


def backtest(res, max_tests=6, band_pct=10.0):
    """Replay every method on the last months; report the best one and how all of them scored."""
    t, p = _tables(res["usage"])
    ranking = rank_methods(t, p, band_pct, max_tests)
    if not ranking:
        return {"n_tests": 0, "rows": pd.DataFrame(), "comparison": "",
                "note": "Back-test needs at least 3 months of bills (2 to project from, 1 to check against)."}
    seasonal = seasonal_applies(t)
    sm_rows = _replay(t, p, "same_month", band_pct, max_tests) if seasonal else []
    sm_tested = len(sm_rows) >= MIN_BACKTESTS
    # when the projection uses same-month (seasonal) and it CAN be tested, grade that method, not the best flat one
    best = "same_month" if (seasonal and sm_tested) else ranking[0][0]
    d = pd.DataFrame(_replay(t, p, best, band_pct, max_tests)).sort_values("month").reset_index(drop=True)
    mu = float(d["units_error_pct"].abs().mean())
    bills = d["bill_error_pct"].dropna()
    mb = float(bills.abs().mean()) if len(bills) >= 3 else np.nan
    worst = max(mu, mb) if pd.notna(mb) else mu
    grade = "Good" if worst <= GOOD else "Fair" if worst <= FAIR else "Weak"
    comp = "; ".join(f"{METHOD_LABEL[m]} {e:.1f}%" for m, e, _ in ranking)
    note = (f"Tested on {len(d)} past month(s): each is projected from the months before it and compared with "
            f"the actual. Methods compared (average error on units): {comp}. The best "
            "one is used. It was chosen on the same months it is scored on, so the score is slightly optimistic. "
            f"Same-month needs {SAME_MONTH_MIN_MONTHS} or more months of bills to be tested (a full year behind each of "
            f"{MIN_BACKTESTS} test months). Grade is a rule of thumb: average error up to "
            f"{GOOD:.0f}% good, up to {FAIR:.0f}% fair, above that weak.")
    if seasonal and not sm_tested:
        n = len(t)
        flat = f"{ranking[0][1]:.0f}%"
        note = ("Usage swings with the season (highest month "
                f"{t['d'].max() / t['d'].min():.1f} times the lowest), so each projected month repeats the same month "
                f"in the bills. This review has {n} months of bills. Testing the same-month method needs a full year "
                f"behind each test month and at least {MIN_BACKTESTS} test months, so {SAME_MONTH_MIN_MONTHS} months "
                f"of bills; {n} allow only {len(sm_rows)}. No grade is given. "
                f"For comparison, repeating the latest month scored {flat} average error on the last "
                f"{len(d)} months, but it would miss the seasonal swing. Treat the projection as a seasonal planning "
                "figure and update it when next year's bills arrive.")
        return {"n_tests": len(d), "rows": d, "mape_units": mu, "mape_bill": mb,
                "in_range_pct": float(d["in_range"].mean() * 100), "grade": "Not graded", "selected": "same_month",
                "seasonal": True, "comparison": comp, "note": note, "n_months": n,
                "same_month_tests": len(sm_rows), "same_month_needs": SAME_MONTH_MIN_MONTHS}
    return {"n_tests": len(d), "rows": d, "mape_units": mu, "mape_bill": mb,
            "in_range_pct": float(d["in_range"].mean() * 100), "grade": grade, "selected": best,
            "comparison": comp, "note": note, "n_months": len(t)}


def method_summary(proj):
    if proj is None or proj.empty:
        return ""
    return "; ".join(proj["method"].map(METHOD_LABEL).unique().tolist())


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
