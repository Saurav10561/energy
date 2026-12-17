"""
us_tools.py - analyses that US commercial and industrial energy auditors and bill reviewers rely on.

Everything is arithmetic on the client's own bills (plus clearly labelled preparer inputs). Nothing calls an AI
model. The functions are pure so they can be tested; render_us_tools() is the Streamlit layer on top.

Works for any market that bills kWh and demand (kW or kVA), so the app also offers it outside the US.

Conventions
  * res["usage"] rows: month, units (kWh), max_demand_kva (recorded demand in the bill's demand unit, kW in the
    US), billed_demand, demand_charge, energy_charge, cost, days, ...
  * Ratchet: billing demand is never below `ratchet_pct` of the highest recorded demand in the previous 11 months
    (a common US tariff clause; each utility defines its own, so the preparer enters it).
"""
import io
import re

import numpy as np
import pandas as pd

import energy_core as EC
import us_knowledge as USK

KBTU_PER_KWH = 3.412
SQFT_PER_SQM = 10.7639
RATCHET_WINDOW = EC.RATCHET_WINDOW


def _num(x):
    return pd.to_numeric(x, errors="coerce")


def _f(v, default=np.nan):
    try:
        v = float(v)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------ demand and ratchet
def billing_demand(recorded, ratchet_pct=0.0, min_kw=0.0, window=RATCHET_WINDOW, history_floor=None):
    """Billing demand for each month. `recorded` is chronological. The ratchet looks at the previous `window`
    months of recorded demand in the list; `history_floor` (optional list, same length) overrides it so a
    what-if can keep the OLD ratchet while recorded demand falls."""
    rec = [_f(x, 0.0) for x in recorded]
    out = []
    for i, r in enumerate(rec):
        if history_floor is not None:
            floor = history_floor[i]
        else:
            prior = rec[max(0, i - window):i]
            floor = ratchet_pct / 100.0 * max(prior) if (prior and ratchet_pct) else 0.0
        out.append(max(r, floor, min_kw))
    return out


def demand_kpis(u):
    """Demand-charge picture from the monthly bills. Returns dict(ok, table, ...)."""
    d = u[u["max_demand_kva"].notna()].copy() if "max_demand_kva" in u.columns else pd.DataFrame()
    if d.empty:
        return {"ok": False, "msg": "No demand readings in the bills. Enter the recorded demand (kW) for each month."}
    d = d.sort_values("month")
    hours = d["days"] * 24 if "days" in d.columns else 730.0
    d["avg_kw"] = d["units"] / hours
    d["load_factor"] = d["avg_kw"] / d["max_demand_kva"] * 100
    bill_kw = d["billed_demand"].fillna(d["max_demand_kva"]) if "billed_demand" in d.columns else d["max_demand_kva"]
    d["billed_kw"] = bill_kw
    out = {"ok": True, "n": len(d), "peak": float(d["max_demand_kva"].max()),
           "avg_load_factor": float(d["load_factor"].mean())}
    dc = d[d["demand_charge"].notna() & d["cost"].notna()] if "demand_charge" in d.columns else d.iloc[0:0]
    if len(dc) and dc["cost"].sum() > 0:
        out["demand_share"] = float(dc["demand_charge"].sum() / dc["cost"].sum() * 100)
        out["demand_charge_year"] = float(dc["demand_charge"].mean() * 12)
        kw_sum = float(dc["billed_kw"].sum())
        if kw_sum > 0:
            out["eff_rate"] = float(dc["demand_charge"].sum() / kw_sum)
    ec = d[d["energy_charge"].notna() & (d["units"] > 0)] if "energy_charge" in d.columns else d.iloc[0:0]
    if len(ec):
        out["energy_only_rate"] = float(ec["energy_charge"].sum() / ec["units"].sum())
    allin = d[d["cost"].notna() & (d["units"] > 0)]
    if len(allin):
        out["all_in_rate"] = float(allin["cost"].sum() / allin["units"].sum())
    tcols = ["month", "units", "max_demand_kva", "billed_kw", "load_factor"]
    if "demand_charge" in d.columns:
        tcols.append("demand_charge")
    out["table"] = d[tcols].rename(columns={"units": "kWh", "max_demand_kva": "recorded_kW"})
    return out


def peak_shave_table(u, rate, ratchet_pct=0.0, min_kw=0.0, cuts_pct=(5, 10, 15, 20, 30)):
    """Yearly saving from cutting recorded demand by a % in every month.
    first_year keeps the old ratchet floor (past peaks still count); steady_state lets the ratchet reset."""
    d = u[u["max_demand_kva"].notna()].sort_values("month")
    if d.empty or not rate or rate <= 0:
        return pd.DataFrame()
    rec = list(d["max_demand_kva"].astype(float))
    base = billing_demand(rec, ratchet_pct, min_kw)
    old_floor = [max(0.0, b - 0.0) for b in base]
    old_floor = [(ratchet_pct / 100.0 * max(rec[max(0, i - RATCHET_WINDOW):i]) if (i > 0 and ratchet_pct) else 0.0)
                 for i in range(len(rec))]
    rows = []
    for c in cuts_pct:
        new = [r * (1 - c / 100.0) for r in rec]
        first = billing_demand(new, ratchet_pct, min_kw, history_floor=old_floor)
        steady = billing_demand(new, ratchet_pct, min_kw)
        rows.append({"cut_pct": c, "avg_kw_removed": float(np.mean([r - n for r, n in zip(rec, new)])),
                     "saving_first_year": float(np.mean([b - n for b, n in zip(base, first)]) * rate * 12),
                     "saving_steady_state": float(np.mean([b - n for b, n in zip(base, steady)]) * rate * 12)})
    return pd.DataFrame(rows)


def battery_screen(kw_shave, hours, cost_per_kw, cost_per_kwh, demand_rate, reliability=0.8, om_pct=1.0):
    """Peak-shaving battery: demand-charge saving only (no arbitrage, no incentives). Screening, not a design."""
    kw_shave, hours = _f(kw_shave, 0.0), _f(hours, 0.0)
    if kw_shave <= 0 or demand_rate <= 0:
        return {"ok": False, "msg": "Enter the kW to shave and make sure the demand rate is known."}
    capex = kw_shave * _f(cost_per_kw, 0.0) + kw_shave * hours * _f(cost_per_kwh, 0.0)
    saving = kw_shave * demand_rate * 12 * reliability - capex * om_pct / 100.0
    res = {"ok": True, "capex": capex, "saving_year": saving, "kwh": kw_shave * hours,
           "gross_saving": kw_shave * demand_rate * 12 * reliability}
    res["payback_years"] = capex / saving if (capex > 0 and saving > 0) else np.nan
    return res


def demand_response(kw, payment_per_kw_year, reliability=0.8):
    kw, pay = _f(kw, 0.0), _f(payment_per_kw_year, 0.0)
    return {"yearly": kw * pay * reliability, "kw": kw}


# ------------------------------------------------------------ time of use
def tou_shift(u, shift_pct):
    """Value of moving `shift_pct` of on-peak kWh to off-peak, from the bill's own period kWh and rates."""
    need = ("on_peak_kwh", "off_peak_kwh", "on_peak_rate", "off_peak_rate")
    if not all(c in u.columns for c in need):
        return {"ok": False, "msg": "The bills need on-peak and off-peak kWh and rates."}
    d = u.dropna(subset=list(need))
    if d.empty:
        return {"ok": False, "msg": "No bill has on-peak and off-peak kWh and rates yet."}
    on, off = float(d["on_peak_kwh"].mean()), float(d["off_peak_kwh"].mean())
    mid = float(d["mid_peak_kwh"].fillna(0).mean()) if "mid_peak_kwh" in d.columns else 0.0
    ron, roff = float(d["on_peak_rate"].mean()), float(d["off_peak_rate"].mean())
    spread = ron - roff
    tot = on + off + mid
    return {"ok": True, "n": len(d), "on_kwh": on, "off_kwh": off, "on_share": on / tot * 100 if tot else np.nan,
            "on_rate": ron, "off_rate": roff, "spread": spread,
            "saving_year": max(0.0, on * shift_pct / 100.0 * spread * 12)}


# ------------------------------------------------------------ rate comparison
OFFER_COLS = ["offer", "customer_charge", "energy_rate", "rider_rate", "demand_rate", "ratchet_pct", "min_kw",
              "on_peak_rate", "off_peak_rate", "tier_kwh", "tier2_rate", "summer_months", "summer_energy_rate",
              "summer_demand_rate"]


def _months_set(txt):
    """'6-9', '6,7,8,9' or 'Jun-Sep' -> {6,7,8,9}. Empty -> empty set."""
    names = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                         "dec"], 1)}
    t = str(txt or "").strip().lower()
    if not t or t == "nan":
        return set()

    def one(x):
        x = x.strip()
        return int(x) if x.isdigit() else names.get(x[:3])
    out = set()
    for part in t.split(","):
        if "-" in part:
            a, b = [one(x) for x in part.split("-", 1)]
            if a and b:
                out |= set(range(a, b + 1)) if a <= b else set(range(a, 13)) | set(range(1, b + 1))
        elif one(part):
            out.add(one(part))
    return {m for m in out if m and 1 <= m <= 12}


def rate_compare(u, offers, tax_pct=0.0):
    """Annual cost of the client's own usage and demand under each rate in `offers`, against what they paid.

    Modelled: customer charge, flat energy rate, a two-block tier (first `tier_kwh` per month at the energy rate, the
    rest at `tier2_rate`), time-of-use energy (on_peak_rate / off_peak_rate applied to the bill's own on- and
    off-peak kWh), a summer season (summer_months with its own energy and demand rate), per-kWh riders, demand
    charges with a ratchet and a minimum, and tax.
    NOT modelled: more than two tiers, time-of-use or seasonal demand charges, summer time-of-use rates,
    real-time pricing, minimum bills, and taxes that apply to some lines only."""
    d = u[(u["units"] > 0)].sort_values("month")
    paid = d[d["cost"].notna()]
    if d.empty or paid.empty:
        return pd.DataFrame(), "Need months with kWh and a bill amount."
    actual = float(paid["cost"].mean() * 12)
    rec = list(d["max_demand_kva"].astype(float)) if "max_demand_kva" in d.columns and d["max_demand_kva"].notna().all() else None
    kwh = d["units"].astype(float).values
    mon = [int(str(m)[5:7]) for m in d["month"]]
    on_k = d["on_peak_kwh"].astype(float).values if "on_peak_kwh" in d.columns else np.full(len(d), np.nan)
    has_split = np.isfinite(on_k)
    avg_share = float(np.nansum(on_k[has_split]) / kwh[has_split].sum()) if has_split.any() else np.nan
    rows, notes = [], []
    for _, o in offers.iterrows():
        name = str(o.get("offer", "")).strip()
        if not name or name.lower() == "nan":
            continue
        g = lambda k, dflt=0.0: _f(o.get(k), dflt)
        cc, er, rr, dr = g("customer_charge"), g("energy_rate"), g("rider_rate"), g("demand_rate")
        rp, mk = g("ratchet_pct"), g("min_kw")
        onr, offr = _f(o.get("on_peak_rate")), _f(o.get("off_peak_rate"))
        t1, t2 = g("tier_kwh"), _f(o.get("tier2_rate"))
        summer = _months_set(o.get("summer_months"))
        s_er, s_dr = _f(o.get("summer_energy_rate")), _f(o.get("summer_demand_rate"))
        use_tou = np.isfinite(onr) and np.isfinite(offr)
        if use_tou and not np.isfinite(avg_share):
            notes.append(f"'{name}' has time-of-use rates but the bills do not split on-peak and off-peak kWh, so it "
                         "was skipped.")
            continue
        if (dr > 0 or (np.isfinite(s_dr) and s_dr > 0)) and rec is None:
            notes.append(f"'{name}' has a demand charge but some months have no recorded demand, so it was skipped.")
            continue
        bd = billing_demand(rec, rp, mk) if rec is not None else [0.0] * len(kwh)
        monthly = []
        for k, b, m, on in zip(kwh, bd, mon, on_k):
            in_summer = m in summer
            if use_tou:
                share_on = (on / k) if np.isfinite(on) else avg_share
                energy = k * (share_on * onr + (1 - share_on) * offr)
            else:
                base = s_er if (in_summer and np.isfinite(s_er)) else er
                if t1 > 0 and np.isfinite(t2):
                    energy = min(k, t1) * base + max(k - t1, 0.0) * t2
                else:
                    energy = k * base
            drate = s_dr if (in_summer and np.isfinite(s_dr)) else dr
            monthly.append((cc + energy + rr * k + drate * b) * (1 + tax_pct / 100.0))
        annual = float(np.mean(monthly) * 12)
        feats = [x for x, on_ in (("time-of-use", use_tou), ("tier", t1 > 0 and np.isfinite(t2)),
                                  ("summer", bool(summer)), ("ratchet", rp > 0)) if on_]
        rows.append({"rate": name, "modelled_annual_cost": annual, "vs_actual_paid": actual - annual,
                     "months_used": len(monthly), "features_modelled": ", ".join(feats) or "flat"})
    out = pd.DataFrame(rows)
    if len(out):
        out.attrs["actual_annual"] = actual
    return out, " ".join(notes)


# ------------------------------------------------------------ solar and net metering
def solar_netmetering(kwp, yield_kwh_per_kwp, cost_per_kwp, self_use_pct, import_value, export_credit,
                      incentive_pct=0.0, om_per_kwp_year=0.0, degradation_pct=0.5, life=25):
    kwp, yld = _f(kwp, 0.0), _f(yield_kwh_per_kwp, 0.0)
    if kwp <= 0 or yld <= 0:
        return {"ok": False, "msg": "Enter the system size and the yearly yield per kW."}
    gen = kwp * yld
    s = min(max(self_use_pct, 0.0), 100.0) / 100.0
    year1 = gen * s * import_value + gen * (1 - s) * export_credit - kwp * om_per_kwp_year
    capex = kwp * _f(cost_per_kwp, 0.0)
    net = capex * (1 - incentive_pct / 100.0)
    life_total = sum(year1 * (1 - degradation_pct / 100.0) ** y for y in range(int(life)))
    return {"ok": True, "gen": gen, "self_kwh": gen * s, "export_kwh": gen * (1 - s), "year1": year1,
            "capex": capex, "net_capex": net, "payback_years": net / year1 if (net > 0 and year1 > 0) else np.nan,
            "lifetime_saving": life_total - net if net > 0 else life_total}


# ------------------------------------------------------------ benchmarking
def eui(annual_kwh, area, area_unit="sq ft", annual_cost=None, ref_kbtu_per_sqft=0.0):
    """Electricity-only energy use intensity. kBtu per sq ft per year is the US convention; kWh per sq m is global."""
    if not annual_kwh or not area or area <= 0:
        return {"ok": False, "msg": "Enter the floor area."}
    sqft = area * (SQFT_PER_SQM if str(area_unit).startswith("sq m") else 1.0)
    sqm = sqft / SQFT_PER_SQM
    out = {"ok": True, "kbtu_per_sqft": annual_kwh * KBTU_PER_KWH / sqft, "kwh_per_sqm": annual_kwh / sqm,
           "kwh_per_sqft": annual_kwh / sqft}
    if annual_cost:
        out["cost_per_sqft"] = annual_cost / sqft
    if ref_kbtu_per_sqft and ref_kbtu_per_sqft > 0:
        out["vs_ref_pct"] = (out["kbtu_per_sqft"] / ref_kbtu_per_sqft - 1) * 100
        out["excess_kwh"] = max(0.0, (out["kbtu_per_sqft"] - ref_kbtu_per_sqft) * sqft / KBTU_PER_KWH)
    return out


def portfolio_manager_rows(df):
    """Monthly electricity rows in the column ORDER of ENERGY STAR Portfolio Manager's single-meter spreadsheet:
    Start Date, End Date, Usage/Quantity, Cost (optional), Estimation. Portfolio Manager says its own downloaded
    template must not be reformatted, and the units (kWh (thousand Watt-hours)) are set on the meter, not in the
    file. So these rows are meant to be PASTED as values into that template, not uploaded as this file."""
    rows = []
    for _, r in df.sort_values("month").iterrows():
        kwh = _f(r.get("kwh"))
        if not kwh > 0:
            kwh = _f(r.get("units"))
        if not kwh > 0:
            continue
        p = pd.Period(r["month"])
        cost = _f(r.get("amount"), _f(r.get("gross_amount")))
        rows.append({"Start Date": p.start_time.strftime("%m/%d/%Y"), "End Date": p.end_time.strftime("%m/%d/%Y"),
                     "Usage/Quantity": round(kwh, 1), "Cost": round(cost, 2) if np.isfinite(cost) else None,
                     "Estimation": "No"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ bill audit
ENERGY_PARTS = ("energy_charge", "fixed_charge", "demand_charge", "wheeling_charge", "tod_charge", "fuel_adjustment",
                "grid_support_charge", "excess_demand", "pf_adjustment", "tcs")


def bill_audit(df, items, pf_floor=0.90, tol_energy=0.05, tol_demand=0.03, tol_total=0.01):
    """Arithmetic checks on each bill, the kind a utility-bill auditor runs before claiming a refund.
    Returns a list of dicts: level (RED/AMBER/INFO), month, msg. Every message says what to check.
    Billed demand above recorded demand is first tested against a power-factor clause and a ratchet inferred from the
    bills themselves; months they explain are grouped into one finding instead of one flag per month."""
    out = []
    df = df.sort_values("month")
    rules = USK.infer_billing_rules(df)
    req = rules["pf_required"]
    rmonths = set(rules["ratchet_months"])
    rates = df["demand_rate"].dropna() if "demand_rate" in df.columns else []
    drate = float(rates.iloc[-1]) if len(rates) else 0.0
    pf_rows, ratchet_rows = [], []
    for _, r in df.iterrows():
        m = r["month"]
        g = lambda k: _f(r.get(k))
        kwh, ec, er = g("kwh"), g("energy_charge"), g("energy_rate")
        if not kwh > 0:
            kwh = g("units")
        if ec > 0 and er > 0 and kwh > 0:
            exp = er * kwh
            diff = (ec - exp) / exp
            if abs(diff) > tol_energy:
                out.append(dict(level="AMBER", month=m, msg=(
                    f"Energy charge {ec:,.0f} is {diff:+.0%} against {er:g} x {kwh:,.0f} kWh = {exp:,.0f}. Tiers, "
                    "seasons or time-of-use periods can explain this; if the rate schedule has a single rate, ask "
                    "the utility to explain it.")))
        dc, dr = g("demand_charge"), g("demand_rate")
        bd = g("billed_demand")
        rec = g("max_demand_kva") if "max_demand_kva" in r.index else g("max_demand")
        base = bd if bd > 0 else rec
        if dc > 0 and dr > 0 and base > 0:
            exp = dr * base
            diff = (dc - exp) / exp
            if abs(diff) > tol_demand:
                out.append(dict(level="RED" if diff > 0 else "AMBER", month=m, msg=(
                    f"Demand charge {dc:,.0f} is {diff:+.0%} against {dr:g} x {base:,.1f} = {exp:,.0f}. Check the "
                    "billing demand, the rate, and any seasonal or tiered demand rates.")))
        pf, pfa = g("power_factor"), g("pf_adjustment")
        pf = pf / 100 if pf > 1.5 else pf
        pf_explained = False
        if bd > 0 and rec > 0:
            if bd < rec * 0.99:
                out.append(dict(level="AMBER", month=m, msg=(
                    f"Billed demand {bd:,.1f} is below recorded demand {rec:,.1f}. This is unusual; check which "
                    "reading is which, or whether a demand cap or special contract applies.")))
            elif bd > rec * 1.005:
                if req > 0 and 0 < pf < req and abs(bd - rec * req / pf) <= 0.006 * bd:
                    pf_explained = True
                    pf_rows.append((m, rec, bd))
                elif m in rmonths:
                    ratchet_rows.append((m, rec, bd))
                elif bd > rec * 1.05:
                    out.append(dict(level="INFO", month=m, msg=(
                        f"Billed demand {bd:,.1f} is above recorded demand {rec:,.1f}. A ratchet or minimum-demand clause "
                        "may explain it; confirm that your rate schedule has such a clause and that the earlier peak it "
                        "refers to is real.")))
        tot = g("gross_amount") if np.isfinite(g("gross_amount")) else g("total_current_charges")
        parts = [g(k) for k in list(items) if np.isfinite(g(k))]
        if np.isfinite(tot) and tot > 0 and len(parts) >= 3:
            s_ = sum(parts)
            if abs(s_ - tot) / tot > tol_total:
                out.append(dict(level="AMBER", month=m, msg=(
                    f"The line items add to {s_:,.0f} but the bill's total is {tot:,.0f} ({(s_ - tot) / tot:+.1%}). "
                    "A line item was missed, mis-read, or the bill has an adjustment we did not capture.")))
        if 0 < pf < pf_floor and not (np.isfinite(pfa) and pfa != 0) and not pf_explained and m not in rmonths:
            out.append(dict(level="INFO", month=m, msg=(
                f"Power factor was {pf:.2f} and no power-factor adjustment was billed. Check whether your rate has a "
                "power-factor clause; if it does, a penalty may be coming, and if it does not, low power factor can "
                "still raise kVA-based demand.")))
    if pf_rows:
        extra = sum(b - r for _, r, b in pf_rows)
        cost = f", about {extra * drate:,.0f} in demand charges" if drate > 0 else ""
        out.append(dict(level="AMBER", month=pf_rows[0][0], msg=(
            f"Power factor adjustment found in {len(pf_rows)} month(s) ({pf_rows[0][0]} to {pf_rows[-1][0]}): billed demand "
            f"equals recorded demand x {req:.2f} / power factor. That added {extra:,.0f} kW-months{cost}. The bills print "
            "no separate penalty line, so it is easy to miss. Confirm the clause in the rate schedule; the fix is "
            "power-factor correction.")))
    if ratchet_rows:
        extra = sum(b - r for _, r, b in ratchet_rows)
        pct = f" about {rules['ratchet_pct']:.0f}% of an earlier adjusted peak" if rules["ratchet_pct"] else " a floor"
        out.append(dict(level="INFO", month=ratchet_rows[0][0], msg=(
            f"Billed demand was held at {rules['ratchet_floor']:,.1f} in {len(ratchet_rows)} month(s) "
            f"({ratchet_rows[0][0]} to {ratchet_rows[-1][0]}) while recorded demand was lower: that is{pct}, the "
            "signature of a ratchet clause. Confirm the clause and its percentage in the rate schedule and find the "
            "peak that set it.")))
    # month-on-month energy price jumps
    d = df
    rate = (d["energy_charge"] / d["kwh"].where(d["kwh"] > 0, d["units"])) if "energy_charge" in d.columns else None
    if rate is not None and rate.notna().sum() >= 2:
        pc = rate.pct_change()
        printed = d["energy_rate"].astype(float) if "energy_rate" in d.columns else None
        for i in pc.index[pc.abs() > 0.15]:
            if printed is not None:
                j = d.index.get_loc(i)
                if j > 0:
                    a_, b_ = printed.iloc[j - 1], printed.iloc[j]
                    if pd.notna(a_) and pd.notna(b_) and a_ > 0 and abs(b_ / a_ - 1) > 0.01:
                        continue        # the printed energy rate itself changed: tariff change, already reported in the findings
            out.append(dict(level="INFO", month=d.loc[i, "month"],
                            msg=(f"Energy cost per kWh moved {pc[i]:+.0%} from the month before. Fuel adjustments, "
                                 "seasonal rates or tier boundaries are the usual causes.")))
    # a ratchet that the power-factor test did not already group (flat billed demand, no adjustment data)
    if not ratchet_rows and "max_demand_kva" in d.columns and "billed_demand" in d.columns:
        z = d[d["max_demand_kva"].notna() & d["billed_demand"].notna()]
        if len(z) >= 3:
            det = USK.detect_ratchet(z["max_demand_kva"], z["billed_demand"])
            if det["found"] and not any(x["msg"].startswith("Billed demand above recorded") for x in out):
                a_, b_ = z["month"].iloc[det["months"][0]], z["month"].iloc[det["months"][-1]]
                out.append(dict(level="INFO", month=a_, msg=(
                    f"Billed demand stayed at {det['floor']:,.1f} from {a_} to {b_} while recorded demand was lower. That is the "
                    f"signature of a {det['kind']} clause (the percentage and look-back period "
                    "are set by the rate schedule). Confirm the clause in the rate schedule and find the peak that set it.")))
    if "tax_on_sale" in df.columns and df["tax_on_sale"].fillna(0).gt(0).any():
        out.append(dict(level="INFO", month=str(df["month"].iloc[-1]), msg=(
            "The bills carry sales tax. If this site is a manufacturer, note that many states exempt a manufacturer's electricity when at least half of the meter's energy "
            "goes to production (see 'Sales tax and late fees').")))
    order = {"RED": 0, "AMBER": 1, "INFO": 2}
    out.sort(key=lambda x: (order[x["level"]], x["month"]))
    return out


# ------------------------------------------------------------ economics
def _irr(flows):
    lo, hi = -0.99, 10.0
    f = lambda r: sum(c / (1 + r) ** i for i, c in enumerate(flows))
    if f(lo) * f(hi) > 0:
        return np.nan
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def project_economics(cost, saving_year, life=15, discount_pct=7.0, escalation_pct=2.0, rebate=0.0,
                      tax_benefit_pct=0.0, om_year=0.0):
    """Simple payback, NPV, IRR and savings-to-investment ratio (SIR). Rebate and tax benefit reduce the net cost."""
    cost, saving = _f(cost, 0.0), _f(saving_year, 0.0)
    net = max(0.0, cost - _f(rebate, 0.0) - cost * tax_benefit_pct / 100.0)
    if net <= 0 or saving <= 0:
        return {"ok": False, "msg": "Enter a cost and a yearly saving above zero."}
    flows = [-net] + [(saving - om_year) * (1 + escalation_pct / 100.0) ** t for t in range(int(life))]
    r = discount_pct / 100.0
    pv = sum(c / (1 + r) ** i for i, c in enumerate(flows) if i > 0)
    return {"ok": True, "net_cost": net, "simple_payback_years": net / (saving - om_year) if saving > om_year else np.nan,
            "npv": pv - net, "irr": _irr(flows), "sir": pv / net}


# ------------------------------------------------------------ interval data (Green Button and meter exports)
def read_interval_csv(data):
    """Read a utility interval export (Green Button CSV or a meter download). Finds the header row even when the
    file starts with metadata lines. Returns a DataFrame."""
    text = data.decode("utf-8-sig", errors="replace") if isinstance(data, (bytes, bytearray)) else str(data)
    lines = text.splitlines()
    hdr = 0
    for i, ln in enumerate(lines[:60]):
        low = ln.lower()
        if ("kw" in low or "usage" in low or "value" in low or "demand" in low or "consumption" in low) and \
                any(k in low for k in ("date", "time", "start")) and ln.count(",") >= 1:
            hdr = i
            break
    return pd.read_csv(io.StringIO("\n".join(lines[hdr:])))


def parse_interval_us(raw):
    """-> (DataFrame[t, kw], note). Accepts kW demand columns or kWh-per-interval energy columns."""
    d = raw.copy()
    d.columns = [str(c).strip() for c in d.columns]
    low = {c: c.lower() for c in d.columns}
    tcands = [c for c in d.columns if any(k in low[c] for k in ("start", "timestamp", "date/time", "datetime"))]
    tcands += [c for c in d.columns if any(k in low[c] for k in ("date", "time")) and c not in tcands]
    if not tcands:
        raise ValueError("No date/time column found.")
    t, tinfo = EC.parse_times(d[tcands[0]])
    if tcands[0] != tcands[-1] and t.notna().mean() < 0.5 and len(tcands) > 1:
        t, tinfo = EC.parse_times(d[tcands[0]].astype(str) + " " + d[tcands[1]].astype(str))
    lost = f" {tinfo['dropped']} reading(s) with an unreadable date were left out." if tinfo["dropped"] else ""
    kw_c = [c for c in d.columns if re.search(r"\bkw\b|demand", low[c]) and "kwh" not in low[c]]
    kwh_c = [c for c in d.columns if "kwh" in low[c] or re.search(r"usage|consumption|value", low[c])]
    note = ""
    if kw_c:
        v, note = _num(d[kw_c[0]]), f"Using '{kw_c[0]}' as kW demand ({tinfo['order']} dates).{lost}"
        kw = v
    elif kwh_c:
        e = _num(d[kwh_c[0]])
        x = pd.DataFrame({"t": t, "e": e}).dropna().sort_values("t")
        if len(x) < 3:
            raise ValueError("Too few readings.")
        mins = x["t"].diff().dt.total_seconds().median() / 60
        if not mins or mins <= 0:
            raise ValueError("Could not work out the interval length.")
        x["kw"] = x["e"] * 60.0 / mins
        return x[["t", "kw"]].reset_index(drop=True), (
            f"Using '{kwh_c[0]}' as energy per {mins:.0f}-minute interval and converting it to kW ({tinfo['order']} dates).{lost}")
    else:
        raise ValueError("No kW or kWh column found.")
    x = pd.DataFrame({"t": t, "kw": kw}).dropna().sort_values("t")
    return x.reset_index(drop=True), note


def window_demand(x, minutes=15):
    """Average kW over the utility's demand interval (15 minutes is common; check the tariff)."""
    if minutes <= 0 or x.empty:
        return x
    y = x.set_index("t")["kw"].resample(f"{int(minutes)}min").mean().dropna()
    return y.reset_index()


# ------------------------------------------------------------ reference text
AUDIT_LEVELS = [
    ("Bill-based desk review (this report)",
     "Analysis of utility bills and any interval data. No site visit. It finds cost drivers and screening "
     "opportunities, and tells you what to measure next."),
    ("ASHRAE Level 1 (walk-through)",
     "Adds a site walk-through to the bill analysis, with low-cost and no-cost measures and a list of capital "
     "measures worth a closer look."),
    ("ASHRAE Level 2 (energy survey and analysis)",
     "Adds detailed end-use breakdown, measurements and engineering calculations for each measure, with costs and "
     "savings good enough for budgeting."),
    ("ASHRAE Level 3 (investment-grade)",
     "Detailed analysis of capital-intensive measures, often with metering or simulation, to support a financing "
     "decision."),
]

PROGRAM_CHECKLIST = [
    "Utility rebates and incentive programmes (lighting, HVAC, motors and drives, compressed air, custom projects). "
    "Many require pre-approval before purchase.",
    "State and local incentives: search the DSIRE database (dsireusa.org) for the site's state.",
    "Utility demand-response and curtailment programmes, and any time-of-use or interruptible rate options.",
    "Federal tax law (as of December 2026, confirm with a tax adviser): the Section 179D deduction ends for property "
    "whose construction begins after 30 June 2026. The Section 48E investment credit for solar and wind ends for "
    "facilities placed in service after 31 December 2027, unless construction began by early July 2026. Other "
    "technologies, such as storage, keep the credit with a phase-down starting after 2033. Eligibility rules and "
    "guidance keep changing.",
    "US DOE Industrial Assessment Centers offer no-cost energy assessments to eligible small and mid-sized "
    "manufacturers. Check eligibility.",
    "Financing: on-bill financing, PACE (where the local government offers it), energy-service agreements.",
    "Benchmarking rules: some cities and states require building energy benchmarking or performance standards. "
    "Check the site's jurisdiction.",
    "ENERGY STAR Portfolio Manager: benchmark the building and track savings; eligible building types can earn a score.",
    "Energy management system: ISO 50001 gives a structure for keeping savings once they are found.",
] + USK.US_CHECKLIST


# ============================================================ Streamlit layer
US_SECTIONS = ["Bill audit (error check)", "Demand charges and peak shaving", "Time-of-use shifting",
               "Rate schedule comparison", "Solar, net metering and storage", "Interval data (Green Button, 15-minute)",
               "Building benchmark (EUI) and ENERGY STAR export", "Project economics and incentives",
               "Bill recreation (rate structure)", "Power factor and billing demand",
               "Ratchet, minimum demand and 4CP", "Sales tax and late fees", "Load factor and shift pattern",
               "Audit scope and programme checklist"]


def _pf_tail(res):
    """Say whether the bills carry the power factor penalty as its own line."""
    try:
        d_ = res.get("_df")
        if d_ is None:
            d_ = res.get("usage")
        if d_ is not None and "pf_adjustment" in d_.columns and float(d_["pf_adjustment"].fillna(0).clip(lower=0).sum()) > 0:
            return "The bills also show a separate power factor adjustment line; compare it with this table."
    except Exception:
        pass
    return "On these bills the penalty is applied through billed demand, not as a separate line."


def render_us_tools(res, cur="$", items=None, market="United States", area_unit="sq ft"):
    """Streamlit UI. Stores a short summary of each tool used in res['extra_sections'] (the PDF prints them)."""
    import streamlit as st
    ss = st.session_state
    store = ss.setdefault("us_sections", {})
    u = res["usage"].sort_values("month").reset_index(drop=True)
    params = res["params"]
    unit = res["unit"]
    dem_unit = "kW"
    if "demand_unit" in u.columns and u["demand_unit"].astype(str).str.lower().eq("kva").any():
        dem_unit = "kVA"
    annual_kwh = float(res.get("annual_units") or (u["units"].mean() * 12 if len(u) else 0.0))
    sec = st.selectbox("Open a tool", US_SECTIONS, key="us_section")

    def keep(title, paras, table=None):
        store[title] = {"title": title, "paras": [p for p in paras if p], "table": table}

    def money(x, d=0):
        return f"{cur}{x:,.{d}f}" if cur else f"{x:,.{d}f}"

    if sec == US_SECTIONS[0]:
        items = items or []
        pf_floor = st.number_input("Flag power factor below", min_value=0.5, max_value=1.0, value=0.90, step=0.01,
                                   key="us_pf_floor")
        fl = bill_audit(res["_df"] if "_df" in res else u, items, pf_floor=pf_floor)
        if not res.get("_manufacturing", True):
            fl = [x for x in fl if "exempt a manufacturer" not in x["msg"]]
        if not fl:
            st.success("No arithmetic inconsistencies found in the bills supplied.")
        for f in fl:
            {"RED": st.error, "AMBER": st.warning, "INFO": st.info}[f["level"]](f"{f['month']}: {f['msg']}")
        shown = fl[:15]
        keep("Bill audit", [(f"{sum(1 for x in fl if x['level'] != 'INFO')} item(s) flagged for follow-up with the utility"
                             + (f"; {sum(1 for x in fl if x['level'] == 'INFO')} further note(s) to confirm." if any(x['level'] == 'INFO' for x in fl) else ".")) if fl else
                            "No arithmetic inconsistencies were found in the bills supplied."] +
             [f"{f['month']}: {f['msg']}" for f in shown] +
             ([f"... and {len(fl) - len(shown)} more flag(s); see the Bill audit tool in the app."]
              if len(fl) > len(shown) else []))

    elif sec == US_SECTIONS[1]:
        k = demand_kpis(u)
        if not k["ok"]:
            st.info(k["msg"])
        else:
            a, b, c = st.columns(3)
            a.metric(f"Highest recorded ({dem_unit})", f"{k['peak']:,.1f}")
            b.metric("Average load factor", f"{k['avg_load_factor']:.0f}%")
            if "demand_share" in k:
                c.metric("Demand charges, share of bill", f"{k['demand_share']:.0f}%")
            lines = []
            if "eff_rate" in k and "energy_only_rate" in k and "all_in_rate" in k:
                lines.append(f"Energy charge alone is {money(k['energy_only_rate'], 4)} per kWh; the bill as a whole "
                             f"costs {money(k['all_in_rate'], 4)} per kWh, and demand charges average "
                             f"{money(k['eff_rate'], 2)} per {dem_unit} of billed demand.")
            for ln in lines:
                st.write(ln)
            st.dataframe(k["table"].round(2), hide_index=True)
            rate_default = float(params.get("demand_rate") or 0.0)
            c1, c2, c3 = st.columns(3)
            rate = c1.number_input(f"Demand rate ({cur or ''} per {dem_unit}-month)", min_value=0.0,
                                   value=rate_default, key="us_dem_rate")
            ratchet = c2.number_input("Ratchet: % of highest demand in the previous 11 months (0 = none)",
                                      min_value=0.0, max_value=100.0, value=0.0, key="us_ratchet",
                                      help="Check the rate schedule. Many utilities set a minimum billing demand from a past peak.")
            min_kw = c3.number_input(f"Minimum billing demand ({dem_unit})", min_value=0.0, value=0.0, key="us_min_kw")
            t = peak_shave_table(u, rate, ratchet, min_kw)
            paras = list(lines)
            if len(t):
                st.markdown("**What a sustained cut in peak demand is worth**")
                st.dataframe(t.round(1), hide_index=True)
                st.caption("first-year keeps today's ratchet floor from past peaks; steady-state lets the ratchet reset. "
                           "A real saving needs the cut in EVERY month, so confirm the cause of each peak first.")
                paras.append("A sustained 10% cut in recorded demand is worth about "
                             f"{money(float(t[t['cut_pct'] == 10]['saving_first_year'].iloc[0]))} in the first year and "
                             f"{money(float(t[t['cut_pct'] == 10]['saving_steady_state'].iloc[0]))} a year once any ratchet resets.")
                if len(u[u["max_demand_kva"].notna()]) < 12:
                    st.warning("Fewer than 12 months of demand are available, so the ratchet cannot be tested properly.")
                keep("Demand charges and peak shaving", paras, t.round(1))
            st.markdown("**Storage screening (demand-charge saving only)**")
            c1, c2, c3, c4 = st.columns(4)
            kw_s = c1.number_input(f"{dem_unit} to shave", min_value=0.0, value=0.0, key="us_b_kw")
            hrs = c2.number_input("Hours of storage", min_value=0.0, value=2.0, key="us_b_h")
            cpk = c3.number_input(f"Installed cost per {dem_unit}", min_value=0.0, value=0.0, key="us_b_ckw",
                                  help="Enter an installer quote; no default is assumed.")
            cpe = c4.number_input("Installed cost per kWh", min_value=0.0, value=0.0, key="us_b_ckwh")
            if kw_s > 0 and rate > 0:
                bs = battery_screen(kw_s, hrs, cpk, cpe, rate)
                if bs["ok"]:
                    st.write(f"Demand saving about **{money(bs['gross_saving'])}** a year (80% reliability allowed). "
                             + (f"Installed cost {money(bs['capex'])}; simple payback about "
                                f"**{bs['payback_years']:.1f} years**." if bs["capex"] > 0 and not np.isnan(bs["payback_years"])
                                else "Enter an installed cost to see payback."))
                    st.caption("Screening only. It ignores incentives, degradation and any energy arbitrage, and needs "
                               "15-minute interval data to confirm the peak can be shaved reliably.")
            st.markdown("**Demand response**")
            c1, c2 = st.columns(2)
            dr_kw = c1.number_input(f"Curtailable load ({dem_unit})", min_value=0.0, value=0.0, key="us_dr_kw")
            dr_pay = c2.number_input("Programme payment per kW-year", min_value=0.0, value=0.0, key="us_dr_pay",
                                     help="Take this from the utility or aggregator's offer.")
            if dr_kw > 0 and dr_pay > 0:
                d_ = demand_response(dr_kw, dr_pay)
                st.write(f"About **{money(d_['yearly'])}** a year at 80% performance. Check the programme's penalties "
                         "and the plant's tolerance for curtailment.")

    elif sec == US_SECTIONS[2]:
        shift = st.number_input("Share of on-peak kWh that could move off-peak (%)", min_value=0.0, max_value=100.0,
                                value=10.0, step=5.0, key="us_tou_shift")
        t = tou_shift(u, shift)
        if not t["ok"]:
            st.info(t["msg"] + " Read them from the bill, or add the columns on_peak_kwh, off_peak_kwh, on_peak_rate "
                    "and off_peak_rate in the first tab.")
        else:
            st.write(f"On-peak is {t['on_share']:.0f}% of kWh. On-peak costs {money(t['on_rate'], 4)} per kWh against "
                     f"{money(t['off_rate'], 4)} off-peak, a spread of {money(t['spread'], 4)}. Moving {shift:.0f}% of "
                     f"on-peak kWh is worth about **{money(t['saving_year'])}** a year.")
            st.caption("Energy charge only. Check the plant's shifts and process limits, and whether the rate also has "
                       "time-of-use demand charges.")
            keep("Time-of-use shifting", [f"On-peak is {t['on_share']:.0f}% of kWh; the on-peak to off-peak price spread "
                                           f"is {money(t['spread'], 4)} per kWh. Moving {shift:.0f}% of on-peak kWh is "
                                           f"worth about {money(t['saving_year'])} a year (assumption, validate against "
                                           "operations)."])

    elif sec == US_SECTIONS[3]:
        st.caption("Enter the rate you are on first (name it 'Current') to check the model reproduces your bills, then "
                   "alternatives. Leave a column empty if the rate does not use it. Modelled: customer charge, flat "
                   "energy, a two-block tier (tier_kwh, tier2_rate), time-of-use energy (on_peak_rate, off_peak_rate, "
                   "using your bills' on-peak and off-peak kWh), a summer season (summer_months such as 6-9, with its "
                   "own energy and demand rate), riders, demand with ratchet and minimum. Not modelled: more than "
                   "two tiers, time-of-use or seasonal demand charges, summer time-of-use rates, minimum bills.")
        seed = ss.get("us_offer_df", pd.DataFrame({c: ([""] * 2 if c in ("offer", "summer_months") else [np.nan] * 2)
                                                   for c in OFFER_COLS}).assign(offer=["Current", ""]))
        for c_ in OFFER_COLS:
            if c_ not in seed.columns:
                seed[c_] = np.nan
        off = st.data_editor(seed, num_rows="dynamic", key="us_offer_editor")
        ss["us_offer_df"] = off
        tax = st.number_input("Taxes and fees on the bill (%)", min_value=0.0, value=0.0, key="us_rate_tax")
        out, note = rate_compare(u, off, tax)
        if note:
            st.warning(note)
        if len(out):
            st.dataframe(out.round(0), hide_index=True)
            act = out.attrs.get("actual_annual")
            cur_row = out[out["rate"].str.lower().str.startswith("current")]
            paras = []
            if act and len(cur_row):
                gap = float(cur_row["modelled_annual_cost"].iloc[0]) / act - 1
                st.write(f"Model check: your current rate modelled at {money(float(cur_row['modelled_annual_cost'].iloc[0]))} "
                         f"against {money(act)} actually paid ({gap:+.1%}). If this gap is large, the model is missing "
                         "tiers, seasons, riders or time-of-use, and the comparison below is unreliable.")
                paras.append(f"Model check: current rate modelled within {gap:+.1%} of the amount actually paid.")
            best = out.sort_values("modelled_annual_cost").iloc[0]
            paras.append(f"Lowest modelled cost: {best['rate']} at {money(float(best['modelled_annual_cost']))} a year "
                         f"(features modelled: {best['features_modelled']}). Time-of-use or seasonal demand charges, more "
                         "than two tiers and minimum bills are not modelled.")
            keep("Rate schedule comparison", paras, out.round(0))
            st.caption("Before switching, confirm eligibility, minimum terms, exit fees and any rider not modelled here.")

    elif sec == US_SECTIONS[4]:
        c1, c2, c3 = st.columns(3)
        kwp = c1.number_input("System size (kW DC)", min_value=0.0, value=0.0, key="us_s_kw")
        yld = c2.number_input("Yearly yield (kWh per kW)", min_value=0.0, value=0.0, key="us_s_y",
                              help="From a PVWatts run (NREL) or the installer's proposal.")
        cpk = c3.number_input("Installed cost per kW", min_value=0.0, value=0.0, key="us_s_c",
                              help="Enter an installer quote; no default is assumed.")
        c1, c2, c3 = st.columns(3)
        self_use = c1.number_input("Share used on site (%)", min_value=0.0, max_value=100.0, value=90.0, key="us_s_self")
        try:
            from msme_suite import variable_rate
            vr_default = float(variable_rate(res))
        except Exception:
            vr_default = float("nan")
        imp_v = c2.number_input("Value of a kWh used on site", min_value=0.0, key="us_s_imp",
                                value=round(vr_default, 4) if np.isfinite(vr_default) else 0.0,
                                help="Defaults to the bill's variable rate (everything except demand and fixed charges): "
                                     "solar rarely lowers demand charges.")
        exp_c = c3.number_input("Export credit per kWh", min_value=0.0, value=0.0, key="us_s_exp",
                                help="Depends on the utility's net-metering or export-credit tariff.")
        c1, c2, c3 = st.columns(3)
        inc = c1.number_input("Incentives and tax benefit (% of cost)", min_value=0.0, max_value=100.0, value=0.0, key="us_s_inc",
                              help="Enter only what you have confirmed applies today.")
        om = c2.number_input("O&M per kW-year", min_value=0.0, value=0.0, key="us_s_om")
        deg = c3.number_input("Yearly degradation (%)", min_value=0.0, max_value=5.0, value=0.5, key="us_s_deg")
        s = solar_netmetering(kwp, yld, cpk, self_use, imp_v, exp_c, inc, om, deg)
        if not s["ok"]:
            st.info(s["msg"])
        else:
            st.write(f"Generation about **{s['gen']:,.0f} kWh** a year ({s['self_kwh']:,.0f} used on site, "
                     f"{s['export_kwh']:,.0f} exported). Year-1 value **{money(s['year1'])}**."
                     + (f" Net cost {money(s['net_capex'])}; simple payback about **{s['payback_years']:.1f} years**."
                        if s["net_capex"] > 0 and not np.isnan(s["payback_years"]) else " Enter a cost for payback."))
            st.caption("Value of on-site kWh uses the energy price you entered. Solar usually does not reduce demand "
                       "charges because the peak can occur when the sun is down; test with interval data.")
            keep("Solar and net metering screening",
                 [f"{kwp:g} kW system: about {s['gen']:,.0f} kWh a year; year-1 value {money(s['year1'])}"
                  + (f"; simple payback about {s['payback_years']:.1f} years on a net cost of {money(s['net_capex'])}."
                     if s["net_capex"] > 0 and not np.isnan(s["payback_years"]) else ".")
                  + " Inputs were entered by the preparer; demand-charge savings are not assumed."])

    elif sec == US_SECTIONS[5]:
        st.caption("Upload interval data: a Green Button CSV from the utility, or any CSV with a timestamp and a kW or "
                   "kWh column. The app converts kWh per interval to kW.")
        f = st.file_uploader("Interval CSV", type="csv", key="us_interval")
        win = st.selectbox("Utility demand interval (minutes)", [15, 30, 60, 5], key="us_win",
                           help="Check the rate schedule: the utility averages kW over this window to set demand.")
        if f is not None:
            try:
                from msme_suite import interval_report
                x, note = parse_interval_us(read_interval_csv(f.getvalue()))
                st.caption(note)
                xw = window_demand(x, win)
                r = interval_report(xw, float(params.get("demand_rate") or 0))
                a, b, c = st.columns(3)
                a.metric(f"Peak kW ({win}-min)", f"{r['max']:.1f}")
                b.metric("Average kW", f"{r['avg']:.1f}")
                c.metric("Load factor", f"{r['load_factor']:.0f}%")
                st.write(f"Baseload about **{r['baseload']:.1f} kW** ({r['baseload_share']:.0f}% of average). Peak at "
                         f"{r['peak_time']:%b %d %H:%M}.")
                st.bar_chart(r["hourly"])
                st.markdown("**If the highest readings were trimmed**")
                st.dataframe(r["shave"].round(1), hide_index=True)
                st.markdown("**Ten highest intervals**")
                st.dataframe(r["top10"], hide_index=True)
                keep("Interval data", [f"{len(xw):,} readings at {win}-minute demand. Peak {r['max']:.1f} kW at "
                                       f"{r['peak_time']:%b %d %H:%M}; average {r['avg']:.1f} kW; load factor "
                                       f"{r['load_factor']:.0f}%; baseload {r['baseload']:.1f} kW."], r["top10"])
            except Exception as e:
                st.error(f"Could not read the file: {e}")

    elif sec == US_SECTIONS[6]:
        c1, c2, c3 = st.columns(3)
        area = c1.number_input("Conditioned floor area", min_value=0.0, value=0.0, key="us_area")
        au = c2.selectbox("Area unit", ["sq ft", "sq m"], index=0 if area_unit == "sq ft" else 1, key="us_area_unit")
        ref = c3.number_input("Reference electric EUI (kBtu per sq ft per year)", min_value=0.0, value=0.0, key="us_ref",
                              help="Enter a value from ENERGY STAR Portfolio Manager, CBECS or a peer you trust. None assumed.")
        spend_y = float(res.get("annual_spend") or 0.0)
        e = eui(annual_kwh, area, au, spend_y or None, ref)
        if not e["ok"]:
            st.info(e["msg"])
        else:
            a, b, c = st.columns(3)
            a.metric("Electric EUI (kBtu/sq ft-yr)", f"{e['kbtu_per_sqft']:.1f}")
            b.metric("kWh per sq m per year", f"{e['kwh_per_sqm']:.0f}")
            if "cost_per_sqft" in e:
                c.metric("Cost per sq ft per year", money(e["cost_per_sqft"], 2))
            paras = [f"Electric EUI {e['kbtu_per_sqft']:.1f} kBtu per sq ft per year ({e['kwh_per_sqm']:.0f} kWh per sq m), "
                     "electricity only; other fuels are not included, so it is not a site or source EUI."]
            if "vs_ref_pct" in e:
                st.write(f"{e['vs_ref_pct']:+.0f}% against the reference you entered; the gap is about "
                         f"{e['excess_kwh']:,.0f} kWh a year.")
                paras.append(f"{e['vs_ref_pct']:+.0f}% against the reference value entered by the preparer.")
            st.caption("Electricity only. A fair comparison needs the building type, hours, climate and all fuels; "
                       "Portfolio Manager does this properly.")
            keep("Building benchmark (electric EUI)", paras)
        pm = portfolio_manager_rows(u)
        if len(pm):
            st.markdown("**ENERGY STAR Portfolio Manager meter entries (paste-ready)**")
            st.dataframe(pm, hide_index=True)
            st.download_button("Download rows to paste into Portfolio Manager (CSV)", pm.to_csv(index=False),
                               "portfolio_manager_rows.csv", "text/csv")
            st.caption("Do not upload this file directly. In Portfolio Manager, open the electric meter, download its "
                       "single-meter spreadsheet, paste these values into the matching columns without reformatting, "
                       "then upload that template. Set the meter's units to kWh (thousand Watt-hours). These are "
                       "calendar-month totals; if the bills run on other dates, use the real service dates, and "
                       "leave no gaps or overlaps between entries.")

    elif sec == US_SECTIONS[7]:
        c1, c2, c3 = st.columns(3)
        cost = c1.number_input("Project cost", min_value=0.0, value=0.0, key="us_e_cost")
        sav = c2.number_input("Yearly saving", min_value=0.0, value=0.0, key="us_e_sav")
        life = c3.number_input("Useful life (years)", min_value=1, max_value=40, value=15, key="us_e_life")
        c1, c2, c3 = st.columns(3)
        disc = c1.number_input("Discount rate (%)", min_value=0.0, max_value=30.0, value=7.0, key="us_e_disc")
        esc = c2.number_input("Energy price escalation (%/yr)", min_value=0.0, max_value=15.0, value=2.0, key="us_e_esc")
        reb = c3.number_input("Utility rebate", min_value=0.0, value=0.0, key="us_e_reb")
        c1, c2 = st.columns(2)
        tx = c1.number_input("Tax benefit (% of cost, confirmed only)", min_value=0.0, max_value=100.0, value=0.0, key="us_e_tax")
        omy = c2.number_input("Extra O&M per year", min_value=0.0, value=0.0, key="us_e_om")
        pe = project_economics(cost, sav, life, disc, esc, reb, tx, omy)
        if not pe["ok"]:
            st.info(pe["msg"])
        else:
            a, b, c, d_ = st.columns(4)
            a.metric("Net cost", money(pe["net_cost"]))
            b.metric("Simple payback", f"{pe['simple_payback_years']:.1f} yr")
            c.metric("NPV", money(pe["npv"]))
            d_.metric("SIR", f"{pe['sir']:.2f}")
            st.caption(f"IRR {pe['irr']:.1%}. SIR is the present value of savings divided by net cost; above 1 pays back "
                       "within the life at this discount rate. Inputs are the preparer's, so validate them.")
            keep("Project economics (example project)", [
                f"Net cost {money(pe['net_cost'])}; simple payback {pe['simple_payback_years']:.1f} years; NPV "
                f"{money(pe['npv'])}; SIR {pe['sir']:.2f} at a {disc:.1f}% discount rate over {int(life)} years. "
                "Inputs entered by the preparer."])

    elif sec == "Bill recreation (rate structure)":
        g = USK.GUIDE_EXAMPLE
        st.caption("Rebuild one bill from the rate schedule and the meter readings. If it matches, you have the right rate "
                   "structure; if not, either the wrong structure was used or the bill has an error (software cannot tell which). "
                   "Enter credits and refunds as negative rates or amounts.")
        ver = ss.setdefault("us_rc_ver", 0)
        if st.button("Load the guide's worked example (Fine Factories, Texas)", key="us_rc_load"):
            ss["us_rc_seed"] = g
            ss["us_rc_ver"] = ver + 1
            st.rerun()
        seed = ss.get("us_rc_seed")
        S = seed["structure"] if seed else {}
        fx = st.data_editor(pd.DataFrame(S.get("fixed") or [{"name": "", "amount": 0.0}]), num_rows="dynamic",
                            key=f"us_rc_fixed{ver}")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Energy blocks** (blank limit = all remaining kWh)")
            bl = st.data_editor(pd.DataFrame(S.get("blocks") or [{"name": "", "up_to_kwh": np.nan, "rate": 0.0}]),
                                num_rows="dynamic", key=f"us_rc_blocks{ver}")
            st.markdown("**Per-kWh charges and riders**")
            pk = st.data_editor(pd.DataFrame(S.get("per_kwh") or [{"name": "", "rate": 0.0}]), num_rows="dynamic",
                                key=f"us_rc_perkwh{ver}")
        with c2:
            st.markdown("**Per-kW (or kVA) charges and riders, on billed demand**")
            pw = st.data_editor(pd.DataFrame(S.get("per_kw") or [{"name": "", "rate": 0.0}]), num_rows="dynamic",
                                key=f"us_rc_perkw{ver}")
        c1, c2, c3, c4, c5 = st.columns(5)
        basis = c1.selectbox("Demand billed on", ["kW", "kVA", "none"], index=["kW", "kVA", "none"].index(S.get("pf_basis", "kW")),
                             key=f"us_rc_basis{ver}")
        req = c2.number_input("Minimum power factor", 0.0, 1.0, float(S.get("pf_required", 0.0) or 0.0), 0.01, key=f"us_rc_req{ver}")
        rat = c3.number_input("Ratchet %", 0.0, 100.0, float(S.get("ratchet_pct", 0.0) or 0.0), key=f"us_rc_rat{ver}")
        mind = c4.number_input("Minimum demand", 0.0, value=float(S.get("min_demand", 0.0) or 0.0), key=f"us_rc_min{ver}")
        taxp = c5.number_input("Tax %", 0.0, 100.0, float(S.get("tax_pct", 0.0) or 0.0), key=f"us_rc_tax{ver}")
        if seed:
            kwh_, kw_, pf_ = float(seed["kwh"]), float(seed["actual_kw"]), float(seed["pf"])
            hist = list(seed["history_adjusted"])
            actual = float(seed["printed_total"])
            st.caption(seed["title"])
        else:
            mths = list(u["month"])
            m_ = st.selectbox("Month to recreate", mths, index=len(mths) - 1, key="us_rc_month")
            r_ = u[u["month"] == m_].iloc[0]
            kwh_ = st.number_input("kWh", 0.0, value=float(r_["units"]), key="us_rc_kwh")
            kw_ = st.number_input("Recorded demand", 0.0, value=float(r_["max_demand_kva"]) if pd.notna(r_.get("max_demand_kva")) else 0.0,
                                  key="us_rc_kw")
            pfv = r_.get("power_factor")
            pf_ = st.number_input("Power factor", 0.0, 1.0, float(pfv) if pd.notna(pfv) and 0 < pfv <= 1 else 1.0, 0.01, key="us_rc_pf")
            i_ = mths.index(m_)
            prev = u.iloc[max(0, i_ - EC.RATCHET_WINDOW):i_]
            hist = [EC.pf_adjusted_demand(a_, b_ if pd.notna(b_) and 0 < b_ <= 1 else np.nan, req if basis == "kW" else 0.0)
                    for a_, b_ in zip(prev["max_demand_kva"].fillna(0), prev["power_factor"] if "power_factor" in prev.columns
                                      else [np.nan] * len(prev))]
            extra = st.number_input("Earlier peak (PF-adjusted demand) from before the first bill, 0 = none", 0.0, value=0.0,
                                    key="us_rc_extra")
            hist = ([extra] if extra > 0 else []) + hist
            actual = float(r_["cost"]) if pd.notna(r_.get("cost")) else float("nan")
        struct = {"fixed": [x for x in fx.to_dict("records") if str(x.get("name", "")).strip()],
                  "blocks": [x for x in bl.to_dict("records") if str(x.get("name", "")).strip()],
                  "per_kwh": [x for x in pk.to_dict("records") if str(x.get("name", "")).strip()],
                  "per_kw": [x for x in pw.to_dict("records") if str(x.get("name", "")).strip()],
                  "pf_basis": basis, "pf_required": req, "ratchet_pct": rat, "min_demand": mind, "tax_pct": taxp}
        if any(struct[k] for k in ("fixed", "blocks", "per_kwh", "per_kw")):
            r = EC.bill_cost(struct, kwh_, kw_, pf_, history_adjusted=hist)
            st.dataframe(pd.DataFrame(r["lines"] + [("Tax", r["tax"]), ("Total", r["total"])], columns=["line", "amount"]).round(2),
                         hide_index=True)
            verdict, diff = EC.match_verdict(r["total"], actual)
            a, b, c = st.columns(3)
            a.metric("Recreated total", money(r["total"], 2))
            b.metric("Billed demand", f"{r['billed_demand']:,.1f}", help=f"set by: {r['binding']}")
            c.metric("Marginal: per kWh / per kW", f"{r['marginal_kwh']:.4f} / {r['marginal_kw']:.2f}")
            msg = f"Against the bill's {money(actual, 2)}: {verdict}" + (f" ({diff:+.1f}%)." if diff is not None else ".")
            (st.success if verdict == "matches" else st.warning)(msg)
            paras = [f"Recreated bill {money(r['total'], 2)}; {msg} Billed demand {r['billed_demand']:,.1f} was set by the "
                     f"{r['binding']} figure. Marginal cost: {r['marginal_kwh']:.4f} per kWh and {r['marginal_kw']:.2f} per kW "
                     "(value a kWh saving and a kW saving at these, not at the blended cost per kWh)."]
            if r["pf_penalty"] > 0:
                paras.append(f"Power factor adds about {money(r['pf_penalty'], 2)} to this bill through billed demand.")
            keep("Bill recreation", paras, pd.DataFrame(r["lines"], columns=["line", "amount"]).round(2))

    elif sec == "Power factor and billing demand":
        d = u[u["max_demand_kva"].notna() & u["power_factor"].notna()] if "power_factor" in u.columns else u.iloc[0:0]
        d = d[(d["power_factor"] > 0) & (d["power_factor"] <= 1)]
        for n_ in USK.PF_NOTES[:2]:
            st.caption(n_)
        if d.empty:
            st.info("Needs months with recorded demand and a power factor (0 to 1).")
        else:
            c1, c2, c3 = st.columns(3)
            rate = c1.number_input(f"Demand rate (per {dem_unit}-month)", 0.0, value=float(params.get("demand_rate") or 0.0), key="us_pf_rate")
            req = c2.number_input("Utility's minimum power factor (from the rate schedule)", 0.0, 1.0,
                                  float(params.get("pf_required") or 0.0), 0.01, key="us_pf_req")
            basis = c3.selectbox("Demand billed on", ["kW", "kVA"], index=0 if dem_unit == "kW" else 1, key="us_pf_basis")
            if basis == "kW" and req > 0 and rate > 0:
                t = None
                try:        # each bill month at the rate printed on that bill, unless the preparer typed a different rate
                    _df = res.get("_df")
                    if _df is not None and "demand_rate" in _df.columns and abs(rate - float(params.get("demand_rate") or 0)) < 1e-9:
                        _m = _df.drop_duplicates("month").set_index("month")["demand_rate"]
                        _r = d["month"].map(_m).fillna(rate).astype(float)
                        t = pd.concat([USK.pf_table(g["max_demand_kva"], g["power_factor"], req, float(rt), g["month"])
                                       for rt, g in d.groupby(_r)], ignore_index=True)
                        if "month" in t.columns:
                            t = t.sort_values("month", ignore_index=True)
                except Exception:
                    t = None
                if t is None:
                    t = USK.pf_table(d["max_demand_kva"], d["power_factor"], req, rate, d["month"])
                st.dataframe(t.round(2), hide_index=True)
                tot = float(t["penalty"].sum())
                w = d.loc[d["power_factor"].idxmin()]
                kv = USK.capacitor_kvar(float(w["max_demand_kva"]), float(w["power_factor"]), req)
                st.write(f"Penalty over {len(t)} month(s): **{money(tot)}** (about {money(tot / len(t) * 12)} a year). "
                         f"Indicative capacitor size at the worst month ({w['month']}): **{kv:.0f} kVAr**.")
                st.caption("Ignores the ratchet, so it is conservative. Confirm sizing with a power analyser; correct to the minimum, not above it.")
                keep("Power factor and billing demand",
                     [f"Power factor below the {req:.2f} minimum added about {money(tot)} to demand charges over {len(t)} month(s); "
                      f"about {kv:.0f} kVAr of capacitors would correct the worst month. " + _pf_tail(res)] + USK.PF_NOTES[1:3],
                     t.round(2))
            elif basis == "kVA" and rate > 0:
                pen = sum(EC.pf_penalty_kva_billed(float(a_), float(b_), rate) for a_, b_ in zip(d["max_demand_kva"], d["power_factor"]))
                st.write(f"Billed on kVA, every power factor below 1.0 costs money: about **{money(pen)}** over {len(d)} month(s) "
                         f"({money(pen / len(d) * 12)} a year) sits in the demand charge. Correct only to the utility's target.")
                keep("Power factor and billing demand", [USK.PF_NOTES[0], f"About {money(pen)} over {len(d)} month(s) of kVA demand charges pays for reactive power."])
            else:
                st.info("Enter the demand rate and the utility's minimum power factor (kW basis), or choose kVA.")

    elif sec == "Ratchet, minimum demand and 4CP":
        d = u[u["max_demand_kva"].notna() & u["billed_demand"].notna()] if "billed_demand" in u.columns else u.iloc[0:0]
        st.markdown("**Does the rate have a ratchet or minimum demand?**")
        if len(d) < 3:
            st.info("Needs at least 3 months with recorded and billed demand.")
        else:
            det = USK.detect_ratchet(d["max_demand_kva"], d["billed_demand"])
            if det["found"]:
                m = d["month"].iloc[det["months"]]
                st.warning(f"Billed demand held at {det['floor']:,.1f} from {m.iloc[0]} to {m.iloc[-1]} while recorded demand was lower: "
                           f"a {det['kind']} clause is likely." + (f" It is about {det['implied_pct']:.0f}% of an earlier peak." if det["implied_pct"] else
                           " The peak that set it is before the first bill; add earlier bills."))
                keep("Ratchet and minimum demand", [f"Billed demand held at {det['floor']:,.1f} for {len(m)} month(s): likely {det['kind']}. "
                                                     "The percentage and look-back period must be taken from the rate schedule."])
            else:
                st.success("No flat billed-demand run above recorded demand: no ratchet or minimum is visible in these bills.")
        st.markdown("**What trimming a spike does to the ratchet**")
        c1, c2, c3, c4, c5 = st.columns(5)
        pk = c1.number_input("Actual peak (kW)", 0.0, value=0.0, key="us_rt_pk")
        pf_ = c2.number_input("Power factor", 0.01, 1.0, 1.0, 0.01, key="us_rt_pf")
        rq = c3.number_input("Minimum PF", 0.0, 1.0, 0.0, 0.01, key="us_rt_rq")
        rp = c4.number_input("Ratchet %", 0.0, 100.0, 80.0, key="us_rt_rp")
        ct = c5.number_input("Cut the spike by %", 0.0, 100.0, 5.0, key="us_rt_ct")
        if pk > 0:
            now, new = USK.ratchet_after_cut(pk, pf_, rq, rp, 0), USK.ratchet_after_cut(pk, pf_, rq, rp, ct)
            st.write(f"Ratchet floor falls from **{now:,.0f}** to **{new:,.0f}** kW for the next 11 months (a {ct:.0f}% cut); every kW "
                     f"is billed at the demand rate each month.")
        st.markdown("**Four coincident peak (4CP)**")
        st.caption(f"If the rate uses 4CP, the plant's demand when the grid peaks in each of {USK.CP_MONTHS} ({USK.CP_WINDOW}) is averaged for next year.")
        cols = st.columns(4)
        vals = [cols[i].number_input(f"Peak month {i + 1} (kW)", 0.0, value=0.0, key=f"us_cp{i}") for i in range(4)]
        if all(v > 0 for v in vals):
            st.write(f"4CP demand for next year: **{USK.fourcp_demand(vals):,.0f} kW**.")

    elif sec == "Sales tax and late fees":
        tax = u["tax_on_sale"] if "tax_on_sale" in u.columns else pd.Series(dtype=float)
        c1, c2 = st.columns(2)
        share = c1.number_input("Share of the meter's energy used for production (%), 0 = unknown", 0.0, 100.0, 0.0, key="us_tx_share")
        months = c2.number_input("Refund window the state allows (months, max 24)", 0, 24, 24, key="us_tx_months")
        r = USK.sales_tax_exemption(tax.tolist(), months, share / 100 if share > 0 else None)
        if r["annual"] <= 0:
            st.info("No sales tax was read from the bills.")
        else:
            st.write(f"Sales tax is about **{money(r['annual'])}** a year. If the state exempts manufacturers and the meter qualifies, "
                     f"up to **{money(r['refund_up_to'])}** may be refundable. Status: {r['eligible']}.")
            st.caption("Needs a third-party predominant-use study; which states exempt, the production share and the refund window are state rules.")
            keep("Sales tax exemption", [f"Sales tax about {money(r['annual'])} a year; possible refund up to {money(r['refund_up_to'])} "
                                         f"({months} months). Status: {r['eligible']}. Confirm with the utility and the state."])
        st.markdown("**Late fees**")
        c1, c2 = st.columns(2)
        fee = c1.number_input("Late fee (% of balance)", 0.0, 100.0, 0.0, key="us_lf_fee")
        dl = c2.number_input("Days late", 1, 365, 30, key="us_lf_days")
        if fee > 0:
            st.write(f"A {fee:g}% fee for {dl} day(s) is an annualised rate of about **{EC.late_fee_apr(fee, dl):.0f}%**. Pay by the date the bill "
                     "states, and check whether it must be received or only postmarked by then.")

    elif sec == "Load factor and shift pattern":
        st.caption("Electrical load factor = kWh / (actual demand x hours in the period). Production load factor uses production hours: "
                   "well above 1.0 means equipment is running outside production hours.")
        d = u[u["max_demand_kva"].notna()].copy()
        if d.empty:
            st.info("Needs months with recorded demand.")
        else:
            ph = st.number_input("Production hours per month (0 = skip the production load factor)", 0.0, value=0.0, key="us_lf_ph")
            rows = []
            for _, r in d.iterrows():
                f = EC.load_factors(r["units"], r["max_demand_kva"], r["days"] * 24, ph if ph > 0 else None)
                rows.append({"month": r["month"], "ELF": f["elf"], "PLF": f["plf"], "pattern": EC.classify_shift(f["elf"])})
            t = pd.DataFrame(rows)
            st.dataframe(t.round(2), hide_index=True)
            m_elf = float(t["ELF"].dropna().mean())
            st.write(f"Average ELF {m_elf:.2f}: {EC.classify_shift(m_elf)}.")
            keep("Load factor and shift pattern", [f"Average electrical load factor {m_elf:.2f}: {EC.classify_shift(m_elf)}."]
                 + ([f"Average production load factor {float(t['PLF'].dropna().mean()):.2f} (about 0.85 is good; well above 1.0 means equipment left on)."]
                    if t["PLF"].notna().any() else []), t.round(2))

    else:
        st.markdown("**Where this review sits**")
        for t, dsc in AUDIT_LEVELS:
            st.write(f"**{t}.** {dsc}")
        st.markdown("**Programmes and incentives to check (confirm each is current)**")
        for it in PROGRAM_CHECKLIST:
            st.checkbox(it, key=f"us_prog_{abs(hash(it))}")
        keep("Audit scope and programme checklist",
             ["This review is a bill-based desk review. A site walk-through (ASHRAE Level 1) is the usual next step; "
              "Level 2 adds measurements and engineering analysis for each measure; Level 3 supports a financing "
              "decision.",
              "Check before acting: utility rebates (pre-approval is often required), state incentives (DSIRE), "
              "demand-response programmes, current federal tax treatment, DOE Industrial Assessment Centers "
              "(for eligible manufacturers), and local benchmarking rules."])

    res["extra_sections"] = list(store.values())
