"""
msme_suite.py - the rest of the Schneider-style software features, sized for small and mid-sized businesses
in any market.
Pure functions (no AI, no network) plus render_suite(res) for the Streamlit app.

Covers: alarms + WhatsApp alert, budget vs actual + year-on-year, targets, multi-site portfolio and
peer benchmark, meter (interval) data analysis, energy procurement and contract tracker, tariff
sensitivity, carbon library (Scope 1) and water/waste log, power quality check, maintenance planner,
solar + battery sizer, buyer data pack (BRSR / CBAM style), operator checklists, Excel export.

Hardware parts of Schneider's offer (breakers, UPS, smart meters, sensors, building controllers) cannot
be done in software; the app instead tells the user what to measure.
"""
import io
import re
from urllib.parse import quote
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ helpers
def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _today(today=None):
    return pd.Timestamp(today).normalize() if today is not None else pd.Timestamp.today().normalize()


def _pf(v):
    if v is None or pd.isna(v):
        return np.nan
    return v / 100 if v > 1.5 else float(v)


# ------------------------------------------------------------------ 1. alarms
def build_alarms(res, pf_floor=0.95, demand_warn=0.90, cost_jump_pct=8.0, usage_jump_pct=15.0):
    """Alerts from the bills. Each is {level: RED/AMBER/INFO, msg}."""
    u = res["usage"].sort_values("month").reset_index(drop=True)
    out = []
    if u.empty:
        return out
    last = u.iloc[-1]
    m = last["month"]
    if "power_factor" in u.columns:
        pf = _pf(last["power_factor"])
        if pd.notna(pf) and pf < pf_floor:
            out.append({"level": "RED" if pf < pf_floor - 0.05 else "AMBER",
                        "msg": f"Power factor in {m} was {pf:.3f}, below your {pf_floor:.2f} floor. "
                               "Check the capacitor bank and its controller."})
        prev = u["power_factor"].iloc[:-1].map(_pf).dropna()
        if len(prev) >= 2 and pd.notna(pf) and pf < prev.mean() - 0.02:
            out.append({"level": "AMBER", "msg": f"Power factor fell to {pf:.3f} from an earlier average of "
                                                 f"{prev.mean():.3f}. A capacitor step may have failed."})
    if "max_demand_kva" in u.columns and "contracted_kva" in u.columns:
        md, cd = last.get("max_demand_kva"), last.get("contracted_kva")
        if pd.notna(md) and pd.notna(cd) and cd > 0:
            if md > cd:
                out.append({"level": "RED", "msg": f"Demand in {m} ({md:.0f} kVA) went above the contract demand "
                                                   f"({cd:.0f} kVA). Excess-demand charges may apply."})
            elif md >= demand_warn * cd:
                out.append({"level": "AMBER", "msg": f"Demand in {m} ({md:.0f} kVA) reached "
                                                     f"{md / cd * 100:.0f}% of the contract demand."})
            prior = u["max_demand_kva"].iloc[:-1].dropna()
            if len(prior) and md > 1.2 * prior.max():
                out.append({"level": "AMBER", "msg": f"Demand in {m} ({md:.0f} kVA) is "
                                                     f"{(md / prior.max() - 1) * 100:.0f}% above the earlier peak. "
                                                     "Find out what changed."})
    kp = res.get("kpi", {})
    cd_k, pk = kp.get("contract"), kp.get("peak")
    if cd_k and pk and pk > cd_k and not any("above the contract" in o["msg"] for o in out):
        out.append({"level": "RED", "msg": f"Within the last 12 months demand reached about {pk:.0f} kVA, above the "
                                           f"{cd_k:.0f} kVA contract demand (taken from the bill's 75%-of-highest-demand "
                                           "line or charts). Ask whether excess-demand charges applied and whether the "
                                           "contract demand should be raised."})
    if "max_demand_kva" in u.columns and "contracted_kva" in u.columns and u["contracted_kva"].notna().any():
        cdv = float(u["contracted_kva"].dropna().iloc[-1])
        earlier = u.iloc[:-1]
        over_m = earlier[earlier["max_demand_kva"] > cdv]["month"].tolist()
        if over_m:
            out.append({"level": "RED", "msg": "Demand went above the contract demand in " + ", ".join(over_m) +
                                               ". Excess-demand charges may have applied."})
    if "rate" in u.columns and u["rate"].notna().sum() >= 2:
        r = u["rate"].dropna()
        if r.iloc[-1] > r.iloc[-2] * (1 + cost_jump_pct / 100):
            out.append({"level": "AMBER", "msg": f"Cost per unit rose {(r.iloc[-1] / r.iloc[-2] - 1) * 100:.0f}% "
                                                 f"in {m}. Check for a tariff, fuel-adjustment or demand change."})
    if "days" in u.columns and len(u) >= 3:
        daily = u["units"] / u["days"]
        base = daily.iloc[:-1].mean()
        if base > 0 and daily.iloc[-1] > base * (1 + usage_jump_pct / 100):
            out.append({"level": "AMBER", "msg": f"Daily use in {m} was {(daily.iloc[-1] / base - 1) * 100:.0f}% "
                                                 "above the earlier average. Check production and idle running."})
    if "billed_demand" in u.columns and "max_demand_kva" in u.columns:
        bd, md = last.get("billed_demand"), last.get("max_demand_kva")
        if pd.notna(bd) and pd.notna(md) and md > 0 and bd > 1.25 * md:
            out.append({"level": "INFO", "msg": f"You were billed for {bd:.0f} kVA but used {md:.0f} kVA in {m}. "
                                                "Review the contract demand with the utility."})
    order = {"RED": 0, "AMBER": 1, "INFO": 2}
    return sorted(out, key=lambda a: order[a["level"]])


def whatsapp_link(lines, number=""):
    digits = re.sub(r"\D", "", number or "")
    base = f"https://wa.me/{digits}" if digits else "https://wa.me/"
    return base + "?text=" + quote("\n".join(lines))


# ------------------------------------------------------------------ 2. budget and year-on-year
def budget_variance(u, bud):
    b = bud.copy()
    b["month"] = b["month"].astype(str).str.strip()
    for c in ("budget_amount", "budget_units"):
        b[c] = _num(b[c]) if c in b.columns else np.nan
    d = u[["month", "units", "cost"]].merge(b[["month", "budget_amount", "budget_units"]], on="month", how="inner")
    d = d[d["budget_amount"].notna() | d["budget_units"].notna()].sort_values("month").reset_index(drop=True)
    if d.empty:
        return {"ok": False, "msg": "Enter a budget for at least one month that has a bill."}
    d["amount_var"] = d["cost"] - d["budget_amount"]
    d["amount_var_pct"] = d["amount_var"] / d["budget_amount"] * 100
    d["units_var_pct"] = (d["units"] - d["budget_units"]) / d["budget_units"] * 100
    d["cum_amount_var"] = d["amount_var"].fillna(0).cumsum()
    return {"ok": True, "table": d, "total_var": float(d["amount_var"].sum(skipna=True)),
            "over_months": int((d["amount_var"] > 0).sum())}


def yoy(u):
    d = u[["month", "units", "cost"]].copy()
    d["prev"] = d["month"].apply(lambda m: str(pd.Period(m, freq="M") - 12))
    p = u[["month", "units", "cost"]].rename(columns={"units": "units_prev", "cost": "cost_prev",
                                                      "month": "prev"})
    j = d.merge(p, on="prev", how="inner")
    if j.empty:
        return pd.DataFrame()
    j["units_chg_pct"] = (j["units"] / j["units_prev"] - 1) * 100
    j["rate_now"], j["rate_prev"] = j["cost"] / j["units"], j["cost_prev"] / j["units_prev"]
    j["rate_chg_pct"] = (j["rate_now"] / j["rate_prev"] - 1) * 100
    return j.drop(columns=["prev"])


# ------------------------------------------------------------------ 3. targets
def target_progress(baseline, current, target_pct):
    if baseline <= 0 or target_pct <= 0:
        return {"ok": False, "msg": "Enter a baseline above 0 and a target above 0%."}
    achieved = (baseline - current) / baseline * 100
    goal_value = baseline * (1 - target_pct / 100)
    status = "On track" if achieved >= target_pct else ("Improving" if achieved > 0 else "Behind")
    return {"ok": True, "achieved_pct": achieved, "goal_value": goal_value, "gap": current - goal_value,
            "status": status, "progress": float(np.clip(achieved / target_pct, 0, 1))}


# ------------------------------------------------------------------ 4. portfolio and peer benchmark
def portfolio_rank(df):
    d = df.copy()
    for c in ("units", "cost", "production"):
        d[c] = _num(d[c]) if c in d.columns else np.nan
    d = d[d["units"] > 0].copy()
    if len(d) < 2:
        return {"ok": False, "msg": "Enter at least 2 sites with units."}
    d["cost_per_unit"] = d["cost"] / d["units"]
    d["cost_vs_median_pct"] = (d["cost_per_unit"] / d["cost_per_unit"].median() - 1) * 100
    d["sec"] = np.where(d["production"] > 0, d["units"] / d["production"], np.nan)
    best = d["sec"].min()
    d["excess_cost"] = ((d["sec"] - best).clip(lower=0) * d["production"] * d["cost_per_unit"])
    d["sec_rank"] = d["sec"].rank()
    return {"ok": True, "table": d.sort_values("sec").reset_index(drop=True), "best_sec": float(best) if pd.notna(best) else np.nan,
            "total_excess": float(d["excess_cost"].sum(skipna=True))}


def peer_gap(own_sec, ref_sec, annual_production, rs_per_energy):
    if own_sec <= 0 or ref_sec <= 0:
        return {"ok": False, "msg": "Enter your SEC and the reference SEC."}
    gap = own_sec - ref_sec
    return {"ok": True, "gap_pct": gap / ref_sec * 100,
            "yearly_value": max(0.0, gap) * annual_production * rs_per_energy}


# ------------------------------------------------------------------ 5. meter (interval) data
def parse_interval(raw):
    d = raw.copy()
    d.columns = [str(c).strip() for c in d.columns]
    tcol = next((c for c in d.columns if re.search(r"time|date", c, re.I)), d.columns[0])
    cand = [c for c in d.columns if c != tcol]
    kcol = next((c for c in cand if re.search(r"kw(?!h)|kva|power|demand", c, re.I)), cand[0] if cand else None)
    if kcol is None:
        raise ValueError("The file needs a timestamp column and a kW (or kVA) column.")
    x = pd.DataFrame({"t": pd.to_datetime(d[tcol], errors="coerce", dayfirst=True),
                      "kw": _num(d[kcol])}).dropna().sort_values("t")
    if len(x) < 24:
        raise ValueError("Fewer than 24 valid readings.")
    return x.reset_index(drop=True)


def interval_report(x, demand_rate=0.0):
    step_h = max(x["t"].diff().median().total_seconds() / 3600, 1e-9)
    kw = x["kw"]
    energy = kw * step_h
    tot = float(energy.sum())
    hr = x["t"].dt.hour
    mx, avg = float(kw.max()), float(kw.mean())
    wk = x[x["t"].dt.dayofweek < 5]["kw"]
    we = x[x["t"].dt.dayofweek >= 5]["kw"]
    shave = []
    for pct in (1, 2, 5):
        cap = float(kw.quantile(1 - pct / 100))
        shave.append({"top_share_pct": pct, "peak_after": cap, "reduction": mx - cap,
                      "yearly_value": (mx - cap) * demand_rate * 12})
    return {"interval_min": step_h * 60, "days": (x["t"].iloc[-1] - x["t"].iloc[0]).total_seconds() / 86400,
            "max": mx, "avg": avg, "load_factor": avg / mx * 100 if mx > 0 else np.nan,
            "baseload": float(kw.quantile(0.05)), "baseload_share": float(kw.quantile(0.05)) / avg * 100 if avg > 0 else np.nan,
            "peak_time": x.loc[kw.idxmax(), "t"], "hourly": x.groupby(hr)["kw"].mean(),
            "weekday_avg": float(wk.mean()) if len(wk) else np.nan, "weekend_avg": float(we.mean()) if len(we) else np.nan,
            "evening_share": float(energy[hr >= 17].sum() / tot * 100) if tot > 0 else np.nan,
            "day_share": float(energy[(hr >= 9) & (hr < 17)].sum() / tot * 100) if tot > 0 else np.nan,
            "top10": x.nlargest(10, "kw")[["t", "kw"]].reset_index(drop=True),
            "duration": kw.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]).rename("kW").reset_index(),
            "shave": pd.DataFrame(shave)}


# ------------------------------------------------------------------ 6. procurement and contracts
def variable_rate(res):
    """Rs per unit of the part of the bill that moves with use (excludes demand and fixed charges)."""
    u = res["usage"]
    u = u[u["cost"].notna() & (u["units"] > 0)]
    if u.empty:
        return np.nan
    fixed = u[[c for c in ("demand_charge", "fixed_charge") if c in u.columns]].fillna(0).sum().sum()
    return float((u["cost"].sum() - fixed) / u["units"].sum())


def procurement_compare(annual_units, current_rate, offers, duty_pct=0.0):
    """Offers: offer, energy_rate, wheeling, cross_subsidy, additional_surcharge, other, share_pct."""
    rows = []
    for _, o in offers.iterrows():
        name = str(o.get("offer", "")).strip()
        if not name or name == "nan":
            continue
        parts = [_num(pd.Series([o.get(c)])).fillna(0).iloc[0]
                 for c in ("energy_rate", "wheeling", "cross_subsidy", "additional_surcharge", "other")]
        share = float(_num(pd.Series([o.get("share_pct")])).fillna(100).iloc[0]) / 100
        eff = sum(parts) * (1 + duty_pct / 100)
        blended = share * eff + (1 - share) * current_rate
        rows.append({"offer": name, "offer_rate_all_in": eff, "share_pct": share * 100,
                     "blended_rate": blended, "yearly_saving": (current_rate - blended) * annual_units})
    return pd.DataFrame(rows)


def contract_alerts(df, today=None):
    d = df.copy()
    d["expiry"] = pd.to_datetime(d.get("expiry_date"), errors="coerce")
    d["notice_days"] = _num(d.get("notice_days")).fillna(30)
    d = d[d["expiry"].notna() & d.get("contract", pd.Series(index=d.index, dtype=object)).notna()].copy()
    if d.empty:
        return pd.DataFrame()
    d["days_left"] = (d["expiry"] - _today(today)).dt.days
    d["status"] = np.where(d["days_left"] < 0, "Expired", np.where(d["days_left"] <= d["notice_days"], "Act now",
                           np.where(d["days_left"] <= d["notice_days"] + 30, "Soon", "OK")))
    return d[["contract", "expiry", "days_left", "notice_days", "status"]].sort_values("days_left")


def tariff_sensitivity(annual_units, deltas=(-1.0, -0.5, 0.5, 1.0, 2.0)):
    return pd.DataFrame([{"change_rs_per_unit": d, "annual_impact": d * annual_units} for d in deltas])


# ------------------------------------------------------------------ 7. carbon library and resources
FUEL_LIB = {"Diesel (litre)": 2.68, "Petrol (litre)": 2.31, "LPG (kg)": 2.98, "Furnace oil (kg)": 3.13,
            "Natural gas (scm)": 2.0, "Natural gas (therm)": 5.31, "Gasoline (US gallon)": 8.78,
            "Diesel (US gallon)": 10.21, "Propane (US gallon)": 5.72,
            "Coal (enter your own)": 0.0, "Biomass (enter your own)": 0.0}
FUEL_NOTE = ("Defaults are CO2-only, indicative values based on common IPCC-style factors. Replace them with "
             "your supplier or lab values, especially for coal, biomass and gas. US-unit rows (therm, gallon) follow common "
             "the EPA GHG Emission Factors Hub 2025 edition (natural gas 53.06 kg CO2 per mmBtu, i.e. 5.31 per therm; "
             "gasoline 8.78, diesel 10.21, propane 5.72 kg CO2 per gallon). Check for a newer edition each year.")


def scope1_table(df):
    d = df.copy()
    d["quantity"] = _num(d.get("quantity"))
    d["factor_kg"] = _num(d.get("factor_kg"))
    d = d[d["fuel"].notna() & (d["quantity"] > 0)].copy()
    if d.empty:
        return {"ok": False, "msg": "Add at least one fuel with a quantity."}
    missing = d[d["factor_kg"].isna() | (d["factor_kg"] <= 0)]["fuel"].tolist()
    d["tco2e"] = d["quantity"] * d["factor_kg"].fillna(0) / 1000
    return {"ok": True, "table": d, "total": float(d["tco2e"].sum()), "missing_factor": missing}


def resource_intensity(df, production):
    d = df.copy()
    d["quantity"] = _num(d.get("quantity"))
    d = d[d["resource"].notna() & (d["quantity"] > 0)].copy()
    if d.empty:
        return {"ok": False, "msg": "Add water, waste or other resource quantities."}
    d["per_unit_of_product"] = d["quantity"] / production if production and production > 0 else np.nan
    return {"ok": True, "table": d}


# ------------------------------------------------------------------ 8. power quality
def pq_check(level, thd_v, unbalance_v, pf, has_caps):
    lim = 8.0 if level.startswith("LT") else 5.0
    f = []
    if thd_v > lim:
        f.append(("RED", f"Voltage THD {thd_v:.1f}% is above the typical {lim:.0f}% limit for this supply level. "
                         "Use detuned reactors with capacitors and look for drives or rectifier loads."))
    elif thd_v > 0.75 * lim:
        f.append(("AMBER", f"Voltage THD {thd_v:.1f}% is close to the typical {lim:.0f}% limit."))
    if unbalance_v > 2.0:
        f.append(("RED", f"Voltage unbalance {unbalance_v:.1f}% is above the usual 2% guide. Check phase loading "
                         "and loose connections; it overheats motors."))
    if pf and pf < 0.9:
        f.append(("AMBER", f"Power factor {pf:.2f} is low."))
    if has_caps and thd_v > 0.75 * lim:
        f.append(("AMBER", "Capacitors with high harmonics can resonate. Have a vendor check for detuning."))
    f.append(("INFO", "Current harmonic limits depend on the short-circuit ratio at your supply point, so they are "
                      "not judged here. A power-quality analyser reading is needed."))
    return f


# ------------------------------------------------------------------ 9. maintenance planner
def pm_schedule(df, today=None):
    d = df.copy()
    d["last"] = pd.to_datetime(d.get("last_done"), errors="coerce")
    d["interval_days"] = _num(d.get("interval_days"))
    d = d[d["asset"].notna() & d["last"].notna() & (d["interval_days"] > 0)].copy()
    if d.empty:
        return pd.DataFrame()
    d["next_due"] = d["last"] + pd.to_timedelta(d["interval_days"], unit="D")
    d["days_left"] = (d["next_due"] - _today(today)).dt.days
    d["status"] = np.where(d["days_left"] < 0, "Overdue", np.where(d["days_left"] <= 14, "Due soon", "OK"))
    return d[["asset", "task", "next_due", "days_left", "status"]].sort_values("days_left")


# ------------------------------------------------------------------ 10. solar + battery
def solar_battery(kwp, yield_kwh_per_kwp, annual_units, day_share_pct, rate, solar_cost_per_kwp,
                  battery_kwh, battery_cost_per_kwh, shave_kva, demand_rate):
    gen = kwp * yield_kwh_per_kwp
    usable = min(gen, annual_units * day_share_pct / 100)
    solar_save = usable * rate
    solar_cost = kwp * solar_cost_per_kwp
    batt_save = shave_kva * demand_rate * 12
    batt_cost = battery_kwh * battery_cost_per_kwh
    out = {"generation": gen, "used_on_site": usable, "solar_saving": solar_save, "solar_cost": solar_cost,
           "solar_payback_years": solar_cost / solar_save if solar_save > 0 and solar_cost > 0 else np.nan,
           "battery_saving": batt_save, "battery_cost": batt_cost,
           "battery_payback_years": batt_cost / batt_save if batt_save > 0 and batt_cost > 0 else np.nan}
    out["notes"] = ["Solar saving is valued at the per-unit rate you enter and ignores export to the grid.",
                    "Battery demand saving only counts once the contract demand is lowered and the billing "
                    "demand falls; confirm the utility's rules.",
                    "Use vendor quotes for costs and yield. These are planning figures."]
    return out


# ------------------------------------------------------------------ 11. buyer data pack
def buyer_pack(res, production_total, grid_ef, scope1_t, renewable_pct, water_kl, waste_kg):
    u = res["usage"]
    kw = u[u["kwh"] > 0] if "kwh" in u.columns else u.iloc[0:0]
    rows = []

    def add(ind, val, unit, basis):
        rows.append({"indicator": ind, "value": val if val is not None else "Not provided", "unit": unit, "basis": basis})

    kwh = float(kw["kwh"].sum()) if len(kw) else None
    sol = res.get("kpi", {}).get("solar")
    add("Electricity drawn from the grid (net of exports)" if sol else "Electricity consumed",
        round(kwh) if kwh else None, "kWh", f"{len(kw)} bill month(s)")
    if sol:
        add(f"On-site solar generation ({sol['month']} only)", round(sol["gen"]), "kWh", "generation meters on the bill")
        add(f"Total electricity used incl. on-site solar ({sol['month']} only)", round(sol["plant_kwh"]), "kWh",
            "billed kWh + solar generation")
    add("Share of renewable electricity", renewable_pct if renewable_pct is not None else None, "%", "entered by preparer")
    s2 = kwh / 1000 * grid_ef if kwh and grid_ef > 0 else None
    add("Scope 2 emissions", round(s2, 2) if s2 is not None else None, "tCO2e", "kWh x grid factor entered")
    add("Scope 1 emissions", round(scope1_t, 2) if scope1_t is not None else None, "tCO2e", "fuel table")
    tot = (s2 or 0) + (scope1_t or 0) if (s2 is not None or scope1_t) else None
    add("Total Scope 1 + 2", round(tot, 2) if tot is not None else None, "tCO2e", "sum")
    if production_total and production_total > 0:
        add("Production in the same months", production_total, "units", "entered by preparer")
        add("Energy intensity", round(kwh / production_total, 3) if kwh else None, "kWh per unit", "kWh / production")
        add("GHG intensity", round(tot / production_total, 5) if tot is not None else None, "tCO2e per unit", "total / production")
    else:
        add("Energy intensity", None, "kWh per unit", "needs production")
        add("GHG intensity", None, "tCO2e per unit", "needs production")
    pf = u["power_factor"].map(_pf).dropna() if "power_factor" in u.columns else pd.Series(dtype=float)
    add("Average power factor", round(float(pf.mean()), 3) if len(pf) else None, "", "bills")
    add("Water withdrawn", water_kl, "kL", "entered by preparer")
    add("Waste generated", waste_kg, "kg", "entered by preparer")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 12. operator checklists
CHECKLISTS = {
    "Compressed air": ["Walk the lines with the plant quiet and listen for leaks; tag and fix them",
                       "Check that the compressor is not running unloaded at night or on holidays",
                       "Check the pressure setting and the lowest pressure the machines need",
                       "Drain traps working; filters changed on schedule"],
    "Motors, pumps and fans": ["Switch off idle motors and conveyors at breaks",
                               "List motors above 15 kW that run throttled or on-off (VFD candidates)",
                               "Check belts, alignment and bearing noise",
                               "Check valves are not used to throttle flow"],
    "Lighting": ["Switch off lights in empty bays; label switches by area",
                 "Count fittings that burn more than 10 hours a day (LED candidates)",
                 "Clean fittings and skylights"],
    "Power and demand": ["Stagger the start of large motors; avoid starting everything together",
                         "Record the maximum-demand display each week",
                         "Check the capacitor bank controller and that all steps are working",
                         "Note what was running when the demand peak occurred"],
    "Furnaces and heating": ["Check insulation and door seals; fix hot spots",
                             "Avoid long idle holds; plan batches to reduce heat-up cycles",
                             "Log fuel use per batch"],
}



# ------------------------------------------------------------------ 13. energy per unit of product (SEC)
def sec_analysis(u, prod, drift_pct=10.0):
    """Specific energy consumption. prod needs columns month, production. Returns ok, latest, avg, unit,
    target_basis, excess_cost, n, table, alarms."""
    if prod is None or len(prod) == 0 or "production" not in prod.columns:
        return {"ok": False, "msg": "Enter production for at least 2 bill months."}
    p = prod[["month", "production"]].copy()
    p["month"] = p["month"].astype(str).str.strip()
    p["production"] = _num(p["production"])
    d = u[["month", "units", "cost"]].merge(p, on="month", how="inner")
    d = d[(d["production"] > 0) & (d["units"] > 0)].sort_values("month").reset_index(drop=True)
    if len(d) < 2:
        return {"ok": False, "msg": "Enter production for at least 2 bill months."}
    d["sec"] = d["units"] / d["production"]
    d["cost_per_product"] = d["cost"] / d["production"]
    best = float(d["sec"].quantile(0.25))
    d["excess_units"] = ((d["sec"] - best).clip(lower=0) * d["production"])
    d["excess_cost"] = d["excess_units"] * (d["cost"] / d["units"])
    base = d["sec"].iloc[:-1].mean()
    alarms = []
    if base > 0 and d["sec"].iloc[-1] > base * (1 + drift_pct / 100):
        alarms.append(f"{d['month'].iloc[-1]}: energy per unit of product is "
                      f"{(d['sec'].iloc[-1] / base - 1) * 100:.0f}% above the earlier average. "
                      "Check idle running, rejects and product mix.")
    unit = "kWh"
    if "unit" in u.columns and u["unit"].notna().any():
        unit = str(u["unit"].dropna().iloc[0])
    return {"ok": True, "table": d, "latest": float(d["sec"].iloc[-1]), "avg": float(d["sec"].mean()),
            "best": best, "unit": f"{unit} per unit of product", "target_basis": "best-quarter level of your own months",
            "excess_cost": float(d["excess_cost"].sum()), "n": len(d), "alarms": alarms}


# ------------------------------------------------------------------ 14. project tracker
PROJECT_STATUS = ["Idea", "Approved", "In progress", "Done"]


def project_summary(df):
    """Columns: project, status, cost, expected_saving_year, saved_to_date."""
    if df is None or len(df) == 0 or "project" not in df.columns:
        return {"ok": False, "msg": "Add at least one project."}
    d = df.copy()
    for c in ("cost", "expected_saving_year", "saved_to_date"):
        d[c] = _num(d[c]) if c in d.columns else np.nan
    d = d[d["project"].notna() & (d["project"].astype(str).str.strip() != "")].copy()
    if d.empty:
        return {"ok": False, "msg": "Add at least one project."}
    live = d[d["status"].isin(PROJECT_STATUS[1:])] if "status" in d.columns else d
    d["payback_years"] = np.where(d["expected_saving_year"] > 0, d["cost"] / d["expected_saving_year"], np.nan)
    return {"ok": True, "table": d, "total_cost": float(d["cost"].sum(skipna=True)),
            "expected_live": float(live["expected_saving_year"].sum(skipna=True)),
            "saved_to_date": float(d["saved_to_date"].sum(skipna=True))}



# ------------------------------------------------------------------ save and reload the user's entries
SAVE_TABLES = ("prod_df", "bud_df", "proj_df", "port_df", "offer_df", "contract_df", "fuel_df", "res_df", "pm_df",
               "base")
SAVE_EDITOR_KEYS = ("bud_editor", "prod_editor", "proj_editor", "port_editor", "offer_editor", "contract_editor",
                    "fuel_editor", "res_editor", "pm_editor")


def pack_entries(state):
    """state: st.session_state (or any mapping). Returns a JSON string with every table the user typed in,
    plus the bill table, so an audit can be reopened on another day."""
    import json
    from datetime import date
    tables = {}
    for k in SAVE_TABLES:
        df = state.get(k)
        if k == "base" and isinstance(state.get("edited_bills"), pd.DataFrame):
            df = state.get("edited_bills")      # the bill table as the user corrected it
        if isinstance(df, pd.DataFrame) and len(df):
            def cell(v):
                if isinstance(v, (pd.Timestamp, pd.Period)):
                    return v.isoformat() if isinstance(v, pd.Timestamp) else str(v)
                if v is None or (not isinstance(v, (str, bytes)) and pd.isna(v)):
                    return None
                return v.item() if hasattr(v, "item") else v
            tables[k] = {"columns": [str(c) for c in df.columns],
                         "rows": [[cell(v) for v in row] for row in df.itertuples(index=False, name=None)]}
    scalars = {k: state.get(k) for k in ("scope1_total",) if state.get(k) is not None}
    return json.dumps({"app": "msme-energy-audit", "version": 1, "saved_on": date.today().isoformat(),
                       "tables": tables, "scalars": scalars}, default=str)


def unpack_entries(text):
    """Returns (tables dict of DataFrames, scalars dict). Raises ValueError for a file that is not ours."""
    import json
    try:
        d = json.loads(text)
    except Exception:
        raise ValueError("This is not a saved-entries file.")
    if not isinstance(d, dict) or d.get("app") != "msme-energy-audit":
        raise ValueError("This is not a saved-entries file from this app.")
    out = {}
    for k, v in (d.get("tables") or {}).items():
        if k not in SAVE_TABLES:
            continue
        df = pd.DataFrame(v.get("rows", []), columns=v.get("columns", []))
        for c in df.columns:
            try:
                df[c] = pd.to_numeric(df[c], errors="raise")
            except (ValueError, TypeError):
                pass
        out[k] = df
    return out, dict(d.get("scalars") or {})


# ------------------------------------------------------------------ summary for the PDF and chat
def collect_summary(res, state):
    """state: dict of the user's entries kept in st.session_state. Returns short plain lines."""
    lines = []
    al = build_alarms(res)
    for a in al[:4]:
        lines.append(f"Alert ({a['level']}): {a['msg']}")
    try:
        prod = state.get("prod_df")
        if prod is not None:
            s = sec_analysis(res["usage"], prod)
            if s["ok"]:
                lines.append(f"Energy per unit of product: latest {s['latest']:.2f} {s['unit']}, average "
                             f"{s['avg']:.2f}; excess energy over the {s['target_basis']} is worth about "
                             f"{s['excess_cost']:,.0f} across {s['n']} month(s) (indicative).")
                lines += ["SEC drift: " + a for a in s["alarms"][:2]]
    except Exception:
        pass
    bud = state.get("bud_df")
    if bud is not None:
        v = budget_variance(res["usage"], bud)
        if v["ok"]:
            lines.append(f"Budget: spend was {v['total_var']:+,.0f} against budget over {len(v['table'])} month(s); "
                         f"over budget in {v['over_months']}.")
    try:
        pdf = state.get("proj_df")
        if pdf is not None:
            p = project_summary(pdf)
            if p["ok"]:
                lines.append(f"Projects tracked: total cost {p['total_cost']:,.0f}; expected saving from approved "
                             f"or later projects {p['expected_live']:,.0f} a year; saved to date {p['saved_to_date']:,.0f}.")
    except Exception:
        pass
    s1 = state.get("scope1_total")
    if s1:
        lines.append(f"Scope 1 emissions from the fuel table: {s1:,.1f} tCO2e (CO2 only, indicative).")
    return lines


# ------------------------------------------------------------------ Streamlit screen
SECTIONS = ["Alerts and WhatsApp", "Budget and year-on-year", "Targets", "Portfolio and peer benchmark",
            "Meter data (interval) analysis", "Energy procurement and contracts", "Carbon library and resources",
            "Power quality", "Maintenance planner", "Solar and battery", "Buyer data pack (supplier ESG / CBAM)",
            "Operator checklists", "Energy per unit of product", "Projects tracker"]


MONTH_KEYED_TABLES = (("bud_df", "bud_editor"), ("prod_df", "prod_editor"))   # tables typed in per bill month


def case_fingerprint(u):
    """Identifies the set of bills being reviewed (month, units, amount), so state kept from an earlier case is noticed."""
    cost = u["cost"] if "cost" in u.columns else pd.Series(np.nan, index=u.index)
    return tuple((str(m), round(float(x), 1), None if pd.isna(c) else round(float(c), 2))
                 for m, x, c in zip(u["month"], u["units"], cost))


def sync_case_state(ss, u, res):
    """Keeps the tool tables in `ss` (st.session_state or any dict) tied to the bills now loaded.
    - Tables computed from an earlier set of bills are dropped (they used to stay in the Excel export, which is how a
      previous case's alerts ended up in energy_tools.xlsx).
    - Tables typed in per month are re-keyed to the current months, keeping values for months that still exist.
    - The Alerts table is rebuilt from the current bills every time, whether or not the Alerts tool is open, and
      removed when there are no alerts."""
    fp = case_fingerprint(u)
    if ss.get("suite_fp") != fp:
        had_case = ss.get("suite_fp") is not None
        ss["suite_tables"] = {}
        for key, widget in MONTH_KEYED_TABLES:
            old = ss.get(key)
            if old is not None and hasattr(old, "columns") and "month" in old.columns:
                new = pd.DataFrame({"month": u["month"].values}).merge(old, on="month", how="left")
                ss[key] = new
                if had_case and hasattr(ss, "pop"):
                    ss.pop(widget, None)                   # the editor's edits were relative to the old rows
        ss["suite_fp"] = fp
    tables = ss.setdefault("suite_tables", {})
    al = build_alarms(res)
    if al:
        tables["Alerts"] = pd.DataFrame(al).assign(month=str(u["month"].iloc[-1]))
    else:
        tables.pop("Alerts", None)
    return tables, al


def render_suite(res):
    import streamlit as st
    u, params = res["usage"].sort_values("month").reset_index(drop=True), res["params"]
    ss = st.session_state
    import markets as MK
    mk = MK.get_market(ss.get("market_name"))
    tables, al = sync_case_state(ss, u, res)
    sec = st.selectbox("Open a tool", SECTIONS, key="suite_section")

    if sec == SECTIONS[0]:
        if not al:
            st.success("No alerts from the latest bills.")
        for a in al:
            {"RED": st.error, "AMBER": st.warning, "INFO": st.info}[a["level"]](a["msg"])
        if al:
            num = st.text_input("WhatsApp number with country code (optional)", key="wa_num")
            lines = [f"Energy alerts for {u['month'].iloc[-1]}:"] + [f"- {a['msg']}" for a in al]
            st.link_button("Send these alerts on WhatsApp", whatsapp_link(lines, num))

    elif sec == SECTIONS[1]:
        st.caption("Enter the budget you set for each month. Variance is bill amount minus budget.")
        seed = ss.get("bud_df", pd.DataFrame({"month": u["month"], "budget_amount": np.nan, "budget_units": np.nan}))
        bud = st.data_editor(seed, hide_index=True, key="bud_editor")
        ss["bud_df"] = bud
        v = budget_variance(u, bud)
        if v["ok"]:
            st.metric("Spend against budget", f"{v['total_var']:+,.0f}")
            st.dataframe(v["table"].round(1), hide_index=True)
            st.bar_chart(v["table"].set_index("month")["amount_var"])
            tables["Budget"] = v["table"]
        else:
            st.info(v["msg"])
        y = yoy(u)
        if len(y):
            st.markdown("**Same month last year**")
            st.dataframe(y.round(2), hide_index=True)
            tables["Year on year"] = y
        else:
            st.caption("Year-on-year needs the same month in two years.")

    elif sec == SECTIONS[2]:
        metric = st.radio("Track", ["Units per day", "Cost per unit"], horizontal=True)
        series = (u["units"] / u["days"]) if metric == "Units per day" else u["rate"]
        series = series.dropna()
        if len(series) < 2:
            st.info("Need at least 2 months.")
        else:
            c1, c2 = st.columns(2)
            base = c1.number_input("Baseline value", min_value=0.0, value=float(round(series.iloc[0], 3)))
            tgt = c2.number_input("Target reduction (%)", min_value=0.0, max_value=90.0, value=10.0)
            t = target_progress(base, float(series.iloc[-1]), tgt)
            if t["ok"]:
                st.progress(t["progress"])
                st.write(f"**{t['status']}.** Reduction so far {t['achieved_pct']:.1f}% of the {tgt:.0f}% target. "
                         f"Goal value {t['goal_value']:.2f}; latest {series.iloc[-1]:.2f}.")

    elif sec == SECTIONS[3]:
        st.caption("Compare your sites. One row per site, same period for all.")
        seed = ss.get("port_df", pd.DataFrame({"site": [""] * 3, "units": [np.nan] * 3, "cost": [np.nan] * 3,
                                               "production": [np.nan] * 3}))
        port = st.data_editor(seed, num_rows="dynamic", key="port_editor")
        ss["port_df"] = port
        p = portfolio_rank(port)
        if p["ok"]:
            st.dataframe(p["table"].round(2), hide_index=True)
            if p["total_excess"] > 0:
                st.write(f"Bringing every site to the best site's energy per unit of product would be worth about "
                         f"**{p['total_excess']:,.0f}** for this period (indicative).")
            tables["Portfolio"] = p["table"]
        else:
            st.info(p["msg"])
        st.markdown("**Against an outside reference**")
        c1, c2, c3 = st.columns(3)
        own = c1.number_input("Your energy per unit of product", min_value=0.0, value=0.0)
        ref = c2.number_input(f"Reference value ({mk['benchmark_body']})", min_value=0.0, value=0.0)
        ap = c3.number_input("Annual production", min_value=0.0, value=0.0)
        g = peer_gap(own, ref, ap, float(u["rate"].dropna().iloc[-1]) if u["rate"].notna().any() else 0.0)
        if g["ok"]:
            st.write(f"You are {g['gap_pct']:+.0f}% against the reference; gap worth about {g['yearly_value']:,.0f} a year.")

    elif sec == SECTIONS[4]:
        st.caption("Upload meter or logger data (CSV with a timestamp column and a kW or kVA column).")
        f = st.file_uploader("Interval CSV", type="csv", key="suite_interval")
        if f is not None:
            try:
                x = parse_interval(pd.read_csv(f))
                r = interval_report(x, float(params.get("demand_rate") or 0))
                a, b, c = st.columns(3)
                a.metric("Peak (kW)", f"{r['max']:.1f}")
                b.metric("Average (kW)", f"{r['avg']:.1f}")
                c.metric("Load factor", f"{r['load_factor']:.0f}%")
                st.write(f"Baseload (always-on) is about **{r['baseload']:.1f} kW**, {r['baseload_share']:.0f}% of the "
                         f"average. Peak at {r['peak_time']:%d %b %H:%M}. Evening hours (17:00 to 24:00) carry "
                         f"{r['evening_share']:.0f}% of energy and 09:00 to 17:00 carry {r['day_share']:.0f}%.")
                st.bar_chart(r["hourly"])
                st.markdown("**If the highest readings were trimmed**")
                st.dataframe(r["shave"].round(1), hide_index=True)
                st.caption("Yearly value counts only once the contract demand is lowered and uses the demand rate "
                           "from the bill. Weekday vs weekend average: "
                           f"{r['weekday_avg']:.1f} vs {r['weekend_avg']:.1f} kW.")
                st.markdown("**Ten highest readings**")
                st.dataframe(r["top10"], hide_index=True)
                tables["Meter peaks"] = r["top10"]
            except Exception as e:
                st.error(f"Could not read the file: {e}")

    elif sec == SECTIONS[5]:
        vr = variable_rate(res)
        units_year = float(res.get("annual_units") or (float(u["units"].mean()) * 12 if len(u) else 0.0))
        yr_note = f" (scaled up from {res.get('annual_months')} month(s))" if res.get("annual_months", 12) < 12 else ""
        st.write(f"Your variable rate today: **{vr:.2f} per unit** (bill minus demand and fixed charges). "
                 f"Annual units: {units_year:,.0f}{yr_note}.")
        duty = st.number_input("Electricity duty and taxes on the supply price (%)", min_value=0.0, value=float(u["ed_pct"].dropna().iloc[-1])
                               if "ed_pct" in u.columns and u["ed_pct"].notna().any() else 0.0)
        st.caption(("Enter each supply offer (open access, group captive, solar PPA, green tariff). "
                    if mk["india_features"] else
                    "Enter each supply offer (competitive retail supplier, power purchase agreement, green tariff). "
                    "Use 'other' for delivery or adder charges and leave the India-only columns empty. ")
                   + "Add every per-unit charge the offer carries; the demand charge is assumed unchanged.")
        seed = ss.get("offer_df", pd.DataFrame({"offer": [""], "energy_rate": [np.nan], "wheeling": [np.nan],
                                                "cross_subsidy": [np.nan], "additional_surcharge": [np.nan],
                                                "other": [np.nan], "share_pct": [100.0]}))
        off = st.data_editor(seed, num_rows="dynamic", key="offer_editor")
        ss["offer_df"] = off
        pc = procurement_compare(units_year, vr, off, duty)
        if len(pc):
            st.dataframe(pc.round(2), hide_index=True)
            tables["Procurement"] = pc
        st.markdown("**Price sensitivity**")
        st.dataframe(tariff_sensitivity(units_year), hide_index=True)
        st.markdown("**Contracts and renewals**")
        seed = ss.get("contract_df", pd.DataFrame({"contract": [""], "expiry_date": [""], "notice_days": [30.0]}))
        ct = st.data_editor(seed, num_rows="dynamic", key="contract_editor")
        ss["contract_df"] = ct
        ca = contract_alerts(ct)
        if len(ca):
            st.dataframe(ca, hide_index=True)

    elif sec == SECTIONS[6]:
        st.caption(FUEL_NOTE)
        seed = ss.get("fuel_df", pd.DataFrame({"fuel": list(FUEL_LIB), "quantity": [np.nan] * len(FUEL_LIB),
                                               "factor_kg": list(FUEL_LIB.values())}))
        fu = st.data_editor(seed, num_rows="dynamic", key="fuel_editor")
        ss["fuel_df"] = fu
        s1 = scope1_table(fu)
        if s1["ok"]:
            st.metric("Scope 1 (tCO2e, CO2 only)", f"{s1['total']:,.1f}")
            ss["scope1_total"] = s1["total"]
            if s1["missing_factor"]:
                st.warning("No emission factor entered for: " + ", ".join(s1["missing_factor"]))
            tables["Scope 1"] = s1["table"]
        else:
            st.info(s1["msg"])
        st.markdown("**Water, waste and other resources**")
        seed = ss.get("res_df", pd.DataFrame({"resource": ["Water (kL)", "Waste (kg)"], "quantity": [np.nan, np.nan]}))
        rd = st.data_editor(seed, num_rows="dynamic", key="res_editor")
        ss["res_df"] = rd
        prod = st.number_input("Production in the same period", min_value=0.0, value=0.0)
        ri = resource_intensity(rd, prod)
        if ri["ok"]:
            st.dataframe(ri["table"].round(3), hide_index=True)

    elif sec == SECTIONS[7]:
        st.caption("Enter readings from a power-quality analyser (hardware needed; this tool reads the numbers).")
        c1, c2 = st.columns(2)
        level = c1.selectbox("Supply level", ["LT (up to 1 kV)", "HT (1 to 69 kV)"])
        caps = c2.checkbox("Capacitor bank installed")
        c3, c4, c5 = st.columns(3)
        thd = c3.number_input("Voltage THD (%)", min_value=0.0, value=0.0)
        unb = c4.number_input("Voltage unbalance (%)", min_value=0.0, value=0.0)
        pf = c5.number_input("Power factor", min_value=0.0, max_value=1.0, value=0.0)
        if thd or unb or pf:
            for lv, m in pq_check(level, thd, unb, pf, caps):
                {"RED": st.error, "AMBER": st.warning, "INFO": st.info}[lv](m)

    elif sec == SECTIONS[8]:
        st.caption("List assets and how often each task is due.")
        seed = ss.get("pm_df", pd.DataFrame({"asset": [""], "task": [""], "interval_days": [np.nan], "last_done": [""]}))
        pm = st.data_editor(seed, num_rows="dynamic", key="pm_editor")
        ss["pm_df"] = pm
        sch = pm_schedule(pm)
        if len(sch):
            st.dataframe(sch, hide_index=True)
            od = int((sch["status"] == "Overdue").sum())
            (st.error if od else st.success)(f"{od} task(s) overdue." if od else "Nothing overdue.")
            tables["Maintenance"] = sch

    elif sec == SECTIONS[9]:
        st.caption("Planning figures only. Use vendor quotes for cost and yield.")
        c1, c2, c3 = st.columns(3)
        kwp = c1.number_input("Solar size (kWp)", min_value=0.0, value=0.0)
        yld = c2.number_input("Yield (kWh per kWp per year)", min_value=0.0, value=0.0)
        sc = c3.number_input("Solar cost per kWp", min_value=0.0, value=0.0)
        c4, c5, c6 = st.columns(3)
        dsh = c4.number_input("Share of use in daytime (%)", min_value=0.0, max_value=100.0, value=60.0)
        bk = c5.number_input("Battery size (kWh)", min_value=0.0, value=0.0)
        bc = c6.number_input("Battery cost per kWh", min_value=0.0, value=0.0)
        shv = st.number_input("Peak the battery would shave (kVA)", min_value=0.0, value=0.0)
        if res.get("kpi", {}).get("solar"):
            sx = res["kpi"]["solar"]
            st.info(f"The site already has {sx['cap']:.0f} kW of solar. Billed units are net of what it supplies, so "
                    "this sizer under-states the daytime load. Treat its result as a rough check for an addition only.")
        if kwp > 0 and yld > 0:
            rate = variable_rate(res)
            r = solar_battery(kwp, yld, float(res.get("annual_units") or float(u["units"].mean()) * 12), dsh, rate, sc, bk, bc, shv,
                              float(params.get("demand_rate") or 0))
            st.write(f"Solar: about **{r['generation']:,.0f} kWh** a year, {r['used_on_site']:,.0f} used on site, "
                     f"saving about **{r['solar_saving']:,.0f}** a year at {rate:.2f} per unit."
                     + (f" Payback about {r['solar_payback_years']:.1f} years." if pd.notna(r["solar_payback_years"]) else ""))
            if bk > 0 and shv > 0:
                st.write(f"Battery peak saving about {r['battery_saving']:,.0f} a year"
                         + (f"; payback about {r['battery_payback_years']:.1f} years." if pd.notna(r["battery_payback_years"]) else "."))
            for n in r["notes"]:
                st.caption(n)

    elif sec == SECTIONS[10]:
        st.caption("A table you can send to a customer that asks for energy and emissions data. Only entered "
                   "values are filled; the rest say Not provided.")
        c1, c2, c3 = st.columns(3)
        ef = c1.number_input("Grid factor (tCO2 per MWh)", min_value=0.0, value=0.0, key="bp_ef", help=mk["emission_hint"])
        prod = c2.number_input("Production in the bill months", min_value=0.0, value=0.0, key="bp_prod")
        ren = c3.number_input("Renewable share of electricity (%)", min_value=0.0, max_value=100.0, value=0.0)
        c4, c5 = st.columns(2)
        wat = c4.number_input("Water withdrawn (kL)", min_value=0.0, value=0.0)
        was = c5.number_input("Waste generated (kg)", min_value=0.0, value=0.0)
        s1 = ss.get("scope1_total")
        pack = buyer_pack(res, prod, ef, s1, ren or None, wat or None, was or None)
        st.dataframe(pack, hide_index=True)
        tables["Buyer data pack"] = pack
        st.download_button("Download data pack (CSV)", pack.to_csv(index=False), "buyer_data_pack.csv", "text/csv")

    elif sec == SECTIONS[11]:
        pick = st.selectbox("Area", list(CHECKLISTS))
        for item in CHECKLISTS[pick]:
            st.checkbox(item, key=f"chk_{pick}_{item}")

    elif sec == SECTIONS[12]:
        st.caption("Enter what the plant produced in each bill month (tonnes, pieces, metres: any one unit, "
                   "the same for all months).")
        seed = ss.get("prod_df", pd.DataFrame({"month": u["month"], "production": np.nan}))
        prod = st.data_editor(seed, hide_index=True, key="prod_editor")
        ss["prod_df"] = prod
        s = sec_analysis(u, prod)
        if s["ok"]:
            a, b = st.columns(2)
            a.metric("Latest", f"{s['latest']:.2f}")
            b.metric("Average", f"{s['avg']:.2f}")
            st.line_chart(s["table"].set_index("month")["sec"])
            st.write(f"Energy above the {s['target_basis']} cost about **{s['excess_cost']:,.0f}** across "
                     f"{s['n']} month(s) (indicative).")
            for al in s["alarms"]:
                st.warning(al)
            tables["Energy per product"] = s["table"]
        else:
            st.info(s["msg"])

    else:
        st.caption("Track improvement projects from idea to saving. Savings are yearly figures.")
        seed = ss.get("proj_df", pd.DataFrame({"project": [""], "status": ["Idea"], "cost": [np.nan],
                                               "expected_saving_year": [np.nan], "saved_to_date": [np.nan]}))
        pj = st.data_editor(seed, num_rows="dynamic", key="proj_editor",
                            column_config={"status": st.column_config.SelectboxColumn(options=PROJECT_STATUS)})
        ss["proj_df"] = pj
        p = project_summary(pj)
        if p["ok"]:
            a, b, c = st.columns(3)
            a.metric("Total cost", f"{p['total_cost']:,.0f}")
            b.metric("Expected saving a year", f"{p['expected_live']:,.0f}")
            c.metric("Saved to date", f"{p['saved_to_date']:,.0f}")
            st.dataframe(p["table"].round(2), hide_index=True)
            tables["Projects"] = p["table"]
        else:
            st.info(p["msg"])

    state = {k: ss.get(k) for k in ("prod_df", "bud_df", "proj_df", "scope1_total")}
    res["extras_summary"] = collect_summary(res, state)
    ss["extras_lines"] = res["extras_summary"]
    if tables:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            for name, t in tables.items():
                t.to_excel(xw, sheet_name=name[:31], index=False)
        st.download_button("Download all tool tables (Excel)", buf.getvalue(), "energy_tools.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
