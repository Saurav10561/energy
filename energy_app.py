import io
import json
import re
from datetime import date
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
import requests

NUM_COLS = ["kwh", "amount", "gross_amount", "max_demand_kva", "contracted_kva",
            "power_factor", "total_current_charges", "fixed_charge", "energy_charge",
            "demand_charge", "fuel_adjustment", "duty_tax", "pf_adjustment", "subsidy_rebate"]
ITEMS = ["fixed_charge", "energy_charge", "demand_charge",
         "fuel_adjustment", "duty_tax", "pf_adjustment"]
LABEL = {"fixed_charge": "Fixed charge", "energy_charge": "Energy charge",
         "demand_charge": "Demand charge", "fuel_adjustment": "Fuel adjustment",
         "duty_tax": "Duty / tax", "pf_adjustment": "Power factor adjustment"}
OK = "Confirmed from bill"
CHECK = "Needs verification"

READER_COLS = ["month", "kwh", "total_current_charges", "amount_payable", "fixed_charge",
               "energy_charge", "demand_charge", "fuel_adjustment", "duty_tax", "pf_adjustment",
               "subsidy_rebate", "arrears", "late_fee", "max_demand", "contract_demand",
               "demand_unit", "power_factor", "tariff_category", "source"]

READER_PROMPT = """You are reading an electricity bill. Return ONLY JSON in this shape:
{
 "current": {
  "month": "YYYY-MM of the consumption period, not the bill date",
  "kwh": number,
  "total_current_charges": number,
  "amount_payable": number,
  "fixed_charge": number,
  "energy_charge": number,
  "demand_charge": number,
  "fuel_adjustment": number,
  "duty_tax": number,
  "pf_adjustment": number,
  "subsidy_rebate": number,
  "arrears": number,
  "late_fee": number,
  "max_demand": number,
  "contract_demand": number,
  "demand_unit": "kW or kVA",
  "power_factor": number,
  "tariff_category": "text"
 },
 "history": [{"month": "YYYY-MM", "kwh": number, "amount_payable": number}]
}
Rules: use null for anything not printed on the bill. Plain numbers only, no commas or
currency symbols. pf_adjustment is positive for a penalty and negative for an incentive.
subsidy_rebate is positive when it reduces the bill. Copy printed values only; never
calculate or guess. "history" is the past-consumption table if the bill has one, else [].
Do NOT include names, addresses, phone numbers, or consumer or account numbers."""


# ---------------------------- data preparation ----------------------------
def norm_month(m):
    try:
        return str(pd.Period(str(m).strip(), freq="M"))
    except Exception:
        raise ValueError("Month '" + str(m) + "' is not in YYYY-MM format (example: 2025-03)")


def prepare(df):
    df = df.copy()
    for c in NUM_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["month"] = df["month"].astype(str).str.strip()
    df = df[~df["month"].isin(["", "nan", "None", "NaT"])]
    if df.empty:
        raise ValueError("No rows have a month.")
    df["month"] = df["month"].apply(norm_month)
    df = df.groupby("month", as_index=False).first()
    if df["amount"].isna().all() and df["gross_amount"].isna().all():
        raise ValueError("No bill amounts found. Fill in amount_payable or total_current_charges.")
    return df.sort_values("month").reset_index(drop=True)


def to_audit(raw):
    d = raw.copy()
    d.columns = [str(c).strip().lower() for c in d.columns]
    if "month" not in d.columns or "kwh" not in d.columns:
        raise ValueError("The table needs month and kwh columns.")

    def col(n):
        return pd.to_numeric(d[n], errors="coerce") if n in d.columns else pd.Series(np.nan, index=d.index)

    d["amount"] = col("amount").fillna(col("amount_payable"))
    d["gross_amount"] = col("gross_amount").fillna(col("total_current_charges"))
    d["max_demand_kva"] = col("max_demand_kva").fillna(col("max_demand"))
    d["contracted_kva"] = col("contracted_kva").fillna(col("contract_demand"))
    return prepare(d)


def rows_from_responses(responses, include_history=True):
    cur_rows, hist_rows = [], []
    for fname, data in responses:
        cur = dict(data.get("current") or {})
        cur["source"] = fname
        cur_rows.append(cur)
        for h in data.get("history") or []:
            hist_rows.append({"month": h.get("month"), "kwh": h.get("kwh"),
                              "amount_payable": h.get("amount_payable"),
                              "source": fname + " (history)"})
    rows = list(cur_rows)
    if include_history:
        seen = {r.get("month") for r in cur_rows}
        for h in hist_rows:
            if h["month"] and h["month"] not in seen:
                seen.add(h["month"])
                rows.append(h)
    return rows


# ------------------------------- analysis --------------------------------
def mod_z(s):
    med = s.median()
    mad = (s - med).abs().median()
    if mad == 0:
        return pd.Series(0.0, index=s.index)
    return 0.6745 * (s - med) / mad


def fetch_temps(lat, lon, months):
    start = pd.Period(months[0]).start_time.date()
    end = pd.Period(months[-1]).end_time.date()
    limit = (pd.Timestamp.today() - pd.Timedelta(days=7)).date()
    end = min(end, limit)
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
        "latitude": lat, "longitude": lon, "start_date": str(start), "end_date": str(end),
        "daily": "temperature_2m_mean", "timezone": "auto"}, timeout=30)
    r.raise_for_status()
    d = r.json()["daily"]
    t = pd.DataFrame({"date": pd.to_datetime(d["time"]), "t": d["temperature_2m_mean"]}).dropna()
    t["month"] = t["date"].dt.strftime("%Y-%m")
    g = t.groupby("month")["t"].agg(["mean", "count"])
    return g[g["count"] >= 20]["mean"].to_dict()


def analyze(df, p, temp_fn=None):
    F, W, A, K = [], [], [], {}

    def act(title, why, tag, effort, kind="none", lo=None, hi=None, note=""):
        A.append(dict(title=title, why=why, tag=tag, effort=effort, kind=kind,
                      lo=lo, hi=hi, note=note))

    df = df.copy()
    df["cost"] = df["gross_amount"].fillna(df["amount"])
    u = df[df["kwh"] > 0].copy()
    skipped = len(df) - len(u)
    if skipped:
        W.append(f"{skipped} row(s) have no kWh and were left out of the usage and price analysis.")
    u["rate"] = u["cost"] / u["kwh"]
    u["days"] = u["month"].apply(lambda m: pd.Period(m).days_in_month)
    u["load_factor"] = np.where(u["max_demand_kva"] > 0,
                                u["kwh"] / (u["max_demand_kva"] * u["days"] * 24) * 100, np.nan)
    u["temp"] = np.nan
    u["expected_kwh"] = np.nan

    spend, kwh = u["cost"].sum(), u["kwh"].sum()
    totals = {"spend": spend, "kwh": kwh, "rate": spend / kwh if kwh else np.nan}

    price_ok = False
    subsidised = df["subsidy_rebate"].abs().sum() > 0 or (len(u) and u["rate"].median() < 1)
    if subsidised:
        W.append("A subsidy is present or cost per kWh looks too low, so price findings were "
                 "skipped. Use a gross_amount column with the full charge before subsidy.")
    elif len(u) >= 4:
        price_ok = True
        if len(u) >= 6:
            first, last = u["rate"].iloc[:3].mean(), u["rate"].iloc[-3:].mean()
            F.append((OK, f"Cost per kWh moved from {first:.2f} (first 3 months) to "
                          f"{last:.2f} (last 3 months), a change of {(last / first - 1) * 100:.0f}%."))
        u["prev"] = u["rate"].shift(1)
        jumped = set()
        for _, r in u[u["rate"] > 1.08 * u["prev"]].iterrows():
            extra = (r["rate"] - r["prev"]) * r["kwh"]
            jumped.add(r["month"])
            F.append((CHECK, f"Cost per kWh rose {(r['rate'] / r['prev'] - 1) * 100:.0f}% in "
                             f"{r['month']} ({r['prev']:.2f} to {r['rate']:.2f}), about {extra:,.0f} "
                             "more than at the previous month's rate. This may be a fuel adjustment "
                             "or tariff change, not necessarily an error. Check what changed on that bill."))
        big = u[u["rate"] > 1.08 * u["prev"]]
        if len(big):
            extra_all = ((big["rate"] - big["prev"]) * big["kwh"])
            i = extra_all.idxmax()
            act(f"Check the {big.loc[i, 'month']} bill for the rise in cost per kWh",
                f"Cost per kWh went from {big.loc[i, 'prev']:.2f} to {big.loc[i, 'rate']:.2f}.",
                CHECK, "Low", kind="oneoff", lo=0, hi=float(extra_all.loc[i]),
                note="one-off, and only if the rise proves to be a billing error")
        if len(u) >= 8:
            z = mod_z(u["rate"])
            med = u["rate"].median()
            for i in u.index[z.abs() > 3.5]:
                if u.loc[i, "month"] not in jumped:
                    F.append((CHECK, f"Cost per kWh in {u.loc[i, 'month']} ({u.loc[i, 'rate']:.2f}) "
                                     f"is unusual compared with this client's other months (median {med:.2f})."))

    items = df[df[ITEMS].notna().any(axis=1)]
    breakdown = None
    if len(items):
        tot = items[ITEMS].fillna(0).sum()
        breakdown = pd.DataFrame({"item": ITEMS, "amount": tot.values})
        breakdown = breakdown[breakdown["amount"] != 0]
        grand = tot.sum()
        if grand > 0:
            parts = [f"{LABEL[r['item']].lower()} {r['amount'] / grand * 100:.0f}%"
                     for _, r in breakdown.sort_values("amount", ascending=False).iterrows()
                     if abs(r["amount"]) >= 0.005 * grand]
            F.append((OK, f"Where the money goes ({len(items)} bill(s) with line items, "
                          f"{grand:,.0f} in total): " + ", ".join(parts) + "."))
        pen = items["pf_adjustment"].clip(lower=0).sum()
        inc = -items["pf_adjustment"].clip(upper=0).sum()
        if pen > 0:
            F.append((OK, f"Power factor penalty charged: {pen:,.0f}. Raising the power factor "
                          "(for example with a capacitor bank) can reduce or remove it."))
        K["pf_pen"] = float(pen)
        if pen > 0:
            per_year = pen / len(items) * 12
            act("Raise the power factor (capacitor bank / APFC panel)",
                f"A power factor penalty of {pen:,.0f} was charged on {len(items)} itemised bill(s).",
                OK, "Medium", kind="annual", lo=per_year, hi=per_year,
                note="if the same penalty continues")
        if inc > 0:
            F.append((OK, f"Power factor incentive earned: {inc:,.0f}. Keep the power factor where it is."))
        chk = items[items["total_current_charges"].notna() & (items[ITEMS].notna().sum(axis=1) >= 3)]
        for _, r in chk.iterrows():
            s = r[ITEMS].fillna(0).sum()
            if abs(s - r["total_current_charges"]) > 0.02 * r["total_current_charges"]:
                F.append((CHECK, f"In {r['month']} the line items add up to {s:,.0f} but the bill total "
                                 f"is {r['total_current_charges']:,.0f} (difference "
                                 f"{r['total_current_charges'] - s:,.0f}). Other charges may be missing "
                                 "from the list, so check the bill."))

    f_min = p["min_pct"] / 100
    if p["energy_rate"] > 0:
        for _, r in df[df["energy_charge"].notna() & df["kwh"].notna()].iterrows():
            exp = r["kwh"] * p["energy_rate"]
            if exp > 0 and abs(r["energy_charge"] - exp) > 0.03 * exp:
                F.append((CHECK, f"Energy charge in {r['month']} was {r['energy_charge']:,.0f}, but "
                                 f"{r['kwh']:,.0f} kWh at the rate you entered ({p['energy_rate']}) "
                                 f"would be {exp:,.0f}. Slab rates may explain this; compare with the tariff order."))
    if p["demand_rate"] > 0:
        rows = df[df["demand_charge"].notna() & df["max_demand_kva"].notna() & df["contracted_kva"].notna()]
        for _, r in rows.iterrows():
            billing = max(r["max_demand_kva"], f_min * r["contracted_kva"])
            exp = billing * p["demand_rate"]
            if exp > 0 and abs(r["demand_charge"] - exp) > 0.03 * exp:
                F.append((CHECK, f"Demand charge in {r['month']} was {r['demand_charge']:,.0f}, but "
                                 f"{billing:.1f} billing demand at the rate you entered would be {exp:,.0f}."))

    n_dem = int(df["max_demand_kva"].notna().sum())
    peak = df["max_demand_kva"].max()
    contract_s = df["contracted_kva"].dropna()
    if n_dem and len(contract_s):
        contract = contract_s.iloc[-1]
        util = peak / contract * 100
        K.update(peak=float(peak), contract=float(contract), util=float(util), n_dem=n_dem)
        d_lo = d_hi = None
        F.append((OK, f"Highest recorded demand was {peak:.1f} against a contract demand of "
                      f"{contract:.1f} ({util:.0f}% used, from {n_dem} month(s) of readings). "
                      "Confirm both use the same unit (kW or kVA)."))
        if util > 100:
            F.append((CHECK, "Recorded demand is above the contract demand. Check the bill for "
                             "penalties, or whether the contract demand should be raised."))
        elif util < 75:
            lo_c, hi_c = peak * 1.05, peak * 1.20
            txt = (f"Contract demand may be higher than needed. A level between {lo_c:.1f} and "
                   f"{hi_c:.1f} would still cover the recorded peak with a margin.")
            if n_dem < 6:
                txt += (f" Only {n_dem} month(s) of demand readings are available. Collect a full "
                        "year before changing anything.")
            if p["demand_rate"] > 0 and p["min_pct"] > 0:
                bd = lambda c: max(peak, f_min * c)
                s_hi = (bd(contract) - bd(lo_c)) * p["demand_rate"] * 12
                s_lo = (bd(contract) - bd(hi_c)) * p["demand_rate"] * 12
                s_lo, s_hi = max(s_lo, 0), max(s_hi, 0)
                d_lo, d_hi = s_lo, s_hi
                amt = f"{s_lo:,.0f} to {s_hi:,.0f}" if abs(s_hi - s_lo) >= 1 else f"about {s_hi:,.0f}"
                txt += (f" Estimated saving: {amt} per year, assuming "
                        f"the demand charge applies to the higher of actual demand and {p['min_pct']:.0f}% "
                        "of contract demand.")
            else:
                txt += " Enter the demand charge rate and minimum billing percentage to estimate the saving."
            txt += " Check the utility's rules before applying for a change."
            F.append((CHECK, txt))
            act("Review the contract demand with the utility",
                f"Peak demand was {peak:.1f} against a contract demand of {contract:.1f} ({util:.0f}% used).",
                CHECK, "Low", kind="annual" if d_hi else "none", lo=d_lo, hi=d_hi,
                note="" if d_hi else "enter the demand charge rate and minimum billing % to estimate")

    lf = u["load_factor"].dropna()
    if len(lf):
        avg = lf.mean()
        K["lf"] = float(avg)
        F.append((OK, f"Approximate load factor was {avg:.0f}%, from {len(lf)} month(s) with demand "
                      "readings (monthly kWh divided by peak demand times hours; kW and kVA "
                      "treated as equal)."))
        if avg < 40:
            act("Find out what causes the demand peak",
                f"Load factor is only {avg:.0f}%, so the peak is high compared with average use.",
                CHECK, "Low", note="needs demand readings by time of day")
            F.append((CHECK, "A load factor below 40% means the peak is high compared with average use. "
                             "Check what causes the peak, such as machines starting at the same time."))

    if p["use_weather"]:
        try:
            fn = temp_fn or (lambda months: fetch_temps(p["lat"], p["lon"], months))
            temps = fn(list(u["month"]))
            u["temp"] = u["month"].map(temps)
            w = u.dropna(subset=["temp"])
            if len(w) < 8:
                W.append("Not enough months with weather data (need at least 8).")
            else:
                x, y = w["temp"].values, (w["kwh"] / w["days"]).values
                slope, icpt = np.polyfit(x, y, 1)
                fit = slope * x + icpt
                ss_tot = ((y - y.mean()) ** 2).sum()
                r2 = 1 - ((y - fit) ** 2).sum() / ss_tot if ss_tot > 0 else 0.0
                u.loc[w.index, "expected_kwh"] = fit * w["days"].values
                if r2 >= 0.3:
                    way = "more" if slope > 0 else "less"
                    F.append((CHECK, f"Temperature explains about {r2 * 100:.0f}% of the month-to-month "
                                     f"change in daily usage ({len(w)} months). Each 1 C warmer goes with "
                                     f"about {abs(slope):.1f} kWh/day {way}."))
                    resid = y - fit
                    sd = resid.std(ddof=1)
                    if sd > 0:
                        for m, rs, ft in zip(w["month"], resid, fit):
                            if abs(rs) > 2 * sd:
                                dirn = "above" if rs > 0 else "below"
                                F.append((CHECK, f"Usage in {m} was {abs(rs) / ft * 100:.0f}% {dirn} what "
                                                 "the temperature would explain. Check what happened that month."))
                else:
                    F.append((CHECK, f"Temperature explains only about {r2 * 100:.0f}% of the monthly "
                                     "changes, so usage is driven mostly by operations (shifts, production, "
                                     "equipment) rather than weather. Look at operating patterns first."))
        except Exception as e:
            W.append(f"Weather data could not be loaded: {e}")

    order = {"annual": 0, "oneoff": 1, "none": 2}
    A.sort(key=lambda a: (order[a["kind"]], -(a["hi"] or 0)))
    cov = {"first": u["month"].iloc[0] if len(u) else "", "last": u["month"].iloc[-1] if len(u) else "",
           "n_months": len(u), "n_items": len(items), "n_dem": n_dem}
    return {"findings": F, "warnings": W, "totals": totals, "usage": u,
            "breakdown": breakdown, "price_ok": price_ok,
            "actions": A, "kpi": K, "coverage": cov}


# ------------------------------ extensions -------------------------------
MEASURE_COLS = ["measure", "qty", "existing_watts", "new_watts", "hours_per_day", "days_per_year",
                "cost_per_unit"]


def parse_logger(raw):
    d = raw.copy()
    d.columns = [str(c).strip() for c in d.columns]
    tcol = next((c for c in d.columns if re.search(r"time|date", c, re.I)), d.columns[0])
    cand = [c for c in d.columns if c != tcol]
    kcol = next((c for c in cand if re.search(r"kw(?!h)|power", c, re.I)), cand[0] if cand else None)
    if kcol is None:
        raise ValueError("The logger file needs a timestamp column and a kW column.")
    x = pd.DataFrame({"t": pd.to_datetime(d[tcol], errors="coerce", dayfirst=True),
                      "kw": pd.to_numeric(d[kcol], errors="coerce")}).dropna().sort_values("t")
    if len(x) < 24:
        raise ValueError("Fewer than 24 valid readings in the logger file.")
    avg, mx = x["kw"].mean(), x["kw"].max()
    night = x[x["t"].dt.hour < 6]["kw"]
    return {"n": len(x), "days": (x["t"].iloc[-1] - x["t"].iloc[0]).total_seconds() / 86400,
            "interval_min": x["t"].diff().median().total_seconds() / 60,
            "max": mx, "avg": avg, "p95": x["kw"].quantile(0.95),
            "peak_time": x.loc[x["kw"].idxmax(), "t"], "lf": avg / mx * 100 if mx > 0 else np.nan,
            "night": night.mean() if len(night) else np.nan,
            "hourly": x.groupby(x["t"].dt.hour)["kw"].mean()}


def confidence(cov):
    pts = (2 if cov["n_months"] >= 12 else 1 if cov["n_months"] >= 6 else 0)
    pts += (2 if cov["n_dem"] >= 12 else 1 if cov["n_dem"] >= 6 else 0)
    pts += (2 if cov["n_items"] >= 0.8 * cov["n_months"] else 1 if cov["n_items"] >= 1 else 0)
    label = "High" if pts >= 5 else "Medium" if pts >= 3 else "Low"
    why = (f"{cov['n_months']} month(s) of usage, {cov['n_dem']} month(s) of demand readings, "
           f"{cov['n_items']} bill(s) with line items")
    return label, why


def extend(res, df, p):
    """Adds optional analyses to the result: capacitor sizing, baseload, carbon, measures, solar, logger."""
    F, A, K, t, u, cov = res["findings"], res["actions"], res["kpi"], res["totals"], res["usage"], res["coverage"]
    rate_val = p.get("energy_rate") or t["rate"]
    annual_kwh = t["kwh"] / max(len(u), 1) * 12

    def act(title, why, tag, effort, kind="none", lo=None, hi=None, note="", cost=None):
        A.append(dict(title=title, why=why, tag=tag, effort=effort, kind=kind, lo=lo, hi=hi,
                      note=note, cost=cost))

    # capacitor bank sizing
    d = df[df["power_factor"].notna() & df["max_demand_kva"].notna()]
    if len(d):
        r = d.loc[d["power_factor"].idxmin()]
        pf = r["power_factor"] / 100 if r["power_factor"] > 1.5 else r["power_factor"]
        target = p.get("pf_target") or 0.95
        if 0 < pf < target:
            kw = r["max_demand_kva"] if str(r.get("demand_unit", "")).lower() == "kw" else r["max_demand_kva"] * pf
            kvar = kw * (np.tan(np.arccos(pf)) - np.tan(np.arccos(target)))
            F.append((CHECK, f"Power factor was {pf:.2f} in {r['month']}. Raising it to {target:.2f} at about "
                             f"{kw:.0f} kW would need roughly {kvar:.0f} kVAR of capacitor correction. This is "
                             "indicative; size it from a power analyzer reading."))
            K["kvar"] = float(kvar)
            pfa = [a for a in A if "power factor" in a["title"].lower()]
            if pfa:
                pfa[0]["why"] += f" Indicative capacitor size: about {kvar:.0f} kVAR to reach {target:.2f}."
            elif pf < 0.9:
                act("Raise the power factor (capacitor bank / APFC panel)",
                    f"Power factor was {pf:.2f} in {r['month']}; about {kvar:.0f} kVAR is indicated.",
                    CHECK, "Medium", note="no penalty seen in the bills supplied")

    # baseload and seasonality
    if len(u) >= 6:
        daily = u["kwh"] / u["days"]
        lo_i, hi_i, avg = daily.idxmin(), daily.idxmax(), daily.mean()
        F.append((OK, f"Daily use ranged from {daily.min():.0f} kWh/day ({u.loc[lo_i, 'month']}) to "
                      f"{daily.max():.0f} kWh/day ({u.loc[hi_i, 'month']}). The lowest month is "
                      f"{daily.min() / avg * 100:.0f}% of the average daily use."))
        if daily.min() / avg > 0.85:
            F.append((CHECK, "Usage barely changes through the year, so most consumption looks always-on. "
                             "Check equipment that runs 24 hours (cooling, pumps, standby loads)."))
            act("Review always-on loads", "Daily use stays close to the average in every month.", CHECK,
                "Low", note="needs an equipment list")

    # carbon
    ef = p.get("emission") or 0
    if ef > 0:
        co2 = t["kwh"] / 1000 * ef
        K["co2"] = float(co2)
        F.append((CHECK, f"Estimated emissions for the period: {co2:,.1f} tonnes CO2, using the factor you "
                         f"entered ({ef} tCO2 per MWh). Confirm the factor against the latest published value."))

    # user-entered measures
    m = p.get("measures")
    if m is not None and len(m):
        m = m.copy()
        for c in MEASURE_COLS[1:]:
            m[c] = pd.to_numeric(m.get(c), errors="coerce")
        m["days_per_year"] = m["days_per_year"].fillna(365)
        m["new_watts"] = m["new_watts"].fillna(0)
        m = m[m["measure"].astype(str).str.strip().ne("") & m["measure"].notna() & (m["qty"] > 0)
              & (m["existing_watts"] > 0) & (m["hours_per_day"] > 0)]
        tot_kwh = 0.0
        for _, r in m.iterrows():
            kwh_s = r["qty"] * (r["existing_watts"] - r["new_watts"]) / 1000 * r["hours_per_day"] * r["days_per_year"]
            if kwh_s <= 0:
                continue
            tot_kwh += kwh_s
            cost = r["qty"] * r["cost_per_unit"] if pd.notna(r["cost_per_unit"]) and r["cost_per_unit"] > 0 else None
            sav = kwh_s * rate_val
            act(str(r["measure"]).strip(),
                f"{r['qty']:.0f} unit(s): {kwh_s:,.0f} kWh/year saved, valued at {rate_val:.2f} per kWh.",
                CHECK, "Medium", kind="annual", lo=sav, hi=sav, note="based on the equipment data entered",
                cost=cost)
        if tot_kwh > annual_kwh > 0:
            F.append((CHECK, f"The measures entered save {tot_kwh:,.0f} kWh a year, more than the "
                             f"{annual_kwh:,.0f} kWh a year in the bills. Re-check wattage and operating hours."))

    # rooftop solar scenario
    kwp, yld = p.get("solar_kwp") or 0, p.get("solar_yield") or 0
    if kwp > 0 and yld > 0:
        gen = kwp * yld
        used = min(gen, annual_kwh)
        sav = used * rate_val
        cost = kwp * p["solar_cost"] if p.get("solar_cost") else None
        F.append((CHECK, f"A {kwp:g} kWp rooftop system at {yld:g} kWh per kWp per year would generate about "
                         f"{gen:,.0f} kWh a year, against {annual_kwh:,.0f} kWh a year of use in the bills."))
        act(f"Evaluate a {kwp:g} kWp rooftop solar system",
            f"About {used:,.0f} kWh a year could be used on site, valued at {rate_val:.2f} per kWh.",
            CHECK, "High", kind="annual", lo=sav, hi=sav,
            note="assumes all generation is used on site at the yield you entered", cost=cost)

    # on-site logger
    lg = p.get("logger")
    if lg:
        K["logger"] = lg
        F.append((OK, f"On-site logger: {lg['n']:,} readings over {lg['days']:.1f} days. Maximum {lg['max']:.1f} kW "
                      f"at {lg['peak_time']:%d %b %H:%M}, average {lg['avg']:.1f} kW, load factor {lg['lf']:.0f}%."))
        if pd.notna(lg["night"]) and lg["avg"] > 0 and lg["night"] > 0.5 * lg["avg"]:
            F.append((CHECK, f"Night-time load (00:00 to 05:59) averaged {lg['night']:.1f} kW, "
                             f"{lg['night'] / lg['avg'] * 100:.0f}% of the average. Check what runs overnight."))
        spike = (lg["max"] - lg["p95"]) / lg["max"] if lg["max"] > 0 else 0
        if spike > 0.10:
            F.append((CHECK, f"The highest reading ({lg['max']:.1f} kW) is {spike * 100:.0f}% above the 95th "
                             f"percentile ({lg['p95']:.1f} kW), so a short spike sets the peak. Staggering "
                             "motor starts could lower the billed demand."))
            dr = p.get("demand_rate") or 0
            if dr > 0:
                full = (lg["max"] - lg["p95"]) * dr * 12
                act("Reduce short demand spikes (stagger motor starts)",
                    f"The peak is {spike * 100:.0f}% above the 95th percentile in {lg['days']:.0f} days of logging.",
                    CHECK, "Low", kind="annual", lo=full * 0.5, hi=full,
                    note="only if this spike sets the billed demand; kW and kVA treated as equal")
            else:
                act("Reduce short demand spikes (stagger motor starts)",
                    f"The peak is {spike * 100:.0f}% above the 95th percentile in {lg['days']:.0f} days of logging.",
                    CHECK, "Low", note="enter the demand charge rate to estimate the saving")
        if lg["days"] < 28:
            F.append((CHECK, f"Logging covered only {lg['days']:.0f} days. Extend it to a full billing cycle "
                             "before relying on the peak and load profile."))

    order = {"annual": 0, "oneoff": 1, "none": 2}
    A.sort(key=lambda a: (order[a["kind"]], -(a["hi"] or 0)))
    return res


def build_xlsx(res, ctx):
    u = res["usage"]
    cols = [c for c in ("month", "kwh", "cost", "rate", "max_demand_kva", "contracted_kva", "power_factor",
                        "load_factor", "days") if c in u.columns]
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        u[cols].to_excel(xw, sheet_name="Monthly data", index=False)
        pd.DataFrame(res["findings"], columns=["Status", "Finding"]).to_excel(xw, sheet_name="Findings", index=False)
        pd.DataFrame([{"Action": a["title"], "Why": a["why"], "Saving": fmt_saving(a, ctx["currency"]),
                       "Effort": a["effort"], "Status": a["tag"], "Cost": a.get("cost")}
                      for a in res["actions"]]).to_excel(xw, sheet_name="Actions", index=False)
        if res["breakdown"] is not None:
            b = res["breakdown"].copy()
            b["item"] = b["item"].map(LABEL)
            b.to_excel(xw, sheet_name="Cost breakdown", index=False)
    return out.getvalue()


# ------------------------------- report ----------------------------------
def fmt_saving(a, cur):
    if a["kind"] == "none" or a["hi"] is None:
        return "Not quantified yet" + (f" ({a['note']})" if a["note"] else "")
    lo, hi = a["lo"] or 0, a["hi"]
    note = f" ({a['note']})" if a["note"] else ""
    if a["kind"] == "annual":
        amt = f"{cur} {hi:,.0f}" if abs(hi - lo) < 1 else f"{cur} {lo:,.0f} to {hi:,.0f}"
        return f"{amt} per year" + note
    return f"Up to {cur} {hi:,.0f}" + note


def payback_text(a, cost):
    if not cost or cost <= 0:
        return "-"
    if a["kind"] != "annual" or not a["hi"]:
        return "n/a"
    hi, lo = a["hi"], a["lo"] or 0
    fast = cost / hi * 12
    if lo >= 1 and abs(hi - lo) >= 1:
        return f"{fast:.0f} to {cost / lo * 12:.0f} months"
    return f"{fast:.0f} months"


def build_summary(res, ctx):
    t, cov, A, cur = res["totals"], res["coverage"], res["actions"], ctx["currency"]
    s = (f"Between {cov['first']} and {cov['last']} ({cov['n_months']} month(s) of usage data), "
         f"{ctx['client']} spent {cur} {t['spend']:,.0f} on {t['kwh']:,.0f} kWh, an average of "
         f"{cur} {t['rate']:.2f} per kWh.")
    bd = res["breakdown"]
    if bd is not None and len(bd) and bd["amount"].sum() > 0:
        top = bd.sort_values("amount", ascending=False).iloc[0]
        s += (f" The largest cost component is {LABEL[top['item']].lower()}, "
              f"{top['amount'] / bd['amount'].sum() * 100:.0f}% of the itemised charges "
              f"(based on {cov['n_items']} itemised bill(s)).")
    ann = [a for a in A if a["kind"] == "annual" and a["hi"]]
    if ann:
        lo, hi = sum(a["lo"] or 0 for a in ann), sum(a["hi"] for a in ann)
        rng = f"{cur} {hi:,.0f}" if abs(hi - lo) < 1 else f"{cur} {lo:,.0f} to {hi:,.0f}"
        s += (f" {len(A)} action(s) are recommended. The quantified ones could save roughly {rng} "
              "per year. These are estimates, may overlap with each other, and must be verified before acting.")
    elif A:
        s += (f" {len(A)} action(s) are recommended, but a saving could not be quantified with the "
              "data supplied.")
    else:
        s += " No significant issues were found in the data supplied."
    s += f" Data confidence for this review is {confidence(cov)[0].lower()}."
    return s


def numbers_in(text):
    return {x.replace(",", "").rstrip(".") for x in re.findall(r"\d[\d,]*\.?\d*", text)}


def polish_summary(client, base, actions_text):
    prompt = ("Rewrite this energy audit executive summary for a business owner in 3 to 4 clear, "
              "plain sentences. Use ONLY facts and numbers present in the text below. Do not add "
              "new numbers, do not promise savings, keep the word 'estimates' where it appears.\n\n"
              + base + "\n\nActions:\n" + actions_text)
    r = client.models.generate_content(model="gemini-3.5-flash", contents=prompt)
    out = (r.text or "").strip()
    if out and numbers_in(out) <= numbers_in(base + " " + actions_text):
        return out
    return base


def make_charts(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u, imgs = res["usage"], {}

    def finish(fig, ax, key, ylabel=None, rotate=True):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9)
        if rotate:
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        imgs[key] = buf

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.bar(u["month"], u["kwh"], color="#1f4e79")
    finish(fig, ax, "usage", "kWh")
    if res["price_ok"]:
        fig, ax = plt.subplots(figsize=(7.2, 2.9))
        ax.plot(u["month"], u["rate"], marker="o", color="#c0504d")
        finish(fig, ax, "rate", "Cost per kWh")
    bd = res["breakdown"]
    if bd is not None and len(bd):
        b = bd[bd["amount"] > 0].sort_values("amount")
        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        ax.barh([LABEL[i] for i in b["item"]], b["amount"], color="#1f4e79")
        finish(fig, ax, "breakdown", None, rotate=False)
    if u["load_factor"].notna().sum() >= 3:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        ax.plot(u["month"], u["load_factor"], marker="o", color="#4f8f3f")
        finish(fig, ax, "lf", "Load factor (%)")
    lg = res["kpi"].get("logger")
    if lg:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        h = lg["hourly"]
        ax.bar([f"{i:02d}" for i in h.index], h.values, color="#4f8f3f")
        finish(fig, ax, "profile", "Average kW", rotate=False)
    return imgs


def build_pdf(res, ctx, summary, params):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)

    cur, t, cov, K, A = ctx["currency"], res["totals"], res["coverage"], res["kpi"], res["actions"]
    NAVY = colors.HexColor("#1f4e79")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
    cell = ParagraphStyle("c", parent=body, fontSize=8.5, leading=11)
    cellb = ParagraphStyle("cb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=22, leading=26, textColor=NAVY, alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, textColor=NAVY, spaceBefore=12, spaceAfter=5)
    P = lambda x, st=body: Paragraph(escape(str(x)), st)

    def footer(c, d):
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.HexColor("#777777"))
        c.drawString(2 * cm, 1.2 * cm, f"Bill-Based Energy Review | {ctx['client']}"
                     + (f" | {ctx['company']}" if ctx.get("company") else ""))
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
        c.restoreState()

    def table(rows, widths, header=True):
        tb = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        st = [("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if header:
            st += [("BACKGROUND", (0, 0), (-1, 0), NAVY)]
        tb.setStyle(TableStyle(st))
        return tb

    def pic(buf, width=16.5 * cm):
        iw, ih = ImageReader(buf).getSize()
        buf.seek(0)
        return Image(buf, width=width, height=width * ih / iw)

    S = []
    # cover block
    conf_label, conf_why = confidence(cov)
    logo = None
    if ctx.get("logo"):
        try:
            lb = io.BytesIO(ctx["logo"])
            iw, ih = ImageReader(lb).getSize()
            lb.seek(0)
            logo = Image(lb, width=min(4 * cm, 1.6 * cm * iw / ih), height=1.6 * cm)
        except Exception:
            logo = None
    head = Table([[Paragraph("Bill-Based Energy Review", h1), logo or ""]], colWidths=[13 * cm, 4 * cm])
    head.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "RIGHT")]))
    S += [head, Spacer(1, 4)]
    meta = [["Client", ctx["client"]], ["Site", ctx["site"] or "-"],
            ["Period", f"{cov['first']} to {cov['last']} ({cov['n_months']} month(s) of usage data)"],
            ["Prepared by", ctx["prepared_by"] + (f", {ctx['company']}" if ctx.get("company") else "")]]
    if ctx.get("contact"):
        meta.append(["Contact", ctx["contact"]])
    meta += [["Date", date.today().strftime("%d %b %Y")], ["Data confidence", f"{conf_label} ({conf_why})"]]
    mt = Table([[P(a, cell), P(b, cell)] for a, b in meta], colWidths=[3 * cm, 14 * cm])
    mt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
                            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef3f8"))]))
    S += [mt]

    # executive summary
    S += [Paragraph("Executive summary", h2), P(summary)]

    # key numbers
    kp = [("Total spend", f"{cur} {t['spend']:,.0f}"), ("Total energy", f"{t['kwh']:,.0f} kWh"),
          ("Average cost per kWh", f"{cur} {t['rate']:.2f}"),
          ("Power factor penalty", f"{cur} {K['pf_pen']:,.0f}" if "pf_pen" in K else "No line-item data"),
          ("Demand used vs contract", f"{K['util']:.0f}% ({K['peak']:.1f} of {K['contract']:.1f})" if "util" in K else "No demand data"),
          ("Load factor", f"{K['lf']:.0f}%" if "lf" in K else "No demand data")]
    if "co2" in K:
        kp.append(("Estimated CO2 for the period", f"{K['co2']:,.1f} t"))
    if "kvar" in K:
        kp.append(("Indicative capacitor size", f"{K['kvar']:.0f} kVAR"))
    while len(kp) % 3:
        kp.append(("", ""))
    big = ParagraphStyle("big", parent=body, fontSize=13, leading=16, fontName="Helvetica-Bold", textColor=NAVY)
    grid = [[[Paragraph(escape(kp[i + j][1]), big), Paragraph(escape(kp[i + j][0]), small)] for j in range(3)]
            for i in range(0, len(kp), 3)]
    g = Table(grid, colWidths=[5.67 * cm] * 3)
    g.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                           ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f9fc")),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    S += [Paragraph("Key numbers", h2), g]

    costs = ctx.get("costs", {})
    imgs = make_charts(res)

    # scope and method
    S += [Paragraph("Scope and method", h2),
          P("This is a desk-based review of the electricity bills supplied, not a certified energy audit. "
            "It follows the usual audit sequence: (1) data collection from the bills, (2) analysis of usage, "
            "cost, demand and power factor, (3) recommendations with estimated savings and payback. "
            "No on-site measurements were taken.")]
    dc = [[Paragraph(h, cellb) for h in ("Data collected", "Coverage")],
          [P("Months with usage and cost data", cell), P(cov["n_months"], cell)],
          [P("Months with maximum-demand readings", cell), P(cov["n_dem"], cell)],
          [P("Bills with line-item charges", cell), P(cov["n_items"], cell)]]
    if K.get("logger"):
        lg = K["logger"]
        dc.append([P("On-site logger readings", cell), P(f"{lg['n']:,} over {lg['days']:.1f} days", cell)])
    S += [Spacer(1, 4), table(dc, [10 * cm, 7 * cm])]

    # analysis
    S += [KeepTogether([Paragraph("Analysis: usage and cost trends", h2), P("Monthly usage (kWh)", small),
                        pic(imgs["usage"])])]
    if "rate" in imgs:
        S += [KeepTogether([Spacer(1, 6), P("Cost per kWh", small), pic(imgs["rate"])])]
    if "lf" in imgs:
        S += [KeepTogether([Spacer(1, 6), P("Load factor (%)", small), pic(imgs["lf"])])]

    if "profile" in imgs:
        S += [KeepTogether([Spacer(1, 6), P("On-site logger: average kW by hour of day", small),
                            pic(imgs["profile"])])]

    bd = res["breakdown"]
    if bd is not None and len(bd) and bd["amount"].sum() > 0:
        grand = bd["amount"].sum()
        rows = [[Paragraph(h, cellb) for h in ("Charge", "Amount", "Share")]]
        for _, r in bd.sort_values("amount", ascending=False).iterrows():
            rows.append([P(LABEL[r["item"]], cell), P(f"{cur} {r['amount']:,.0f}", cell),
                         P(f"{r['amount'] / grand * 100:.0f}%", cell)])
        S += [KeepTogether([Paragraph("Analysis: where the money goes", h2),
                            P(f"Based on {cov['n_items']} bill(s) with line items "
                              f"({cur} {grand:,.0f} in total), out of {cov['n_months']} month(s) "
                              f"of usage data ({cur} {t['spend']:,.0f}). Shares may differ in "
                              "other months.", small), Spacer(1, 4),
                            table(rows, [8 * cm, 4.5 * cm, 3 * cm]), Spacer(1, 6),
                            pic(imgs["breakdown"], 13 * cm)])]

    S += [Paragraph("Analysis: detailed findings", h2)]
    for tag, title in ((OK, "Confirmed from the bills"), (CHECK, "Needs verification before acting")):
        items = [x for tg, x in res["findings"] if tg == tag]
        if items:
            S += [Paragraph(title, ParagraphStyle("h3", parent=body, fontName="Helvetica-Bold", spaceBefore=4))]
            S += [Paragraph("&bull; " + escape(x), body) for x in items]

    # recommendations
    rec_head = Paragraph("Recommendations (ranked by estimated saving)", h2)
    if A:
        rows = [[Paragraph(h, cellb) for h in ("#", "Action", "Why", "Estimated saving", "Cost", "Payback",
                                                "Effort", "Status")]]
        for i, a in enumerate(A, 1):
            c = costs.get(a["title"]) or a.get("cost") or 0
            rows.append([P(i, cell), P(a["title"], cell), P(a["why"], cell), P(fmt_saving(a, cur), cell),
                         P(f"{cur} {c:,.0f}" if c > 0 else "-", cell), P(payback_text(a, c), cell),
                         P(a["effort"], cell), P("Confirmed" if a["tag"] == OK else "Verify first", cell)])
        S += [KeepTogether([rec_head, table(rows, [0.6 * cm, 3.1 * cm, 3.3 * cm, 2.9 * cm, 1.8 * cm, 1.8 * cm, 1.6 * cm, 1.9 * cm])])]
        S += [P("Cost is the implementation estimate entered by the preparer; '-' means not yet estimated. "
                "Payback is shown only for savings that recur every year.", small)]
        inv = [(a, costs.get(a["title"]) or a.get("cost") or 0) for a in A]
        inv = [(a, c) for a, c in inv if c > 0 and a["kind"] == "annual" and a["hi"]]
        if inv:
            tc = sum(c for _, c in inv)
            lo_s, hi_s = sum(a["lo"] or 0 for a, _ in inv), sum(a["hi"] for a, _ in inv)
            sv = f"{cur} {hi_s:,.0f}" if abs(hi_s - lo_s) < 1 else f"{cur} {lo_s:,.0f} to {hi_s:,.0f}"
            pb = f"{tc / hi_s * 12:.0f} months" if abs(hi_s - lo_s) < 1 or lo_s < 1 else \
                f"{tc / hi_s * 12:.0f} to {tc / lo_s * 12:.0f} months"
            it = [[Paragraph(h, cellb) for h in ("Investment summary (actions with a cost entered)", "")],
                  [P("Total estimated investment", cell), P(f"{cur} {tc:,.0f}", cell)],
                  [P("Combined annual saving (estimate)", cell), P(sv, cell)],
                  [P("Combined simple payback", cell), P(pb, cell)]]
            S += [Spacer(1, 6), table(it, [10 * cm, 7 * cm]),
                  P("Savings from different actions can overlap (for example solar and equipment measures "
                    "both reduce kWh), so the combined figure is an upper estimate.", small)]
    else:
        S += [rec_head, P("No action stands out from the data supplied.")]

    # next steps
    gaps = []
    if cov["n_dem"] < 6:
        gaps.append("12 months of maximum-demand readings")
    if cov["n_items"] < cov["n_months"]:
        gaps.append("line-item charges for every bill")
    steps = []
    if not K.get("logger") and any(w in a["title"].lower() for a in A
                                   for w in ("power factor", "contract demand", "demand peak", "spikes")):
        steps.append("Log the main incomer with a power analyzer for 1 to 2 weeks to confirm maximum "
                     "demand, power factor and the time of day of the peak.")
    if gaps:
        steps.append("Collect: " + "; ".join(gaps) + ".")
    if any(not costs.get(a["title"]) for a in A):
        steps.append("Obtain quotes for the recommended actions so payback can be calculated.")
    steps.append("Check every item marked 'Needs verification' against the original bill and the "
                 "current tariff order before acting.")
    S += [Paragraph("Next steps", h2)] + [Paragraph("&bull; " + escape(x), body) for x in steps]

    # assumptions
    S += [Paragraph("Assumptions", h2)]
    notes = [f"Amounts are in {cur}, as printed on the bills.",
             "Cost per kWh = total bill amount divided by kWh. Load factor = monthly kWh divided by "
             "(peak demand x hours in the month), with kW and kVA treated as equal.",
             "Savings are indicative estimates based only on the bills supplied, not guarantees."]
    for k, lab in (("energy_rate", "Energy charge per kWh"), ("demand_rate", "Demand charge per kVA per month"),
                   ("min_pct", "Minimum billing demand (% of contract)")):
        if params.get(k):
            notes.append(f"Tariff input used: {lab} = {params[k]}.")
    if params.get("pf_target"):
        notes.append(f"Capacitor sizing uses a power factor target of {params['pf_target']}. Demand is treated "
                     "as kVA unless the bill says kW.")
    if params.get("emission"):
        notes.append(f"Emissions use {params['emission']} tCO2 per MWh, as entered by the preparer.")
    if params.get("solar_kwp") and params.get("solar_yield"):
        notes.append("Solar scenario: the yield and cost per kWp were entered by the preparer and "
                     "should come from a vendor proposal. Export to the grid is ignored.")
    if any(a.get("cost") for a in A):
        notes.append("Savings for equipment measures and solar are valued at the energy charge per kWh if "
                     "entered, otherwise at the average cost per kWh from the bills.")
    if ctx.get("tariff_notes"):
        notes.append("Tariff notes: " + ctx["tariff_notes"])
    S += [Paragraph("&bull; " + escape(n), body) for n in notes]

    S += [Spacer(1, 10), P("Disclaimer: This is a bill-based desk review and not a certified energy audit. "
                           "Items marked 'Needs verification' are indicators, not conclusions, and must be "
                           "checked against the original bills and the current tariff order before any action "
                           "is taken. Where bill photos or PDFs were supplied, values were read with AI "
                           "and may contain errors.", small)]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title="Bill-Based Energy Review",
                      author=ctx["prepared_by"]).build(S, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ------------------------------- the app ---------------------------------
import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Energy Audit Dashboard", layout="wide")
st.title("Energy Audit Dashboard")
st.session_state.setdefault("gen", 0)


def check_password():
    try:
        real = st.secrets["APP_PASSWORD"]
    except Exception:
        return True
    if st.session_state.get("authed"):
        return True
    pw = st.text_input("Password", type="password")
    if pw:
        if pw == real:
            st.session_state["authed"] = True
            st.rerun()
        else:
            st.error("Wrong password.")
    return False


if not check_password():
    st.stop()


def gemini_client():
    try:
        return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    except Exception:
        st.error("Gemini key missing. Add GEMINI_API_KEY to .streamlit/secrets.toml.")
        return None


def read_bill(client, name, data):
    n = name.lower()
    mime = "application/pdf" if n.endswith(".pdf") else ("image/png" if n.endswith(".png") else "image/jpeg")
    r = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=[types.Part.from_bytes(data=data, mime_type=mime), READER_PROMPT],
        config=types.GenerateContentConfig(response_mime_type="application/json"))
    return json.loads(r.text)


def show_audit(df):
    with st.expander("Tariff details (optional, makes the analysis sharper)"):
        energy_rate = st.number_input("Energy charge per kWh", min_value=0.0, value=0.0)
        demand_rate = st.number_input("Demand charge per kVA per month", min_value=0.0, value=0.0)
        min_pct = st.number_input("Minimum billing demand (% of contract demand)",
                                  min_value=0.0, max_value=100.0, value=0.0,
                                  help="0 if demand is billed on actual readings only. "
                                       "Use the % from your tariff, or 100 if billed on contract demand.")
        tariff_notes = st.text_area("Tariff notes (optional): paste rules or penalties from the bill")
    with st.expander("Weather check (optional)"):
        use_weather = st.checkbox("Compare usage with local temperature")
        lat = st.number_input("Latitude of the site", value=28.61, format="%.2f")
        lon = st.number_input("Longitude of the site", value=77.21, format="%.2f")

    with st.expander("Advanced analysis (optional)"):
        pf_target = st.number_input("Target power factor", min_value=0.80, max_value=1.0, value=0.95, step=0.01)
        emission = st.number_input("Grid emission factor (tCO2 per MWh, 0 to skip)", min_value=0.0, value=0.0,
                                   help="Use the latest value published by the grid authority for your region.")
        st.markdown("**Rooftop solar scenario** (leave at 0 to skip)")
        solar_kwp = st.number_input("System size (kWp)", min_value=0.0, value=0.0)
        solar_yield = st.number_input("Yearly yield (kWh per kWp)", min_value=0.0, value=0.0,
                                      help="Take this from the solar vendor's proposal.")
        solar_cost = st.number_input("Cost per kWp", min_value=0.0, value=0.0)
        st.markdown("**Equipment saving calculator** (LED, motors, VFDs, etc.)")
        measures = st.data_editor(pd.DataFrame({c: pd.Series(dtype="object" if c == "measure" else "float")
                                                for c in MEASURE_COLS}),
                                  num_rows="dynamic", key="measures_editor")
        st.markdown("**On-site logger data** (CSV with a timestamp column and a kW column)")
        logger_file = st.file_uploader("Power logger CSV", type="csv", key="logger_csv")

    logger = None
    if logger_file is not None:
        try:
            logger = parse_logger(pd.read_csv(logger_file))
        except Exception as e:
            st.error(f"Could not read the logger file: {e}")

    with st.expander("Final report details", expanded=True):
        client_name = st.text_input("Client name")
        site = st.text_input("Site / location")
        prepared_by = st.text_input("Prepared by (your name or company)")
        currency = st.text_input("Currency label", value="Rs")
        company = st.text_input("Company name (optional)")
        contact = st.text_input("Contact details (optional)")
        logo_file = st.file_uploader("Logo (optional)", type=["png", "jpg", "jpeg"], key="logo")
        polish = st.checkbox("Polish the executive summary with AI (numbers are checked)", value=False)

    params = {"energy_rate": energy_rate, "demand_rate": demand_rate, "min_pct": min_pct,
              "use_weather": use_weather, "lat": lat, "lon": lon, "pf_target": pf_target,
              "emission": emission, "solar_kwp": solar_kwp, "solar_yield": solar_yield,
              "solar_cost": solar_cost, "measures": measures, "logger": logger}
    res = analyze(df, params)
    u = res["usage"]
    if u.empty:
        st.error("No rows have kWh. Add kWh to at least one month in the first tab.")
        return
    res = extend(res, df, params)
    for w in res["warnings"]:
        st.warning(w)

    t = res["totals"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Total spend", f"{t['spend']:,.0f}")
    c2.metric("Total kWh", f"{t['kwh']:,.0f}")
    c3.metric("Avg cost per kWh", f"{t['rate']:.2f}")

    st.subheader("Monthly usage (kWh)")
    st.bar_chart(u.set_index("month")["kwh"])
    if res["price_ok"]:
        st.subheader("Cost per kWh")
        st.line_chart(u.set_index("month")["rate"])
    if res["breakdown"] is not None and len(res["breakdown"]):
        st.subheader("Where the money goes")
        st.bar_chart(res["breakdown"].set_index("item")["amount"])
    if u["load_factor"].notna().any():
        st.subheader("Load factor (%)")
        st.line_chart(u.set_index("month")["load_factor"])
    if u["expected_kwh"].notna().any():
        st.subheader("Actual vs weather-expected kWh")
        st.line_chart(u.set_index("month")[["kwh", "expected_kwh"]])

    st.subheader("Findings")
    for tag, text in res["findings"]:
        mark = "✅ Confirmed" if tag == OK else "⚠️ Verify"
        st.write(f"**{mark}:** {text}")

    st.divider()
    st.subheader("Final report")
    costs = {}
    if res["actions"]:
        with st.expander("Estimated cost of each action (optional, gives payback in the report)"):
            for a in res["actions"]:
                costs[a["title"]] = st.number_input(a["title"], min_value=0.0, value=float(a.get("cost") or 0),
                                                    key="cost_" + a["title"])
    if st.button("Generate final report (PDF)", type="primary"):
        if not client_name.strip() or not prepared_by.strip():
            st.error("Fill in Client name and Prepared by under 'Final report details'.")
        else:
            ctx = {"client": client_name.strip(), "site": site.strip(),
                   "prepared_by": prepared_by.strip(),
                   "currency": re.sub(r"\d", "", currency).strip() or "Rs",
                   "tariff_notes": tariff_notes.strip(), "costs": costs,
                   "company": company.strip(), "contact": contact.strip(),
                   "logo": logo_file.getvalue() if logo_file is not None else None}
            summary = build_summary(res, ctx)
            if polish:
                client = gemini_client()
                if client:
                    try:
                        acts = "\n".join(f"- {a['title']}: {a['why']} Saving: {fmt_saving(a, ctx['currency'])}"
                                         for a in res["actions"][:3])
                        summary = polish_summary(client, summary, acts)
                    except Exception as e:
                        st.warning(f"AI polish failed, using the standard summary: {e}")
            try:
                with st.spinner("Building report..."):
                    st.session_state["report_pdf"] = build_pdf(
                        res, ctx, summary, params)
                    st.session_state["report_xlsx"] = build_xlsx(res, ctx)
                    st.session_state["report_name"] = (
                        "Energy_Review_" + re.sub(r"[^A-Za-z0-9]+", "_", ctx["client"]).strip("_")
                        + "_" + date.today().strftime("%Y%m%d") + ".pdf")
            except Exception as e:
                st.error(f"Could not build the report: {e}")
    if st.session_state.get("report_pdf"):
        st.download_button("Download report (PDF)", st.session_state["report_pdf"],
                           st.session_state["report_name"], "application/pdf")
        if st.session_state.get("report_xlsx"):
            st.download_button("Download data and findings (Excel)", st.session_state["report_xlsx"],
                               st.session_state["report_name"].replace(".pdf", ".xlsx"),
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.caption("Regenerate after changing any numbers or settings above.")

    if st.button("Quick AI notes (on screen only)"):
        client = gemini_client()
        if client:
            lines = [f"[{tag}] {text}" for tag, text in res["findings"]]
            prompt = ("You are an energy auditor for a small business. Using only the findings below, "
                      "write a short plain-language audit report with the top 3 actions to cut the bill. "
                      "Rules: every action must quote a number from the findings and say whether it is "
                      "'Confirmed from bill' or 'Needs verification' as tagged. Give savings only as the "
                      "ranges stated in the findings, never as a single guaranteed number. Do not suggest "
                      "switching supplier or tariff, and do not call a price change an error unless a "
                      "finding says the bill does not add up. If the data is too thin for an action, say "
                      "what extra data is needed (full-year demand readings, line items, hourly meter data). "
                      "Do not invent numbers.\n\n" + "\n".join(lines) +
                      "\n\nTariff notes: " + (tariff_notes or "none"))
            with st.spinner("Writing report..."):
                r = client.models.generate_content(model="gemini-3.5-flash", contents=prompt)
            st.write(r.text)


tab1, tab2 = st.tabs(["1. Read bills", "2. Audit"])

with tab1:
    st.caption("Upload bill photos or PDFs (one PDF per bill works best), or a CSV you already have. "
               "If a month appears twice, the rows are merged.")
    files = st.file_uploader("Bill photos or PDFs", type=["jpg", "jpeg", "png", "pdf"],
                             accept_multiple_files=True)
    add_history = st.checkbox("Also add months from each bill's history table", value=True)

    if files and st.button("Read bills"):
        client = gemini_client()
        if client:
            responses = []
            with st.spinner("Reading bills..."):
                for f in files:
                    try:
                        responses.append((f.name, read_bill(client, f.name, f.getvalue())))
                    except Exception as e:
                        st.error(f"Could not read {f.name}: {e}")
            rows = rows_from_responses(responses, add_history)
            if rows:
                st.session_state["base"] = pd.DataFrame(rows).reindex(columns=READER_COLS)
                st.session_state["gen"] += 1

    csv_file = st.file_uploader("...or upload a CSV you already have", type="csv")
    if csv_file is None:
        st.session_state["csv_name"] = None
    elif st.session_state.get("csv_name") != csv_file.name:
        st.session_state["csv_name"] = csv_file.name
        st.session_state["base"] = pd.read_csv(csv_file)
        st.session_state["gen"] += 1

    st.session_state["audit_df"] = None
    base = st.session_state.get("base")
    if base is not None:
        st.subheader("Check these numbers against the bills")
        st.caption("The AI can misread digits. Double-click a cell to fix it. You can add or delete rows.")
        edited = st.data_editor(base, num_rows="dynamic", key=f"editor{st.session_state['gen']}")
        try:
            audit_df = to_audit(edited)
            st.session_state["audit_df"] = audit_df
            if "demand_unit" in audit_df.columns:
                units = audit_df["demand_unit"].dropna().unique().tolist()
                if units:
                    st.info("Demand unit on the bills: " + ", ".join(map(str, units)))
            st.success(f"{len(audit_df)} month(s) ready. Open the Audit tab.")
            st.download_button("Download clean CSV",
                               audit_df.drop(columns=["source"], errors="ignore").to_csv(index=False),
                               "bills_clean.csv", "text/csv")
        except Exception as e:
            st.error(f"Fix the table first: {e}")

with tab2:
    audit_df = st.session_state.get("audit_df")
    if audit_df is None:
        st.info("Read some bills or upload a CSV in the first tab to start.")
    else:
        show_audit(audit_df)
