import json
import numpy as np
import pandas as pd
import requests

NUM_COLS = ["kwh", "amount", "gross_amount", "max_demand_kva", "contracted_kva",
            "power_factor", "total_current_charges", "fixed_charge", "energy_charge",
            "demand_charge", "fuel_adjustment", "duty_tax", "pf_adjustment", "subsidy_rebate"]
ITEMS = ["fixed_charge", "energy_charge", "demand_charge",
         "fuel_adjustment", "duty_tax", "pf_adjustment"]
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
    F, W = [], []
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
            parts = [f"{r['item'].replace('_', ' ')} {r['amount'] / grand * 100:.0f}%"
                     for _, r in breakdown.sort_values("amount", ascending=False).iterrows()
                     if abs(r["amount"]) >= 0.005 * grand]
            F.append((OK, f"Where the money goes ({len(items)} bill(s) with line items, "
                          f"{grand:,.0f} in total): " + ", ".join(parts) + "."))
        pen = items["pf_adjustment"].clip(lower=0).sum()
        inc = -items["pf_adjustment"].clip(upper=0).sum()
        if pen > 0:
            F.append((OK, f"Power factor penalty charged: {pen:,.0f}. Raising the power factor "
                          "(for example with a capacitor bank) can reduce or remove it."))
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
                amt = f"{s_lo:,.0f} to {s_hi:,.0f}" if abs(s_hi - s_lo) >= 1 else f"about {s_hi:,.0f}"
                txt += (f" Estimated saving: {amt} per year, assuming "
                        f"the demand charge applies to the higher of actual demand and {p['min_pct']:.0f}% "
                        "of contract demand.")
            else:
                txt += " Enter the demand charge rate and minimum billing percentage to estimate the saving."
            txt += " Check the utility's rules before applying for a change."
            F.append((CHECK, txt))

    lf = u["load_factor"].dropna()
    if len(lf):
        avg = lf.mean()
        F.append((OK, f"Approximate load factor was {avg:.0f}% (kWh divided by peak demand times hours; "
                      "kW and kVA treated as equal)."))
        if avg < 40:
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

    return {"findings": F, "warnings": W, "totals": totals, "usage": u,
            "breakdown": breakdown, "price_ok": price_ok}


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

    res = analyze(df, {"energy_rate": energy_rate, "demand_rate": demand_rate, "min_pct": min_pct,
                       "use_weather": use_weather, "lat": lat, "lon": lon})
    u = res["usage"]
    if u.empty:
        st.error("No rows have kWh. Add kWh to at least one month in the first tab.")
        return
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

    if st.button("Write audit report"):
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
