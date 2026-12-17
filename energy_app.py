import io
import json
import re
from datetime import date
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
import requests

from msedcl_parser import parse_msedcl_pdf, to_app_row
from recommendations import add_recommendations
from msme_suite import render_suite, pack_entries, unpack_entries, SAVE_EDITOR_KEYS
from access import UsageStore, parse_codes, check_login, ADMIN_LABEL
import markets as MK
from us_tools import render_us_tools
import energy_core as EC
import auditor_ui
import report_extras
try:
    import home_checks as HC
    HAVE_CHECKS = True
except ImportError:           # home_checks.py missing: the envelope checks are switched off
    HAVE_CHECKS = False
try:
    import home_plan as HP
    HAVE_PLAN = True
except ImportError:           # home_plan.py missing: the home plan and plug-load sections are switched off
    HAVE_PLAN = False
try:
    import rvalue as RV
    HAVE_RVAL = True
except ImportError:           # rvalue.py missing: the R-value calculator is switched off
    HAVE_RVAL = False
try:
    import states_loader as SL
    HAVE_STATES = True
except (ImportError, OSError, ValueError):   # states_loader.py or states.json missing: the pre-check is switched off
    HAVE_STATES = False
try:
    from projection import project_series, backtest, make_projection_chart, METHOD_LABEL
    HAVE_PROJ = True
except ImportError:          # projection.py missing: the report is built without the projection section
    HAVE_PROJ = False

NUM_COLS = ["kwh", "kvah", "units", "amount", "gross_amount", "max_demand_kva", "contracted_kva",
            "power_factor", "total_current_charges", "fixed_charge", "demand_charge", "wheeling_charge",
            "energy_charge", "tod_charge", "fuel_adjustment", "duty_tax", "tax_on_sale", "excess_demand",
            "tcs", "pf_adjustment", "subsidy_rebate", "prompt_payment_discount", "billed_demand",
            "demand_rate", "energy_rate", "min_billing_pct", "pct75_highest_md", "ed_pct",
            "tod_a_units", "tod_b_units", "tod_c_units", "tod_d_units", "tod_c_rate", "tod_d_rate",
            "grid_support_charge", "incremental_rebate", "bulk_rebate", "lf_incentive", "rebate_rate",
            "solar_capacity_kw", "solar_gen_kwh", "export_kwh", "import_kwh",
            "on_peak_kwh", "mid_peak_kwh", "off_peak_kwh", "on_peak_rate", "mid_peak_rate", "off_peak_rate",
            "on_peak_kw"]
ITEMS = ["fixed_charge", "demand_charge", "wheeling_charge", "energy_charge", "tod_charge",
         "fuel_adjustment", "duty_tax", "tax_on_sale", "grid_support_charge", "excess_demand", "tcs",
         "pf_adjustment", "incremental_rebate", "bulk_rebate", "lf_incentive"]   # credits are negative amounts
LABEL = {"fixed_charge": "Fixed charge", "demand_charge": "Demand charge",
         "wheeling_charge": "Wheeling charge", "energy_charge": "Energy charge",
         "tod_charge": "Time-of-day (TOD) adjustment", "fuel_adjustment": "Fuel adjustment (FAC)",
         "duty_tax": "Electricity duty", "tax_on_sale": "Tax on sale",
         "excess_demand": "Excess demand charge", "tcs": "Tax collected at source",
         "pf_adjustment": "Power factor adjustment", "grid_support_charge": "Grid support charge",
         "incremental_rebate": "Incremental consumption rebate", "bulk_rebate": "Bulk consumption rebate",
         "lf_incentive": "Load factor incentive"}
OK = "Confirmed from bill"
CHECK = "Needs verification"
def _lc(label):
    """Lower-case a charge label for a sentence but keep the acronyms upper-case."""
    return label.lower().replace("(fac)", "(FAC)").replace("(tod)", "(TOD)")


HIST_PCT = 0.75   # India (MSEDCL): 75% of the highest demand in the preceding 11 months. US ratchets are
                  # utility-specific and are entered by the preparer in the demand tool.
MKT = MK.get_market(None)   # replaced from the sidebar selection when the app runs

READER_COLS = ["month", "kwh", "kvah", "total_current_charges", "amount_payable", "demand_charge",
               "wheeling_charge", "energy_charge", "tod_charge", "fuel_adjustment", "duty_tax",
               "tax_on_sale", "excess_demand", "tcs", "fixed_charge", "pf_adjustment", "subsidy_rebate",
               "prompt_payment_discount", "max_demand", "contract_demand", "billed_demand", "demand_rate",
               "energy_rate", "min_billing_pct", "pct75_highest_md", "ed_pct", "demand_unit",
               "power_factor", "tariff_category", "tod_a_units", "tod_b_units", "tod_c_units",
               "tod_d_units", "tod_c_rate", "tod_d_rate", "grid_support_charge", "incremental_rebate", "bulk_rebate",
               "lf_incentive", "rebate_rate", "pct75_highest_md_month", "source",
               "solar_capacity_kw", "solar_gen_kwh", "export_kwh", "import_kwh",
               "on_peak_kwh", "mid_peak_kwh", "off_peak_kwh", "on_peak_rate", "mid_peak_rate", "off_peak_rate",
               "on_peak_kw"]

READER_PROMPT = """You are reading an electricity bill. Return ONLY JSON in this shape:
{
 "current": {
  "month": "YYYY-MM of the consumption period, not the bill date",
  "kwh": number, "kvah": number,
  "total_current_charges": number, "amount_payable": number,
  "fixed_charge": number, "demand_charge": number, "wheeling_charge": number,
  "energy_charge": number, "tod_charge": number, "fuel_adjustment": number,
  "duty_tax": number, "tax_on_sale": number, "excess_demand": number, "tcs": number,
  "pf_adjustment": number, "subsidy_rebate": number, "prompt_payment_discount": number,
  "max_demand": number, "contract_demand": number, "billed_demand": number,
  "demand_rate": number, "energy_rate": number, "min_billing_pct": number,
  "demand_unit": "kW or kVA", "power_factor": number, "tariff_category": "text",
  "tod_a_units": number, "tod_b_units": number, "tod_c_units": number, "tod_d_units": number,
  "tod_c_rate": number, "tod_d_rate": number,
  "grid_support_charge": number, "incremental_rebate": number, "bulk_rebate": number,
  "lf_incentive": number, "rebate_rate": number,
  "pct75_highest_md": number, "pct75_highest_md_month": "JUN", "ed_pct": number,
  "solar_capacity_kw": number, "solar_gen_kwh": number, "export_kwh": number, "import_kwh": number
 },
 "history": [{"month": "YYYY-MM", "kvah": number, "power_factor": number, "max_demand": number}]
}
Rules: use null for anything not printed on the bill. Plain numbers only, no commas or
currency symbols. Each charge goes in its OWN field: duty_tax is electricity duty only; tax on
sale, wheeling and the time-of-day (TOD) adjustment are separate fields. Prompt payment discount
is its own field and is NOT a subsidy. pf_adjustment is positive for a penalty and negative for
an incentive. subsidy_rebate is positive when it reduces the bill. Grid support charge is its own debit field. Consumption rebates and the load factor
incentive are credits: give incremental_rebate, bulk_rebate and lf_incentive as NEGATIVE numbers.
solar_capacity_kw is the "Solar Capacity" on the first page, solar_gen_kwh the "Total Solar Generation Units",
export_kwh and import_kwh the TOTAL row of the Rooftop RE Energy Settlement table; use null if the bill has no solar.
Note that "kwh" must be the printed Total Consumption (net of any solar adjustment), not the gross meter difference.
pct75_highest_md is the number printed beside "75% of highest demand in the preceding 11 months"
and pct75_highest_md_month its month. ed_pct is the electricity duty rate in %. Copy printed values only;
never calculate or guess. If the bill bills energy on kVAh, put the kVAh in "kvah".
"history" is the past-consumption table if the bill has one, else []. If the history is a bar
chart, use the kVAh printed above the blue current-year bars and never mix kWh and kVAh.
Do NOT include names, addresses, phone numbers, or consumer or account numbers."""

HISTORY_PROMPT = """This is an MSEDCL electricity bill. Read ONLY its charts and return ONLY JSON:
{"history": [{"month": "YYYY-MM", "kvah": number, "power_factor": number, "max_demand": number}]}
kvah = the number printed above each blue CURRENT YEAR bar in the CONSUMPTION TREND chart (ignore
the orange previous-year bars). power_factor = the number printed above each bar in the Power
Factor Trend chart. max_demand = the orange Recorded Demand line in the KVAMD chart, estimated
from the axis to the nearest 5 (it is not printed, so it is approximate). Months run left to right
and end with the bill month. Use null where unreadable. Do NOT include names, addresses or numbers."""


# ---------------------------- small formatting helpers ----------------------------
def rt(x):
    """A price per unit: 4 decimals below 1 (0.0585) so it never reads '0.07 to 0.07', 2 decimals above."""
    x = float(x)
    return f"{x:.4f}" if abs(x) < 1 else f"{x:.2f}"


def nice_name(name):
    """'LED RETRO' -> 'LED retro', 'COMPRESSOR' -> 'Compressor': short words stay as typed, long all-caps words are lower-cased."""
    words = str(name).strip().split()
    if words and all(w.isupper() for w in words if w.isalpha()):
        words = [w if len(w) <= 3 else w.lower() for w in words]
        if words and words[0].islower():
            words[0] = words[0].capitalize()
    return " ".join(words)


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
    if "month" not in d.columns or not ({"kwh", "kvah"} & set(d.columns)):
        raise ValueError("The table needs a month column and a kwh or kvah column.")

    def col(n):
        return pd.to_numeric(d[n], errors="coerce") if n in d.columns else pd.Series(np.nan, index=d.index)

    d["amount"] = col("amount").fillna(col("amount_payable"))
    d["gross_amount"] = col("gross_amount").fillna(col("total_current_charges"))
    d["max_demand_kva"] = col("max_demand_kva").fillna(col("max_demand"))
    d["contracted_kva"] = col("contracted_kva").fillna(col("contract_demand"))
    kw, kv = col("kwh"), col("kvah")
    calc_pf = (kw / kv).where((kw / kv > 0) & (kw / kv <= 1))
    d["power_factor"] = col("power_factor").fillna(calc_pf)
    # usage basis: use kVAh when it covers at least as many months as kWh, so units are never mixed
    use_kvah = kv.notna().any() and kv.notna().sum() >= kw.notna().sum()
    d["units"] = kv if use_kvah else kw
    d["unit"] = "kVAh" if use_kvah else "kWh"
    return prepare(d)


def rows_from_responses(responses, include_history=True, demand_unit="kVA"):
    cur_rows, hist_rows = [], []
    for fname, data in responses:
        cur = dict(data.get("current") or {})
        cur["source"] = fname
        cur_rows.append(cur)
        for h in data.get("history") or []:
            hist_rows.append({"month": h.get("month"), "kvah": h.get("kvah"),
                              "power_factor": h.get("power_factor"), "max_demand": h.get("max_demand"),
                              "kwh": h.get("kwh"), "amount_payable": h.get("amount_payable"),
                              "demand_unit": demand_unit if h.get("max_demand") is not None else None,
                              "source": fname + " (history, chart values approximate)"})
    rows = list(cur_rows)
    if include_history:
        seen = {r.get("month") for r in cur_rows}
        for h in hist_rows:
            if h["month"] and h["month"] not in seen:
                seen.add(h["month"])
                rows.append(h)
    return rows


# ------------------------------- analysis --------------------------------
def annual_basis(u):
    """Units for a full year. Uses the latest 12 consecutive months when they are available; otherwise scales the
    months available and says so, because a single month can sit well above or below the yearly average."""
    if u is None or len(u) == 0:
        return 0.0, 0, ""
    uu = u.sort_values("month")
    last12 = uu.tail(12)
    span = (pd.Period(last12["month"].iloc[-1]) - pd.Period(last12["month"].iloc[0])).n + 1
    if len(last12) == 12 and span == 12:
        return float(last12["units"].sum()), 12, "the latest 12 months"
    n = len(uu)
    return float(uu["units"].mean()) * 12, n, (f"scaled up from {n} month(s); a single month can be well above or "
                                               "below the yearly average, so read the 12-month charts for a firm figure")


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
    p = dict(p)
    auto = []

    def fill(key, colname, label):
        if not p.get(key) and colname in df.columns and df[colname].notna().any():
            p[key] = float(df[colname].dropna().iloc[-1])
            auto.append(f"{label}: {p[key]:g} (read from the bill)")

    energy_user = bool(p.get("energy_rate"))     # typed by the preparer: applies to every month
    demand_user = bool(p.get("demand_rate"))
    fill("energy_rate", "energy_rate", "Energy charge per unit")
    fill("demand_rate", "demand_rate", f"Demand charge per {p.get('demand_unit') or 'kVA'} per month")
    fill("min_pct", "min_billing_pct", "Minimum billing demand (% of contract)")
    fill("rebate_rate", "rebate_rate", "Consumption rebate per unit")
    p.setdefault("rebate_rate", 0)
    p.setdefault("energy_rate", 0)
    p.setdefault("demand_rate", 0)
    p.setdefault("min_pct", 0)

    def act(title, why, tag, effort, kind="none", lo=None, hi=None, note=""):
        A.append(dict(title=title, why=why, tag=tag, effort=effort, kind=kind,
                      lo=lo, hi=hi, note=note,
                      basis="assumed" if "assum" in (note or "").lower() else None))

    df = df.copy()
    unit = str(df["unit"].dropna().iloc[0]) if "unit" in df.columns and df["unit"].notna().any() else "kWh"
    K["unit"] = unit
    df["cost"] = df["gross_amount"].fillna(df["amount"])
    K["cost_basis"] = "gross" if df["gross_amount"].notna().any() else "net"
    u = df[df["units"] > 0].copy()
    skipped = len(df) - len(u)
    if skipped:
        W.append(f"{skipped} row(s) have no {unit} and were left out of the usage and price analysis.")
    u["rate"] = u["cost"] / u["units"]
    u["days"] = u["month"].apply(lambda m: pd.Period(m).days_in_month)
    u["load_factor"] = np.where(u["max_demand_kva"] > 0,
                                u["units"] / (u["max_demand_kva"] * u["days"] * 24) * 100, np.nan)
    contract_all = df["contracted_kva"].dropna()
    cd_last = float(contract_all.iloc[-1]) if len(contract_all) else np.nan
    kv_basis = u["units"] if unit == "kVAh" else u["kvah"]
    u["lf_bill"] = np.where((kv_basis > 0) & (cd_last > 0), kv_basis / (cd_last * u["days"] * 24) * 100, np.nan)
    u["temp"] = np.nan
    u["expected_kwh"] = np.nan

    # totals use only months that have BOTH a bill amount and usage, so the rate is never diluted
    priced = u[u["cost"].notna()]
    spend, punits = priced["cost"].sum(), priced["units"].sum()
    totals = {"spend": spend, "units": punits, "rate": spend / punits if punits else np.nan,
              "all_units": u["units"].sum(), "n_priced": len(priced)}
    if len(priced) < len(u):
        W.append(f"{len(u) - len(priced)} month(s) have usage but no bill amount (for example months taken "
                 "from a bill's history chart). Spend and cost per unit use only the "
                 f"{len(priced)} month(s) with an amount.")

    ann_units, ann_n, ann_note = annual_basis(u)
    ann_spend = ann_units * totals["rate"] if pd.notna(totals["rate"]) else 0.0
    price_ok = False
    subsidised = df["subsidy_rebate"].abs().sum() > 0 or (
        p.get("market", "India") == "India" and len(priced) and priced["rate"].median() < 1)
    if subsidised:
        W.append("A subsidy is present or cost per unit looks too low, so price findings were "
                 "skipped. Use a gross_amount column with the full charge before subsidy.")
    elif len(priced) >= 4:
        price_ok = True
        up = priced.copy()
        if len(up) >= 6:
            first, last = up["rate"].iloc[:3].mean(), up["rate"].iloc[-3:].mean()
            F.append((OK, f"Cost per {unit} moved from {rt(first)} (first 3 priced months) to "
                          f"{rt(last)} (last 3 priced months), a change of {(last / first - 1) * 100:.0f}%."))
        up["prev"] = up["rate"].shift(1)
        up["prev_month"] = up["month"].shift(1)
        up["prev_units"] = up["units"].shift(1)
        up["prev_cost"] = up["cost"].shift(1)
        PER_UNIT = ["energy_charge", "wheeling_charge", "tod_charge", "fuel_adjustment", "grid_support_charge"]

        def var_rate(row):
            if "energy_charge" not in row.index or pd.isna(row["energy_charge"]) or not row["units"] > 0:
                return np.nan
            return sum(float(row[c]) for c in PER_UNIT if c in row.index and pd.notna(row[c])) / float(row["units"])

        jumped, explained = set(), set()
        for _, r in up[up["rate"] > 1.08 * up["prev"]].iterrows():
            extra = (r["rate"] - r["prev"]) * r["units"]
            jumped.add(r["month"])
            if "energy_rate" in up.columns and pd.notna(r["prev_month"]):
                _pr = up.loc[up["month"] == r["prev_month"], "energy_rate"]
                if len(_pr) and pd.notna(_pr.iloc[0]) and pd.notna(r["energy_rate"]) and _pr.iloc[0] > 0 \
                        and abs(r["energy_rate"] / _pr.iloc[0] - 1) > 0.01:
                    explained.add(r["month"])
                    F.append((OK, f"The energy rate printed on the bills changed from {_pr.iloc[0]:g} to "
                                  f"{r['energy_rate']:g} per {unit} in {r['month']} "
                                  f"({(r['energy_rate'] / _pr.iloc[0] - 1) * 100:+.0f}%). Cost per {unit} rose "
                                  f"{(r['rate'] / r['prev'] - 1) * 100:.0f}% because of this tariff change, "
                                  "not because of a billing error."))
                    continue
            vr = var_rate(r)
            vp = var_rate(up[up["month"] == r["prev_month"]].iloc[0]) if pd.notna(r["prev_month"]) else np.nan
            if np.isfinite(vr) and np.isfinite(vp) and vp > 0 and abs(vr / vp - 1) < 0.03:
                explained.add(r["month"])
                fx, fx_p = r["cost"] - vr * r["units"], r["prev_cost"] - vp * r["prev_units"]
                F.append((OK, f"Cost per {unit} rose {(r['rate'] / r['prev'] - 1) * 100:.0f}% in {r['month']} "
                              f"({rt(r['prev'])} to {rt(r['rate'])}), but the charges that scale with {unit} (energy, fuel "
                              f"adjustment, riders) did not change ({rt(vp)} to {rt(vr)} per {unit}). The rise comes from "
                              f"demand, fixed and tax charges of about {fx:,.0f} being spread over {r['units']:,.0f} {unit} "
                              f"instead of {fx_p:,.0f} over {r['prev_units']:,.0f} the month before. This is not a billing error."))
            else:
                F.append((CHECK, f"Cost per {unit} rose {(r['rate'] / r['prev'] - 1) * 100:.0f}% in "
                                 f"{r['month']} ({rt(r['prev'])} to {rt(r['rate'])}), about {extra:,.0f} "
                                 "more than at the previous month's rate. This may be a fuel adjustment "
                                 "or tariff change, not necessarily an error. Check what changed on that bill."))
        # a step in the printed energy rate that is too small to trip the 8% cost-per-unit test above (for example
        # 0.072 to 0.077 is +7%, and demand and fixed charges dilute it further) is still a tariff change: name it,
        # price it, and keep the months at the new rate out of the "unusual month" test below.
        stepped = set()
        if "energy_rate" in up.columns and up["energy_rate"].notna().sum() >= 3:
            er = up[["month", "energy_rate"]].dropna().reset_index(drop=True)
            er_chg = er["energy_rate"] / er["energy_rate"].shift(1) - 1
            for j in er.index[er_chg.abs() > 0.01]:
                m0, old_r, new_r = er.loc[j, "month"], float(er.loc[j - 1, "energy_rate"]), float(er.loc[j, "energy_rate"])
                if old_r <= 0:
                    continue
                at_new = [m0]
                for k_ in range(j + 1, len(er)):
                    if abs(er.loc[k_, "energy_rate"] / new_r - 1) <= 0.01:
                        at_new.append(er.loc[k_, "month"])
                    else:
                        break
                stepped.update(at_new)
                if m0 in explained:
                    continue                                   # already named by the cost-per-unit test above
                yearly = (new_r - old_r) * ann_units
                basis = ("the latest 12 months of use" if ann_n == 12 else
                         f"yearly use scaled up from {ann_n} month(s)")
                row_ = up[up["month"] == m0].iloc[0]
                cpu_rise = (row_["rate"] / row_["prev"] - 1) * 100 if pd.notna(row_["prev"]) and row_["prev"] > 0 else np.nan
                cpu_txt = (f" Cost per {unit} rose {cpu_rise:.1f}% that month for this reason, not because of a billing error."
                           if np.isfinite(cpu_rise) else "")
                F.append((OK, f"Tariff change: the energy rate printed on the bills went from {old_r:g} to {new_r:g} per "
                              f"{unit} in {m0} ({(new_r / old_r - 1) * 100:+.1f}%) and has stayed there for "
                              f"{len(at_new)} bill(s). At {basis} that is about {yearly:,.0f} a year more on the energy "
                              f"charge alone, before sales tax.{cpu_txt}"))
                K.setdefault("rate_steps", []).append({"month": m0, "old": old_r, "new": new_r, "yearly": float(yearly),
                                                         "bills_at_new": len(at_new)})
        big = up[(up["rate"] > 1.08 * up["prev"]) & ~up["month"].isin(explained)]
        if len(big):
            extra_all = ((big["rate"] - big["prev"]) * big["units"])
            i = extra_all.idxmax()
            act(f"Check the {big.loc[i, 'month']} bill for the rise in cost per {unit}",
                f"Cost per {unit} went from {rt(big.loc[i, 'prev'])} to {rt(big.loc[i, 'rate'])}.",
                CHECK, "Low", kind="oneoff", lo=0, hi=float(extra_all.loc[i]),
                note="one-off, and only if the rise proves to be a billing error")
        if len(up) >= 8:
            z = mod_z(up["rate"])
            med = up["rate"].median()
            for i in up.index[z.abs() > 3.5]:
                if up.loc[i, "month"] not in jumped and up.loc[i, "month"] not in stepped:
                    F.append((CHECK, f"Cost per {unit} in {up.loc[i, 'month']} ({rt(up.loc[i, 'rate'])}) "
                                     f"is unusual compared with this client's other months (median {rt(med)})."))

    items = df[df[ITEMS].notna().any(axis=1)]
    breakdown = None
    if len(items):
        tot = items[ITEMS].fillna(0).sum()
        breakdown = pd.DataFrame({"item": ITEMS, "amount": tot.values})
        breakdown = breakdown[breakdown["amount"] != 0]
        net = tot.sum()
        grand = tot[tot > 0].sum()              # shares are of the gross charges; rebates are shown separately
        credits = -tot[tot < 0].sum()
        K["rebates"] = float(credits)
        if grand > 0:
            parts = [f"{_lc(LABEL[r['item']])} {r['amount'] / grand * 100:.0f}%"
                     for _, r in breakdown[breakdown["amount"] > 0].sort_values("amount", ascending=False).iterrows()
                     if r["amount"] >= 0.005 * grand]
            tail = (f" Rebates and incentives of {credits:,.0f} are deducted, leaving a net bill amount of {net:,.0f}." if credits > 0 else "")
            F.append((OK, f"Where the money goes ({len(items)} bill(s) with line items, "
                          f"{grand:,.0f} gross itemised charges): " + ", ".join(parts) + "." + tail))
        pen = items["pf_adjustment"].clip(lower=0).sum()
        inc = -items["pf_adjustment"].clip(upper=0).sum()
        if pen > 0:
            F.append((OK, f"Power factor penalty charged: {'' if p.get('market', 'India') == 'India' else '$'}{pen:,.0f}. Raising the power factor "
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
        ex = items["excess_demand"].fillna(0).sum()
        if ex > 0:
            F.append((OK, f"Excess demand charges of {ex:,.0f} were billed. Recorded demand went above the "
                          "contract demand, so review the contract demand."))
        chk = items[items["total_current_charges"].notna() & (items[ITEMS].notna().sum(axis=1) >= 3)]
        for _, r in chk.iterrows():
            s = r[ITEMS].fillna(0).sum()
            if abs(s - r["total_current_charges"]) > max(2.0, 0.002 * r["total_current_charges"]):
                F.append((CHECK, f"In {r['month']} the line items add up to {s:,.0f} but the bill total "
                                 f"is {r['total_current_charges']:,.0f} (difference "
                                 f"{r['total_current_charges'] - s:,.0f}). A charge may be missing "
                                 "from the list or misread, so check the bill."))
        ppd = items["prompt_payment_discount"].dropna()
        if len(ppd) and ppd.sum() > 0:
            F.append((OK, f"A prompt payment discount of about {ppd.mean():,.0f} a month "
                          f"({ppd.mean() * 12:,.0f} a year) is available when the bill is paid by the early "
                          "date. Missing it also adds delay charges, so keep paying before that date."))

    f_min = p["min_pct"] / 100
    if p["energy_rate"] > 0:
        for _, r in df[df["energy_charge"].notna()].iterrows():
            bu = r["kvah"] if unit == "kVAh" and pd.notna(r["kvah"]) else r["units"]
            if pd.isna(bu):
                continue
            # use the rate printed for THIS month when the bills carry one (rates change during the year);
            # a rate typed by the preparer still applies to every month
            row_rate = r["energy_rate"] if ("energy_rate" in df.columns and pd.notna(r["energy_rate"])
                                            and r["energy_rate"] > 0 and not energy_user) else p["energy_rate"]
            exp = bu * row_rate
            if exp > 0 and abs(r["energy_charge"] - exp) > 0.03 * exp:
                F.append((CHECK, f"Energy charge in {r['month']} was {r['energy_charge']:,.0f}, but "
                                 f"{bu:,.0f} {unit} at the rate {row_rate:g} would be {exp:,.0f}. "
                                 "Slab rates or tiers may explain this; compare with the " + MK.get_market(p.get("market"))["tariff_doc"] + "."))
                if r["energy_charge"] > exp:
                    act(f"Ask the utility to correct the {r['month']} energy charge",
                        f"The energy charge was {r['energy_charge']:,.0f} but {bu:,.0f} {unit} at {row_rate:g} is {exp:,.0f}.",
                        OK, "Low", kind="oneoff", lo=float(r["energy_charge"] - exp), hi=float(r["energy_charge"] - exp),
                        note="one-off refund if the utility confirms the error (calculated from the bill)")
    if p["demand_rate"] > 0:
        rows = df[df["demand_charge"].notna() & (df["billed_demand"].notna() |
                                                 (df["max_demand_kva"].notna() & df["contracted_kva"].notna()))]
        for _, r in rows.iterrows():
            billing = r["billed_demand"] if pd.notna(r["billed_demand"]) else \
                max(r["max_demand_kva"], f_min * r["contracted_kva"])
            drate = p["demand_rate"] if demand_user or pd.isna(r.get("demand_rate")) else float(r["demand_rate"])
            exp = billing * drate
            if exp > 0 and abs(r["demand_charge"] - exp) > 0.03 * exp:
                F.append((CHECK, f"Demand charge in {r['month']} was {r['demand_charge']:,.0f}, but "
                                 f"{billing:.1f} billing demand at {drate:g} would be {exp:,.0f}."))
                if r["demand_charge"] > exp:
                    act(f"Ask the utility to correct the {r['month']} demand charge",
                        f"The demand charge was {r['demand_charge']:,.0f} but {billing:.1f} billing demand at "
                        f"{drate:g} is {exp:,.0f}.",
                        OK, "Low", kind="oneoff", lo=float(r["demand_charge"] - exp), hi=float(r["demand_charge"] - exp),
                        note="one-off refund if the utility confirms the error (calculated from the bill)")

    # ----- existing on-site solar (net metering): billed units are net of exports -----
    if "solar_gen_kwh" in df.columns and df["solar_gen_kwh"].fillna(0).gt(0).any():
        sr = df[df["solar_gen_kwh"].fillna(0) > 0].iloc[-1]
        gen = float(sr["solar_gen_kwh"])
        exp_ = float(sr["export_kwh"]) if pd.notna(sr.get("export_kwh")) else 0.0
        capk = float(sr["solar_capacity_kw"]) if pd.notna(sr.get("solar_capacity_kw")) else 0.0
        billed_kwh = float(sr["kwh"]) if pd.notna(sr.get("kwh")) and sr["kwh"] > 0 else 0.0
        if billed_kwh > 0:
            plant = billed_kwh + gen
            K["solar"] = dict(cap=capk, gen=gen, export=exp_, self_used=gen - exp_, billed_kwh=billed_kwh,
                              plant_kwh=plant, month=str(sr["month"]))
            F.append((OK, f"Existing solar: {capk:.0f} kW installed. In {sr['month']} it generated {gen:,.0f} kWh, "
                          f"exported {exp_:,.0f} kWh and used {gen - exp_:,.0f} kWh on site. The billed {unit} are net "
                          f"of that, so the plant actually used about {plant:,.0f} kWh ({gen / billed_kwh * 100:.0f}% "
                          f"more than the {billed_kwh:,.0f} kWh billed). Load shares for efficiency measures are "
                          "applied to this larger figure."))

    # ----- contract demand -----
    obs = df[df["max_demand_kva"].notna()]
    n_dem = len(obs)
    src = obs["source"].astype(str) if "source" in obs.columns else pd.Series("", index=obs.index)
    n_dem_exact = int((~src.str.contains("history", na=False)).sum())
    peak = None
    if n_dem and len(contract_all):
        contract = cd_last
        peak_obs = float(obs["max_demand_kva"].max())
        h = df["pct75_highest_md"].dropna()
        peak = max(peak_obs, float(h.iloc[-1]) / HIST_PCT) if len(h) else peak_obs
        util = peak / contract * 100
        inferred = bool(len(h)) and peak > peak_obs + 0.5
        K.update(peak=float(peak), contract=float(contract), util=float(util), n_dem=n_dem,
                 peak_obs=float(peak_obs), peak_inferred=inferred)
        approx = f"; {n_dem - n_dem_exact} of them were read from bill charts and are approximate" if n_dem > n_dem_exact else ""
        if inferred:
            hm = df["pct75_highest_md_month"].dropna() if "pct75_highest_md_month" in df.columns else pd.Series(dtype=object)
            when = f" (set in {str(hm.iloc[-1]).title()})" if len(hm) else ""
            F.append((OK, f"Peak demand in the last 12 months was about {peak:.0f} kVA against a contract demand of "
                          f"{contract:.0f} ({util:.0f}% used). The latest reading itself was {peak_obs:.0f} kVA; the higher "
                          f"figure is worked out from the {float(h.iloc[-1]):.0f} kVA the bill prints as 75% of the highest "
                          f"demand in the previous 11 months{when}. It is an inference from the bill, not a meter reading."))
        else:
            F.append((OK, f"Highest recorded demand was {peak:.1f} against a contract demand of "
                          f"{contract:.1f} ({util:.0f}% used, from {n_dem} month(s) of readings{approx})."))
        for _, r in obs.iterrows():
            if pd.notna(r.get("pct75_highest_md")):
                prior = r["pct75_highest_md"] / HIST_PCT
                if prior > 0 and r["max_demand_kva"] > 1.2 * prior:
                    F.append((CHECK, f"Recorded demand in {r['month']} was {r['max_demand_kva']:.0f}, "
                                     f"{(r['max_demand_kva'] / prior - 1) * 100:.0f}% above the highest of the "
                                     f"previous 11 months (about {prior:.0f}). Find out what changed (a new "
                                     "machine, simultaneous starts, a fault) before deciding on the contract demand."))
        d_lo = d_hi = None
        if util > 100:
            F.append((CHECK, "Recorded demand is above the contract demand. Check the bill for "
                             "penalties, or whether the contract demand should be raised."))
        elif util < 75:
            lo_c, hi_c = peak * 1.05, peak * 1.20
            txt = (f"Contract demand may be higher than needed. A level between {lo_c:.1f} and "
                   f"{hi_c:.1f} would still cover the highest recorded demand with a margin.")
            if n_dem_exact < 6:
                txt += (f" Only {n_dem_exact} month(s) of exact demand readings are available. Collect a "
                        "full year before changing anything.")
            if p["demand_rate"] > 0 and f_min > 0:
                pairs = []
                for _, r in obs.iterrows():
                    bn = r["billed_demand"] if pd.notna(r.get("billed_demand")) else \
                        max(r["max_demand_kva"], f_min * contract)
                    pairs.append((float(r["max_demand_kva"]), float(bn)))

                def save(c, prs):
                    floor = max(f_min * c, HIST_PCT * peak)
                    return float(np.mean([max(0.0, bn - max(rec, floor)) for rec, bn in prs])) * p["demand_rate"] * 12

                d_lo = save(hi_c, [(peak, pairs[-1][1])])
                d_hi = max(d_lo, save(lo_c, pairs))
                amt = f"{d_lo:,.0f} to {d_hi:,.0f}" if abs(d_hi - d_lo) >= 1 else f"about {d_hi:,.0f}"
                txt += (f" Estimated saving: {amt} per year. Billing demand is taken as the highest of recorded "
                        f"demand, {p['min_pct']:.0f}% of the contract demand and {HIST_PCT * 100:.0f}% of the highest "
                        "demand in the previous 11 months. The lower figure assumes demand stays at its highest "
                        "recorded level all year; the higher figure uses the months observed.")
            else:
                txt += " Enter the demand charge rate and minimum billing percentage to estimate the saving."
            txt += " Check the utility's rules before applying for a change."
            F.append((CHECK, txt))
            act("Review the contract demand with the utility",
                f"Highest recorded demand was {peak:.1f} against a contract demand of {contract:.1f} ({util:.0f}% used).",
                CHECK, "Low", kind="annual" if d_hi else "none", lo=d_lo, hi=d_hi,
                note="" if d_hi else "enter the demand charge rate and minimum billing % to estimate")

    lf = u["load_factor"].dropna()
    if len(lf):
        avg = lf.mean()
        K["lf"] = float(avg)
        K["lf_peak"] = float(avg)
        F.append((OK, f"Load factor on recorded peak demand was {avg:.0f}% over {len(lf)} month(s) with demand "
                      f"readings ({unit} divided by peak demand x hours in the month; kW and kVA treated as equal)."))
        if avg < 40:
            act("Find out what causes the demand peak",
                f"Load factor is only {avg:.0f}%, so the peak is high compared with average use.",
                CHECK, "Low", note="needs demand readings by time of day")
            F.append((CHECK, "A load factor below 40% means the peak is high compared with average use. "
                             "Check what causes the peak, such as machines starting at the same time."))
    lfb = u["lf_bill"].dropna()
    if len(lfb):
        K["lf_bill"] = float(lfb.mean())
        F.append((OK, f"Load factor on contract demand was {lfb.mean():.0f}% over {len(lfb)} month(s) "
                      f"({unit} divided by contract demand x hours). "
                      + ("This is the basis the bill's incentive uses; compare it with the load factor printed on "
                         "the bill's own trend chart, which can differ where solar units are netted off. The bill "
                         "states that a load factor above 75% earns an incentive."
                         if p.get("market", "India") == "India" else
                         "Some tariffs use this contract-demand basis for load-factor terms; check the rate schedule.")))

    # ----- time-of-day zones -----
    z = df.dropna(subset=["tod_c_units", "tod_d_units", "tod_c_rate", "tod_d_rate"]).copy()
    if len(z):
        zt = z[["tod_a_units", "tod_b_units", "tod_c_units", "tod_d_units"]].sum(axis=1)
        d_share = float((z["tod_d_units"] / zt).mean() * 100)
        c_share = float((z["tod_c_units"] / zt).mean() * 100)
        K["tod_d_share"] = d_share
        F.append((OK, f"Evening hours (17:00 to 24:00, zone D) took {d_share:.0f}% of units and daytime hours "
                      f"(09:00 to 17:00, zone C) took {c_share:.0f}% across {len(z)} bill(s). Zone D units are "
                      f"charged extra and zone C units earn a rebate."))
        cr = z["tod_c_rate"].round(3).unique()
        if len(cr) > 1:
            F.append((CHECK, "The daytime (zone C) rebate rate changed between bills: " +
                             ", ".join(f"{m} {r:g}" for m, r in zip(z["month"], z["tod_c_rate"])) +
                             " per unit. Confirm the seasonal or tariff rule with the utility."))
        shift = (p.get("tod_shift_pct") or 0) / 100
        ed = float(z["ed_pct"].dropna().iloc[-1]) if z["ed_pct"].notna().any() else 0.0
        if shift > 0:
            gap = (z["tod_d_rate"] - z["tod_c_rate"]) * (1 + ed / 100)
            dmean = float(z["tod_d_units"].mean())
            lo_s, hi_s = dmean * shift * float(gap.min()) * 12, dmean * shift * float(gap.max()) * 12
            act("Move part of the evening load into daytime hours (zone D to zone C)",
                (f"Zone D units cost {float(gap.min()):.2f} more per unit than zone C units "
                 if abs(float(gap.max()) - float(gap.min())) < 0.005 else
                 f"Zone D units cost {float(gap.min()):.2f} to {float(gap.max()):.2f} more per unit than zone C units ") +
                f"(including electricity duty), and evening hours carry {d_share:.0f}% of consumption.",
                CHECK, "Medium", kind="annual", lo=lo_s, hi=hi_s,
                note=f"assumes {p['tod_shift_pct']:.0f}% of evening units can move to 09:00 to 17:00")

    if p["use_weather"]:
        try:
            fn = temp_fn or (lambda months: fetch_temps(p["lat"], p["lon"], months))
            temps = fn(list(u["month"]))
            u["temp"] = u["month"].map(temps)
            w = u.dropna(subset=["temp"])
            if len(w) < 8:
                W.append("Not enough months with weather data (need at least 8).")
            else:
                x, y = w["temp"].values, (w["units"] / w["days"]).values
                slope, icpt = np.polyfit(x, y, 1)
                fit = slope * x + icpt
                ss_tot = ((y - y.mean()) ** 2).sum()
                r2 = 1 - ((y - fit) ** 2).sum() / ss_tot if ss_tot > 0 else 0.0
                u.loc[w.index, "expected_kwh"] = fit * w["days"].values
                if r2 >= 0.3:
                    way = "more" if slope > 0 else "less"
                    F.append((CHECK, f"Temperature explains about {r2 * 100:.0f}% of the month-to-month "
                                     f"change in daily usage ({len(w)} months). Each 1 C (1.8 F) warmer goes with "
                                     f"about {abs(slope):.1f} {unit}/day {way}."))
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
           "n_months": len(u), "n_priced": len(priced), "n_items": len(items), "n_dem": n_dem,
           "n_dem_exact": n_dem_exact}
    return {"findings": F, "warnings": W, "totals": totals, "usage": u, "unit": unit,
            "breakdown": breakdown, "price_ok": price_ok, "autofill": auto,
            "actions": A, "kpi": K, "coverage": cov, "params": p,
            "annual_units": ann_units, "annual_months": ann_n, "annual_note": ann_note, "annual_spend": ann_spend}


# ------------------------------ extensions -------------------------------
MEASURE_COLS = ["measure", "qty", "existing_watts", "new_watts", "hours_per_day", "days_per_year",
                "cost_per_unit"]


OFF_SPLIT_MIN_RATIO = 1.3     # 90th / 10th percentile of kW must differ this much to call the load two-level
WEEKS_PER_YEAR = 365.25 / 7
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _hour_ranges(hours):
    """[22, 23, 0, 1, 2, 3, 4, 5] -> '22:00 to 06:00' (wraps past midnight)."""
    hs = sorted(set(int(h) for h in hours))
    if not hs:
        return ""
    if len(hs) == 24:
        return "all day"
    runs, cur = [], [hs[0]]
    for h in hs[1:]:
        if h == cur[-1] + 1:
            cur.append(h)
        else:
            runs.append(cur)
            cur = [h]
    runs.append(cur)
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == 23:      # join the run that wraps midnight
        runs[0] = runs.pop()[:] + runs[0]
    return ", ".join(f"{r[0]:02d}:00 to {(r[-1] + 1) % 24:02d}:00" for r in runs)


def off_hours_profile(x):
    """Splits the logger into operating and off hours WITHOUT using a typed schedule: each (weekday, hour) cell of the
    week is 'off' when its mean kW is below the midpoint between the low and high load levels. Needs 7+ days so every
    cell is seen. Returns None when the load is not clearly two-level."""
    if x is None or len(x) < 24 * 4 * 7 or (x["t"].iloc[-1] - x["t"].iloc[0]).total_seconds() < 7 * 86400 - 3600:
        return None
    lo, hi = float(x["kw"].quantile(0.10)), float(x["kw"].quantile(0.90))
    if not (lo > 0 and hi / lo >= OFF_SPLIT_MIN_RATIO):
        return None
    thr = (lo + hi) / 2
    w = x.assign(dow=x["t"].dt.dayofweek, hr=x["t"].dt.hour)
    cell = w.groupby(["dow", "hr"])["kw"].mean()
    if len(cell) < 7 * 24:
        return None
    off_cells = cell < thr
    if off_cells.all() or not off_cells.any():
        return None
    w["off"] = [bool(off_cells.get((d, h), False)) for d, h in zip(w["dow"], w["hr"])]
    off_kw, on_kw = float(w.loc[w["off"], "kw"].mean()), float(w.loc[~w["off"], "kw"].mean())
    off_hours_week = int(off_cells.sum())
    m = off_cells.unstack(fill_value=False)
    full_off = [DAY_NAMES[d] for d in m.index if m.loc[d].all()]
    part = [d for d in m.index if not m.loc[d].all()]
    night_h = [h for h in range(24) if part and all(m.loc[d, h] for d in part)]
    bits = []
    if night_h:
        bits.append(f"{_hour_ranges(night_h)} on operating days")
    if full_off:
        bits.append("all day " + " and ".join(full_off))
    return {"off_kw": off_kw, "on_kw": on_kw, "off_hours_week": off_hours_week,
            "off_kwh_year": off_kw * off_hours_week * WEEKS_PER_YEAR,
            "off_desc": " and ".join(bits) if bits else "outside the operating hours", "off_threshold": thr}



def parse_logger(raw, dayfirst=False):
    d = raw.copy()
    d.columns = [str(c).strip() for c in d.columns]
    tcol = next((c for c in d.columns if re.search(r"time|date", c, re.I)), d.columns[0])
    cand = [c for c in d.columns if c != tcol]
    kcol = next((c for c in cand if re.search(r"kw(?!h)|power", c, re.I)), cand[0] if cand else None)
    if kcol is None:
        raise ValueError("The logger file needs a timestamp column and a kW column.")
    t, tinfo = EC.parse_times(d[tcol], prefer_dayfirst=dayfirst)
    x = pd.DataFrame({"t": t, "kw": pd.to_numeric(d[kcol], errors="coerce")})
    n_file = len(x)
    x = x.dropna().sort_values("t")
    dropped = n_file - len(x)
    if len(x) < 24:
        raise ValueError("Fewer than 24 valid readings in the logger file.")
    avg, mx = x["kw"].mean(), x["kw"].max()
    night = x[x["t"].dt.hour < 6]["kw"]
    return {"n": len(x), "days": (x["t"].iloc[-1] - x["t"].iloc[0]).total_seconds() / 86400,
            "interval_min": x["t"].diff().median().total_seconds() / 60,
            "max": mx, "avg": avg, "p95": x["kw"].quantile(0.95),
            "peak_time": x.loc[x["kw"].idxmax(), "t"], "lf": avg / mx * 100 if mx > 0 else np.nan,
            "night": night.mean() if len(night) else np.nan,
            "off": off_hours_profile(x),
            "hourly": x.groupby(x["t"].dt.hour)["kw"].mean(),
            "months": sorted(x["t"].dt.strftime("%Y-%m").unique()),
            "series": x[["t", "kw"]],
            "dropped": int(dropped), "n_file": int(n_file), "date_order": tinfo["order"],
            "first": x["t"].iloc[0], "last": x["t"].iloc[-1]}


def action_family(a):
    """Actions that save the same dollars share a family and are counted once in the headline total."""
    t = a["title"].lower()
    if any(k in t for k in ("demand peak", "demand spike", "spikes that set", "ratchet", "contract demand", "cap the demand",
                            "correct power factor")):      # US: the PF penalty sits inside billed demand, so it overlaps peak cuts
        return "demand"
    if t.startswith("install about") or "rooftop solar" in t:
        return "solar"
    return t


def action_basis(a):
    """bill = worked out from bill fields; entered = from equipment data the preparer typed in;
    assumed = typical shares or percentage cuts; conditional = depends on eligibility, a tariff rule or a site study."""
    t, note = a["title"].lower(), (a.get("note") or "").lower()
    if a.get("basis") == "assumed":
        return "assumed"
    if t.startswith("claim the state") or t.startswith("install about") or "only if" in note:
        return "conditional"
    if "equipment data entered" in note:
        return "entered"
    return "bill"


def _has_tax_exemption(A):
    return any(a_["title"].lower().startswith("claim the state") and a_["kind"] == "annual" and a_["hi"] for a_ in A)


def savings_totals(A, exclude=None, solar_tax=None):
    """{basis: [low, high]} of yearly savings. Overlapping demand actions (peak cuts, ratchet, power-factor correction)
    and solar variants count once (the largest). When the sales-tax exemption action is present, the sales tax that the
    solar action also avoids (solar_tax = (low, high), from res["kpi"]["solar_tax"]) is counted once, under the
    exemption. `exclude(action)` leaves actions out, for sub-totals."""
    tot = {k: [0.0, 0.0] for k in ("bill", "entered", "assumed", "conditional")}
    fam = {}
    for a in A:
        if a["kind"] == "annual" and a["hi"] and not (exclude and exclude(a)):
            fam.setdefault(action_family(a), []).append(a)
    tax_overlap = solar_tax if (solar_tax and _has_tax_exemption(A)) else None
    for f, lst in fam.items():
        pick = [max(lst, key=lambda a: a["hi"])] if f in ("demand", "solar") else lst
        for a in pick:
            k = action_basis(a)
            lo_, hi_ = a["lo"] or 0, a["hi"]
            if f == "solar" and tax_overlap:
                lo_, hi_ = max(lo_ - tax_overlap[0], 0.0), max(hi_ - tax_overlap[1], 0.0)
            tot[k][0] += lo_
            tot[k][1] += hi_
    return tot


def quick_win_totals(A, solar_tax=None):
    """Yearly saving without solar and without the conditional sales-tax exemption: what can be acted on first."""
    skip = lambda a: action_family(a) == "solar" or a["title"].lower().startswith("claim the state")
    tot = savings_totals(A, exclude=skip)
    return sum(v[0] for v in tot.values()), sum(v[1] for v in tot.values())


def solar_share_of_total(A, solar_tax=None):
    """(solar low, solar high) as counted in the headline, for stating how much of it rests on solar."""
    solar = [a_ for a_ in A if a_["kind"] == "annual" and a_["hi"] and action_family(a_) == "solar"]
    if not solar:
        return None
    a_ = max(solar, key=lambda x: x["hi"])
    lo_, hi_ = a_["lo"] or 0, a_["hi"]
    if solar_tax and _has_tax_exemption(A):
        lo_, hi_ = max(lo_ - solar_tax[0], 0.0), max(hi_ - solar_tax[1], 0.0)
    return lo_, hi_


def confidence(cov, res=None):
    pts = (2 if cov["n_priced"] >= 12 else 1 if cov["n_priced"] >= 6 else 0)
    pts += (2 if cov["n_dem_exact"] >= 12 else 1 if cov["n_dem_exact"] >= 6 else 0)
    pts += (2 if cov["n_items"] >= 0.8 * max(cov["n_priced"], 1) else 1 if cov["n_items"] >= 1 else 0)
    label = "High" if pts >= 5 else "Medium" if pts >= 3 else "Low"
    if res is not None and label == "High":
        tot = savings_totals(res["actions"], solar_tax=res["kpi"].get("solar_tax"))
        all_hi = sum(v[1] for v in tot.values())
        soft = tot["assumed"][1] + tot["conditional"][1]
        if (all_hi > 0 and soft / all_hi > 0.5) or res["kpi"].get("data_conflict"):
            label = "Medium"      # good bill data, but most of the savings rest on assumptions or the data disagree
    why = (f"{cov['n_months']} month(s) of usage, {cov['n_priced']} with a bill amount, "
           f"{cov['n_dem_exact']} month(s) of exact demand readings, {cov['n_items']} bill(s) with line items")
    return label, why


def confidence_reason(res):
    """One sentence on what limits the confidence, so the reader sees it before the savings figures."""
    cov, A, K = res["coverage"], res["actions"], res["kpi"]
    bits = []
    if cov["n_months"] < 12:
        bits.append("one billing month only" if cov["n_months"] == 1 else f"only {cov['n_months']} billing months")
    if cov["n_dem_exact"] < 12:
        bits.append("no interval load profile" if not K.get("logger") else "logger data covers a short period")
    n_ass = len([a for a in A if a.get("basis") == "assumed"])
    if n_ass:
        bits.append(f"{n_ass} action(s) rest on assumed inputs, not measurements")
    tot = savings_totals(A, solar_tax=K.get("solar_tax"))
    all_hi = sum(v[1] for v in tot.values())
    soft = tot["assumed"][1] + tot["conditional"][1]
    if all_hi > 0 and soft / all_hi > 0.5:
        bits.append(f"{soft / all_hi * 100:.0f}% of the estimated yearly saving rests on assumptions or conditions "
                    "(load shares, percentage cuts, solar, tax eligibility)")
    if K.get("data_conflict"):
        bits.append("the logger and the bills disagree on peak demand")
    if K.get("logger") and K["logger"].get("dropped"):
        bits.append("some logger rows could not be read")
    if K.get("peak_inferred"):
        bits.append("peak demand is inferred from a figure printed on the bill")
    return "; ".join(bits).capitalize() + "." if bits else "Twelve months of bills with demand readings and line items."


def evidence_label(a):
    """Bill-confirmed / Indicative estimate / Requires validation."""
    if a.get("basis") == "assumed":
        return "Preliminary estimate"
    if a["kind"] == "none":
        return "Pending site confirmation"
    if a["tag"] == OK:
        return "Per utility bills"
    return "Pending site confirmation"


def extend(res, df, p):
    """Adds optional analyses to the result: capacitor sizing, baseload, carbon, measures, solar, logger."""
    F, A, K, t, u, cov = res["findings"], res["actions"], res["kpi"], res["totals"], res["usage"], res["coverage"]
    p = {**res["params"], **{k: v for k, v in p.items() if k not in ("energy_rate", "demand_rate", "min_pct", "rebate_rate")}}
    rate_val = p.get("energy_rate") or t["rate"]
    unit = res["unit"]
    annual_units = float(res.get("annual_units") or (float(u["units"].mean()) * 12 if len(u) else 0.0))

    def act(title, why, tag, effort, kind="none", lo=None, hi=None, note="", cost=None):
        A.append(dict(title=title, why=why, tag=tag, effort=effort, kind=kind, lo=lo, hi=hi,
                      note=note, cost=cost,
                      basis="assumed" if "assum" in (note or "").lower() else None))

    # capacitor bank sizing
    d = df[df["power_factor"].notna() & df["max_demand_kva"].notna()].tail(6)   # recent months only
    if len(d):
        r = d.loc[d["power_factor"].idxmin()]
        pf = r["power_factor"] / 100 if r["power_factor"] > 1.5 else r["power_factor"]
        target = p.get("pf_required") or p.get("pf_target") or 0.95
        _req = float(p.get("pf_required") or 0)
        if 0 < pf < target and not (_req > 0 and pf >= _req):    # no penalty at the utility's minimum: no capacitor sizing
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
        daily = u["units"] / u["days"]
        lo_i, hi_i, avg = daily.idxmin(), daily.idxmax(), daily.mean()
        F.append((OK, f"Daily use ranged from {daily.min():.0f} {unit}/day ({u.loc[lo_i, 'month']}) to "
                      f"{daily.max():.0f} {unit}/day ({u.loc[hi_i, 'month']}). The lowest month is "
                      f"{daily.min() / avg * 100:.0f}% of the average daily use."))
        if daily.min() / avg > 0.85:
            F.append((CHECK, "Usage barely changes through the year, so most consumption looks always-on. "
                             "Check equipment that runs 24 hours (cooling, pumps, standby loads)."))
            act("Review always-on loads", "Daily use stays close to the average in every month.", CHECK,
                "Low", note="needs an equipment list")

    # carbon (uses kWh only, never kVAh)
    ef = p.get("emission") or 0
    kw_rows = df[df["kwh"] > 0]
    if ef > 0 and len(kw_rows):
        co2 = kw_rows["kwh"].sum() / 1000 * ef
        K["co2"] = float(co2)
        F.append((CHECK, f"Estimated emissions for the {len(kw_rows)} month(s) with kWh readings: {co2:,.1f} "
                         f"tonnes CO2, using the factor you entered ({ef} tCO2 per MWh). Confirm the factor "
                         "against the latest published value."))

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
            act(nice_name(r["measure"]),
                f"{r['qty']:.0f} unit(s): {kwh_s:,.0f} kWh/year saved, valued at {rt(rate_val)} per unit.",
                CHECK, "Medium", kind="annual", lo=sav, hi=sav, note="based on the equipment data entered",
                cost=cost)
        if tot_kwh > annual_units > 0:
            F.append((CHECK, f"The measures entered save {tot_kwh:,.0f} kWh a year, more than the "
                             f"{annual_units:,.0f} {unit} a year in the bills. Re-check wattage and operating hours."))

    # rooftop solar scenario
    kwp, yld = p.get("solar_kwp") or 0, p.get("solar_yield") or 0
    if kwp > 0 and yld > 0:
        gen = kwp * yld
        used = min(gen, annual_units)
        sav = used * rate_val
        cost = kwp * p["solar_cost"] if p.get("solar_cost") else None
        F.append((CHECK, f"A {kwp:g} kWp rooftop system at {yld:g} kWh per kWp per year would generate about "
                         f"{gen:,.0f} kWh a year, against {annual_units:,.0f} {unit} a year of use in the bills."))
        act(f"Evaluate a {kwp:g} kWp rooftop solar system",
            f"About {used:,.0f} kWh a year could be used on site, valued at {rt(rate_val)} per unit.",
            CHECK, "High", kind="annual", lo=sav, hi=sav,
            note="assumes all generation is used on site at the yield you entered; values energy charge only", cost=cost)

    # on-site logger
    lg = p.get("logger")
    if lg:
        K["logger"] = lg
        F.append((OK, f"On-site logger: {lg['n']:,} readings over {lg['days']:.1f} days "
                      f"({lg['first']:%d %b} to {lg['last']:%d %b %Y}). Maximum {lg['max']:.1f} kW "
                      f"at {lg['peak_time']:%d %b %H:%M}, average {lg['avg']:.1f} kW, load factor {lg['lf']:.0f}%."))
        if lg.get("dropped"):
            F.append((CHECK, f"{lg['dropped']:,} of {lg['n_file']:,} logger rows could not be read (date or kW value) and "
                             "were left out, so the logger figures cover only part of the file. Check the file's date format."))
        if pd.notna(lg["night"]) and lg["avg"] > 0 and lg["night"] > 0.45 * lg["avg"] and not lg.get("off"):
            F.append((CHECK, f"Night-time load (00:00 to 05:59) averaged {lg['night']:.1f} kW, "
                             f"{lg['night'] / lg['avg'] * 100:.0f}% of the average. Check what runs overnight."))
        spike = (lg["max"] / lg["p95"] - 1) if lg["p95"] > 0 else 0
        # does the logger agree with the bills for the months it covers?
        conflict, held = None, None
        pm = f"{lg['peak_time']:%Y-%m}"
        brow = df[df["month"] == pm]
        if len(brow):
            rec_b = brow["max_demand_kva"].iloc[0] if "max_demand_kva" in brow.columns else np.nan
            bil_b = brow["billed_demand"].iloc[0] if "billed_demand" in brow.columns else np.nan
            if pd.notna(rec_b) and rec_b > 0 and lg["max"] > 1.10 * rec_b:
                conflict = (f"The logger's highest reading ({lg['max']:.0f} kW on {lg['peak_time']:%d %b}) is "
                            f"{(lg['max'] / rec_b - 1) * 100:.0f}% above the recorded demand on the {pm} bill "
                            f"({rec_b:.0f} kW). The logger and the bill disagree, so the logger peak is not used to value a "
                            "saving. Check the logger's CT ratio and units, that the utility meter and the logger measure "
                            "the same feeder, and that the logger reading is a 15-minute average like the utility's.")
            elif pd.notna(bil_b) and bil_b > lg["max"] * 1.01:
                held = (f"Billed demand in {pm} ({bil_b:.0f} kW) was above the logger's highest reading, so it was set "
                        "by an earlier peak or the power-factor adjustment, and this spike did not set that bill.")
        if conflict:
            K["data_conflict"] = conflict
            F.append((CHECK, conflict))
        if spike > 0.11:
            F.append((CHECK, f"The highest reading ({lg['max']:.1f} kW) is {spike * 100:.0f}% above the 95th "
                             f"percentile ({lg['p95']:.1f} kW), so a short spike sets the peak. Staggering "
                             "large equipment starts could lower the billed demand."))
            dr = p.get("demand_rate") or 0
            why_s = f"The peak is {spike * 100:.0f}% above the 95th percentile in {lg['days']:.0f} days of logging."
            if conflict:
                act("Reduce short demand spikes (stagger large loads)", why_s, CHECK, "Low",
                    note="not valued: the logger peak and the bill disagree; reconcile them first")
            elif held:
                act("Reduce short demand spikes (stagger large loads)", why_s + " " + held, CHECK, "Low",
                    note="not valued: this spike did not set the billed demand in the month logged")
            elif dr > 0:
                # value only the months whose recorded demand is near the logged peak: a spike seen in one
                # season is not assumed to set the bill in all 12 months
                if "max_demand_kva" in df.columns and df["max_demand_kva"].notna().any():
                    n_peak = int(df["max_demand_kva"].between(0.9 * lg["max"], 1.1 * lg["max"]).sum())
                else:
                    n_peak = 12
                n_peak = max(1, n_peak)
                full = (lg["max"] - lg["p95"]) * dr * n_peak
                act("Reduce short demand spikes (stagger large loads)",
                    why_s + f" Valued for the {n_peak} month(s) whose recorded demand is within 10% of the logged peak.",
                    CHECK, "Low", kind="annual", lo=full * 0.5, hi=full,
                    note="only if this spike sets the billed demand; kW and kVA treated as equal; "
                         "overlaps the monthly demand-peak action, counted once in the total")
            else:
                act("Reduce short demand spikes (stagger large loads)", why_s,
                    CHECK, "Low", note="enter the demand charge rate to estimate the saving")
        if lg["days"] < 28:
            F.append((CHECK, f"Logging covered only {lg['days']:.0f} days. Extend it to a full billing cycle "
                             "before relying on the peak and load profile."))

    order = {"annual": 0, "oneoff": 1, "none": 2}
    A.sort(key=lambda a: (order[a["kind"]], -(a["hi"] or 0)))
    return res


def build_xlsx(res, ctx):
    u = res["usage"]
    cols = [c for c in ("month", "units", "kwh", "kvah", "cost", "rate", "max_demand_kva", "contracted_kva",
                        "power_factor", "load_factor", "lf_bill", "days") if c in u.columns]
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        u[cols].to_excel(xw, sheet_name="Monthly data", index=False)
        pd.DataFrame(res["findings"], columns=["Status", "Finding"]).to_excel(xw, sheet_name="Findings", index=False)
        pd.DataFrame([{"Action": a["title"], "Why": a["why"], "Saving": fmt_saving(a, ctx["currency"]),
                       "Effort": a["effort"], "Status": a["tag"], "Evidence": evidence_label(a), "Cost": a.get("cost"),
                       "How calculated": a.get("detail")}
                      for a in res["actions"]]).to_excel(xw, sheet_name="Actions", index=False)
        if res["breakdown"] is not None:
            b = res["breakdown"].copy()
            b["item"] = b["item"].map(LABEL)
            b.to_excel(xw, sheet_name="Cost breakdown", index=False)
        if HAVE_CHECKS:
            _used = {"Monthly data", "Findings", "Actions", "Cost breakdown", "Projection"}
            try:
                for t_ in HC.export_tables(ctx.get("facility") or {}):
                    if t_["xlsx"]:
                        t_["df"].to_excel(xw, sheet_name=HC.sheet_name(t_["title"], _used), index=False)
            except Exception:
                pass          # the home sheets are extras; never block the main workbook
        if ctx.get("proj_on"):
            try:
                pj = project_series(res, ctx["proj_months"], ctx["proj_change"])
                if not pj.empty:
                    pj.to_excel(xw, sheet_name="Projection", index=False)
            except Exception:
                pass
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
        return "Not applicable"
    hi, lo = a["hi"], a["lo"] or 0
    fast = cost / hi * 12
    if lo >= 1 and abs(hi - lo) >= 1:
        return f"{fast:.0f} to {cost / lo * 12:.0f} months"
    return f"{fast:.0f} months"


def part_rng(a, b, cur):
    return f"{cur} {b:,.0f}" if abs(b - a) < 1 else f"{cur} {a:,.0f} to {b:,.0f}"


def build_summary(res, ctx):
    t, cov, A, cur, unit = res["totals"], res["coverage"], res["actions"], ctx["currency"], res["unit"]
    cb = res["kpi"].get("cost_basis")
    net_note = (" (total current charges, before rebates)" if cb == "gross" else
                " (net of rebates and incentives)" if res["kpi"].get("rebates", 0) > 0 else "")
    if cov["n_months"] == 1:
        s = (f"In {cov['first']} (one billing month reviewed), {ctx['client']} was billed {cur} {t['spend']:,.0f}"
             f"{net_note} for {t['units']:,.0f} {unit}, an average of {cur} {rt(t['rate'])} per {unit}.")
    else:
        s = (f"Between {cov['first']} and {cov['last']} ({cov['n_months']} month(s) of usage data, "
             f"{cov['n_priced']} of them with a bill amount), {ctx['client']} spent {cur} {t['spend']:,.0f}"
             f"{net_note} on {t['units']:,.0f} {unit} in the {cov['n_priced']} month(s) with a bill amount, "
             f"an average of {cur} {rt(t['rate'])} per {unit}.")
    bd = res["breakdown"]
    if bd is not None and len(bd) and bd["amount"].sum() > 0:
        top = bd.sort_values("amount", ascending=False).iloc[0]
        s += (f" The largest cost component is {_lc(LABEL[top['item']])}, "
              f"{top['amount'] / bd[bd['amount'] > 0]['amount'].sum() * 100:.0f}% of the itemised charges "
              f"(based on {cov['n_items']} itemised bill(s)).")
    for st_ in res["kpi"].get("rate_steps", [])[-1:]:
        s += (f" The energy rate rose from {st_['old']:g} to {st_['new']:g} per {unit} in {st_['month']}, "
              f"about {cur} {st_['yearly']:,.0f} a year more at current use.")
    ann = [a for a in A if a["kind"] == "annual" and a["hi"]]
    if ann:
        stax = res["kpi"].get("solar_tax")
        tot = savings_totals(A, solar_tax=stax)
        lo, hi = sum(v[0] for v in tot.values()), sum(v[1] for v in tot.values())
        rng = f"{cur} {hi:,.0f}" if abs(hi - lo) < 1 else f"{cur} {lo:,.0f} to {hi:,.0f}"
        s += (f" {len(A)} action(s) are recommended. Indicative annual savings scenario, not verified savings: "
              f"{rng} per year, with the overlapping demand actions counted once. Other actions can still overlap, "
              "so do not rely on the total, and each must be validated before acting.")

        def part(k):
            a_, b_ = tot[k]
            return f"{cur} {b_:,.0f}" if abs(b_ - a_) < 1 else f"{cur} {a_:,.0f} to {b_:,.0f}"
        bits = []
        if tot["bill"][1] > 0:
            bits.append(f"about {part('bill')} is worked out from the bills")
        if tot["entered"][1] > 0:
            bits.append(f"{part('entered')} comes from the equipment data entered")
        if tot["assumed"][1] > 0:
            bits.append(f"{part('assumed')} rests on assumed shares or percentage cuts and needs measurement")
        if tot["conditional"][1] > 0:
            bits.append(f"{part('conditional')} depends on eligibility, tariff rules or the site (for example "
                        "rooftop solar) and needs checking")
        if bits:
            s += " Of that, " + "; ".join(bits) + "."
        qlo, qhi = quick_win_totals(A)
        sol = solar_share_of_total(A, stax)
        if sol and hi > 0 and qhi > 0:
            s += (f" Solar is {sol[1] / hi * 100:.0f}% of that headline at its high case and has a long payback; the actions "
                  f"to start with (everything except solar and any conditional tax item) are worth {part_rng(qlo, qhi, cur)} "
                  "per year.")
    elif A:
        s += (f" {len(A)} action(s) are recommended, but a saving could not be quantified with the "
              "data supplied.")
    else:
        s += " No significant issues were found in the data supplied."
    s += f" Data confidence for this review is {confidence(cov, res)[0].lower()}."
    return s


def numbers_in(text):
    return {x.replace(",", "").rstrip(".") for x in re.findall(r"\d[\d,]*\.?\d*", text)}


def polish_summary(client, base, actions_text):
    prompt = ("Rewrite this energy audit executive summary for a business owner in 3 to 4 clear, "
              "plain sentences. Use ONLY facts and numbers present in the text below. Do not add "
              "new numbers, do not promise savings, keep the word 'estimates' where it appears.\n\n"
              + base + "\n\nActions:\n" + actions_text)
    r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    out = (r.text or "").strip()
    if out and numbers_in(out) <= numbers_in(base + " " + actions_text):
        return out
    return base


def make_charts(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u, imgs, unit = res["usage"], {}, res["unit"]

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

    if len(u) >= 3:
        fig, ax = plt.subplots(figsize=(7.2, 2.9))
        ax.bar(u["month"], u["units"], color="#4a4a4a")
        finish(fig, ax, "usage", unit)
    elif len(u) >= 1 and u[["tod_a_units", "tod_b_units", "tod_c_units", "tod_d_units"]].notna().all(axis=1).any():
        z = u[["tod_a_units", "tod_b_units", "tod_c_units", "tod_d_units"]].dropna().iloc[-1]
        names = ["A  00:00-06:00", "B  06:00-09:00", "C  09:00-17:00", "D  17:00-24:00"]
        fig, ax = plt.subplots(figsize=(7.2, 2.4))
        bars = ax.barh(names[::-1], list(z.values)[::-1], color=["#c0504d", "#4f8f3f", "#9bbb59", "#4a4a4a"])
        tot = float(z.sum())
        for b, v in zip(bars, list(z.values)[::-1]):
            ax.text(v, b.get_y() + b.get_height() / 2, f"  {v:,.0f} ({v / tot * 100:.0f}%)", va="center", fontsize=8)
        ax.set_xlim(0, float(z.max()) * 1.3)
        finish(fig, ax, "snapshot", unit, rotate=False)
    if res["price_ok"] and u["rate"].notna().sum() >= 3:
        pr = u.dropna(subset=["rate"])
        fig, ax = plt.subplots(figsize=(7.2, 2.9))
        ax.plot(pr["month"], pr["rate"], marker="o", color="#c0504d")
        finish(fig, ax, "rate", f"Cost per {unit}")
    bd = res["breakdown"]
    if bd is not None and len(bd):
        b = bd[bd["amount"] > 0].sort_values("amount")
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        ax.barh([LABEL[i] for i in b["item"]], b["amount"], color="#4a4a4a")
        finish(fig, ax, "breakdown", None, rotate=False)
    if u["lf_bill"].notna().sum() >= 3:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        pr = u.dropna(subset=["lf_bill"])
        ax.plot(pr["month"], pr["lf_bill"], marker="o", color="#4f8f3f")
        finish(fig, ax, "lf", "Load factor, bill definition (%)")
    lg = res["kpi"].get("logger")
    if lg:
        fig, ax = plt.subplots(figsize=(7.2, 2.6))
        h = lg["hourly"]
        ax.bar([f"{i:02d}" for i in h.index], h.values, color="#4f8f3f")
        finish(fig, ax, "profile", "Average kW", rotate=False)
    return imgs


NEXT_STEPS = (
    ("off-hours", "Walk the building after closing on one weekday and one weekend day. List every running load, its owner and the reason it is on."),
    ("demand peak", "Obtain 15-minute interval data, identify the loads running at the monthly peak and stagger their start times by at least 15 minutes."),
    ("lighting", "Count fittings by room, wattage and daily hours, then request two quotations on that schedule."),
    ("power factor", "Have an electrician record power factor at the main incomer for one week and size the capacitor bank from that record."),
    ("solar", "Commission a roof structural check and obtain an installer quotation and the utility's export and interconnection rules."),
    ("ratchet", "Confirm the ratchet clause in the rate schedule and put a written start-up sequence in place for large equipment."),
    ("sub-meter", "Meter the lighting circuit and the largest equipment feeders for one full billing cycle."),
    ("hvac", "Record each unit's start time, stop time and setpoint and compare them with occupied hours."))


def next_step(title):
    t = str(title).lower()
    return next((v for k, v in NEXT_STEPS if k in t), "Verify on site and obtain a quotation before approval.")


def build_pdf(res, ctx, summary, params):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer,
                                    Table, TableStyle)

    cur, t, cov, K, A, unit = ctx["currency"], res["totals"], res["coverage"], res["kpi"], res["actions"], res["unit"]
    NAVY = colors.HexColor("#222222")
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10.5, leading=14.5)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
    cell = ParagraphStyle("c", parent=body, fontSize=9.5, leading=12)
    cellb = ParagraphStyle("cb", parent=cell, fontName="Times-Bold", textColor=colors.black)
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Times-Bold", fontSize=20, leading=24, textColor=NAVY, alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Times-Bold", fontSize=13, textColor=NAVY, spaceBefore=14, spaceAfter=5)
    P = lambda x, st=body: Paragraph(escape(str(x)), st)

    def footer(c, d):
        c.saveState()
        c.setFont("Times-Roman", 8)
        c.setFillColor(colors.HexColor("#777777"))
        c.drawString(2 * cm, 1.2 * cm, f"Bill-Based Energy Review | {ctx['client']}"
                     + (f" | {ctx['company']}" if ctx.get("company") else ""))
        c.drawString(2 * cm, 0.8 * cm, "Indicative desk review - not a certified energy audit")
        c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
        c.restoreState()

    def table(rows, widths, header=True, tight=False):
        tb = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
        st = [("VALIGN", (0, 0), (-1, -1), "TOP"),
              ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
              ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
        if tight:          # narrow columns: less side padding so words such as 'assessed' and 'validation' never split
            st += [("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
        if header:
            st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e3dc"))]
        tb.setStyle(TableStyle(st))
        return tb

    def pic(buf, width=16.5 * cm):
        iw, ih = ImageReader(buf).getSize()
        buf.seek(0)
        return Image(buf, width=width, height=width * ih / iw)

    S = []
    conf_label, conf_why = confidence(cov, res)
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
            ["Period", f"{cov['first']} to {cov['last']} - {cov['n_months']} billing month(s) reviewed, "
                       f"{cov['n_priced']} with a bill amount"],
            ["Prepared by", ctx["prepared_by"] + (f", {ctx['company']}" if ctx.get("company") else "")]]
    if ctx.get("contact"):
        meta.append(["Contact", ctx["contact"]])
    meta += [["Date", date.today().strftime("%d %b %Y")], ["Data confidence", f"{conf_label}. {confidence_reason(res)}"]]
    mt = Table([[P(a, cell), P(b, cell)] for a, b in meta], colWidths=[3 * cm, 14 * cm])
    mt.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
                            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#efede8"))]))
    S += [mt]

    S += [Paragraph("Executive summary", h2), P(summary)]
    for w in res.get("assumptions", []):
        if "lighting inputs imply" in w:
            S += [P("Check first: " + w)]
    if cov["n_months"] < 12 or conf_label != "High":
        cav = Table([[Paragraph(escape(
            f"Read this first: this review rests on {cov['n_months']} billing month(s). Savings shown are an "
            "indicative scenario, not verified savings, and the actions can overlap. "
            f"Confidence: {conf_label}. {confidence_reason(res)}"), small)]], colWidths=[17 * cm])
        cav.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#d9a400")),
                                 ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff8e5")),
                                 ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        S += [Spacer(1, 5), cav]

    kp = [(f"{'Total current charges' if K.get('cost_basis') == 'gross' else 'Net bill amount'} ({cov['n_priced']} bill(s))", f"{cur} {t['spend']:,.0f}"),
          (f"Energy in those bills", f"{t['units']:,.0f} {unit}"),
          (f"Average cost per {unit} (bill amount / units)", f"{cur} {rt(t['rate'])}"),
          ("Power factor adjustment" if K.get("pf_required_inferred") else "Power factor penalty",
           f"{cur} {K['pf_pen']:,.0f}" if "pf_pen" in K else "No line-item data"),
          ("Demand used vs contract", f"{K['util']:.0f}% ({K['peak']:.1f} of {K['contract']:.1f})" if "util" in K else "No demand data"),
          ("Load factor on contract demand (bill basis)", f"{K['lf_bill']:.0f}%" if "lf_bill" in K else "No demand data")]
    if "tod_d_share" in K:
        kp.append(("Share used 17:00 to 24:00", f"{K['tod_d_share']:.0f}%"))
    if "co2" in K:
        kp.append(("Estimated CO2 (months with kWh)", f"{K['co2']:,.1f} t"))
    if "kvar" in K:
        kp.append(("Indicative capacitor size", f"{K['kvar']:.0f} kVAR"))
    if "lf_peak" in K:
        kp.append(("Load factor on recorded peak demand", f"{K['lf_peak']:.0f}%"))
    kp = [x for x in kp if x[1] not in ("No demand data", "No line-item data")]
    _ud = res["usage"]["max_demand_kva"].dropna() if "max_demand_kva" in res["usage"].columns else []
    if "util" not in K and len(_ud):
        kp.append(("Highest recorded demand", f"{_ud.max():,.1f} {params.get('demand_unit') or 'kVA'}"))
    kp.insert(0, ("Data confidence", conf_label))
    kp.insert(1, ("Billing months reviewed", f"{cov['n_months']}"))
    n_pad = (-len(kp)) % 3
    kp += [("", "")] * n_pad
    big = ParagraphStyle("big", parent=body, fontSize=13, leading=16, fontName="Times-Bold", textColor=NAVY)
    grid = [[[Paragraph(escape(kp[i + j][1]), big), Paragraph(escape(kp[i + j][0]), small)] for j in range(3)]
            for i in range(0, len(kp), 3)]
    g = Table(grid, colWidths=[5.67 * cm] * 3)
    g.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                           ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f7f6f3")),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    if n_pad:
        last_row = len(grid) - 1
        g.setStyle(TableStyle([("SPAN", (3 - n_pad - 1, last_row), (2, last_row))]))
    S += [Paragraph("Key numbers", h2), g]

    costs = ctx.get("costs", {})
    rebates = ctx.get("rebates", {}) or {}

    def _cost(a_):
        """(gross cost, rebate, net cost). A rebate never takes the net below zero."""
        g_ = costs.get(a_["title"]) or a_.get("cost") or 0
        r_ = min(float(rebates.get(a_["title"]) or 0), g_) if g_ else 0.0
        return g_, r_, max(g_ - r_, 0.0)
    imgs = make_charts(res)

    S += [Paragraph("Scope and method", h2),
          P("This is a desk-based review of the electricity bills supplied, not a certified energy audit. "
            "It follows the usual audit sequence: (1) data collection from the bills, (2) analysis of usage, "
            "cost, demand and power factor, (3) recommendations with estimated savings and payback. "
            "No on-site measurements were taken."
            + ((" " + MK.get_market(params.get("market"))["scope_note"])
               if MK.get_market(params.get("market"))["scope_note"] else ""))]
    dc = [[Paragraph(h, cellb) for h in ("Data collected", "Coverage")],
          [P("Months with usage data", cell), P(cov["n_months"], cell)],
          [P("Months with a bill amount", cell), P(cov["n_priced"], cell)],
          [P("Months with maximum-demand readings (exact)", cell), P(cov["n_dem_exact"], cell)],
          [P("Bills with line-item charges", cell), P(cov["n_items"], cell)]]
    if K.get("logger"):
        lg = K["logger"]
        dc.append([P("On-site logger readings", cell), P(f"{lg['n']:,} over {lg['days']:.1f} days", cell)])
    S += [Spacer(1, 4), table(dc, [10 * cm, 7 * cm])]

    if "usage" in imgs:
        S += [KeepTogether([Paragraph("Analysis: usage and cost trends", h2), P(f"Monthly usage ({unit})", small),
                            pic(imgs["usage"])])]
    elif "snapshot" in imgs:
        S += [KeepTogether([Paragraph("Analysis: usage snapshot (single billing month)", h2),
                            P(f"Units by time-of-day zone ({unit}), {cov['last']}. A trend chart needs at least "
                              "three months of bills.", small),
                            pic(imgs["snapshot"])])]
    if "rate" in imgs:
        S += [KeepTogether([Spacer(1, 6), P(f"Cost per {unit}", small), pic(imgs["rate"])])]
    if "lf" in imgs:
        S += [KeepTogether([Spacer(1, 6), P("Load factor (%), bill definition", small), pic(imgs["lf"])])]
    if "profile" in imgs:
        S += [KeepTogether([Spacer(1, 6), P("On-site logger: average kW by hour of day", small),
                            pic(imgs["profile"])])]

    bd = res["breakdown"]
    if bd is not None and len(bd) and bd["amount"].sum() > 0:
        grand = bd[bd["amount"] > 0]["amount"].sum()
        net = bd["amount"].sum()
        rows = [[Paragraph(h, cellb) for h in ("Charge", "Amount", "Share of gross charges")]]
        for _, r in bd.sort_values("amount", ascending=False).iterrows():
            rows.append([P(LABEL[r["item"]], cell), P(f"{cur} {r['amount']:,.0f}", cell),
                         P(f"{r['amount'] / grand * 100:.0f}%", cell)])
        S += [KeepTogether([Paragraph("Analysis: where the money goes", h2),
                            P(f"Based on {cov['n_items']} bill(s) with line items. Gross itemised charges "
                              f"{cur} {grand:,.0f}; rebates and incentives {cur} {grand - net:,.0f}; net bill amount "
                              f"{cur} {net:,.0f}. {'Cost per unit uses the total current charges.' if K.get('cost_basis') == 'gross' else 'Cost per unit is worked out on the net bill amount.'} Shares are of "
                              "gross charges and may differ in other months.", small),
                            Spacer(1, 4), table(rows, [8 * cm, 4.5 * cm, 3 * cm]), Spacer(1, 6),
                            pic(imgs["breakdown"], 13 * cm)])]

    S += [Paragraph("Analysis: detailed findings", h2)]
    for tag, title in ((OK, "Confirmed from the bills"), (CHECK, "Further observations")):
        items = [x for tg, x in res["findings"] if tg == tag]
        if items:
            S += [Paragraph(title, ParagraphStyle("h3", parent=body, fontName="Times-Bold", spaceBefore=4))]
            S += [Paragraph("&bull; " + escape(x), body) for x in items]

    rec_head = Paragraph("Recommendations (in order of priority)", h2)
    if A:
        S += [rec_head]
        h3 = ParagraphStyle("rh", parent=body, fontName="Times-Bold", fontSize=11, spaceBefore=10, spaceAfter=3)
        for i, a in enumerate(A, 1):
            g, rb, c = _cost(a)
            cost_txt = ((f"{cur} {g:,.0f}" + (f" (rebate {cur} {rb:,.0f}, net {cur} {c:,.0f})" if rb else ""))
                        if g > 0 else "Quotation required")
            pay = payback_text(a, c) if c > 0 else ("Covered by rebate" if g > 0 else "Pending quotation")
            facts = Table([[P(k, cell), P(v, cell)] for k, v in (
                ("Estimated saving", fmt_saving(a, cur)), ("Implementation cost", cost_txt), ("Simple payback", pay),
                ("Effort / basis", f"{a['effort']} / {evidence_label(a)}"), ("Action required", next_step(a["title"])))],
                colWidths=[3.8 * cm, 13.2 * cm])
            facts.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                       ("LINEABOVE", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
                                       ("LINEBELOW", (0, -1), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
                                       ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#efede8"))]))
            S += [KeepTogether([P(f"{i}. {a['title']}", h3), P(a["why"]), Spacer(1, 4), facts])]
        S += [P("Order: quick wins first (little or no capital, saving not dependent on eligibility), then conditional "
                "items (the low case is zero or depends on eligibility), then capital items that take longer than "
                "7 years to repay. Within each group the larger estimated saving comes first. One-off and unquantified "
                "actions follow.", small),
              P("Cost is the implementation estimate entered by the preparer. 'Quotation required' means an "
                "implementation quotation is required. Payback is shown only where a cost and a defined annual "
                "saving exist." + (" Where a rebate is shown, payback uses the cost after the rebate; confirm the rebate with the program before relying on it." if any(rebates.values()) else ""), small),
              P("Basis: Per utility bills = read from a bill or calculated from clearly identified bill fields. "
                "Preliminary estimate = uses assumed inputs such as stated load shares, assumed shifts or "
                "extrapolation from limited data. Pending site confirmation = cannot be confirmed without further "
                "records, measurements or tariff interpretation.", small)]
        inv_all = [(a, _cost(a)[2]) for a in A]
        inv_all = [(a, c) for a, c in inv_all if c > 0]
        inv = [(a, c) for a, c in inv_all if a["kind"] == "annual" and a["hi"]]
        if inv_all:
            tc = sum(c for _, c in inv_all)          # every action with a cost, including enabling work such as sub-metering
            if inv:
                lo_s, hi_s = sum(a["lo"] or 0 for a, _ in inv), sum(a["hi"] for a, _ in inv)
                sv = f"{cur} {hi_s:,.0f}" if abs(hi_s - lo_s) < 1 else f"{cur} {lo_s:,.0f} to {hi_s:,.0f}"
                pb = f"{tc / hi_s * 12:.0f} months" if abs(hi_s - lo_s) < 1 or lo_s < 1 else \
                    f"{tc / hi_s * 12:.0f} to {tc / lo_s * 12:.0f} months"
            else:
                sv, pb = "Not quantified", "Not applicable"
            it = [[Paragraph(h, cellb) for h in ("Investment summary (actions with a cost entered)", "")],
                  [P("Total estimated investment" + (" (after rebates)" if any(rebates.values()) else ""), cell), P(f"{cur} {tc:,.0f}", cell)],
                  [P("Combined annual saving (estimate)", cell), P(sv, cell)],
                  [P("Combined simple payback", cell), P(pb, cell)]]
            S += [Spacer(1, 6), KeepTogether([table(it, [10 * cm, 7 * cm])]),
                  P("Savings from different actions can overlap (for example solar and equipment measures "
                    "both reduce kWh), so the combined figure is an upper estimate.", small)]
    else:
        S += [rec_head, P("No action stands out from the data supplied.")]
        for h_ in res.get("hints", []):
            S += [Paragraph("&bull; " + escape(h_), small)]


    gaps = []
    if cov["n_dem_exact"] < 12:
        gaps.append("12 months of exact maximum-demand readings")
    if cov["n_items"] < cov["n_priced"]:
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
    steps.append("Reconcile the figures in the findings with the original bills and the "
                 f"current {MK.get_market(params.get('market'))['tariff_doc']}, including any riders, before acting.")
    for sec_ in res.get("extra_sections") or []:
        blk = [Paragraph(escape(sec_["title"]), h2)] + [P(x) for x in sec_["paras"]]
        tb = sec_.get("table")
        if tb is not None and len(tb):
            t2 = tb.head(10)
            ncol = len(t2.columns)
            rows_ = [[Paragraph(escape(str(c)), cellb) for c in t2.columns]]
            for r_ in t2.itertuples(index=False):
                rows_.append([P(f"{v:,.2f}" if isinstance(v, float) else str(v), cell) for v in r_])
            blk += [Spacer(1, 3), table(rows_, [17 * cm / ncol] * ncol)]
        S += [KeepTogether(blk[:2])] + blk[2:]          # a heading never ends a page on its own
    if ctx.get("proj_on"):
        try:
            pj = project_series(res, ctx["proj_months"], ctx["proj_change"])
            if not pj.empty:
                bt = backtest(res)
                S += [Paragraph("Projection: next months", h2)]
                rows = [[Paragraph(h, cellb) for h in
                         ("Month", f"Units ({unit}) low / mid / high", f"Bill ({cur}) low / mid / high", "Method")]]
                for x in pj.itertuples():
                    bill = ("-" if pd.isna(x.bill_mid) else
                            f"{x.bill_low:,.0f} / {x.bill_mid:,.0f} / {x.bill_high:,.0f}")
                    rows.append([P(x.month, cell),
                                 P(f"{x.units_low:,.0f} / {x.units_mid:,.0f} / {x.units_high:,.0f}", cell),
                                 P(bill, cell), P(METHOD_LABEL[x.method], cell)])
                S += [table(rows, [2.2 * cm, 5.3 * cm, 5.3 * cm, 4.2 * cm]), Spacer(1, 4),
                      pic(make_projection_chart(res, pj, unit), 14 * cm)]
                note = ("Fixed charges are held at the latest bill and per-unit charges at the latest rates. Demand charges follow the same month last year for seasonal projections, otherwise the latest bill. "
                        "If the latest demand charge was set by a ratchet or a power-factor adjustment, the projection "
                        "carries that forward until the peak drops out or the power factor is corrected. A tariff or "
                        "fuel-adjustment change or a new demand peak would also move these figures. ")
                if ctx.get("proj_change"):
                    note += f"An activity change of {ctx['proj_change']:+.0f}% was applied. "
                if bt.get("n_tests"):
                    note += ((bt["note"] if bt.get("seasonal") else
                              f"Back-test grade: {bt['grade']} (average error {bt['mape_units']:.0f}% on units). "
                              + bt["note"]))
                else:
                    note += "Too few bills to back-test, so treat this as a scenario, not a forecast."
                S += [P(note, small)]
        except Exception as e:
            S += [P(f"Projection could not be added: {e}", small)]
    S += report_extras.sections(res, ctx, params, h2, body, cell)
    S += [Paragraph("Next steps", h2)] + [Paragraph("&bull; " + escape(x), body) for x in steps]

    S += [Paragraph("Assumptions", h2)]
    notes = [f"Amounts are in {cur}, as printed on the bills.",
             f"Usage is measured in {unit}, the unit the bills charge energy on. Cost per {unit} = {'total current charges' if K.get('cost_basis') == 'gross' else 'net bill'} "
             "amount divided by units, using only months that have both. Load factor = monthly units divided by "
             "(peak demand x hours in the month), with kW and kVA treated as equal; the bill-definition load "
             "factor uses contract demand instead of peak demand.",
             ("Cost per unit uses total current charges as billed, before rebates and incentives; the net amount "
              "after them is shown in the cost table." if K.get("cost_basis") == "gross" else
              "Net bill amount is after rebates and incentives; gross itemised charges are before them."),
             "Savings are indicative estimates based only on the bills supplied, not guarantees. Actions can "
             "overlap, so the total is not additive."]
    if res.get("annual_months", 12) < 12:
        notes.append(f"Yearly figures are {res.get('annual_note')}.")
    for lab in res.get("autofill", []):
        notes.append("Tariff input: " + lab + ".")
    for k, lab in (("energy_rate", "Energy charge per unit"), ("demand_rate", f"Demand charge per {params.get('demand_unit') or 'kVA'} per month"),
                   ("min_pct", "Minimum billing demand (% of contract)")):
        if params.get(k) and not any(lab in x for x in res.get("autofill", [])):
            notes.append(f"Tariff input used: {lab} = {params[k]}.")
    if cov["n_dem"] > cov["n_dem_exact"]:
        notes.append("Some demand values were read from bill charts and are approximate (to the nearest 5 kVA).")
    if params.get("pf_target") and not K.get("kvar_to_099") and any(
            w in a["title"].lower() for a in res["actions"] for w in ("power factor", "capacitor")):
        notes.append(f"Capacitor sizing uses a power factor target of {params.get('pf_required') or params['pf_target']}. "
                     + ("Demand is treated as kVA unless the bill says kW." if MK.get_market(params.get("market"))["name"] == MK.INDIA
                        else "Demand is billed on kW, so the size is indicative; confirm it with a power analyzer."))
    if params.get("emission"):
        notes.append(f"Emissions use {params['emission']} tCO2 per MWh, as entered by the preparer.")
    if params.get("solar_kwp") and params.get("solar_yield"):
        notes.append("Solar scenario: the yield and cost per kWp were entered by the preparer and "
                     "should come from a vendor proposal. Export to the grid is ignored.")
    if params.get("measures") is not None and len(params["measures"]):
        notes.append("Savings for the equipment measures entered by the preparer are valued at the energy charge "
                     "per unit, so they exclude " + ("wheeling, duty and other per-unit charges."
                     if MK.get_market(params.get("market"))["name"] == MK.INDIA else
                     "fuel adjustment, riders, sales tax and other per-unit charges."))
    if params.get("tod_shift_pct"):
        notes.append(f"Time-of-day scenario: {params['tod_shift_pct']:.0f}% of evening units are assumed movable "
                     "to daytime hours; check this against the plant's shifts.")
    notes += res.get("assumptions", [])
    if ctx.get("tariff_notes"):
        notes.append("Tariff notes: " + ctx["tariff_notes"])
    S += [Paragraph("&bull; " + escape(n), body) for n in notes]

    det = [a for a in A if a.get("detail")]
    if det:
        S += [Paragraph("Appendix: how each estimate was calculated", h2)]
        S += [Paragraph("<b>" + escape(a["title"]) + ".</b> " + escape(a["detail"]), body) for a in det]

    S += [Spacer(1, 10), P("Disclaimer: " + MK.disclaimer(params.get("market")), small)]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title="Bill-Based Energy Review",
                      author=ctx["prepared_by"]).build(S, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


DISCLAIMER = MK.disclaimer(MK.INDIA)   # India wording; reports use the selected market


# ------------------------------- the app ---------------------------------
GEMINI_MODEL = "gemini-3.5-flash"   # change here if the model name or quota changes

import streamlit as st
from google import genai
from google.genai import types

st.set_page_config(page_title="Energy Audit Dashboard", layout="wide")
st.title("Energy Audit Dashboard")
st.caption("Indicative bill-based review, not a certified energy audit. Check figures against the original bills.")
st.session_state.setdefault("gen", 0)


def _secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return default


@st.cache_resource
def usage_store():
    return UsageStore()


def check_login_screen():
    """Per-customer access codes (ACCESS_CODES) and an optional admin APP_PASSWORD. Open if neither is set."""
    admin_pw = _secret("APP_PASSWORD")
    try:
        codes = parse_codes(dict(st.secrets["ACCESS_CODES"]))
    except Exception:
        codes = {}
    if not admin_pw and not codes:
        st.session_state.setdefault("user", ADMIN_LABEL)
        return True
    # a code removed from the secrets stops working at once, even for a session that is already open
    if st.session_state.get("authed"):
        user = st.session_state.get("user")
        if user == ADMIN_LABEL or user in {lab for lab, _ in codes.values()}:
            return True
        st.session_state.clear()
        st.error("Your access has ended. Please contact your auditor.")
        return False
    entered = st.text_input("Access code or password", type="password")
    if entered:
        ok, label, msg = check_login(entered, admin_pw, codes)
        if ok:
            st.session_state["authed"], st.session_state["user"] = True, label
            st.rerun()
        else:
            st.error(msg)
    return False


if not check_login_screen():
    st.stop()

USER = st.session_state.get("user", ADMIN_LABEL)
try:
    AI_LIMIT = int(_secret("DAILY_AI_LIMIT", 30))
except (TypeError, ValueError):
    AI_LIMIT = 30


class AICapReached(Exception):
    pass


def ai_left():
    """AI calls left today for this user, or None when unlimited."""
    return usage_store().remaining(USER, AI_LIMIT)


def ai_spend():
    """Call right before each real Gemini request. Raises AICapReached when today's allowance is used up."""
    left = ai_left()
    if left is not None and left <= 0:
        raise AICapReached(f"Today's AI limit ({AI_LIMIT} requests) is used up. It resets tomorrow; "
                           "the rest of the app still works without AI.")
    usage_store().add(USER)


MKT = MK.get_market(st.session_state.get("market_name"))
MK.apply_labels(LABEL, MKT["name"])

with st.sidebar:
    st.caption(f"Signed in: {USER}" if USER != ADMIN_LABEL else "Signed in: admin")
    st.selectbox("Market (bill format and rules)", MK.MARKET_NAMES, key="market_name",
                 help="Sets the currency, bill-reading rules, wording, reference standards and tools. "
                      "Pick the market the bills come from.")
    left = ai_left()
    st.caption("AI requests today: unlimited" if left is None else f"AI requests left today: {left} of {AI_LIMIT}")
    st.markdown("**Save or reopen your work**")
    st.caption("Download your bill table and everything you typed into the tools, then upload the file on "
               "another day to continue.")
    save_slot = st.empty()
    up = st.file_uploader("Reopen saved entries", type="json", key="entries_upload")
    if up is not None:
        sig = (up.name, up.size)
        if st.session_state.get("entries_sig") != sig:
            try:
                tabs_, scal_ = unpack_entries(up.getvalue().decode("utf-8", errors="replace"))
                for k in SAVE_EDITOR_KEYS:          # drop old editor edits so the loaded tables show cleanly
                    st.session_state.pop(k, None)
                for k, v in tabs_.items():
                    st.session_state[k] = v
                for k, v in scal_.items():
                    st.session_state[k] = v
                st.session_state["edited_bills"] = None
                if "base" in tabs_:
                    st.session_state["gen"] += 1
                st.session_state["entries_sig"] = sig
                st.success(f"Reopened {len(tabs_)} table(s). Open the Audit tab.")
            except ValueError as e:
                st.session_state["entries_sig"] = sig
                st.error(str(e))


def gemini_client():
    left = ai_left()
    if left is not None and left <= 0:
        st.error(f"Today's AI limit ({AI_LIMIT} requests) is used up. It resets tomorrow; "
                 "the rest of the app still works without AI.")
        return None
    try:
        return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    except Exception:
        st.error("Gemini key missing. Add GEMINI_API_KEY to .streamlit/secrets.toml.")
        return None


def is_quota_error(e):
    s = str(e)
    return "429" in s or "RESOURCE_EXHAUSTED" in s


def _gemini_json(client, name, data, prompt):
    ai_spend()
    n = name.lower()
    mime = "application/pdf" if n.endswith(".pdf") else ("image/png" if n.endswith(".png") else "image/jpeg")
    r = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[types.Part.from_bytes(data=data, mime_type=mime), prompt],
        config=types.GenerateContentConfig(response_mime_type="application/json"))
    return json.loads(r.text)


# cached on the file contents, so the same bill never costs a second API call (_client is not hashed)
@st.cache_data(show_spinner=False)
def read_bill(_client, name, data, market="India"):
    return _gemini_json(_client, name, data, MK.reader_prompt(market, READER_PROMPT))


@st.cache_data(show_spinner=False)
def read_history(_client, name, data, market="India"):
    return _gemini_json(_client, name, data, MK.history_prompt(market, HISTORY_PROMPT))


def _home_params():
    """Plain-Python home inputs for the recommendations engine. Empty when the home sections were not used."""
    hc = st.session_state.get("home_checks") or {}
    out = {}
    if hc.get("walk"):
        out["home_walk"] = dict(hc["walk"])
    rk = hc.get("ranking")
    if rk is not None and len(rk):
        out["home_ranking"] = [{"upgrade": r["Upgrade"], "cost": float(r["Cost"]), "rebate": float(r["Rebate"]),
                                "annual_saving": None if pd.isna(r["Annual saving"]) else float(r["Annual saving"])}
                               for _, r in rk.iterrows()]
    rv = st.session_state.get("rvalue_gap") or {}
    if rv.get("rows"):
        out["home_rvalue"] = {"rows": [dict(x) for x in rv["rows"]], "add_material": rv.get("add_material", "")}
    pc = st.session_state.get("home_precheck") or {}
    if pc.get("flagged") and HAVE_STATES:
        why = {b["id"]: b["why"] for b in SL.rebate_blockers()}
        out["home_blockers"] = [{"id": i, "why": why.get(i, i)} for i in pc["flagged"]]
    return out


def show_audit(df):
    with st.expander("Tariff details (filled automatically from the bill when it prints them)"):
        energy_rate = st.number_input("Energy charge per unit (0 = use the bill)", min_value=0.0, value=0.0)
        demand_rate = st.number_input(f"Demand charge per {MKT['demand_unit']} per month (0 = use the bill)", min_value=0.0, value=0.0)
        min_pct = st.number_input("Minimum billing demand, % of contract demand (0 = use the bill)",
                                  min_value=0.0, max_value=100.0, value=0.0,
                                  help="If the bill does not print it: 0 if demand is billed on actual readings only, "
                                       "or the % from your tariff, or 100 if billed on contract demand.")
        ratchet_pct = st.number_input("Demand ratchet: % of the highest demand in the previous 11 months (0 = none)",
                                      min_value=0.0, max_value=100.0, value=0.0, disabled=MKT["india_features"],
                                      help="United States and other markets: check the rate schedule. A ratchet keeps the "
                                           "billed demand from falling below this share of a past peak.")
        min_bill_kw = st.number_input(f"Minimum billing demand ({MKT['demand_unit']}), if the rate has one (0 = none)",
                                      min_value=0.0, value=0.0, disabled=MKT["india_features"])
        pf_required = st.number_input("Utility's minimum power factor (0 = not entered)", min_value=0.0, max_value=1.0,
                                      value=0.0, step=0.01, disabled=MKT["india_features"],
                                      help="United States: from the rate schedule. Needed to price a power-factor penalty on "
                                           "kW-billed demand. Penalties are rarely printed on the bill.")
        rebate_rate = st.number_input("Consumption rebate per unit (0 = use the bill)", min_value=0.0, value=0.0,
                                      disabled=not MKT["india_features"],
                                      help="If the bill pays a rebate on units above a reference level, a unit you save "
                                           "may lose that rebate, so saved units are valued lower by this amount.")
        tariff_notes = st.text_area("Tariff notes (optional): paste rules or penalties from the bill")
    with st.expander("Site location and roof (needed for the solar recommendation)", expanded=True):
        site_type = st.selectbox("Type of site", MKT["site_types"],
                                 help="Compressed-air and motor/VFD recommendations are made for industrial sites only.")
        lat = st.number_input("Latitude of the site (0 = not set)", min_value=-90.0, max_value=90.0,
                              value=0.0, format="%.4f",
                              help="Right-click the site on Google Maps and copy the first number.")
        lon = st.number_input("Longitude of the site (0 = not set)", min_value=-180.0, max_value=180.0,
                              value=0.0, format="%.4f")
        roof_sqm = st.number_input(f"Shadow-free roof area in {MKT['area_unit']} (0 = unknown)", min_value=0.0, value=0.0,
                                   help="Caps the solar size at about 10 sq m (108 sq ft) per kW.")
        if MKT["area_unit"] == "sq ft":
            roof_sqm = roof_sqm / 10.7639
        use_weather = st.checkbox("Also compare usage with local temperature (uses the same location)")
        if use_weather and not (lat and lon):
            st.warning("Enter the latitude and longitude to use the temperature comparison.")
            use_weather = False

    with st.expander("Walk-through answers (unanswered items are not recommended)", expanded=True):
        walk = {k: st.selectbox(q, ["Not checked", "Yes", "No"], key=k) for k, q in (
            ("has_compressors", "Air compressors on site?"), ("has_motors", "Fans or pumps without speed drives?"),
            ("has_hvac", "Is the space heated or cooled?"), ("has_chargers", "Electric forklift chargers?"),
            ("has_docks", "Loading dock doors?"))}

    with st.expander("Home pre-check: rebate blockers and state programs (optional)"):
        if not HAVE_STATES:
            st.info("states_loader.py or states.json was not found, so this section is switched off.")
        else:
            st.caption("Things that can stop a rebate or an insulation job. Answer before you book an audit or a contractor.")
            _all = SL.all_states()
            _codes = [""] + sorted(_all, key=lambda c: _all[c]["name"])
            pc_state = st.selectbox("State", _codes, key="pc_state",
                                    format_func=lambda c: "Not selected" if not c else _all[c]["name"] + ("" if _all[c].get("researched") else " (no rebate data yet)"))
            pc_answers, pc_flagged = {}, []
            for b in SL.rebate_blockers():
                ans = st.selectbox(b["question"], ["Not checked", "Yes", "No", "Not sure"], key="pc_" + b["id"])
                pc_answers[b["id"]] = ans
                if b["id"] == "prior_work":
                    hit = ans == "Yes"      # for this question only "Yes" is the problem
                else:
                    hit = ans in ("Yes", "Not sure")
                if hit:
                    pc_flagged.append(b)
                    st.warning(b["why"])
            st.markdown("**Upgrades that often do not pay back**")
            pc_steam = st.checkbox("Steam heat, and the basement is warm from the pipes", key="pc_steam")
            pc_attic = st.checkbox("Unfinished attic, and the attic floor is already insulated to target", key="pc_attic")
            _skip = {r["id"]: r["advice"] for r in SL.skip_rules()}
            if pc_steam:
                st.info(_skip["steam_pipes_warm_basement"])
            if pc_attic:
                st.info(_skip["rafters_over_insulated_floor"])
            if pc_state:
                st.markdown("**Programs in this state**")
                for level, text in SL.program_lines(pc_state):
                    {"ok": st.success, "warn": st.warning}.get(level, st.info)(text)
                _st = SL.get_state(pc_state) or {}
                _t = _st.get("attic_target_r")
                if isinstance(_t, dict) and _t.get("value"):
                    st.caption(f"Attic insulation target used here: R-{_t['value']} ({_t.get('status', 'verify')}). {_t.get('source', '')}")
            with st.popover("Suggested order of work"):
                for i, step in enumerate(SL.baby_steps(), 1):
                    st.write(f"{i}. {step}")
            if pc_flagged:
                st.error(f"{len(pc_flagged)} item(s) could block a rebate or an insulation job. Sort these out first.")
            st.session_state["home_precheck"] = {"state": pc_state, "answers": pc_answers,
                                                 "flagged": [b["id"] for b in pc_flagged],
                                                 "skip": (["steam_pipes_warm_basement"] if pc_steam else []) +
                                                         (["rafters_over_insulated_floor"] if pc_attic else [])}

    with st.expander("R-value gap calculator (optional)"):
        if not HAVE_RVAL:
            st.info("rvalue.py was not found, so this section is switched off.")
        else:
            st.caption("Enter what is there now. R-per-inch values are typical figures; the product label wins. "
                       "Layers of different materials are not added together, so enter the main layer.")
            _tgt = None
            if HAVE_STATES:
                _t = ((SL.get_state(st.session_state.get("pc_state")) or {}).get("attic_target_r"))
                if isinstance(_t, dict) and _t.get("value"):
                    _tgt = float(_t["value"])
            if _tgt:
                st.caption(f"Attic floor target taken from the state selected in the pre-check: R-{_tgt:g} (verify against your local code).")
            else:
                st.caption("No state target available. Type a target R-value in each row, or pick a state in the pre-check above.")
            rv_add = st.selectbox("Material you would add", RV.ADD_MATERIALS, key="rv_add")
            rv_cond = st.selectbox("Condition of the existing insulation", list(RV.CONDITION), key="rv_cond")
            rv_edit = st.data_editor(
                pd.DataFrame({"component": ["Attic floor"], "material": ["Blown cellulose"],
                              "depth_in": [None], "target_r": [0.0]}),
                num_rows="dynamic", key="rv_editor",
                column_config={
                    "component": st.column_config.SelectboxColumn("Where", options=RV.COMPONENTS),
                    "material": st.column_config.SelectboxColumn("Existing material", options=RV.MATERIALS),
                    "depth_in": st.column_config.NumberColumn("Depth (in)", min_value=0.0),
                    "target_r": st.column_config.NumberColumn("Target R (0 = use default)", min_value=0.0)})
            rv_rows = RV.gap_table(rv_edit.to_dict("records"), rv_add, rv_cond, _tgt)
            if rv_rows:
                st.dataframe(pd.DataFrame(rv_rows).rename(columns={
                    "component": "Where", "material": "Material", "depth_in": "Depth (in)", "current_r": "Current R",
                    "target_r": "Target R", "gap_r": "Gap (R)", "add_inches": f"Add ({rv_add}, in)", "status": "Status"}),
                    hide_index=True)
                st.caption("Do not block soffit vents or roof vents when adding attic insulation.")
                if "vermiculite" in ((st.session_state.get("home_precheck") or {}).get("flagged") or []):
                    st.warning("The pre-check flagged vermiculite. Sort that out before adding insulation.")
            st.session_state["rvalue_gap"] = {"rows": rv_rows, "add_material": rv_add, "condition": rv_cond}

    with st.expander("Old-house mode, baby-step plan and opportunity triggers (optional)"):
        if not HAVE_PLAN:
            st.info("home_plan.py was not found, so this section is switched off.")
        else:
            hp_year = st.number_input("Year built (0 = not sure)", min_value=0, max_value=2100, value=0, step=1, key="hp_year")
            hp_wall = st.selectbox("Wall insulation", HP.WALLS, key="hp_wall")
            hp_heat = st.selectbox("Heating", HP.HEATING, key="hp_heat")
            hp_win = st.selectbox("Windows", HP.WINDOWS, key="hp_win")
            hp_warm = st.checkbox("Basement is warm from the heating pipes", key="hp_warm")
            hp_notes = HP.old_house_notes(hp_year, hp_wall, hp_heat, hp_win, hp_warm)
            for n_ in hp_notes:
                (st.warning if n_["level"] == "warn" else st.info)(n_["text"])
            hp_trig = st.multiselect("Is something failing or open? Pick it for what to do at the same time",
                                     list(HP.TRIGGERS), key="hp_trig")
            for t_ in hp_trig:
                st.markdown(f"**{t_}**")
                for item_ in HP.TRIGGERS[t_]:
                    st.write("- " + item_)
            st.markdown("**Baby-step plan** (enter your own cost for each step and tick what is done)")
            hp_plan = st.data_editor(
                pd.DataFrame({"step": [s["step"] for s in HP.BABY_STEPS], "unlocks": [s["unlocks"] for s in HP.BABY_STEPS],
                              "cost": [0.0] * len(HP.BABY_STEPS), "done": [False] * len(HP.BABY_STEPS)}),
                disabled=["step", "unlocks"], hide_index=True, key="hp_plan",
                column_config={"cost": st.column_config.NumberColumn("Cost", min_value=0.0),
                               "done": st.column_config.CheckboxColumn("Done")})
            hp_left = hp_plan[~hp_plan["done"].astype(bool)]
            if len(hp_left):
                st.info(f"Next step: {hp_left.iloc[0]['step']}. {hp_left.iloc[0]['unlocks']} "
                        f"Cost left across open steps: {float(hp_left['cost'].fillna(0).sum()):,.0f}.")
            else:
                st.success("All steps are marked done.")
            st.session_state["home_plan"] = {
                "year": int(hp_year), "walls": hp_wall, "heating": hp_heat, "windows": hp_win,
                "notes": [n_["text"] for n_ in hp_notes],
                "triggers": {t_: HP.TRIGGERS[t_] for t_ in hp_trig},
                "steps": hp_plan.fillna({"cost": 0.0}).to_dict("records")}

    with st.expander("Plug-load and circuit-monitor import (optional)"):
        if not HAVE_PLAN:
            st.info("home_plan.py was not found, so this section is switched off.")
        else:
            st.caption("Upload a CSV exported from a circuit monitor. It works with a time column plus one column per "
                       "device, or with device and usage columns. Choose what the numbers mean below.")
            pl_file = st.file_uploader("Monitor CSV", type="csv", key="pl_file")
            pl_units = st.selectbox("Values in the file are", ["kWh per interval", "Average kW"], key="pl_units")
            pl_rate = st.number_input("Price per kWh (0 = hide cost)", min_value=0.0, value=0.0, key="pl_rate")
            st.session_state["plug_loads"] = None
            if pl_file is not None:
                try:
                    pl_df, pl_notes = HP.parse_loads(pl_file.getvalue(), pl_units)
                    show = pl_df.rename(columns={"device": "Device", "avg_w": "Average W", "standby_w": "Standby W (low 5%)",
                                                 "kwh_year": "kWh a year", "share_pct": "Share %"}).round(1)
                    if pl_rate:
                        show["Cost a year"] = (pl_df["kwh_year"] * pl_rate).round(0)
                    st.dataframe(show, hide_index=True)
                    st.bar_chart(pl_df.set_index("device")["kwh_year"])
                    for n_ in pl_notes:
                        st.caption(n_)
                    st.session_state["plug_loads"] = {"rows": pl_df.to_dict("records"), "notes": pl_notes, "rate": float(pl_rate)}
                except Exception as e:
                    st.error(f"Could not read this file: {e}")

    with st.expander("Home walk-through and checklists (optional)"):
        if not HAVE_CHECKS:
            st.info("home_checks.py was not found, so this section is switched off.")
        else:
            _cc = lambda **k: {"item": st.column_config.TextColumn("Item"),
                               "status": st.column_config.SelectboxColumn("Status", options=HC.STATUS),
                               "notes": st.column_config.TextColumn("Notes")}
            st.markdown("**Walk-through** (each Yes adds a recommendation)")
            hc_walk = {k_: st.selectbox(q_, ["Not checked", "Yes", "No"], key="hw_" + k_) for k_, q_, _r in HC.WALK}
            hc_recs = HC.walk_recs(hc_walk)
            for r_ in hc_recs:
                st.info(r_)
            st.markdown("**Air-sealing checklist**")
            hc_air = st.data_editor(pd.DataFrame({"item": HC.AIR_SEAL, "status": ["Not checked"] * len(HC.AIR_SEAL),
                                                  "notes": [""] * len(HC.AIR_SEAL)}),
                                    disabled=["item"], hide_index=True, key="hc_air", column_config=_cc())
            st.markdown("**Attic checklist**")
            st.caption("Do not block soffit vents or roof vents when adding insulation.")
            hc_attic = st.data_editor(pd.DataFrame({"item": HC.ATTIC, "status": ["Not checked"] * len(HC.ATTIC),
                                                    "notes": [""] * len(HC.ATTIC)}),
                                      disabled=["item"], hide_index=True, key="hc_attic", column_config=_cc())
            st.markdown("**Window assessment** (add a row per window or group)")
            hc_win_in = st.data_editor(
                pd.DataFrame({"location": [""], "pane": ["Single pane"], "condition": ["Good"]}),
                num_rows="dynamic", hide_index=True, key="hc_win",
                column_config={"location": st.column_config.TextColumn("Window"),
                               "pane": st.column_config.SelectboxColumn("Glazing", options=HC.PANES),
                               "condition": st.column_config.SelectboxColumn("Condition", options=HC.CONDITIONS)})
            hc_win = HC.window_table(hc_win_in)
            if len(hc_win):
                st.dataframe(hc_win, hide_index=True)

    with st.expander("Test logs and hot spots (optional)"):
        if not HAVE_CHECKS:
            st.info("home_checks.py was not found, so this section is switched off.")
        else:
            st.markdown("**Blower door log**")
            hc_vol = st.number_input("House volume in cubic feet (floor area times ceiling height)", min_value=0.0,
                                     value=0.0, key="hc_vol")
            hc_bl_in = st.data_editor(
                pd.DataFrame({"date": [""], "stage": ["Before"], "cfm50": [None]}), num_rows="dynamic", hide_index=True,
                key="hc_bl", column_config={"date": st.column_config.TextColumn("Date"),
                                            "stage": st.column_config.SelectboxColumn("Stage", options=["Before", "After"]),
                                            "cfm50": st.column_config.NumberColumn("CFM50", min_value=0.0)})
            hc_bl = HC.blower_table(hc_bl_in, hc_vol)
            if len(hc_bl):
                st.dataframe(hc_bl, hide_index=True)
                if hc_vol <= 0:
                    st.caption("Enter the house volume to get ACH50.")
                if HC.blower_summary(hc_bl):
                    st.success(HC.blower_summary(hc_bl))
            st.markdown("**Duct leakage log**")
            hc_area = st.number_input("Conditioned floor area (sq ft)", min_value=0.0, value=0.0, key="hc_area")
            hc_du_in = st.data_editor(
                pd.DataFrame({"date": [""], "kind": ["Pressure test"], "finding": [""], "cfm25": [None], "fixed": [False]}),
                num_rows="dynamic", hide_index=True, key="hc_duct",
                column_config={"date": st.column_config.TextColumn("Date"),
                               "kind": st.column_config.SelectboxColumn("Type", options=["Pressure test", "Thermal camera", "Visual check"]),
                               "finding": st.column_config.TextColumn("Finding"),
                               "cfm25": st.column_config.NumberColumn("CFM25 (if tested)", min_value=0.0),
                               "fixed": st.column_config.CheckboxColumn("Fixed")})
            hc_du = HC.duct_table(hc_du_in, hc_area)
            if len(hc_du):
                st.dataframe(hc_du, hide_index=True)
                st.caption("Compare CFM25 per 100 sq ft with your local code or program limit.")
            st.markdown("**Hot-spot tracker**")
            hc_hs_in = st.data_editor(
                pd.DataFrame({"room": [""], "problem": ["Too hot"], "severity": [3], "fixes": [""], "notes": [""]}),
                num_rows="dynamic", hide_index=True, key="hc_hot",
                column_config={"room": st.column_config.TextColumn("Room"),
                               "problem": st.column_config.SelectboxColumn("Problem", options=["Too hot", "Too cold", "Drafty", "Humid"]),
                               "severity": st.column_config.NumberColumn("Severity 1-5", min_value=1, max_value=5, step=1),
                               "fixes": st.column_config.TextColumn("Fixes tried"),
                               "notes": st.column_config.TextColumn("Notes")})
            hc_hs = HC.hotspot_table(hc_hs_in)
            st.caption("Attach photos under 'End use, benchmark and photos' and name each file after the room.")

    with st.expander("Upgrade ranking, DIY vs pro and maintenance (optional)"):
        if not HAVE_CHECKS:
            st.info("home_checks.py was not found, so this section is switched off.")
        else:
            st.markdown("**Rank upgrades by payback** (enter your own cost and yearly saving)")
            hc_rk_in = st.data_editor(
                pd.DataFrame({"upgrade": ["Air sealing", "Attic insulation", "Storm windows"], "cost": [0.0] * 3,
                              "rebate": [0.0] * 3, "annual_saving": [None] * 3}),
                num_rows="dynamic", hide_index=True, key="hc_rank",
                column_config={"upgrade": st.column_config.TextColumn("Upgrade"),
                               "cost": st.column_config.NumberColumn("Cost", min_value=0.0),
                               "rebate": st.column_config.NumberColumn("Rebate (confirmed in writing)", min_value=0.0),
                               "annual_saving": st.column_config.NumberColumn("Saving a year", min_value=0.0)})
            hc_rank = HC.rank_upgrades(hc_rk_in)
            if len(hc_rank):
                st.dataframe(hc_rank, hide_index=True)
                st.caption("Payback is cost after rebate divided by yearly saving. Savings are your estimates, not measured.")
            st.markdown("**DIY or pro?**")
            st.dataframe(HC.DIY_VS_PRO, hide_index=True)
            st.markdown("**Maintenance schedule**")
            hc_mt = st.data_editor(HC.MAINTENANCE, num_rows="dynamic", hide_index=True, key="hc_maint",
                                   column_config={"task": st.column_config.TextColumn("Task"),
                                                  "every_months": st.column_config.NumberColumn("Every (months)", min_value=1, step=1)})
            hc_start = st.date_input("First date", value=date.today(), key="hc_start")
            st.download_button("Download reminders (.ics calendar file)", HC.maintenance_ics(hc_mt, hc_start),
                               "home_maintenance.ics", "text/calendar", key="hc_ics")
            st.session_state["home_checks"] = {
                "walk": hc_walk, "walk_recs": hc_recs, "air": hc_air, "attic": hc_attic, "windows": hc_win, "blower": hc_bl,
                "blower_summary": HC.blower_summary(hc_bl) if len(hc_bl) else "", "ducts": hc_du, "hotspots": hc_hs,
                "ranking": hc_rank, "maintenance": hc_mt}

    with st.expander("Facility details for the report (blank shows as Not provided)"):
        facility = {"area_sqft": st.number_input("Floor area (sq ft)", min_value=0.0, key="fac_area")}
        for k, lab in (("description", "Building description"), ("hours", "Operating hours"), ("hvac", "HVAC systems"),
                       ("lighting", "Lighting systems"), ("observed", "Conditions observed on site")):
            facility[k] = st.text_input(lab, key="fac_" + k).strip()

    with st.expander("End use, benchmark and photos (optional)"):
        st.caption("Equipment inventory: enter what was counted on site. Watts is the typical draw of one item.")
        facility["inventory"] = st.data_editor(
            pd.DataFrame({c: pd.Series(dtype="object" if c == "end_use" else "float")
                          for c in ("end_use", "qty", "watts", "hours_per_day", "days_per_year")}),
            num_rows="dynamic", key="inventory_editor")
        facility["bench_eui"] = st.number_input("Benchmark for similar buildings (kBtu per sq ft a year)", min_value=0.0)
        facility["bench_source"] = st.text_input("Where the benchmark comes from").strip()
        facility["target_eui"] = st.number_input("Agreed target (kBtu per sq ft a year)", min_value=0.0)
        facility["files"] = [(f.name, f.getvalue()) for f in st.file_uploader(
            "Site photos and attachments", type=["png", "jpg", "jpeg", "pdf", "csv", "xlsx"],
            accept_multiple_files=True, key="site_files") or []]

    facility["home_in_report"] = st.checkbox("Include the home sections in the report (home audits only)", value=False,
                                             key="fac_home_in_report")
    facility["home_precheck"] = st.session_state.get("home_precheck")
    facility["rvalue_gap"] = st.session_state.get("rvalue_gap")
    facility["home_plan"] = st.session_state.get("home_plan")
    facility["plug_loads"] = st.session_state.get("plug_loads")
    facility["home_checks"] = st.session_state.get("home_checks")

    with st.expander("Advanced analysis (optional)"):
        pf_target = st.number_input("Target power factor", min_value=0.80, max_value=1.0, value=0.95, step=0.01)
        tod_shift_pct = st.number_input("Share of evening (zone D) units that could move to daytime (%), India bills with time-of-day zones",
                                        disabled=not MKT["india_features"],
                                        min_value=0.0, max_value=100.0, value=20.0, step=5.0,
                                        help="Only used when the bills show time-of-day zones. Check it against "
                                             "the plant's shifts; set 0 to skip.")
        if not MKT["india_features"]:
            tod_shift_pct = 0.0
        emission = st.number_input("Grid emission factor (tCO2 per MWh, 0 to skip)", min_value=0.0, value=0.0,
                                   help=MKT["emission_hint"])
        st.markdown("**Rooftop solar: manual override** (leave all three at 0 and the app sizes the system "
                    "from the site location and the daytime load)")
        solar_kwp = st.number_input("System size (kWp)", min_value=0.0, value=0.0)
        solar_yield = st.number_input("Yearly yield (kWh per kWp)", min_value=0.0, value=0.0,
                                      help="Take this from the solar vendor's proposal. 0 = use the site's solar data.")
        solar_cost = st.number_input("Cost per kWp", min_value=0.0, value=0.0,
                                     help=f"0 = {MKT['solar_cost_note']}. Replace it with a vendor quote.")
        st.markdown("**Equipment saving calculator** (LED, motors, VFDs, etc.)")
        measures = st.data_editor(pd.DataFrame({c: pd.Series(dtype="object" if c == "measure" else "float")
                                                for c in MEASURE_COLS}),
                                  num_rows="dynamic", key="measures_editor")
        st.markdown("**On-site logger data** (CSV with a timestamp column and a kW column)")
        logger_file = st.file_uploader("Power logger CSV", type="csv", key="logger_csv")

    logger = None
    if logger_file is not None:
        try:
            logger = parse_logger(pd.read_csv(logger_file), dayfirst=bool(MKT["india_features"]))
            if logger["dropped"]:
                st.warning(f"{logger['dropped']} of {logger['n_file']} logger rows had an unreadable date or kW value "
                           "and were left out. Check the file's date format.")
            st.caption(f"Logger read as {logger['date_order']} dates: {logger['n']:,} readings from "
                       f"{logger['first']:%d %b %Y} to {logger['last']:%d %b %Y}.")
        except Exception as e:
            st.error(f"Could not read the logger file: {e}")

    with st.expander("Final report details", expanded=True):
        client_name = st.text_input("Client name")
        site = st.text_input("Site / location")
        prepared_by = st.text_input("Prepared by (your name or company)")
        currency = st.text_input("Currency label", value=MKT["currency"], key="cur_" + MKT["code"])
        company = st.text_input("Company name (optional)")
        contact = st.text_input("Contact details (optional)")
        logo_file = st.file_uploader("Logo (optional)", type=["png", "jpg", "jpeg"], key="logo")
        polish = st.checkbox("Polish the executive summary with AI (numbers are checked)", value=False)
        proj_on = st.checkbox("Include bill projection in the report", value=True, disabled=not HAVE_PROJ)
        proj_months = st.slider("Months to project", 1, 12, 6)
        proj_change = st.number_input("Expected change in activity (%)", min_value=-50.0, max_value=100.0, value=0.0)

    params = {"energy_rate": energy_rate, "demand_rate": demand_rate, "min_pct": min_pct, "rebate_rate": rebate_rate,
              "use_weather": use_weather, "lat": lat, "lon": lon, "pf_target": pf_target,
              "emission": emission, "solar_kwp": solar_kwp, "solar_yield": solar_yield,
              "solar_cost": solar_cost, "measures": measures, "logger": logger,
              "tod_shift_pct": tod_shift_pct, "roof_sqm": roof_sqm, "site_type": site_type,
              "market": MKT["name"], "demand_unit": MKT["demand_unit"], "area_unit": MKT["area_unit"],
              "inventory": facility["inventory"],
              "ratchet_pct": 0.0 if MKT["india_features"] else ratchet_pct,
              "min_bill_kw": 0.0 if MKT["india_features"] else min_bill_kw,
              "pf_required": 0.0 if MKT["india_features"] else pf_required}
    params.update(walk)
    params.update(_home_params())
    res = analyze(df, params)
    u = res["usage"]
    if u.empty:
        st.error("No rows have usage. Add kWh or kVAh to at least one month in the first tab.")
        return
    res = extend(res, df, params)
    res = add_recommendations(res, df, params)
    res["_df"] = df
    res["_manufacturing"] = MK.is_factory(site_type)
    params = {**params, **{k: res["params"][k] for k in ("energy_rate", "demand_rate", "min_pct", "rebate_rate")}}
    for w in res["warnings"]:
        st.warning(w)
    for a_ in res["autofill"]:
        st.caption("Filled from the bill: " + a_)
    for h_ in res.get("hints", []):
        st.info(h_)

    auditor_ui.render(res, params, walk, gemini_client, GEMINI_MODEL)

    t, unit = res["totals"], res["unit"]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Spend ({res['coverage']['n_priced']} bills)", f"{t['spend']:,.0f}")
    c2.metric(f"Total {unit} (those bills)", f"{t['units']:,.0f}")
    c3.metric(f"Avg cost per {unit}", rt(t["rate"]))

    st.subheader(f"Monthly usage ({unit})")
    st.bar_chart(u.set_index("month")["units"])
    if res["price_ok"]:
        st.subheader(f"Cost per {unit}")
        st.line_chart(u.set_index("month")["rate"])
    if res["breakdown"] is not None and len(res["breakdown"]):
        st.subheader("Where the money goes")
        bchart = res["breakdown"].copy()
        bchart["item"] = bchart["item"].map(LABEL)
        st.bar_chart(bchart.set_index("item")["amount"])
    if u["lf_bill"].notna().any():
        st.subheader("Load factor (%), bill definition")
        st.line_chart(u.set_index("month")["lf_bill"])
    if u["expected_kwh"].notna().any():
        st.subheader(f"Actual vs weather-expected {unit}")
        st.line_chart(u.set_index("month")[["units", "expected_kwh"]])

    st.subheader("Findings")
    for tag, text in res["findings"]:
        mark = "✅ Confirmed" if tag == OK else "⚠️ Verify"
        st.write(f"**{mark}:** {text}")

    st.divider()
    cur_label = re.sub(r"\d", "", currency).strip() or MKT["currency"]
    res["extra_sections"] = []
    if not MKT["india_features"]:
        st.subheader("Utility-rate and building tools")
        render_us_tools(res, cur_label, ITEMS, MKT["name"], MKT["area_unit"])
        st.divider()
    st.subheader(MKT["suite_title"])
    render_suite(res)
    st.session_state["audit_res"] = res          # the assistant tab reads this

    st.divider()
    st.subheader("Final report")
    st.caption("Disclaimer: " + MK.disclaimer(MKT["name"]))
    costs, rebates = {}, {}
    if res["actions"]:
        with st.expander("Estimated cost of each action (optional, gives payback in the report)"):
            for a in res["actions"]:
                costs[a["title"]] = st.number_input(a["title"], min_value=0.0, value=float(a.get("cost") or 0),
                                                    key="cost_" + a["title"])
                rebates[a["title"]] = st.number_input(f"Rebate or incentive for: {a['title']} (only if confirmed in writing)",
                                                      min_value=0.0, value=0.0, key="reb_" + a["title"])
    if st.button("Generate final report (PDF)", type="primary"):
        if not client_name.strip() or not prepared_by.strip():
            st.error("Fill in Client name and Prepared by under 'Final report details'.")
        else:
            ctx = {"client": client_name.strip(), "site": site.strip(),
                   "prepared_by": prepared_by.strip(),
                   "currency": re.sub(r"\d", "", currency).strip() or MKT["currency"],
                   "tariff_notes": tariff_notes.strip(), "costs": costs, "rebates": rebates,
                   "company": company.strip(), "contact": contact.strip(),
                   "logo": logo_file.getvalue() if logo_file is not None else None,
                   "proj_on": bool(proj_on and HAVE_PROJ), "proj_months": int(proj_months),
                   "proj_change": float(proj_change), "facility": facility}
            summary = build_summary(res, ctx)
            if polish:
                client = gemini_client()
                if client:
                    try:
                        ai_spend()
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
            try:
                ai_spend()
                with st.spinner("Writing report..."):
                    r = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
                st.write(r.text)
            except Exception as e:
                st.error("Gemini quota used up. Try again later." if is_quota_error(e) else f"AI notes failed: {e}")


def render_chat():
    """Chat tab. Code does every calculation (chat_assistant tools); Gemini only picks tools and explains."""
    try:
        from chat_assistant import make_tools, get_system_prompt
    except Exception as e:
        st.error(f"The assistant could not load: {e}")
        return
    st.caption("Ask about your bills, savings, alerts, carbon figures or the rules that apply in your market. Every number comes from the "
               "audit; open the Audit tab once so it has your bills.")
    log = st.session_state.setdefault("chat_log", [])
    for role, text in log:
        st.chat_message("user" if role == "user" else "assistant").write(text)
    q = st.chat_input("Ask a question")
    if not q:
        return
    st.chat_message("user").write(q)
    client = gemini_client()
    if client is None:
        return
    hist = [types.Content(role=("user" if r == "user" else "model"), parts=[types.Part(text=t)])
            for r, t in log[-12:]]
    try:
        ai_spend()
        chat = client.chats.create(
            model=GEMINI_MODEL, history=hist,
            config=types.GenerateContentConfig(system_instruction=get_system_prompt(MKT["name"]), temperature=0.2,
                                               tools=make_tools(lambda: st.session_state.get("audit_res"), MKT["name"])))
        with st.spinner("Checking your audit..."):
            answer = chat.send_message(q).text or "I could not produce an answer. Please rephrase the question."
    except AICapReached as e:
        st.error(str(e))
        return
    except Exception as e:
        st.error("The AI quota is used up. Try again later." if is_quota_error(e) else f"The assistant failed: {e}")
        return
    log += [("user", q), ("assistant", answer)]
    st.chat_message("assistant").write(answer)


tab1, tab2, tab3 = st.tabs(["1. Read bills", "2. Audit", "3. Ask the assistant"])

with tab1:
    st.caption(("Upload bill PDFs or photos. MSEDCL PDFs are read directly with no AI call; anything else "
                "falls back to Gemini. " if MKT["has_msedcl"] else
                "Upload bill PDFs or photos; they are read with AI using the rules for the selected market "
                "(change the market in the sidebar). ")
               + "You can also upload a CSV you already have. If a month appears twice, the rows are merged.")
    files = st.file_uploader("Bill photos or PDFs", type=["jpg", "jpeg", "png", "pdf"],
                             accept_multiple_files=True)
    add_history = st.checkbox(("Also add the 12-month charts from the latest bill. MSEDCL PDFs are read from the PDF "
                               "text with no AI call (kVAh only; check each value against the chart, the text layer "
                               "can misread a digit). Other bills use 1 AI call; demand is approximate."
                               if MKT["has_msedcl"] else
                               "Also add the usage history printed on the latest bill (1 AI call). Check each value "
                               "against the bill; demand is only filled where the bill prints it."), value=False)

    if files and st.button("Read bills"):
        responses, blobs, notes_all, client, quota_hit = [], {}, [], None, False
        with st.spinner("Reading bills..."):
            for f in files:
                data = f.getvalue()
                blobs[f.name] = data
                row = None
                if f.name.lower().endswith(".pdf") and MKT["has_msedcl"]:
                    r = parse_msedcl_pdf(data)
                    if r["ok"]:
                        row = to_app_row(r)
                        notes_all += [(f.name, n) for n in r["notes"]]
                    elif r["problems"] and not r["problems"][0].startswith("Not an MSEDCL"):
                        notes_all.append((f.name, "Parser could not reconcile this bill (" +
                                          "; ".join(r["problems"]) + "), so it goes to the AI reader."))
                if row is not None:
                    responses.append((f.name, {"current": row, "history": r.get("history") or [],
                                               "history_from_parser": True}))
                    continue
                if quota_hit:
                    st.error(f"Skipped {f.name}: the Gemini quota is used up.")
                    continue
                client = client or gemini_client()
                if client is None:
                    continue
                try:
                    responses.append((f.name, read_bill(client, f.name, data, MKT["name"])))
                except Exception as e:
                    if is_quota_error(e):
                        quota_hit = True
                        st.error(f"Gemini quota used up while reading {f.name}. Bills already read are kept; "
                                 "try again after the delay shown in the error, or switch the model/enable billing.")
                    else:
                        st.error(f"Could not read {f.name}: {e}")
            if add_history and responses and not quota_hit:
                def mkey(item):
                    return str(item[1].get("current", {}).get("month") or "")
                latest = max(responses, key=mkey)
                if latest[1].get("history"):
                    pass            # already read from the PDF text; no AI call needed
                else:
                    client = client or gemini_client()
                if latest[1].get("history"):
                    pass
                elif client and latest[0] in blobs:
                    try:
                        hist = read_history(client, latest[0], blobs[latest[0]], MKT["name"]).get("history") or []
                        latest[1]["history"] = hist
                    except Exception as e:
                        st.error("History charts skipped: Gemini quota used up." if is_quota_error(e)
                                 else f"History charts could not be read: {e}")
        rows = rows_from_responses(responses, add_history, MKT["demand_unit"])
        if rows:
            st.session_state["base"] = pd.DataFrame(rows).reindex(columns=READER_COLS)
            st.session_state["notes"] = notes_all
            st.session_state["gen"] += 1

    if st.session_state.get("notes"):
        with st.expander("Checks and repairs made while reading the bills"):
            for fname, n in st.session_state["notes"]:
                st.write(f"**{fname}:** {n}")

    _tc, _te = MK.csv_template(MKT["name"])
    st.download_button("Download a blank CSV template for this market", pd.DataFrame([_te], columns=_tc).to_csv(index=False),
                       "bills_template.csv", "text/csv")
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
        st.caption("Double-click a cell to fix it. You can add or delete rows.")
        edited = st.data_editor(base, num_rows="dynamic", key=f"editor{st.session_state['gen']}")
        st.session_state["edited_bills"] = edited
        try:
            audit_df = to_audit(edited)
            st.session_state["audit_df"] = audit_df
            if "demand_unit" in audit_df.columns:
                units = audit_df["demand_unit"].dropna().unique().tolist()
                if units:
                    st.info("Demand unit on the bills: " + ", ".join(map(str, units)))
            st.success(f"{len(audit_df)} month(s) ready. Open the Audit tab.")
            if audit_df["units"].notna().sum() < 12:
                st.info(f"Only {int(audit_df['units'].notna().sum())} month(s) of usage were read, so yearly savings are "
                        "scaled up from them and can be off by 10% or more. Tick the 12-month charts option above and "
                        "read the bills again for a full year.")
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

with tab3:
    render_chat()

with save_slot:
    st.download_button("Download my entries", pack_entries(st.session_state),
                       f"my_entries_{date.today():%Y%m%d}.json", "application/json")
