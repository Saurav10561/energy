"""
us_knowledge.py - United-States-only billing knowledge for the Energy Audit app.

Everything here is specific to how US commercial and industrial electricity is sold and billed. The physics and
arithmetic that hold in any market (power factor, demand windows, billed-demand ratchet maths, load factor, blended
and marginal cost, bill recreation, calendarisation) live in energy_core.py and are only CALLED from here.

Sources
  * US DOE / Oak Ridge National Laboratory, "Understanding Your Utility Bills: Electricity" (ORNL/SPR-2021/1839) and
    the DOE Better Plants webinar slides of the same name (14 Oct 2021).
  * The Duquesne Light (Pennsylvania) summary bill used as the multi-meter sample.
The guide's rates and worked examples are ILLUSTRATIONS. No tariff number here is a default for any customer: where a
value is utility-specific (minimum power factor, ratchet %, tax exemption) the preparer enters it from the rate schedule.

Contents
  rider and line classification   classify_line, normalize_bill_lines, RIDERS
  demand                          detect_ratchet, ratchet_penalty_table, ratchet_after_cut, fourcp_demand,
                                  excess_billed_demand
  power factor                    pf_table, capacitor_kvar, PF_NOTES
  money                           sales_tax_exemption, marginal_energy_year, savings_value, consolidation_saving
  sample-bill arithmetic          pfm_billed_kw, demand_over_threshold, percent_rider, reconcile_sum
  structures                      compare_structures, GUIDE_EXAMPLE
  app hooks                       us_actions (recommendations), US_READER_RULES (bill-reading prompt), US_KB (chat),
                                  US_CHECKLIST (programme checklist)
"""
import re

import numpy as np
import pandas as pd

import energy_core as EC

KB_AS_OF = "December 2026"
GUIDE_YEAR = 2021          # the guide predates later rate changes; rule statements below say to confirm them


def _f(v, default=np.nan):
    return EC._f(v, default)


# =========================================================================================================
# 1. Rider and line-item classification
# =========================================================================================================
# Each rule: (regex on the lower-case label, app column, basis, plain-language meaning). First match wins, so the more
# specific rules come first. `basis` says what the charge is multiplied by, which is what decides whether saving a kWh
# or a kW removes it: 'kW' lines fall with demand, 'kWh' lines fall with energy, 'fixed' lines do neither.
_RULES = [
    (r"late (payment )?(fee|charge)|insufficient funds|returned (check|payment)", "tcs", "fee",
     "A fee for a late or failed payment. Avoidable by paying on time; a late fee of 5% is an annualised rate of about 80%."),
    (r"power factor|\bpf\b|reactive", "pf_adjustment", "kW",
     "Power-factor penalty. It is rarely printed as its own line, so it may hide inside demand charges."),
    (r"sales tax", "tax_on_sale", "tax",
     "State or local sales tax. Some states exempt manufacturers when at least half of a meter's energy goes to production."),
    (r"franchise|gross receipts|utility tax|local tax|state tax|municipal|city tax", "duty_tax", "tax",
     "Franchise fee or utility tax passed through on the bill."),
    (r"\bstas\b|tax adjustment", "tcs", "adjustment", "A small tax adjustment (a credit on the sample bill)."),
    (r"\bdsic\b|system improvement", "grid_support_charge", "percent",
     "A percentage surcharge on base distribution lines for infrastructure replacement."),
    (r"fuel|purchased[- ]power|power cost adjust", "fuel_adjustment", "kWh",
     "Fuel cost recovery: changes with the utility's fuel cost, so it can move month to month."),
    (r"demand|transmission|nuclear decom|distribution cost recovery|\bdcrf\b|\bdsc\b|capital structure|\bcsr\b|"
     r"rate case|\brce\b|tax refund|\btrf\b|\btcrf\b|\bndc\b", "demand_charge", "kW",
     "Billed per kW (or kVA) of BILLED demand, so it falls only when billed demand falls."),
    (r"energy efficiency|\beecrf\b|\beea\b|\bee\b|efficiency", "grid_support_charge", "kWh",
     "Energy-efficiency cost-recovery rider, billed per kWh."),
    (r"renewable|public purpose|system benefit|\bredf\b|rider|surcharge", "grid_support_charge", "kWh",
     "A rider that modifies the rate for a stated purpose."),
    (r"energy distribution|delivery|distribution", "wheeling_charge", "kWh",
     "Delivery (poles and wires) charge billed per kWh."),
    (r"energy charge|generation|supply|commodity|\brep\b|energy cost", "energy_charge", "kWh",
     "Energy (supply or generation) charge billed per kWh, often in blocks or time-of-use periods."),
    (r"customer|service charge|metering|meter|basic|facilities|fixed|base charge", "fixed_charge", "fixed",
     "Fixed monthly charge per meter or account; it falls only by having fewer meters or the right rate class."),
]
_REFUND = re.compile(r"refund|credit|rebate|discount")

# Rider names the guide lists, for the report and the assistant
RIDERS = [
    ("Transmission Cost Recovery Factor (TCRF)", "kW"), ("Renewable Energy Development Fund", "kWh"),
    ("Nuclear Decommissioning Charge (NDC)", "kW"), ("Energy Efficiency Cost Recovery Factor (EECRF)", "kWh"),
    ("Fuel Cost Recovery Factor", "kWh"), ("Distribution Cost Recovery Factor (DCRF)", "kW"),
    ("Distribution System Charge (DSC)", "kW"), ("Rate Case Expense Surcharge (RCE)", "kW"),
    ("Capital Structure Refund (CSR), a refund", "kW"), ("Tax Refund Factor (TRF), a refund", "kW"),
    ("Competitive Meter Credit (CMC), a credit", "fixed"),
]


def classify_line(label):
    """What a bill line is. Returns {'column', 'basis', 'refund', 'meaning'}; column is None when nothing matches
    (the preparer should assign it). 'refund' is a hint that the amount is normally a credit (negative)."""
    t = str(label or "").lower()
    for rx, col, basis, meaning in _RULES:
        if re.search(rx, t):
            return {"column": col, "basis": basis, "refund": bool(_REFUND.search(t)), "meaning": meaning}
    return {"column": None, "basis": "unknown", "refund": bool(_REFUND.search(t)),
            "meaning": "Not recognised: assign it to a column by hand."}


def normalize_bill_lines(lines):
    """[(label, amount)] -> ({app column: total}, [unrecognised labels]). Amounts are taken as printed, so credits and
    refunds must already be negative."""
    out, unknown = {}, []
    for label, amount in lines:
        c = classify_line(label)["column"]
        if c is None:
            unknown.append(label)
            continue
        out[c] = out.get(c, 0.0) + _f(amount, 0.0)
    return out, unknown


# =========================================================================================================
# 2. Demand: ratchets, coincident peak, minimum demand
# =========================================================================================================
RATCHET_RANGE = (70, 80)     # the guide: "usually 70%-80% of the peak demand from the past 11 months"
CP_MONTHS = "June to September"
CP_WINDOW = "weekday afternoons, generally between 1 p.m. and 5 p.m."


def detect_ratchet(recorded, billed, adjusted=None, tol=0.005):
    """Spot a ratchet or minimum-demand clause from the bills. The guide's test: a billed demand that is the SAME on
    several bills while the recorded demand is lower. Returns {'found', 'kind', 'floor', 'months' (indices),
    'implied_pct'}. kind is 'ratchet' for a run that ends, 'minimum or contract demand' when billed demand never moves
    in 6 or more months. implied_pct is the floor as a % of the highest earlier (PF-adjusted) demand in the data, or
    None when the peak that set it lies before the first bill (then ask for the earlier bills)."""
    rec = np.array([_f(x, 0.0) for x in recorded], dtype=float)
    bil = np.array([_f(x, np.nan) for x in billed], dtype=float)
    adj = rec if adjusted is None else np.array([_f(x, 0.0) for x in adjusted], dtype=float)
    best = None
    i = 0
    while i < len(bil):
        if not np.isfinite(bil[i]) or bil[i] <= max(rec[i], adj[i]) * 1.01:
            i += 1
            continue
        j = i
        while j + 1 < len(bil) and np.isfinite(bil[j + 1]) and abs(bil[j + 1] - bil[i]) <= tol * bil[i] \
                and bil[j + 1] > max(rec[j + 1], adj[j + 1]) * 1.01:
            j += 1
        if j > i and (best is None or (j - i) > (best[1] - best[0])):
            best = (i, j)
        i = j + 1
    if best is None:
        return {"found": False, "kind": "", "floor": None, "months": [], "implied_pct": None}
    a, b = best
    floor = float(bil[a])
    prior = adj[:a]
    implied = float(floor / prior.max() * 100) if len(prior) and prior.max() > 0 else None
    n = len(bil)
    kind = "minimum or contract demand" if (b - a + 1) >= 6 and (b - a + 1) >= 0.8 * n else "ratchet"
    return {"found": True, "kind": kind, "floor": floor, "months": list(range(a, b + 1)), "implied_pct": implied}


def ratchet_penalty_table(recorded, pf, pf_required, ratchet_pct, rate, history_before=(), min_demand=0.0, months=None):
    """What the ratchet (or minimum) added to each bill: the kW billed above the PF-adjusted demand, at the demand rate.
    The ratchet floor runs on PF-adjusted demand (the guide's worked example), so a power-factor penalty lifts it too."""
    s = EC.billed_demand_series(recorded, pf, pf_required, ratchet_pct, min_demand, history_before=history_before)
    s["extra_kw"] = (s["billed"] - s["adjusted"]).clip(lower=0)
    s["extra_cost"] = s["extra_kw"] * _f(rate, 0.0)
    if months is not None:
        s.insert(0, "month", list(months))
    return s


def ratchet_after_cut(actual_peak_kw, pf, pf_required, ratchet_pct, cut_pct):
    """New ratchet floor after trimming a demand spike by cut_pct. Guide: (575 kW x 95%) x 0.95/0.84 x 0.8 = 494 kW."""
    cut = actual_peak_kw * (1 - _f(cut_pct, 0.0) / 100.0)
    return EC.pf_adjusted_demand(cut, pf, pf_required) * ratchet_pct / 100.0


def fourcp_demand(readings):
    """Four-coincident-peak demand: the plant's demand in the 15-minute window of the grid's peak in each of the four
    peak months (usually June to September), averaged and used for the next calendar year. Guide example: 379, 427, 393
    and 401 kW give 400 kW. The grid's peak hour is not known ahead, so utilities may offer 4CP warning programmes."""
    v = [_f(x) for x in readings]
    v = [x for x in v if np.isfinite(x)]
    if len(v) != 4:
        raise ValueError("4CP needs exactly four monthly readings.")
    return float(sum(v) / 4.0)


def excess_billed_demand(recorded, billed, rate):
    """Cost of kW billed above the PF-unadjusted recorded demand: months, kW and money. Use it to price a minimum-demand
    clause (the guide's Example 5: a 4,000 kW minimum on a 1,200 kW plant)."""
    rec = np.array([_f(x, 0.0) for x in recorded], dtype=float)
    bil = np.array([_f(x, 0.0) for x in billed], dtype=float)
    extra = np.clip(bil - rec, 0, None)
    extra = np.where(extra > 0.5, extra, 0.0)          # bills print rounded kW; ignore sub-half-kW noise
    return {"extra_kw": extra, "total_cost": float(extra.sum() * _f(rate, 0.0)), "months": int((extra > 0).sum())}


# =========================================================================================================
# 3. Power factor
# =========================================================================================================
PF_NOTES = [
    "How a power-factor penalty is billed depends on the demand basis. Billed on real power (kW) with a minimum power "
    "factor, you are penalised only when the power factor falls below that minimum. Billed on apparent power (kVA), "
    "any power factor below 1.0 is already costing you, even if the bill prints no penalty line.",
    "Correct to the utility's minimum, not above it. Too much capacitance makes current lead voltage, which lowers the "
    "power factor again and can disturb the grid. Static capacitors fix the baseload; dynamic (switched) capacitors "
    "follow the changing load and cost more, so size the static part first.",
    "A power-factor penalty also lifts the ratchet floor for the next 11 months, so it keeps costing money after it is fixed.",
    "Nearly all plants run below unity because of large motors; motor windings act as inductors.",
]


def pf_table(recorded, pf, pf_required, rate, months=None):
    """Month by month PF adjustment on a kW-billed demand charge (guide Equations 6 and 7):
    adjusted = recorded x PFreq / PF (only below the threshold); penalty = rate x (adjusted - recorded).
    Ignores the ratchet, which makes it a conservative estimate (the guide does the same)."""
    rows = []
    for i, (r, p_) in enumerate(zip(recorded, pf)):
        r = _f(r, 0.0)
        ad = EC.pf_adjusted_demand(r, p_, pf_required)
        rows.append({"recorded_kw": r, "pf": _f(p_), "adjusted_kw": ad, "extra_kw": ad - r,
                     "penalty": _f(rate, 0.0) * (ad - r)})
    t = pd.DataFrame(rows)
    if months is not None:
        t.insert(0, "month", list(months))
    return t


def capacitor_kvar(real_kw, pf_now, pf_target):
    """Indicative capacitor size. Confirm with a power analyser before buying."""
    return EC.kvar_to_correct(real_kw, pf_now, pf_target)


# =========================================================================================================
# 4. Money: sales tax, marginal cost, meters
# =========================================================================================================
def sales_tax_exemption(tax_by_month, refund_months=24, production_share=None):
    """Value of a manufacturer's state sales-tax exemption on electricity. Several states exempt a meter when at least
    half of its energy goes to production (manufacturing, processing, refining; not purchasing, maintenance, testing or
    storage). A third-party 'predominant use study' is normally needed, and some states refund up to 24 months of past
    tax. Guide example: Texas, 2020 sales tax of 9,418.45 a year, more than 18,000 recoverable over two years.
    Whether a state offers it, the share and the refund window are state rules: confirm with the utility and the state.
    Returns {'annual', 'refund_up_to', 'eligible'} (eligible is 'unknown' until the production share is entered)."""
    t = [_f(x, 0.0) for x in tax_by_month if np.isfinite(_f(x))]
    t = [x for x in t if x > 0]
    if not t:
        return {"annual": 0.0, "refund_up_to": 0.0, "eligible": "no sales tax on the bills"}
    annual = float(sum(t) / len(t) * 12)
    elig = "unknown" if production_share is None else (
        "meets the usual 50% test" if _f(production_share) >= 0.5 else "below the usual 50% test")
    return {"annual": annual, "refund_up_to": annual * min(max(refund_months, 0), 24) / 12.0, "eligible": elig,
            "months_used": len(t)}


def marginal_energy_year(rate_by_case, months_by_case, riders_per_kwh=0.0):
    """Year-round marginal energy cost for a block rate: the rate of the block the LAST kWh falls in, weighted by how
    many months each block applies, plus per-kWh riders. Guide Example 4: 4 months at block 1 (0.0625) and 8 at block 2
    (0.0482) plus 0.0004 gives about 0.0534 per kWh (the guide prints 0.0530 after rounding the weights to 0.33/0.67)."""
    m = [float(x) for x in months_by_case]
    tot = sum(m)
    if tot <= 0:
        return None
    return sum(r * w for r, w in zip(rate_by_case, m)) / tot + _f(riders_per_kwh, 0.0)


def savings_value(kwh_saved, kw_saved, c_marginal, d_marginal, months=12):
    """Value of a project at MARGINAL cost: kWh saved x marginal energy rate + kW saved x marginal demand rate x months.
    Blended cost (total bill / kWh) lumps fixed and demand charges into a per-kWh figure, so it cannot value a demand
    saving; use it only as a quick screen for kWh-only projects."""
    return _f(kwh_saved, 0.0) * _f(c_marginal, 0.0) + _f(kw_saved, 0.0) * _f(d_marginal, 0.0) * months


def consolidation_saving(fixed_per_meter, n_meters):
    """Fixed fees avoided by combining meters: (n - 1) x the per-meter fixed charges. Consolidation may also qualify a
    site for a different rate class, which can help or hurt, so price both before asking the utility."""
    return max(int(n_meters) - 1, 0) * _f(fixed_per_meter, 0.0) * 12


# =========================================================================================================
# 5. Arithmetic seen on the Duquesne Light sample bill (Pennsylvania, multi-meter, split supply)
# =========================================================================================================
def pfm_billed_kw(recorded_kw, pfm):
    """Some utilities (the sample bill) print a power-factor multiplier (PFM) and bill 'Adjusted kW' = recorded kW x PFM.
    Sample: 76.08 kW x 1.0918 = 83.06 kW. The utility's own PFM table is not on the bill; do not recompute the PFM."""
    return _f(recorded_kw, 0.0) * _f(pfm, 1.0)


def demand_over_threshold(adjusted_kw, free_kw):
    """On the sample bill the demand-distribution charge applies to adjusted kW minus 5 kW (83.0641 -> 78.0641 kW and
    8.7640 -> 3.7640 kW). Utility-specific: read the threshold from the rate schedule, do not assume 5."""
    return max(_f(adjusted_kw, 0.0) - _f(free_kw, 0.0), 0.0)


def percent_rider(base_amounts, pct):
    """A percentage surcharge on a set of lines. The sample bill's 3.84% DSIC applies to the customer, demand-distribution,
    energy-distribution, energy-efficiency and smart-meter lines (not to the tax adjustment). Which lines a percentage
    rider covers is written in the tariff."""
    return sum(_f(x, 0.0) for x in base_amounts) * _f(pct, 0.0) / 100.0


def reconcile_sum(parts, stated_total, tol=0.011):
    """(ok, difference). Use it to check that the line items add to a printed subtotal, as the sample bill's summary does:
    DLC charges 826.86 + supply charges 959.18 = amount due 1,786.04."""
    s = sum(_f(x, 0.0) for x in parts)
    return abs(s - _f(stated_total, 0.0)) <= tol, s - _f(stated_total, 0.0)


# =========================================================================================================
# 6. Rate structures
# =========================================================================================================
def compare_structures(structures, kwh, actual_kw, pf=None, history_adjusted=()):
    """Cost of the SAME month of use under several rate structures (energy_core.bill_cost format), cheapest first.
    Guide Example 5: leaving an old production floor on a Large General Service rate (4,000 kW minimum) instead of
    General Service costs about 39,800 in a month at 1,200 kW and 480,000 kWh."""
    rows = []
    for name, s in structures.items():
        r = EC.bill_cost(s, kwh, actual_kw, pf, history_adjusted)
        rows.append({"rate": name, "total": r["total"], "billed_demand": r["billed_demand"],
                     "binding": r["binding"], "marginal_kwh": r["marginal_kwh"], "marginal_kw": r["marginal_kw"]})
    t = pd.DataFrame(rows).sort_values("total").reset_index(drop=True)
    if len(t):
        t["vs_cheapest"] = t["total"] - t["total"].iloc[0]
    return t


# The guide's worked example (Fine Factories Incorporated, Dallas, Texas, March 2020). An ILLUSTRATION, not a tariff.
GUIDE_EXAMPLE = {
    "title": "DOE/ORNL guide example: Fine Factories, Texas, March 2020 (illustration only)",
    "structure": {
        "fixed": [{"name": "Customer charge", "amount": 9.25}, {"name": "Metering fee", "amount": 30.82},
                  {"name": "Competitive meter credit", "amount": -1.72}],
        "blocks": [],
        "per_kwh": [{"name": "Retail energy", "rate": 0.063}, {"name": "EECRF", "rate": 0.000348}],
        "per_kw": [{"name": "Capital structure refund", "rate": -0.103036},
                   {"name": "Distribution cost recovery", "rate": 0.266647},
                   {"name": "Distribution system charge", "rate": 4.49733},
                   {"name": "Nuclear decommissioning", "rate": 0.053},
                   {"name": "Rate case expense", "rate": 0.011057},
                   {"name": "Tax refund factor", "rate": -1.692637},
                   {"name": "Transmission cost recovery", "rate": 3.859794}],
        "pf_basis": "kW", "pf_required": 0.95, "ratchet_pct": 80, "min_demand": 0, "tax_pct": 7.0},
    "kwh": 99633, "actual_kw": 451, "pf": 0.84, "history_adjusted": [300] * 8 + [650] + [300] * 3,
    "printed_total": 10629.19,
}


# =========================================================================================================
# 7. Hook for recommendations.py (US branch)
# =========================================================================================================
def _pf_val(x):
    x = _f(x)
    return x / 100.0 if np.isfinite(x) and x > 1.5 else x


def infer_billing_rules(df):
    """What the bills say about the rate schedule when the preparer has not entered it.

    * pf_required: the minimum power factor, when billed demand = recorded x PFreq / PF in at least 3 months
      (energy_core.infer_pf_required).
    * ratchet_pct: the ratchet share, when billed demand is held flat above the power-factor-adjusted demand and
      equals a steady share (snapped to the nearest 5%) of an earlier adjusted peak in the data.
    Everything returned is an inference from the bills and is flagged as such by the callers."""
    out = {"pf_required": 0.0, "pf_months": 0, "ratchet_pct": 0.0, "ratchet_floor": None, "ratchet_months": []}
    need = {"max_demand_kva", "billed_demand", "power_factor", "month"}
    if df is None or not need <= set(df.columns):
        return out
    z = df.sort_values("month")
    z = z[z["max_demand_kva"].notna() & z["billed_demand"].notna()]
    if len(z) < 3:
        return out
    inf = EC.infer_pf_required(z["max_demand_kva"], z["billed_demand"], z["power_factor"])
    if inf:
        out["pf_required"], out["pf_months"] = float(inf["req"]), int(inf["n"])
    req = out["pf_required"]
    adj = [EC.pf_adjusted_demand(r, _pf_val(q), req) if req > 0 else r
           for r, q in zip(z["max_demand_kva"], z["power_factor"])]
    det = detect_ratchet(z["max_demand_kva"], z["billed_demand"], adj)
    if det["found"] and det["kind"] == "ratchet" and det["implied_pct"]:
        pct = float(det["implied_pct"])
        snap = round(pct / 5) * 5
        out["ratchet_pct"] = float(snap if abs(pct - snap) <= 1.5 else round(pct))
        out["ratchet_floor"] = float(det["floor"])
        out["ratchet_months"] = [z["month"].iloc[i] for i in det["months"]]
    return out


def us_actions(res, df, p, add):
    """Adds US recommendations built from the guide. `add` is recommendations.add_recommendations' helper:
    add(title, why, effort, kind, lo, hi, note, cost, detail, caution, tag='CHECK', basis='bill').
    Needs, from the preparer's tariff inputs: p['demand_rate'] (or read from the bill) and, for power factor, p['pf_required']
    (the utility's minimum power factor; 0 or blank = not entered). Nothing is guessed."""
    d = df.sort_values("month").reset_index(drop=True)
    hints = res.setdefault("hints", [])
    asm = res.setdefault("assumptions", [])
    A = res["actions"]
    rate = float(p.get("demand_rate") or 0)
    req = float(p.get("pf_required") or 0)
    inf = infer_billing_rules(d)
    req_inferred = bool(p.get("_pf_inferred")) and req > 0       # already filled in from the bills by the caller
    if req <= 0 and inf["pf_required"] > 0:
        req, req_inferred = inf["pf_required"], True
    if req_inferred:
        res["kpi"]["pf_required_inferred"] = req
    src_txt = (f"inferred from the bills: billed demand equals recorded demand x {req:.2f} / power factor in "
               f"{inf['pf_months']} month(s); confirm it in the rate schedule" if req_inferred else
               f"minimum power factor {req:.2f} entered by the preparer")
    dunit = str(p.get("demand_unit") or "kW")
    have_d = "max_demand_kva" in d.columns and d["max_demand_kva"].notna().any()

    # ---- power factor ------------------------------------------------------------------------------------
    pfd = d[d["max_demand_kva"].notna() & d["power_factor"].notna()].copy() if have_d else d.iloc[0:0]
    if len(pfd):
        pfd["pf"] = pfd["power_factor"].map(_pf_val)
        pfd = pfd[(pfd["pf"] > 0) & (pfd["pf"] <= 1)]
    if len(pfd):
        low = float(pfd["pf"].min())
        if rate > 0 and dunit == "kW" and req > 0:
            t = pf_table(pfd["max_demand_kva"], pfd["pf"], req, rate, pfd["month"])
            pen = float(t["penalty"].sum())
            # when the bills print a power factor adjustment line, that billed amount is the penalty; the figure
            # rebuilt from recorded demand is only used when no such line exists
            pen_bill, n_bill = 0.0, 0
            if "pf_adjustment" in d.columns:
                _pa = d["pf_adjustment"].dropna()
                pen_bill, n_bill = float(_pa.clip(lower=0).sum()), int(len(_pa))
            from_bill = pen_bill > 0.5 and n_bill > 0
            if from_bill:
                pen = pen_bill
            if pen > 0.5:
                annual = (pen / n_bill if from_bill else pen / len(t)) * 12
                full = annual
                rp = float(p.get("ratchet_pct") or 0) or inf["ratchet_pct"]
                if rp > 0:       # the adjusted peak also sets the ratchet floor, so fixing PF lowers later bills too
                    base_s = EC.billed_demand_series(pfd["max_demand_kva"], pfd["pf"], req, rp)
                    fix_s = EC.billed_demand_series(pfd["max_demand_kva"], [max(q, req) for q in pfd["pf"]], req, rp)
                    full = max(annual, float((base_s["billed"] - fix_s["billed"]).clip(lower=0).sum()) * rate / len(t) * 12)
                w = max((r_ for _, r_ in pfd.iterrows() if r_["pf"] < req),
                        key=lambda r_: capacitor_kvar(float(r_["max_demand_kva"]), float(r_["pf"]), req),
                        default=pfd.loc[pfd["pf"].idxmin()])
                kvar = capacitor_kvar(float(w["max_demand_kva"]), float(w["pf"]), req)
                A[:] = [a for a in A if not a["title"].startswith("Raise the power factor")]
                res["kpi"]["kvar"], res["kpi"]["pf_pen"] = float(kvar), pen
                if from_bill:
                    res["kpi"]["pf_bill"] = pen_bill
                add("Correct power factor to the utility's minimum (capacitor bank)",
                    f"Power factor was below {req:.2f} in {int((t['penalty'] > 0).sum())} of {len(t)} month(s), lowest "
                    f"{low:.2f}. Billed demand was lifted by up to {float(t['extra_kw'].max()):.0f} kW, which "
                    + (f"the bills charge as a separate power factor adjustment of {pen:,.0f} in the {n_bill} month(s) read."
                       if from_bill else f"cost about {pen:,.0f} in the {len(t)} month(s) read.")
                    + f" About {kvar:.0f} kVAr of capacitors would reach {req:.2f} at the worst month."
                    + ("" if from_bill else " The penalty is not printed as a separate line on the bill; it sits inside the demand charge.")
                    + (f" Because the adjusted peak also sets the ratchet floor, the full effect on the year's bills is about "
                       f"{full:,.0f}." if full > annual + 1 else ""),
                    "Medium", "annual", annual, full,
                    f"if the same penalty continues; {src_txt}",
                    None,
                    f"Adjusted demand = recorded kW x {req:.2f} / power factor when the power factor is below {req:.2f} "
                    f"({src_txt}). "
                    + (f"Adjustment cost = the power factor adjustment printed on the bills ({pen:,.0f} over {n_bill} month(s)) "
                       f"scaled to 12 = {annual:,.0f}."
                       if from_bill else
                       f"Adjustment cost = demand rate ({rate:g}) x (adjusted - recorded) summed over {len(t)} "
                       f"month(s) and scaled to 12 = {annual:,.0f}.")
                    + (f" The higher figure re-bills the same months with the power factor at {req:.2f} and the "
                       f"{rp:.0f}% ratchet, which no longer carries the inflated peak forward." if full > annual + 1 else ""),
                    "Confirm the sizing with a power analyser and decide static versus switched capacitors; do not "
                    "over-correct.", basis="bill")
                asm.append(f"Power factor: the minimum power factor of {req:.2f} was "
                           + ("inferred from the bills (billed demand matches recorded x required / actual power factor); "
                              if req_inferred else "entered by the preparer; ")
                           + "demand is billed on kW. Confirm it in the rate schedule.")
        elif dunit == "kVA" and rate > 0:
            pen = 0.0
            for _, r in pfd.iterrows():
                bd = _f(r.get("billed_demand"))
                bd = bd if bd > 0 else float(r["max_demand_kva"])
                pen += EC.pf_penalty_kva_billed(bd, r["pf"], rate)
            if pen > 0.5:
                annual = pen / len(pfd) * 12
                A[:] = [a for a in A if not a["title"].startswith("Raise the power factor")]
                add("Raise the power factor (demand is billed in kVA)",
                    f"Demand is billed in kVA, so any power factor below 1.0 is already in the demand charge, even with no "
                    f"penalty line. At the average power factor of {float(pfd['pf'].mean()):.2f} about {pen:,.0f} of demand "
                    f"charges over {len(pfd)} month(s) pays for reactive power.",
                    "Medium", "annual", 0.0, annual, "upper end assumes the power factor reaches 1.0; a realistic target is lower",
                    None,
                    f"Extra kVA = billed demand x (1 - power factor), at {rate:g} per kVA, averaged over {len(pfd)} month(s) and "
                    "multiplied by 12.", "Size capacitors to the utility's target, not to 1.0.", basis="bill")
        elif low < 0.95:
            hints.append(f"Power factor fell to {low:.2f}. Enter the utility's minimum power factor and the demand charge rate "
                         "under 'Tariff details' to price a power-factor penalty. The penalty is rarely printed on US bills.")

    # ---- ratchet or minimum demand ----------------------------------------------------------------------------
    if have_d and "billed_demand" in d.columns:
        z = d[d["max_demand_kva"].notna() & d["billed_demand"].notna()]
        if len(z) >= 3:
            adj = [EC.pf_adjusted_demand(r, _pf_val(q), req) if req > 0 else r
                   for r, q in zip(z["max_demand_kva"], z["power_factor"] if "power_factor" in z.columns else [np.nan] * len(z))]
            det = detect_ratchet(z["max_demand_kva"], z["billed_demand"], adj)
            if det["found"]:
                ex = excess_billed_demand(adj, z["billed_demand"], rate) if rate > 0 else None
                mn = [z["month"].iloc[i] for i in det["months"]]
                imp = (f" That is about {det['implied_pct']:.0f}% of an earlier peak in these bills; confirm the "
                       "percentage and look-back period in the rate schedule."
                       if det["implied_pct"] else
                       " The peak that set it is before the first bill supplied; add earlier bills to find it.")
                if det["kind"] == "ratchet":
                    why = (f"Billed demand stayed at {det['floor']:,.0f} {dunit} from {mn[0]} to {mn[-1]} while recorded demand was "
                           f"lower, which is the signature of a ratchet clause.{imp} One demand spike can set the charge for "
                           "up to 11 months, so keep large machines from starting together.")
                    if ex and ex["total_cost"] > 0.5:
                        add("Prevent the demand spikes that set the ratchet (stagger starts, startup procedures)",
                            why + f" The ratchet added about {ex['total_cost']:,.0f} to those {ex['months']} bill(s).",
                            "Medium", "oneoff", 0.0, ex["total_cost"],
                            "paid because of the ratchet in the months read; avoidable only by preventing the spike",
                            None,
                            f"Extra billed kW (billed minus PF-adjusted recorded) x the demand rate of {rate:g} over the months "
                            "where billed demand stayed flat. Motor soft starters and VFDs do not help much here: a start-up "
                            "inrush lasts seconds and averages out in a 15-minute demand window.",
                            "Confirm the clause and its percentage in the rate schedule.", basis="bill")
                    else:
                        hints.append(why)
                else:
                    why = (f"Billed demand was {det['floor']:,.0f} {dunit} in the months read, whatever the recorded demand. "
                           "That points to a minimum billed demand or a contract demand, often found on large general-service "
                           "rates. After new meters, new equipment or a changed layout, check that each meter is still on the "
                           "right rate class.")
                    if ex and ex["total_cost"] > 0.5 and ex["months"]:
                        annual = ex["total_cost"] / len(z) * 12
                        add("Check the rate class: billed demand is held at a minimum",
                            why + f" About {ex['total_cost']:,.0f} was billed for kW above the recorded demand in {len(z)} month(s).",
                            "Low", "annual", 0.0, annual,
                            "only if a lower rate class or contract demand fits; the other class's energy rate may be higher",
                            None,
                            "kW billed above PF-adjusted recorded demand, at the demand rate, scaled to 12 months. The guide's "
                            "Example 5 shows a mis-assigned class costing about 39,800 in a single month.",
                            "Price the alternative class on the same usage before asking for a change (see the rate comparison "
                            "tool); small general-service classes usually have higher per-kWh energy rates.", basis="bill")
                    else:
                        hints.append(why)

    # ---- sales-tax exemption for manufacturers ---------------------------------------------------------------
    from markets import is_factory                      # imported here so markets can import this module
    if is_factory(p.get("site_type")) and "tax_on_sale" in d.columns:
        st = sales_tax_exemption(d["tax_on_sale"].tolist())
        if st["annual"] > 0:
            n = st["months_used"]
            add("Claim the state sales-tax exemption for manufacturing use of electricity",
                f"The bills carry sales tax (about {st['annual']:,.0f} a year, from {n} bill(s)). Many states exempt a "
                "manufacturer's electricity when at least half the energy on a meter goes to production (manufacturing, "
                "processing, refining; not purchasing, maintenance, testing or storage). Some refund up to 24 months of "
                f"tax already paid, which would be up to about {st['refund_up_to']:,.0f}.",
                "Low", "annual", 0.0, st["annual"],
                "only if the state offers the exemption and a predominant-use study shows the meter qualifies",
                None,
                "Sales tax on the bills averaged over the months supplied and scaled to 12; the one-off refund is two years "
                "of that. A third-party predominant-use study is normally required. Which states exempt, the production "
                "share and the refund window are state rules.",
                "Ask the utility and the state revenue department whether the exemption exists here, and for the form.",
                basis="bill")

    # ---- cost basis note --------------------------------------------------------------------------------------
    t = res.get("totals", {})
    if t.get("units") and t.get("spend") and "demand_charge" in d.columns and d["demand_charge"].notna().any():
        hints.append(f"Cost per kWh on the bills is {t['spend'] / t['units']:.3f}. This blended figure includes demand and fixed "
                     "charges, so use it only to screen projects that save kWh. A project that cuts kW is worth the demand "
                     "rate per kW per month, and a kWh saved is worth only the energy and per-kWh rider rates (the marginal cost).")
    asm.append("US bills can come from two companies in a deregulated market (the energy provider and the delivery utility). "
               "Take kWh from the utility's bill, because the energy provider's figure includes grid losses, and add both bills "
               "for the all-in cost.")


# =========================================================================================================
# 8. Bill-reading rules (appended to the US reader prompt in markets.py)
# =========================================================================================================
US_READER_RULES = """US-specific reading rules:
- Several meters or service agreements on one bill: report the account totals (kWh, kW, charges) and ignore the per-meter detail.
- Deregulated states: a bill may show both the delivery utility and an energy supplier. Use the utility's kWh (the supplier's
  kWh is larger because it includes grid losses), and add the supplier's charges to the energy charge.
- Meter energy = (present reading - prior reading) x meter multiplier. If a multiplier is printed, "kwh" is the multiplied figure.
- Demand: max_demand is the ACTUAL (recorded) demand; billed_demand is the BILLED demand, which may be higher because of a
  ratchet, a minimum demand or a power-factor adjustment. A line called "Adjusted kW" or "Billed Demand" is billed_demand.
- Put each rider in its own bucket: per-kW riders (transmission, distribution, nuclear decommissioning and so on) add to
  demand_charge; per-kWh riders (energy efficiency, renewable fund) add to grid_support_charge; fuel cost recovery goes to
  fuel_adjustment. Refund and credit riders are NEGATIVE. A "TDSP pass-through" or "delivery charges" lump with no breakdown goes
  to wheeling_charge.
- Sales tax goes to tax_on_sale; franchise, gross receipts and utility taxes go to duty_tax. A late payment fee goes to tcs.
- power_factor is the printed PF (a number up to 1, not a percent) or null. Do not calculate it unless the bill prints kWh and kVARh.
- A power-factor penalty is often not printed as a line; leave pf_adjustment null unless the bill prints one."""


# =========================================================================================================
# 9. Programme checklist additions (us_tools.PROGRAM_CHECKLIST)
# =========================================================================================================
US_CHECKLIST = [
    "Sales-tax exemption for manufacturers: many states exempt electricity used for production (a predominant-use study "
    "shows at least half of a meter's energy goes to production). Some refund up to 24 months of past tax.",
    "Rate class: after new meters, new equipment or a changed layout, check each meter is on the right rate class. A "
    "minimum billed demand on a large general-service rate can cost far more than the energy it delivers.",
    "Billed demand: ask whether the rate has a ratchet (often 70% to 80% of the highest demand in the previous 11 "
    "months) or a coincident-peak (4CP) demand, and whether the utility offers 4CP warnings.",
    "Power factor: ask for the minimum power factor and whether demand is billed on kW or kVA; the penalty is often hidden "
    "inside the demand charge.",
    "Late fees: pay by the received (or postmarked) date the bill states. A 5% fee is about 80% a year as an interest rate.",
    "Meter consolidation: combining meters can remove duplicated fixed fees and may change the rate class; price both.",
    "In a deregulated state, compare retail energy providers; fixed-price contracts give certainty but can lock in a "
    "price when the market falls.",
    "Net metering or export-credit structure, and whether aggregate or virtual net metering is offered (state rules differ; "
    "see DSIRE).",
    "Curtailment, interruptible and critical-peak rates: lower rates in exchange for reducing load on a day-ahead warning.",
    "DOE Better Plants tools: the Energy Footprint Tool to track usage and the Energy Performance Indicator (EnPI) tool to "
    "normalise it for production and weather.",
]


# =========================================================================================================
# 10. Knowledge-base entries for chat_assistant.KB (United States only)
# =========================================================================================================
_G = "US DOE / ORNL, Understanding Your Utility Bills: Electricity (ORNL/SPR-2021/1839, 2021)"
US_KB = [
    dict(topic="us_demand_billing", markets=("United States",),
         keys=("demand", "billed demand", "actual demand", "peak demand", "ratchet", "coincident", "4cp", "cp", "demand window",
               "15 minute", "minimum demand", "demand spike", "demand charge"),
         text=("Demand is the rate of electricity use, averaged over a window (often 15 minutes): 25 kWh in 15 minutes is "
               "100 kW. Utilities bill the month's PEAK demand, so one spike sets the charge for the month. Actual demand is the "
               "observed peak; billed demand is the actual demand adjusted by the rate's clauses and is what the demand charge "
               "multiplies. A ratchet sets a minimum billed demand, usually 70% to 80% of the highest demand in the previous "
               "11 months; a sign of one is the same billed demand on several bills after the highest month. Coincident-peak "
               "(CP) charges use the plant's demand when the GRID peaks, and four-coincident-peak (4CP) averages that over the "
               "four peak months (usually June to September) for the next calendar year; the grid peak is usually a weekday "
               "afternoon between 1 and 5 p.m., and some utilities send 4CP warnings. Example: readings of 379, 427, 393 and "
               "401 kW give a 4CP demand of 400 kW. Motor soft starters and VFDs do not cut demand charges much, because start-up "
               "inrush lasts seconds and averages out over the window; they do extend motor life."),
         verify="the utility's rate schedule (billing demand, ratchet and coincident-peak clauses); " + _G),
    dict(topic="us_power_factor", markets=("United States",),
         keys=("power factor", "pf", "capacitor", "kvar", "kva", "reactive", "penalty"),
         text=("Power factor (PF) is real power (kW) divided by apparent power (kVA). A low PF makes the utility deliver more "
               "kVA for the same work, so utilities penalise it. If demand is billed on kW with a minimum PF, adjusted demand = "
               "real demand x required PF / actual PF (only when PF is below the minimum) and the penalty = demand rate x "
               "(adjusted - real). If demand is billed on kVA, any PF below 1.0 is already in the charge, even with no penalty line. "
               "Example: PF 0.85, billed demand 846 kW, minimum PF 0.95, $8/kW gives real demand 757 kW and a $712 penalty for the "
               "month. Penalties are rarely printed on the bill and also lift the ratchet floor for the next 11 months. Fix low PF "
               "with capacitor banks near the service entrance: static capacitors for the baseload, switched (dynamic) ones for "
               "the rest, and correct only to the utility's minimum because over-correction makes current lead voltage."),
         verify="the utility's rate schedule (minimum power factor and whether demand is billed in kW or kVA); " + _G),
    dict(topic="us_riders", markets=("United States",),
         keys=("rider", "riders", "tcrf", "eecrf", "decommissioning", "fuel cost", "recovery factor", "surcharge", "dsic",
               "refund", "credit", "pass-through", "pass through", "tdsp"),
         text=("Riders are changes to the rate structure for a stated purpose, such as transmission cost recovery, energy "
               "efficiency cost recovery, renewable energy development, nuclear decommissioning and fuel cost recovery. Some "
               "apply only in certain months. Each is billed per kWh, per kW or as a percentage, and refund or credit riders "
               "are subtracted. In a deregulated market the delivery utility's riders can arrive as one lump (a 'pass-through "
               "charge') and must be rebuilt from the rate schedule. To value a saving, sum the per-kWh charges (marginal "
               "energy cost) and the per-kW charges (marginal demand cost), with refunds negative."),
         verify="the utility's rider schedule; " + _G),
    dict(topic="us_deregulated", markets=("United States",),
         keys=("deregulat", "retail electric", "rep", "supplier", "energy provider", "choice", "two bills", "multiple bills",
               "grid losses", "all-in", "texas", "pennsylvania"),
         text=("In regulated markets the utility owns everything from generator to meter and rates are set by the state public "
               "utility commission. In a deregulated (retail-choice) market, retail electric providers sell the energy and the "
               "utility delivers it, so you may get two bills or one bill with pass-through charges. As of 2020 more than 15 "
               "states plus Washington, D.C. had allowed it in some form, and municipal utilities and cooperatives are often "
               "exempt. Use the utility's bill for kWh (the energy provider's kWh is larger because of grid losses) and add both "
               "bills for the all-in cost. Fixed-price contracts give certainty but can lock in a price when the market falls."),
         verify="the state public utility commission and the utility; " + _G),
    dict(topic="us_sales_tax", markets=("United States",),
         keys=("sales tax", "tax exemption", "exempt", "predominant use", "manufactur", "refund", "tax"),
         text=("Many states let manufacturers claim a sales-tax exemption on electricity if at least half of a meter's energy "
               "is used for production (manufacturing, processing, refining; purchasing, maintenance, testing and storage "
               "do not count). A predominant-use study by an independent third party is normally needed, and some states refund up "
               "to 24 months of past tax. In the guide's Texas example a 7% sales tax came to about 9,418 for the year and more "
               "than 18,000 was recoverable over two years. Check whether the state offers it."),
         verify="the state comptroller or revenue department and the utility; " + _G),
    dict(topic="us_rate_class", markets=("United States",),
         keys=("rate class", "rate schedule", "general service", "service type", "primary", "secondary", "voltage",
               "minimum billed demand", "wrong rate", "meter consolidation", "consolidat"),
         text=("Utilities offer rate schedules by expected demand: exterior lighting, small, medium and large general service "
               "(the thresholds in the guide's example, under 10 kW, over 10 kW and 100 to 3,000 kVA, are illustrations, not "
               "universal). Large general-service rates often carry a minimum billed demand, small ones higher per-kWh rates. "
               "Primary service (the customer owns the transformer) is usually cheaper than secondary but costs the customer "
               "equipment. Recheck each meter's class after new meters, new equipment or a changed layout: in the guide's example, "
               "leaving a converted production floor on a rate with a 4,000 kW minimum instead of one with 500 kW cost about "
               "39,800 in a single month. Combining meters can remove duplicated fixed fees and change the class."),
         verify="the utility's tariff book and the state public utility commission; " + _G),
    dict(topic="us_tou_rates", markets=("United States",),
         keys=("time of use", "tou", "on-peak", "off-peak", "on peak", "off peak", "shoulder", "critical peak", "cpp", "cpr",
               "real-time", "real time", "rtp", "block rate", "declining", "inverted", "increasing block", "demand response",
               "curtail", "interruptible", "load shift", "load shed"),
         text=("Block rates change the unit price with the amount used (declining or inverted/increasing blocks, sometimes with "
               "a cap that moves with billed demand). Time-of-use pricing charges more when the grid is strained: on-peak and "
               "off-peak periods (sometimes shoulder periods), critical peak pricing (higher price on called days) or critical "
               "peak rebates (payment for load cut on those days; usually 10 to 20 events a year with at least a day's warning), "
               "and real-time pricing that follows the wholesale market. Load shedding is a temporary cut in demand; load "
               "shifting moves it to off-peak hours; demand response, curtailment and interruptible rates pay for doing so on "
               "a utility signal."),
         verify="the utility's rate schedule and demand-response programme; " + _G),
    dict(topic="us_net_metering", markets=("United States",),
         keys=("net metering", "export", "feed-in", "feed in", "virtual net", "aggregate net", "solar export", "cogeneration"),
         text=("Net metering credits on-site generation sent to the grid. The credit is usually a fraction of the retail rate or "
               "the wholesale price. Structures include feed-in (pays more for exports than the retail price), net purchase and "
               "sale (pays less), aggregate net metering (combine several meters) and virtual net metering (several customers "
               "share one project). State rules, and the eligible technologies, differ; see the DSIRE database."),
         verify="the utility's net-metering tariff and DSIRE (dsireusa.org); " + _G),
    dict(topic="us_cost_of_electricity", markets=("United States",),
         keys=("blended", "marginal", "cost per kwh", "value of a kwh", "savings value", "project saving", "cost of electricity"),
         text=("Blended cost is total electricity cost divided by kWh: quick, but it lumps fixed and demand charges into kWh and "
               "cannot value a demand saving. Marginal cost is what the next kWh or kW costs: add the per-kWh charges (energy "
               "blocks and riders) and, separately, the per-kW charges. With block rates use the block the last kWh falls in, "
               "weighted by the months each applies. Guide example: blended 0.077 per kWh against a marginal 0.053 per kWh and "
               "5.5351 per kW. Value a kWh saving at the marginal energy cost and a kW saving at the marginal demand cost."),
         verify="the rate schedule and riders; " + _G),
    dict(topic="us_load_factor", markets=("United States",),
         keys=("load factor", "elf", "plf", "production load factor", "shift", "single shift", "equipment left on"),
         text=("Electrical load factor = kWh / (actual demand x hours in the billing period); use ACTUAL, not billed, demand. "
               "Typical values: one shift 0.20 to 0.25, two shifts 0.45 to 0.60, three shifts 0.75 to 0.85. Production load factor "
               "uses production hours instead: about 0.85 is good, well above 1.0 means equipment is running outside production "
               "hours, and well below 1.0 means demand spikes. A 24/7 plant has equal ELF and PLF."),
         verify=_G),
    dict(topic="us_bill_checks", markets=("United States",),
         keys=("recreate", "bill check", "billing error", "wrong bill", "verify bill", "late fee", "late payment", "apr",
               "calendar", "calendariz", "billing period", "meter reading", "multiplier"),
         text=("Recreating a bill from the rate schedule and the meter readings has three outcomes: it matches; it does not "
               "match because the wrong rate structure was used; or it does not match because the bill has an error (failed "
               "meter, data entry). Meter energy = (present - prior reading) x meter multiplier. Billing periods differ in length "
               "(from under 25 to about 35 days), so calendarise: divide by billing days and allocate to calendar months. Late "
               "fees can be up to about 10% of the balance; a 5% fee is an annualised rate of about 80%, so check whether payment "
               "must be postmarked or received by the due date."),
         verify="the utility's rate schedule and billing department; " + _G),
    dict(topic="us_tracking_tools", markets=("United States",),
         keys=("energy footprint", "enpi", "energy performance indicator", "better plants", "tracking", "baseline",
               "energy intensity", "sec", "significant energy user"),
         text=("DOE's free Energy Footprint Tool (Excel) collects and tracks energy use and the variables behind it and helps "
               "list significant energy users. The Energy Performance Indicator (EnPI) tool uses regression to normalise energy "
               "use for production, weather and similar variables and is what Better Plants uses to track energy-intensity "
               "improvement."),
         verify="DOE Better Buildings, Better Plants; " + _G),
]
