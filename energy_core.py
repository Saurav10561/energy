"""
energy_core.py - billing and electrical formulas that hold in ANY market.

Nothing here is specific to one country's tariff, and nothing calls an AI model. US-only rules (rider names,
state tax exemptions, 4CP, rate-schedule conventions) live in us_knowledge.py and us_tools.py; Indian tariff rules
live in msedcl_parser.py and recommendations.py. This module holds the physics and arithmetic they share:

  * meters and demand      meter_energy, demand_from_interval, apparent_power
  * power factor           pf_from_kw_kva, pf_from_kwh_kvarh, kvar_to_correct, pf_adjusted_demand,
                           pf_penalty_kw_billed, pf_penalty_kva_billed
  * billing demand         billed_demand_series (power-factor adjustment, ratchet over the previous 11 months, minimum)
  * load factor            load_factors, classify_shift
  * cost per unit          blended_cost, marginal_rates, block_energy_charge
  * a whole bill           bill_cost (fixed + block + per-kWh + per-kW lines, PF adjustment, ratchet, tax)
  * time and money         calendarize, late_fee_apr, inrush_demand_effect

Sources for the formulas: US DOE / Oak Ridge National Laboratory, "Understanding Your Utility Bills: Electricity"
(ORNL/SPR-2021/1839) for the demand, power-factor, ratchet, load-factor and marginal-cost methods; standard AC power
relations for the rest. Every function states its assumptions in its docstring.
"""
import math

import numpy as np
import pandas as pd

RATCHET_WINDOW = 11          # months of history a ratchet looks back over (the guide's "previous 11 months")


def _f(v, default=np.nan):
    try:
        v = float(v)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------ meters and demand
def meter_energy(present, prior, multiplier=1.0):
    """Energy for the period = (present reading - prior reading) x meter multiplier (CT/PT ratio)."""
    return (float(present) - float(prior)) * float(multiplier or 1.0)


def demand_from_interval(kwh_in_window, window_minutes=15):
    """Demand (kW) from the energy used in one demand window: 25 kWh in 15 minutes = 100 kW."""
    if window_minutes <= 0:
        raise ValueError("The demand window must be above 0 minutes.")
    return float(kwh_in_window) * 60.0 / float(window_minutes)


def apparent_power(kw, kvar):
    """kVA = sqrt(kW^2 + kVAr^2)."""
    return math.sqrt(float(kw) ** 2 + float(kvar) ** 2)


# ------------------------------------------------------------ power factor
def pf_from_kw_kva(kw, kva):
    """Power factor = real power / apparent power. None when kVA is not above zero or kW exceeds kVA."""
    kw, kva = _f(kw), _f(kva)
    if not (kva > 0) or not (kw >= 0) or kw > kva * 1.0005:
        return None
    return min(1.0, kw / kva)


def pf_from_kwh_kvarh(kwh, kvarh):
    """Average power factor over a billing period from the real and reactive energy meters:
    PF = kWh / sqrt(kWh^2 + kVArh^2)."""
    kwh, kvarh = _f(kwh), _f(kvarh)
    if not (kwh > 0) or not (kvarh >= 0):
        return None
    return kwh / math.sqrt(kwh ** 2 + kvarh ** 2)


def kvar_to_correct(kw, pf_from, pf_to):
    """Capacitor size (kVAr) that lifts the power factor on `kw` of real load from pf_from to pf_to:
    kW x (tan(acos(pf_from)) - tan(acos(pf_to))). Indicative: confirm with a power analyser. Returns 0 if already there."""
    kw, a, b = _f(kw), _f(pf_from), _f(pf_to)
    if not (kw > 0) or not (0 < a <= 1) or not (0 < b <= 1) or a >= b:
        return 0.0
    return kw * (math.tan(math.acos(a)) - math.tan(math.acos(b)))


def pf_adjusted_demand(real_demand, pf, pf_required):
    """Demand billed on REAL power (kW) with a minimum power factor: AD = RD x PFreq / PF when PF < PFreq,
    otherwise AD = RD. No adjustment is made at or above the threshold."""
    rd, pf, req = _f(real_demand, 0.0), _f(pf), _f(pf_required, 0.0)
    if not (0 < pf < req):
        return rd
    return rd * req / pf


def pf_penalty_kw_billed(real_demand, pf, pf_required, rate_per_kw):
    """Penalty for a kW-billed demand charge: rate x (AD - RD). Penalised only below the threshold."""
    return _f(rate_per_kw, 0.0) * (pf_adjusted_demand(real_demand, pf, pf_required) - _f(real_demand, 0.0))


def pf_penalty_kva_billed(billed_kva, pf, rate_per_kva):
    """Penalty built into a kVA-billed demand charge: rate x BD x (1 - PF). It exists for ANY PF below 1.0, even when
    the bill prints no penalty line (kVA = kW / PF, so the extra kVA is the part of the demand paid for reactive power)."""
    pf = _f(pf)
    if not (0 < pf <= 1):
        return 0.0
    return _f(rate_per_kva, 0.0) * _f(billed_kva, 0.0) * (1.0 - pf)


# ------------------------------------------------------------ reading dates safely
def parse_times(values, prefer_dayfirst=False):
    """Parse a column of timestamps without guessing the day/month order blindly.

    pandas reads a whole column with ONE inferred format, so a month-first file read as day-first silently turns
    5-12 Oct into May-Dec and drops every row whose day is above 12. Here both orders are tried and the one that
    keeps more rows, runs forward in time and spans the shortest period wins. On a tie the preferred order is used.
    Returns (timestamps, info) with info = {order, dropped, total}.
    ISO dates (2026-10-07 ...) are unambiguous and are read as they are."""
    s = pd.Series(values).astype(str).str.strip()
    total = len(s)
    iso = s.str.match(r"^\d{4}-\d{1,2}-\d{1,2}").mean() > 0.9 if total else False
    best, best_key, best_order = None, None, None
    orders = [False] if iso else [bool(prefer_dayfirst), not bool(prefer_dayfirst)]
    for df_ in orders:
        t = pd.to_datetime(s, errors="coerce", dayfirst=df_)
        ok = t.dropna()
        d = ok.diff().dropna()
        mono = float((d >= pd.Timedelta(0)).mean()) if len(d) else 0.0
        med = d.median() if len(d) else None
        reg = float((d == med).mean()) if len(d) and med is not None else 0.0
        span = (ok.iloc[-1] - ok.iloc[0]).total_seconds() / 86400 if len(ok) > 1 else 0.0
        key = (len(ok), round(mono, 3), round(reg, 3), -span)
        if best is None or key > best_key:
            best, best_key, best_order = t, key, df_
    info = {"order": "ISO" if iso else ("day-first" if best_order else "month-first"),
            "dropped": int(best.isna().sum()), "total": total}
    return best, info


def infer_pf_required(recorded, billed, pf, candidates=(0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 1.0), tol=0.006):
    """Work out the utility's minimum power factor from the bills themselves.

    Where demand is billed on kW with a power-factor clause, billed = recorded x PFreq / PF in every month that PF is
    below PFreq. Each candidate requirement is tried; the one that reproduces the billed demand (within `tol`) in the
    most months wins. Needs at least 3 months where billed demand sits above recorded demand AND matches.
    Returns {"req", "months" (indices that match), "n"} or None."""
    rec = [_f(x) for x in recorded]
    bil = [_f(x) for x in billed]
    pfs = []
    for x in pf:
        x = _f(x)
        pfs.append(x / 100.0 if np.isfinite(x) and x > 1.5 else x)
    best = None
    for req in candidates:
        hits = []
        for i, (r, b, q) in enumerate(zip(rec, bil, pfs)):
            if not (np.isfinite(r) and np.isfinite(b) and np.isfinite(q)) or r <= 0 or not (0 < q < req):
                continue
            if b > r * 1.005 and abs(b - r * req / q) <= tol * b:
                hits.append(i)
        if len(hits) >= 3 and (best is None or len(hits) > best["n"]):
            best = {"req": req, "months": hits, "n": len(hits)}
    return best


# ------------------------------------------------------------ billing demand
def ratchet_floor(prior_values, pct, window=RATCHET_WINDOW):
    """pct % of the highest value in the last `window` entries of `prior_values` (oldest first)."""
    vals = [_f(v, 0.0) for v in list(prior_values)[-window:]]
    return (pct / 100.0) * max(vals) if vals and pct else 0.0


def billed_demand_series(recorded, pf=None, pf_required=0.0, ratchet_pct=0.0, min_demand=0.0,
                         window=RATCHET_WINDOW, history_before=()):
    """Billed demand for each month, oldest first.

    billed = max( PF-adjusted demand, ratchet_pct % of the highest PF-ADJUSTED demand in the previous `window` months,
                  minimum demand ).
    The ratchet runs on the adjusted figures, as in the DOE guide's worked example, so a power-factor penalty also lifts
    the ratchet floor for the next 11 months. `history_before` holds adjusted demands from months before the first bill
    (oldest first); without it the first months have no ratchet and a peak that sits outside the data is missed.
    Returns a DataFrame: recorded, pf, adjusted, ratchet_floor, billed, binding ('adjusted' | 'ratchet' | 'minimum')."""
    rec = [_f(x, 0.0) for x in recorded]
    pfs = list(pf) if pf is not None else [np.nan] * len(rec)
    adj = [pf_adjusted_demand(r, p_, pf_required) for r, p_ in zip(rec, pfs)]
    past = [_f(v, 0.0) for v in history_before]
    rows = []
    for i, a in enumerate(adj):
        floor = ratchet_floor(past + adj[:i], ratchet_pct, window)
        top = max(a, floor, _f(min_demand, 0.0))
        binding = "adjusted" if top == a else ("ratchet" if top == floor else "minimum")
        rows.append({"recorded": rec[i], "pf": pfs[i], "adjusted": a, "ratchet_floor": floor, "billed": top,
                     "binding": binding})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ load factor
SHIFT_ELF = {"single shift": (0.20, 0.25), "two shifts": (0.45, 0.60), "three shifts": (0.75, 0.85)}
PLF_GOOD = 0.85


def load_factors(kwh, demand_kw, billing_hours, production_hours=None):
    """Electrical load factor ELF = kWh / (actual demand x hours in the bill) and production load factor
    PLF = kWh / (actual demand x production hours). Use ACTUAL (recorded) demand, not billed demand.
    ELF near 1.0 = steady use; low = spiky use or few operating hours. PLF well above 1.0 means energy is being used
    outside production hours (equipment left on); well below 1.0 means demand spikes."""
    kwh, d, h = _f(kwh), _f(demand_kw), _f(billing_hours)
    out = {"elf": None, "plf": None}
    if kwh > 0 and d > 0 and h > 0:
        out["elf"] = kwh / (d * h)
    ph = _f(production_hours)
    if kwh > 0 and d > 0 and ph > 0:
        out["plf"] = kwh / (d * ph)
    return out


def classify_shift(elf):
    """Which shift pattern an ELF is typical of (single 0.20-0.25, two 0.45-0.60, three 0.75-0.85), or a note when it
    falls between the bands. These are nominal values; mixed operations land between them."""
    elf = _f(elf)
    if not np.isfinite(elf):
        return ""
    for name, (lo, hi) in SHIFT_ELF.items():
        if lo <= elf <= hi:
            return f"typical of {name} operation"
    names = list(SHIFT_ELF.items())
    if elf < names[0][1][0]:
        return "below single-shift levels: a very peaky load or a plant that is idle much of the time"
    for (n1, (_, h1)), (n2, (l2, _)) in zip(names, names[1:]):
        if h1 < elf < l2:
            return f"between {n1} and {n2}: a mix of operating patterns or extra hours"
    return "above three-shift levels: close to continuous operation"


# ------------------------------------------------------------ cost per unit
def blended_cost(total_cost, kwh):
    """Total electricity cost / total kWh. Quick, but lumps demand and fixed charges into a per-kWh figure, so it
    cannot value a demand saving. Use several months so the whole rate structure is represented."""
    return _f(total_cost) / _f(kwh) if _f(kwh) > 0 else None


def marginal_rates(items):
    """Sum of the signed per-unit rates that change when ONE more unit is used (or saved). Refund and credit riders carry
    negative rates. items: iterable of dicts with 'rate' (or plain numbers)."""
    tot = 0.0
    for it in items:
        tot += _f(it.get("rate") if isinstance(it, dict) else it, 0.0)
    return tot


def block_energy_charge(kwh, blocks):
    """Energy charge for a block rate. blocks = [(up_to_kwh_or_None, rate), ...] in order; None = all remaining kWh.
    Also returns the rate of the block the LAST kWh falls in (the marginal energy rate) and the charge per block."""
    left, charge, last_rate, lines = _f(kwh, 0.0), 0.0, 0.0, []
    for limit, rate in blocks:
        take = left if limit is None else min(left, _f(limit, 0.0))
        take = max(take, 0.0)
        amt = take * _f(rate, 0.0)
        lines.append((take, _f(rate, 0.0), amt))
        charge += amt
        if take > 0:
            last_rate = _f(rate, 0.0)
        left -= take
        if left <= 0:
            break
    return charge, last_rate, lines


# ------------------------------------------------------------ a whole bill
def bill_cost(structure, kwh, actual_kw, pf=None, history_adjusted=(), recorded_is_kva=False):
    """Recreate one bill from a rate structure.

    structure keys (all optional):
      fixed       [{'name', 'amount'}]            per month; credits negative
      blocks      [{'name', 'up_to_kwh', 'rate'}] energy blocks in order, up_to_kwh None = the rest
      per_kwh     [{'name', 'rate'}]              charged on every kWh; credits negative
      per_kw      [{'name', 'rate'}]              charged on BILLED demand; refunds and credits negative
      pf_basis    'kW' (demand billed on kW with a minimum PF), 'kVA' (demand billed on kVA) or 'none'
      pf_required minimum power factor (used when pf_basis == 'kW')
      ratchet_pct, min_demand, tax_pct
    actual_kw    the recorded demand. history_adjusted = earlier months' PF-adjusted demand for the ratchet.
    Returns dict: lines [(name, amount)], subtotal, tax, total, billed_demand, adjusted_demand, ratchet_floor, binding,
    pf_penalty (extra demand cost caused by PF), marginal_kwh, marginal_kw."""
    s = structure or {}
    kwh, rd = _f(kwh, 0.0), _f(actual_kw, 0.0)
    lines = []
    for f in s.get("fixed", []):
        lines.append((f.get("name", "Fixed"), _f(f.get("amount"), 0.0)))
    def limit(v):
        v = _f(v)
        return v if np.isfinite(v) and v > 0 else None      # blank, 0 or NaN = "all remaining kWh"
    blocks = [(limit(b.get("up_to_kwh")), _f(b.get("rate"), 0.0)) for b in s.get("blocks", [])]
    names = [b.get("name", "Energy") for b in s.get("blocks", [])]
    marg_block = 0.0
    if blocks:
        _, marg_block, parts = block_energy_charge(kwh, blocks)
        for nm, (q, r, amt) in zip(names, parts):
            if q > 0:
                lines.append((f"{nm} ({q:,.0f} kWh x {r:g})", amt))
    for it in s.get("per_kwh", []):
        lines.append((f"{it.get('name', 'Per-kWh charge')} ({kwh:,.0f} kWh x {_f(it.get('rate'), 0.0):g})",
                      kwh * _f(it.get("rate"), 0.0)))
    basis = s.get("pf_basis", "none")
    req = _f(s.get("pf_required"), 0.0) if basis == "kW" else 0.0
    ser = billed_demand_series([rd], [pf if pf is not None else np.nan], req, _f(s.get("ratchet_pct"), 0.0),
                               _f(s.get("min_demand"), 0.0), history_before=history_adjusted)
    r0 = ser.iloc[0]
    billed = float(r0["billed"])
    per_kw = marginal_rates(s.get("per_kw", []))
    for it in s.get("per_kw", []):
        lines.append((f"{it.get('name', 'Demand charge')} ({billed:,.0f} kW x {_f(it.get('rate'), 0.0):g})",
                      billed * _f(it.get("rate"), 0.0)))
    sub = sum(a for _, a in lines)
    tax = sub * _f(s.get("tax_pct"), 0.0) / 100.0
    pf_pen = (float(r0["adjusted"]) - rd) * per_kw if basis == "kW" else (
        pf_penalty_kva_billed(rd, pf, per_kw) if basis == "kVA" and pf else 0.0)
    return {"lines": lines, "subtotal": sub, "tax": tax, "total": sub + tax, "billed_demand": billed,
            "adjusted_demand": float(r0["adjusted"]), "ratchet_floor": float(r0["ratchet_floor"]),
            "binding": r0["binding"], "pf_penalty": pf_pen,
            "marginal_kwh": marginal_rates(s.get("per_kwh", [])) + marg_block, "marginal_kw": per_kw}


def match_verdict(expected, actual, tol_pct=1.0):
    """Compare a recreated bill with the real one. Mirrors the three outcomes in the DOE guide: it matches, the wrong rate
    structure was used, or the bill has a calculation error. Software cannot tell the last two apart, so it says so."""
    e, a = _f(expected), _f(actual)
    if not (e > 0) or not (a > 0):
        return "not compared", None
    diff = (a - e) / e * 100.0
    if abs(diff) <= tol_pct:
        return "matches", diff
    return ("does not match: the bill is higher than your rate structure gives" if diff > 0 else
            "does not match: the bill is lower than your rate structure gives"), diff


# ------------------------------------------------------------ time and money
def calendarize(periods):
    """Spread billing-period values across calendar months by days. periods = [(start, end, value)], where the bill covers
    start..end-1 inclusive-exclusive (dates or strings). Each day of a period gets value / days; month totals add up to the
    input. Returns {'YYYY-MM': value}."""
    out = {}
    for start, end, value in periods:
        s, e = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        days = (e - s).days
        if days <= 0:
            raise ValueError("A billing period must end after it starts.")
        per_day = _f(value, 0.0) / days
        for d in pd.date_range(s, e - pd.Timedelta(days=1), freq="D"):
            k = d.strftime("%Y-%m")
            out[k] = out.get(k, 0.0) + per_day
    return out


def late_fee_apr(fee_pct, days_late=30):
    """Simple annualised rate of a one-off late fee: fee % x 365 / days late. A 5% fee on a bill paid 23 days late is about
    80% a year (the DOE guide's illustration); at 30 days it is about 61%."""
    return _f(fee_pct, 0.0) * 365.0 / max(_f(days_late, 30.0), 1.0)


def inrush_demand_effect(motor_kw, inrush_multiple=10.0, inrush_seconds=1.0, window_minutes=15):
    """Extra demand a motor's start adds to a rolling demand window. The inrush is brief, so it averages out: a 50 kW motor
    drawing 10x for 1 second adds about 0.6 kW to a 15-minute demand. Soft starters and VFDs protect motors, but should not
    be sold as a demand-charge saving on the strength of the start alone."""
    w = window_minutes * 60.0
    s = min(inrush_seconds, w)
    avg = (inrush_multiple * motor_kw * s + motor_kw * (w - s)) / w
    return avg - motor_kw
