"""
recommendations.py - specific, costed recommendations for the Bill-Based Energy Review.

Every number comes from the client's own bills plus a few plainly stated assumptions. Nothing here
calls an AI model: the AI (if used at all) only polishes wording afterwards. Each recommendation
carries: a plain-language reason (`why`), a low/high yearly saving, an optional cost, a note with the
assumption behind the range, and a `detail` paragraph that shows the arithmetic.

Usage (after analyze() and extend()):
    from recommendations import add_recommendations
    res = add_recommendations(res, df, params)

Extra params read (all optional):
    lat, lon        site coordinates; needed for the automatic solar recommendation (0 = not set)
    roof_sqm        shadow-free roof area; caps the solar size (0 = unknown)
    site_type       "Factory" (default) or anything else; the compressed-air and motor/VFD
                    recommendations are only made for factories
    solar_kwp, solar_yield, solar_cost   manual solar override (kWp, kWh per kWp per year, cost per kWp)
"""
import functools
import time

import numpy as np
import pandas as pd
import requests

import energy_core as EC
import markets as MK
import us_tools as UST
import us_knowledge as USK
try:
    import home_checks as HC
except ImportError:        # home_checks.py missing: no home actions are added
    HC = None

HIST_PCT = 0.75            # India (MSEDCL): 75% of the highest demand in the preceding 11 months
                           # (US ratchets are utility-specific and come from the preparer; see _peak_us)
DEFAULT_SOLAR_COST = 42000.0   # India only (Rs per kWp), planning assumption - get vendor quotes. Other markets
                               # have no default: the preparer enters a quote (see markets.py)
FALLBACK_YIELD = 1400.0    # kWh per kWp per year if live solar data cannot be loaded
SQM_PER_KWP = 10.0         # roof area per kWp
DAY_B_SHARE = 0.5          # share of zone B (06:00-09:00) that solar can serve
NO_ZONE_DAY_SHARE = 0.45   # share of units used 06:00-17:00 when the bill has no time-of-day zones
GEN_HAIRCUT = 0.90         # low case: soiling, outages, weekly-off days
PF_TARGETS = (0.98, 0.99)
ORDER = {"annual": 0, "oneoff": 1, "none": 2}
LONG_PAYBACK_MONTHS = 84   # an annual saving that takes longer than this to repay its cost ranks after the quick wins
OFFHOURS_AVOIDABLE = (0.10, 0.30)   # assumed share of off-hours (night / Sunday) energy that can be switched off

# typical shares for factories; shown to the client as assumptions and replaced by sub-metering
AIR = dict(share=(0.12, 0.18), leak=0.25, fix=(0.60, 0.80))
LIGHT = dict(share=(0.04, 0.06), saving=(0.40, 0.60))
LIGHT_COMM = dict(share=(0.10, 0.20), saving=(0.40, 0.60))   # offices and other commercial sites: assumed range, replaced by sub-metering
MOTOR = dict(share=(0.15, 0.25), saving=(0.15, 0.25))

_FAILED = {}               # (lat, lon) -> (time of last failed solar-data call, error text)


# ------------------------------- solar data -------------------------------
@functools.lru_cache(maxsize=32)
def _pvgis(lat, lon):
    """Monthly kWh per kWp from the EU PVGIS service (free, no key), tilt chosen by PVGIS.
    Tries the current API versions in turn; the service has retired old versions before."""
    err = None
    for ver in ("v5_3", "v5_2", ""):
        try:
            r = requests.get(f"https://re.jrc.ec.europa.eu/api/{ver + '/' if ver else ''}PVcalc",
                             params={"lat": lat, "lon": lon, "peakpower": 1, "loss": 14,
                                     "optimalangles": 1, "outputformat": "json"},
                             headers={"User-Agent": "energy-audit-app"}, timeout=20)
            r.raise_for_status()
            monthly = [float(x["E_m"]) for x in r.json()["outputs"]["monthly"]["fixed"]]
            if len(monthly) != 12 or sum(monthly) <= 0:
                raise ValueError("unexpected PVGIS response")
            return tuple(monthly)
        except Exception as e:                      # try the next version
            err = e
    raise err


def solar_profile(lat, lon, fetch=None, user_annual=0.0):
    """-> (12 monthly kWh per kWp, short source text, error text or "")."""
    monthly, src, err = None, "", ""
    if lat and lon:
        key = (round(float(lat), 2), round(float(lon), 2))
        if time.time() - _FAILED.get(key, (0, ""))[0] > 600:   # do not retry a dead service on every rerun
            try:
                monthly = list((fetch or _pvgis)(*key))
                src = f"PVGIS solar data for {key[0]:.2f}, {key[1]:.2f} ({sum(monthly):,.0f} kWh per kWp per year)"
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:120]}"
                _FAILED[key] = (time.time(), err)
        else:
            err = _FAILED[key][1]
    if monthly is None:
        monthly = [FALLBACK_YIELD / 12] * 12
        src = (f"a default yield of {FALLBACK_YIELD:,.0f} kWh per kWp per year "
               "(live solar data for the site could not be loaded)")
    if user_annual and user_annual > 0:
        monthly = [m * user_annual / sum(monthly) for m in monthly]
        src, err = f"the yield of {user_annual:,.0f} kWh per kWp per year entered by the preparer", ""
    return monthly, src, err


# ----------------------------- per-unit values ------------------------------
def _f(r, k):
    v = r.get(k)
    return float(v) if v is not None and pd.notna(v) else np.nan


def tariff_values(df, p, unit):
    """What one unit avoided on the bill is worth, month by month, from the bill's own lines.

    v_avg  : energy + wheeling + FAC + average TOD adjustment, grossed up for electricity duty,
             plus tax on sale per kWh. Value of a unit saved at an average hour.
    v_c    : same but with the daytime (zone C) rate instead of the average TOD adjustment,
             excluding tax on sale. Solar units are daytime units, so they lose the zone C rebate.
    tax    : tax on sale per kWh (billed on kWh, not kVAh).
    rider  : outside India, riders and surcharges that are a constant amount per kWh in every bill are counted in
             the value of a saved unit (they are avoided with each unit); otherwise they are left out.
    """
    india = MK.get_market(p.get("market"))["name"] == MK.INDIA

    def base_units(r):
        bu = _f(r, "kvah") if unit == "kVAh" else _f(r, "units")
        if not bu > 0:
            bu = _f(r, "units")
        return bu

    rd = []
    if "grid_support_charge" in df.columns:
        for _, r in df.iterrows():
            bu_ = _f(r, "kwh") if _f(r, "kwh") > 0 else base_units(r)
            g_ = _f(r, "grid_support_charge")
            if bu_ > 0 and pd.notna(g_):
                rd.append(g_ / bu_)
    rider_const = (not india) and len(rd) >= 3 and np.mean(rd) > 0 and np.std(rd) / np.mean(rd) < 0.02
    rider = float(np.mean(rd)) if rider_const else 0.0

    rows = []
    for _, r in df.iterrows():
        bu = base_units(r)
        if not bu > 0:
            continue
        kwh = _f(r, "kwh")
        e_ch = _f(r, "energy_charge")
        itemised = pd.notna(e_ch) and (pd.notna(_f(r, "wheeling_charge")) or not india)
        e = e_ch / bu if pd.notna(e_ch) else float(p.get("energy_rate") or 0)
        w = _f(r, "wheeling_charge") / bu if pd.notna(_f(r, "wheeling_charge")) else 0.0
        fac = _f(r, "fuel_adjustment") / bu if pd.notna(_f(r, "fuel_adjustment")) else 0.0
        tod = _f(r, "tod_charge") / bu if pd.notna(_f(r, "tod_charge")) else 0.0
        ed = (_f(r, "ed_pct") if pd.notna(_f(r, "ed_pct")) else 0.0) / 100
        tax = _f(r, "tax_on_sale") / (kwh if kwh > 0 else bu) if pd.notna(_f(r, "tax_on_sale")) else 0.0
        if not india and pd.notna(_f(r, "tax_on_sale")) and pd.notna(_f(r, "total_current_charges")):
            # outside India the tax is a percentage of ALL charges; a saved kWh avoids tax only on the per-kWh
            # charges, not on demand or fixed charges
            pre = _f(r, "total_current_charges") - _f(r, "tax_on_sale")
            if pre > 0:
                tax = (_f(r, "tax_on_sale") / pre) * (e + w + fac + tod + rider)
        c = _f(r, "tod_c_rate")
        c = c if pd.notna(c) else tod
        # a unit saved above the reference level also loses the consumption rebate paid on it
        rb = float(p.get("rebate_rate") or 0.0) if _f(r, "incremental_rebate") < 0 else 0.0
        rows.append(dict(month=r["month"], bu=bu, kwh=kwh, kvah=_f(r, "kvah"),
                         v_avg=(e + w + fac + tod) * (1 + ed) + tax - rb + rider,
                         v_kvah=(e + w + fac + tod) * (1 + ed) - rb + rider,
                         v_c=(e + w + fac + c) * (1 + ed) - rb + rider, tax=tax, rebate=rb, itemised=bool(itemised),
                         rider=rider))
    return pd.DataFrame(rows)


def _pf_row(r):
    kwh, kvah = _f(r, "kwh"), _f(r, "kvah")
    if kwh > 0 and kvah > 0 and kwh <= kvah:
        return kwh / kvah
    pf = _f(r, "power_factor")
    return pf if 0 < pf <= 1 else 0.97


def _r(x):
    """A per-unit price for text: 4 decimals below 1 (0.0585), 2 above, so a rate is never shown as '0.07 to 0.07'."""
    x = float(x)
    return f"{x:.4f}" if abs(x) < 1 else f"{x:.2f}"


def _rng(lo, hi, decimals=0):
    f = f"{{:,.{decimals}f}}"
    return f.format(lo) if abs(hi - lo) < 10 ** -decimals else f"{f.format(lo)} to {f.format(hi)}"


# -------------------------------- solar ------------------------------------
def _existing_solar(res, p, lat, lon, tv, add):
    """Site already has solar: do not size a new system from net grid units. Say so, and (with a location) check
    whether the existing plant produced what the site's sun should give."""
    ex = res["kpi"]["solar"]
    res.setdefault("hints", []).append(
        f"The site already has {ex['cap']:.0f} kW of net-metered solar (it produced {ex['gen']:,.0f} kWh in "
        f"{ex['month']}, of which {ex['export']:,.0f} kWh was exported). The billed units are net of exports, so "
        "extra solar is not sized automatically. To test an addition, enter a size, yield and cost under the manual "
        "override.")
    if not (lat and lon and ex.get("cap") and ex.get("gen")):
        return
    Y, ysrc, yerr = solar_profile(lat, lon, user_annual=float(p.get("solar_yield") or 0))
    if yerr or "PVGIS" not in ysrc:
        return
    m = int(str(ex["month"])[5:7])
    expected = ex["cap"] * Y[m - 1]
    ratio = ex["gen"] / expected if expected > 0 else 1.0
    if ratio < 0.80:
        add("Check why the existing solar plant is under-producing",
            f"In {ex['month']} the {ex['cap']:.0f} kW plant generated {ex['gen']:,.0f} kWh, about {ratio:.0%} of the "
            f"{expected:,.0f} kWh the site's sun should give. Common causes are dirty panels, inverter faults, "
            "shading or tripped strings. One month of weather can explain part of a gap, so compare other months too.",
            "Low", "none", None, None, "one month compared with PVGIS; not valued until more months are checked", None,
            f"Expected = installed kW x {Y[m - 1]:.0f} kWh per kW for that month from {ysrc}.", "")


def _load_left(m, annual):
    """Fraction of yearly units still used after the entered equipment measures."""
    if m is None or not len(m) or annual <= 0:
        return 1.0
    n = lambda c: pd.to_numeric(m[c], errors="coerce")
    saved = (n("qty") * (n("existing_watts") - n("new_watts")) * n("hours_per_day") * n("days_per_year")).sum() / 1000
    return float(min(1.0, max(0.0, 1 - saved / annual)))


def _self_use(series, month_kwh, gen_kwh):
    """Share of solar output used on site: logger load scaled to the month, against a half-sine sun curve."""
    t, load = series["t"], series["kw"].to_numpy(dtype=float)
    load = load * (month_kwh / (30.4 * 24)) / load.mean()
    hour = (t.dt.hour + t.dt.minute / 60).to_numpy()
    sun = np.where((hour >= 6) & (hour <= 18), np.sin(np.pi * (hour - 6) / 12), 0.0)
    pv = sun * (gen_kwh / (30.4 * 24)) / sun.mean()
    return float(np.minimum(load, pv).sum() / pv.sum())


def _solar(res, df, p, tv, unit, spend_year, add):
    lat, lon = p.get("lat") or 0, p.get("lon") or 0
    user_kwp = float(p.get("solar_kwp") or 0)
    cap_names = []
    if res["kpi"].get("solar") and not user_kwp:
        _existing_solar(res, p, lat, lon, tv, add)
        return
    if not (lat and lon) and not user_kwp:
        res.setdefault("hints", []).append(
            "Enter the site latitude and longitude (Site location section) to get an automatic, "
            "location-based rooftop solar recommendation.")
        return
    u = df[df["units"] > 0]
    if u.empty or tv.empty:
        return
    Y, ysrc, yerr = solar_profile(lat, lon, user_annual=float(p.get("solar_yield") or 0))
    if yerr:
        res.setdefault("hints", []).append(
            f"Live solar data could not be loaded ({yerr}), so a default yield of {FALLBACK_YIELD:,.0f} kWh per kWp "
            "per year was used. Check the latitude and longitude, or enter the vendor's yield under the manual override.")

    india = MK.get_market(p.get("market"))["name"] == MK.INDIA
    day_share, day_src = NO_ZONE_DAY_SHARE, f"an assumed {NO_ZONE_DAY_SHARE:.0%} of units"
    lg = p.get("logger")
    if lg and lg.get("hourly") is not None and len(lg["hourly"]) >= 20 and lg.get("days", 0) >= 3:
        hh = lg["hourly"]
        if float(hh.sum()) > 0:
            day_share = float(hh[[x for x in hh.index if 9 <= x <= 16]].sum() / hh.sum())
            day_src = f"{day_share:.0%} of units, measured on the on-site logger between 09:00 and 17:00"
    day_kwh = {}
    for _, r in u.iterrows():
        zc, zb = _f(r, "tod_c_units"), _f(r, "tod_b_units")
        day_units = zc + DAY_B_SHARE * (zb if pd.notna(zb) else 0) if pd.notna(zc) else r["units"] * day_share
        pf = _pf_row(r) if unit == "kVAh" else 1.0
        day_kwh[int(str(r["month"])[5:7])] = day_units * pf
    keep = _load_left(p.get("measures"), float(res.get("annual_units") or u["units"].mean() * 12))
    day_kwh = {m: v * keep for m, v in day_kwh.items()}
    if keep < 1:
        res.setdefault("assumptions", []).append(
            f"Solar is sized after the entered equipment measures, which cut yearly use by {1 - keep:.0%}. "
            "The cut is assumed to follow the site's load shape.")
    avg_day = float(np.mean(list(day_kwh.values())))
    has_zones = u["tod_c_units"].notna().any()

    fit, limiter, cap_vals = None, "", []
    if user_kwp:
        kwp = user_kwp
    else:
        if len(day_kwh) < 6:     # a few months of daytime use say little about the low-sun months: size on the yearly average
            fit = GEN_HAIRCUT * avg_day / (sum(Y) / 12)
        else:
            fit = GEN_HAIRCUT * min(v / Y[m - 1] for m, v in day_kwh.items())
        caps, cap_names = [], []
        if p.get("roof_sqm"):
            caps.append(float(p["roof_sqm"]) / SQM_PER_KWP)
            cap_names.append("roof area")
        cd = res["kpi"].get("contract")
        if cd:
            caps.append(float(cd))
            cap_names.append("contract demand")
        cap_vals = list(zip(cap_names, caps))
        kwp = min([fit] + caps)
        limiter = "daytime load" if fit <= min(caps + [fit]) else cap_names[caps.index(min(caps))]
        kwp = float(int(kwp // 5 * 5))
    if kwp < 5:
        res.setdefault("hints", []).append("The daytime load or roof area is too small for a worthwhile rooftop system.")
        return

    gen_m = {m: kwp * Y[m - 1] for m in range(1, 13)}
    used_m = {m: min(gen_m[m], day_kwh.get(m, avg_day)) for m in range(1, 13)}
    if lg and lg.get("series") is not None and lg.get("days", 0) >= 7:
        month_kwh = {int(str(r["month"])[5:7]): float(r["units"]) * keep for _, r in u.iterrows()}
        for m in used_m:
            if m in month_kwh:
                used_m[m] = min(used_m[m], gen_m[m] * _self_use(lg["series"], month_kwh[m], gen_m[m]))
        res.setdefault("hints", []).append(
            "Solar self-use was matched to the logger readings using an approximate 06:00 to 18:00 sun curve. "
            "Confirm with hourly PVGIS data.")
    gen_y, used_y = sum(gen_m.values()), sum(used_m.values())
    s_avg = used_y / 12

    if unit == "kVAh":
        fs = []
        for _, r in u.iterrows():
            kw, kv = _f(r, "kwh"), _f(r, "kvah")
            if kw > 0 and kv > 0 and s_avg > 0:
                kvarh = np.sqrt(max(kv ** 2 - kw ** 2, 0.0))
                after = np.sqrt(max(kw - s_avg, 0.0) ** 2 + kvarh ** 2)
                fs.append(min(1.0, max(0.0, (kv - after) / s_avg)))
        f = float(np.mean(fs)) if fs else 1.0
    else:
        f = 1.0
    per = lambda vc, tax: f * vc + tax
    tv_now = tv                      # value units at the tariff now in force: start after the latest step change in the rate
    try:
        _v = tv["v_c"].to_numpy(dtype=float)
        _start = 0
        for _i in range(1, len(_v)):
            if _v[_i - 1] > 0 and abs(_v[_i] / _v[_i - 1] - 1) > 0.10:
                _start = _i
        tv_now = tv.iloc[_start:] if len(tv) - _start >= 1 else tv
    except Exception:
        tv_now = tv
    p_mid, p_lo, p_hi = (per(tv_now["v_c"].mean(), tv_now["tax"].mean()), per(tv_now["v_c"].min(), tv_now["tax"].min()),
                         per(tv_now["v_c"].max(), tv_now["tax"].max()))
    mid, lo, hi = used_y * p_mid, GEN_HAIRCUT * used_y * p_lo, used_y * p_hi

    mk = MK.get_market(p.get("market"))
    cpk = float(p.get("solar_cost") or 0) or (mk["solar_cost_default"] or 0.0)
    cost = kwp * cpk if cpk else None
    cost_txt = (f"{cpk:,.0f} per kWp is a planning figure, before subsidy, depreciation or financing; get 2 to 3 "
                "vendor quotes." if not float(p.get("solar_cost") or 0) else
                f"{cpk:,.0f} per kWp was entered by the preparer, before incentives, tax effects or financing.") \
        if cpk else ("not estimated, because no installed cost was entered. Enter an installer quote per kW under "
                     "the manual override to get a payback.")
    share = mid / spend_year * 100 if spend_year else 0
    fully = used_y / gen_y * 100
    itemised = bool(tv["itemised"].all())
    rebate_txt = ", after the daytime rebate you give up" if (india and has_zones) else ""
    unit_word = "kVAh" if unit == "kVAh" else "kWh"
    lim_why = (f" The size is limited by the {limiter}." if limiter and limiter != "daytime load" else "")
    why = (f"The site draws about {avg_day:,.0f} kWh a month on average in daylight hours, so a {kwp:g} kWp roof "
           f"system (about {kwp * SQM_PER_KWP * (1 if india else 10.7639):,.0f} {'sq m' if india else 'sq ft'} of shadow-free roof) can feed the site directly instead of "
           f"exporting. At this site it should generate about {gen_y:,.0f} kWh a year, and {fully:.0f}% of that "
           f"replaces grid units. Each unit it replaces saves about {_r(p_lo) if _r(p_lo) == _r(p_hi) else _r(p_lo) + ' to ' + _r(p_hi)} on the bill{rebate_txt}. "
           f"That is roughly {share:.0f}% of your yearly bill.{lim_why}")
    caps_txt = (f", and kept within the {' and '.join(cap_names)}" if cap_names and not user_kwp else
                " (size entered by the preparer)" if user_kwp else "")
    day_txt = "zones B and C" if has_zones else day_src
    if india:
        value_txt = (f"Value of a solar unit: energy + wheeling + fuel adjustment + the zone C rate, plus electricity duty, "
                     f"giving {_r(tv['v_c'].min())} to {_r(tv['v_c'].max())} per kVAh"
                     f"{f', of which solar offsets {f:.2f} kVAh per kWh because the reactive load stays on the grid' if unit == 'kVAh' else ''}, "
                     f"plus tax on sale of {_r(tv['tax'].mean())} per kWh.")
    else:
        rider_txt = (f" + riders and surcharges ({_r(tv['rider'].mean())} per kWh, constant in every bill)"
                     if float(tv["rider"].mean()) > 0 else "")
        value_txt = (f"Value of a solar kWh: energy charge + fuel / purchased-power adjustment{rider_txt}, giving "
                     f"{_r(tv_now['v_c'].min()) if _r(tv_now['v_c'].min()) == _r(tv_now['v_c'].max()) else _r(tv_now['v_c'].min()) + ' to ' + _r(tv_now['v_c'].max())} per kWh, plus sales tax of {_r(tv['tax'].mean())} "
                     "per kWh avoided. Demand charges are not counted, because solar cannot be relied on to lower the "
                     "monthly peak.")
    if user_kwp:
        size_txt = f"Size: {kwp:g} kWp (size entered by the preparer). "
    else:
        lim_bits = []
        for nm, v in cap_vals:
            if nm == "roof area":
                lim_bits.append(f"the roof limit is {v:,.0f} kWp ({float(p['roof_sqm']):,.0f} sq m at {SQM_PER_KWP:g} sq m per kWp)")
            else:
                lim_bits.append(f"the {nm} limit is {v:,.0f} kWp")
        size_txt = (f"Size: the daytime-load size is {fit:,.0f} kWp (the smallest month's daytime use, {day_txt}, "
                    f"divided by that month's yield, times {GEN_HAIRCUT:.0%})"
                    + ("; " + "; ".join(lim_bits) if lim_bits else "")
                    + f". The smaller of these, rounded down to {kwp:g} kWp, is used, so the system is limited by "
                    f"the {limiter}. ")
    detail = (size_txt +
              f"Generation: {gen_y:,.0f} kWh a year from {ysrc}; {used_y:,.0f} kWh of it is used on site and exports are valued at zero. "
              f"{value_txt} Low case also takes {1 - GEN_HAIRCUT:.0%} off generation. "
              f"Cost: {cost_txt}")
    if itemised:
        note = (f"uses {ysrc}; energy used on site only" +
                ("" if india else "; valued at energy + fuel adjustment + riders + sales tax per kWh"))
    else:
        note = f"uses {ysrc}; energy used on site only; bill line items were missing, so valued at the energy charge only"
    add(f"Install about {kwp:g} kWp of rooftop solar", why, "Medium", "annual", lo, hi, note, cost, detail,
        mk["solar_caution"])
    if not india:       # sales tax avoided on solar kWh; the sales-tax exemption action also claims it
        res["kpi"]["solar_tax"] = (GEN_HAIRCUT * used_y * float(tv["tax"].min()), used_y * float(tv["tax"].max()))
    res["kpi"]["solar_kwp"] = kwp
    res["kpi"]["solar_gen"] = gen_y
    res.setdefault("assumptions", []).append(
        f"Solar: {kwp:g} kWp, " + (f"limited by the {limiter}" if limiter else "size entered by the preparer") + f"; yield: {ysrc}; cost: {cost_txt} Exports are valued at zero; "
        f"the low case takes {1 - GEN_HAIRCUT:.0%} off generation for soiling, outages and days the site is closed.")


# --------------------------- power factor (kVAh billing) ----------------------
def _power_factor(res, df, p, tv, unit, add):
    if unit != "kVAh":
        return
    d = df[(df["kwh"] > 0) & (df["kvah"] > 0)].copy()
    if d.empty or tv.empty:
        return
    d["pf"] = d["kwh"] / d["kvah"]
    pf_avg = float(d["pf"].mean())
    if pf_avg >= PF_TARGETS[1] - 0.005 or any("power factor" in a["title"].lower() and a["kind"] == "annual"
                                              for a in res["actions"]):
        return
    v = float(tv["v_kvah"].mean())
    sav = []
    for tgt in PF_TARGETS:
        saved = (d["kvah"] - np.where(d["pf"] < tgt, d["kwh"] / tgt, d["kvah"])).clip(lower=0)
        sav.append(float(saved.mean()))
    lo, hi = sav[0] * v * 12, sav[1] * v * 12
    kvar_txt = ""
    w = d.dropna(subset=["max_demand_kva"])
    if len(w):
        r = w.loc[w["pf"].idxmin()]
        kw = r["max_demand_kva"] * r["pf"]
        kvar = kw * (np.tan(np.arccos(r["pf"])) - np.tan(np.arccos(PF_TARGETS[1])))
        kvar_txt = f" The worst month ({r['month']}) points to roughly {kvar:.0f} kVAr of capacitors."
        res["kpi"]["kvar"] = float(kvar)
        res["kpi"]["kvar_to_099"] = True
    why = (f"Your power factor averaged {pf_avg:.3f}. You are billed on kVAh, so every unit of reactive power the "
           f"machines draw is paid for like real energy. Lifting it to 0.98 to 0.99 removes about {sav[0]:,.0f} to "
           f"{sav[1]:,.0f} billed units a month.{kvar_txt} Check the capacitor bank and its controller first; "
           "a bank with failed steps or a faulty controller is a common cause.")
    detail = (f"Billed units today = kWh / power factor. At a power factor of {PF_TARGETS[0]} and {PF_TARGETS[1]} the "
              f"billed units fall by {sav[0]:,.0f} and {sav[1]:,.0f} a month on average over {len(d)} bill(s). Each "
              f"billed unit is worth {_r(v)} (energy + wheeling + FAC + TOD, plus electricity duty); tax on sale is "
              "charged on kWh so it does not change.")
    add("Lift the power factor to 0.99 (fix or add capacitors)", why, "Medium", "annual", lo, hi,
        f"average power factor {pf_avg:.3f} today; ask the capacitor vendor for a quote", None, detail,
        "Use detuned reactors if the plant has drives or other harmonic loads.")
    res.setdefault("assumptions", []).append(
        f"Power factor: savings are billed kVAh avoided at {PF_TARGETS[0]} to {PF_TARGETS[1]}; capacitor size is indicative and "
        "should be confirmed with a power analyzer.")


# ------------------ power factor on a kWh-billed site (demand charge in kVA) ------------------
def _power_factor_demand(res, df, p, unit):
    """kWh-billed sites have no kVAh saving, but a better power factor lowers the kVA demand that is billed.
    Keeps the capacitor action from the main analysis and, when the bill gives kVA demand and a demand rate is
    known, puts a yearly range on it. Billing demand is taken as the larger of recorded demand and the minimum
    billing share of the contract demand, as in the contract-demand review."""
    if unit == "kVAh":
        return
    pfa = [a for a in res["actions"] if a["title"].startswith("Raise the power factor") and a["kind"] == "none"]
    if not pfa:
        return
    a = pfa[0]
    d = df[df["power_factor"].notna() & df["max_demand_kva"].notna()].copy()
    rate = float(p.get("demand_rate") or 0)
    f_min = float(p.get("min_pct") or 0) / 100
    cd = res["kpi"].get("contract") or 0.0
    in_kw = d["demand_unit"].astype(str).str.lower().eq("kw") if "demand_unit" in d.columns else pd.Series(False, index=d.index)
    d = d[~in_kw]
    if d.empty or rate <= 0:
        a["note"] = ("no penalty seen in the bills supplied; enter the demand charge rate to estimate the saving "
                     "from lower billed kVA demand" if not d.empty else
                     "no penalty seen in the bills supplied; demand is in kW, so a better power factor does not "
                     "change the billed demand")
        a["basis"], a["detail"] = "bill", ""
        return
    d["pf"] = d["power_factor"].where(d["power_factor"] <= 1.5, d["power_factor"] / 100)
    floor = f_min * cd

    def yearly(tgt):
        new = np.where(d["pf"] < tgt, d["max_demand_kva"] * d["pf"] / tgt, d["max_demand_kva"])
        old_b, new_b = np.maximum(d["max_demand_kva"], floor), np.maximum(new, floor)
        return float((old_b - new_b).clip(lower=0).mean()) * rate * 12

    lo, hi = yearly(PF_TARGETS[0]), yearly(PF_TARGETS[1])
    if hi <= 0:
        a["note"] = "no penalty seen in the bills supplied; billed demand would not fall (it is set by the minimum billing demand)"
        a["basis"], a["detail"] = "bill", ""
        return
    kv = res["kpi"].get("kvar")
    a.update(kind="annual", lo=lo, hi=hi, basis="bill",
             note=f"if the utility bills the recorded kVA demand; average power factor {float(d['pf'].mean()):.3f} today",
             why=a["why"] + (f" Lifting it to {PF_TARGETS[0]} to {PF_TARGETS[1]} lowers the kVA demand the bill charges for."),
             detail=(f"Recorded kVA demand falls in proportion to the power factor (real power stays the same). Per month "
                     f"the lower billed demand is valued at {rate:g} per kVA, over {len(d)} month(s) with demand "
                     f"and power factor, times 12.{f' About {kv:.0f} kVAr of capacitors is indicated.' if kv else ''} "
                     "There is no kVAh saving because the bill is on kWh. Check how the utility sets billing demand "
                     "before relying on this."))
    res.setdefault("assumptions", []).append(
        "Power factor on a kWh-billed site: the saving is lower kVA demand charges, valued at the demand rate "
        f"({rate:g} per kVA) with a minimum billing demand of {f_min * 100:.0f}% of the contract demand.")


# ----------------------------- prompt payment discount -----------------------
def _ppd(res, df, p, add):
    s = df["prompt_payment_discount"].dropna()
    s = s[s > 0]
    if s.empty:
        return
    yr = float(s.mean()) * 12
    add("Pay every bill by the early date to keep the prompt-payment discount",
        f"Every bill offers a discount of about {s.mean():,.0f} for paying early, which is {yr:,.0f} a year. The early "
        "date is printed on the bill, usually before the due date. Put it in the payment calendar "
        "or set up a standing payment so it is never missed.",
        "Low", "annual", 0.0, yr, "already earned if the client pays early every month", None,
        f"Average discount {s.mean():,.0f} over {len(s)} bill(s), times 12. The saving is zero if the client already "
        "pays by the early date every month.", "", tag="OK")


# --------------------------------- peak demand --------------------------------
_MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def _ratchet(df):
    """The floor the bill prints from past peaks (75% of the highest demand in the preceding 11 months) and the
    month it stops applying. Returns (value, month_label, ends_period) or (None, None, None)."""
    if "pct75_highest_md" not in df.columns:
        return None, None, None
    sub = df[df["pct75_highest_md"].notna()].sort_values("month")
    if sub.empty:
        return None, None, None
    last = sub.iloc[-1]
    val = float(last["pct75_highest_md"])
    mon = str(last.get("pct75_highest_md_month") or "").upper()[:3]
    if mon not in _MON:
        return val, None, None
    bill = pd.Period(last["month"])
    year = bill.year if _MON[mon] < bill.month else bill.year - 1
    return val, mon.title(), pd.Period(f"{year}-{_MON[mon]:02d}") + 12     # drops out 12 months after the peak


def _peak(res, df, p, add):
    K = res["kpi"]
    rate, pct = p.get("demand_rate") or 0, p.get("min_pct") or 0
    obs = df["max_demand_kva"].dropna()
    if not (rate > 0 and pct > 0 and len(obs) and K.get("contract") and K.get("peak")):
        return
    f_min, cd, peak = pct / 100, K["contract"], K["peak"]
    ratchet, rmonth, rends = _ratchet(df)
    ratchet_known = ratchet is not None
    if not ratchet_known:
        ratchet = HIST_PCT * peak
    review = K["util"] < 75
    cd_ref = peak * 1.10 if review else cd
    floor = max(f_min * cd_ref, ratchet)       # billing demand cannot fall below this
    recs = list(obs.astype(float))

    def yearly(cut):
        return float(np.mean([max(0.0, max(r, floor) - max(r * (1 - cut), floor)) for r in recs])) * rate * 12

    lo, hi = yearly(0.10), yearly(0.20)
    if hi < 1:
        return
    thin = len(recs) < 6
    if thin:
        lo = 0.0     # months that sat at the minimum billing demand save nothing, and they are not in the data yet
    per10 = 10 * rate * 12
    recent = df[df["max_demand_kva"].notna()].sort_values("month")
    jump = ""
    if len(recent) >= 2 and recent["max_demand_kva"].iloc[-1] > 1.2 * recent["max_demand_kva"].iloc[-2]:
        jump = (f" The latest peak of {recent['max_demand_kva'].iloc[-1]:.0f} kVA in {recent['month'].iloc[-1]} was up "
                f"from {recent['max_demand_kva'].iloc[-2]:.0f} the month before, so find the cause first.")
    over = (f" Demand also reached about {peak:.0f} kVA, above the {cd:.0f} kVA contract, so ask whether "
            "excess-demand charges applied." if peak > cd else "")
    until = f" until {rends.strftime('%b %Y')}" if rends is not None else ""
    ratchet_txt = (f"{HIST_PCT:.0%} of the highest demand in the last 11 months ({ratchet:.0f} kVA"
                   f"{', set in ' + rmonth if rmonth else ''})" if ratchet_known else
                   f"{HIST_PCT:.0%} of the highest demand seen ({ratchet:.0f} kVA, estimated because the bill's own "
                   "line could not be read)")
    if review:
        why = (f"Today the bill charges you for at least {pct:.0f}% of the {cd:.0f} kVA contract, so shaving the peak "
               f"saves nothing yet. Once the contract demand is lowered, the peak becomes the number you pay for, and "
               f"every 10 kVA removed is worth {per10:,.0f} a year ({rate:g} x 12 x 10). Stagger the starts of the "
               f"largest motors and furnaces, and set a maximum-demand alarm or controller just under the target.{jump}")
        note = "only after the contract demand is lowered; assumes a 10% to 20% cut in the peak"
        detail = (f"After a contract-demand review the minimum billing demand would be about {floor:.0f} kVA. Cutting each "
                  f"month's recorded demand by 10% to 20% (never below that minimum) and averaging over {len(recs)} "
                  f"month(s) gives the range. Each kVA is billed at {rate:g} a month. This comes on top of the "
                  "contract-demand saving and only after that change is made.")
    else:
        why = (f"The bill now charges for your recorded peak, so every 10 kVA removed is worth {per10:,.0f} a year "
               f"({rate:g} x 12 x 10), but only down to a floor of {floor:.0f} kVA: the bill never charges for less than "
               f"{ratchet_txt}{until}. Stagger the starts of the largest motors and furnaces, and set a maximum-demand "
               f"alarm or controller.{over}{jump}")
        note = (f"assumes a 10% to 20% cut; billing demand cannot fall below {floor:.0f} kVA{until}"
                + ("" if ratchet_known else "; upper estimate, the floor from past peaks was not read"))
        detail = (f"Billing demand is the highest of recorded demand, {pct:.0f}% of the contract ({f_min * cd:.0f} kVA) and "
                  f"{ratchet_txt}. Cutting each month's recorded demand by 10% to 20%, never below {floor:.0f} kVA, and "
                  f"averaging over {len(recs)} month(s) gives the range. Each kVA is billed at {rate:g} a month, so the "
                  f"most this action can save while that floor applies is ({max(recs):.0f} - {floor:.0f}) kVA x {rate:g} x 12 = "
                  f"{max(0.0, max(recs) - floor) * rate * 12:,.0f}. After the floor drops out the saving can grow, because "
                  "it is then set by the new, lower peak.")
        if not ratchet_known:
            detail += " The bill's own 75%-of-highest-demand line was not read, so treat the range as an upper estimate."
    if thin:
        tnote = (f"only {len(recs)} month(s) of recorded demand were read; months already at the minimum billing demand "
                 "save nothing, so the low case is zero until 12 months of demand are entered")
        note = note + "; " + tnote
        detail += " " + tnote[0].upper() + tnote[1:] + "."
    add("Cap the demand peak (staggered starts, demand controller)", why, "Medium", "annual", lo, hi,
        note, None, detail, "Log the main incomer for 1 to 2 weeks to see which loads start together.")
    res["actions"][:] = [a for a in res["actions"] if not a["title"].startswith("Find out what causes the demand peak")]
    res.setdefault("assumptions", []).append(
        "Peak control: assumes a 10% to 20% cut in recorded demand, never below the bill's minimum billing demand"
        + (" (after a contract-demand review)." if review else f"{until}."))


def _peak_us(res, df, p, add):
    """Peak-demand action for kW-billed sites (US style): billing demand = recorded demand, or a ratchet / minimum
    if the preparer entered one. Same logic as the India action but no contract demand is needed."""
    rate = float(p.get("demand_rate") or 0)
    d = df[df["max_demand_kva"].notna()].sort_values("month")
    if rate <= 0 or d.empty:
        return
    unit_d = str(p.get("demand_unit") or "kW")
    ratchet, min_kw = float(p.get("ratchet_pct") or 0), float(p.get("min_bill_kw") or 0)
    req = float(p.get("pf_required") or 0)
    pf_adj = False
    if req > 0 and "power_factor" in d.columns:     # the bill charges the power-factor-adjusted demand, not the recorded one
        d = d.copy()
        d["max_demand_kva"] = [EC.pf_adjusted_demand(r_, USK._pf_val(q), req)
                               for r_, q in zip(d["max_demand_kva"], d["power_factor"])]
        pf_adj = True
    inferred = p.get("_inferred_rules") or []
    t = UST.peak_shave_table(d, rate, ratchet, min_kw, cuts_pct=(10, 20))
    if t.empty:
        return
    lo, hi = float(t["saving_first_year"].iloc[0]), float(t["saving_steady_state"].iloc[1])
    if hi < 1:
        return
    n = len(d)
    thin = n < 6
    if thin and ratchet > 0:
        lo = 0.0
    peak = float(d["max_demand_kva"].max())
    per10 = 10 * rate * 12
    rtxt = (f"The rate has a ratchet of {ratchet:.0f}% of the highest demand in the previous 11 months"
            + (" (inferred from the bills)" if any("ratchet" in x for x in inferred) else "")
            + ", so a cut pays in full only after the old peak drops out. " if ratchet > 0 else
            "No ratchet or minimum was entered; check the rate schedule, because a ratchet would delay the saving. ")
    which = "power-factor-adjusted (billed) demand" if pf_adj else "recorded demand"
    why = (f"Demand charges bill the highest {unit_d} in the month. Your highest {which} was {peak:,.1f} {unit_d}, "
           f"and every 10 {unit_d} removed from the monthly peak is worth about {'' if p.get('market', 'India') == 'India' else '$'}{per10:,.0f} a year ({rate:g} x 12 x 10). "
           f"{rtxt}Stagger the starts of the largest motors, stop equipment overlapping at the same hour, and set a "
           "demand alarm or controller just under the target. Peaks set in one 15-minute window, so find out what "
           "runs together at that hour first.")
    note = (f"assumes a 10% to 20% cut in {'billed' if pf_adj else 'recorded'} demand in every month; "
            f"{'ratchet ' + format(ratchet, '.0f') + ('% inferred from the bills' if any('ratchet' in x for x in inferred) else '% entered') if ratchet > 0 else 'no ratchet entered'}"
            + (f"; only {n} month(s) of demand were read, so the low case is zero until 12 months are entered" if thin and ratchet > 0 else ""))
    basis_txt = ("power-factor-adjusted demand (recorded x required / actual power factor)" if pf_adj else "recorded demand")
    detail = (f"Billing demand each month = the larger of {basis_txt}, {ratchet:.0f}% of the highest {'adjusted' if pf_adj else 'recorded'} demand in the previous "
              f"11 months and any minimum ({min_kw:g} {unit_d}). Cutting {'billed' if pf_adj else 'recorded'} demand by 10% to 20% in every month and "
              f"averaging over {n} month(s) gives the range; the low case keeps today's ratchet floor (past peaks still count), "
              f"the high case lets it reset. Each {unit_d} is billed at {rate:g} a month.")
    add("Reduce the monthly demand peak (staggered starts, demand controller)", why, "Medium", "annual", lo, hi, note,
        None, detail, "Log the main incomer at 15-minute intervals for 2 to 4 weeks to see which loads start together.",
        basis="assumed")
    res["actions"][:] = [a for a in res["actions"] if not a["title"].startswith("Find out what causes the demand peak")]
    res.setdefault("assumptions", []).append(
        f"Peak control: assumes a 10% to 20% cut in {'billed' if pf_adj else 'recorded'} demand in every month; the ratchet and "
        "minimum billing demand are those entered by the preparer or inferred from the bills (check the rate schedule).")


def _inventory_kwh(inv, *words):
    """Yearly kWh for the inventory rows whose end_use contains one of `words`:
    qty x watts x hours_per_day x days_per_year / 1000 (nameplate x hours, so an upper bound on real load).
    inv is the facility inventory table (end_use, qty, watts, hours_per_day, days_per_year) or None."""
    if inv is None or not hasattr(inv, "columns") or not len(inv) or "end_use" not in inv.columns:
        return 0.0
    n = lambda c: pd.to_numeric(inv[c], errors="coerce") if c in inv.columns else pd.Series(np.nan, index=inv.index)
    rows = inv["end_use"].astype(str).str.lower().apply(lambda x: any(w in x for w in words))
    kwh = (n("qty") * n("watts") * n("hours_per_day") * n("days_per_year") / 1000)[rows].sum()
    return float(kwh) if pd.notna(kwh) else 0.0


def _inv_sentence(inv_kwh, units_year, saving_lo, saving_hi, v, what):
    """Second figure for an efficiency action, from the preparer's own equipment list."""
    return (f" Your equipment list gives {inv_kwh:,.0f} kWh a year for {what} ({inv_kwh / units_year:.0%} of units; rated watts "
            f"x hours, so likely an upper bound). On that basis the saving would be {saving_lo:,.0f} to {saving_hi:,.0f} units "
            f"a year, worth {saving_lo * v:,.0f} to {saving_hi * v:,.0f}. The figure counted above uses the typical share; "
            "sub-metering decides which is closer.")


# ---------------------------- efficiency measures (assumed shares) ---------------
def _efficiency(res, df, p, tv, unit, add_):
    def add(*a, **k):                       # these rest on typical load shares, not on the bills
        return add_(*a, basis="assumed", **k)
    if tv.empty:
        return
    u = res["usage"]
    units_year = float(res.get("annual_units") or float(u["units"].mean()) * 12)
    ann_n = int(res.get("annual_months") or 12)
    suffix = f"; yearly units scaled up from {ann_n} month(s)" if ann_n < 12 else ""
    ex = res["kpi"].get("solar")
    scale = 1.0
    if ex and ex.get("billed_kwh") and ex.get("plant_kwh") and ex["plant_kwh"] > ex["billed_kwh"] > 0:
        scale = ex["plant_kwh"] / ex["billed_kwh"]       # billed units are net of the site's own solar
        units_year *= scale
        suffix += (f"; plant load taken as {scale:.2f} x billed units because on-site solar supplies the rest "
                   "(daytime savings may be worth less where solar already covers the load)")
    if units_year < 100000:
        return
    v = float(tv["v_avg"].mean())
    factory = MK.is_factory(p.get("site_type"))
    light = LIGHT if factory else LIGHT_COMM
    entered = ""
    m = p.get("measures")
    if m is not None and len(m):
        entered = " ".join(str(x).lower() for x in m.get("measure", pd.Series(dtype=object)).dropna())

    def has(*words):
        return any(w in entered for w in words)

    def band(share, saving):
        return units_year * share[0] * saving[0], units_year * share[1] * saving[1]

    inv = p.get("inventory")
    made = False
    if factory and p.get("has_compressors") == "Yes" and not has("compress", "air leak"):
        lo_u, hi_u = units_year * AIR["share"][0] * AIR["leak"] * AIR["fix"][0], \
            units_year * AIR["share"][1] * AIR["leak"] * AIR["fix"][1]
        air_kwh = _inventory_kwh(inv, "compress")
        air_inv = (_inv_sentence(air_kwh, units_year, air_kwh * AIR["leak"] * AIR["fix"][0], air_kwh * AIR["leak"] * AIR["fix"][1],
                                 v, "compressed air") if air_kwh > 0 else "")
        add("Find and fix compressed-air leaks",
            f"Compressors typically take {AIR['share'][0]:.0%} to {AIR['share'][1]:.0%} of an industrial site's electricity, and "
            f"about {AIR['leak']:.0%} of the air leaks out of pipes and fittings. A one-day ultrasonic leak survey and "
            f"repairs could save {lo_u:,.0f} to {hi_u:,.0f} units a year. Also lower the pressure setting if the "
            "machines allow it: each 1 bar saves about 6% of compressor power." + air_inv,
            "Low", "annual", lo_u * v, hi_u * v,
            "assumes compressors use 12% to 18% of units; confirm with sub-metering" + suffix, None,
            f"Units a year ({units_year:,.0f}) x compressor share x {AIR['leak']:.0%} leakage x {AIR['fix'][0]:.0%} to "
            f"{AIR['fix'][1]:.0%} recoverable, each unit worth {_r(v)}.", "")
        made = True
    if not has("led", "light"):
        lo_u, hi_u = band(light["share"], light["saving"])
        add("Replace old lighting with LED and add controls",
            f"Lighting is typically {light['share'][0]:.0%} to {light['share'][1]:.0%} of a site's units (check "
            "the actual share by counting fittings), and LED "
            f"fittings with daylight and occupancy controls cut that by {light['saving'][0]:.0%} to "
            f"{light['saving'][1]:.0%}. That is {lo_u:,.0f} to {hi_u:,.0f} units a year. Start with the fittings that "
            "burn more than 10 hours a day.",
            "Low", "annual", lo_u * v, hi_u * v,
            f"assumes lighting uses {light['share'][0]:.0%} to {light['share'][1]:.0%} of units; count the fittings to firm this up" + suffix, None,
            f"Units a year x lighting share x LED saving, each unit worth {_r(v)}.", "")
        made = True
    if factory and p.get("has_motors") == "Yes" and not has("vfd", "motor", "ie3", "drive"):
        lo_u, hi_u = band(MOTOR["share"], MOTOR["saving"])
        mot_kwh = _inventory_kwh(inv, "motor", "pump", "fan", "blower")
        mot_inv = (_inv_sentence(mot_kwh, units_year, mot_kwh * MOTOR["saving"][0], mot_kwh * MOTOR["saving"][1], v,
                                 "motors and pumps") if mot_kwh > 0 else "")
        add("Fit VFDs and IE3 motors on fans, pumps and blowers",
            f"Fans, pumps and blowers typically use {MOTOR['share'][0]:.0%} to {MOTOR['share'][1]:.0%} of an industrial site's "
            f"electricity, and a variable-frequency drive or a high-efficiency motor saves {MOTOR['saving'][0]:.0%} to "
            f"{MOTOR['saving'][1]:.0%} on loads that do not run at full speed all day. That is {lo_u:,.0f} to "
            f"{hi_u:,.0f} units a year. Begin with motors above 15 kW that run throttled or on-off." + mot_inv,
            "Medium", "annual", lo_u * v, hi_u * v,
            "assumes these loads use 15% to 25% of units; confirm with sub-metering" + suffix, None,
            f"Units a year x load share x drive saving, each unit worth {_r(v)}.", "")
        made = True
    if made:
        add("Sub-meter the biggest loads" if not factory else "Sub-meter the three biggest loads",
            ("The estimates above rest on assumed load shares. Fitting energy meters on the compressor room, the "
             "main motor feeders and the lighting circuit for one month replaces those assumptions with measured "
             "numbers and shows which to do first.") if factory else
            ("The lighting estimate rests on an assumed load share. Fitting an energy meter on the lighting circuit "
             "and the largest equipment feeders for one month replaces that assumption with measured numbers."),
            "Low", "none", None, None, "enabler for the savings above; needs a quote for meters", None,
            "No saving is claimed for this action itself.", "")
        res.setdefault("assumptions", []).append(
            "Efficiency measures use assumed shares of site use (" + (f"compressed air {AIR['share'][0]:.0%} to {AIR['share'][1]:.0%}, " if factory else "")
            + f"lighting {light['share'][0]:.0%} to {light['share'][1]:.0%}, fans, pumps and blowers {MOTOR['share'][0]:.0%} to "
            f"{MOTOR['share'][1]:.0%} of units) that have not been measured on this site; each unit saved is valued at {_r(v)}, the all-in "
            "price of an average-hour unit on the bills" + (f", less the {_r(tv['rebate'].max())} consumption rebate a saved unit would lose" if "rebate" in tv.columns and tv["rebate"].max() > 0 else "")
            + (f". Yearly units are scaled up from {ann_n} month(s)" if ann_n < 12 else "")
            + (f". Plant load is {scale:.2f} x the billed units because the site's own solar supplies part of it" if scale > 1 else "")
            + ". Sub-metering replaces these shares with measured values.")


# ------------------------- off-hours (night / weekend) load from the logger -------------------------
def _offhours(res, df, p, tv, unit, add):
    """Quantifies the load that runs outside operating hours, using the logger. Replaces the generic
    'review always-on loads' action, which has no number."""
    lg = (res.get("kpi") or {}).get("logger") or {}
    off = lg.get("off")
    if not off or tv.empty:
        return
    units_year = float(res.get("annual_units") or 0)
    if units_year <= 0:
        return
    v = float(tv["v_avg"].mean())
    kwh = min(off["off_kwh_year"], 0.95 * units_year)
    share = kwh / units_year
    lo_f, hi_f = OFFHOURS_AVOIDABLE
    total_val = kwh * v
    why = (f"The logger shows the load falling only to about {off['off_kw']:.0f} kW {off['off_desc']}, against "
           f"{off['on_kw']:.0f} kW in operating hours. Over a year those off hours use about {kwh:,.0f} kWh, "
           f"{share:.0%} of the {units_year:,.0f} {unit} a year in the bills, worth about {'' if p.get('market', 'India') == 'India' else '$'}{total_val:,.0f} at "
           f"{_r(v)} per unit. Walk the site at night and on the off day with the logger trace and switch off or "
           "idle compressors, fans, pumps, lighting, HVAC and standby equipment that do not need to run. "
           "This overlaps the compressed-air and HVAC actions.")
    detail = (f"Off-hours kW is the mean of the logger readings in the weekly hours whose mean load is below the midpoint "
              f"({off['off_threshold']:.0f} kW) between the low and high load levels; {off['off_hours_week']} such hours a "
              f"week x {off['off_kw']:.1f} kW x {WEEKS_PER_YEAR:.1f} weeks = {off['off_kwh_year']:,.0f} kWh a year, from "
              f"{lg.get('days', 0):.0f} days of logging. Each unit is valued at {_r(v)}, the all-in price of an "
              f"average-hour unit on the bills. Only {lo_f:.0%} to {hi_f:.0%} of it is counted as saving, an assumption "
              "to be replaced by what the night walk-through finds is really needed.")
    add("Cut off-hours load (night and non-operating days)", why, "Low", "annual", total_val * lo_f, total_val * hi_f,
        f"assumes {lo_f:.0%} to {hi_f:.0%} of the {kwh:,.0f} kWh a year used outside operating hours can be switched off; "
        "confirm with a night walk-through", None, detail, "", basis="assumed")
    res["actions"][:] = [a for a in res["actions"] if a["title"] != "Review always-on loads"]
    res["kpi"]["offhours_kwh"] = float(kwh)
    res["kpi"]["offhours_share"] = float(share)
    res["findings"].append(("Needs verification",
                            f"Off-hours load: about {off['off_kw']:.0f} kW {off['off_desc']}, against {off['on_kw']:.0f} kW in "
                            f"operating hours. That is about {kwh:,.0f} kWh a year, {share:.0%} of use, worth about "
                            f"{total_val:,.0f} a year at {_r(v)} per {unit}. Check what runs when the site is closed."))


# ----------------------------------- entry point -----------------------------------
def _check_lighting(res, p):
    m, annual = p.get("measures"), float(res.get("annual_units") or 0)
    if m is None or not len(m) or annual <= 0:
        return
    rows = m[m["measure"].astype(str).str.contains("led|light", case=False)]
    kwh = (
        pd.to_numeric(rows["qty"], errors="coerce") * pd.to_numeric(rows["existing_watts"], errors="coerce")
        * pd.to_numeric(rows["hours_per_day"], errors="coerce")
        * pd.to_numeric(rows["days_per_year"], errors="coerce")).sum() / 1000
    if kwh / annual > 0.35:
        msg = (f"The lighting inputs imply {kwh / annual:.0%} of the site's yearly units. Verify the fitting count, "
               "watts and hours before relying on the lighting or solar savings.")
        res["warnings"].append(msg)
        res["assumptions"].append(msg)


WEEKS_PER_YEAR = 365.25 / 7


def payback_months(a):
    cost, hi = a.get("cost"), a.get("hi")
    return cost / hi * 12 if cost and cost > 0 and hi and hi > 0 else None


def rank_tier(a):
    """0 = quick win (no or modest cost, saving does not hinge on eligibility), 1 = conditional (the low case is zero
    or it depends on eligibility), 2 = long-payback capital (solar and anything slower than LONG_PAYBACK_MONTHS)."""
    t, note = a["title"].lower(), (a.get("note") or "").lower()
    pb = payback_months(a)
    if t.startswith("install about") or "rooftop solar" in t or (pb is not None and pb > LONG_PAYBACK_MONTHS):
        return 2
    if t.startswith("claim the state") or "only if" in note or not (a.get("lo") or 0) > 0:
        return 1
    return 0


def rank_key(a):
    """Annual savings first, quick wins before conditional items before long-payback capital; within a tier the
    bigger saving first. One-off and unquantified actions keep their place after the annual ones."""
    if a["kind"] != "annual" or not a.get("hi"):
        return (ORDER[a["kind"]], 0, 0.0)
    return (0, rank_tier(a), -(a["hi"] or 0))



# ------------------------------- home envelope -------------------------------
def _home(res, p, add):
    """Actions from the home walk-through, the R-value calculator, the rebate-blocker pre-check and the preparer's own
    ranking table. Nothing here is read from a bill. Walk-through items are not valued (a site measurement is needed);
    ranking rows carry the preparer's own cost and saving, shown as indicative."""
    if HC is None:
        return
    A = res["actions"]
    walk = p.get("home_walk") or {}
    rv = p.get("home_rvalue") or {}
    attic = next((x for x in (rv.get("rows") or []) if x.get("component") == "Attic floor"
                  and (x.get("gap_r") or 0) > 0), None)
    text = {k: rec for k, _q, rec in HC.WALK}
    for k, title in HC.WALK_TITLES.items():
        if walk.get(k) != "Yes" and not (k == "attic_low" and attic):
            continue
        why = text[k]
        if k == "attic_low" and attic:
            why += (f" The R-value calculator shows the attic floor short by R-{attic['gap_r']:g}; about "
                    f"{attic.get('add_inches') or 0:g} in of {rv.get('add_material', 'insulation')} would close it.")
        add(title, why, "Low", "none", None, None, "not valued: needs a site measurement or a quote", None,
            "Reported by the preparer from the home walk-through.", "", basis="assumed")
    blockers = p.get("home_blockers") or []
    if blockers:
        add("Clear rebate and insulation blockers first",
            "The pre-check flagged: " + " ".join(b.get("why", b.get("id", "")) for b in blockers),
            "Medium", "none", None, None, "not valued: resolve before booking insulation work or a rebate", None,
            "Reported by the preparer in the home pre-check.", "")
    for row in p.get("home_ranking") or []:
        name = str(row.get("upgrade") or "").strip()
        sav = row.get("annual_saving")
        if not name or sav is None or not sav > 0:
            continue
        cost = float(row.get("cost") or 0)
        reb = min(float(row.get("rebate") or 0), cost)
        net = max(cost - reb, 0.0)
        add(f"Home upgrade: {name}",
            f"The preparer estimates {name.lower()} saves about {sav:,.0f} a year.",
            "Medium", "annual", float(sav), float(sav), "the preparer's own estimate, not from the bills",
            net if net > 0 else None,
            f"Saving and cost are entered by the preparer. Cost {cost:,.0f}" + (f", less a rebate of {reb:,.0f}" if reb else "")
            + (f", net {net:,.0f}." if reb else "."), "", basis="assumed")


def add_recommendations(res, df, p):
    """Adds the specific recommendations to res["actions"] (and res["assumptions"], res["hints"])."""
    A, unit = res["actions"], res["unit"]
    p = {**res["params"], **{k: v for k, v in p.items() if k not in ("energy_rate", "demand_rate", "min_pct", "rebate_rate")}}
    res["assumptions"], res["hints"] = [], []
    if MK.get_market(p.get("market"))["name"] != MK.INDIA:
        rules = USK.infer_billing_rules(df)
        inferred = []
        if not float(p.get("pf_required") or 0) and rules["pf_required"] > 0:
            p["pf_required"] = rules["pf_required"]
            p["_pf_inferred"] = True
            inferred.append(f"minimum power factor {rules['pf_required']:.2f} (billed demand = recorded x "
                            f"{rules['pf_required']:.2f} / power factor in {rules['pf_months']} month(s))")
        if not float(p.get("ratchet_pct") or 0) and rules["ratchet_pct"] > 0:
            p["ratchet_pct"] = rules["ratchet_pct"]
            inferred.append(f"ratchet of {rules['ratchet_pct']:.0f}% of the highest adjusted demand in the previous "
                            "11 months (billed demand held flat while recorded demand was lower)")
        p["_inferred_rules"] = inferred
        if inferred:
            res["assumptions"].append("Rate-schedule terms inferred from the bills, not entered by the preparer: "
                                      + "; ".join(inferred) + ". Confirm them in the rate schedule.")
    tv = tariff_values(df, p, unit)
    t = res["totals"]
    spend_year = float(res.get("annual_spend") or (t["spend"] / t["n_priced"] * 12 if t.get("n_priced") else 0.0))

    def add(title, why, effort, kind, lo, hi, note, cost, detail, caution, tag="CHECK", basis="bill"):
        from_app = "Confirmed from bill" if tag == "OK" else "Needs verification"
        A.append(dict(title=title, why=why, tag=from_app, effort=effort, kind=kind, lo=lo, hi=hi,
                      note=note, cost=cost, basis=basis, detail=(detail + (" " + caution if caution else "")).strip()))

    A[:] = [a for a in A if not a["title"].startswith("Evaluate a ")]       # replaced by the solar action below
    if unit == "kVAh":      # the kVAh action below replaces it; on a kWh bill the action is kept and valued instead
        A[:] = [a for a in A if not (a["title"].startswith("Raise the power factor") and a["kind"] == "none")]
    _solar(res, df, p, tv, unit, spend_year, add)
    _power_factor(res, df, p, tv, unit, add)
    _power_factor_demand(res, df, p, unit)
    if MK.get_market(p.get("market"))["name"] == MK.INDIA:
        _peak(res, df, p, add)
    else:
        _peak_us(res, df, p, add)
        USK.us_actions(res, df, p, add)          # US rules from the DOE/ORNL guide (power factor, ratchet, sales tax)
    _ppd(res, df, p, add)
    _efficiency(res, df, p, tv, unit, add)
    _offhours(res, df, p, tv, unit, add)
    for key, title, why in (
            ("has_hvac", "Review HVAC schedules and setpoints", "Check run hours, setpoints and unit condition against occupancy."),
            ("has_chargers", "Move forklift charging away from the peak", "Log when chargers run and compare with the peak time."),
            ("has_docks", "Check dock door seals and open time", "Open or poorly sealed docks let conditioned air out.")):
        if p.get(key) == "Yes":
            add(title, why, "Low", "none", None, None, "not valued: needs a site measurement", None, "", "")
    _check_lighting(res, p)
    if "grid_support_charge" in df.columns and df["grid_support_charge"].fillna(0).abs().sum() > 0:
        lab = MK.get_market(p.get("market"))["labels"]["grid_support_charge"].lower()
        if not tv.empty and float(tv["rider"].mean()) > 0:
            res["assumptions"].append(f"{lab.capitalize()} are a constant {_r(tv['rider'].mean())} per kWh in every bill, so they "
                                      "are counted in the value of a saved unit.")
        else:
            res["assumptions"].append(f"The {lab} on the bill are not included in the value of a saved unit, because "
                                      "the bill does not say what they are charged on.")
    _home(res, p, add)
    A.sort(key=rank_key)
    return res
