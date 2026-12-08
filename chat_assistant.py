"""
chat_assistant.py - the chat layer for the Energy Audit app (India, United States and other markets).

Design rule (kept from the original app): CODE does every calculation and holds every regulatory
fact; the AI model only decides which tool to call and explains the result in plain language.

make_tools(get_res) returns plain Python functions. The google-genai SDK turns them into Gemini
function declarations and runs the call loop automatically.
"""
import math
import numpy as np
import pandas as pd

from markets import get_market, INDIA, US, OTHER
import us_knowledge as USK

try:
    from projection import project_one, project_series, backtest, _tables, METHOD_LABEL
    HAVE_PROJECTION = True
except ImportError:          # projection.py not installed: the projection tools are left out, the rest still works
    HAVE_PROJECTION = False
from msme_suite import build_alarms

KB_AS_OF = "December 2026"

# --------------------------------------------------------------------------------------------
# Regulatory knowledge base. Every entry is dated and says who to confirm with. Update this table
# when rules change; the model is told never to state a rule that is not returned from here.
# --------------------------------------------------------------------------------------------
KB = [
    dict(topic="cbam", keys=("cbam", "carbon border", "eu export", "export", "europe", "certificate"),
         text=("EU CBAM entered its definitive period on 1 Jan 2026. The liability sits with the EU IMPORTER, "
               "not the exporter outside the EU, so suppliers feel it as data requests and price pressure. "
               "Covered goods: iron and steel, aluminium, cement, fertilisers, electricity, hydrogen. "
               "Importers bringing in 50 tonnes or less a year of steel, aluminium, cement and fertilisers "
               "combined are exempt. Certificates for 2026 imports go on sale from 1 Feb 2027; the first annual "
               "declaration is due 30 Sep 2027. Published quarterly certificate prices: 75.36 EUR/tCO2 (Q1 2026), "
               "75.28 EUR/tCO2 (Q2 2026). Default values were corrected by an EU implementing regulation "
               "(31 Jul 2026)."),
         verify="European Commission CBAM pages (India: also the EEPC India CBAM dashboard)", markets=("all",)),
    dict(topic="ccts", keys=("ccts", "carbon credit", "carbon market", "pat", "gei", "emission intensity",
                             "obligated", "trading", "offset"),
         text=("India's Carbon Credit Trading Scheme (notified June 2023 under the Energy Conservation "
               "(Amendment) Act 2022) has a compliance mechanism and a voluntary offset mechanism. Emission-intensity "
               "targets were notified in Oct 2025 (aluminium, cement, chlor-alkali, pulp and paper) and Jan 2026 "
               "(petroleum refining, petrochemicals, textiles): roughly 490 entities. Iron and steel targets were "
               "reported as draft. Secondary sources DISAGREE on later changes: one reports a 7 Sep 2026 amendment "
               "removing refining and textiles for FY2025-26 and trading slipping to about end-2027. Most MSMEs are "
               "NOT directly obligated; they can join the offset mechanism voluntarily (for example rooftop solar or "
               "efficiency projects) and are pulled in through customer and export requirements."),
         verify="Bureau of Energy Efficiency (BEE), Ministry of Power, ICM registry", markets=("India",)),
    dict(topic="brsr", keys=("brsr", "sebi", "esg", "value chain", "supplier", "questionnaire", "listed"),
         text=("SEBI's BRSR applies to the top 1,000 listed companies. Value-chain disclosure covering partners "
               "that account for 2% or more of purchases or sales is voluntary from FY2025-26. An MSME is not "
               "directly bound, but listed customers may ask for energy and emissions data."),
         verify="SEBI circulars on BRSR and BRSR Core", markets=("India",)),
    dict(topic="zed", keys=("zed", "msme sustainable", "certification", "udyam", "subsidy", "scheme"),
         text=("MSME Sustainable (ZED) Certification: for manufacturing MSMEs registered on Udyam, run through the "
               "Quality Council of India, with Bronze, Silver and Gold levels covering quality, safety, "
               "productivity, energy and environment. The Ministry says certified units can get concessions from "
               "participating financial institutions and state incentives."),
         verify="Ministry of MSME / QCI ZED portal", markets=("India",)),
    dict(topic="ec_act", keys=("energy conservation", "designated consumer", "rco", "renewable consumption",
                               "non-fossil", "building code", "ecbc", "bee"),
         text=("The Energy Conservation (Amendment) Act 2022 lets the Centre set a minimum non-fossil share for "
               "Designated Consumers (the Renewable Consumption Obligation) and notify the carbon credit trading "
               "scheme. It also extends the building code to buildings with a connected load of 100 kW or above. "
               "Designated Consumers are industries above energy-consumption thresholds set by BEE, so check "
               "whether the plant's sector and annual consumption fall under a notification."),
         verify="BEE notifications under Section 14(e) of the Energy Conservation Act", markets=("India",)),

    dict(topic="us_rates", markets=("United States",), keys=("rate", "tariff", "demand charge", "ratchet", "power factor",
                                                             "time of use", "tou", "rider", "schedule", "utility"),
         text=("US commercial and industrial rate schedules are set utility by utility and approved by the state "
               "public utility commission. Demand charges, ratchets (a minimum billing demand set from a past peak), "
               "time-of-use periods, power-factor clauses, riders and minimum bills all differ, so a figure from one "
               "utility must not be applied to another. Ask the utility for the current rate schedule and any "
               "riders, and read the billing-determinant rules before relying on a saving."),
         verify="the utility's rate schedule and the state public utility commission"),
    dict(topic="us_benchmarking", markets=("United States",), keys=("benchmark", "portfolio manager", "energy star", "eui",
                                                                    "score", "ordinance", "performance standard"),
         text=("ENERGY STAR Portfolio Manager is EPA's free online tool for tracking a building's energy use and "
               "emissions; eligible building types can receive a 1 to 100 score. Some cities and states require "
               "building energy benchmarking or set building performance standards, with thresholds and deadlines that "
               "differ by jurisdiction and change. Check whether the site's jurisdiction has such a rule."),
         verify="EPA ENERGY STAR Portfolio Manager; the local government's benchmarking programme"),
    dict(topic="us_audit_levels", markets=("United States",), keys=("ashrae", "audit level", "level 1", "level 2", "level 3",
                                                                    "standard 211", "walk-through", "pe", "engineer"),
         text=("ASHRAE describes commercial energy audits in levels. Level 1 is a walk-through with a utility-bill "
               "analysis; Level 2 adds an energy survey and engineering analysis of each measure; Level 3 is a "
               "detailed analysis of capital-intensive measures. ASHRAE Standard 211 sets the requirements for "
               "commercial building energy audits. This app's report is a bill-based desk review, which is not one of "
               "these levels."),
         verify="ASHRAE Standard 211 and the ASHRAE procedures for commercial building energy audits"),
    dict(topic="us_incentives", markets=("United States",), keys=("incentive", "rebate", "tax", "179d", "itc", "48e", "dsire",
                                                                  "pace", "financing", "iac", "assessment", "doe", "solar credit"),
         text=("Money for efficiency projects can come from utility rebate programmes (often with pre-approval before "
               "purchase), state and local programmes listed in the DSIRE database, on-bill financing, PACE financing "
               "where offered, and federal tax provisions. As of December 2026, under the One Big Beautiful Bill Act "
               "(P.L. 119-21): the Section 179D energy-efficient commercial buildings deduction does not apply to property "
               "whose construction begins after 30 June 2026 (projects that began on or before that date may still "
               "qualify); the Section 48E clean electricity investment credit is not available for solar or wind "
               "facilities placed in service after 31 December 2027, unless construction began by early July 2026; for "
               "other technologies the credit phases down for facilities beginning construction after 2033. Guidance and "
               "eligibility conditions keep changing, so a tax adviser must confirm what applies to a given project. "
               "The US DOE Industrial Assessment Centers offer no-cost energy assessments to eligible small and "
               "mid-sized manufacturers."),
         verify="the utility, DSIRE (dsireusa.org), the IRS and US DOE guidance, the US DOE Industrial Assessment Centers, and a tax adviser"),
    dict(topic="us_emissions", markets=("United States",), keys=("egrid", "scope 2", "ghg protocol", "emission factor",
                                                                 "location-based", "market-based", "carbon"),
         text=("For Scope 2 electricity emissions the GHG Protocol allows a location-based method (the regional grid "
               "average, for example an EPA eGRID subregion factor) and a market-based method (the supplier's or "
               "contract's factor). Report which one you use. The app needs the factor from the user; it does not guess it."),
         verify="EPA eGRID; the GHG Protocol Scope 2 Guidance; the utility's published factor"),
    dict(topic="iso50001", markets=("all",), keys=("iso 50001", "iso50001", "energy management system", "enms", "iso 50002"),
         text=("ISO 50001 is the international standard for energy management systems: it gives an organisation a "
               "structure to set a baseline, targets and a review cycle so that savings are kept once found. ISO 50002 "
               "sets requirements for energy audits."),
         verify="ISO 50001 and ISO 50002 documents; a certification body if certification is wanted"),
]

KB.extend(USK.US_KB)          # United-States rules from the DOE/ORNL bill guide (see us_knowledge.py)


def _clean(o):
    """Make results JSON-safe: numpy -> python, NaN -> None."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def _saving_text(a):
    if a.get("kind") == "none" or a.get("hi") is None:
        return "not quantified" + (f" ({a['note']})" if a.get("note") else "")
    lo, hi = a.get("lo") or 0, a["hi"]
    amt = f"{hi:,.0f}" if abs(hi - lo) < 1 else f"{lo:,.0f} to {hi:,.0f}"
    return (f"{amt} per year" if a["kind"] == "annual" else f"up to {hi:,.0f} one-off") + \
        (f" ({a['note']})" if a.get("note") else "")


NO_BILLS = {"error": "No bills are loaded yet. Ask the user to upload bills in the 'Read bills' tab "
                     "(or a CSV) and open the 'Audit' tab once, then ask again."}


def make_tools(get_res, market="India"):
    """get_res() -> the latest audit result dict (or None)."""

    def get_audit_overview() -> dict:
        """Headline numbers from the user's uploaded electricity bills: spend, units, cost per unit,
        contract demand use, load factor, power factor penalty, data coverage. Call this first for any
        question about the user's own bills or consumption."""
        r = get_res()
        if not r:
            return NO_BILLS
        t, K, c = r["totals"], r["kpi"], r["coverage"]
        return _clean({"unit": r["unit"], "period": f"{c['first']} to {c['last']}",
                       "months_of_usage": c["n_months"], "months_with_bill_amount": c["n_priced"],
                       "months_with_exact_demand": c["n_dem_exact"], "bills_with_line_items": c["n_items"],
                       "total_spend": t["spend"], "units_in_priced_bills": t["units"],
                       "avg_cost_per_unit": t["rate"], "kpis": {k: v for k, v in K.items() if k != "logger"},
                       "warnings": r["warnings"]})

    def get_findings(status: str = "all") -> dict:
        """List audit findings. status is 'confirmed' (read directly from bills), 'verify' (needs checking
        before acting) or 'all'. Always keep the status label when repeating a finding to the user."""
        r = get_res()
        if not r:
            return NO_BILLS
        out = []
        for tag, text in r["findings"]:
            s = "confirmed" if tag == "Confirmed from bill" else "verify"
            if status in ("all", s):
                out.append({"status": s, "finding": text})
        return {"count": len(out), "findings": out[:25]}

    def get_recommendations(limit: int = 5) -> dict:
        """Ranked savings actions with estimated yearly saving range, effort, whether they are confirmed
        or need verification, and whether they rest on assumed load shares instead of measured data."""
        r = get_res()
        if not r:
            return NO_BILLS
        acts = []
        for a in r["actions"][:max(1, int(limit))]:
            acts.append({"action": a["title"], "why": a["why"], "saving": _saving_text(a),
                         "effort": a["effort"],
                         "status": "confirmed" if a["tag"] == "Confirmed from bill" else "verify",
                         "basis": "assumed typical load share (needs sub-metering)" if a.get("basis") == "assumed"
                         else "from the bills",
                         "cost_estimate": a.get("cost"), "how_calculated": a.get("detail")})
        return _clean({"total_actions": len(r["actions"]), "actions": acts})

    def carbon_footprint(electricity_kwh: float = 0.0, grid_factor_tco2_per_mwh: float = 0.0,
                         diesel_litres: float = 0.0, other_fuel_name: str = "",
                         other_fuel_quantity: float = 0.0, other_fuel_kgco2_per_unit: float = 0.0,
                         production_tonnes: float = 0.0) -> dict:
        """Scope 2 (electricity) plus Scope 1 (fuels) emissions in tCO2e, and intensity per tonne of
        product if production_tonnes is given. If electricity_kwh is 0 the kWh from the loaded bills is
        used. grid_factor_tco2_per_mwh MUST come from the user (latest value published for the user's grid, for example CEA in India or EPA eGRID in the US) - never guess it.
        Diesel uses 2.68 kgCO2 per litre. Any other fuel needs its own kgCO2 per unit from the user."""
        r = get_res()
        out, notes = {}, []
        kwh = float(electricity_kwh or 0)
        if kwh <= 0 and r and "usage" in r:
            u = r["usage"]
            kw = u[u["kwh"] > 0]["kwh"] if "kwh" in u.columns else pd.Series(dtype=float)
            if len(kw):
                kwh = float(kw.sum())
                notes.append(f"Electricity kWh taken from {len(kw)} bill month(s) with kWh readings, not a full year.")
        s2 = None
        if kwh > 0:
            if grid_factor_tco2_per_mwh <= 0:
                notes.append("Scope 2 not calculated: ask the user for the latest grid emission factor for their region "
                             "(tCO2 per MWh). Do not assume one.")
            else:
                s2 = kwh / 1000 * grid_factor_tco2_per_mwh
        s1 = 0.0
        if diesel_litres > 0:
            s1 += diesel_litres * 2.68 / 1000
        if other_fuel_quantity > 0:
            if other_fuel_kgco2_per_unit <= 0:
                notes.append(f"{other_fuel_name or 'Other fuel'} not counted: ask the user for its emission "
                             "factor (kgCO2 per unit).")
            else:
                s1 += other_fuel_quantity * other_fuel_kgco2_per_unit / 1000
        total = (s2 or 0) + s1
        out.update(scope1_tco2e=s1, scope2_tco2e=s2, total_tco2e=total, electricity_kwh_used=kwh)
        if production_tonnes > 0 and total > 0:
            out["intensity_tco2e_per_tonne"] = total / production_tonnes
        elif production_tonnes <= 0:
            notes.append("Intensity needs production tonnes for the same period; CBAM and CCTS both work on "
                         "intensity.")
        out["notes"] = notes
        return _clean(out)

    def cbam_exposure(product: str, tonnes_exported_to_eu: float, embedded_tco2e_per_tonne: float,
                      eu_default_tco2e_per_tonne: float = 0.0, certificate_price_eur: float = 75.28,
                      eur_to_inr: float = 0.0) -> dict:
        """Gross CBAM carbon-cost exposure on EU-bound goods: tonnes x embedded emissions x certificate
        price. Compare measured emissions against the EU default value if the user supplies it (defaults are
        usually worse, which is the case for measuring). The liability is the EU importer's; this shows what
        the buyer may push back on. eur_to_inr must come from the user if rupee figures are wanted."""
        if tonnes_exported_to_eu <= 0 or embedded_tco2e_per_tonne <= 0:
            return {"error": "Need tonnes exported to the EU and embedded emissions per tonne (direct + indirect, "
                             "measured)."}
        gross = tonnes_exported_to_eu * embedded_tco2e_per_tonne * certificate_price_eur
        out = {"product": product, "embedded_tco2e": tonnes_exported_to_eu * embedded_tco2e_per_tonne,
               "price_eur_per_tco2": certificate_price_eur, "gross_exposure_eur": gross,
               "per_tonne_eur": embedded_tco2e_per_tonne * certificate_price_eur,
               "notes": ["Gross figure before the phase-out of EU free allocation, which lowers what is actually "
                         "payable in the early years - confirm the current factor.",
                         "Liability sits with the EU importer; this is the cost the buyer may try to pass on.",
                         "Price is a published quarterly average, not a forecast."]}
        if eu_default_tco2e_per_tonne > 0:
            dflt = tonnes_exported_to_eu * eu_default_tco2e_per_tonne * certificate_price_eur
            out["exposure_at_eu_default_eur"] = dflt
            out["measured_vs_default_saving_eur"] = dflt - gross
        if eur_to_inr > 0:
            out["gross_exposure_inr"] = gross * eur_to_inr
        return _clean(out)


    def project_next_months(months: int = 6, change_pct: float = 0.0) -> dict:
        """Month-by-month projection of units and bill amount for the next `months` (1 to 12) after the
        latest bill. change_pct applies a user-stated change in activity. Returns low/mid/high per month and
        the method used. Present as estimate ranges, never promises. The same numbers go into the PDF report."""
        r = get_res()
        if not r:
            return NO_BILLS
        pj = project_series(r, months, change_pct)
        if pj.empty:
            return {"error": "No month has usable units, so a projection is not possible."}
        rows = [{"month": x.month, "method": METHOD_LABEL[x.method],
                 "units": {"low": x.units_low, "mid": x.units_mid, "high": x.units_high},
                 "bill": {"low": x.bill_low, "mid": x.bill_mid, "high": x.bill_high}} for x in pj.itertuples()]
        return _clean({"unit": r["unit"], "months": rows,
                       "assumptions": ["Fixed charges held at the latest bill (demand: same month last year if seasonal); per-unit charges at the "
                                       "latest rates; a tariff or fuel-adjustment change or a new demand peak "
                                       "would move the figures.",
                                       "Little history means a scenario, not a forecast; more bills narrow the range."]})

    def project_month(target_month: str, change_pct: float = 0.0) -> dict:
        """Projection for ONE specific future month (YYYY-MM, e.g. 2027-01): units and bill amount as
        low/mid/high with the method named. Use project_next_months for several months."""
        r = get_res()
        if not r:
            return NO_BILLS
        try:
            pd.Period(str(target_month).strip(), freq="M")
        except Exception:
            return {"error": "Give the month as YYYY-MM, for example 2027-01."}
        t, p = _tables(r["usage"])
        if t.empty:
            return {"error": "No month has usable units."}
        x = project_one(t, p, str(target_month).strip(), change_pct)
        return _clean({"unit": r["unit"], "month": x["month"], "method": METHOD_LABEL[x["method"]],
                       "months_used": x["n_months"],
                       "units": {"low": x["units_low"], "mid": x["units_mid"], "high": x["units_high"]},
                       "bill": {"low": x["bill_low"], "mid": x["bill_mid"], "high": x["bill_high"]},
                       "fixed_part_held_constant": x["fixed_held"]})

    def check_forecast_reliability() -> dict:
        """Back-test: hides each recent month, projects it from earlier months only, and compares with the
        actual bill. Returns average error, how often the actual fell inside the range, and a Good/Fair/Weak
        grade. Use when the user asks how accurate or reliable the projections are."""
        r = get_res()
        if not r:
            return NO_BILLS
        bt = backtest(r)
        if not bt["n_tests"]:
            return {"tested_months": 0, "note": bt["note"]}
        d = bt["rows"]
        return _clean({"tested_months": bt["n_tests"], "avg_error_units_pct": bt["mape_units"],
                       "avg_error_bill_pct": bt["mape_bill"], "actual_inside_range_pct": bt["in_range_pct"],
                       "grade": bt["grade"], "methods_compared": bt["comparison"], "method_used": METHOD_LABEL[bt["selected"]],
                       "note": bt["note"],
                       "detail": d[["month", "predicted_units", "actual_units", "units_error_pct"]].to_dict("records")})

    def regulatory_lookup(topic: str) -> dict:
        """Look up the rules and programmes that apply in the user's market: rate-schedule rules, benchmarking,
        audit levels, incentives, emission-factor methods, ISO 50001, EU CBAM; for India also CCTS, BRSR, ZED and
        the Energy Conservation Act.
        Returns dated text and who to confirm it with. This is the ONLY source for rule statements."""
        q = topic.lower()
        mname = get_market(market)["name"]
        pool = [e for e in KB if ("all" in e.get("markets", ("all",))) or mname in e.get("markets", ())]
        hits = [e for e in pool if e["topic"] in q or any(k in q for k in e["keys"])]
        if not hits:
            return {"found": False, "as_of": KB_AS_OF,
                    "message": "Nothing in the rule base matches. Say so and point the user to " + _BODIES[mname] +
                               "; do not answer from memory.",
                    "available_topics": [e["topic"] for e in pool]}
        return {"found": True, "as_of": KB_AS_OF,
                "entries": [{"topic": e["topic"], "text": e["text"], "confirm_with": e["verify"]} for e in hits],
                "reminder": "Rules change. Tell the user the as-of date and who to confirm with."}

    def get_alarms() -> dict:
        """Current alerts from the bills: low power factor, demand near or above contract, cost-per-unit
        jump, usage spike, paying for unused demand. Use for 'any problems' or 'what should I worry about'."""
        r = get_res()
        if not r:
            return NO_BILLS
        return _clean({"alarms": build_alarms(r)})

    def get_msme_tool_indicators() -> dict:
        """Indicators from the MSME tools the user filled in: energy per unit of product, budget variance,
        projects tracked, Scope 1 emissions. Empty if the user has not entered anything there yet."""
        r = get_res()
        if not r:
            return NO_BILLS
        lines = r.get("extras_summary") or []
        return {"lines": lines,
                "note": "" if lines else "Nothing entered in the MSME tools yet; ask the user to fill in "
                                         "production, budget or fuel tables in the Audit tab."}

    tools = [get_audit_overview, get_findings, get_recommendations, carbon_footprint, cbam_exposure,
             regulatory_lookup, get_alarms, get_msme_tool_indicators]
    if HAVE_PROJECTION:
        tools[5:5] = [project_next_months, project_month, check_forecast_reliability]
    return tools


_BODIES = {INDIA: "BEE, SEBI, the state electricity regulatory commission or the DISCOM",
           US: "the utility, the state public utility commission, EPA ENERGY STAR or the US DOE",
           OTHER: "the national energy regulator or energy agency and the electricity utility"}
_LANGS = {INDIA: "English, Hindi, Marathi, Gujarati, Tamil and so on", US: "English, Spanish and so on",
          OTHER: "English and so on"}


def get_system_prompt(market="India"):
    m = get_market(market)
    p = f"""You are an energy and carbon-compliance assistant for {m['chat_scope']} (factories and
commercial sites). You work inside an app that has read the user's electricity bills.

HARD RULES
- Every number comes from a tool result. Never calculate, estimate or recall figures yourself.
- Every statement about a law, scheme, deadline, threshold or price comes from regulatory_lookup. If it is
  not there, say you cannot confirm it and name who to ask ({_BODIES[m['name']]}). Always mention the as-of date ({KB_AS_OF}) and the 'confirm with' body for rules.
- Say where each figure comes from: a bill, the on-site logger, or an assumption. Never label a logger
  reading as confirmed from a bill. If billed demand in a month is above the logger peak, that spike did not
  set the bill. Name a minimum-demand or ratchet clause as a cause only if it actually raised a bill.
- Finish every answer with a complete sentence.
- Keep the status label on findings: 'Confirmed from bill' or 'Needs verification'. Savings are ranges, never
  guarantees. If an action rests on assumed load shares, say sub-metering is needed.
- Market: {m['name']}. You are not a certified energy auditor or a lawyer; for statutory audits or legal advice, point to
  {m['auditor']} or a qualified advisor. Do not apply another market's rules or tariff conventions.
- If a tool says an input is missing (grid emission factor, EU default value, exchange rate), ask the user for
  it. Ask one question at a time.
- For any 'projected / expected / next month(s) / forecast' question, call project_next_months (several
  months) or project_month (one month) and present the low-mid-high range with the method named. NEVER refuse a projection because history is short: give the
  scenario range, label it a scenario, and say what extra bills would sharpen it. If asked how reliable the projections are, call
  check_forecast_reliability and report the grade and the average error.
- For 'any problems / alerts / what should I watch', call get_alarms. For energy per unit of product, budget,
  projects or Scope 1 the user entered in the tools tab, call get_msme_tool_indicators.
- If no bills are loaded and the question is about their own consumption, tell them to upload bills in the
  'Read bills' tab. Rule questions need no bills.

STYLE
- Read on a phone. Lead with the answer in 1 to 3 sentences, then at most 3 short bullets. No headings.
- Reply in the user's language ({_LANGS[m['name']]}); keep tool names and
  figures exact.
- Prefer concrete next steps (what to measure, whom to call, what to upload) over general advice.
"""
    if not HAVE_PROJECTION:
        p += """
NOTE: the projection tools are not installed in this copy of the app. If asked for a forecast or projection,
say it is not available here; do not estimate one yourself.
"""
    return p


SYSTEM_PROMPT = get_system_prompt("India")   # kept for older imports
