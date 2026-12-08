"""
markets.py - market profiles so the same app can serve India, the United States and anywhere else.

A profile carries everything that differs by market and is NOT a calculation: the currency, how the bill's
line items are named, which demand unit and billing conventions are normal, who the report tells the reader to
consult, what the bill-reading prompt looks for, and which regulatory / programme references apply.

Nothing here invents a tariff number. Where a market has no safe default (solar cost, grid emission factor,
benchmarks) the field is None and the app asks the preparer to enter a sourced value.

Use:
    from markets import get_market, MARKET_NAMES
    m = get_market("United States")
    m["currency"], m["labels"], m["disclaimer"]
"""

import us_knowledge as USK            # US-only rules; markets stays the single switch between markets

INDIA, US, OTHER = "India", "United States", "Other / international"
MARKET_NAMES = [INDIA, US, OTHER]
DEFAULT_MARKET = INDIA

# --- how bill line items are named (keys are the app's internal column names; do not rename the keys) ---
LABELS_INDIA = {
    "fixed_charge": "Fixed charge", "demand_charge": "Demand charge", "wheeling_charge": "Wheeling charge",
    "energy_charge": "Energy charge", "tod_charge": "Time-of-day (TOD) adjustment",
    "fuel_adjustment": "Fuel adjustment (FAC)", "duty_tax": "Electricity duty", "tax_on_sale": "Tax on sale",
    "excess_demand": "Excess demand charge", "tcs": "Tax collected at source",
    "pf_adjustment": "Power factor adjustment", "grid_support_charge": "Grid support charge",
    "incremental_rebate": "Incremental consumption rebate", "bulk_rebate": "Bulk consumption rebate",
    "lf_incentive": "Load factor incentive"}

LABELS_US = {
    "fixed_charge": "Customer / service charge", "demand_charge": "Demand charge",
    "wheeling_charge": "Delivery / distribution charge", "energy_charge": "Energy / supply charge",
    "tod_charge": "Time-of-use adjustment", "fuel_adjustment": "Fuel / purchased-power adjustment",
    "duty_tax": "Franchise fees and utility taxes", "tax_on_sale": "Sales tax",
    "excess_demand": "Demand overage / ratchet charge", "tcs": "Other charges and adjustments",
    "pf_adjustment": "Power factor adjustment", "grid_support_charge": "Riders and surcharges",
    "incremental_rebate": "Usage rebate or credit", "bulk_rebate": "Other rebate or credit",
    "lf_incentive": "Load factor incentive"}

LABELS_OTHER = {
    "fixed_charge": "Fixed / service charge", "demand_charge": "Demand / capacity charge",
    "wheeling_charge": "Network / delivery charge", "energy_charge": "Energy charge",
    "tod_charge": "Time-of-use adjustment", "fuel_adjustment": "Fuel / energy cost adjustment",
    "duty_tax": "Duties and levies", "tax_on_sale": "Sales tax / VAT",
    "excess_demand": "Excess demand charge", "tcs": "Other charges and adjustments",
    "pf_adjustment": "Power factor adjustment", "grid_support_charge": "Riders and surcharges",
    "incremental_rebate": "Usage rebate or credit", "bulk_rebate": "Other rebate or credit",
    "lf_incentive": "Load factor incentive"}

_DISC = ("This is a bill-based desk review and not a certified energy audit. Savings, emissions, solar and "
         "payback figures are indicative planning estimates built from the bills supplied and from factors the "
         "preparer entered; they are not guarantees. Items marked 'Needs verification' are indicators, not "
         "conclusions, and must be checked against the original bills, the current {tariff_doc} and, where "
         "needed, {auditor} before any action{filing}. Values were read from the bills by software (and AI where "
         "noted) and may contain errors, so they must be verified against the source bills before this review "
         "is relied on.")

MARKETS = {
    INDIA: dict(
        name=INDIA, code="IN", currency="Rs", demand_unit="kVA", area_unit="sq m",
        labels=LABELS_INDIA, tariff_doc="tariff order",
        auditor="a BEE-accredited energy auditor", filing=" or statutory filing",
        standards="BEE and the Energy Conservation Act framework",
        scope_note="",
        emission_hint="Use the latest grid emission factor published by the Central Electricity Authority (CEA).",
        solar_cost_default=42000.0, solar_cost_note="42,000 per kWp",
        solar_caution=("Check the utility's net-metering or captive rules, roof strength and shading, and what "
                       "happens to Sunday and holiday output, before ordering."),
        net_metering_term="net metering or captive rules",
        site_types=["Factory", "Other (office, commercial, etc.)"],
        suite_title="MSME tools", chat_scope="Indian MSMEs", has_msedcl=True, india_features=True,
        benchmark_body="BEE, sector study or peer",
        peak_term="maximum demand", billing_basis="kVAh or kWh, per the tariff",
    ),
    US: dict(
        name=US, code="US", currency="$", demand_unit="kW", area_unit="sq ft",
        labels=LABELS_US, tariff_doc="rate schedule (tariff) and any applicable riders",
        auditor="a licensed Professional Engineer (PE) or Certified Energy Manager (CEM)",
        filing=", incentive application or regulatory filing",
        standards=("ASHRAE energy-audit levels (Standard 211), ISO 50001, and ENERGY STAR Portfolio Manager "
                   "benchmarking"),
        scope_note=("The scope matches the utility-bill analysis step that opens an ASHRAE-style Level 1 energy "
                    "audit. There was no site walk-through, so it is not a Level 1, 2 or 3 audit."),
        emission_hint=("Use a published grid factor for the site's region, for example the EPA eGRID subregion "
                       "value, or the utility's own factor."),
        solar_cost_default=None, solar_cost_note="not set; enter an installer quote per kW",
        solar_caution=("Check the utility's net-metering or export-credit rules (they differ by state and "
                       "utility, and change), interconnection requirements, roof condition and shading, and "
                       "the incentives and tax treatment available today, before ordering."),
        net_metering_term="net-metering or export-credit rules",
        site_types=["Factory / manufacturing / industrial",
                    "Cold storage / refrigerated warehouse",
                    "Other (office, retail, warehouse, school, healthcare, etc.)"],
        suite_title="Efficiency, carbon and procurement tools", chat_scope="US businesses",
        has_msedcl=False, india_features=False, benchmark_body="ENERGY STAR Portfolio Manager, CBECS or peer data",
        peak_term="peak demand", billing_basis="kWh and kW",
    ),
    OTHER: dict(
        name=OTHER, code="XX", currency="", demand_unit="kW", area_unit="sq m",
        labels=LABELS_OTHER, tariff_doc="tariff or rate schedule",
        auditor="a qualified, accredited energy auditor in your jurisdiction", filing=" or regulatory filing",
        standards="ISO 50001 (energy management) and ISO 50002 (energy audits)",
        scope_note="",
        emission_hint="Use the latest grid emission factor published by your national grid or energy authority.",
        solar_cost_default=None, solar_cost_note="not set; enter an installer quote per kWp",
        solar_caution=("Check the utility's net-metering or export rules, roof condition and shading, and the "
                       "incentives available locally, before ordering."),
        net_metering_term="net-metering or export rules",
        site_types=["Factory / manufacturing / industrial", "Cold storage / refrigerated warehouse",
                    "Other (office, commercial, etc.)"],
        suite_title="Efficiency, carbon and procurement tools", chat_scope="businesses worldwide",
        has_msedcl=False, india_features=False, benchmark_body="a published benchmark or peer data",
        peak_term="peak demand", billing_basis="kWh (kVAh where the tariff uses it)",
    ),
}


def get_market(name=None):
    """Profile for a market name or code. Unknown or empty names give the default (India)."""
    n = str(name or "").strip().lower()
    for m in MARKETS.values():
        if n in (m["name"].lower(), m["code"].lower()):
            return m
    if n in ("us", "usa", "united states of america", "u.s."):
        return MARKETS[US]
    if n.startswith("other") or n in ("global", "international"):
        return MARKETS[OTHER]
    return MARKETS[DEFAULT_MARKET]


def disclaimer(market):
    m = get_market(market)
    return _DISC.format(tariff_doc=m["tariff_doc"], auditor=m["auditor"], filing=m["filing"])


def apply_labels(label_dict, market):
    """Rewrite the app's LABEL dict in place for the market (keeps every key)."""
    label_dict.update(get_market(market)["labels"])
    return label_dict


def is_cold_storage(site_type):
    s = str(site_type or "").lower()
    return s.startswith("cold") or "refriger" in s


def is_factory(site_type):
    s = str(site_type or "factory").lower()
    return s.startswith(("fact", "manuf", "indust"))


# --------------------- bill-reading prompts for markets other than India ---------------------
# The JSON keys deliberately reuse the app's column names, so every downstream calculation works unchanged.
_COMMON_RULES = """Rules: use null for anything not printed on the bill. Plain numbers only, no commas or currency
symbols. Put each charge in its OWN field. Credits, rebates and refunds are NEGATIVE numbers, except
subsidy_rebate, which is positive when it reduces the bill. pf_adjustment is positive for a penalty and negative
for a credit. "month" is the YYYY-MM of the service (consumption) period, not the bill date. If the bill shows
several meters or accounts, give the totals for the electricity service. "kwh" is the total billed energy in kWh;
where the bill nets solar against use, give the net billed kWh and also the solar fields. If the bill is not an
electricity bill, return {"current": {}, "history": []}. Copy printed values only; never calculate or guess.
Do NOT include names, addresses, phone numbers, or account, meter or service-point numbers."""

US_READER_PROMPT = """You are reading a United States commercial or industrial electricity bill. Return ONLY JSON in this shape:
{
 "current": {
  "month": "YYYY-MM", "kwh": number,
  "total_current_charges": number, "amount_payable": number,
  "fixed_charge": number,
  "energy_charge": number,
  "demand_charge": number,
  "wheeling_charge": number,
  "tod_charge": number,
  "fuel_adjustment": number,
  "grid_support_charge": number,
  "duty_tax": number, "tax_on_sale": number, "ed_pct": number,
  "excess_demand": number, "pf_adjustment": number, "tcs": number,
  "subsidy_rebate": number, "incremental_rebate": number, "bulk_rebate": number,
  "max_demand": number, "billed_demand": number, "contract_demand": number,
  "demand_unit": "kW or kVA", "demand_rate": number, "energy_rate": number,
  "min_billing_pct": number, "power_factor": number, "tariff_category": "rate schedule name as printed",
  "on_peak_kwh": number, "mid_peak_kwh": number, "off_peak_kwh": number,
  "on_peak_rate": number, "mid_peak_rate": number, "off_peak_rate": number, "on_peak_kw": number,
  "solar_capacity_kw": number, "solar_gen_kwh": number, "export_kwh": number, "import_kwh": number
 },
 "history": [{"month": "YYYY-MM", "kwh": number, "max_demand": number, "amount_payable": number}]
}
Field guide: fixed_charge = customer, service, basic or facilities charge. energy_charge = supply / generation /
commodity energy charges (all tiers and periods added). demand_charge = all charges billed per kW or kVA of demand
(facilities, distribution or generation demand charges added). wheeling_charge = delivery, distribution or
transmission charges billed per kWh. tod_charge = a separate time-of-use adjustment, only if printed as its own line.
fuel_adjustment = fuel, purchased-power or energy-cost adjustment clauses. grid_support_charge = riders,
surcharges, system-benefit, public-purpose and similar line items added together. duty_tax = franchise fees, gross
receipts and utility taxes. tax_on_sale = sales tax. ed_pct = the combined tax percentage if printed. excess_demand
= demand overage or ratchet charges. max_demand = the metered (recorded) peak demand for the period; billed_demand =
the demand the bill actually charges for, which can be higher because of a ratchet or minimum. demand_rate =
the per-kW (or per-kVA) monthly demand price; energy_rate = the average or first-block energy price per kWh.
min_billing_pct = a minimum billing demand as a percent, only if the bill states one. on_peak/mid_peak/off_peak
fields are the kWh, price per kWh and the demand (kW) in each time-of-use period when the bill splits them.
Solar fields come from net-metering or export-credit sections; use null if the bill has none.
""" + _COMMON_RULES

GLOBAL_READER_PROMPT = US_READER_PROMPT.replace("United States commercial or industrial", "commercial or industrial") \
    .replace('"kwh": number,', '"kwh": number, "kvah": number,', 1) \
    .replace("If the bill is not an", "If the bill bills energy on kVAh, put the kVAh in \"kvah\". If the bill is not an", 1)


US_READER_PROMPT = US_READER_PROMPT + "\n" + USK.US_READER_RULES      # added AFTER the global prompt is derived


def reader_prompt(market, india_prompt):
    m = get_market(market)["name"]
    return india_prompt if m == INDIA else (US_READER_PROMPT if m == US else GLOBAL_READER_PROMPT)


def history_prompt(market, india_prompt):
    if get_market(market)["name"] == INDIA:
        return india_prompt
    return ("This is an electricity bill. Read ONLY its usage history chart or table and return ONLY JSON:\n"
            '{"history": [{"month": "YYYY-MM", "kwh": number, "max_demand": number, "amount_payable": number}]}\n'
            "Use the printed numbers. Where the demand is not printed, use null (do not estimate it from a bar). "
            "Months run oldest to newest and end with the bill month. Use null where unreadable. "
            "Do NOT include names, addresses, or account or meter numbers.")


# ------------------------------- CSV template for manual entry -------------------------------
def csv_template(market):
    """Header row and one example row, so a preparer can key bills in by hand or paste from a spreadsheet."""
    m = get_market(market)["name"]
    if m == INDIA:
        cols = ["month", "kvah", "kwh", "amount_payable", "max_demand", "contract_demand", "power_factor"]
        ex = ["2025-03", 120000, 118000, 1250000, 380, 400, 0.98]
    else:
        cols = ["month", "kwh", "amount_payable", "max_demand", "billed_demand", "demand_rate", "energy_rate",
                "energy_charge", "demand_charge", "fixed_charge", "wheeling_charge", "fuel_adjustment",
                "grid_support_charge", "duty_tax", "power_factor", "on_peak_kwh", "off_peak_kwh",
                "on_peak_rate", "off_peak_rate", "demand_unit"]
        ex = ["2025-03", 90000, 11800, 310, 310, 14.5, 0.072, 6480, 4495, 120, 0, 0, 0, 0, 0.96,
              None, None, None, None, "kW"]
    return cols, ex
