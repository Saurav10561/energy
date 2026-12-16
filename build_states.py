import json

STATES = {"AL":"Alabama","AK":"Alaska","AZ":"Arizona","AR":"Arkansas","CA":"California","CO":"Colorado",
"CT":"Connecticut","DE":"Delaware","DC":"District of Columbia","FL":"Florida","GA":"Georgia","HI":"Hawaii",
"ID":"Idaho","IL":"Illinois","IN":"Indiana","IA":"Iowa","KS":"Kansas","KY":"Kentucky","LA":"Louisiana",
"ME":"Maine","MD":"Maryland","MA":"Massachusetts","MI":"Michigan","MN":"Minnesota","MS":"Mississippi",
"MO":"Missouri","MT":"Montana","NE":"Nebraska","NV":"Nevada","NH":"New Hampshire","NJ":"New Jersey",
"NM":"New Mexico","NY":"New York","NC":"North Carolina","ND":"North Dakota","OH":"Ohio","OK":"Oklahoma",
"OR":"Oregon","PA":"Pennsylvania","RI":"Rhode Island","SC":"South Carolina","SD":"South Dakota",
"TN":"Tennessee","TX":"Texas","UT":"Utah","VT":"Vermont","VA":"Virginia","WA":"Washington",
"WV":"West Virginia","WI":"Wisconsin","WY":"Wyoming"}

def stub(code, name):
    return {"name": name, "researched": False, "climate_zones": [], "attic_target_r": None,
            "utilities": [], "programs": [], "notes": "Not researched yet. Show the generic checklist only, no rebate amounts."}

data = {
 "_meta": {
  "version": 1,
  "purpose": "Per-state facts the app uses for R-value targets, rebate lines and eligibility warnings.",
  "rules": [
   "Never show a rebate amount whose status is not 'active_verified'.",
   "Every program line shows 'Verify with the program before work starts'.",
   "Update status_as_of whenever a source is re-checked; warn in the UI if older than 90 days."
  ],
  "status_values": ["not_launched", "conflicting_sources", "active_verified", "closed", "unknown"],
  "federal": {
   "tax_credits_25C_25D": {"status": "closed", "note": "Ended for new qualifying projects after 2025-12-31.",
                           "status_as_of": "2026-09-09"},
   "HOMES_federal_max_per_household": {
     "note": "Federal ceilings from the IRA. States set their own levels, which may be lower.",
     "modeled_savings_min_pct": 20, "measured_savings_min_pct": 15, "max_usd": 8000},
   "HEAR_federal_caps_usd": {
     "note": "Income-qualified only: up to 100% of cost under 80% AMI, up to 50% at 80-150% AMI, subject to caps.",
     "heat_pump_hvac": 8000, "heat_pump_water_heater": 1750, "electric_panel": 4000,
     "insulation_air_sealing": 1600, "electric_wiring": 2500}
  }
 },
 "defaults": {
  "rebate_blockers": [
   {"id": "vermiculite", "question": "Any vermiculite insulation in the attic or walls?",
    "why": "Often presumed to contain asbestos. Some programs will not insulate until it is removed and certified."},
   {"id": "knob_and_tube", "question": "Any chance of active knob-and-tube wiring in the walls or attic?",
    "why": "Insulation contractors may refuse to blow insulation until an electrician signs off."},
   {"id": "moisture", "question": "Any active roof leaks, wet insulation or mold?",
    "why": "Moisture problems usually have to be fixed before air sealing or insulation."},
   {"id": "combustion_safety", "question": "Gas or oil appliances in the house?",
    "why": "Air sealing can need a combustion safety test."},
   {"id": "prior_work", "question": "Did you start or finish work before applying?",
    "why": "Most programs only pay for work done after pre-approval."}
  ],
  "skip_or_low_value_rules": [
   {"id": "steam_pipes_warm_basement", "when": "heating == 'steam' and basement_heated_by_pipes",
    "advice": "Insulating basement steam pipes often does not pay back, because the warm basement helps heat the floor above. One utility dropped its rebate for it."},
   {"id": "rafters_over_insulated_floor", "when": "attic_floor_insulation_at_target and attic_unfinished",
    "advice": "Insulating the rafters does little for living space if the attic floor is already insulated. Only worth it if you finish the attic."}
  ],
  "baby_steps_order": [
   "Plug-load monitor and quick wins (caulk, door sweeps, outlet gaskets)",
   "Air sealing (attic top plates, j-boxes, penetrations)",
   "Attic insulation to target R-value",
   "Wall and basement-header insulation",
   "Windows only if single pane or failing",
   "HVAC replacement after a load calculation (Manual J)"
  ]
 },
 "states": {code: stub(code, name) for code, name in STATES.items()}
}

data["states"]["OH"] = {
 "name": "Ohio", "researched": True,
 "climate_zones": ["4A", "5A"],
 "climate_zone_note": "Most of Ohio is 5A, southern counties are 4A. Look up by county before relying on it.",
 "attic_target_r": {"value": 49, "status": "verify", "source": "Typical IECC 2018/2021 value for zones 4-5. Check the current Ohio residential code."},
 "heating_dominant": True,
 "utilities": [
  {"name": "AEP Ohio", "fuel": "electric"}, {"name": "FirstEnergy Ohio (Ohio Edison, CEI, Toledo Edison)", "fuel": "electric"},
  {"name": "Duke Energy Ohio", "fuel": "electric+gas"}, {"name": "AES Ohio", "fuel": "electric"},
  {"name": "CenterPoint Energy Ohio", "fuel": "gas"}
 ],
 "programs": [
  {"id": "oh_homes", "name": "Ohio HOMES (federal whole-home rebate)", "administrator": "Ohio Development Services Agency",
   "status": "conflicting_sources", "status_as_of": None,
   "status_note": "Third-party pages disagree: one says active, one says not yet available, one says neither launched as of March 2026. Confirm with the state agency.",
   "show_amounts": False},
  {"id": "oh_hear", "name": "Ohio HEAR (federal electrification rebate)", "administrator": "Ohio Development Services Agency",
   "status": "conflicting_sources", "status_as_of": None,
   "status_note": "Same conflict as HOMES. Do not quote amounts.", "show_amounts": False},
  {"id": "oh_hwap", "name": "Home Weatherization Assistance Program (HWAP)", "administrator": "Ohio, delivered through local agencies",
   "status": "active_verified", "status_as_of": "2026-06", "income_qualified": True,
   "status_note": "2026 state plan covers all 88 counties.", "show_amounts": False},
  {"id": "oh_heap", "name": "Home Energy Assistance Program (HEAP)", "status": "active_verified", "status_as_of": "2026-06",
   "income_qualified": True, "status_note": "Bill and emergency heating help, not an upgrade rebate.", "show_amounts": False},
  {"id": "oh_utility", "name": "Utility rebates (AEP Ohio, FirstEnergy, Duke, AES Ohio)", "status": "unknown", "status_as_of": None,
   "status_note": "Rebate lists change often. Link to each utility page rather than copying amounts.", "show_amounts": False}
 ],
 "sources": [
  "https://dam.assets.ohio.gov/image/upload/jfs.ohio.gov/Energy%20and%20Community%20Assistance/PY2026_OH-HWAP_State_Plan_-_APPROVED_1.pdf",
  "https://energyrebatecalculator.com/rebates/ohio",
  "https://ira-practitioner-brief.vercel.app/ohio-ira-rebates-2026.html"
 ],
 "notes": "Older housing stock: ask about wall insulation, steam heat, knob-and-tube and vermiculite early."
}

data["states"]["TX"] = {
 "name": "Texas", "researched": True,
 "climate_zones": ["2A", "3A", "3B", "4B"],
 "climate_zone_note": "Varies a lot by region. Panhandle (e.g. Amarillo) is 4B. Look up by county.",
 "attic_target_r": {"value": None, "status": "verify",
                    "source": "Region-dependent. A homeowner reported R49 recommended for Amarillo. Check the local code and utility."},
 "heating_dominant": False,
 "utilities": [],
 "programs": [
  {"id": "tx_homes", "name": "Texas HOMES (federal whole-home rebate)", "administrator": "SECO (Texas Comptroller)",
   "status": "not_launched", "status_as_of": "2026-10-21",
   "status_note": "State says rebates are not currently available and the program is in design. Planned ceiling is up to $8,000 but not final.",
   "show_amounts": False},
  {"id": "tx_hear", "name": "Texas HEAR (federal electrification rebate)", "administrator": "SECO (Texas Comptroller)",
   "status": "not_launched", "status_as_of": "2026-10-21",
   "status_note": "Income-qualified only. Beware of anyone claiming to be an approved contractor before launch.",
   "show_amounts": False}
 ],
 "sources": [
  "https://comptroller.texas.gov/programs/seco/funding/ira/",
  "https://comptroller.texas.gov/programs/seco/funding/ira/faq.php"
 ],
 "notes": "Cooling-dominated: prioritize attic insulation, duct leakage and correct HVAC sizing."
}

with open("states.json", "w") as f:
    json.dump(data, f, indent=2)
print(len(data["states"]), "states written")
