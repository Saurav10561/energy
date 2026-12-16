"""Walk-through, checklists, test logs, upgrade ranking and maintenance schedule for the home envelope."""
import re
from datetime import date, datetime, timezone
import numpy as np
import pandas as pd

STATUS = ["Not checked", "Needs doing", "Done", "Not applicable"]

WALK = [
    ("single_pane", "Any single-pane windows?",
     "Try storm windows or window film first, and replace the worst windows as budget allows."),
    ("attic_low", "Is the attic insulation below the target R-value?",
     "Air seal the attic floor, then top up the insulation to the target."),
    ("flue_open", "Is the fireplace flue left open when not in use?",
     "Close the damper when the fireplace is not burning."),
    ("hot_rooms", "Are some rooms much hotter or colder than the rest?",
     "Log them in the hot-spot tracker. Check duct leakage, return air and the attic insulation above them."),
    ("leaky_ducts", "Do ducts in the attic or crawl space look leaky or uninsulated?",
     "Have the ducts tested and sealed. A thermal camera can show where they leak."),
    ("recessed", "Recessed lights in a ceiling below the attic?",
     "Air seal around them, or swap to airtight fixtures rated for insulation contact."),
    ("door_leaks", "Do exterior doors leak (light or drafts at the edges)?",
     "Fit weatherstripping and a door sweep."),
    ("fans_long", "Are bath or kitchen fans left running longer than needed?",
     "Run them only as long as needed. They pull outside air in through cracks."),
]

WALK_TITLES = {
    "single_pane": "Add storm windows or film to single-pane windows",
    "attic_low": "Top up attic insulation to the target R-value",
    "flue_open": "Close the fireplace damper when it is not in use",
    "hot_rooms": "Investigate the hot and cold rooms (ducts, returns, attic insulation)",
    "leaky_ducts": "Test and seal leaky ducts",
    "recessed": "Air seal around recessed lights",
    "door_leaks": "Weatherstrip exterior doors and fit door sweeps",
    "fans_long": "Run bath and kitchen fans only as long as needed",
}

AIR_SEAL = ["Ceiling electrical boxes (j-boxes)", "Attic top plates", "Recessed lights", "Flue damper and chimney chase",
            "Plumbing and wiring penetrations", "Attic hatch or pull-down stairs", "Rim joists (headers)",
            "Window and door trim", "Dryer and bath fan ducts"]

ATTIC = ["Soffit vents clear (brush clean about every 5 years)", "Roof vents or ridge vents working",
         "Baffles at the eaves keep insulation off the soffit vents", "Radiant barrier present",
         "Attic hatch insulated and sealed", "Bath fans vent outside, not into the attic"]

PANES = ["Single pane", "Double pane, older", "Double pane, newer"]
CONDITIONS = ["Good", "Drafty or leaky", "Failed seal or damaged"]

DIY_VS_PRO = pd.DataFrame([
    ("Blown-in attic insulation", "DIY possible", "Many stores lend a blower with material purchase. Keep vents clear."),
    ("Foam board", "DIY possible", "Cut and seal the edges. Check fire rules where foam is exposed."),
    ("Radiant barrier", "DIY possible", "Mostly helps in hot climates."),
    ("Caulk, weatherstripping, door sweeps", "DIY", "Best first step."),
    ("Spray foam (open or closed cell)", "Pro", "A pro should choose the type and the design."),
    ("Dense-pack wall insulation", "Pro", "Needs equipment and a check of the wall cavities."),
    ("Duct testing and sealing", "Pro for testing", "Accessible joints can be sealed with mastic by the owner."),
    ("HVAC replacement and load calculation", "Pro", "Ask for a Manual J load calculation before sizing."),
    ("Knob-and-tube wiring", "Licensed electrician", "May be required before insulation."),
    ("Vermiculite or asbestos removal", "Check local rules", "Rules for owners differ by state. Programs may need a certificate."),
], columns=["Job", "Who", "Note"])

EXPECTATION_NOTE = ("Many US homes use lighter, more air-permeable construction than the heavy masonry buildings common in other "
                    "countries, so some air leakage is normal. The aim is to fix the largest leaks first, not to reach a perfect seal.")

MAINTENANCE = pd.DataFrame([
    ("Check the HVAC filter and replace it as the label says. Use a low-to-mid grade filter so airflow is not restricted", 3),
    ("Hose down the outdoor condensing unit", 12),
    ("Annual HVAC service", 12),
    ("Check the attic for leaks, blocked vents and settled insulation", 12),
    ("Brush the soffit vents clear", 60),
], columns=["task", "every_months"])


def _txt(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


def walk_recs(answers):
    """Recommendations for every question answered Yes."""
    return [r for k, q, r in WALK if answers.get(k) == "Yes"]


def window_priority(pane, cond):
    """(rank, text): lower rank means look at it sooner."""
    if pane not in PANES or cond not in CONDITIONS:
        return 4, "Enter glazing and condition"
    if pane == "Single pane":
        return (1, "High: storm window or replacement first") if cond != "Good" else (2, "Medium: try storm window or film first")
    if pane == "Double pane, older":
        return (2, "Medium: repair seals or replace") if cond != "Good" else (3, "Low")
    if cond == "Failed seal or damaged":
        return 2, "Medium: check the warranty, then repair or replace the glass"
    if cond == "Drafty or leaky":
        return 3, "Low to medium: weatherstrip and re-caulk"
    return 3, "Low"


def window_table(df):
    rows = []
    for _, r in df.iterrows():
        if not _txt(r.get("location")).strip():
            continue
        rank, text = window_priority(r.get("pane"), r.get("condition"))
        rows.append({"Window": _txt(r["location"]).strip(), "Glazing": _txt(r.get("pane")),
                     "Condition": _txt(r.get("condition")), "Priority": text, "_rank": rank})
    out = pd.DataFrame(rows, columns=["Window", "Glazing", "Condition", "Priority", "_rank"])
    return out.sort_values("_rank", kind="stable").drop(columns="_rank").reset_index(drop=True)


def blower_table(df, volume_cuft):
    rows = []
    for _, r in df.iterrows():
        c = pd.to_numeric(r.get("cfm50"), errors="coerce")
        if pd.isna(c) or c <= 0:
            continue
        ach = c * 60 / volume_cuft if volume_cuft and volume_cuft > 0 else np.nan
        rows.append({"Date": _txt(r.get("date")), "Stage": _txt(r.get("stage")), "CFM50": float(c),
                     "ACH50": round(float(ach), 1) if ach == ach else np.nan})
    return pd.DataFrame(rows, columns=["Date", "Stage", "CFM50", "ACH50"])


def blower_summary(tbl):
    """Text comparing the first Before row with the last After row, or ''."""
    b = tbl[tbl["Stage"] == "Before"]
    a = tbl[tbl["Stage"] == "After"]
    if b.empty or a.empty:
        return ""
    b0, a1 = b.iloc[0], a.iloc[-1]
    chg = (a1["CFM50"] - b0["CFM50"]) / b0["CFM50"] * 100
    s = f"CFM50 went from {b0['CFM50']:,.0f} to {a1['CFM50']:,.0f} ({chg:+.0f}%)."
    if b0["ACH50"] == b0["ACH50"] and a1["ACH50"] == a1["ACH50"]:
        s += f" ACH50 went from {b0['ACH50']:g} to {a1['ACH50']:g}."
    return s


def duct_table(df, area_sqft):
    rows = []
    for _, r in df.iterrows():
        if not _txt(r.get("finding")).strip():
            continue
        c = pd.to_numeric(r.get("cfm25"), errors="coerce")
        per = round(float(c) / area_sqft * 100, 1) if c == c and c > 0 and area_sqft and area_sqft > 0 else np.nan
        rows.append({"Date": _txt(r.get("date")), "Type": _txt(r.get("kind")), "Finding": _txt(r["finding"]).strip(),
                     "CFM25": float(c) if c == c else np.nan, "CFM25 per 100 sq ft": per,
                     "Fixed": "Yes" if bool(r.get("fixed")) else "No"})
    return pd.DataFrame(rows, columns=["Date", "Type", "Finding", "CFM25", "CFM25 per 100 sq ft", "Fixed"])


def hotspot_table(df):
    rows = [{"Room": _txt(r["room"]).strip(), "Problem": _txt(r.get("problem")), "Severity (1-5)": r.get("severity"),
             "Fixes tried": _txt(r.get("fixes")), "Notes": _txt(r.get("notes"))}
            for _, r in df.iterrows() if _txt(r.get("room")).strip()]
    return pd.DataFrame(rows, columns=["Room", "Problem", "Severity (1-5)", "Fixes tried", "Notes"])


def rank_upgrades(df):
    """Rank by simple payback on the cost after any rebate. Rows without a saving go last."""
    rows = []
    for _, r in df.iterrows():
        if not _txt(r.get("upgrade")).strip():
            continue
        cost = float(pd.to_numeric(r.get("cost"), errors="coerce") or 0)
        reb = float(pd.to_numeric(r.get("rebate"), errors="coerce") or 0)
        sav = pd.to_numeric(r.get("annual_saving"), errors="coerce")
        if cost == 0 and not (sav == sav and sav > 0):
            continue          # an empty starter row
        net = max(cost - min(reb, cost), 0.0)
        pay = round(net / sav, 1) if sav == sav and sav > 0 else np.nan
        rows.append({"Upgrade": _txt(r["upgrade"]).strip(), "Cost": cost, "Rebate": reb, "Net cost": net,
                     "Annual saving": float(sav) if sav == sav else np.nan, "Payback (years)": pay})
    out = pd.DataFrame(rows, columns=["Upgrade", "Cost", "Rebate", "Net cost", "Annual saving", "Payback (years)"])
    out = out.sort_values("Payback (years)", na_position="last", kind="stable").reset_index(drop=True)
    out.insert(0, "Rank", range(1, len(out) + 1))
    return out


def _ics_text(s):
    return str(s).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", " ")


def maintenance_ics(df, start):
    """An .ics calendar with a repeating all-day event per task. Import it into any calendar app."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Energy audit app//Home maintenance//EN", "CALSCALE:GREGORIAN"]
    for i, r in df.reset_index(drop=True).iterrows():
        task = _txt(r.get("task")).strip()
        n = pd.to_numeric(r.get("every_months"), errors="coerce")
        if not task or n != n or n < 1:
            continue
        n = int(n)
        lines += ["BEGIN:VEVENT", f"UID:maint-{i}-{start:%Y%m%d}@energy-audit", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{start:%Y%m%d}", f"SUMMARY:{_ics_text(task)}",
                  f"RRULE:FREQ=MONTHLY;INTERVAL={n}", "END:VEVENT"]
    lines.append("END:VCALENDAR")
    return ("\r\n".join(lines) + "\r\n").encode()


def _clean(df):
    return df.copy().astype(object).where(df.notna(), "")


def export_tables(facility):
    """List of dicts {title, df, pdf, xlsx}. 'pdf' marks tables new to the PDF; earlier sections already print the rest."""
    hc = facility.get("home_checks") or {}
    out = []

    def add(title, df, pdf=True, xlsx=True):
        if df is not None and len(df):
            out.append({"title": title, "df": _clean(df), "pdf": pdf, "xlsx": xlsx})

    walk = hc.get("walk_recs") or []
    add("Walk-through recommendations", pd.DataFrame({"Recommendation": walk}))
    for key, title in (("air", "Air-sealing checklist"), ("attic", "Attic checklist")):
        d = hc.get(key)
        if d is not None:
            d = d[d["status"] != "Not checked"].rename(columns={"item": "Item", "status": "Status", "notes": "Notes"})
            add(title, d)
    add("Window assessment", hc.get("windows"))
    add("Blower door log", hc.get("blower"))
    add("Duct leakage log", hc.get("ducts"))
    add("Hot-spot tracker", hc.get("hotspots"))
    add("Upgrade ranking", hc.get("ranking"))
    add("Maintenance schedule", None if hc.get("maintenance") is None else
        hc["maintenance"].rename(columns={"task": "Task", "every_months": "Every (months)"}))
    add("DIY or pro guide", DIY_VS_PRO if hc else None, xlsx=False)

    # earlier sections: Excel only, the PDF already prints them
    rv = (facility.get("rvalue_gap") or {}).get("rows") or []
    add("R-value gap", pd.DataFrame(rv) if rv else None, pdf=False)
    steps = (facility.get("home_plan") or {}).get("steps") or []
    add("Baby-step plan", pd.DataFrame(steps) if steps else None, pdf=False)
    pl = (facility.get("plug_loads") or {}).get("rows") or []
    add("Plug loads", pd.DataFrame(pl) if pl else None, pdf=False)
    pc = facility.get("home_precheck") or {}
    if pc.get("answers"):
        try:
            import states_loader as SL
            q = {b["id"]: b["question"] for b in SL.rebate_blockers()}
        except Exception:
            q = {}
        add("Rebate blockers", pd.DataFrame([{"Question": q.get(k, k), "Answer": v} for k, v in pc["answers"].items()]), pdf=False)
    return out


def sheet_name(title, used):
    base = re.sub(r"[\[\]\*\?/\\:]", " ", title)[:31]
    name, n = base, 2
    while name in used:
        name = f"{base[:28]}_{n}"
        n += 1
    used.add(name)
    return name
