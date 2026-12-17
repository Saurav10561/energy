"""Extra report sections modelled on the ASHRAE Standard 211 Level 1 report template. Blank = said so."""
import io
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, Table, TableStyle

try:
    import home_checks as HC
except ImportError:
    HC = None
try:
    import states_loader as SL
except (ImportError, OSError, ValueError):   # pre-check data missing: the section says so
    SL = None

NA = "Not provided"


def _verify(title):
    t = title.lower()
    if "sales-tax" in t:
        return "Tax line on later bills and any refund notice"
    if "correct the" in t:
        return "Credit on a later bill"
    if "power factor" in t:
        return "Power factor and billed kW on later bills"
    if "sub-meter" in t:
        return "No saving claimed"
    if "solar" in t:
        return "Inverter generation and export meter readings"
    if "demand" in t or "charging" in t:
        return "Billed kW against the same month last year"
    if "hvac" in t or "dock" in t:
        return "Interval kWh before and after, adjusted for temperature"
    return "Spot or circuit metering before and after"


def _effects(title):
    t = title.lower()
    if any(w in t for w in ("sales-tax", "correct the", "sub-meter")):
        return "Paperwork or metering only; no change to comfort expected"
    for words, text in (
            (("power factor",), "Capacitor safety, harmonics and over-correction"),
            (("compressed",), "Production air pressure during and after repairs"),
            (("solar",), "Roof structure, warranty, fire access and utility interconnection"),
            (("led", "light"), "Light levels, glare and safety in work areas"),
            (("hvac",), "Occupant comfort and ventilation"),
            (("charging",), "Forklift availability at the start of each shift"),
            (("demand",), "Effect of delayed starts on operations"),
            (("dock",), "Vehicle movement, safety and ventilation"),
            (("fan", "vfd", "motor"), "Airflow, ventilation and noise")):
        if any(w in t for w in words):
            return text
    return "Effect on safety, comfort and operations"


def sections(res, ctx, params, h2, body, cell):
    P = lambda x, s=cell: Paragraph(escape(str(x)), s)

    def table(rows, widths):
        t = Table([[P(c) for c in r] for r in rows], colWidths=[w * cm for w in widths], repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e3dc")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    f = ctx.get("facility") or {}
    area, annual = float(f.get("area_sqft") or 0), float(res.get("annual_units") or 0)
    S = [Paragraph("Facility and operations (as stated by the preparer)", h2)]
    rows = [["Item", "Details"], ["Site type", params.get("site_type") or NA],
            ["Floor area (sq ft)", f"{area:,.0f}" if area else NA]]
    rows += [[lab, f.get(k) or NA] for k, lab in (
        ("description", "Building"), ("hours", "Operating hours"), ("hvac", "HVAC"),
        ("lighting", "Lighting"), ("observed", "Conditions observed"))]
    S.append(table(rows, (4, 13)))

    S.append(Paragraph("Energy use intensity", h2))
    if area and annual and res.get("unit") == "kWh":
        S.append(P(f"Electricity only: {annual / area:,.1f} kWh per sq ft a year "
                   f"({annual * 3.412 / area:,.1f} kBtu per sq ft). Compare with ENERGY STAR or CBECS data for the "
                   "same building type and climate. Other fuels are not included.", body))
    else:
        S.append(P("Not calculated: needs floor area and kWh billing.", body))

    bench, target = float(f.get("bench_eui") or 0), float(f.get("target_eui") or 0)
    S.append(Paragraph("Benchmark and target", h2))
    if area and annual and res.get("unit") == "kWh" and (bench or target):
        eui = annual * 3.412 / area
        if bench:
            S.append(P(f"This site uses {eui / bench:.0%} of the benchmark of {bench:,.1f} kBtu per sq ft "
                       f"(source: {f.get('bench_source') or NA}). This is a simple site-energy ratio, not a certified "
                       "score, and is not adjusted for weather or hours.", body))
        if target:
            gap = max(eui - target, 0) * area / 3.412
            S.append(P(f"Target {target:,.1f} kBtu per sq ft: " + (
                f"meeting it needs about {gap:,.0f} kWh a year less." if gap else "already met."), body))
    else:
        S.append(P("Not assessed: needs floor area, kWh billing and a benchmark or target.", body))

    S.append(Paragraph("End-use breakdown (estimated from the inventory)", h2))
    inv = f.get("inventory")
    use = {}
    if inv is not None:
        for _, r in inv.dropna().iterrows():
            kwh = r["qty"] * r["watts"] * r["hours_per_day"] * r["days_per_year"] / 1000
            use[str(r["end_use"])] = use.get(str(r["end_use"]), 0) + kwh
    if use and annual and res.get("unit") == "kWh":
        rows = [["End use", "kWh a year", "Share"]]
        rows += [[k, f"{v:,.0f}", f"{v / annual:.0%}"] for k, v in sorted(use.items(), key=lambda x: -x[1])]
        rest = annual - sum(use.values())
        if rest >= 0:
            rows.append(["Not accounted for", f"{rest:,.0f}", f"{rest / annual:.0%}"])
        S.append(table(rows, (9, 5, 3)))
        if rest < 0:
            S.append(P("The inventory adds up to more than the billed energy. Check quantities, watts and hours.", body))
    else:
        S.append(P("Not assessed: no equipment inventory was entered, or billing is not in kWh.", body))

    S.append(Paragraph("Comfort and other non-energy effects to check", h2))
    rows = [["Action", "Check before work (general guidance, not observed on site)"]]
    rows += [[a["title"], _effects(a["title"])] for a in res["actions"]]
    S.append(table(rows, (6, 11)))

    S.append(Paragraph("Monthly utility data", h2))
    rows = [["Month", "Days", res.get("unit", "kWh"), "Per day", "Bill"]]
    for _, r in res["usage"].iterrows():
        u, d, c = r.get("units"), r.get("days"), r.get("cost")
        rows.append([r["month"], f"{d:.0f}", f"{u:,.0f}", f"{u / d:,.0f}" if d else "-",
                     f"{c:,.0f}" if pd.notna(c) else "-"])
    S.append(table(rows, (3, 2, 4, 3, 4)))

    S.append(Paragraph("Action plan and savings verification", h2))
    rows = [["Priority", "Action", "Type", "How to verify the saving"]]
    for i, a in enumerate(res["actions"], 1):
        t = a["title"].lower()
        typed = float((ctx.get("costs") or {}).get(a["title"]) or 0)          # the cost the preparer entered for this action
        paid = (typed > 0 or bool(a.get("cost"))) and a.get("kind") == "annual"   # only actions with a quantified saving count as capital
        kind = "Capital" if paid or any(w in t for w in ("solar", "led", "vfd", "motor")) else "To be confirmed"
        rows.append([i, a["title"], kind, _verify(a["title"])])
    S.append(table(rows, (1.7, 6, 2.8, 6.5)))
    S.append(P("Priority follows the order of the recommendations table. Agree the baseline period before any work.", body))

    hc_in = f.get("home_checks") or {}
    pc_in = f.get("home_precheck") or {}
    home = bool(pc_in.get("flagged") or pc_in.get("skip") or (f.get("rvalue_gap") or {}).get("rows")
                or f.get("home_plan") or f.get("plug_loads")) or any(
        v != "Not checked" for d_ in (pc_in.get("answers"), hc_in.get("walk")) for v in (d_ or {}).values())
    home = bool(f.get("home_in_report")) and home       # home sections only when the preparer asks for them
    mark = len(S)
    S.append(Paragraph("Home upgrade plan (as stated by the preparer)", h2))
    hp = f.get("home_plan") or {}
    if not hp:
        S.append(P("Not completed: the home plan section was not filled in.", body))
    else:
        info = [["Item", "Details"], ["Year built", str(hp.get("year") or NA) if hp.get("year") else NA],
                ["Wall insulation", hp.get("walls") or NA], ["Heating", hp.get("heating") or NA],
                ["Windows", hp.get("windows") or NA]]
        S.append(table(info, (4, 13)))
        for n_ in hp.get("notes") or []:
            S.append(P("Note: " + n_, body))
        rows = [["#", "Step", "What it unlocks", "Cost", "Done"]]
        for i, s in enumerate(hp.get("steps") or [], 1):
            c = float(s.get("cost") or 0)
            rows.append([i, s["step"], s["unlocks"], f"{c:,.0f}" if c else NA, "Yes" if s.get("done") else "No"])
        S.append(table(rows, (0.8, 6, 6.2, 2, 2)))
        for t_, items in (hp.get("triggers") or {}).items():
            S.append(P(f"While {t_.lower()} is under way: " + " ".join(items), body))
        S.append(P("General guidance, not a site finding. Step costs are entered by the preparer.", body))

    S.append(Paragraph("Plug loads and circuit monitor (from the uploaded CSV)", h2))
    pl = f.get("plug_loads") or {}
    if not pl or not pl.get("rows"):
        S.append(P("None provided.", body))
    else:
        rate = float(pl.get("rate") or 0)
        head = ["Device", "Average W", "Standby W (low 5%)", "kWh a year", "Share"] + (["Cost a year"] if rate else [])
        rows = [head]
        for x in pl["rows"][:15]:
            row = [x["device"], f"{x['avg_w']:,.0f}", f"{x['standby_w']:,.0f}", f"{x['kwh_year']:,.0f}",
                   f"{x['share_pct']:.0f}%" if x.get("share_pct") == x.get("share_pct") else "-"]
            if rate:
                row.append(f"{x['kwh_year'] * rate:,.0f}")
            rows.append(row)
        S.append(table(rows, (5, 2.2, 3, 2.6, 2, 2.2) if rate else (6, 2.6, 3.4, 3, 2)))
        S.append(P(" ".join(pl.get("notes") or []) + " Yearly figures are the monitored average scaled to 8,760 hours, "
                   "not a full-year measurement.", body))

    S.append(Paragraph("Insulation R-value gap (as stated by the preparer)", h2))
    rv = f.get("rvalue_gap") or {}
    rv_rows = [x for x in (rv.get("rows") or []) if x.get("depth_in") is not None]
    if not rv_rows:
        S.append(P("Not completed: no insulation depths were entered.", body))
    else:
        def _n(v, d=1):
            return NA if v is None else f"{v:.{d}f}".rstrip("0").rstrip(".")
        rows = [["Where", "Existing material", "Depth (in)", "Current R", "Target R", "Gap (R)", "Add (in)", "Status"]]
        for x in rv_rows:
            rows.append([x["component"], x["material"], _n(x["depth_in"]), _n(x["current_r"]), _n(x["target_r"]),
                         _n(x["gap_r"]), _n(x["add_inches"]), x["status"]])
        S.append(table(rows, (2.8, 3.2, 1.7, 1.7, 1.7, 1.6, 1.6, 2.7)))
        S.append(P(f"Inches to add are for {rv.get('add_material', 'the chosen material')}. Condition assumed for existing "
                   f"insulation: {rv.get('condition', 'Good, even coverage')}. R-per-inch values are typical figures and "
                   "the product label governs. Targets should be confirmed against the local energy code or the auditor. "
                   "Keep soffit and roof vents clear.", body))

    S.append(Paragraph("Rebate blockers and state programs (as stated by the preparer)", h2))
    pc = f.get("home_precheck") or {}
    answers = pc.get("answers") or {}
    if SL is None:
        S.append(P("Not included: the state program data file was not available when this report was made.", body))
    elif not pc or (not pc.get("state") and all(v == "Not checked" for v in answers.values())):
        S.append(P("Not completed: the home pre-check was not filled in.", body))
    else:
        rows = [["Question", "Answer", "Why it matters"]]
        for b in SL.rebate_blockers():
            a = answers.get(b["id"], "Not checked")
            flagged = b["id"] in (pc.get("flagged") or [])
            rows.append([b["question"], a, b["why"] if flagged else ""])
        S.append(table(rows, (7, 2.5, 7.5)))
        st_ = SL.get_state(pc.get("state")) if pc.get("state") else None
        if st_ is None:
            S.append(P("No state was selected, so no program status is shown.", body))
        elif not st_.get("researched"):
            S.append(P(f"{st_['name']}: no rebate data has been researched yet. Check the utility and the state energy "
                       "office before work starts.", body))
        else:
            rows = [["Program", "Status", "Checked", "Note"]]
            for p in st_["programs"]:
                rows.append([p["name"], p["status"].replace("_", " "), p.get("status_as_of") or "Not dated",
                             p.get("status_note", "")])
            S.append(table(rows, (5, 2.8, 2.2, 7)))
        skip = {x["id"]: x["advice"] for x in SL.skip_rules()}
        for sid in pc.get("skip") or []:
            if sid in skip:
                S.append(P("Often not worth doing: " + skip[sid], body))
        S.append(P("Program status comes from public sources on the dates shown and may have changed. No rebate amount "
                   "is promised here. Confirm with the program administrator before any work starts.", body))

    S.append(Paragraph("Home envelope findings (as stated by the preparer)", h2))
    if HC is None:
        S.append(P("Not included: the envelope checks module was not available when this report was made.", body))
    else:
        tabs_ = [t for t in HC.export_tables(f) if t["pdf"]]
        if not tabs_:
            S.append(P("Not completed: no envelope checks were entered.", body))
        for t in tabs_:
            d = t["df"].head(40)
            S.append(Paragraph("<b>" + escape(t["title"]) + "</b>", body))

            def _v(x):
                if isinstance(x, float):
                    return f"{x:,.0f}" if x == int(x) else f"{x:,.1f}"
                return str(x)
            rows = [[str(c) for c in d.columns]] + [[_v(x) for x in rw] for rw in d.itertuples(index=False)]
            wts = [min(max(sum(len(r_[i]) for r_ in rows) / len(rows), 6), 40) for i in range(len(rows[0]))]
            S.append(table(rows, [17 * w / sum(wts) for w in wts]))
        bc = (f.get("home_checks") or {}).get("blower_summary")
        if bc:
            S.append(P("Blower door result: " + bc, body))
        S.append(P(HC.EXPECTATION_NOTE, body))
        S.append(P("Entries are the preparer's. Only logged tests (blower door, duct pressure) are measurements.", body))

    if not home:
        del S[mark:]
    S.append(Paragraph("Photos and attachments", h2))
    files = f.get("files") or []
    if not files:
        S.append(P("None provided.", body))
    for name, data in files:
        if name.lower().endswith((".png", ".jpg", ".jpeg")):
            try:
                w, h = ImageReader(io.BytesIO(data)).getSize()
                k = min(12 * cm / w, 9 * cm / h)
                S += [Image(io.BytesIO(data), w * k, h * k), P(name, body)]
            except Exception:
                S.append(P(f"{name}: the image could not be read.", body))
        else:
            S.append(P(f"Supplied separately: {name}", body))

    S.append(Paragraph("Review and sign-off", h2))
    S.append(table([["Role", "Name and qualification", "Signature", "Date"],
                    ["Prepared by", ctx.get("prepared_by") or "", "", ""],
                    ["Reviewed by", "", "", ""]], (3, 7, 4, 3)))
    return S
