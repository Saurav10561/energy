"""Extra report sections modelled on the ASHRAE Standard 211 Level 1 report template. Blank = said so."""
import io
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, Table, TableStyle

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
            (("led", "light"), "Light levels, glare and safety in aisles and docks"),
            (("hvac",), "Worker comfort, heat stress and stored-goods temperature limits"),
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
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3f8")),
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
        kind = "Capital" if a.get("cost") or any(w in t for w in ("solar", "led", "vfd", "motor")) else "To be confirmed"
        rows.append([i, a["title"], kind, _verify(a["title"])])
    S.append(table(rows, (1.7, 6, 2.8, 6.5)))
    S.append(P("Priority follows the order of the recommendations table. Agree the baseline period before any work.", body))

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
