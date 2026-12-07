"""
msedcl_parser.py - read MSEDCL HT bills (Bill of Supply) without an LLM.

Works on digital PDFs and on scanned PDFs that carry an OCR text layer. It reads words by
position, then checks every value against the bill's own arithmetic and repairs single OCR
misreads when the arithmetic proves which value is right. If the bill cannot be reconciled,
result["ok"] is False and the caller should fall back to the Gemini reader.

    from msedcl_parser import parse_msedcl_pdf
    res = parse_msedcl_pdf(file_bytes)        # bytes or a path
    res["ok"], res["current"], res["notes"], res["problems"]
"""
import io
import itertools
import re

import pdfplumber

MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
NUM = re.compile(r"^-?\(?\d[\d,]*\.\d+\)?$")
TOL = 1.0          # rupees allowed when reconciling a bill
UNIT_TOL = 1.5     # units allowed when reconciling kVAh sums


# ----------------------------- low-level helpers -----------------------------
def num(tok, decimals=None):
    """Parse one token: Indian grouping, stray minus, and a dropped decimal point when
    the expected number of decimals is known (e.g. '2172245' with decimals=2)."""
    if tok is None:
        return None
    t = tok.strip().strip("|").replace("−", "-").replace("—", "-")
    neg = t.startswith("-") or t.startswith("(")
    t = t.lstrip("-(").rstrip(")")
    if re.fullmatch(r"\d[\d,]*\.\d+", t):
        v = float(t.replace(",", ""))
    elif decimals and re.fullmatch(r"\d[\d,]*", t) and len(t.replace(",", "")) > decimals:
        d = t.replace(",", "")
        v = float(d[:-decimals] + "." + d[-decimals:])
    elif re.fullmatch(r"\d[\d,]*", t):
        v = float(t.replace(",", ""))
    else:
        return None
    return -v if neg else v


def group_lines(page, tol=3.5):
    words = sorted(page.extract_words(), key=lambda w: (w["top"], w["x0"]))
    lines, cur = [], []
    for w in words:
        if cur and abs(w["top"] - cur[0]["top"]) > tol:
            lines.append(sorted(cur, key=lambda x: x["x0"]))
            cur = []
        cur.append(w)
    if cur:
        lines.append(sorted(cur, key=lambda x: x["x0"]))
    return lines


def ltext(line, x_lo=-1, x_hi=10 ** 6):
    return " ".join(w["text"] for w in line if x_lo <= w["x0"] < x_hi)


def numbers_in(line, x_lo=-1, x_hi=10 ** 6, decimals=None):
    """Numeric tokens in a line (with minus signs that OCR split off as a separate word)."""
    out, prev = [], None
    for w in line:
        if not (x_lo <= w["x0"] < x_hi):
            prev = w
            continue
        t = w["text"]
        if prev is not None and prev["text"] in ("-", "−") and w["x0"] - prev["x1"] < 8 and not t.startswith("-"):
            t = "-" + t
        v = num(t, decimals)
        if v is not None:
            out.append(v)
        prev = w
    return out


def find_line(lines, pattern, start=0):
    rx = re.compile(pattern, re.I)
    for i in range(start, len(lines)):
        if rx.search(ltext(lines[i])):
            return i
    return None


def classify_pages(pdf):
    pages = {}
    for p in pdf.pages:
        txt = p.extract_text() or ""
        if re.search(r"CURRENT\s*CONSUMPTION", txt, re.I):
            pages["consumption"] = p
        elif re.search(r"Amount\s*in\s*Rs", txt, re.I) and re.search(r"TOTAL\s*CURRENT", txt, re.I):
            pages["charges"] = p
        elif re.search(r"TOD\s*Slot\s*Rebate", txt, re.I):
            pages["tod"] = p
        elif re.search(r"Rooftop\s*RE\s*Energy|Export\s*/?\s*Generation\s*Meter", txt, re.I):
            pages["solar"] = p
        elif re.search(r"Total\s*Solar\s*Generation|Incremental\s*Consumption\s*Rebate\s*if", txt, re.I):
            pages["notes"] = p
        elif re.search(r"BILL\s*OF\s*SUPPLY", txt, re.I):
            pages["front"] = p
    return pages


# ------------------------------- page parsers --------------------------------
def parse_front(p, out, notes):
    txt = p.extract_text() or ""
    m = re.search(r"Contract\s*Demand\s*\(KVA\)\s*:?\s*([\d.]+)", txt, re.I)
    if m:
        out["contract_demand"] = float(m.group(1))
    m = re.search(r"Connected\s*Load\s*\(KW\)\s*:?\s*([\d.]+)", txt, re.I)
    if m:
        out["connected_load_kw"] = float(m.group(1))
    m = re.search(r"(?<![A-Za-z] )Tariff\s*:\s*(\d+\s*HT-\s?I\s?[A-Z]?)", txt)
    if m:
        out["tariff_category"] = re.sub(r"\s+", " ", m.group(1)).replace("HT- I", "HT-I").strip()
    m = re.search(r"BILL\s*DATE\s*(\d\d/\d\d/\d{4})", txt)
    if m:
        out["bill_date"] = m.group(1)
    m = re.search(r"Solar\s*Conn\.?\s*/?\s*Type\s*:?\s*(Yes|No)", txt, re.I)
    if m:
        out["solar_connected"] = m.group(1).lower() == "yes"
    out["net_metering"] = bool(re.search(r"Net\s*Metering", txt, re.I))
    # the OCR layer can interleave the capacity digits with the label ("Capacit8y5:0" = 850)
    ws = p.extract_words()
    for i, w in enumerate(ws):
        if w["text"].lower().startswith("capacit") and i and ws[i - 1]["text"].lower() == "solar":
            digits = re.sub(r"\D", "", w["text"])
            if not digits and i + 1 < len(ws) and re.fullmatch(r"\d+", ws[i + 1]["text"]):
                digits = ws[i + 1]["text"]
            if digits:
                out["solar_capacity_kw"] = float(digits)
            break


def parse_consumption(p, out, notes):
    lines = group_lines(p)
    txt = p.extract_text() or ""
    m = re.search(r"Month\s*:\s*([A-Z]{3})\W*(\d{4})", txt)
    if m and m.group(1) in MONTHS:
        out["month"] = f"{m.group(2)}-{MONTHS[m.group(1)]:02d}"

    # reading rows: Current / Previous / Total Consumption
    def row(label_rx):
        i = find_line(lines, label_rx)
        return lines[i] if i is not None else None

    cur, prev, tot = row(r"^Current_?\s*\d"), row(r"^Previous"), row(r"^Total\s*Consumption")
    cur_kwh = cur_kvah = prev_kwh = prev_kvah = None
    if cur:
        n = numbers_in(cur, 100)
        # skip the date token (30/09/2026 is not numeric for num())
        if len(n) >= 2:
            cur_kwh, cur_kvah = n[0], n[1]
    if prev:
        n = numbers_in(prev, 100, decimals=3)
        if len(n) >= 2:
            prev_kwh, prev_kvah = n[0], n[1]
    mf = 4.0
    mfl = row(r"^Multiplying")
    if mfl:
        n = numbers_in(mfl, 100)
        if n:
            mf = n[0]
    out["multiplying_factor"] = mf

    calc_kwh = (cur_kwh - prev_kwh) * mf if cur_kwh and prev_kwh else None
    calc_kvah = None   # the kVAh reading cell is blank on some bills; never take the RKVAH column instead

    printed = []
    if tot:
        printed = [v for v in (num(w["text"].replace(",", ".") if re.fullmatch(r"\d+,\d{3}", w["text"]) else w["text"])
                               for w in tot if w["x0"] > 100) if v is not None]
    kwh = kvah = md_kva = None
    if len(printed) >= 2:
        kwh, kvah = printed[0], printed[1]
    if len(printed) >= 6:
        out["rkvah_lag"], out["rkvah_lead"], md_kw, md_kva = printed[2], printed[3], printed[4], printed[5]
    elif len(printed) >= 5:
        md_kva = printed[-1]
    # Printed totals are net of solar/net-metering adjustments, and the kVAh reading column can be blank,
    # so the printed row wins. Readings are only a fallback when the printed value is missing.
    if kwh is None and calc_kwh is not None:
        kwh = round(calc_kwh)
        notes.append("kWh total was unreadable; used meter readings (gross of any solar adjustment).")
    if kvah is None and calc_kvah is not None:
        kvah = round(calc_kvah)
        notes.append("kVAh total was unreadable; used meter readings.")
    out["kwh"], out["kvah"] = kwh, kvah
    adj = row(r"^Adjustment")
    if adj:
        a = numbers_in(adj, 100)
        if a and a[0] < 0:
            out["solar_adjustment_kwh"] = abs(a[0])
    if calc_kwh is not None:
        out["import_kwh"] = round(calc_kwh)      # gross grid import before any solar/export adjustment
    if md_kva is not None:
        out["max_demand"] = md_kva
        out["demand_unit"] = "kVA"
    if cur and cur_kwh is not None:
        dm = re.search(r"(\d\d)/(\d\d)/(\d{4})", ltext(cur))
        if dm:
            out["reading_date"] = f"{dm.group(3)}-{dm.group(2)}-{dm.group(1)}"

    if "month" not in out and out.get("reading_date"):
        out["month"] = out["reading_date"][:7]
    # billing demand block
    i = find_line(lines, r"Max\s*of\s*above")
    if i is not None:
        for j in (i, i + 1, i - 1):
            if 0 <= j < len(lines):
                n = [v for v in numbers_in(lines[j], 400) if v >= 10]
                if n:
                    out["billed_demand"] = n[-1]
                    break
    i = find_line(lines, r"(\d+)\s*%\s*of\s*CD")
    if i is not None:
        mm = re.search(r"(\d+)\s*%\s*of\s*CD", ltext(lines[i]), re.I)
        out["min_billing_pct"] = float(mm.group(1))
    i = find_line(lines, r"\(\s*(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s*\)")
    if i is not None:
        mm = re.search(r"(\d+)\s*\(\s*([A-Z]{3})\s*\)", ltext(lines[i]))
        if mm:
            out["pct75_highest_md"] = float(mm.group(1))
            out["pct75_highest_md_month"] = mm.group(2)
    if "pct75_highest_md" not in out:      # fallback: search the whole page text (OCR can split the row)
        mm = re.search(r"(\d{2,4})\s*\(\s*(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s*\)", txt, re.I)
        if mm:
            out["pct75_highest_md"] = float(mm.group(1))
            out["pct75_highest_md_month"] = mm.group(2).upper()
    if "pct75_highest_md" not in out:
        notes.append("The '75% of highest demand in the previous 11 months' line was not found, so the "
                     "minimum billing demand from past peaks is unknown. Type it into the table if the bill shows it.")
    recorded = None
    i = find_line(lines, r"except\s*A|Zone\)")
    if i is not None:
        for j in range(i, min(i + 3, len(lines))):
            n = [v for v in numbers_in(lines[j], 400) if 10 <= v < 1000]
            if n:
                recorded = n[-1]
                break
    out["recorded_md_billing"] = recorded if recorded else md_kva

    # billed PF and yearly average
    m = re.search(r"PF\s*\W{0,4}\s*(0[.,]\d{3})", txt)
    if m:
        out["power_factor"] = float(m.group(1).replace(",", "."))
    m = re.search(r"factor\s*is\s*(0[.,]\d{3})", txt)
    if m:
        out["pf_year_avg"] = float(m.group(1).replace(",", "."))


def parse_charges(p, out, notes):
    lines = group_lines(p)
    LEFT_MAX = 303          # left table: label + amount, right table: credits
    AMT = (207, LEFT_MAX)      # the amount column starts near 206 pt; bills of Rs 40 lakh+ print 12+ characters
    specs = {
        "demand_charge": r"^Demand\s*Charges",
        "wheeling_charge": r"^Wheeling",
        "energy_charge": r"^Energy\s*Charges",
        "tod_charge": r"^TOD\s*Tariff",
        "fuel_adjustment": r"^FAC",
        "duty_tax": r"^Electricity\s*Duty",
        "tax_on_sale": r"^Tax\s*on\s*Sale",
        "grid_support_charge": r"^Grid\s*Support",
        "excess_demand": r"^Charges\s*For\s*Excess",
        "tcs": r"^Tax\s*Collection",
        "total_current_charges": r"^TOTAL\s*CURRENT",
        "late_fee": r"^Delay\s*Payment",
    }
    raw = {}
    for key, rx in specs.items():
        for i, ln in enumerate(lines):
            if re.search(rx, ltext(ln, 0, LEFT_MAX), re.I):
                vals = numbers_in(ln, AMT[0], LEFT_MAX, decimals=2)
                if key in ("total_current_charges", "late_fee"):
                    vals = numbers_in(ln, 207, LEFT_MAX + 40, decimals=2)
                raw[key] = vals[-1] if vals else None
                raw[key + "_line"] = ltext(ln, 0, LEFT_MAX)
                break
    # rates printed in the labels
    def rate(key, rx, group=1):
        s = raw.get(key + "_line", "")
        m = re.search(rx, s)
        return float(m.group(group)) if m else None

    out["demand_rate"] = rate("demand_charge", r"Rs\.?\s*(\d+(?:\.\d+)?)")
    out["wheeling_rate"] = rate("wheeling_charge", r"(\d+\.\d+)\s*Rs")
    fac_ps = rate("fuel_adjustment", r"@\s*(\d+(?:\.\d+)?)")
    out["fac_ps_per_unit"] = fac_ps
    s = raw.get("tax_on_sale_line", "")
    m = re.search(r"@\s*(\d+\.?\d*)", s)
    if m:
        t = m.group(1)
        out["tax_on_sale_ps"] = float(t) if "." in t else float(t[:-2] + "." + t[-2:])

    # credits (right table)
    ppd = None
    for ln in lines:
        t = ltext(ln, LEFT_MAX)
        if re.search(r"Prompt\s*Payment", t, re.I):
            v = [x for x in numbers_in(ln, 400, decimals=2) if x != 0]
            ppd = v[0] if v else None
            break
    out["prompt_payment_discount"] = abs(ppd) if ppd else None
    # other credits in the right-hand table: consumption rebates and the load factor incentive. Each may sit
    # in the before-PPD or the after-PPD column, so every distinct non-zero value is kept as a candidate and
    # reconcile() decides which one the bill total actually used.
    for key, rx in (("incremental_rebate", r"Incremental"), ("bulk_rebate", r"Bulk\s*Consumption"),
                    ("lf_incentive", r"Load\s*Factor\s*Incentive")):
        for ln in lines:
            t = ltext(ln, LEFT_MAX)
            if re.search(rx, t, re.I):
                m = re.search(r"@\s*(\d+\.\d+)", t)
                rate_printed = float(m.group(1)) if m else None
                if m and key == "incremental_rebate":
                    out["rebate_rate"] = rate_printed
                cands = []
                for x in (abs(v) for v in numbers_in(ln, 400, decimals=2) if v != 0):
                    if x < 1 or (rate_printed is not None and abs(x - rate_printed) < 1e-9):
                        continue            # a per-unit rate printed in the label, not an amount
                    if all(abs(x - c) > 0.005 for c in cands):
                        cands.append(x)
                raw[key + "_cands"] = cands
                break

    # energy charge details: units, rate
    i = find_line(lines, r"ENERGY\s*CHARGE\s*DETAILS")
    units = e_rate = None
    if i is not None:
        for ln in lines[i + 1:i + 6]:
            toks = [w["text"] for w in ln]
            ints = [num(t) for t in toks if re.fullmatch(r"\d[\d,]{2,}", t)]
            decs = [num(t) for t in toks if re.fullmatch(r"\d{1,2}\.\d{1,3}", t)]
            if ints and decs:
                units, e_rate = ints[0], decs[0]
                break
    out["billing_units"], out["energy_rate"] = units, e_rate
    # electricity duty details: base, rate %
    i = find_line(lines, r"ELECTRICITY\s*DUTY\s*DETAILS")
    ed_base = ed_pct = None
    if i is not None:
        for ln in lines[i + 1:i + 6]:
            decs = numbers_in(ln, 0, 330, decimals=2)
            big = [d for d in decs if d > 1000]
            pct = [d for d in decs if 0 < d < 30]
            if big and pct:
                ed_base, ed_pct = big[0], pct[0]
                break
    out["ed_base"], out["ed_pct"] = ed_base, ed_pct
    return raw


def parse_tod(p, out, notes):
    lines = group_lines(p)
    units, amts, rates = [], [], []
    for ln in lines:
        n_units = [w for w in ln if 290 <= w["x0"] < 330 and re.fullmatch(r"\d[\d,]*", w["text"]) and num(w["text"]) and num(w["text"]) > 0]
        if n_units:
            units.append(num(n_units[0]["text"]))
            r = [num(w["text"]) for w in ln if 340 <= w["x0"] < 400 and re.fullmatch(r"-?\d+\.\d+", w["text"])]
            rates.append(r[0] if r else 0.0)
    for ln in lines:
        if ln[0]["top"] < 60:           # page header / page number
            continue
        a = [w for w in ln if w["x0"] >= 500]
        if a:
            v = numbers_in(a, decimals=2)
            if v and abs(v[0]) >= 100:
                amts.append(v[0])
    out["tod_units"] = units[:4] if len(units) >= 4 else units
    out["tod_rates"] = rates[:4]
    out["tod_amounts_nonzero"] = amts



def parse_solar(pages, out, notes):
    """Existing rooftop/captive solar: generation, export and the plant's real consumption."""
    n = pages.get("notes")
    if n is not None:
        txt = n.extract_text() or ""
        m = re.search(r"otal\s*Solar\s*Generation\s*Units\s*:?\s*([\d,]+)", txt, re.I)
        if m:
            out["solar_gen_kwh"] = float(m.group(1).replace(",", ""))
        m = re.search(r"Incremental\s*Consumption\s*Rebate.*?Rs\.?\s*([\d,]+(?:\.\d+)?)\s*/\s*after.*?on\s*units\s*([\d,]+)",
                      txt, re.I | re.S)
        if m and float(m.group(2).replace(",", "")) > 0:
            out["rebate_rate"] = round(float(m.group(1).replace(",", "")) / float(m.group(2).replace(",", "")), 4)
        m = re.search(r"Ref\s*\w*onsumption\s*:?\s*([\d,]+)", txt, re.I)
        if m:
            out["rebate_ref_units"] = float(m.group(1).replace(",", ""))
    sp = pages.get("solar")
    if sp is not None:
        lines = group_lines(sp)
        i = find_line(lines, r"^TOTAL")
        if i is not None:
            ints = [int(d) for w in lines[i] for d in [re.sub(r"\D", "", w["text"])] if d]
            if len(ints) >= 2 and ints[0] >= ints[1]:
                out["import_kwh"], out["export_kwh"] = float(ints[0]), float(ints[1])
    if out.get("solar_gen_kwh") and out.get("kwh"):
        out["plant_kwh"] = out["kwh"] + out["solar_gen_kwh"]     # billed kWh is net of export
    if out.get("import_kwh") and out.get("export_kwh") and out.get("kwh"):
        if abs(out["import_kwh"] - out["export_kwh"] - out["kwh"]) > 5:
            notes.append(f"Import {out['import_kwh']:,.0f} minus export {out['export_kwh']:,.0f} does not equal the "
                         f"billed {out['kwh']:,.0f} kWh; check the solar figures.")


def parse_history(pages, out, notes):
    """12-month kVAh and power-factor charts. The values come from the PDF's text layer, which may be OCR, so the
    latest bar must equal the billed kVAh and each month is range-checked. Demand is a line graphic with no text
    and is not read here."""
    f, c = pages.get("front"), pages.get("consumption")
    cur = out.get("month")
    if f is None or not cur or not out.get("kvah"):
        return []
    y, mth = int(cur[:4]), int(cur[5:7])
    months = []
    for k in range(11, -1, -1):
        mm = mth - k
        yy = y + (mm - 1) // 12
        months.append(f"{yy}-{(mm - 1) % 12 + 1:02d}")
    digs = sorted((ch for ch in f.chars if not ch.get("upright", True) and ch["text"].isdigit() and ch["size"] < 20),
                  key=lambda ch: ch["x0"])
    groups, last = [], None
    for ch in digs:
        if last is None or ch["x0"] - last > 4:
            groups.append([])
        groups[-1].append(ch)
        last = ch["x0"]
    bars = [(g[0]["x0"], int("".join(ch["text"] for ch in sorted(g, key=lambda ch: -ch["top"]))))
            for g in groups if len(g) >= 4]
    if len(bars) < 8:
        notes.append(f"12-month kVAh chart not read ({len(bars)} bar labels found).")
        return []
    # the bars are evenly spaced; the last blue bar is the billed month, so anchor on it and on the first label
    x_last = bars[-2][0] if abs(bars[-1][1] - out["kvah"]) > 1 else bars[-1][0]
    if abs(max(v for x, v in bars if abs(x - x_last) < 4) - out["kvah"]) > 1:
        notes.append("12-month kVAh chart not used: its last blue bar does not match the billed kVAh.")
        return []
    x_first = bars[0][0]
    step = (x_last - x_first) / 11
    cur_bars = [None] * 12
    for i in range(12):
        near = [v for x, v in bars if abs(x - (x_first + i * step)) < 4]
        cur_bars[i] = float(near[0]) if near else None
    got = sorted(v for v in cur_bars if v)
    med = got[len(got) // 2]
    pfs = [None] * 12      # the chart's power-factor labels lose their decimal point or digits in the text layer
    hist = []
    skipped = []
    for m_, v, pf in zip(months[:-1], cur_bars[:-1], pfs[:-1]):
        if v is None or not (0.3 * med <= v <= 3 * med):
            skipped.append(m_)
            continue
        hist.append({"month": m_, "kvah": float(v), "power_factor": pf})
    notes.append(f"{len(hist)} earlier months were read from the bill's 12-month charts (kVAh). "
                 "The PDF text layer can misread a digit and one wrong digit passes silently, so check each value "
                 "against the chart before relying on them."
                 + (f" Left out (label missing from the PDF text): {', '.join(skipped)}." if skipped else ""))
    return hist


# ------------------------------ validation/repair ------------------------------
def reconcile(out, raw, notes, problems):
    """Use the bill's own formulas to confirm or repair values. Never invents a value:
    a repair is accepted only when it makes the bill add up."""
    units = out.get("billing_units")
    kvah = out.get("kvah")
    if units and kvah and abs(units - kvah) > UNIT_TOL:
        # billing units should equal the kVAh total; trust the meter-reading value
        notes.append(f"Billing units printed {units:,.0f} vs kVAh {kvah:,.0f}; used kVAh.")
        units = kvah
        out["billing_units"] = units
    if units is None:
        units = kvah
        out["billing_units"] = units
    out["billing_unit_basis"] = "kVAh" if units and kvah and abs(units - kvah) <= UNIT_TOL else "units"

    bd, drate = out.get("billed_demand"), out.get("demand_rate")
    cd, pct = out.get("contract_demand"), out.get("min_billing_pct")
    if bd is None and cd and pct and out.get("recorded_md_billing"):
        bd = max(out["recorded_md_billing"], cd * pct / 100)
        out["billed_demand"] = bd
        notes.append("Billed demand not readable; computed as max(recorded, % of contract).")
    if cd and pct and bd and abs(bd - max(cd * pct / 100, out.get("recorded_md_billing") or 0)) > 1:
        problems.append(f"Billed demand {bd:g} does not match max(recorded, {pct:g}% of CD).")

    # TOD zones: units must sum to kVAh; each rate*units must match its amount
    tu, tr, ta = out.get("tod_units") or [], out.get("tod_rates") or [], out.get("tod_amounts_nonzero") or []
    zones = {}
    if len(tu) == 4:
        if kvah and abs(sum(tu) - kvah) > UNIT_TOL:
            diff = kvah - sum(tu)
            fixed = False
            for i in range(4):          # a single misread zone: the others are right, so solve for it
                if abs(sum(tu) - tu[i] + (tu[i] + diff) - kvah) < 0.5 and 0 < tu[i] + diff < kvah:
                    notes.append(f"Zone {'ABCD'[i]} units read {tu[i]:,.0f}; zones must sum to kVAh, used {tu[i] + diff:,.0f}.")
                    tu[i] += diff
                    fixed = True
                    break
            if not fixed:
                problems.append("TOD zone units do not sum to kVAh.")
        if len(ta) >= 2:
            c_amt, d_amt = ta[0], ta[1]
        else:
            c_amt = d_amt = None
        c_rate = tr[2] if len(tr) > 2 else None
        d_rate = tr[3] if len(tr) > 3 else None
        # amounts: prefer units*rate when it matches within 0.05 else trust the amount if the rate*units is off
        for z, (u, r, a) in {"C": (tu[2], c_rate, c_amt), "D": (tu[3], d_rate, d_amt)}.items():
            if r is not None and a is not None and abs(round(u * r, 2) - a) > max(TOL, 0.011 * u):
                calc = round(u * r, 2)
                notes.append(f"TOD zone {z}: printed {a:,.2f}, units x rate = {calc:,.2f}; used the calculation.")
                if z == "C":
                    c_amt = calc
                else:
                    d_amt = calc
        zones = {"A": tu[0], "B": tu[1], "C": tu[2], "D": tu[3]}
        out["tod_zone_units"] = zones
        out["tod_zone_rates"] = {"C": c_rate, "D": d_rate}
        out["tod_zone_amounts"] = {"C": c_amt, "D": d_amt}
        tod_calc = round((c_amt or 0) + (d_amt or 0), 2)
    else:
        tod_calc = None
        problems.append("TOD zone table could not be read.")

    # candidate values per charge: printed (P) and formula (C)
    P = {k: raw.get(k) for k in ("demand_charge", "wheeling_charge", "energy_charge", "tod_charge",
                                  "fuel_adjustment", "duty_tax", "tax_on_sale")}
    C = {}
    if bd and drate:
        C["demand_charge"] = round(bd * drate, 2)
    if units and out.get("wheeling_rate"):
        C["wheeling_charge"] = round(units * out["wheeling_rate"], 2)
    if units and out.get("energy_rate"):
        C["energy_charge"] = round(units * out["energy_rate"], 2)
    if tod_calc is not None:
        C["tod_charge"] = tod_calc
    if units and out.get("fac_ps_per_unit") is not None:
        C["fuel_adjustment"] = round(units * out["fac_ps_per_unit"] / 100, 2)
    total = raw.get("total_current_charges")
    excess = raw.get("excess_demand") or 0.0
    tcs = raw.get("tcs") or 0.0
    grid = raw.get("grid_support_charge") or 0.0

    def ed_formulas(v):
        base = (v["demand_charge"] + v["wheeling_charge"] + v["energy_charge"] + v["tod_charge"]
                + v["fuel_adjustment"])
        pct = out.get("ed_pct") or 7.5
        return [round(base * pct / 100, 2), round((base + grid) * pct / 100, 2)]

    def total_of(v, cr):
        return sum(v[k] for k in P) + grid + excess + tcs - sum(cr.values())

    cr_keys = [k for k in ("incremental_rebate", "bulk_rebate", "lf_incentive") if raw.get(k + "_cands")]
    cr_options = [raw[k + "_cands"] + [0.0] for k in cr_keys]     # a credit is in the total, or it is not
    final, best, chosen_cr = None, None, {}
    keys = [k for k in C if P.get(k) is not None and abs(C[k] - P[k]) > TOL]
    missing = [k for k in P if P[k] is None and k in C]
    base_vals = {k: (P[k] if P[k] is not None else C.get(k)) for k in P}
    if all(v is not None for k, v in base_vals.items() if k != "duty_tax") and total is not None:
        cand_keys = keys + [k for k in missing if k not in keys]
        for assign in itertools.product(*cr_options):      # all credits counted is tried first
            cr = dict(zip(cr_keys, assign))
            for r in range(0, len(cand_keys) + 1):
                for combo in itertools.combinations(cand_keys, r):
                    v = dict(base_vals)
                    for k in combo:
                        v[k] = C[k]
                    cands = [v] if v.get("duty_tax") is not None else []
                    for f in ed_formulas(v):                # duty is derived from the other charges
                        alt = dict(v)
                        alt["duty_tax"] = f
                        cands.append(alt)
                    for cv in cands:
                        if abs(total_of(cv, cr) - total) <= TOL:
                            final, best, chosen_cr = cv, combo, cr
                            break
                    if final:
                        break
                if final:
                    break
            if final:
                break
    if final is None:
        problems.append("Charges do not add up to the printed total; use the fallback reader or check the PDF.")
        final = {k: v for k, v in base_vals.items()}
        chosen_cr = {k: raw[k + "_cands"][0] for k in cr_keys}
    else:
        for k in P:
            if P[k] is not None and abs(final[k] - P[k]) > TOL:
                notes.append(f"{k.replace('_', ' ').title()}: read {P[k]:,.2f}, "
                             f"bill arithmetic gives {final[k]:,.2f}; used {final[k]:,.2f}.")
            elif P[k] is None:
                notes.append(f"{k.replace('_', ' ').title()} was unreadable; derived {final[k]:,.2f} "
                             "from the bill's own formula.")
    for k in P:
        out[k] = final.get(k)
    for k in cr_keys:      # credits are stored as negative amounts so that the line items add up to the total
        used = chosen_cr.get(k, raw[k + "_cands"][0])
        out[k] = -used if used else 0.0
        if not used:
            notes.append(f"{k.replace('_', ' ').title()} is printed on the bill but is not part of the current "
                         "bill total, so it is left out of the line items.")
    out["grid_support_charge"] = grid if raw.get("grid_support_charge") is not None else None
    out["excess_demand"], out["tcs"] = excess, tcs
    out["total_current_charges"] = total
    out["late_fee"] = raw.get("late_fee")

    # soft checks (flag only)
    k_ = out.get("kwh")
    if out.get("tax_on_sale") and k_ and out.get("tax_on_sale_ps"):
        exp = k_ * out["tax_on_sale_ps"] / 100
        if abs(out["tax_on_sale"] - exp) > 0.01 * exp:
            problems.append(f"Tax on sale {out['tax_on_sale']:,.0f} is more than 1% from kWh x rate ({exp:,.0f}).")
    if out.get("power_factor") and k_ and kvah:
        pf_calc = k_ / kvah
        if abs(pf_calc - out["power_factor"]) > 0.01:
            problems.append(f"Printed PF {out['power_factor']} differs from kWh/kVAh = {pf_calc:.3f}.")
    # payable amounts: the bill rounds to the nearest Rs 10
    if total is not None:
        r10 = lambda x: int(round(x / 10.0)) * 10
        out["amount_payable"] = r10(total)                       # after PPD, up to due date
        if out.get("prompt_payment_discount"):
            out["payable_if_paid_early"] = r10(total - out["prompt_payment_discount"])
        if out.get("late_fee"):
            out["payable_after_due"] = r10(total + out["late_fee"])


# ---------------------------------- public API ----------------------------------
def parse_msedcl_pdf(src):
    """src: bytes or file path. Returns dict with ok, current, notes, problems."""
    notes, problems, out, raw = [], [], {}, {}
    fh = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src
    try:
        with pdfplumber.open(fh) as pdf:
            if not any(re.search(r"MAHARASHTRA\s*STATE\s*ELECTRICITY", p.extract_text() or "", re.I) for p in pdf.pages[:2]):
                return {"ok": False, "current": {}, "notes": [], "problems": ["Not an MSEDCL bill."]}
            pages = classify_pages(pdf)
            for need in ("consumption", "charges", "tod"):
                if need not in pages:
                    problems.append(f"Could not find the {need} page.")
            if "front" in pages:
                parse_front(pages["front"], out, notes)
            if "consumption" in pages:
                parse_consumption(pages["consumption"], out, notes)
            if "charges" in pages:
                raw = parse_charges(pages["charges"], out, notes)
            if "tod" in pages:
                parse_tod(pages["tod"], out, notes)
            hist = []
    except Exception as e:                      # corrupted or unusual file
        return {"ok": False, "current": out, "notes": notes, "problems": [f"Parser error: {e}"]}
    if not problems:
        reconcile(out, raw, notes, problems)
    elif raw:
        reconcile(out, raw, notes, problems)
    hist = []
    try:
        with pdfplumber.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src) as pdf2:
            pg = classify_pages(pdf2)
            parse_solar(pg, out, notes)
            hist = parse_history(pg, out, notes)
    except Exception as e:
        notes.append(f"Solar and chart extras could not be read: {e}")
    hard = [p for p in problems if not p.startswith(("Tax on sale", "Printed PF"))]
    # map to the app's reader columns
    out["source"] = "msedcl_parser"
    out.setdefault("fixed_charge", None)
    out["pf_adjustment"] = None
    out["subsidy_rebate"] = None
    out["arrears"] = None
    return {"ok": not hard and out.get("kwh") is not None and out.get("total_current_charges") is not None,
            "current": out, "notes": notes, "problems": problems, "history": hist}


if __name__ == "__main__":
    import json
    import sys
    for f in sys.argv[1:]:
        r = parse_msedcl_pdf(f)
        print("=" * 70, f, "OK" if r["ok"] else "FAILED")
        print(json.dumps(r["current"], indent=1, default=str))
        for n in r["notes"]:
            print("  repaired:", n)
        for p in r["problems"]:
            print("  PROBLEM:", p)


# ------------------------------ app integration ------------------------------
APP_COLS = ["month", "kwh", "kvah", "total_current_charges", "amount_payable", "demand_charge",
            "wheeling_charge", "energy_charge", "tod_charge", "fuel_adjustment", "duty_tax",
            "tax_on_sale", "excess_demand", "tcs", "prompt_payment_discount", "max_demand",
            "contract_demand", "billed_demand", "demand_rate", "energy_rate", "min_billing_pct",
            "pct75_highest_md", "pct75_highest_md_month", "ed_pct", "grid_support_charge",
            "incremental_rebate", "bulk_rebate", "lf_incentive", "rebate_rate",
            "demand_unit", "power_factor", "tariff_category", "source",
            "solar_capacity_kw", "solar_gen_kwh", "export_kwh", "import_kwh"]


def to_app_row(res):
    """Flat dict for the app's editable table. Zone data goes in as tod_a_units ... tod_d_units."""
    c = dict(res["current"])
    row = {k: c.get(k) for k in APP_COLS}
    z = c.get("tod_zone_units") or {}
    for k in "ABCD":
        row[f"tod_{k.lower()}_units"] = z.get(k)
    row["tod_c_rate"] = (c.get("tod_zone_rates") or {}).get("C")
    row["tod_d_rate"] = (c.get("tod_zone_rates") or {}).get("D")
    return row
