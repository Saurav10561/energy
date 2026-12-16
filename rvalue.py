"""R-value gap calculator: current R from material and depth, gap to a target, and inches to add."""
import math

# Typical R per inch. Real products vary, so the product label always wins.
R_PER_INCH = {
    "Fiberglass batt": 3.2,
    "Loose-fill fiberglass": 2.5,
    "Blown cellulose": 3.5,
    "Mineral wool batt": 3.3,
    "EPS foam board": 4.0,
    "XPS foam board": 5.0,
    "Polyiso foam board": 6.0,
    "Open-cell spray foam": 3.7,
    "Closed-cell spray foam": 6.5,
}
MATERIALS = list(R_PER_INCH)
ADD_MATERIALS = ["Blown cellulose", "Loose-fill fiberglass", "Fiberglass batt", "Mineral wool batt",
                 "XPS foam board", "Closed-cell spray foam"]
COMPONENTS = ["Attic floor", "Walls", "Basement or crawl walls", "Floor over unheated space", "Other"]

# Rough allowance for existing insulation that is settled, compressed or patchy. Not a measurement.
CONDITION = {"Good, even coverage": 1.0, "Settled, compressed or uneven (rough 15% allowance)": 0.85}


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def current_r(material, depth_in, factor=1.0):
    rpi = R_PER_INCH.get(material)
    d = _num(depth_in)
    if rpi is None or d is None or d < 0:
        return None
    return round(d * rpi * factor, 1)


def inches_to_add(gap_r, add_material):
    rpi = R_PER_INCH.get(add_material)
    if not rpi or gap_r <= 0:
        return 0.0
    return round(gap_r / rpi, 1)


def gap_table(rows, add_material, condition, attic_target=None):
    """rows: iterable of dicts with component, material, depth_in, target_r (0 or blank = use the default).
    Returns one result dict per usable row."""
    factor = CONDITION.get(condition, 1.0)
    out = []
    for r in rows:
        comp, mat = r.get("component"), r.get("material")
        if not comp or not mat:
            continue
        cur = current_r(mat, r.get("depth_in"), factor)
        tgt = _num(r.get("target_r"))
        if not tgt:
            tgt = attic_target if comp == "Attic floor" else None
        res = {"component": comp, "material": mat, "depth_in": _num(r.get("depth_in")),
               "current_r": cur, "target_r": tgt, "gap_r": None, "add_inches": None, "status": ""}
        if cur is None:
            res["status"] = "Enter the depth"
        elif not tgt:
            res["status"] = "Enter a target R-value"
        else:
            gap = round(max(tgt - cur, 0), 1)
            res["gap_r"] = gap
            res["add_inches"] = inches_to_add(gap, add_material)
            res["status"] = "Meets target" if gap == 0 else f"Short by R-{gap:g}"
        out.append(res)
    return out
