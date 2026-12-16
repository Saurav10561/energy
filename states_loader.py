"""Loads states.json and turns a state's program list into safe, display-ready lines for the app."""
import json
from datetime import date, datetime
from pathlib import Path

_PATH = Path(__file__).with_name("states.json")
_DATA = json.loads(_PATH.read_text())

STALE_DAYS = 90


def get_state(code):
    return _DATA["states"].get((code or "").upper())


def rebate_blockers():
    return _DATA["defaults"]["rebate_blockers"]


def skip_rules():
    return _DATA["defaults"]["skip_or_low_value_rules"]


def baby_steps():
    return _DATA["defaults"]["baby_steps_order"]


def _age_days(as_of):
    if not as_of:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m"):
        try:
            return (date.today() - datetime.strptime(as_of, fmt).date()).days
        except ValueError:
            continue
    return None


def program_lines(code):
    """One display line per program. Amounts are never shown unless status is active_verified and show_amounts is true."""
    st = get_state(code)
    if not st or not st.get("researched"):
        return [("info", "No rebate data for this state yet. Check your utility and state energy office before work starts.")]
    lines = []
    for p in st["programs"]:
        age = _age_days(p.get("status_as_of"))
        stale = age is not None and age > STALE_DAYS
        level = "ok" if p["status"] == "active_verified" and not stale else "warn"
        text = f"{p['name']}: {p['status'].replace('_', ' ')}. {p.get('status_note', '')}"
        if stale:
            text += f" (last checked {p['status_as_of']}, may be out of date)"
        lines.append((level, text + " Verify with the program before work starts."))
    return lines


def all_states():
    """Every state entry keyed by postal code."""
    return _DATA["states"]
