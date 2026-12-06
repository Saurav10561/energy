"""
access.py - per-customer access codes and a daily AI-call cap for the pilot.
No Streamlit import, so it can be tested on its own.

Secrets format (.streamlit/secrets.toml):

    APP_PASSWORD = "your-admin-password"     # optional; you, unlimited AI use
    DAILY_AI_LIMIT = 30                      # optional; AI calls per customer per day (default 30)

    [ACCESS_CODES]                           # one line per customer; delete a line to cut that customer off
    "PUNE-7K2M" = "Sharma Plastics"
    "NSK-4P9Q"  = "Joshi Castings|2026-12-31"   # optional expiry date after the |

If neither APP_PASSWORD nor ACCESS_CODES is set, the app stays open (same as before).
"""
import hmac
import json
import os
import threading
from datetime import date

ADMIN_LABEL = "admin"
_LOCK = threading.Lock()


def parse_codes(table):
    """table: mapping code -> 'Label' or 'Label|YYYY-MM-DD'. Returns {code: (label, expiry_date_or_None)}."""
    out = {}
    for code, val in dict(table or {}).items():
        label, _, exp = str(val).partition("|")
        expiry = None
        if exp.strip():
            try:
                expiry = date.fromisoformat(exp.strip())
            except ValueError:
                expiry = None  # unreadable date: treat as no expiry rather than lock the customer out
        out[str(code).strip()] = (label.strip() or str(code), expiry)
    return out


def check_login(entered, admin_password, codes, today=None):
    """Returns (ok, label, message). Compares in constant time."""
    today = today or date.today()
    e = (entered or "").strip()
    if not e:
        return False, None, ""
    if admin_password and hmac.compare_digest(e.encode(), str(admin_password).encode()):
        return True, ADMIN_LABEL, ""
    for code, (label, expiry) in codes.items():
        if hmac.compare_digest(e.upper().encode(), code.upper().encode()):
            if expiry and today > expiry:
                return False, None, f"This access code expired on {expiry:%d %b %Y}. Please contact your auditor."
            return True, label, ""
    return False, None, "Wrong code or password."


class UsageStore:
    """Counts AI calls per user per day. Kept in a JSON file so a refresh or restart does not reset it;
    if the file cannot be written (read-only host) it falls back to memory for this process."""

    def __init__(self, path="ai_usage.json"):
        self.path = path
        self.mem = {}
        self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                self.mem = json.load(f)
        except Exception:
            self.mem = {}

    def _save(self):
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.mem, f)
            os.replace(tmp, self.path)
        except Exception:
            pass

    @staticmethod
    def _key(user, day):
        return f"{user}|{day.isoformat()}"

    def used(self, user, day=None):
        return int(self.mem.get(self._key(user, day or date.today()), 0))

    def add(self, user, n=1, day=None):
        day = day or date.today()
        with _LOCK:
            k = self._key(user, day)
            self.mem[k] = int(self.mem.get(k, 0)) + n
            # keep the file small: drop entries older than 7 days
            for old in [x for x in self.mem if date.fromisoformat(x.split("|")[1]) < date.fromordinal(day.toordinal() - 7)]:
                del self.mem[old]
            self._save()
            return self.mem[k]

    def remaining(self, user, limit, day=None):
        if user == ADMIN_LABEL or limit <= 0:
            return None  # unlimited
        return max(0, limit - self.used(user, day))
