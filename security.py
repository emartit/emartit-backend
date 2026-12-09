# ============================================
# SECURITY & PRIVACY helpers
# eMart IT Chatbot backend
#
#   - Passwords: slow salted hash (PBKDF2). Old passwords still work and are
#     upgraded automatically the next time the client logs in.
#   - Access checks: admin-only, or "this client (login token) or admin".
#   - Privacy: visitor emails / phone numbers are masked in the admin panel.
#     Revealing them is recorded in the `admin_access_log` table.
# ============================================

import os
import re
import hmac
import hashlib
import secrets
from datetime import datetime, timezone
from typing import Optional

from fastapi import HTTPException

PBKDF2_ITERATIONS = 200_000


# --------------------------------------------
# Passwords
# --------------------------------------------

def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), PBKDF2_ITERATIONS).hex()
    return f"pbkdf2${PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    stored = stored or ""
    if stored.startswith("pbkdf2$"):
        try:
            _, iterations, salt, digest = stored.split("$", 3)
            check = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(iterations)).hex()
            return hmac.compare_digest(check, digest)
        except Exception:
            return False
    # older accounts: plain SHA-256
    return hmac.compare_digest(hashlib.sha256(password.encode()).hexdigest(), stored)


def needs_upgrade(stored: str) -> bool:
    return not (stored or "").startswith("pbkdf2$")


# --------------------------------------------
# Access checks
# --------------------------------------------

def _admin_password() -> str:
    """The admin password comes ONLY from the Railway variable ADMIN_PASSWORD.
    There is no fallback: if it is missing, nobody can sign in as admin."""
    return (os.environ.get("ADMIN_PASSWORD") or "").strip()


def check_admin_password(password: Optional[str]) -> bool:
    expected = _admin_password()
    return bool(expected) and bool(password) and hmac.compare_digest(str(password), expected)


def admin_token_value() -> Optional[str]:
    """The admin sign-in token. Derived from the password, so the token never
    contains the password itself. Changing ADMIN_PASSWORD signs every admin out."""
    pw = _admin_password()
    if not pw:
        return None
    import hashlib as _h
    return "adm_" + _h.sha256(("emartit-admin-v2:" + pw).encode()).hexdigest()


def is_admin(x_admin_token: Optional[str]) -> bool:
    expected = admin_token_value()
    return bool(expected) and bool(x_admin_token) and hmac.compare_digest(str(x_admin_token), expected)


# --------------------------------------------
# Trial lock (v2.9.1): trial dashboards are view-only.
# eMart IT trains the chatbot from the client's documents; editing unlocks
# when the account is paid (Admin -> Payment received - activate).
# --------------------------------------------
LOCK_MESSAGE = ("Your free trial is view-only: eMart IT sets up and trains your chatbot for you. "
                "Editing unlocks as soon as your plan is active. See AI Account for the plans.")


def editing_locked(client_id: str) -> bool:
    from database import get_supabase_client
    res = get_supabase_client().table("clients").select("*").eq("id", str(client_id)).execute()
    row = res.data[0] if res.data else {}
    return (row.get("account_type") or "paid") != "paid"


def require_client_can_edit(client_id: str, x_admin_token: Optional[str] = None):
    """Admin can always edit. A client can edit only when their account is paid."""
    if is_admin(x_admin_token):
        return
    if editing_locked(client_id):
        raise HTTPException(status_code=403, detail=LOCK_MESSAGE)


# --------------------------------------------
# Website lock (v2.9.3): a chatbot answers only on the client's own website(s).
# Empty list = allowed everywhere (so existing installs keep working).
# --------------------------------------------
ALWAYS_ALLOWED_HOSTS = ("emartit.github.io", "emartit.com")   # eMart IT test page, dashboard, own sites
_DOMAIN_RE = re.compile(r"^(?=.{4,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")


def clean_domains(raw) -> list:
    """'https://www.MyBakery.com/contact, shop.mybakery.com' -> ['mybakery.com', 'shop.mybakery.com']"""
    items = raw if isinstance(raw, list) else re.split(r"[\s,;]+", str(raw or ""))
    out = []
    for item in items:
        d = (item or "").strip().lower()
        if not d:
            continue
        d = re.sub(r"^[a-z]+://", "", d).split("/")[0].split("?")[0].split("#")[0].split(":")[0].strip(".")
        if d.startswith("www."):
            d = d[4:]
        if not _DOMAIN_RE.match(d):
            raise ValueError(f"\"{item.strip()}\" doesn't look like a website address (example: mybakery.com).")
        if d not in out:
            out.append(d)
    if len(out) > 10:
        raise ValueError("Up to 10 websites can be added.")
    return out


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def website_allowed(allowed_domains, origin: Optional[str]) -> bool:
    """True if a chat coming from this website (the browser's Origin) may be answered."""
    try:
        domains = clean_domains(allowed_domains)
    except ValueError:
        domains = []
    if not domains:
        return True
    if not origin:
        return True          # not sent by a browser page (cannot be checked)
    host = re.sub(r"^[a-z]+://", "", origin.strip().lower()).split("/")[0].split(":")[0]
    if not host or host == "null":
        return False
    if any(_host_matches(host, d) for d in ALWAYS_ALLOWED_HOSTS):
        return True
    return any(_host_matches(host, d) for d in domains)


CONSENT_REQUIRED_TEXT = ("Please tick the box to confirm that anyone who copies your chatbot code can use it, "
                         "and that those chats are charged to you.")
CHOICE_REQUIRED_TEXT = "Please add your website, or choose to let your chatbot work on any website."


def save_website_choice(client_id: str, domains_raw, any_website: bool, consent: bool,
                        who: str, require_choice: bool) -> dict:
    """v2.9.4: paid chatbots must either be locked to the client's website(s),
    or the client must accept (recorded) that it works on any website.
    Raises ValueError with a plain-English message."""
    domains = clean_domains(domains_raw)
    if domains:
        choice = "locked"
    elif any_website:
        if not consent:
            raise ValueError(CONSENT_REQUIRED_TEXT)
        choice = "any"
    else:
        if require_choice:
            raise ValueError(CHOICE_REQUIRED_TEXT)
        choice = None
    from database import get_supabase_client
    sb = get_supabase_client()
    value = ", ".join(domains) or None
    existing = sb.table("client_settings").select("client_id").eq("client_id", str(client_id)).execute()
    if existing.data:
        sb.table("client_settings").update({"allowed_domains": value}).eq("client_id", str(client_id)).execute()
    else:
        sb.table("client_settings").insert({"client_id": str(client_id), "allowed_domains": value}).execute()
    sb.table("clients").update({
        "website_choice": choice,
        "website_consent_at": datetime.now(timezone.utc).isoformat() if choice else None,
        "website_consent_by": who if choice else None,
    }).eq("id", str(client_id)).execute()
    return {"domains": domains, "choice": choice}


def website_info(client_id: str) -> dict:
    from database import get_supabase_client
    sb = get_supabase_client()
    st = sb.table("client_settings").select("*").eq("client_id", str(client_id)).execute()
    raw = (st.data[0] if st.data else {}).get("allowed_domains") or ""
    try:
        domains = clean_domains(raw)
    except ValueError:
        domains = []
    c = sb.table("clients").select("*").eq("id", str(client_id)).execute()
    row = c.data[0] if c.data else {}
    choice = row.get("website_choice") or ("locked" if domains else None)
    return {"domains": domains, "choice": choice,
            "consent_at": row.get("website_consent_at"), "consent_by": row.get("website_consent_by"),
            "account_type": row.get("account_type") or "paid"}


# --------------------------------------------
# Rate limits (in memory; the backend runs as one copy on Railway)
# --------------------------------------------
import time as _time
from collections import deque as _deque
_RATE = {}


def rate_ok(key: str, limit: int, seconds: int) -> bool:
    """True if this action is allowed. Remembers the times of recent actions per key."""
    now = _time.time()
    q = _RATE.get(key)
    if q is None:
        if len(_RATE) > 50000:          # safety: never let memory grow without limit
            _RATE.clear()
        q = _RATE[key] = _deque()
    while q and q[0] <= now - seconds:
        q.popleft()
    if len(q) >= limit:
        return False
    q.append(now)
    return True


def require_admin(x_admin_token: Optional[str]):
    if not is_admin(x_admin_token):
        raise HTTPException(status_code=401, detail="Unauthorized")


def token_client(token: Optional[str]) -> Optional[str]:
    if not token:
        return None
    from knowledge import verify_client_token
    return verify_client_token(token)


def require_client_or_admin(client_id: str, token: Optional[str], x_admin_token: Optional[str]):
    """Allowed: the admin, or the client itself (valid login token for this client_id)."""
    if is_admin(x_admin_token):
        return
    owner = token_client(token)
    if not owner:
        raise HTTPException(status_code=401, detail="Your session has expired. Please log out and log in again.")
    if str(owner) != str(client_id):
        raise HTTPException(status_code=403, detail="Not allowed.")


# --------------------------------------------
# Privacy: masking visitor contact details for the admin
# --------------------------------------------

_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{6,}\d")


def mask_email(email: str) -> str:
    email = (email or "").strip()
    if "@" not in email:
        return email
    local, domain = email.split("@", 1)
    return (local[:2] if len(local) > 2 else local[:1]) + "•••@" + domain


def mask_phone(phone: str) -> str:
    phone = (phone or "").strip()
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 5:
        return phone
    prefix = "+" if phone.startswith("+") else ""
    return prefix + digits[:3] + "•••••" + digits[-4:]


def mask_text(text: str) -> str:
    """Mask emails and phone numbers inside free text (chat messages)."""
    text = text or ""
    text = _EMAIL_RE.sub(lambda m: mask_email(m.group(0)), text)
    def _phone(m):
        return mask_phone(m.group(0)) if len(re.sub(r"\D", "", m.group(0))) >= 7 else m.group(0)
    return _PHONE_RE.sub(_phone, text)


def mask_contact_fields(row: dict) -> dict:
    row = dict(row)
    if row.get("visitor_email"):
        row["visitor_email"] = mask_email(row["visitor_email"])
    if row.get("visitor_phone"):
        row["visitor_phone"] = mask_phone(row["visitor_phone"])
    for key in ("summary", "message", "notes"):
        if row.get(key):
            row[key] = mask_text(row[key])
    row["masked"] = True
    return row


def log_admin_access(action: str, client_id: str, item_type: str, item_id: str, reason: str = ""):
    """Record that the admin revealed a client's private data."""
    try:
        from database import get_supabase_client
        get_supabase_client().table("admin_access_log").insert({
            "action": action,
            "client_id": str(client_id),
            "item_type": item_type,
            "item_id": str(item_id),
            "reason": (reason or "")[:300],
            "created_at": datetime.now(timezone.utc).isoformat(),
        }).execute()
    except Exception as e:
        print(f"Access log error: {e}")
