"""
eMart IT: Plan A "Connect your Anthropic account" (added in v2.8.1).

The client (or the admin, during a setup call) pastes the client's own Anthropic API key.
Before anything is saved, one tiny test message is sent to Claude with that key.
- Works      -> the key is saved ENCRYPTED. Only the last 4 characters are ever shown again.
- Doesn't    -> nothing is saved and the reason is shown in plain English.

Sign-in is sent in request headers (not in the web address):
  X-Client-Token  = the client's dashboard login token
  X-Admin-Token   = the admin token
The full key is never returned, logged or shown again by any endpoint.
"""
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel

from ai_client import (AIError, ERROR_TEXT, ask_claude, decrypt_key, encrypt_key,
                       _fernet, uses_own_key)

router = APIRouter(prefix="/ai-account", tags=["AI account (Plan A keys)"])

# What to tell the person when a key doesn't work, and how to fix it.
FIX_TEXT = {
    "bad_key": "Anthropic refused this key. Check that you copied the whole key (it starts with sk-ant-) and that it hasn't been deleted in the Anthropic Console.",
    "billing": "This key is valid, but the Anthropic account has no credit. Add credit in the Anthropic Console (Settings → Billing → Buy credits), then try again.",
    "no_access": "This key isn't allowed to use the chatbot's AI model. In the Anthropic Console, check the key's workspace and model permissions, or create a new key.",
    "rate_limit": "Anthropic is limiting requests on this account right now. Wait a minute and try again.",
    "overloaded": "Anthropic is very busy right now. Wait a minute and try again.",
    "server": "Anthropic couldn't be reached. Wait a minute and try again.",
    "not_configured": "The server isn't ready to store keys yet. Please contact eMart IT.",
    "no_key": "No key is connected yet.",
    "unknown": "The test didn't work. Please try again, or contact eMart IT.",
}

PLAN_LABELS = {
    "own_key": "Plan A: Own Claude account",
    "pay_per_use": "Plan B: Pay per use",
}

def _money(name: str, default: float) -> float:
    try:
        return round(float(os.environ.get(name, default)), 4)
    except (TypeError, ValueError):
        return default


def pricing() -> dict:
    """Prices shown to clients (USD). Change them in Railway Variables, no code needed."""
    return {
        "plan_b_per_chat": _money("PLAN_B_PRICE_PER_CHAT", 0.06),
        "plan_b_minimum": _money("PLAN_B_MONTHLY_MINIMUM", 10),
        "plan_b_setup": _money("PLAN_B_SETUP_FEE", 500),     # trial -> Plan B
        "plan_a_setup": _money("PLAN_A_SETUP_FEE", 1000),    # new client straight to Plan A
        "plan_a_switch": _money("PLAN_A_SWITCH_FEE", 500),   # Plan B -> Plan A: pays the difference
        "plan_a_monthly": _money("PLAN_A_MONTHLY_FEE", 0),   # 0 = no monthly fee (decided 08/12/2026)
        "ai_cost_per_chat": _money("EST_AI_COST_PER_CHAT", 0.02),
    }


def _chats_this_month(client_id: str) -> int:
    try:
        now = datetime.now()
        res = _sb().table("usage").select("conversation_count").eq("client_id", str(client_id))\
            .eq("month", now.month).eq("year", now.year).execute()
        return sum(int(r.get("conversation_count") or 0) for r in (res.data or []))
    except Exception as e:
        print(f"Usage read (non-fatal): {e}")
        return 0


KEY_PATTERN = re.compile(r"^sk-ant-[A-Za-z0-9_\-]{10,300}$")


class KeyBody(BaseModel):
    api_key: str


class RequestBody(BaseModel):
    plan: str                            # "own_key" (Plan A) or "pay_per_use" (Plan B)
    website_choice: Optional[str] = None # v2.9.4: "locked" (with domains) or "any" (with consent)
    domains: str = ""
    consent: bool = False


class PlanBody(BaseModel):
    paid_plan: Optional[str] = None      # "own_key", "pay_per_use" or "" (not set)
    setup_paid: Optional[bool] = None


def _sb():
    from database import get_supabase_client
    return get_supabase_client()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check_id(client_id: str):
    try:
        uuid.UUID(str(client_id))
    except ValueError:
        raise HTTPException(status_code=404, detail="Client not found.")


def _who(client_id: str, client_token: Optional[str], admin_token: Optional[str]) -> str:
    """'admin' or 'client'. Anyone else is refused."""
    from security import is_admin, token_client
    _check_id(client_id)
    if is_admin(admin_token):
        return "admin"
    if client_token and token_client(client_token) == str(client_id):
        return "client"
    raise HTTPException(status_code=401, detail="Please sign in again.")


def _log(who: str, action: str, client_id: str, detail: str = ""):
    if who != "admin":
        return
    try:
        from security import log_admin_access
        log_admin_access(action, client_id, "ai_key", detail, "")
    except Exception as e:
        print(f"Access log (non-fatal): {e}")


def _client_row(client_id: str) -> dict:
    res = _sb().table("clients").select("*").eq("id", client_id).execute()
    if not res.data:
        raise HTTPException(status_code=404, detail="Client not found.")
    return res.data[0]


def _key_row(client_id: str) -> Optional[dict]:
    res = _sb().table("client_ai_keys").select("*").eq("client_id", str(client_id)).execute()
    return res.data[0] if res.data else None


def _plan_label(row: dict) -> str:
    acc = row.get("account_type") or "paid"
    if acc == "trial":
        return "Free trial"
    if acc == "expired":
        return "Trial ended"
    return PLAN_LABELS.get(row.get("paid_plan") or "", "Plan B: Pay per use")


# ---------------------------------------------------------------
# Upgrade requests: the client asks, eMart IT invoices, then activates by hand
# ---------------------------------------------------------------
REQUEST_LABELS = {"own_key": "Plan A: Own Claude account", "pay_per_use": "Plan B: Pay per use"}


def _request_fee(row: dict, plan: str) -> float:
    p = pricing()
    if plan == "pay_per_use":
        return p["plan_b_setup"]
    # Plan A: a paying Plan B client only pays the difference
    if row.get("account_type") == "paid":
        return p["plan_a_switch"]
    return p["plan_a_setup"]


def _notify_ghl_upgrade(row: dict, plan: str, fee: float, source: str):
    """Sends the request to GHL (Railway variable GHL_UPGRADE_WEBHOOK). Runs in the background."""
    url = (os.environ.get("GHL_UPGRADE_WEBHOOK") or "").strip()
    if not url:
        print("GHL_UPGRADE_WEBHOOK is not set: upgrade request saved, but no GHL notification sent.")
        return
    payload = {
        "event": "upgrade_requested",
        "client_id": str(row.get("id")),
        "business_name": row.get("business_name") or "",
        "email": row.get("email") or "",
        "current_plan": _plan_label(row),
        "requested_plan": plan,
        "requested_plan_label": REQUEST_LABELS.get(plan, plan),
        "setup_fee": fee,
        "setup_fee_text": f"${fee:,.0f}" if float(fee).is_integer() else f"${fee:,.2f}",
        "source": source,
        "requested_at": _now(),
    }

    def _send():
        try:
            import httpx
            httpx.post(url, json=payload, timeout=10)
        except Exception as e:
            print(f"GHL upgrade webhook error (non-fatal): {e}")

    import threading
    threading.Thread(target=_send, daemon=True).start()


def _save_request(row: dict, plan: str, source: str) -> bool:
    """Saves the request. Returns False if the same request is already waiting (no duplicate emails)."""
    if row.get("plan_request") == plan:
        return False
    fee = _request_fee(row, plan)
    _sb().table("clients").update({
        "plan_request": plan,
        "plan_request_at": _now(),
        "plan_request_fee": fee,
    }).eq("id", row["id"]).execute()
    row.update({"plan_request": plan, "plan_request_fee": fee})
    _notify_ghl_upgrade(row, plan, fee, source)
    return True


def _website(client_id: str) -> dict:
    try:
        from security import website_info
        return website_info(client_id)
    except Exception as e:
        print(f"Website info (non-fatal): {e}")
        return {"domains": [], "choice": None}


def _status(client_id: str) -> dict:
    row = _client_row(client_id)
    key = _key_row(client_id)
    connected = bool(key and key.get("key_encrypted"))
    status = (key or {}).get("status") or ("not_tested" if connected else "no_key")
    if not connected:
        status = "no_key"
    own = uses_own_key(row)
    return {
        "client_id": str(client_id),
        "account_type": row.get("account_type") or "paid",
        "paid_plan": row.get("paid_plan") or "",
        "setup_paid": bool(row.get("setup_paid")),
        "plan_label": _plan_label(row),
        "uses_own_key": own,
        "key": {
            "connected": connected,
            "last4": (key or {}).get("key_last4") or "",
            "status": status,
            "ok": connected and status == "ok",
            "message": "Connected and working." if status == "ok" else FIX_TEXT.get(status, ERROR_TEXT.get(status, "")),
            "checked_at": (key or {}).get("checked_at"),
            "updated_at": (key or {}).get("updated_at"),
        },
        # Plan A client whose chatbot can't answer right now
        "needs_attention": own and not (connected and status == "ok"),
        "editing_locked": (row.get("account_type") or "paid") != "paid",
        "website": _website(client_id),
        "pricing": pricing(),
        "chats_this_month": _chats_this_month(client_id),
        "request": ({
            "plan": row.get("plan_request"),
            "label": REQUEST_LABELS.get(row.get("plan_request"), row.get("plan_request")),
            "fee": row.get("plan_request_fee"),
            "at": row.get("plan_request_at"),
        } if row.get("plan_request") else None),
    }


def _test(api_key: str):
    """One tiny request to Claude with this key. Raises AIError if it fails."""
    ask_claude("You are a connection test. Reply with the single word OK.",
               [{"role": "user", "content": "Test"}], 5, api_key=api_key)


def _fail(err: AIError):
    status = 400 if err.code in ("bad_key", "billing", "no_access", "unknown") else 503
    raise HTTPException(status_code=status, detail=FIX_TEXT.get(err.code, err.message))


# ---------------------------------------------------------------
# Endpoints (client dashboard and admin panel)
# ---------------------------------------------------------------
@router.get("/{client_id}")
def get_ai_account(client_id: str,
                   x_client_token: Optional[str] = Header(None),
                   x_admin_token: Optional[str] = Header(None)):
    _who(client_id, x_client_token, x_admin_token)
    return _status(client_id)


@router.post("/{client_id}/connect")
def connect_key(client_id: str, body: KeyBody,
                x_client_token: Optional[str] = Header(None),
                x_admin_token: Optional[str] = Header(None)):
    who = _who(client_id, x_client_token, x_admin_token)
    _client_row(client_id)
    api_key = re.sub(r"\s+", "", body.api_key or "")
    if not KEY_PATTERN.match(api_key):
        raise HTTPException(status_code=400, detail="That doesn't look like an Anthropic API key. It should start with sk-ant- . Copy the whole key and paste it again.")
    try:
        _fernet()                       # make sure we can store it before testing
        _test(api_key)
        encrypted = encrypt_key(api_key)
    except AIError as e:
        print(f"Key connect failed for client {client_id}: {e.code}")
        _fail(e)

    data = {
        "client_id": str(client_id),
        "key_encrypted": encrypted,
        "key_last4": api_key[-4:],
        "status": "ok",
        "last_error": None,
        "checked_at": _now(),
        "updated_at": _now(),
    }
    sb = _sb()
    if _key_row(client_id):
        sb.table("client_ai_keys").update(data).eq("client_id", str(client_id)).execute()
    else:
        sb.table("client_ai_keys").insert(data).execute()
    _log(who, "connected AI key", client_id, "••••" + api_key[-4:])
    requested = False
    if who == "client":
        row = _client_row(client_id)
        if not uses_own_key(row):
            # Connecting a key = asking for Plan A. Nothing switches until eMart IT confirms payment.
            requested = _save_request(row, "own_key", "key_connected")
    return {"success": True, "upgrade_requested": requested, **_status(client_id)}


@router.post("/{client_id}/test")
def test_saved_key(client_id: str,
                   x_client_token: Optional[str] = Header(None),
                   x_admin_token: Optional[str] = Header(None)):
    _who(client_id, x_client_token, x_admin_token)
    key = _key_row(client_id)
    if not key or not key.get("key_encrypted"):
        raise HTTPException(status_code=400, detail=FIX_TEXT["no_key"])
    sb = _sb()
    try:
        _test(decrypt_key(key["key_encrypted"]))
        sb.table("client_ai_keys").update({"status": "ok", "last_error": None, "checked_at": _now()})\
            .eq("client_id", str(client_id)).execute()
    except Exception as e:
        err = e if isinstance(e, AIError) else AIError("bad_key", "saved key could not be read")
        if err.code in ("bad_key", "billing", "no_access"):
            sb.table("client_ai_keys").update({"status": err.code, "last_error": err.message, "checked_at": _now()})\
                .eq("client_id", str(client_id)).execute()
        result = _status(client_id)
        result["success"] = False
        result["test_message"] = FIX_TEXT.get(err.code, err.message)
        return result
    return {"success": True, "test_message": "The key works. Your chatbot is using your Anthropic account.", **_status(client_id)}


@router.delete("/{client_id}")
def disconnect_key(client_id: str,
                   x_client_token: Optional[str] = Header(None),
                   x_admin_token: Optional[str] = Header(None)):
    who = _who(client_id, x_client_token, x_admin_token)
    _sb().table("client_ai_keys").delete().eq("client_id", str(client_id)).execute()
    _log(who, "removed AI key", client_id)
    return {"success": True, **_status(client_id)}


@router.post("/{client_id}/request")
def request_upgrade(client_id: str, body: RequestBody,
                    x_client_token: Optional[str] = Header(None),
                    x_admin_token: Optional[str] = Header(None)):
    """Client asks for Plan A or Plan B. eMart IT is notified (admin panel + GHL) and sends the invoice."""
    _who(client_id, x_client_token, x_admin_token)
    plan = (body.plan or "").strip()
    if plan not in REQUEST_LABELS:
        raise HTTPException(status_code=400, detail="Unknown plan.")
    row = _client_row(client_id)
    if plan == "own_key" and uses_own_key(row):
        raise HTTPException(status_code=400, detail="You are already on Plan A.")
    if plan == "pay_per_use" and row.get("account_type") == "paid":
        raise HTTPException(status_code=400, detail="You are already on a paid plan.")
    # v2.9.4: before a paid plan, the client chooses where the chatbot may answer
    from security import save_website_choice, is_admin as _is_admin
    if body.website_choice or not _is_admin(x_admin_token):
        choice = (body.website_choice or "").strip()
        if choice not in ("locked", "any"):
            raise HTTPException(status_code=400, detail="Please choose where your chatbot may answer.")
        try:
            save_website_choice(client_id, body.domains if choice == "locked" else "", choice == "any", body.consent,
                                "admin" if _is_admin(x_admin_token) else "client", require_choice=True)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    _save_request(row, plan, "button")
    return {"success": True, **_status(client_id)}


@router.post("/{client_id}/approve")
def approve_upgrade(client_id: str, x_admin_token: Optional[str] = Header(None)):
    """Admin only, after the payment has arrived: activates the requested plan in one step."""
    from security import is_admin
    _check_id(client_id)
    if not is_admin(x_admin_token):
        raise HTTPException(status_code=401, detail="Unauthorized")
    row = _client_row(client_id)
    plan = row.get("plan_request")
    if plan not in REQUEST_LABELS:
        raise HTTPException(status_code=400, detail="This client has no upgrade request waiting.")
    _sb().table("clients").update({
        "account_type": "paid",
        "is_active": True,
        "paid_plan": plan,
        "setup_paid": True,
        "trial_start": None,
        "trial_end": None,
        "plan_request": None,
        "plan_request_at": None,
        "plan_request_fee": None,
    }).eq("id", client_id).execute()
    _log("admin", "approved upgrade (payment received)", client_id, plan)
    result = _status(client_id)
    if result["needs_attention"]:
        result["warning"] = "Activated. This Plan A client has no working key yet, so the chatbot can't answer until a key is connected."
    elif not (result.get("website") or {}).get("choice"):
        result["warning"] = "Activated. Note: this client hasn't chosen a website lock yet, so the chatbot works on any website. Ask them to set it in Embed Code."
    return {"success": True, **result}


@router.post("/{client_id}/decline")
def decline_upgrade(client_id: str, x_admin_token: Optional[str] = Header(None)):
    from security import is_admin
    _check_id(client_id)
    if not is_admin(x_admin_token):
        raise HTTPException(status_code=401, detail="Unauthorized")
    _sb().table("clients").update({"plan_request": None, "plan_request_at": None, "plan_request_fee": None})\
        .eq("id", client_id).execute()
    _log("admin", "declined upgrade request", client_id)
    return {"success": True, **_status(client_id)}


@router.post("/{client_id}/plan")
def set_plan(client_id: str, body: PlanBody, x_admin_token: Optional[str] = Header(None)):
    """Admin only: choose Plan A / Plan B and mark the setup fee as paid."""
    from security import is_admin
    _check_id(client_id)
    if not is_admin(x_admin_token):
        raise HTTPException(status_code=401, detail="Unauthorized")
    _client_row(client_id)
    update = {}
    if body.paid_plan is not None:
        plan = (body.paid_plan or "").strip()
        if plan not in ("own_key", "pay_per_use", ""):
            raise HTTPException(status_code=400, detail="Plan must be own_key or pay_per_use.")
        update["paid_plan"] = plan or None
    if body.setup_paid is not None:
        update["setup_paid"] = bool(body.setup_paid)
    if update:
        _sb().table("clients").update(update).eq("id", client_id).execute()
        _log("admin", "changed plan", client_id, ", ".join(f"{k}={v}" for k, v in update.items()))
    result = _status(client_id)
    if result["needs_attention"]:
        result["warning"] = "This client is on Plan A but has no working key, so the chatbot can't answer until a key is connected."
    elif result["paid_plan"] == "own_key" and (result["account_type"] != "paid" or not result["setup_paid"]):
        result["warning"] = "Plan A switches on only when the account is paid AND \"Setup fee paid\" is ticked. Until then the chatbot runs on the eMart IT key."
    return {"success": True, **result}
