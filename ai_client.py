"""
eMart IT: ONE place for every call to Claude (added in v2.8.0).

Which Anthropic key is used:
- Free trial and Plan B (pay per use)      -> eMart IT master key (Railway: ANTHROPIC_API_KEY)
- Plan A (own Claude account)              -> the client's own key, stored encrypted in the
                                              client_ai_keys table. NEVER falls back to the master key.
- Live demo and request-form summaries     -> always the master key (there is no client yet)

Which model: Railway variable AI_MODEL (optional). If it isn't set, Claude Haiku 4.5 is used.

Client keys are encrypted with the Railway variable KEY_ENCRYPTION_SECRET.
If that secret is ever changed, saved client keys can no longer be read and
each Plan A client has to connect their key again.
"""
import os
import base64
import hashlib
from datetime import datetime, timezone

import anthropic

DEFAULT_MODEL = "claude-haiku-4-5-20251001"


def ai_model() -> str:
    return (os.environ.get("AI_MODEL") or DEFAULT_MODEL).strip()


# ---------------------------------------------------------------
# Errors: one clear code for every problem, in plain words
# ---------------------------------------------------------------
ERROR_TEXT = {
    "no_key": "No Anthropic key is connected yet.",
    "bad_key": "Anthropic refused the key: it is wrong, revoked or deleted.",
    "billing": "The Anthropic account has run out of credit or has a billing problem.",
    "no_access": "This Anthropic key is not allowed to use the chatbot's AI model.",
    "rate_limit": "Too many requests at once for this Anthropic account. It recovers by itself within a minute.",
    "overloaded": "Anthropic is very busy right now. It recovers by itself.",
    "server": "Anthropic had a temporary problem or could not be reached.",
    "not_configured": "The AI is not set up on the server.",
    "unknown": "The AI request failed.",
}

# Problems that won't fix themselves: the client (or admin) must act.
NEEDS_ACTION = ("no_key", "bad_key", "billing", "no_access")


class AIError(Exception):
    def __init__(self, code: str, detail: str = "", uses_client_key: bool = False):
        self.code = code if code in ERROR_TEXT else "unknown"
        self.message = ERROR_TEXT[self.code]
        self.detail = detail
        self.uses_client_key = uses_client_key
        super().__init__(f"{self.code}: {self.message} {detail}".strip())


def _map_error(e: Exception, uses_client_key: bool) -> AIError:
    status = getattr(e, "status_code", None)
    text = str(e).lower()
    if "credit balance" in text or status == 402:
        code = "billing"
    elif isinstance(e, anthropic.AuthenticationError) or status == 401:
        code = "bad_key"
    elif isinstance(e, anthropic.PermissionDeniedError) or status == 403:
        code = "no_access"
    elif isinstance(e, anthropic.RateLimitError) or status == 429:
        code = "rate_limit"
    elif status == 529 or "overloaded" in text:
        code = "overloaded"
    elif isinstance(e, (anthropic.APIConnectionError, anthropic.APITimeoutError)) or (status and status >= 500):
        code = "server"
    else:
        code = "unknown"
    return AIError(code, str(e)[:300], uses_client_key)


# ---------------------------------------------------------------
# Encryption of client keys
# ---------------------------------------------------------------
def _fernet():
    secret = (os.environ.get("KEY_ENCRYPTION_SECRET") or "").strip()
    if len(secret) < 32:
        raise AIError("not_configured", "KEY_ENCRYPTION_SECRET is missing or shorter than 32 characters")
    from cryptography.fernet import Fernet
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(secret.encode()).digest()))


def encrypt_key(plain_key: str) -> str:
    return _fernet().encrypt(plain_key.encode()).decode()


def decrypt_key(stored: str) -> str:
    return _fernet().decrypt(stored.encode()).decode()


# ---------------------------------------------------------------
# Which key does this client use?
# ---------------------------------------------------------------
def _sb():
    from database import get_supabase_client
    return get_supabase_client()


def uses_own_key(client_row: dict) -> bool:
    """Plan A is active only when eMart IT has set ALL three (after the payment arrived):
    account paid + plan 'own_key' + setup fee paid. A client entering a key changes nothing."""
    row = client_row or {}
    return (row.get("account_type") == "paid" and row.get("paid_plan") == "own_key"
            and bool(row.get("setup_paid")))


def _master_key() -> str:
    key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        raise AIError("not_configured", "ANTHROPIC_API_KEY is not set")
    return key


def resolve_key(client_id: str = None):
    """Returns (api_key, uses_client_key)."""
    if client_id:
        sb = _sb()
        row = sb.table("clients").select("*").eq("id", client_id).execute()
        if row.data and uses_own_key(row.data[0]):
            saved = sb.table("client_ai_keys").select("key_encrypted").eq("client_id", str(client_id)).execute()
            stored = saved.data[0].get("key_encrypted") if saved.data else None
            if not stored:
                raise AIError("no_key", "", True)
            try:
                return decrypt_key(stored), True
            except AIError:
                raise
            except Exception:
                raise AIError("bad_key", "The saved key could not be read (was KEY_ENCRYPTION_SECRET changed?)", True)
    return _master_key(), False


def _record_key_problem(client_id: str, err: AIError):
    """Remember why a client's own key failed, so the dashboard and admin can show it."""
    if not client_id or err.code not in NEEDS_ACTION:
        return
    try:
        _sb().table("client_ai_keys").update({
            "status": err.code,
            "last_error": err.message,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }).eq("client_id", str(client_id)).execute()
    except Exception as e:
        print(f"Could not record key problem (non-fatal): {e}")


# ---------------------------------------------------------------
# The calls
# ---------------------------------------------------------------
def _pick_key(client_id, use_master):
    if use_master:
        return _master_key(), False
    return resolve_key(client_id)


def ask_claude(system: str, messages: list, max_tokens: int,
               client_id: str = None, use_master: bool = False, api_key: str = None):
    """Normal (non-async) call. Returns Anthropic's response object.
    api_key: only used to test a key before it is saved."""
    if api_key:
        key, own = api_key, True
    else:
        key, own = _pick_key(client_id, use_master)
    try:
        return anthropic.Anthropic(api_key=key).messages.create(
            model=ai_model(), max_tokens=max_tokens, system=system, messages=messages)
    except Exception as e:
        err = _map_error(e, own)
        if own and not api_key:
            _record_key_problem(client_id, err)
        raise err


async def ask_claude_async(system: str, messages: list, max_tokens: int,
                           client_id: str = None, use_master: bool = False):
    """Async call, used by the live chat."""
    key, own = _pick_key(client_id, use_master)
    try:
        return await anthropic.AsyncAnthropic(api_key=key).messages.create(
            model=ai_model(), max_tokens=max_tokens, system=system, messages=messages)
    except Exception as e:
        err = _map_error(e, own)
        if own:
            _record_key_problem(client_id, err)
        raise err


def reply_text(response) -> str:
    return "".join(
        b.text for b in response.content if getattr(b, "type", "") == "text"
    ).strip()
