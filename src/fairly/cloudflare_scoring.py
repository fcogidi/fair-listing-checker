"""Optional Cloudflare Workers AI scoring via Clef-flash.

Uses ``@cf/cloudflare/clef-flash`` for calibrated yes/no semantic checks against
the fixed Ontario listing rubric (avoiding regex false positives like "no parking").

Activated automatically when ``CF_API_KEY`` is set in ``.env`` or the environment.
If ``CF_API_KEY`` is missing, invalid, or Cloudflare returns an error, returns
``None`` cleanly so ``scoring.py`` falls back to local Python rules.
"""

import os
import time
from typing import Any

import requests

CF_API_BASE = "https://api.cloudflare.com/client/v4"
CLEF_MODEL = "@cf/cloudflare/clef-flash"

_DISCOVERED_ACCOUNT_ID: str | None = None

# Semantic rubric questions sent to Clef-flash in one batched call.
CLEF_RUBRIC_QUESTIONS: dict[str, dict[str, str]] = {
    "unit_size": {
        "type": "noul",
        "instructions": "Does the rental ad clearly state the unit type, bedroom/bathroom count, or size?",
    },
    "availability_lease": {
        "type": "noul",
        "instructions": "Does the rental ad state a lease term (such as 12-month lease or month-to-month)?",
    },
    "neighbourhood": {
        "type": "noul",
        "instructions": "Does the rental ad identify the general neighbourhood, city, or major intersection?",
    },
    "unit_features": {
        "type": "noul",
        "instructions": "Does the rental ad describe concrete physical features or upgrades of the unit (such as light, renovated kitchen, appliances, balcony, or layout)?",
    },
    "monthly_rent": {
        "type": "noul",
        "instructions": "Does the rental ad clearly state the monthly rent price (excluding deposits or fees)?",
    },
    "utilities": {
        "type": "noul",
        "instructions": "Does the rental ad clearly state which utilities (such as heat, water, or hydro) are included or paid separately?",
    },
    "viewing_cta": {
        "type": "noul",
        "instructions": "Does the rental ad explain how to inquire, apply, or schedule a viewing?",
    },
    "accessibility_service_animals": {
        "type": "noul",
        "instructions": "Does the rental ad note physical accessibility details (such as step-free entry, elevator, or stairs) or clearly state that service animals are welcome?",
    },
    "amenities": {
        "type": "noul",
        "instructions": "Does the rental ad state that practical amenities (such as laundry, parking, storage, or air conditioning) are actually available, rather than saying none are included?",
    },
    "nearby_highlights": {
        "type": "noul",
        "instructions": "Does the rental ad highlight nearby transit, parks, grocery stores, schools, or neighbourhood services?",
    },
}


def get_cf_credentials() -> tuple[str, str]:
    """Return (api_key, account_id) from env, auto-discovering account_id once if omitted."""
    global _DISCOVERED_ACCOUNT_ID

    api_key = (
        os.environ.get("CF_API_KEY", "").strip()
        or os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
        or os.environ.get("CLOUDFLARE_AUTH_TOKEN", "").strip()
    )
    if not api_key:
        return "", ""

    account_id = (
        os.environ.get("CF_ACCOUNT_ID", "").strip()
        or os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        or (_DISCOVERED_ACCOUNT_ID or "")
    )
    if account_id:
        return api_key, account_id

    try:
        resp = requests.get(
            f"{CF_API_BASE}/accounts",
            headers={"Authorization": f"Bearer {api_key}"},
            params={"per_page": 1},
            timeout=4,
        )
        if resp.ok:
            accounts = resp.json().get("result") or []
            if accounts and accounts[0].get("id"):
                _DISCOVERED_ACCOUNT_ID = str(accounts[0]["id"])
                return api_key, _DISCOVERED_ACCOUNT_ID
    except Exception:
        pass
    return api_key, ""


def is_cloudflare_configured() -> bool:
    api_key = (
        os.environ.get("CF_API_KEY", "").strip()
        or os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
        or os.environ.get("CLOUDFLARE_AUTH_TOKEN", "").strip()
    )
    return bool(api_key)


def _unwrap_answers(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    if isinstance(data.get("result"), dict) and isinstance(data["result"].get("answers"), dict):
        return data["result"]["answers"]
    if isinstance(data.get("answers"), dict):
        return data["answers"]
    return {}


def evaluate_with_cloudflare(text: str) -> dict[str, Any] | None:
    """Run Clef-flash semantic rubric checks; return None on missing key or error."""
    if not text.strip():
        return None
    api_key, account_id = get_cf_credentials()
    if not api_key or not account_id:
        return None

    t0 = time.perf_counter()
    url = f"{CF_API_BASE}/accounts/{account_id}/ai/run/{CLEF_MODEL}"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": "clef-flash",
        "state": text,
        "questions": CLEF_RUBRIC_QUESTIONS,
    }

    try:
        data: dict[str, Any] | None = None
        for attempt in range(2):
            resp = requests.post(url, headers=headers, json=payload, timeout=10)
            if resp.status_code in (502, 503, 504) and attempt == 0:
                time.sleep(0.25)
                continue
            resp.raise_for_status()
            data = resp.json()
            break
    except Exception:
        return None

    answers = _unwrap_answers(data or {})
    probs: dict[str, float] = {}
    for qid, ans in answers.items():
        if isinstance(ans, dict) and isinstance(ans.get("noul"), (int, float)):
            probs[qid] = float(ans["noul"])

    if not probs:
        return None

    return {
        "clef_probs": probs,
        "cf_elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }
