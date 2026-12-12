"""Optional Cloudflare Workers AI scoring via Clef-flash and Clairic-flash.

Uses:
- ``@cf/cloudflare/clef-flash`` for calibrated yes/no semantic checks against the
  fixed Ontario listing rubric (eliminating regex false positives like "no parking").
- ``@cf/cloudflare/clairic-flash`` for typed rent/bedroom/neighbourhood extraction
  and a market rent estimate.

Activated automatically when ``CF_API_KEY`` is set in ``.env`` or the environment.
If ``CF_API_KEY`` is missing, invalid, or Cloudflare returns an error, every entry
point returns ``None`` cleanly so ``scoring.py`` falls back to local Python rules.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Any

import requests

CF_API_BASE = "https://api.cloudflare.com/client/v4"
CLEF_MODEL = "@cf/cloudflare/clef-flash"
CLAIRIC_MODEL = "@cf/cloudflare/clairic-flash"

_SESSION = requests.Session()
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

CLAIRIC_FIELDS: dict[str, dict[str, Any]] = {
    "monthly_rent_cad": {
        "type": "number",
        "decimals": 0,
        "unit": "CAD",
        "instructions": "Monthly rent amount in CAD only; ignore security, damage, or key deposits",
    },
    "bedrooms": {
        "type": "number",
        "decimals": 0,
        "instructions": "Number of bedrooms (0 for bachelor or studio)",
    },
    "neighbourhood": {
        "type": "text",
        "instructions": "General neighbourhood, city, or intersection where the rental is located",
    },
    "estimated_market_rent_cad": {
        "type": "estimate",
        "min": 600,
        "max": 8000,
        "step": 50,
        "instructions": "Typical Ontario monthly rent in CAD for a rental unit of this size and area",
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
        resp = _SESSION.get(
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


def _post_cf(url: str, api_key: str, payload: dict[str, Any], timeout: int = 12) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(2):
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code in (502, 503, 504) and attempt == 0:
            time.sleep(0.25)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("Cloudflare Workers AI request failed")


def _run_clef(api_key: str, account_id: str, text: str) -> dict[str, float] | None:
    data = _post_cf(
        f"{CF_API_BASE}/accounts/{account_id}/ai/run/{CLEF_MODEL}",
        api_key,
        {
            "model": "clef-flash",
            "state": text,
            "questions": CLEF_RUBRIC_QUESTIONS,
        },
        timeout=12,
    )
    answers = _unwrap_answers(data)
    if not answers:
        return None
    probs: dict[str, float] = {}
    for qid, ans in answers.items():
        if isinstance(ans, dict) and isinstance(ans.get("noul"), (int, float)):
            probs[qid] = float(ans["noul"])
    return probs or None


def _run_clairic(api_key: str, account_id: str, text: str) -> dict[str, Any] | None:
    data = _post_cf(
        f"{CF_API_BASE}/accounts/{account_id}/ai/run/{CLAIRIC_MODEL}",
        api_key,
        {
            "model": "clairic-flash",
            "state": text,
            "fields": CLAIRIC_FIELDS,
        },
        timeout=12,
    )
    answers = _unwrap_answers(data)
    if not answers:
        return None

    def _val(field: str) -> Any:
        item = answers.get(field)
        return item.get("value") if isinstance(item, dict) else None

    est = answers.get("estimated_market_rent_cad")
    market_est = None
    if isinstance(est, dict) and est.get("median") is not None:
        market_est = {
            "median": est.get("median"),
            "p10": est.get("p10"),
            "p90": est.get("p90"),
        }

    return {
        "monthly_rent_cad": _val("monthly_rent_cad"),
        "bedrooms": _val("bedrooms"),
        "neighbourhood": _val("neighbourhood"),
        "estimated_market_rent_cad": market_est,
    }


def evaluate_with_cloudflare(text: str) -> dict[str, Any] | None:
    """Run Clef-flash and Clairic-flash in parallel; return None on missing key or error."""
    if not text.strip():
        return None
    api_key, account_id = get_cf_credentials()
    if not api_key or not account_id:
        return None

    t0 = time.perf_counter()
    clef_probs: dict[str, float] | None = None
    extracted: dict[str, Any] | None = None

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_clef = pool.submit(_run_clef, api_key, account_id, text)
            f_clairic = pool.submit(_run_clairic, api_key, account_id, text)
            try:
                clef_probs = f_clef.result()
            except Exception:
                clef_probs = None
            try:
                extracted = f_clairic.result()
            except Exception:
                extracted = None
    except Exception:
        return None

    if not clef_probs and not extracted:
        return None

    return {
        "clef_probs": clef_probs or {},
        "extracted": extracted,
        "cf_elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }
