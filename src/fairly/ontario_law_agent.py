"""Single-pass grounded RAG reviewer for Ontario rental housing adverts.

Architecture:
- Pre-cached official OHRC rental housing pages (ontario_law_cache.json) loaded
  into memory at startup so retrieval takes ~1-2 ms and survives Wi-Fi drops.
- Static system prompt containing the full OHRC Fair Rental Ad Fact Sheet
  (~1,475 tokens) so provider prefix caching applies across requests.
- Fast local keyword/topic retrieval pulls up to 4 targeted excerpts from the
  other 4 cached OHRC policy chapters per advert.
- One direct OpenRouter chat completion call (reusing an HTTP keep-alive
  session) replaces the multi-turn LangChain tool-calling loop.
- Deterministic Python span alignment computes exact [start, end] offsets for
  every flagged phrase.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from bs4 import BeautifulSoup
import requests

from fairly.cloudflare_scoring import evaluate_with_cloudflare
from fairly.scoring import load_rubric, score_listing

DEFAULT_MODEL = "google/gemini-4-hydrogen"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CACHE_FILE = Path(__file__).resolve().parent / "ontario_law_cache.json"

ONTARIO_LAW_SOURCES = {
    "ohrc_fair_ad_factsheet": {
        "title": "OHRC: Writing a fair rental housing ad (fact sheet)",
        "url": "https://www.ohrc.on.ca/en/writing-fair-rental-housing-ad-fact-sheet",
        "topics": (
            "Fair rental ads, protected grounds, openly discriminatory phrases "
            "(adult building, not suitable for children, no ODSP, proof of employment, "
            "mature couple), subtle preferences (single professional, female student, "
            "working folks), not soundproof, no pets / service animals, shared "
            "kitchen/bathroom exception, credit/income checks, guarantors, 30% rent-to-income ratio."
        ),
    },
    "ohrc_code_section": {
        "title": "OHRC Policy Chapter III: The Ontario Human Rights Code",
        "url": "https://www.ohrc.on.ca/en/policy-human-rights-and-rental-housing/iii-ontario-human-rights-code",
        "topics": (
            "Ontario Human Rights Code statutory provisions (sections 2, 13, 21), "
            "all protected grounds (race, colour, ethnic origin, citizenship, place of origin, "
            "creed, sex, sexual orientation, gender identity, gender expression, age, "
            "marital status, family status, disability, receipt of public assistance), "
            "Ontario Regulation 290/98, shared accommodation exception."
        ),
    },
    "ohrc_identifying_discrimination": {
        "title": "OHRC Policy Chapter V: Identifying discrimination in rental housing",
        "url": "https://www.ohrc.on.ca/en/policy-human-rights-and-rental-housing/v-identifying-discrimination-rental-housing",
        "topics": (
            "Rental advertising rules, Section 13 notices, tenant screening, income and credit history, "
            "newcomers, students, families with children, occupancy rules, race, "
            "sexual orientation, disability, social assistance."
        ),
    },
    "ohrc_duty_to_accommodate": {
        "title": "OHRC Policy Chapter VI: The duty to accommodate",
        "url": "https://www.ohrc.on.ca/en/policy-human-rights-and-rental-housing/vi-duty-accommodate",
        "topics": (
            "Disability accommodation, service animals (guide dogs), accessibility, "
            "family status, creed, undue hardship."
        ),
    },
    "ohrc_policy_overview": {
        "title": "OHRC: Policy on human rights and rental housing (Overview)",
        "url": "https://www.ohrc.on.ca/en/policy-human-rights-and-rental-housing",
        "topics": (
            "Overview of housing human rights in Ontario, protected grounds, "
            "choosing tenants under Regulation 290/98, special programs, "
            "when the Code does not apply."
        ),
    },
    "ontario_standard_lease_guide": {
        "title": "Government of Ontario: Guide to Ontario's standard lease (RTA)",
        "url": "https://www.ontario.ca/page/guide-ontarios-standard-lease",
        "topics": (
            "Residential Tenancies Act standard lease rules, rent deposit (last month's rent only), "
            "key deposit limits, void additional terms (no pets, no guests or roommates, "
            "damage deposits, pet deposits, illegal fees or penalties, shifting landlord repairs)."
        ),
    },
    "ltb_entry_guideline_19": {
        "title": "LTB Interpretation Guideline 19: The Landlord's Right of Entry (RTA ss. 26-27)",
        "url": "https://tribunalsontario.ca/documents/ltb/Interpretation%20Guidelines/19%20-%20The%20Landlords%20Right%20of%20Entry%20into%20a%20Rental%20Unit.html",
        "topics": (
            "Landlord right of entry under RTA sections 26 and 27, 24 hours written notice "
            "between 8:00 a.m. and 8:00 p.m., entry without notice only for emergencies or consent, "
            "reasonable enjoyment and privacy."
        ),
    },
}

_ALLOWED_URLS = {info["url"] for info in ONTARIO_LAW_SOURCES.values()} | {
    "https://www.ontario.ca/laws/statute/90h19",
    "https://www.ontario.ca/laws/regulation/980290",
    "https://www.ontario.ca/laws/statute/06r17",
    "https://www.ontario.ca/laws/regulation/060516",
}

_DOC_CACHE: dict[str, dict[str, Any]] = {}
_CACHE_META: dict[str, Any] = {"source": "unloaded", "cached_at": None, "doc_count": 0}
_HTTP_SESSION = requests.Session()

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "will", "should", "must",
    "about", "into", "onto", "your", "their", "they", "them", "who", "what",
    "when", "where", "which", "how", "ontario", "rental", "housing", "law",
    "unit", "bedroom", "apartment", "month", "near", "bright", "clean", "call",
}

# Topic triggers augment raw ad tokens so subtle phrasing still pulls the right chapter chunks.
_TOPIC_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(kid|child|children|adult|family|families|soundproof|noisy|little ones|quiet)\b", re.I),
     "family status children adult building soundproof"),
    (re.compile(r"\b(odsp|welfare|assistance|employ|working|job|9-to-5|income|30%|ratio|credit|guarantor|cosign|co-sign)\b", re.I),
     "public assistance income credit history guarantor 290/98 ratio"),
    (re.compile(r"\b(pet|dog|cat|animal|wheelchair|disab|accessib)\b", re.I),
     "disability service animal guide dog duty to accommodate"),
    (re.compile(r"\b(citizen|newcomer|immigrant|canadian|origin|english|accent|race|black|indigenous|religion|christian|muslim|halal)\b", re.I),
     "citizenship place of origin race creed newcomers"),
    (re.compile(r"\b(female|male|women|men|girl|boy|lgbt|gay|lesbian|trans|couple|single|married|student|senior|mature|young)\b", re.I),
     "sex marital status age sexual orientation gender identity student"),
    (re.compile(r"\b(deposit|damage|security|fee|penalty|key|cheque|check|post[- ]?dated|auto[- ]?debit|pre[- ]?authorized)\b", re.I),
     "rent deposit damage deposit pet deposit key deposit additional terms void standard lease"),
    (re.compile(r"\b(drop by|enter|entry|anytime|inspect|inspection|notice|guest|guests|overnight|roommate|occupant|repair|maintenance)\b", re.I),
     "right of entry 24 hours written notice section 27 guests roommates repairs void additional terms"),
]

_RESPONSE_SCHEMA: dict[str, Any] = {
    "name": "ontario_rental_ad_review",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "status": {"type": "string", "enum": ["pass", "flagged"]},
            "overall_observation": {"type": "string"},
            "suggested_copy": {"type": "string"},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "phrase": {"type": "string"},
                        "severity": {"type": "string", "enum": ["direct", "subtle"]},
                        "law_source": {
                            "type": "string",
                            "enum": ["Ontario Human Rights Code", "Residential Tenancies Act"],
                        },
                        "ground": {"type": "string"},
                        "observation": {"type": "string"},
                        "citation_label": {"type": "string"},
                        "citation_url": {"type": "string"},
                        "source_excerpt": {"type": "string"},
                        "suggested_rewrite": {"type": "string"},
                    },
                    "required": [
                        "phrase",
                        "severity",
                        "law_source",
                        "ground",
                        "observation",
                        "citation_label",
                        "citation_url",
                        "source_excerpt",
                        "suggested_rewrite",
                    ],
                },
            },
        },
        "required": ["status", "overall_observation", "suggested_copy", "findings"],
    },
}


def _clean_html_to_chunks(html: str) -> tuple[str, list[dict[str, str]]]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "form", "aside"]):
        tag.decompose()

    main = (
        soup.find("article")
        or soup.find("main")
        or soup.find(id="main-content")
        or soup.body
        or soup
    )

    chunks: list[dict[str, str]] = []
    current_heading = "Overview"
    buffer: list[str] = []
    buffer_len = 0

    def flush() -> None:
        nonlocal buffer, buffer_len
        if buffer:
            text = "\n".join(buffer).strip()
            if len(text) >= 40:
                chunks.append({"heading": current_heading, "text": text})
            buffer = []
            buffer_len = 0

    for el in main.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        txt = " ".join(el.get_text(" ", strip=True).split())
        if not txt or len(txt) < 4:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            flush()
            current_heading = txt[:140]
        else:
            prefix = "- " if el.name == "li" else ""
            piece = prefix + txt
            if buffer_len + len(piece) > 850 and buffer:
                flush()
            buffer.append(piece)
            buffer_len += len(piece) + 1

    flush()
    full_text = "\n\n".join(f"## {c['heading']}\n{c['text']}" for c in chunks)
    return full_text, chunks


def _fetch_remote_document(doc_id: str) -> dict[str, Any]:
    meta = ONTARIO_LAW_SOURCES[doc_id]
    resp = _HTTP_SESSION.get(
        meta["url"],
        timeout=15,
        headers={"User-Agent": "FairListingChecker-HackathonPrototype/1.0"},
    )
    resp.raise_for_status()
    full_text, chunks = _clean_html_to_chunks(resp.text)
    return {
        "doc_id": doc_id,
        "title": meta["title"],
        "url": meta["url"],
        "full_text": full_text,
        "chunks": chunks,
    }


def _save_disk_cache() -> None:
    payload = {
        "cached_at": datetime.now(timezone.utc).isoformat(),
        "documents": _DOC_CACHE,
    }
    CACHE_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _CACHE_META.update(
        {
            "source": "local disk cache",
            "cached_at": payload["cached_at"],
            "doc_count": len(_DOC_CACHE),
        }
    )


def load_or_warm_cache(force_refresh: bool = False) -> dict[str, Any]:
    """Load official Ontario law pages from ontario_law_cache.json, or download and save them."""
    if not force_refresh and _DOC_CACHE and len(_DOC_CACHE) == len(ONTARIO_LAW_SOURCES):
        return dict(_CACHE_META)

    if not force_refresh and CACHE_FILE.exists():
        try:
            raw = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            docs = raw.get("documents", {})
            if isinstance(docs, dict) and all(k in docs for k in ONTARIO_LAW_SOURCES):
                _DOC_CACHE.clear()
                _DOC_CACHE.update(docs)
                _CACHE_META.update(
                    {
                        "source": "local disk cache",
                        "cached_at": raw.get("cached_at"),
                        "doc_count": len(_DOC_CACHE),
                    }
                )
                return dict(_CACHE_META)
        except Exception:
            pass

    errors = []
    for doc_id in ONTARIO_LAW_SOURCES:
        if not force_refresh and doc_id in _DOC_CACHE:
            continue
        try:
            _DOC_CACHE[doc_id] = _fetch_remote_document(doc_id)
        except Exception as err:
            errors.append(f"{doc_id}: {err}")

    if _DOC_CACHE:
        _save_disk_cache()

    meta = dict(_CACHE_META)
    meta["errors"] = errors
    return meta


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]


def _retrieve_supporting_excerpts(text: str, shared: bool, top_k: int = 4) -> list[dict[str, str]]:
    """Fast local retrieval (~1-2 ms) across the 4 supplemental OHRC policy chapters."""
    hint_terms = [terms for pat, terms in _TOPIC_HINTS if pat.search(text)]
    if shared:
        hint_terms.append("shared accommodation bathroom kitchen owner family section 21")

    query_tokens = list(dict.fromkeys(_tokenize(text + " " + " ".join(hint_terms))))
    if not query_tokens:
        return []

    scored: list[tuple[float, dict[str, str]]] = []
    for doc_id in (
        "ohrc_code_section",
        "ohrc_identifying_discrimination",
        "ohrc_duty_to_accommodate",
        "ohrc_policy_overview",
        "ontario_standard_lease_guide",
        "ltb_entry_guideline_19",
    ):
        doc = _DOC_CACHE.get(doc_id)
        if not doc:
            continue
        for chunk in doc["chunks"]:
            haystack = f"{chunk['heading']} {chunk['text']}".lower()
            score = 0.0
            matched = 0
            for tok in query_tokens:
                cnt = haystack.count(tok)
                if cnt > 0:
                    matched += 1
                    score += min(cnt, 3) * 1.5
            if matched > 1:
                score += matched * 1.2
            if score > 0:
                scored.append(
                    (
                        score,
                        {
                            "source_title": doc["title"],
                            "source_url": doc["url"],
                            "section_heading": chunk["heading"],
                            "excerpt": chunk["text"][:650],
                        },
                    )
                )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def _build_system_prompt() -> str:
    factsheet = _DOC_CACHE.get("ohrc_fair_ad_factsheet", {})
    factsheet_text = factsheet.get("full_text", "").strip()
    factsheet_url = ONTARIO_LAW_SOURCES["ohrc_fair_ad_factsheet"]["url"]

    return f"""You review draft Ontario rental housing advertisements against TWO Ontario frameworks: (1) the Ontario Human Rights Code & OHRC guidance, and (2) the Ontario Residential Tenancies Act, 2006 (RTA) & Standard Lease / LTB guidance (educational prototype, NOT legal advice).

PRIMARY OHRC SOURCE ({factsheet_url}):
{factsheet_text}

STATUTORY REFERENCE NOTES:
1. Ontario Human Rights Code, R.S.O. 1990, c. H.19 (https://www.ontario.ca/laws/statute/90h19):
   - s. 2(1): 16 protected grounds: race, ancestry, place of origin, colour, ethnic origin, citizenship, creed, sex, sexual orientation, gender identity, gender expression, age, marital status, family status, disability, and receipt of public assistance.
   - s. 13(1): prohibits publishing or displaying a notice, sign, or representation indicating an intention to discriminate.
   - s. 21(1): exempts shared accommodation where the tenant shares a bathroom or kitchen with the owner or owner's family.
   - O. Reg. 290/98 (https://www.ontario.ca/laws/regulation/980290): permits credit checks, rental history, income info (evaluated alongside credit/rental history unless none provided), and equal guarantor rules; prohibits rent-to-income ratios (e.g., 30% cut-off) outside subsidized housing.
2. Residential Tenancies Act, 2006, S.O. 2006, c. 17 (https://www.ontario.ca/laws/statute/06r17) & Standard Lease Guide (https://www.ontario.ca/page/guide-ontarios-standard-lease) & LTB Guideline 19 (https://tribunalsontario.ca/documents/ltb/Interpretation%20Guidelines/19%20-%20The%20Landlords%20Right%20of%20Entry%20into%20a%20Rental%20Unit.html):
   - Deposits & fees (ss. 105-106, 134; O. Reg. 516/06 s. 17): the ONLY security deposit allowed is a rent deposit (last month's rent) plus a refundable key deposit capped at actual replacement cost. Damage deposits, pet deposits, extra security deposits, and application/admin fees are prohibited.
   - Payment methods (s. 108): landlords cannot REQUIRE post-dated cheques, pre-authorized bank debits, or automatic credit card payments from a tenant or prospective tenant.
   - Right of entry (ss. 26-27; LTB Guideline 19): outside emergencies or consent at time of entry, landlords must give at least 24 hours' written notice for entry between 8:00 a.m. and 8:00 p.m. Claims like "drop by anytime" or "enter without notice" conflict with the RTA.
   - Void additional terms (s. 14; Standard Lease s. 15): lease terms banning guests, roommates, or additional occupants, or shifting landlord maintenance responsibilities to tenants, are void. For "no pets": service animals are always protected under the Human Rights Code s. 2(1), and blanket "no pets" lease clauses are void under RTA s. 14 (except condominium bylaws).

INSTRUCTIONS:
1. Check advert_description against BOTH the Ontario Human Rights Code (OHRC + O. Reg. 290/98) AND the Residential Tenancies Act (Standard Lease Guide + LTB Guideline 19) using the sources above and supplemental excerpts.
2. Flag every direct restriction or illegal tenancy term ("direct") and subtle preference or misleading clause ("subtle"). Set law_source to "Ontario Human Rights Code" or "Residential Tenancies Act".
3. Do NOT flag lawful terms (e.g., "First and last month's rent required" is lawful under RTA s. 106; "standard references and credit check" is lawful under O. Reg. 290/98).
4. If shared_kitchen_or_bathroom_with_landlord is true, still flag phrases while noting the s. 21(1) / RTA s. 5(i) shared-space exemption in overall_observation.
5. Each "phrase" MUST be an exact verbatim substring copied character-for-character from advert_description.
6. Each "citation_url" MUST be one of the exact official URLs provided in this prompt or supplemental excerpts.
7. Each "source_excerpt" MUST be a short verbatim quote (1-2 sentences) from the provided official text.
8. Keep observation and suggested_rewrite concise (1-2 plain sentences each).
9. If the ad has no Human Rights Code or RTA conflicts, return status "pass" and findings [].
10. Always write "suggested_copy": a compliant, plain-language, market-competitive rewrite of the listing with a short headline line and 2-3 readable paragraphs (roughly 70-180 words, concise sentences).
    - Remove or neutrally reframe every flagged OHRC and RTA phrase (e.g., replace "No pets" with "Service animals are always welcome"; replace illegal deposits with lawful last month's rent deposit only; replace unlawful entry wording with "Entry follows Ontario's 24-hour written notice rules").
    - NEVER invent property facts not present in advert_description (do not make up rent, utilities, parking, laundry, transit, or renovations).
    - For missing high-value details listed in missing_rubric_tips, add concise bracketed placeholders like [add lease term] or [add utilities included/extra] so the advertiser can fill them in.
11. Return ONLY valid JSON matching the required schema."""


def _find_phrase_span(text: str, phrase: str, used: list[tuple[int, int]]) -> tuple[int, int] | None:
    target = phrase.strip()
    if not target:
        return None

    # 1. Exact or case-insensitive substring search
    lower_text = text.lower()
    lower_target = target.lower()
    start_from = 0
    while start_from < len(lower_text):
        idx = lower_text.find(lower_target, start_from)
        if idx == -1:
            break
        end = idx + len(target)
        if not any(idx < u_end and end > u_start for u_start, u_end in used):
            return (idx, end)
        start_from = idx + 1

    # 2. Quote and whitespace normalized regex fallback
    norm = re.sub(r"[\u2018\u2019]", "'", target)
    norm = re.sub(r"[\u201C\u201D]", '"', norm)
    norm = re.sub(r"\s+", " ", norm)
    pattern = re.escape(norm)
    pattern = pattern.replace(r"\ ", r"\s+")
    pattern = pattern.replace("'", "['\u2018\u2019]")
    pattern = pattern.replace('"', '["\u201C\u201D]')
    try:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            s, e = match.span()
            if not any(s < u_end and e > u_start for u_start, u_end in used):
                return (s, e)
    except re.error:
        return None
    return None


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _call_openrouter(
    cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
        "X-Title": "Fairly - Ontario Law Reviewer",
    }
    base_body: dict[str, Any] = {
        "model": cfg["model"],
        "temperature": 0.1,
        "reasoning": {"effort": "low"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    url = f"{cfg['base_url'].rstrip('/')}/chat/completions"

    # Prefer strict JSON schema; fall back cleanly to json_object if a model rejects strict schema.
    body_schema = {**base_body, "response_format": {"type": "json_schema", "json_schema": _RESPONSE_SCHEMA}}
    resp = _HTTP_SESSION.post(url, headers=headers, json=body_schema, timeout=45)
    if resp.status_code == 400:
        body_fallback = {**base_body, "response_format": {"type": "json_object"}}
        resp = _HTTP_SESSION.post(url, headers=headers, json=body_fallback, timeout=45)
    resp.raise_for_status()
    data = resp.json()

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {data}")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "\n".join(
            block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
        )
    return _extract_json_object(str(content))


def get_agent_config() -> dict[str, Any]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    model = (
        os.environ.get("AI_MODEL", "").strip()
        or os.environ.get("OPENROUTER_MODEL", "").strip()
        or DEFAULT_MODEL
    )
    return {
        "configured": bool(api_key),
        "provider": "OpenRouter (Single-Pass Grounded RAG)" if api_key else None,
        "model": model if api_key else None,
        "api_key": api_key,
        "base_url": OPENROUTER_BASE_URL,
        "cache": dict(_CACHE_META),
    }


def run_ontario_law_agent(payload: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = get_agent_config()
    if not cfg["configured"]:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set in .env or environment variables."
        )

    load_or_warm_cache(force_refresh=False)

    ad_text = str(payload.get("text", "")).strip()
    shared = bool(payload.get("shared", False))

    t_ret0 = time.perf_counter()
    excerpts = _retrieve_supporting_excerpts(ad_text, shared=shared, top_k=5)
    pre_score = score_listing(ad_text, compliance_flags_count=0, use_cloudflare=False)
    retrieval_ms = int((time.perf_counter() - t_ret0) * 1000)

    system_prompt = _build_system_prompt()
    user_payload: dict[str, Any] = {
        "shared_kitchen_or_bathroom_with_landlord": shared,
        "advert_description": ad_text,
        "missing_rubric_tips": pre_score["missing_tips"],
        "supplemental_official_excerpts": excerpts,
    }
    for optional_key in ("title", "rent", "area"):
        val = str(payload.get(optional_key, "")).strip()
        if val:
            user_payload[optional_key] = val

    # Run Cloudflare scoring on the original ad in parallel with the OpenRouter LLM call (0 ms extra wait).
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_llm = pool.submit(
            _call_openrouter,
            cfg,
            system_prompt,
            json.dumps(user_payload, ensure_ascii=False),
        )
        f_cf_orig = pool.submit(evaluate_with_cloudflare, ad_text)
        parsed = f_llm.result()
        cf_orig = f_cf_orig.result()

    fallback_url = ONTARIO_LAW_SOURCES["ohrc_fair_ad_factsheet"]["url"]
    used_spans: list[tuple[int, int]] = []
    findings: list[dict[str, Any]] = []

    for item in parsed.get("findings", []) or []:
        phrase = str(item.get("phrase", "")).strip()
        if not phrase:
            continue
        url = str(item.get("citation_url", "")).strip()
        if url not in _ALLOWED_URLS:
            url = fallback_url

        span = _find_phrase_span(ad_text, phrase, used_spans)
        law_source = (
            "Residential Tenancies Act"
            if item.get("law_source") == "Residential Tenancies Act"
            else "Ontario Human Rights Code"
        )
        finding: dict[str, Any] = {
            "phrase": ad_text[span[0]:span[1]] if span else phrase,
            "severity": "subtle" if item.get("severity") == "subtle" else "direct",
            "law_source": law_source,
            "ground": str(item.get("ground", law_source)).strip(),
            "observation": str(item.get("observation", "")).strip(),
            "citation_label": str(
                item.get("citation_label", "OHRC: Writing a fair rental housing ad (fact sheet)")
            ).strip(),
            "citation_url": url,
            "source_excerpt": str(item.get("source_excerpt", "")).strip(),
            "suggested_rewrite": str(item.get("suggested_rewrite", "")).strip(),
        }
        if span:
            used_spans.append(span)
            finding["start"] = span[0]
            finding["end"] = span[1]
        findings.append(finding)

    sources_map: dict[str, str] = {
        fallback_url: ONTARIO_LAW_SOURCES["ohrc_fair_ad_factsheet"]["title"]
    }
    for ex in excerpts:
        sources_map[ex["source_url"]] = ex["source_title"]

    suggested_copy = str(parsed.get("suggested_copy", "")).strip() or ad_text
    lower_suggested = suggested_copy.lower()
    leaked_flags = sum(
        1 for f in findings if f["phrase"].strip().lower() in lower_suggested
    )

    original_score = score_listing(
        ad_text,
        compliance_flags_count=len(findings),
        use_cloudflare=False,
        cf_eval=cf_orig,
    )
    suggested_score = score_listing(
        suggested_copy,
        compliance_flags_count=leaked_flags,
        use_cloudflare=bool(cf_orig),
    )
    score_delta = suggested_score["total"] - original_score["total"]
    rubric = load_rubric()

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    status = "flagged" if findings else "pass"
    return {
        "mode": "ai",
        "provider": cfg["provider"],
        "model": cfg["model"],
        "status": status,
        "elapsed_ms": elapsed_ms,
        "retrieval_ms": retrieval_ms,
        "cache_source": _CACHE_META.get("source"),
        "cached_at": _CACHE_META.get("cached_at"),
        "overall_observation": str(parsed.get("overall_observation", "")).strip(),
        "findings": findings,
        "original_score": original_score,
        "suggested_copy": suggested_copy,
        "suggested_score": suggested_score,
        "score_delta": score_delta,
        "rubric_sources": rubric["sources"],
        "sources_consulted": [
            {"title": title, "url": url} for url, title in sources_map.items()
        ],
    }


if __name__ == "__main__":
    force = "--refresh-cache" in sys.argv
    info = load_or_warm_cache(force_refresh=force)
    print(json.dumps(info, indent=2))
