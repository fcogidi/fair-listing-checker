"""LangChain Agentic RAG reviewer for Ontario rental housing adverts.

Features:
- Local disk cache (ontario_law_cache.json) of official Ontario Human Rights
  Commission (OHRC) & Ontario Human Rights Code rental housing pages so
  retrieval takes milliseconds and survives library Wi-Fi hiccups.
- Batched LangChain tool (`search_ontario_rental_law`) so the agent can look up
  all relevant Ontario rules in 1 tool call instead of 5-7 sequential turns.
- OpenRouter + google/gemini-4-hydrogen via langchain-openai.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

from bs4 import BeautifulSoup
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import requests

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
}

_DOC_CACHE: dict[str, dict[str, Any]] = {}
_CACHE_META: dict[str, Any] = {"source": "unloaded", "cached_at": None, "doc_count": 0}

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "will", "should", "must",
    "about", "into", "onto", "your", "their", "they", "them", "who", "what",
    "when", "where", "which", "how", "ontario", "rental", "housing", "law",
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

    def flush():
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
    resp = requests.get(
        meta["url"],
        timeout=15,
        headers={"User-Agent": "FairRentalAdChecker-HackathonPrototype/1.0"},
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


def _get_doc(doc_id: str) -> dict[str, Any]:
    if doc_id not in _DOC_CACHE:
        load_or_warm_cache(force_refresh=False)
    if doc_id not in _DOC_CACHE:
        _DOC_CACHE[doc_id] = _fetch_remote_document(doc_id)
        _save_disk_cache()
    return _DOC_CACHE[doc_id]


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]


def _search_single_query(query: str, target_ids: list[str], top_k: int = 2) -> list[dict[str, Any]]:
    query_tokens = _tokenize(query)
    query_lower = query.lower().strip()
    scored_results = []

    for tid in target_ids:
        doc = _get_doc(tid)
        for chunk in doc["chunks"]:
            haystack = f"{chunk['heading']} {chunk['text']}".lower()
            score = 0.0
            if query_lower and query_lower in haystack:
                score += 10.0
            matched_tokens = 0
            for tok in query_tokens:
                count = haystack.count(tok)
                if count > 0:
                    matched_tokens += 1
                    score += min(count, 4) * 1.5
            if matched_tokens > 1:
                score += matched_tokens * 1.2
            if score > 0:
                scored_results.append(
                    {
                        "score": round(score, 2),
                        "doc_id": doc["doc_id"],
                        "source_title": doc["title"],
                        "source_url": doc["url"],
                        "section_heading": chunk["heading"],
                        "excerpt": chunk["text"][:650],
                    }
                )

    scored_results.sort(key=lambda x: x["score"], reverse=True)
    return scored_results[:top_k]


@tool
def search_ontario_rental_law(queries: list[str], doc_id: str = "all") -> str:
    """Search the locally cached official Ontario Human Rights Commission & Ontario Human Rights Code rental housing documents in ONE batched call.

    Args:
        queries: List of 1 to 6 focused search queries covering every potential issue in the advert (for example: ["sexual orientation LGBT", "race colour", "family status children", "disability accommodation", "shared kitchen bathroom exception"]).
        doc_id: "all" to search all 5 official Ontario sources, or one specific doc_id: ohrc_fair_ad_factsheet, ohrc_code_section, ohrc_identifying_discrimination, ohrc_duty_to_accommodate, ohrc_policy_overview.
    """
    if isinstance(queries, str):
        queries = [queries]
    cleaned_queries = [str(q).strip() for q in queries if str(q).strip()][:6]
    if not cleaned_queries:
        return json.dumps({"error": "Provide at least one search query."})

    if doc_id == "all":
        target_ids = list(ONTARIO_LAW_SOURCES.keys())
    elif doc_id in ONTARIO_LAW_SOURCES:
        target_ids = [doc_id]
    else:
        return json.dumps(
            {
                "error": f"Unknown doc_id '{doc_id}'. Valid values: 'all' or {list(ONTARIO_LAW_SOURCES.keys())}"
            }
        )

    load_or_warm_cache(force_refresh=False)
    top_k = 2 if len(cleaned_queries) > 1 else 4
    batched_results = []
    for q in cleaned_queries:
        batched_results.append(
            {
                "query": q,
                "results": _search_single_query(q, target_ids, top_k=top_k),
            }
        )

    return json.dumps(
        {
            "cache_source": _CACHE_META.get("source"),
            "cached_at": _CACHE_META.get("cached_at"),
            "searches": batched_results,
        },
        ensure_ascii=False,
    )


@tool
def fetch_ontario_law_document(doc_id: str) -> str:
    """Read the full cached text (up to 5,500 chars) of one official Ontario rental housing law document.

    Valid doc_ids: ohrc_fair_ad_factsheet, ohrc_code_section, ohrc_identifying_discrimination,
    ohrc_duty_to_accommodate, ohrc_policy_overview.
    """
    if doc_id not in ONTARIO_LAW_SOURCES:
        return json.dumps(
            {"error": f"Unknown doc_id '{doc_id}'. Valid values: {list(ONTARIO_LAW_SOURCES.keys())}"}
        )
    doc = _get_doc(doc_id)
    return json.dumps(
        {
            "doc_id": doc["doc_id"],
            "source_title": doc["title"],
            "source_url": doc["url"],
            "content": doc["full_text"][:5500],
        },
        ensure_ascii=False,
    )


_SOURCE_INDEX_SUMMARY = "\n".join(
    f"- {doc_id}: {info['title']} ({info['url']})"
    for doc_id, info in ONTARIO_LAW_SOURCES.items()
)

AGENT_SYSTEM_PROMPT = f"""You are a fast LangChain Agentic RAG reviewer for Ontario rental housing adverts (educational hackathon prototype — NOT legal advice).

Available locally cached official Ontario sources:
{_SOURCE_INDEX_SUMMARY}

Workflow (keep it fast — aim for 1 tool call total):
1. Read the made-up advert carefully and identify all potentially conflicting phrases (open or subtle exclusions, ideal-tenant preferences, income/employment/credit/guarantor/30% ratio requirements, no pets / service animals) and whether the shared kitchen/bathroom exception is checked.
2. Call `search_ontario_rental_law` ONCE with a list of targeted `queries` covering every potential issue in the advert (or if the advert looks clean, 1 query like `["fair rental housing ad describe unit protected grounds"]` to verify). Do NOT call `fetch_ontario_law_document` if `search_ontario_rental_law` already returned relevant excerpts.
3. Immediately return ONLY a single valid JSON object (no text outside JSON) grounded strictly in the passages returned by your tool:
{{
  "status": "pass" or "flagged",
  "overall_observation": "2-3 plain-language sentences summarizing your observation against the retrieved Ontario rules (and noting the shared kitchen/bathroom exception if checked).",
  "findings": [
    {{
      "phrase": "EXACT verbatim substring from the advert description so the UI can highlight it",
      "ground": "Protected ground or Ontario rule from the retrieved source",
      "observation": "Plain-language explanation grounded in the retrieved Ontario text",
      "citation_label": "Official document title & section heading returned by the tool",
      "citation_url": "EXACT source_url returned by the tool",
      "source_excerpt": "Short verbatim quote (1-2 sentences) copied from the tool result supporting this flag",
      "suggested_rewrite": "Neutral, unit-focused replacement suggestion"
    }}
  ]
}}

Rules:
- Each "phrase" MUST match exact characters inside the advert description.
- Never invent URLs, sections, or quotes not returned by your tool.
- If the advert focuses only on the unit with no conflicting wording under the retrieved Ontario rules, return status "pass" and findings [].
"""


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


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


def get_agent_config() -> dict[str, Any]:
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    model = (
        os.environ.get("AI_MODEL", "").strip()
        or os.environ.get("OPENROUTER_MODEL", "").strip()
        or DEFAULT_MODEL
    )
    return {
        "configured": bool(api_key),
        "provider": "OpenRouter (LangChain Agentic RAG)" if api_key else None,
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

    llm = ChatOpenAI(
        model=cfg["model"],
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        temperature=0.1,
        extra_body={"reasoning": {"effort": "low"}},
        default_headers={
            "X-Title": "Fair Rental Ad Checker - Ontario Law Agentic RAG",
        },
    )

    tools = [
        search_ontario_rental_law,
        fetch_ontario_law_document,
    ]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=AGENT_SYSTEM_PROMPT,
    )

    user_prompt = json.dumps(
        {
            "title": str(payload.get("title", "")).strip(),
            "rent": str(payload.get("rent", "")).strip(),
            "area": str(payload.get("area", "")).strip(),
            "shared_kitchen_or_bathroom_with_landlord": bool(payload.get("shared", False)),
            "advert_description": str(payload.get("text", "")).strip(),
        },
        ensure_ascii=False,
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_prompt}]},
        config={"recursion_limit": 8},
    )

    messages = result.get("messages", [])
    agent_trace: list[dict[str, Any]] = []
    sources_consulted: dict[str, str] = {}

    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                agent_trace.append(
                    {
                        "tool": tc.get("name", ""),
                        "args": tc.get("args", {}),
                    }
                )
        elif isinstance(msg, ToolMessage):
            raw_tool_out = _message_text(msg.content)
            try:
                parsed_out = json.loads(raw_tool_out)
                if isinstance(parsed_out, dict):
                    if "source_url" in parsed_out and "source_title" in parsed_out:
                        sources_consulted[parsed_out["source_url"]] = parsed_out["source_title"]
                    for search_group in parsed_out.get("searches", []) or []:
                        for item in search_group.get("results", []) or []:
                            if item.get("source_url"):
                                sources_consulted[item["source_url"]] = item.get(
                                    "source_title", item["source_url"]
                                )
            except Exception:
                pass

    final_ai_text = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            txt = _message_text(msg.content).strip()
            if txt:
                final_ai_text = txt
                break

    parsed = _extract_json_object(final_ai_text)
    allowed_urls = {info["url"] for info in ONTARIO_LAW_SOURCES.values()}
    fallback_url = ONTARIO_LAW_SOURCES["ohrc_fair_ad_factsheet"]["url"]

    findings = []
    for item in parsed.get("findings", []) or []:
        phrase = str(item.get("phrase", "")).strip()
        if not phrase:
            continue
        url = str(item.get("citation_url", "")).strip()
        if url not in allowed_urls:
            url = fallback_url
        findings.append(
            {
                "phrase": phrase,
                "ground": str(item.get("ground", "Ontario Human Rights Code")).strip(),
                "observation": str(item.get("observation", "")).strip(),
                "citation_label": str(
                    item.get("citation_label", "OHRC: Writing a fair rental housing ad (fact sheet)")
                ).strip(),
                "citation_url": url,
                "source_excerpt": str(item.get("source_excerpt", "")).strip(),
                "suggested_rewrite": str(item.get("suggested_rewrite", "")).strip(),
            }
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    status = "flagged" if findings else ("pass" if parsed.get("status") == "pass" else "pass")
    return {
        "mode": "ai",
        "provider": cfg["provider"],
        "model": cfg["model"],
        "status": status,
        "elapsed_ms": elapsed_ms,
        "cache_source": _CACHE_META.get("source"),
        "cached_at": _CACHE_META.get("cached_at"),
        "overall_observation": str(parsed.get("overall_observation", "")).strip(),
        "findings": findings,
        "agent_trace": agent_trace,
        "sources_consulted": [
            {"title": title, "url": url} for url, title in sources_consulted.items()
        ],
    }


if __name__ == "__main__":
    force = "--refresh-cache" in sys.argv
    info = load_or_warm_cache(force_refresh=force)
    print(json.dumps(info, indent=2))
