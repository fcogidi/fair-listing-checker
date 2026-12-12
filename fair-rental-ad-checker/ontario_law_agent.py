"""LangChain Agentic RAG reviewer for Ontario rental housing adverts.

Uses ChatOpenAI pointed at OpenRouter (default: google/gemini-4-hydrogen)
and LangChain tools that fetch and search official Ontario Human Rights
Commission (OHRC) & Ontario Human Rights Code rental housing pages live.
"""

import json
import os
import re
from typing import Any

from bs4 import BeautifulSoup
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import requests

DEFAULT_MODEL = "google/gemini-4-hydrogen"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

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
            "Rental advertising rules, tenant screening, income and credit history, "
            "newcomers, students, families with children, occupancy rules, race, "
            "sexual orientation, disability, social assistance, negative attitudes."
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

# Session cache: doc_id -> {"chunks": [...], "full_text": str, "url": str, "title": str}
_DOC_CACHE: dict[str, dict[str, Any]] = {}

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


def _load_source_document(doc_id: str) -> dict[str, Any]:
    if doc_id in _DOC_CACHE:
        return _DOC_CACHE[doc_id]

    meta = ONTARIO_LAW_SOURCES[doc_id]
    resp = requests.get(
        meta["url"],
        timeout=15,
        headers={"User-Agent": "FairRentalAdChecker-HackathonPrototype/1.0"},
    )
    resp.raise_for_status()
    full_text, chunks = _clean_html_to_chunks(resp.text)
    entry = {
        "doc_id": doc_id,
        "title": meta["title"],
        "url": meta["url"],
        "full_text": full_text,
        "chunks": chunks,
    }
    _DOC_CACHE[doc_id] = entry
    return entry


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]


@tool
def list_ontario_law_sources() -> str:
    """List official Ontario rental housing law and OHRC sources available to retrieve live."""
    items = []
    for doc_id, info in ONTARIO_LAW_SOURCES.items():
        items.append(
            {
                "doc_id": doc_id,
                "title": info["title"],
                "url": info["url"],
                "topics": info["topics"],
            }
        )
    return json.dumps(items, indent=2)


@tool
def search_ontario_rental_law(query: str, doc_id: str = "all") -> str:
    """Fetch and search official Ontario Human Rights Commission & Ontario Human Rights Code rental housing documents live.

    Args:
        query: Keywords or phrase to look up in Ontario rental housing law (e.g. "family status children", "sexual orientation LGBT", "race colour", "disability service animal", "public assistance ODSP", "shared kitchen bathroom exception", "30% rent to income ratio").
        doc_id: Specific source doc_id from list_ontario_law_sources, or "all" to search the main fair-ad fact sheet and Ontario Human Rights Code chapters.
    """
    if doc_id == "all":
        target_ids = [
            "ohrc_fair_ad_factsheet",
            "ohrc_code_section",
            "ohrc_identifying_discrimination",
        ]
    elif doc_id in ONTARIO_LAW_SOURCES:
        target_ids = [doc_id]
    else:
        return json.dumps(
            {
                "error": f"Unknown doc_id '{doc_id}'. Valid values: 'all' or {list(ONTARIO_LAW_SOURCES.keys())}"
            }
        )

    query_tokens = _tokenize(query)
    query_lower = query.lower().strip()
    scored_results = []
    errors = []

    for tid in target_ids:
        try:
            doc = _load_source_document(tid)
        except Exception as err:
            errors.append(f"{tid}: {err}")
            continue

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
                        "excerpt": chunk["text"][:900],
                    }
                )

    scored_results.sort(key=lambda x: x["score"], reverse=True)
    top_matches = scored_results[:5]
    return json.dumps(
        {
            "query": query,
            "matches_found": len(top_matches),
            "results": top_matches,
            "fetch_errors": errors,
        },
        ensure_ascii=False,
        indent=2,
    )


@tool
def fetch_ontario_law_document(doc_id: str) -> str:
    """Pull the full cleaned text (up to 6,000 characters) of a specific official Ontario rental housing law/OHRC source."""
    if doc_id not in ONTARIO_LAW_SOURCES:
        return json.dumps(
            {"error": f"Unknown doc_id '{doc_id}'. Valid values: {list(ONTARIO_LAW_SOURCES.keys())}"}
        )
    try:
        doc = _load_source_document(doc_id)
    except Exception as err:
        return json.dumps({"error": f"Failed to fetch {doc_id}: {err}"})

    return json.dumps(
        {
            "doc_id": doc["doc_id"],
            "source_title": doc["title"],
            "source_url": doc["url"],
            "content": doc["full_text"][:6000],
        },
        ensure_ascii=False,
    )


AGENT_SYSTEM_PROMPT = """You are a LangChain Agentic RAG reviewer for Ontario rental housing adverts (educational hackathon prototype — NOT legal advice).

You MUST follow this workflow every time:
1. Read the made-up rental advert carefully and identify any potentially discriminatory phrases, tenant preferences, exclusions, screening requirements, or exceptions (such as shared kitchen/bathroom with landlord).
2. ALWAYS call `search_ontario_rental_law` (and/or `fetch_ontario_law_document`) to pull official Ontario Human Rights Commission (OHRC) and Ontario Human Rights Code text BEFORE reaching your conclusion. Do NOT rely on memory alone.
   - Pull `ohrc_fair_ad_factsheet` or search for the specific grounds present in the advert (e.g., family status / kids, race / colour, sexual orientation / LGBT, disability / service animals / ODSP, citizenship / newcomers, age, sex, income / 30% ratio, guarantors).
   - If the advert states the tenant shares a bathroom or kitchen with the landlord or landlord's family, verify the exception in the retrieved OHRC text and explain it clearly.
3. Ground every finding ONLY in the official passages and URLs returned by your tools. Never invent URLs, sections, or quotes.
4. Return ONLY a single valid JSON object (no markdown commentary outside JSON) with this exact schema:
{
  "status": "pass" or "flagged",
  "overall_observation": "2-3 plain-language sentences summarizing your observation against the retrieved Ontario rental housing rules (and noting the shared kitchen/bathroom exception if checked).",
  "findings": [
    {
      "phrase": "EXACT verbatim substring from the advert description so the UI can highlight it",
      "ground": "Protected ground or Ontario rule from the retrieved source",
      "observation": "Plain-language explanation grounded in the retrieved Ontario text",
      "citation_label": "Official document title & section heading returned by the tool",
      "citation_url": "EXACT source_url returned by the tool",
      "source_excerpt": "Short verbatim quote (1-2 sentences) copied from the tool result supporting this flag",
      "suggested_rewrite": "Neutral, unit-focused replacement suggestion"
    }
  ]
}

Rules:
- Each "phrase" MUST be an exact substring inside the advert description.
- If the advert describes only the unit and has no conflicting wording under the retrieved Ontario rules, return status "pass" and findings [].
- Remind yourself: this is an educational prototype, not legal advice.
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
    }


def run_ontario_law_agent(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = get_agent_config()
    if not cfg["configured"]:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set in .env or environment variables."
        )

    llm = ChatOpenAI(
        model=cfg["model"],
        api_key=cfg["api_key"],
        base_url=cfg["base_url"],
        temperature=0.1,
        default_headers={
            "X-Title": "Fair Rental Ad Checker - Ontario Law Agentic RAG",
        },
    )

    tools = [
        list_ontario_law_sources,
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
        config={"recursion_limit": 14},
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
                    for item in parsed_out.get("results", []) or []:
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

    status = "flagged" if findings else ("pass" if parsed.get("status") == "pass" else "pass")
    return {
        "mode": "ai",
        "provider": cfg["provider"],
        "model": cfg["model"],
        "status": status,
        "overall_observation": str(parsed.get("overall_observation", "")).strip(),
        "findings": findings,
        "agent_trace": agent_trace,
        "sources_consulted": [
            {"title": title, "url": url} for url, title in sources_consulted.items()
        ],
    }
