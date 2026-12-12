"""Deterministic, cached rubric scorer for Ontario rental listing copy.

Scores ad copy against the fixed 100-point rubric in ``listing_rubric.json``.
Bracketed placeholders such as ``[add parking details]`` are stripped before
scoring so suggested rewrites cannot inflate scores with unconfirmed facts.
"""

from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any

from fairly.cloudflare_scoring import evaluate_with_cloudflare

RUBRIC_FILE = Path(__file__).resolve().parent / "listing_rubric.json"

_PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")


@lru_cache(maxsize=1)
def load_rubric() -> dict[str, Any]:
    return json.loads(RUBRIC_FILE.read_text(encoding="utf-8"))


def _count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def _text_metrics(text: str) -> dict[str, Any]:
    words = _WORD_RE.findall(text)
    word_count = len(words)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if _WORD_RE.search(s)]
    sentence_count = max(1, len(sentences))
    avg_sentence_words = word_count / sentence_count

    alpha_words = _ALPHA_WORD_RE.findall(text)
    if alpha_words:
        syllables = sum(_count_syllables(w) for w in alpha_words)
        fk_grade = 0.39 * (word_count / sentence_count) + 11.8 * (syllables / len(alpha_words)) - 15.59
    else:
        fk_grade = 0.0

    # Ignore short acronyms like TTC, ODSP, AC, BR, SQ, FT, CAD
    shout_words = [w for w in alpha_words if len(w) >= 4 and w.isupper()]
    caps_ratio = (len(shout_words) / len(alpha_words)) if alpha_words else 0.0
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    return {
        "words": word_count,
        "sentences": sentence_count,
        "avg_sentence_words": round(avg_sentence_words, 1),
        "fk_grade": round(max(0.0, fk_grade), 1),
        "caps_ratio": round(caps_ratio, 3),
        "line_count": len(non_empty_lines),
    }


def _score_band(total: int) -> str:
    if total >= 80:
        return "Strong"
    if total >= 60:
        return "Good"
    if total >= 40:
        return "Fair"
    return "Needs work"


def score_listing(
    text: str,
    compliance_flags_count: int = 0,
    use_cloudflare: bool = True,
    cf_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score rental ad text against the fixed cached rubric.

    When ``use_cloudflare`` is True and ``CF_API_KEY`` is configured, uses
    Cloudflare Clef-flash probabilities for semantic criteria and Clairic-flash
    for typed rent/market extraction, falling back to local regex rules if
    Cloudflare is not configured or errors out.
    """
    rubric = load_rubric()
    sources_by_id = {s["id"]: s for s in rubric["sources"]}

    # Strip bracketed placeholders so suggested rewrites cannot claim points for unconfirmed facts.
    clean_text = _PLACEHOLDER_RE.sub("", text or "").strip()
    metrics = _text_metrics(clean_text)

    if cf_eval is None and use_cloudflare:
        cf_eval = evaluate_with_cloudflare(clean_text)

    clef_probs: dict[str, float] = (cf_eval or {}).get("clef_probs") or {}
    extracted: dict[str, Any] | None = (cf_eval or {}).get("extracted")
    used_cf = bool(clef_probs or extracted)

    pillar_totals: dict[str, int] = {p["id"]: 0 for p in rubric["pillars"]}
    criteria_results: list[dict[str, Any]] = []
    missing_tips: list[str] = []

    for crit in rubric["criteria"]:
        cid = crit["id"]
        ctype = crit["check_type"]
        passed = False
        confidence: float | None = None

        if ctype == "regex":
            if cid in clef_probs:
                confidence = round(clef_probs[cid], 3)
                passed = clef_probs[cid] >= 0.5
                # If Clairic explicitly extracted a numeric rent, confirm monthly_rent even on borderline Clef scores.
                if cid == "monthly_rent" and extracted and isinstance(extracted.get("monthly_rent_cad"), (int, float)):
                    passed = True
            else:
                passed = bool(re.search(crit["pattern"], clean_text, flags=re.IGNORECASE))
        elif ctype == "compliance_clear":
            passed = compliance_flags_count == 0
        elif ctype == "readability":
            passed = (
                metrics["words"] >= 20
                and metrics["avg_sentence_words"] <= 22.0
                and metrics["fk_grade"] <= 12.0
            )
        elif ctype == "length":
            passed = 55 <= metrics["words"] <= 260
        elif ctype == "structure":
            has_breaks = metrics["line_count"] >= 2 or metrics["sentences"] >= 4
            passed = has_breaks and metrics["caps_ratio"] < 0.15

        earned = crit["points"] if passed else 0
        pillar_totals[crit["pillar"]] += earned
        src = sources_by_id.get(crit["source_id"], {})

        if not passed:
            missing_tips.append(crit["tip"])

        entry: dict[str, Any] = {
            "id": cid,
            "pillar": crit["pillar"],
            "label": crit["label"],
            "passed": passed,
            "points": earned,
            "max_points": crit["points"],
            "tip": crit["tip"],
            "source_name": src.get("name", ""),
            "source_url": src.get("url", ""),
        }
        if confidence is not None:
            entry["confidence"] = confidence
        criteria_results.append(entry)

    pillars_out = [
        {
            "id": p["id"],
            "label": p["label"],
            "score": pillar_totals[p["id"]],
            "max": p["max_points"],
        }
        for p in rubric["pillars"]
    ]

    total = sum(pillar_totals.values())
    placeholders = _PLACEHOLDER_RE.findall(text or "")

    out: dict[str, Any] = {
        "total": total,
        "max_total": rubric["max_total"],
        "band": _score_band(total),
        "scorer": "cloudflare (clef-flash + clairic-flash)" if used_cf else "local rubric",
        "pillars": pillars_out,
        "criteria": criteria_results,
        "missing_tips": missing_tips,
        "placeholders_remaining": placeholders,
        "readability": {
            "words": metrics["words"],
            "avg_sentence_words": metrics["avg_sentence_words"],
            "fk_grade": metrics["fk_grade"],
        },
    }
    if extracted:
        out["extracted"] = extracted
    if cf_eval and "cf_elapsed_ms" in cf_eval:
        out["cf_elapsed_ms"] = cf_eval["cf_elapsed_ms"]
    return out
