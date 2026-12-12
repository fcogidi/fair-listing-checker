# Fair Rental Ad Checker (Prototype)

A 6-step hackathon prototype that checks **made-up** Ontario rental advert drafts against official Ontario Human Rights Commission (OHRC) & Ontario *Human Rights Code* rental housing guidelines using a **LangChain Agentic RAG** reviewer (`google/gemini-4-hydrogen` via OpenRouter).

> **Prototype notice:** Use **made-up sample ads only** — do not enter real ads, names, phone numbers, or personal details. This tool is for educational demonstration only and is **not legal advice**.

## How it works

1. **Draft Advert:** Landlord drafts a made-up rental listing (or loads a sample draft).
2. **AI Review (Agentic RAG):** `ontario_law_agent.py` runs a LangChain tool-calling agent (`create_agent`) that fetches and searches live official `ohrc.on.ca` rental housing guidelines and *Human Rights Code* chapters.
3. **Flag & Cite:** Conflicting phrases are highlighted with plain-language observations, verbatim retrieved excerpts, official OHRC links, and an expandable **Agentic RAG Trace**.
4. **User Edits:** Landlord revises the wording beside the citations.
5. **Passes AI Review:** Once no conflicting wording remains, posting unlocks.
6. **Advert Posted:** The passed advert is added to the **Posted Rental Adverts** board alongside 10 made-up sample ads.

## Quick start

```bash
pip install -r requirements.txt
```

Create a local `.env` file in this folder (never commit `.env` to GitHub):

```env
OPENROUTER_API_KEY=your_openrouter_key_here
```

Run the local server:

```bash
python3 server.py
```

Open `http://127.0.0.1:8000` in your browser.

## Files

- `index.html` — 6-step web interface + 10 made-up sample ads + offline fallback checker
- `server.py` — Local Python HTTP server (`/api/status` and `/api/review`)
- `ontario_law_agent.py` — LangChain agentic RAG reviewer + batched OHRC retrieval tools + local disk cache loader
- `ontario_law_cache.json` — Locally cached text of 5 official OHRC / Ontario *Human Rights Code* rental housing pages (refresh anytime with `python3 ontario_law_agent.py --refresh-cache`)
- `requirements.txt` — Python dependencies
