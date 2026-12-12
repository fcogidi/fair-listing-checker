# Fairly

An educational tool that reviews a draft Ontario rental ad against published Ontario Human Rights Commission (OHRC) guidance, shows which phrases conflict with the Ontario *Human Rights Code*, and suggests neutral wording the advertiser can use instead.

Built at the TPL AI for Digital Rights Hackathon on Saturday, December 12, 2026, at North York Central Library.

> **Prototype notice.** Use made-up sample ads only. Do not paste real listings, names, phone numbers, addresses, or any other personal details. Output is educational information drawn from public guidance. It carries no legal weight: it is not legal advice, and it makes no finding about any landlord or tenant.

## How the review works

1. **Paste ad.** Paste a made-up rental listing (up to 2,000 characters) or load one of the three fictional sample drafts.
2. **Flagged & cited.** `src/fairly/ontario_law_agent.py` retrieves 7 locally cached official Ontario sources (5 OHRC / Human Rights Code pages + Ontario Standard Lease Guide + LTB Entry Guideline 19), flags conflicting wording with citations, scores the ad against a fixed 100-point rubric (`listing_rubric.json`, optionally powered by Cloudflare Clef-flash), and suggests a compliant rewrite with a before/after score.
3. **Revise & copy.** Edit flagged wording, re-check until clean, and copy the updated listing.

If the model or network is unavailable, the page runs a local phrase check built from the OHRC fact sheet examples and labels the result as a quick offline check.

## Quick start

Requirements: [`uv`](https://docs.astral.sh/uv/) and Python 3.13 (pinned in `.python-version`).

```bash
uv sync
cp .env.example .env     # skip if you already have .env; then add your OpenRouter key
uv run fairly
```

Open <http://127.0.0.1:8000>. `uv run python -m fairly` does the same thing.

`.env` lives in the repository root and is gitignored. Keep the key out of commits, chat, and slides:

```env
OPENROUTER_API_KEY=your_openrouter_key_here
```

Without a key the interface still loads and the offline phrase check runs. The status badge says so, and the AI review returns a clear error instead of a fake result.

Add a dependency with `uv add <package>`; `pyproject.toml` and `uv.lock` are the only dependency records in the repo. Do not add a `requirements.txt`.

## Project layout

```text
fairly/
├── .github/workflows/pages.yml  # deploys src/fairly/static to GitHub Pages
├── pyproject.toml               # uv project: deps, script entry point, hatchling src layout
├── uv.lock                      # resolved dependency versions
├── .python-version              # 3.13
├── .env.example                 # copy to .env and add your OpenRouter / Cloudflare keys
├── README.md                    # this file
├── AGENTS.md                    # team roster, modes, hackathon rules
├── LICENSE
├── slides/
│   └── AGENTS.md                # slide spec; slides.html and share.txt due 4:30 PM
└── src/
    └── fairly/
        ├── __init__.py
        ├── __main__.py            # uv run python -m fairly
        ├── server.py              # local HTTP server, /api/status, /api/rubric, /api/review
        ├── ontario_law_agent.py   # single-pass grounded OHRC reviewer + rewrite
        ├── ontario_law_cache.json # pre-cached official OHRC housing pages
        ├── scoring.py             # fixed 100-point rubric scorer
        ├── cloudflare_scoring.py  # optional Clef-flash semantic scorer
        ├── listing_rubric.json    # cached 5-dimension listing rubric
        └── static/
            ├── index.html         # landing page (Grace)
            ├── home.html          # 3-stage carousel checker + offline fallback
            └── sample-responses.json # cached demo responses for static GitHub Pages
```

## Configuration

`OPENROUTER_API_KEY` is required for AI review. Optional variables:

- `PORT` sets the local port (default `8000`).
- `AI_MODEL` or `OPENROUTER_MODEL` overrides the default model, `google/gemini-4-hydrogen`, on OpenRouter.

## Limitations

- The agent needs outbound internet access for the OHRC pages and for OpenRouter. When library Wi-Fi drops, review falls back to the local phrase check.
- The offline checker is a fixed phrase list. It misses reworded or implied exclusions, and it can flag a phrase used in a legitimate context.
- Five published OHRC pages are the entire citation set. Any review outside those pages is out of scope.
- The model is configurable (`AI_MODEL`) because review quality changes when the model behind it changes.

## For teammates

1. Copy `me.md.example` to `me.md` in the repo root and fill in your name and mode. `me.md` is gitignored, so personal settings stay on your laptop.
2. Open your coding agent in this folder. It reads `AGENTS.md` (or `CLAUDE.md`) and `me.md` automatically, so every teammate's agent starts from the same team context and hackathon rules.
3. During brainstorming, keep personal notes in `notes/<first-name>.md` (for example `notes/enock.md`) to avoid edit collisions.

The roster, mode settings, privacy and copyright guardrails, and the 4:00 PM pre-demo check are in `AGENTS.md`. Slide requirements are in `slides/AGENTS.md`.

## License

Apache License 2.0. See `LICENSE`.
