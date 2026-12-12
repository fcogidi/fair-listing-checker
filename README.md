# Fair Listing Checker

An educational tool that reviews a draft Ontario rental ad against published Ontario Human Rights Commission (OHRC) guidance, shows which phrases conflict with the Ontario *Human Rights Code*, and suggests neutral wording the advertiser can use instead.

Built at the TPL AI for Digital Rights Hackathon on Saturday, December 12, 2026, at North York Central Library.

> **Prototype notice.** Use made-up sample ads only. Do not paste real listings, names, phone numbers, addresses, or any other personal details. Output is educational information drawn from public guidance. It carries no legal weight: it is not legal advice, and it makes no finding about any landlord or tenant.

## How the review works

1. **Draft the advert.** The advertiser writes a made-up rental listing, or loads one of the built-in sample drafts.
2. **AI review.** `src/fair_listing_checker/ontario_law_agent.py` runs a LangChain tool-calling agent that fetches and searches live OHRC rental housing pages and the *Human Rights Code* chapters.
3. **Flag and cite.** Conflicting phrases are highlighted with a plain-language observation, a verbatim excerpt from the retrieved page, the official OHRC link, and an expandable Agentic RAG trace.
4. **Revise.** The advertiser rewrites the wording next to each citation.
5. **Re-check.** The posting button stays disabled until no conflicting wording remains.
6. **Post.** The passing advert joins the Posted Rental Adverts board next to ten made-up sample ads.

If the model or the network is unavailable, the page falls back to a local phrase check built from the OHRC fact sheet examples and labels the result as a fallback.

## Quick start

Requirements: [`uv`](https://docs.astral.sh/uv/) and Python 3.13 (pinned in `.python-version`).

```bash
uv sync
cp .env.example .env     # skip if you already have .env; then add your OpenRouter key
uv run fair-listing-checker
```

Open <http://127.0.0.1:8000>. `uv run python -m fair_listing_checker` does the same thing.

`.env` lives in the repository root and is gitignored. Keep the key out of commits, chat, and slides:

```env
OPENROUTER_API_KEY=your_openrouter_key_here
```

Without a key the interface still loads and the offline phrase check runs. The status badge says so, and the AI review returns a clear error instead of a fake result.

Add a dependency with `uv add <package>`; `pyproject.toml` and `uv.lock` are the only dependency records in the repo. Do not add a `requirements.txt`.

## Project layout

```text
fair-listing-checker/
├── pyproject.toml               # uv project: deps, script entry point, hatchling src layout
├── uv.lock                      # resolved dependency versions
├── .python-version              # 3.13
├── .env.example                 # copy to .env and add your OpenRouter key
├── README.md                    # this file
├── AGENTS.md                    # team roster, modes, hackathon rules
├── LICENSE
├── slides/
│   └── AGENTS.md                # slide spec; slides.html and share.txt due 4:30 PM
└── src/
    └── fair_listing_checker/
        ├── __init__.py
        ├── __main__.py          # uv run python -m fair_listing_checker
        ├── server.py            # local HTTP server, /api/status and /api/review
        ├── ontario_law_agent.py # LangChain agent, OHRC retrieval tools
        └── static/
            └── index.html       # 6-step interface, sample ads, offline checker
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
