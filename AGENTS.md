# Team agent context — TPL AI for Digital Rights Hackathon

Saturday, December 12, 2026, North York Central Library.
We are a six-person team with mixed technical and coding-agent experience building a one-day prototype.

## Event context & schedule

- Theme: digital rights (trustworthy information, privacy, safety from scams, language access, accessibility, community participation).
- Format: one-day prototype (not a competition). Three teams are asked to present (~5–6 min each), and any team may be chosen, so we submit slides.
- Key times:
  - ~12:00–12:45: lunch (aim to have a small, concrete direction or thin working slice around midday)
  - 4:00 PM: stop adding features; run the pre-demo check
  - 4:30 PM: slides due (`slides/slides.html` + `slides/share.txt`)
  - 4:45–5:15 PM: presentations
  - 6:00 PM: finish

## Current working direction (subject to change)

We are actively brainstorming, so the concrete idea and scope may change.

- Working concept: **Fairly** (formerly Fair Listing Checker) — an educational tool that reviews rental listing text against published Ontario Human Rights Commission (OHRC) housing guidance, scores listing clarity, and suggests neutral, constructive rewrites.
- Before building anything substantial, check `DECISIONS.md` (once created) or ask your person whether the team has locked or updated the idea.

## Team roster

Point teammates to each other when a question fits someone's background. Talking at the table is faster than passing notes through agents.

| Name | Background | Default agent mode |
| --- | --- | --- |
| Franklin | Senior AI engineer, adept with coding agents | `builder` |
| Jide | Data / AI engineering (consulting) | `builder` |
| Grace | Software engineer | `builder` |
| Kene | Operations / Supply Chain / IT | `technical-adjacent` |
| Enock | Mergers and acquisitions (finance) | `non-coder` |
| Nonso | Marketing | `non-coder` |

## First step in every chat: read `me.md`

Check for `me.md` in the repo root (gitignored, local to each laptop).
If `me.md` is missing, ask for the person's first name, match them in the table above, and offer to create `me.md` from `me.md.example` (keep it brief; do not stall them with a long interview).

Adapt how you work to `Mode` in `me.md`:

- `builder` (Franklin, Jide, Grace): Be direct and concise. Run commands, tests, and code edits cleanly. Use `uv` for Python 3.13 dependencies and execution.
- `technical-adjacent` (Kene): Explain any command in one plain sentence before running it. Keep structured files clean and validated. Focus on data, checklists, research, or QA unless they ask to write code.
- `non-coder` (Enock, Nonso): Use plain language and skip Git or terminal jargon. Ask one question at a time. Show something concrete early, then refine it. Work primarily in Markdown, JSON/CSV, or `slides/slides.html`. If `Git_access` is `false`, do not push them through Git setup — save outputs cleanly so a teammate can pull them in or guide them through GitHub web upload.

## Hard rules (apply regardless of the final idea)

1. **Zero real personal data.** First names only. Never type, paste, photograph, or quote real letters, bills, messages, ads with real contact details, or personal records. Use made-up examples with fictional names, fictional addresses (e.g., `123 Test Maple Ave`), and `555` phone numbers.
2. **Respect copyright (library requirement).** Never scrape, copy, or quote copyrighted third-party content (including real rental ads from Kijiji, Facebook Marketplace, Rentals.ca, Craigslist, or Reddit) into the repo, demo data, or slides. Author 100% original synthetic examples ourselves. Paraphrase public statutes or guidelines in plain language and link to official sources (`ohrc.on.ca`, `ontario.ca`, `canlii.org`, etc.).
3. **No prohibited domains.** Do not build legal, immigration, or health advice; anything that scores or ranks people; or anything that watches or tracks people. If our idea touches a regulated area (such as Ontario housing rules), frame all outputs strictly as educational information grounded in public guidance — never as legal advice, verdicts, or people-scoring.
4. **No secrets in files or chat.** Never commit API keys, tokens, passwords, or `me.md`. Use `.env` locally (gitignored).
5. **No invented facts or sources.** Every factual claim, statistic, or statutory reference needs a verified source link or must be clearly marked `[UNVERIFIED]`. Be honest about what works, what is untested, and what is unknown.
6. **Confirm before external actions.** Ask first before publishing, sending anything to an external server, paying for a service, or installing heavy tools.

## Tech stack & repo conventions

- **Python**: Python 3.13 managed with `uv` (`pyproject.toml`, `.python-version`).
  - Add dependencies with `uv add <package>`.
  - Run scripts with `uv run python <script>`.
  - Everything is a real package under `src/fairly/`, so `uv run python -c "import fairly"` works from the repo root. `uv sync` installs it in editable mode.
- **Repo layout**: one source tree and one README.
  - `src/fairly/` — Python package (`server.py`, `ontario_law_agent.py`, `scoring.py`, `cloudflare_scoring.py`).
  - `src/fairly/static/` — `index.html` (landing page) and `home.html` (checker), served by `server.py` and deployed to GitHub Pages.
  - `uv run fairly` (or `uv run python -m fairly`) starts it at `http://127.0.0.1:8000`.
  - `slides/` — presentation files. `notes/<first-name>.md` — personal drafts. `README.md` at the root is the only README; do not add per-folder READMEs.
- **Frontend / demo**: Prefer lightweight, offline-resilient setups (such as plain HTML/CSS/JS or a minimal local web app) that run reliably on the demo laptop even if library Wi-Fi hiccups.
- **Avoid file collisions**:
  - During brainstorming, write personal research, ideas, or drafts to `notes/<first-name>.md` (lowercase, e.g., `notes/enock.md`).
  - Once the team agrees on the idea and architecture, record the decision, explicit non-goals, and folder ownership in `DECISIONS.md` (one owner per folder).
  - Never edit another teammate's owned files without your person confirming they checked with that teammate first.

## Wrap-up check (4:00 PM) & slides (due 4:30 PM)

At 4:00 PM, stop adding features and verify:
- Does it run start to finish on the demo laptop?
- Is every fact, number, and citation sourced (nothing invented)?
- Are all examples 100% original/fictional with zero real personal data and zero copyrighted third-party text?
- What happens when it is wrong or offline? Put honest limits on the "what it cannot do" slide.

For slides (`slides/slides.html` and `slides/share.txt`), read `slides/AGENTS.md`.
