#!/usr/bin/env python3
"""Local server for Fairly (Ontario rental listing checker).

Serves the self-contained interface from ``fairly/static/`` and exposes:

- ``GET  /api/status`` -> whether OpenRouter and Cloudflare scoring are configured
- ``GET  /api/rubric`` -> fixed 100-point listing rubric
- ``POST /api/review`` -> runs the Ontario law review + scoring pipeline

Run it with ``uv run fairly`` (or ``uv run python -m fairly``) from the
repository root. Keys are read from the repo-root ``.env`` via python-dotenv.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from fairly.cloudflare_scoring import is_cloudflare_configured
from fairly.ontario_law_agent import (
    DEFAULT_MODEL,
    get_agent_config,
    load_or_warm_cache,
    run_ontario_law_agent,
)
from fairly.scoring import load_rubric

MAX_AD_CHARS = 2000

PACKAGE_DIR = Path(__file__).resolve().parent
STATIC_DIR = PACKAGE_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"
HOME_FILE = STATIC_DIR / "home.html"

# src/fairly/server.py -> repository root. Only correct for an
# editable install, which is what `uv sync` produces; the .env lookup below is
# a no-op when this path does not exist.
REPO_ROOT = PACKAGE_DIR.parents[1]

PORT = int(os.environ.get("PORT", "8000"))


def load_environment() -> None:
    """Load .env from the working directory tree, then from the repo root."""
    load_dotenv()
    load_dotenv(REPO_ROOT / ".env")


class Handler(SimpleHTTPRequestHandler):
    """Static file handler plus the two review API endpoints."""

    def send_json(self, code: int, data: dict) -> None:
        encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        if self.path == "/api/rubric":
            self.send_json(200, load_rubric())
            return
        if self.path == "/api/status":
            cfg = get_agent_config()
            self.send_json(
                200,
                {
                    "aiConfigured": cfg["configured"],
                    "cloudflareScoringConfigured": is_cloudflare_configured(),
                    "provider": cfg["provider"],
                    "model": cfg["model"],
                    "cache": cfg["cache"],
                },
            )
            return
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/home":
            self.path = "/home.html"
        elif clean_path == "/" and not INDEX_FILE.is_file():
            self.path = "/home.html"
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/review":
            self.send_json(404, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception:
            self.send_json(400, {"error": "Invalid JSON body"})
            return

        text = str(payload.get("text", "")).strip()
        if not text:
            self.send_json(400, {"error": "Advert description is required"})
            return
        if len(text) > MAX_AD_CHARS:
            self.send_json(
                400,
                {"error": f"Advert description must be {MAX_AD_CHARS} characters or fewer."},
            )
            return

        cfg = get_agent_config()
        if not cfg["configured"]:
            self.send_json(
                400,
                {
                    "error": "OPENROUTER_API_KEY is not set in .env or environment variables."
                },
            )
            return

        try:
            result = run_ontario_law_agent(payload)
            self.send_json(200, result)
        except Exception as err:
            self.send_json(502, {"error": f"LangChain agent review failed: {err}"})


def main() -> int:
    if not HOME_FILE.is_file() and not INDEX_FILE.is_file():
        print(f"Missing interface file in: {STATIC_DIR}", file=sys.stderr)
        return 1

    load_environment()
    cache_info = load_or_warm_cache(force_refresh=False)
    print(f"Ontario law cache: {cache_info.get('source')} ({cache_info.get('doc_count')} docs)")
    handler = partial(Handler, directory=str(STATIC_DIR))

    print(f"Serving Fairly at http://127.0.0.1:{PORT}")
    cfg = get_agent_config()
    if cfg["configured"]:
        print(f"LangChain Agentic RAG ready: {cfg['provider']} ({cfg['model']})")
    else:
        print(
            "OPENROUTER_API_KEY not found yet: the offline checker still works, "
            f"the AI review will stay disabled (default model: {DEFAULT_MODEL})."
        )

    ThreadingHTTPServer(("127.0.0.1", PORT), handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
