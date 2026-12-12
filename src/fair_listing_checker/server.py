#!/usr/bin/env python3
"""Local server for the Fair Listing Checker (LangChain Agentic RAG).

Serves the self-contained interface from ``fair_listing_checker/static/`` and
exposes two JSON endpoints:

- ``GET  /api/status`` -> whether an OpenRouter key is configured
- ``POST /api/review`` -> runs the Ontario law review agent

Run it with ``uv run fair-listing-checker`` (or ``uv run python -m
fair_listing_checker``) from the repository root. ``OPENROUTER_API_KEY`` is read
from the repo-root ``.env`` via python-dotenv.
"""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

from fair_listing_checker.ontario_law_agent import (
    DEFAULT_MODEL,
    get_agent_config,
    run_ontario_law_agent,
)

PACKAGE_DIR = Path(__file__).resolve().parent
STATIC_DIR = PACKAGE_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"

# src/fair_listing_checker/server.py -> repository root. Only correct for an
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
        if self.path == "/api/status":
            cfg = get_agent_config()
            self.send_json(
                200,
                {
                    "aiConfigured": cfg["configured"],
                    "provider": cfg["provider"],
                    "model": cfg["model"],
                },
            )
            return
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

        if not str(payload.get("text", "")).strip():
            self.send_json(400, {"error": "Advert description is required"})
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
    if not INDEX_FILE.is_file():
        print(f"Missing interface file: {INDEX_FILE}", file=sys.stderr)
        return 1

    load_environment()
    handler = partial(Handler, directory=str(STATIC_DIR))

    print(f"Serving Fair Listing Checker at http://127.0.0.1:{PORT}")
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
