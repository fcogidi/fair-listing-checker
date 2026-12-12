#!/usr/bin/env python3
"""Local server for Fair Rental Ad Checker powered by LangChain Agentic RAG.

Loads OPENROUTER_API_KEY from .env (via python-dotenv) and runs the
LangChain agent in ontario_law_agent.py using google/gemini-4-hydrogen.
"""

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from ontario_law_agent import get_agent_config, load_or_warm_cache, run_ontario_law_agent

PORT = int(os.environ.get("PORT", "8000"))


class Handler(SimpleHTTPRequestHandler):
    def send_json(self, code, data):
        encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/api/status":
            cfg = get_agent_config()
            self.send_json(
                200,
                {
                    "aiConfigured": cfg["configured"],
                    "provider": cfg["provider"],
                    "model": cfg["model"],
                    "cache": cfg["cache"],
                },
            )
            return
        super().do_GET()

    def do_POST(self):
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


if __name__ == "__main__":
    cache_info = load_or_warm_cache(force_refresh=False)
    print(f"Ontario law cache: {cache_info.get('source')} ({cache_info.get('doc_count')} docs)")
    print(f"Serving Fair Rental Ad Checker at http://127.0.0.1:{PORT}")
    cfg = get_agent_config()
    if cfg["configured"]:
        print(f"LangChain Agentic RAG ready: {cfg['provider']} ({cfg['model']})")
    else:
        print("OPENROUTER_API_KEY not found yet.")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
