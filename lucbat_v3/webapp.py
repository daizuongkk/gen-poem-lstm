"""Serve a small local web interface for the V3 poetry generator."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .taxonomy import PARENTS, SUBTOPICS

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PAGE = ROOT / "web" / "index.html"


def available_runs() -> list[str]:
    if not RUNS.exists():
        return []
    paths = []
    for checkpoint in RUNS.rglob("best.pt"):
        if (checkpoint.parent / "metadata.json").is_file():
            paths.append(checkpoint.parent.relative_to(ROOT).as_posix())
    return sorted(paths)


class Handler(BaseHTTPRequestHandler):
    server_version = "LucBatWeb/1.0"

    def respond(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            data = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/options":
            self.respond(200, {
                "topics": PARENTS,
                "subtopics": SUBTOPICS,
            })
        else:
            self.respond(404, {"error": "Không tìm thấy trang này."})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/generate":
            self.respond(404, {"error": "Không tìm thấy trang này."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 32_000:
                raise ValueError("Dữ liệu gửi lên không hợp lệ.")
            values = json.loads(self.rfile.read(size))
            if not isinstance(values, dict):
                raise ValueError("Dữ liệu gửi lên không hợp lệ.")
            mode = values.get("mode", "gemini")
            if mode not in ("gemini", "lstm"):
                raise ValueError("Chế độ sinh không hợp lệ.")
            if mode == "lstm" and values.get("run", "") not in available_runs():
                raise ValueError("Hãy chọn một checkpoint hợp lệ trong danh sách.")
            theme = str(values.get("theme", "")).strip()
            if not theme or len(theme) > 1200:
                raise ValueError("Hãy nhập thi ý (tối đa 1.200 ký tự).")
            lines = int(values.get("lines", 4))
            if lines < 2 or lines > 16 or lines % 2:
                raise ValueError("Số dòng phải là số chẵn từ 2 đến 16.")
            keywords = [str(item).strip() for item in values.get("keywords", []) if str(item).strip()]
            if len(keywords) > 16:
                raise ValueError("Tối đa 16 từ khóa.")
            samples = max(1, min(256, int(values.get("samples", 48))))
            width = max(1, min(64, int(values.get("width", 12))))
            seed = int(values.get("seed", 42))
            if mode == "gemini":
                from .gen import generate_gemini

                result = generate_gemini(
                    theme=theme,
                    topic=values.get("topic") or None,
                    subtopic=values.get("subtopic") or None,
                    prefix=str(values.get("prefix", "")).strip(),
                    lines=lines,
                    keywords=keywords,
                )
            else:
                backend = values.get("backend", "lexical")
                if backend not in ("embedding", "lexical"):
                    raise ValueError("Bộ chấm điểm không hợp lệ.")
                from .generate import generate

                result = generate(
                    run=ROOT / values["run"],
                    theme=theme,
                    topic=values.get("topic") or None,
                    subtopic=values.get("subtopic") or None,
                    prefix=str(values.get("prefix", "")).strip(),
                    lines=lines,
                    keywords=keywords,
                    device=values.get("device", "auto"),
                    backend=backend,
                    local_only=bool(values.get("local_only", False)),
                    seed=seed,
                    samples=samples,
                    width=width,
                )
            self.respond(200, result)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.respond(400, {"error": str(exc)})
        except Exception as exc:  # Surface model and dependency errors in the local UI.
            self.respond(500, {"error": str(exc) or exc.__class__.__name__})

    def log_message(self, fmt: str, *args) -> None:
        print("[lucbat-web] " + fmt % args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Mở giao diện tại http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
