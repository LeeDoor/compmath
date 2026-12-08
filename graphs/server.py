"""Локальный HTTP-сервер для главного меню алгоритмов на графах."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlsplit


WEB_ROOT = Path(__file__).parent / "web"


class GraphsHandler(BaseHTTPRequestHandler):
    server_version = "GraphsHTTP/1.0"

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/scc":
            path = "/scc.html"
        elif path == "/theory":
            path = "/theory.html"
        relative_path = "index.html" if path == "/" else unquote(path.lstrip("/"))
        file_path = (WEB_ROOT / relative_path).resolve()
        try:
            file_path.relative_to(WEB_ROOT.resolve())
        except ValueError:
            self.send_error(404, "Not found")
            return
        if not file_path.is_file():
            self.send_error(404, "Not found")
            return

        content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        if content_type.startswith("text/") or content_type == "application/javascript":
            content_type += "; charset=utf-8"
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Запустить меню алгоритмов на графах.")
    parser.add_argument("--host", default="127.0.0.1", help="Адрес сервера (по умолчанию 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8001, help="Порт сервера (по умолчанию 8001).")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), GraphsHandler)
    print(f"Откройте http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСервер остановлен.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
