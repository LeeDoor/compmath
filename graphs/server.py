"""Локальный HTTP-сервер для главного меню алгоритмов на графах."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from json import JSONDecodeError
from pathlib import Path
from urllib.parse import unquote, urlsplit

from floyd_warshall import floyd_warshall_trace
from max_flow import ford_fulkerson, karzanov, validate_network


WEB_ROOT = Path(__file__).parent / "web"
MAX_REQUEST_SIZE = 2 * 1024 * 1024


class GraphsHandler(BaseHTTPRequestHandler):
    server_version = "GraphsHTTP/1.0"

    def _send_json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path.startswith("/api/"):
            self._send_json(404, {"error": "API endpoint not found."})
            return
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

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/max-flow":
            self._handle_max_flow()
            return
        if path != "/api/floyd-warshall":
            self._send_json(404, {"error": "API endpoint not found."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return
        if content_length < 0 or content_length > MAX_REQUEST_SIZE:
            self._send_json(413, {"error": "Request body is too large."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            matrix = payload["matrix"]
            source = payload["source"]
            target = payload["target"]
            if (
                isinstance(source, bool)
                or not isinstance(source, int)
                or isinstance(target, bool)
                or not isinstance(target, int)
            ):
                raise ValueError("Индексы начальной и конечной вершин должны быть целыми.")
            distances, next_hop, trace = floyd_warshall_trace(matrix, source, target)
            path = trace[-1]["path"]
        except (
            JSONDecodeError,
            UnicodeDecodeError,
            KeyError,
            TypeError,
            ValueError,
            IndexError,
        ) as error:
            self._send_json(400, {"error": str(error) or "Invalid JSON request."})
            return

        self._send_json(
            200,
            {
                "distances": distances,
                "path": path,
                "distance": distances[source][target],
                "trace": trace,
            },
        )

    def _handle_max_flow(self) -> None:
        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return
        if content_length < 0 or content_length > MAX_REQUEST_SIZE:
            self._send_json(413, {"error": "Request body is too large."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            vertices = payload["vertices"]
            edges = payload["edges"]
            source = payload["source"]
            sink = payload["sink"]
            validated_edges = validate_network(vertices, edges, source, sink)
            karzanov_result = karzanov(
                vertices,
                [
                    {"from": start, "to": end, "capacity": capacity}
                    for start, end, capacity in validated_edges
                ],
                source,
                sink,
            )
            ford_result = ford_fulkerson(
                vertices,
                [
                    {"from": start, "to": end, "capacity": capacity}
                    for start, end, capacity in validated_edges
                ],
                source,
                sink,
            )
            if karzanov_result["value"] != ford_result["value"]:
                raise RuntimeError("Алгоритмы вернули разные значения потока.")
        except (
            JSONDecodeError,
            UnicodeDecodeError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            self._send_json(400, {"error": str(error) or "Invalid JSON request."})
            return

        self._send_json(
            200,
            {
                "vertices": vertices,
                "source": source,
                "sink": sink,
                "karzanov": karzanov_result,
                "ford_fulkerson": ford_result,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Запустить меню алгоритмов на графах.")
    parser.add_argument("--host", default="127.0.0.1", help="Адрес сервера (по умолчанию 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8001, help="Порт сервера (по умолчанию 8001).")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), GraphsHandler)
    print(f"Open http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
