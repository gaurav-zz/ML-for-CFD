"""Open the local airfoil screening workbench."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser

from src.workbench.batch import predict_sections
from src.workbench.model import load_pinned_model


ASSETS = Path(__file__).with_name("static")
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css")}
MAX_BODY = 40 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, content_type="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path not in FILES:
            return self.reply(HTTPStatus.NOT_FOUND, {"error": "Unknown resource."})
        name, content_type = FILES[self.path]
        self.reply(HTTPStatus.OK, (ASSETS / name).read_bytes(), content_type)

    def do_POST(self):
        if self.path != "/api/predict":
            return self.reply(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint."})
        host = self.headers.get("Host", "")
        port = self.server.server_port
        if host not in {f"localhost:{port}", f"127.0.0.1:{port}"} or self.headers.get("Origin", f"http://{host}") != f"http://{host}":
            return self.reply(HTTPStatus.FORBIDDEN, {"error": "Open the workbench at its local address."})
        if self.headers.get_content_type() != "application/json":
            return self.reply(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Expected JSON."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self.reply(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Reduce the batch to under 40 MiB per request."})
            result = predict_sections(json.loads(self.rfile.read(length)))
        except (ValueError, OverflowError, RecursionError) as error:
            return self.reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        self.reply(HTTPStatus.OK, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="Loopback port (default: any available port)")
    parser.add_argument("--no-browser", action="store_true", help="Print the URL and serve without opening a tab")
    args = parser.parse_args()
    load_pinned_model()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Airfoil screening is ready at {url}\nPress Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
