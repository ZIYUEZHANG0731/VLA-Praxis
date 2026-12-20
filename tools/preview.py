"""Preview the static study on loopback, including browser seeks within MP4s."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


SITE = Path(__file__).resolve().parents[1] / "docs"
TYPES = {
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8", ".jpg": "image/jpeg",
    ".mp4": "video/mp4", ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}


def asset(url):
    path = unquote(urlsplit(url).path).removeprefix("/").removeprefix("VLA-Praxis/")
    if not path:
        path = "index.html"
    if path != "index.html" and not path.startswith("assets/"):
        return None
    target = (SITE / path).resolve()
    if target.is_relative_to(SITE) and target.suffix in TYPES and target.is_file():
        return target
    return None


def byte_span(header, size):
    """Return the half-open interval for a single range, or None for a full response."""
    match = re.fullmatch(r"bytes=([0-9]{0,18})-([0-9]{0,18})", header or "")
    if not match or not any(match.groups()):
        return None
    first, last = match.groups()
    if first:
        start = int(first)
        stop = min(size, int(last) + 1) if last else size
    else:
        start, stop = max(0, size - int(last)), size
    if start >= stop:
        raise ValueError("Unsatisfiable range")
    return start, stop


class Preview(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.serve(head=True)

    def do_GET(self):
        self.serve(head=False)

    def serve(self, head):
        try:
            file = asset(self.path)
        except (OSError, ValueError, RuntimeError):
            file = None
        if file is None:
            self.send_error(404)
            return
        size = file.stat().st_size
        try:
            span = None if head else byte_span(self.headers.get("Range"), size)
        except ValueError:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        start, stop = span or (0, size)
        self.send_response(206 if span else 200)
        self.send_header("Content-Type", TYPES[file.suffix])
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(stop - start))
        self.send_header("Cache-Control", "no-cache")
        if span:
            self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
        self.end_headers()
        if not head:
            try:
                with file.open("rb") as stream:
                    stream.seek(start)
                    while stream.tell() < stop:
                        data = stream.read(min(65536, stop - stream.tell()))
                        if not data:
                            break
                        self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                # A browser can abandon the current request when the viewer seeks.
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    with ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), Preview) as server:
        print(f"Preview at http://127.0.0.1:{server.server_port}/  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
