"""Loopback-only adapter to preserve provider token IDs and stabilize dynamic IDs."""

import hashlib
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent_components import derived, record


def compact(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def recursive_map(obj, mapping):
    if isinstance(obj, dict):
        return {k: recursive_map(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [recursive_map(v, mapping) for v in obj]
    if isinstance(obj, str):
        return mapping.get(obj, obj)
    return obj


class PlannerProxy:
    def __init__(self, case, seed, backend):
        self.case = case
        self.seed = seed
        self.backend = backend
        self.turn = 0
        self.mapping = {}
        self.previous = {}
        self.session_lock = threading.RLock()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                with proxy.session_lock:
                    try:
                        proxy.forward(self)
                    except Exception as exc:
                        record(case, "planner_errors", {"round": proxy.turn, "error": repr(exc)})
                        if not getattr(self, "answered", False):
                            self.send_error(502, "Local planner request failed")

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.http.server_port}/v1"

    def __exit__(self, *args):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(timeout=5)

    def adapt_response(self, packet, round_, accum):
        if "id" in packet:
            stable = f"chatcmpl-g5-{round_:04d}"
            self.mapping[packet["id"]] = stable
            packet["id"] = stable
        for choice in packet.get("choices", []):
            accum.extend(choice.get("token_ids") or [])
            sample = choice.get("delta") or choice.get("message") or {}
            for index, call in enumerate(sample.get("tool_calls") or []):
                if call.get("id"):
                    stable = f"call_g5_{round_:04d}_{call.get('index',index):02d}"
                    self.mapping[call["id"]] = stable
                    call["id"] = stable
        return packet

    def forward(self, handler):
        length = int(handler.headers["Content-Length"])
        parsed = recursive_map(json.loads(handler.rfile.read(length)), self.mapping)
        digest = hashlib.sha256(compact(parsed)).hexdigest()
        round_ = self.previous.get(digest)
        if round_ is None:
            self.turn += 1
            round_ = self.turn
            self.previous[digest] = round_
        payload = {**parsed, "seed": derived(self.seed, round_), "return_token_ids": True}
        if payload.get("stream"):
            payload["stream_options"] = {
                **(payload.get("stream_options") or {}),
                "include_usage": True,
            }
        blob = compact(payload)
        self.request_number = getattr(self, "request_number", 0) + 1
        record(
            self.case,
            "requests",
            {
                "round": round_,
                "seed": payload["seed"],
                "sha256": hashlib.sha256(blob).hexdigest(),
                "message_count": len(payload["messages"]),
            },
        )
        hint = self.case / "active_round.tmp"
        hint.write_text(str(round_))
        hint.replace(self.case / "active_round.txt")
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.backend}/v1/chat/completions",
            blob,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        token_ids = []
        usage = None
        first = None
        start = time.perf_counter()
        with urllib.request.urlopen(request, timeout=3600) as response:
            handler.send_response(200)
            handler.send_header("Content-Type", response.headers["Content-Type"])
            handler.end_headers()
            handler.answered = True
            if payload.get("stream"):
                while True:
                    line = response.readline()
                    if not line:
                        break
                    if not line.startswith(b"data:"):
                        handler.wfile.write(line)
                        continue
                    text = line[5:].strip()
                    if text == b"[DONE]":
                        self.save(round_, token_ids, usage, start, first)
                        handler.wfile.write(line)
                        handler.wfile.flush()
                        return
                    packet = json.loads(text)
                    if packet.get("usage"):
                        usage = packet["usage"]
                    count = len(token_ids)
                    packet = self.adapt_response(packet, round_, token_ids)
                    if first is None and len(token_ids) > count:
                        first = time.perf_counter()
                    handler.wfile.write(b"data: " + compact(packet) + b"\n")
                    handler.wfile.flush()
                raise RuntimeError("Planner stream closed before DONE")
            packet = json.loads(response.read())
            packet = self.adapt_response(packet, round_, token_ids)
            self.save(round_, token_ids, packet.get("usage"), start, None)
            handler.wfile.write(compact(packet))

    def save(self, round_, tokens, usage, start, first):
        if not usage or len(tokens) != usage["completion_tokens"]:
            raise RuntimeError(
                f"Provider telemetry mismatch for round {round_}: {len(tokens)} output IDs"
            )
        end = time.perf_counter()
        record(
            self.case,
            "planner",
            {
                "round": round_,
                "output_tokens": len(tokens),
                "output_token_sha256": hashlib.sha256(compact(tokens)).hexdigest(),
                "usage": usage,
                "wall_s": end - start,
                "decode_s": None if first is None else end - first,
            },
        )
