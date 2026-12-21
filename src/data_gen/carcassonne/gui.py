"""Local, single-game policy debugger. Run with `uv run carcassonne`."""

from collections.abc import Callable
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from random import Random
from threading import Lock

from . import Action, Game, Mode, State, tile_types

Policy = Callable[[State], Action]
_FILES = {
    "/": ("index.html", "text/html"),
    "/board.js": ("board.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/tiles.png": ("tiles.png", "image/png"),
}


class _Session:
    def __init__(self, policy, seed, mode):
        self.policy = policy
        self.name = (
            getattr(policy, "__name__", type(policy).__name__) if policy else "Random"
        )
        self.version = 0
        self.reset(seed, mode)

    def reset(self, seed, mode):
        self.game = Game(seed, mode)
        self.history = []
        self.suggest()

    def suggest(self):
        state = self.game.state
        self.proposal = self.error = None
        if state.done:
            return
        if self.policy is None:
            self.proposal = Random(f"{self.game.seed}:{len(self.history)}").choice(
                state.actions
            )
            return
        try:
            action = self.policy(state)
            if not isinstance(action, Action) or not all(
                type(value) is int for value in asdict(action).values()
            ):
                raise TypeError("Policy must return an Action with integer fields")
            self.proposal = action
        except Exception as exc:
            # Keep the failing position inspectable instead of playing a fallback move.
            self.error = f"{type(exc).__name__}: {exc}"

    @property
    def pick(self):
        if self.proposal in self.game.state.actions:
            return self.game.state.actions.index(self.proposal)
        return None

    def update(self, path, data):
        if data.get("version") != self.version:
            raise ValueError("Game changed in another tab. Reload this page.")
        if path == "/reset":
            self.reset(data["seed"], data["mode"])
        elif path == "/undo" and self.history:
            _, self.proposal, self.error = self.history.pop()
            # SGE game copies share their draw RNG. Replay to restore the deck too.
            self.game.reset()
            for action, _, _ in self.history:
                self.game.step(action)
        elif path == "/step":
            i = data["index"]
            if type(i) is not int or not 0 <= i < len(self.game.state.actions):
                raise ValueError("Invalid action index")
            action = self.game.state.actions[i]
            self.game.step(action)
            self.history.append((action, self.proposal, self.error))
            self.suggest()
        else:
            raise ValueError("Unavailable command")
        self.version += 1

    def snapshot(self):
        state = self.game.state
        return dict(
            asdict(state),
            seed=self.game.seed,
            winners=state.winners,
            version=self.version,
            policy=self.name,
            pick=self.pick,
            proposal=asdict(self.proposal) if self.proposal else None,
            error=self.error,
            types=[asdict(t) for t in tile_types()],
        )


def _server(session, port):
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body, content_type="application/json", status=200):
            self.send_response(status)
            if content_type.startswith("text/"):
                content_type += "; charset=utf-8"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def error(self, status, message):
            self.reply(json.dumps({"error": message}).encode(), status=status)

        def do_GET(self):
            if self.path in _FILES:
                name, mime = _FILES[self.path]
                self.reply(Path(__file__).with_name(name).read_bytes(), mime)
            elif self.path == "/state":
                with lock:
                    body = json.dumps(session.snapshot()).encode()
                self.reply(body)
            else:
                self.error(404, "Not found")

        def do_POST(self):
            if self.headers.get("Origin") not in origins:
                return self.error(
                    403, f"Origin not allowed. Open the debugger at {url}"
                )
            if self.headers.get_content_type() != "application/json":
                return self.error(415, "Expected application/json")
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 1024:
                    raise ValueError("Invalid request size")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("Expected an object")
                with lock:
                    session.update(self.path, data)
                    body = json.dumps(session.snapshot()).encode()
                self.reply(body)
            except (KeyError, ValueError, TypeError) as exc:
                self.error(400, str(exc))

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{server.server_port}"
    origins = {url, f"http://localhost:{server.server_port}"}
    return server


def serve(
    policy: Policy | None = None,
    *,
    seed: int = 2084,
    mode: Mode = "competitive",
    port: int = 8765,
) -> None:
    """Serve a two-player debugger on loopback. A policy picks one of state.actions."""
    with _server(_Session(policy, seed, mode), port) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Carcassonne debugger: {url}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
