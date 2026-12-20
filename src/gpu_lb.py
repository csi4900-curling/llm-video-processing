#!/usr/bin/env python3
"""Run N replicas of one GGUF model (one per GPU) behind one endpoint.

gpu_lb.py. Any HuggingFace GGUF repo or local path; with no --model a
picker offers the GGUF models already in the local HuggingFace cache.

WHY `unsloth run` AND NOT THE PYTHON API
----------------------------------------
Unsloth's Python loader (FastLanguageModel.from_pretrained) DEQUANTIZES a GGUF
to 16-bit by default (see unsloth/models/_utils.py:gguf_dequantize_kwargs ->
GgufConfig(dequantize=True)). A 30B GGUF becomes ~59 GB of bf16, which does not
fit a 24 GB card. `unsloth run` serves the GGUF through llama.cpp, which keeps
the quantized weights as they are. So each replica here is an `unsloth run
--api-only` server pinned to one GPU, and this script is the balancer in front.

USAGE
-----
  python gpu_lb.py                       # picker, then 2 replicas on :8000
  python gpu_lb.py --model org/repo      # skip the picker
  python gpu_lb.py --check               # verify prerequisites, load nothing
  python gpu_lb.py --fake                # stub replicas, no GPU needed
  python gpu_lb.py --attach URL[=KEY]    # balance servers you started

Then point any OpenAI client at http://127.0.0.1:8000/v1
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import html
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast


if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Awaitable,
        Callable,
        Iterable,
    )


# Imported at module scope on purpose: this file uses `from __future__ import
# annotations`, so FastAPI resolves endpoint signatures as strings and needs
# `Request` findable in the module globals. A local import makes it treat
# `request` as a query parameter and every route answers 422.
try:
    import httpx
    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse, Response, StreamingResponse
except ImportError as _exc:
    sys.exit(
        f"error: gpu_lb needs fastapi, uvicorn and httpx ({_exc}).\n"
        "       install them with:  uv sync --all-extras"
        "  (or pip install fastapi uvicorn httpx)"
    )

MARKER_ENV = "_UNSLOTH_START_API_KEY_MARKER"

# where huggingface_hub leaves downloads; used for the model picker
HF_HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"


def local_gguf_models() -> list[str]:
    """GGUF repo ids already downloaded into the local HuggingFace cache."""
    if not HF_HUB_CACHE.is_dir():
        return []
    ids = []
    for d in sorted(HF_HUB_CACHE.glob("models--*")):
        repo = d.name.removeprefix("models--").replace("--", "/", 1)
        if "gguf" in repo.lower() and (d / "snapshots").is_dir():
            ids.append(repo)
    return ids


def local_variant(model: str) -> str:
    """The quant variant of `model` already downloaded in the HF cache.

    Walks the repo's snapshots newest-first and strips the '<base>-GGUF'
    prefix off the first cached main GGUF's name it finds (or, when a
    snapshot caches the quant as a subdirectory, uses that directory's
    name). Newest-first matters: a half-fetched newer snapshot, like one
    holding only an mmproj, must not hide the quant an older snapshot
    already holds. Returns '' for local paths, uncached repos or
    ambiguous layouts (then Unsloth picks as before).
    """
    if "/" not in model:
        return ""
    org, _, name = model.partition("/")
    snaps = HF_HUB_CACHE / f"models--{org}--{name}" / "snapshots"
    if not snaps.is_dir():
        return ""
    base = name.removesuffix("-GGUF")
    newest = sorted(
        snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True
    )
    for snap in newest:
        mains = [
            p
            for p in snap.glob("*.gguf")
            if not p.name.lower().startswith(("mmproj", "dflash", "mtp"))
        ]
        if len(mains) == 1:
            stem = mains[0].stem
            if stem.startswith(base + "-"):
                return stem[len(base) + 1 :]
        # some repos cache a quant as a subdirectory named after the variant
        quants = [
            d.name
            for d in snap.iterdir()
            if d.is_dir() and not d.name.lower().startswith(("mtp", "mmproj"))
        ]
        if len(quants) == 1:
            return quants[0]
    return ""


def choose_model() -> str:
    """Pick the model to serve; the CLI twin of the GUI's model combo.

    Lists the cached GGUF repos, re-scans on request and accepts any
    repo id or local path as free text. Non-interactive shells fall
    back to the single cached model or exit with a hint.
    """
    models = local_gguf_models()
    if not sys.stdin.isatty():
        if len(models) == 1:
            return models[0]
        sys.exit(
            "error: no --model given and the cache holds "
            f"{len(models)} GGUF repos ({', '.join(models) or 'none'}). "
            "Pass --model or run from a terminal."
        )
    while True:
        print("GGUF models in the local HuggingFace cache:")
        for i, m in enumerate(models, 1):
            print(f"  [{i}] {m}")
        print("  [r] re-scan")
        pick = input("model number or id (blank = cancel): ").strip()
        if not pick:
            sys.exit("error: no model chosen.")
        if pick.lower() in {"r", "refresh"}:
            models = local_gguf_models()
            continue
        if pick.isdigit() and 1 <= int(pick) <= len(models):
            return models[int(pick) - 1]
        return pick


# --------------------------------------------------------------------------
# backend bookkeeping
# --------------------------------------------------------------------------


@dataclass
class Backend:
    """One replica: where it lives and how it is doing."""

    gpu: int
    port: int
    proc: subprocess.Popen | None = None
    base_url: str = ""
    api_key: str = ""
    ready: bool = False
    healthy: bool = False
    in_flight: int = 0
    served: int = 0
    last_error: str = ""
    started_at: float = field(default_factory=time.time)

    @property
    def label(self) -> str:
        """Short name used in logs and the status page."""
        return f"gpu{self.gpu}"

    def as_dict(self) -> dict[str, Any]:
        """Status-page row for this backend."""
        return {
            "gpu": self.gpu,
            "port": self.port,
            "url": self.base_url,
            "ready": self.ready,
            "healthy": self.healthy,
            "in_flight": self.in_flight,
            "served": self.served,
            "uptime_s": round(time.time() - self.started_at, 1),
            "last_error": self.last_error,
        }


class Balancer:
    """Shared state + routing for every request."""

    def __init__(
        self, backends: list[Backend], policy: str, api_key: str = ""
    ) -> None:
        """Store the replicas, the routing policy and the required key."""
        self.backends = backends
        self.policy = policy
        self.api_key = api_key
        self._rr = 0
        self._lock = threading.Lock()

    def live(self) -> list[Backend]:
        """Backends that finished their handshake and have a key."""
        return [b for b in self.backends if b.ready and b.api_key]

    def order(self) -> list[Backend]:
        """Backends to try, best first. Failover walks this list."""
        live = self.live()
        if not live:
            return []
        if self.policy == "random":
            live = live[:]
            random.shuffle(live)
            return live
        if self.policy == "round-robin":
            with self._lock:
                start = self._rr
                self._rr += 1
            return live[start % len(live) :] + live[: start % len(live)]
        # least-loaded: fewest in-flight wins, ties broken round-robin
        low = min(b.in_flight for b in live)
        tied = [b for b in live if b.in_flight == low]
        with self._lock:
            pick = tied[self._rr % len(tied)]
            self._rr += 1
        rest = [b for b in live if b is not pick]
        rest.sort(key=lambda b: b.in_flight)
        return [pick, *rest]


# --------------------------------------------------------------------------
# replica launching (`unsloth run`)
# --------------------------------------------------------------------------


def find_unsloth() -> str:
    """Absolute path of the `unsloth` CLI, or exit with an install hint."""
    exe = shutil.which("unsloth")
    if not exe:
        sys.exit(
            "error: the `unsloth` command is not on PATH.\n"
            "       Install it with:  curl -fsSL "
            "https://unsloth.ai/install.sh | sh"
        )
    return exe


def build_command(args: argparse.Namespace, gpu: int, port: int) -> list[str]:
    """The `unsloth run --api-only` argv for one replica."""
    model = args.model if not args.variant else f"{args.model}:{args.variant}"
    cmd = [
        args.unsloth,
        "run",
        "--model",
        model,
        "--api-only",
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--parallel",
        str(args.parallel),
    ]
    if args.max_seq_length:
        cmd += ["--max-seq-length", str(args.max_seq_length)]
    if args.gpu_memory_mode != "auto":
        cmd += ["--gpu-memory-mode", args.gpu_memory_mode]
    if args.pin == "gpu-flag":
        # Ask Unsloth for this specific card instead of hiding the others.
        cmd += ["--gpus", str(gpu)]
    if args.disable_tools:
        cmd += ["--disable-tools"]
    if args.mmproj_offload:
        # Unsloth's auto-fit often parks the vision projector on CPU; the
        # pipeline is a vision task, so keep it on the card by default.
        cmd += ["--mmproj-offload"]
    if args.speculative_type != "auto":
        # auto lets Unsloth decide per GPU (it may drop the drafter on
        # tighter cards); forcing keeps both replicas decoding the same way
        cmd += ["--speculative-type", args.speculative_type]
    cmd += args.extra
    return cmd


def backend_env(args: argparse.Namespace, gpu: int) -> dict[str, str]:
    """Child env: handshake marker plus the GPU-pinning choice."""
    env = os.environ.copy()
    # the child prints UNSLOTH_START_PORT / _API_KEY when this is set
    env[MARKER_ENV] = "1"
    if args.pin == "gpu-flag":
        # an inherited CUDA_VISIBLE_DEVICES would confine the replica anyway
        env.pop("CUDA_VISIBLE_DEVICES", None)
    if args.pin == "env":
        # the replica then only *sees* its own card; placement cannot stray
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def pump_output(
    backend: Backend,
    stream: Iterable[str],
    *,
    echo: bool,
    prefix: str,
    logf: TextIO | None = None,
) -> None:
    """Read a replica's stdout: mirror it to the log, grab the handshake."""
    key_re = re.compile(r"^\s*API Key:\s+(\S+)")
    for raw in stream:
        line = raw.rstrip("\n")
        if logf is not None:
            with contextlib.suppress(OSError, ValueError):
                logf.write(raw if raw.endswith("\n") else raw + "\n")
        if line.startswith("UNSLOTH_START_PORT:"):
            with contextlib.suppress(ValueError):
                backend.port = int(line.split(":", 1)[1].strip())
                backend.base_url = f"http://127.0.0.1:{backend.port}"
        elif line.startswith("UNSLOTH_START_API_KEY:"):
            backend.api_key = line.split(":", 1)[1].strip()
            backend.ready = True
        else:
            m = key_re.match(line)
            if m and not backend.api_key:
                backend.api_key = m.group(1)
                backend.ready = True
        if echo and line.strip():
            print(f"{prefix}{line}", flush=True)


def spawn(
    args: argparse.Namespace, gpu: int, port: int, *, echo: bool
) -> Backend:
    """Start one replica process and start mirroring its output."""
    backend = Backend(gpu=gpu, port=port, base_url=f"http://127.0.0.1:{port}")
    if args.fake:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_fake-worker",
            "--port",
            str(port),
            "--gpu",
            str(gpu),
            "--model",
            args.model,
        ]
    else:
        cmd = build_command(args, gpu, port)
    log = Path(args.log_dir) / f"replica-gpu{gpu}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{backend.label}] starting: {' '.join(cmd)}", flush=True)
    print(f"[{backend.label}] log: {log}", flush=True)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=backend_env(args, gpu),
        bufsize=1,
    )
    backend.proc = proc
    # stdout=PIPE above, so it is never None at runtime
    stream = cast("TextIO", proc.stdout)
    threading.Thread(
        target=lambda: _pump(
            backend, stream, log, echo=echo, prefix=f"[{backend.label}] "
        ),
        daemon=True,
    ).start()
    return backend


def _pump(
    backend: Backend,
    stream: Iterable[str],
    log_path: Path,
    *,
    echo: bool,
    prefix: str,
) -> None:
    """Mirror one replica's output to its log file until it exits."""
    with log_path.open(
        "a", buffering=1, encoding="utf-8", errors="replace"
    ) as logf:
        pump_output(backend, stream, echo=echo, prefix=prefix, logf=logf)


def wait_ready(backend: Backend, timeout: int, note: str) -> bool:
    """Poll until the replica printed its handshake (or died/timed out)."""
    deadline = time.time() + timeout
    last = 0
    while time.time() < deadline:
        if backend.proc and backend.proc.poll() is not None:
            backend.last_error = (
                f"replica exited with code {backend.proc.returncode}"
            )
            print(
                f"[{backend.label}] FAILED: {backend.last_error} "
                f"(see its log)",
                flush=True,
            )
            return False
        if backend.ready and backend.api_key:
            print(
                f"[{backend.label}] ready on {backend.base_url} {note}",
                flush=True,
            )
            return True
        if time.time() - last > 20:
            last = time.time()
            left = int(deadline - time.time())
            print(
                f"[{backend.label}] still loading... {left}s left", flush=True
            )
        time.sleep(1)
    backend.last_error = "timeout waiting for the replica to come up"
    return False


# --------------------------------------------------------------------------
# the balancer (FastAPI)
# --------------------------------------------------------------------------


def make_app(
    state: Balancer,
    client: httpx.AsyncClient,
    health_task_factory: Callable[[], Awaitable[None]],
    on_shutdown: Callable[[], None] | None = None,
) -> FastAPI:
    """Build the balancer app around the shared backend state."""

    @asynccontextmanager
    async def lifespan(_app: object) -> AsyncIterator[None]:
        """Run the health loop; tear replicas down on shutdown."""
        task = asyncio.ensure_future(health_task_factory())
        try:
            yield
        finally:
            # runs on uvicorn's graceful shutdown (Ctrl-C, SIGTERM); this
            # is the only reliable place to tear the replicas down: uvicorn
            # installs its own signal handlers once it starts, replacing
            # any we set first.
            task.cancel()
            if on_shutdown is not None:
                on_shutdown()

    app = FastAPI(
        title="gpu-lb", docs_url=None, redoc_url=None, lifespan=lifespan
    )

    def unauthorized() -> JSONResponse:
        """The 401 body for a missing or wrong API key."""
        return JSONResponse(
            {
                "error": {
                    "message": "missing or bad API key",
                    "type": "auth_error",
                }
            },
            401,
        )

    def check_auth(request: Request) -> JSONResponse | None:
        """401 when a key is configured and the request lacks it."""
        if not state.api_key:
            return None
        got = request.headers.get("authorization", "")
        if got.removeprefix("Bearer ").strip() != state.api_key:
            return unauthorized()
        return None

    @app.get("/")
    async def index(request: Request) -> Response:
        """Status page: one row per replica with live counters."""
        rows = "".join(
            f"<tr><td>{html.escape(b.label)}</td>"
            f"<td>{html.escape(b.base_url)}</td>"
            f"<td>{'up' if b.healthy else 'down'}</td>"
            f"<td>{b.in_flight}</td><td>{b.served}</td>"
            f"<td>{html.escape(b.last_error or '-')}</td></tr>"
            for b in state.backends
        )
        page = (
            "<!doctype html><meta charset=utf-8>"
            "<title>gpu_lb load balancer</title>"
            "<style>body{font:14px/1.5 ui-monospace,monospace;"
            "margin:2rem}"
            "table{border-collapse:collapse}"
            "td,th{border:1px solid #555;padding:.35rem .7rem}"
            "th{background:#222;color:#eee}</style>"
            f"<h2>gpu_lb load balancer &mdash; "
            f"policy: {state.policy}</h2>"
            "<p>Send requests to <code>http://"
            f"{request.headers.get('host', '127.0.0.1')}/v1</code></p>"
            "<table><tr><th>replica</th><th>url</th><th>state</th>"
            "<th>in-flight</th><th>served</th>"
            "<th>last error</th></tr>"
            f"{rows}</table>"
        )
        return Response(page, media_type="text/html")

    @app.get("/health")
    async def health() -> JSONResponse:
        """Backend counters; 503 while no replica is usable."""
        payload = {
            "policy": state.policy,
            "ready_backends": len(state.live()),
            "backends": [b.as_dict() for b in state.backends],
        }
        code = 200 if state.live() else 503
        return JSONResponse(payload, status_code=code)

    @app.get("/v1/models")
    async def models(request: Request) -> JSONResponse:
        """Union of the replicas' model lists."""
        if bad := check_auth(request):
            return bad
        seen: dict[str, Any] = {}
        for b in state.live():
            try:
                r = await client.get(
                    f"{b.base_url}/v1/models", headers=_auth(b), timeout=10
                )
                for m in r.json().get("data", []):
                    seen.setdefault(m.get("id", ""), m)
            except (httpx.HTTPError, OSError, ValueError) as exc:
                b.last_error = f"models: {exc}"
        return JSONResponse({"object": "list", "data": list(seen.values())})

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
    async def proxy(path: str, request: Request) -> Response:
        """Forward one /v1 request, failing over until a replica answers."""
        if bad := check_auth(request):
            return bad
        if path == "models":
            return await models(request)

        body = await request.body()
        wants_stream = False
        if request.method == "POST":
            try:
                wants_stream = bool(json.loads(body or b"{}").get("stream"))
            except ValueError:
                wants_stream = False

        headers = {
            "content-type": request.headers.get(
                "content-type", "application/json"
            )
        }
        order = state.order()
        if not order:
            return JSONResponse(
                {
                    "error": {
                        "message": "no healthy replica available",
                        "type": "server_error",
                    }
                },
                503,
            )

        last_err = "no replica answered"
        for b in order:
            b.in_flight += 1
            url = f"{b.base_url}/v1/{path}"
            try:
                if not wants_stream:
                    r = await client.request(
                        request.method,
                        url,
                        content=body,
                        headers={**headers, **_auth(b)},
                        timeout=None,
                    )
                    b.in_flight -= 1
                    if r.status_code >= 500:
                        # same failover rule as the streaming path below
                        b.healthy = False
                        b.last_error = f"returned {r.status_code}"
                        last_err = f"{b.label} {b.last_error}"
                        continue
                    b.served += 1
                    b.healthy, b.last_error = True, ""
                    return Response(
                        r.content,
                        status_code=r.status_code,
                        media_type=r.headers.get(
                            "content-type", "application/json"
                        ),
                    )

                # streaming: fail over only until the first byte
                # is on the wire
                cm = client.stream(
                    request.method,
                    url,
                    content=body,
                    headers={**headers, **_auth(b)},
                    timeout=None,
                )
                resp = await cm.__aenter__()
                if resp.status_code >= 500:
                    await cm.__aexit__(None, None, None)
                    b.in_flight -= 1
                    b.last_error = f"returned {resp.status_code}"
                    last_err = f"{b.label} {b.last_error}"
                    continue
                b.served += 1
                b.healthy, b.last_error = True, ""

                # defaults bind this iteration's handles at def time; the
                # loop returns right here, so the generator only ever
                # sees this request's replica
                async def gen(
                    _cm: AbstractAsyncContextManager,
                    _resp: httpx.Response,
                    _b: Backend,
                ) -> AsyncGenerator[bytes]:
                    try:
                        async for chunk in _resp.aiter_bytes():
                            yield chunk
                    finally:
                        await _cm.__aexit__(None, None, None)
                        _b.in_flight -= 1

                return StreamingResponse(
                    gen(cm, resp, b),
                    status_code=resp.status_code,
                    media_type=resp.headers.get(
                        "content-type", "text/event-stream"
                    ),
                )
            except (httpx.HTTPError, OSError, ValueError) as exc:
                # a replica-side failure: mark it and try the next one
                b.in_flight -= 1
                b.healthy = False
                b.last_error = f"{type(exc).__name__}: {exc}"
                last_err = f"{b.label}: {b.last_error}"
                continue

        return JSONResponse(
            {"error": {"message": last_err, "type": "server_error"}}, 502
        )

    return app


def _auth(b: Backend) -> dict[str, str]:
    """Header carrying this backend's key (empty when it has none)."""
    return {"authorization": f"Bearer {b.api_key}"} if b.api_key else {}


async def health_loop(
    state: Balancer, client: httpx.AsyncClient, interval: float
) -> None:
    """Periodically probe each replica's /health."""
    while True:
        for b in state.backends:
            if not b.ready:
                continue
            try:
                r = await client.get(f"{b.base_url}/health", timeout=5)
                b.healthy = r.status_code < 400
                if not b.healthy:
                    b.last_error = f"/health -> {r.status_code}"
            except (httpx.HTTPError, OSError, ValueError) as exc:
                b.healthy = False
                b.last_error = f"{type(exc).__name__}: {exc}"
        await asyncio.sleep(interval)


# --------------------------------------------------------------------------
# --fake worker: a stub replica so the balancer can be tested without a GPU
# --------------------------------------------------------------------------


def fake_worker(port: int, gpu: int, model_id: str) -> None:
    """Stub replica: same handshake and endpoints, canned answers."""
    # same handshake a real `unsloth run` performs, so the launcher
    # needs no special case for the stub
    print(f"UNSLOTH_START_PORT: {port}", flush=True)
    print(f"UNSLOTH_START_API_KEY: fake-key-gpu{gpu}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        """The three endpoints a replica is probed or used on."""

        # the base signature's `format` must stay name-compatible
        def log_message(
            self,
            format: str,  # noqa: A002
            *_a: object,
        ) -> None:
            """Keep the stub quiet."""

        def _send(
            self, code: int, body: bytes, ctype: str = "application/json"
        ) -> None:
            """Write one response with its content headers."""
            self.send_response(code)
            self.send_header("content-type", ctype)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            """Serve /health and /v1/models."""
            if self.path == "/health":
                self._send(200, b'{"status":"ok"}')
            elif self.path == "/v1/models":
                self._send(
                    200,
                    json.dumps(
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": model_id,
                                    "object": "model",
                                    "owned_by": "unsloth",
                                }
                            ],
                        }
                    ).encode(),
                )
            else:
                self._send(404, b'{"error":"not found"}')

        def do_POST(self) -> None:
            """Serve /v1/chat/completions, streamed or not."""
            n = int(self.headers.get("content-length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/v1/chat/completions":
                if payload.get("stream"):
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    self.end_headers()
                    for _i in range(3):
                        chunk = {
                            "id": "x",
                            "object": "chat.completion.chunk",
                            "choices": [
                                {
                                    "delta": {"content": f"[gpu{gpu}] "},
                                    "index": 0,
                                }
                            ],
                        }
                        self.wfile.write(
                            f"data: {json.dumps(chunk)}\n\n".encode()
                        )
                        time.sleep(0.05)
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    time.sleep(0.05)
                    self._send(
                        200,
                        json.dumps(
                            {
                                "id": "x",
                                "object": "chat.completion",
                                "choices": [
                                    {
                                        "message": {
                                            "role": "assistant",
                                            "content": f"hello from gpu{gpu}",
                                        },
                                        "index": 0,
                                        "finish_reason": "stop",
                                    }
                                ],
                            }
                        ).encode(),
                    )
            else:
                self._send(404, b'{"error":"not found"}')

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# --------------------------------------------------------------------------
# preflight
# --------------------------------------------------------------------------


def port_free(port: int, host: str = "127.0.0.1") -> bool:
    """True when nothing is listening on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.connect_ex((host, port)) != 0


def preflight(args: argparse.Namespace) -> list[int]:
    """Check the CLI, the GPUs and the ports; return the GPU list."""
    print("checking prerequisites...")
    ok = True

    if not args.fake and not args.attach:
        try:
            args.unsloth = find_unsloth()
            print(f"  unsloth CLI: {args.unsloth}")
        except SystemExit as e:
            print(f"  {e}")
            return []

    smi = shutil.which("nvidia-smi")
    if smi is None:
        print("  nvidia-smi not found - cannot verify GPUs (continuing)")
    else:
        try:
            out = subprocess.run(
                [
                    smi,
                    "--query-gpu=index,name,memory.total,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=20,
                check=True,
            ).stdout
            gpus = []
            for line in out.strip().splitlines():
                idx, name, total, used = [p.strip() for p in line.split(",")]
                gpus.append(int(idx))
                flag = ""
                if args.pin == "env" and float(used) > 2000 and not args.fake:
                    flag = "  <-- busy already; free it or the replica may OOM"
                print(f"  GPU {idx}: {name}  {used}/{total} MiB used{flag}")
            missing = [g for g in args.gpu_list if g not in gpus]
            if missing:
                print(
                    f"  !! GPU index/indices {missing} "
                    f"not reported by nvidia-smi"
                )
                ok = False
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"  nvidia-smi check skipped: {exc}")

    for p in [args.port] + (
        [args.base_port + i for i in range(len(args.gpu_list))]
        if not args.attach
        else []
    ):
        if not port_free(p):
            print(f"  !! port {p} is already in use")
            ok = False
    print("  prerequisites OK" if ok else "  problems found (see above)")
    return args.gpu_list if ok else []


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI surface of the balancer (and of the hidden fake worker)."""
    p = argparse.ArgumentParser(
        description=(
            "Run one GGUF model replica per GPU behind a single "
            "load-balanced endpoint."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    m = p.add_argument_group("model")
    m.add_argument(
        "--model",
        default="",
        help="HF repo or local path; blank opens the cache picker",
    )
    m.add_argument(
        "--variant",
        default="",
        help=(
            "GGUF quant variant; blank = the variant already downloaded "
            "for the repo, else Unsloth's pick"
        ),
    )
    m.add_argument(
        "--max-seq-length",
        type=int,
        default=32768,
        help="context window per replica (0 = model default)",
    )
    m.add_argument(
        "--parallel",
        type=int,
        default=2,
        help="llama-server decode slots per replica (2 replicas x 2 slots)",
    )
    m.add_argument(
        "--gpu-memory-mode", choices=["auto", "manual"], default="auto"
    )
    m.add_argument(
        "--disable-tools",
        action="store_true",
        help=(
            "turn off server-side web search / code execution on the replicas"
        ),
    )
    m.add_argument(
        "--mmproj-offload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "keep the vision projector on the GPU; --no-mmproj-offload lets "
            "Unsloth decide (it often parks it on CPU)"
        ),
    )
    m.add_argument(
        "--speculative-type",
        default="auto",
        choices=[
            "auto",
            "mtp",
            "dspark",
            "dflash",
            "ngram",
            "mtp+ngram",
            "off",
        ],
        help=(
            "speculative decoding mode for the replicas; auto lets Unsloth "
            "decide per GPU (it may drop the drafter on tighter cards)"
        ),
    )

    g = p.add_argument_group("placement")
    g.add_argument("--gpus", default="0,1", help="comma-separated GPU indices")
    g.add_argument(
        "--pin",
        choices=["env", "gpu-flag"],
        default="env",
        help="env: hide other GPUs via CUDA_VISIBLE_DEVICES; "
        "gpu-flag: pass --gpus to unsloth run instead",
    )
    g.add_argument(
        "--base-port",
        type=int,
        default=8890,
        help="first replica port (8888 belongs to unsloth-desktop)",
    )

    b = p.add_argument_group("balancer")
    b.add_argument(
        "--port",
        type=int,
        default=8000,
        help="the single endpoint clients use",
    )
    b.add_argument(
        "--host", default="127.0.0.1", help="bind address for the balancer"
    )
    b.add_argument(
        "--routing",
        choices=["least-loaded", "round-robin", "random"],
        default="least-loaded",
        help="how requests are spread",
    )
    b.add_argument(
        "--api-key",
        default="",
        help="require this key on the balancer (optional)",
    )
    b.add_argument("--health-interval", type=float, default=10.0)

    o = p.add_argument_group("options")
    o.add_argument(
        "--extra",
        action="append",
        default=[],
        help="extra flag passed through to `unsloth run` (repeatable)",
    )
    o.add_argument(
        "--attach",
        action="append",
        default=[],
        help=(
            "balance an already-running server: "
            "URL or URL=API_KEY (repeatable)"
        ),
    )
    o.add_argument(
        "--startup-timeout",
        type=int,
        default=1800,
        help="seconds to wait per replica (first run downloads the GGUF)",
    )
    o.add_argument("--log-dir", default="gpu_lb_logs")
    o.add_argument(
        "--quiet", action="store_true", help="do not mirror replica logs"
    )
    o.add_argument(
        "--check", action="store_true", help="verify prerequisites and exit"
    )
    o.add_argument(
        "--fake",
        action="store_true",
        help="stub replicas; no GPU, no download",
    )
    o.add_argument(
        "--_fake-worker",
        action="store_true",
        dest="fake_worker",
        help=argparse.SUPPRESS,
    )
    o.add_argument("--gpu", type=int, default=0, help=argparse.SUPPRESS)

    args = p.parse_args(argv)
    args.gpu_list = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    return args


def main() -> None:
    """Parse args, start (or attach) replicas, serve until Ctrl-C."""
    args = parse_args()

    if args.fake_worker:
        fake_worker(args.port, args.gpu, args.model or "fake-model")
        return

    if not args.model and not args.check:
        args.model = choose_model()
    if args.model and not args.variant:
        # serve the quant already downloaded for this repo instead of
        # risking a surprise multi-GB download of Unsloth's default pick
        args.variant = local_variant(args.model)

    if not preflight(args):
        sys.exit(1)
    if args.check:
        return

    backends: list[Backend] = []

    if args.attach:
        for spec in args.attach:
            url, _, key = spec.partition("=")
            gpu = len(backends)
            b = Backend(
                gpu=gpu,
                port=0,
                base_url=url.rstrip("/"),
                api_key=key,
                ready=True,
                healthy=True,
            )
            backends.append(b)
            print(f"[replica{gpu}] attached to {b.base_url}")
    else:
        for i, gpu in enumerate(args.gpu_list):
            port = args.base_port + i
            b = spawn(args, gpu, port, echo=not args.quiet)
            backends.append(b)
            note = (
                "(stub)"
                if args.fake
                else "(loading the GGUF; first run downloads it)"
            )
            if not wait_ready(b, args.startup_timeout, note):
                print(
                    f"\n[{b.label}] could not start. "
                    f"Shutting down what did start.",
                    flush=True,
                )
                for other in backends:
                    if other.proc:
                        other.proc.terminate()
                sys.exit(1)

    state = Balancer(backends, args.routing, args.api_key)

    def teardown_replicas() -> None:
        print("\nstopping replicas...", flush=True)
        for b in backends:
            if b.proc and b.proc.poll() is None:
                b.proc.terminate()
        for b in backends:
            if b.proc and b.proc.poll() is None:
                try:
                    b.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    b.proc.kill()
        print("all replicas stopped.", flush=True)

    app = make_app(
        state,
        httpx.AsyncClient(follow_redirects=False),
        lambda: health_loop(state, httpx.AsyncClient(), args.health_interval),
        on_shutdown=teardown_replicas,
    )

    print()
    print("=" * 64)
    print(f"  load balancer   http://{args.host}:{args.port}/v1")
    print(
        f"  model           {args.model}"
        + (f":{args.variant}" if args.variant else "")
    )
    print(f"  routing         {args.routing}")
    print(f"  replicas        {', '.join(b.base_url for b in backends)}")
    print(f"  status page     http://{args.host}:{args.port}/")
    print("=" * 64)
    print(f"\n  curl http://{args.host}:{args.port}/v1/chat/completions \\")
    print('    -H "Content-Type: application/json" \\')
    print('    -d \'{"messages":[{"role":"user","content":"Hello"}]}\'')
    print("\n  Ctrl-C stops every replica.\n", flush=True)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        teardown_replicas()


if __name__ == "__main__":
    main()
