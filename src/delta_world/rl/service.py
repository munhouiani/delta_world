"""The episode service: Delta-World episodes over HTTP for NeMo RL training.

NeMo RL's image cannot host the simulator: Java, pyspark and the renderer clash with its
pinned environment. So the episodes run here, in their own CPU container next to the
simulator, and a thin Ray environment in the trainer (`ray_env.py`) calls this service.

    DW_SERVICE_TOKEN=... uv run uvicorn delta_world.rl.service:app --port 8000

Endpoints (JSON):
- `POST /datum {family, seed}` returns `{prompt, prompt_ids, metadata}`;
- `POST /step {completion_ids, metadata}` returns `{observation, observation_ids, metadata,
  reward, terminated}`;
- `GET /health` returns `{ok, episodes}` and needs no token.

Every other request must carry `Authorization: Bearer $DW_SERVICE_TOKEN`. This service runs
agent-written SQL and Python, so an open endpoint would be remote code execution. The token
lives only in a Modal secret.

Steps run in a thread pool, so episodes proceed concurrently; each has its own Spark Connect
session and Python kernel (simulator/local.py). `/metrics` gives episodes started and finished, and the step latency p50 and p99.
"""

import asyncio
import contextlib
import hmac
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from delta_world.config import load


@cache
def environment():
    import renderers

    from delta_world.rl.env import DeltaWorldEnv
    from delta_world.simulator.local import LocalBackend
    from delta_world.simulator.tools import tool_specs

    model = load().model
    tokenizer = renderers.base.load_tokenizer(model.base)
    config = renderers.configs.CustomRendererConfig(import_path=model.renderer, enable_thinking=False)
    renderer = renderers.create_renderer(tokenizer, config)
    # One or more simulators, comma-separated: episodes spread across them (env.py).
    urls = os.environ.get("DW_SPARK_URL", load().simulator.url).split(",")
    return DeltaWorldEnv([LocalBackend(url) for url in urls], renderer, tokenizer, tool_specs())


# Wall-clock budget per step. A step past it ends its episode with reward 0 instead of holding the
# trainer's whole batch, which a single hung step once did for 900 s. Steps run on this pool, whose futures can be abandoned (Starlette's
# run_in_threadpool cannot be cancelled while its thread runs); an abandoned step's thread
# finishes or hangs on its own.
STEP_BUDGET_S = load().episode_service.step_budget_s
_STEPS = ThreadPoolExecutor(max_workers=load().episode_service.max_concurrent_requests, thread_name_prefix="step")


class _Metrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.started = self.finished = self.over_budget = 0
        self.latencies: list[float] = []

    def record(self, seconds: float, started: bool, finished: bool) -> None:
        with self.lock:
            self.started += started
            self.finished += finished
            self.latencies = (self.latencies + [seconds])[-5000:]

    def snapshot(self) -> dict:
        with self.lock:
            lat = sorted(self.latencies)
            pick = (lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 3)) if lat else (lambda q: None)
            return {"episodes_started": self.started, "episodes_finished": self.finished, "steps": len(lat),
                    "steps_over_budget": self.over_budget,
                    "step_p50_s": pick(0.5), "step_p99_s": pick(0.99),
                    "step_mean_s": round(statistics.fmean(lat), 3) if lat else None}


METRICS = _Metrics()


def _authorized(request: Request) -> bool:
    token = os.environ.get("DW_SERVICE_TOKEN", "")
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    return bool(token) and hmac.compare_digest(given, token)


def _guard(handler):
    async def guarded(request: Request) -> JSONResponse:
        if not _authorized(request):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        try:
            return await handler(request)
        except Exception as e:  # noqa: BLE001 - the trainer gets the error, the service stays up
            return JSONResponse({"error": f"{type(e).__name__}: {e}"[:2000]}, status_code=500)

    return guarded


async def datum(request: Request) -> JSONResponse:
    body = await request.json()
    prompt, ids, metadata = await run_in_threadpool(lambda: environment().datum(body["family"], int(body["seed"])))
    return JSONResponse({"prompt": prompt, "prompt_ids": ids, "metadata": metadata})


async def step(request: Request) -> JSONResponse:
    body = await request.json()
    start = time.monotonic()
    first = body["metadata"].get("episode_id") is None
    work = asyncio.get_running_loop().run_in_executor(
        _STEPS, lambda: environment().step(list(body["completion_ids"]), body["metadata"]))
    try:
        result = await asyncio.wait_for(work, timeout=STEP_BUDGET_S)
    except TimeoutError:
        METRICS.record(time.monotonic() - start, first, True)
        with METRICS.lock:
            METRICS.over_budget += 1
        metadata = {**body["metadata"], "verified": False, "env_error": f"step exceeded {STEP_BUDGET_S:g} s"}
        return JSONResponse({"observation": "", "observation_ids": [], "metadata": metadata, "reward": 0.0,
                             "terminated": True})
    METRICS.record(time.monotonic() - start, first, result.terminated)
    return JSONResponse({"observation": result.observation, "observation_ids": result.observation_ids,
                         "metadata": result.metadata, "reward": result.reward, "terminated": result.terminated})


async def health(request: Request) -> JSONResponse:
    built = environment.cache_info().currsize > 0
    return JSONResponse({"ok": True, "episodes": len(environment().episodes) if built else 0})


@contextlib.asynccontextmanager
async def lifespan(app: Starlette):
    # Built off the event loop: the tool schemas come from an MCP server via asyncio.run.
    await run_in_threadpool(environment)
    yield


async def metrics(request: Request) -> JSONResponse:
    return JSONResponse(METRICS.snapshot())


app = Starlette(lifespan=lifespan, routes=[
    Route("/health", health, methods=["GET"]),
    Route("/metrics", _guard(metrics), methods=["GET"]),
    Route("/datum", _guard(datum), methods=["POST"]),
    Route("/step", _guard(step), methods=["POST"]),
])
