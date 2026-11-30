"""Serve the Clay worker's asynchronous job contract on one Suanli node."""

import hmac
import json
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, Request

from rp_handler import handler

LOGGER = logging.getLogger(__name__)
MAX_REQUEST_BYTES = 10 * 1024 * 1024
MAX_ACTIVE_JOBS = 3
MAX_RESULTS = 8
RESULT_TTL = 600


class Jobs:
    def __init__(self, generate):
        self.generate = generate
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.lock = Lock()
        self.active = {}
        self.results = {}

    def submit(self, inputs):
        with self.lock:
            if len(self.active) >= MAX_ACTIVE_JOBS:
                raise HTTPException(429, "Clay's queue is full", headers={"Retry-After": "5"})
            job_id = str(uuid.uuid4())
            self.active[job_id] = "IN_QUEUE"
            self.executor.submit(self._generate, job_id, inputs)
        return {"id": job_id, "status": "IN_QUEUE"}

    def status(self, job_id):
        with self.lock:
            if job_id in self.active:
                return {"id": job_id, "status": self.active[job_id]}
            self._prune_results()
            if job_id not in self.results:
                raise HTTPException(404, "Job not found or expired")
            return self.results[job_id][1]

    def _prune_results(self):
        cutoff = time.monotonic() - RESULT_TTL
        while self.results:
            oldest = next(iter(self.results))
            if self.results[oldest][0] > cutoff and len(self.results) <= MAX_RESULTS:
                break
            del self.results[oldest]

    def _generate(self, job_id, inputs):
        with self.lock:
            self.active[job_id] = "IN_PROGRESS"
        try:
            output = self.generate({"id": job_id, "input": inputs})
            if "error" in output:
                result = {"status": "FAILED", "error": output["error"]}
            else:
                result = {"status": "COMPLETED", "output": output}
        except Exception:
            LOGGER.exception("Clay inference failed for job %s", job_id)
            result = {"status": "FAILED", "error": "Clay inference failed. See worker logs."}
        with self.lock:
            del self.active[job_id]
            self.results[job_id] = time.monotonic(), {"id": job_id, **result}
            self._prune_results()


def create_app(generate=handler):
    @asynccontextmanager
    async def lifespan(app):
        token = os.environ.get("CLAY_API_TOKEN")
        if not token:
            raise RuntimeError("CLAY_API_TOKEN is required")
        app.state.authorization = f"Bearer {token}".encode()
        app.state.jobs = Jobs(generate)
        try:
            yield
        finally:
            app.state.jobs.executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def authenticate(request):
        supplied = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(supplied, app.state.authorization):
            raise HTTPException(401, "Unauthorized", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/run")
    async def run(request: Request):
        authenticate(request)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                raise HTTPException(413, "Request exceeds 10 MiB")
            body.extend(chunk)
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(400, "Expected a JSON request") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("input"), dict):
            raise HTTPException(400, "Expected an input object")
        return app.state.jobs.submit(payload["input"])

    @app.get("/status/{job_id}")
    def status(job_id: uuid.UUID, request: Request):
        authenticate(request)
        return app.state.jobs.status(str(job_id))

    return app


app = create_app()
