from __future__ import annotations

import asyncio
import csv
import io
import json
import mimetypes
import os
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

import qrcode
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .coordinator import Coordinator
from .datasets import get_dataset_items, list_datasets
from .lan_models import (
    delete_local_model,
    list_local_models,
    mirror_hf_model,
    resolve_model_dir,
    sanitize_slug,
    save_uploaded_model_file,
)
from .models import (
    AppendItemsRequest,
    BenchmarkRunRequest,
    CreateClusterRequest,
    CreateJobRequest,
    JobMode,
    MirrorModelRequest,
    ModelSpec,
    WorkItemInput,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
WORKER_DIST_DIR = BASE_DIR.parent / "worker" / "dist"
FRONTEND_DIST_DIR = BASE_DIR.parent / "frontend" / "dist"


def _create_coordinator() -> Coordinator:
    port = int(os.environ.get("AUZOLAN_PORT", "8000"))
    scheme = os.environ.get("AUZOLAN_SCHEME", "http")
    return Coordinator(scheme=scheme, port=port)


coordinator = _create_coordinator()

_PIN_WINDOW_S = 60.0
_PIN_MAX_FAILURES = 10
_pin_failures: dict[str, deque[float]] = defaultdict(deque)


def _protect_reads_enabled() -> bool:
    return os.environ.get("AUZOLAN_PROTECT_READS", "").lower() in ("1", "true", "yes")


def _check_pin_or_raise(supplied: str, client_host: str) -> None:
    expected = coordinator.organizer_pin
    if not expected:
        return
    now = time.monotonic()
    bucket = _pin_failures[client_host]
    while bucket and (now - bucket[0]) > _PIN_WINDOW_S:
        bucket.popleft()
    if len(bucket) >= _PIN_MAX_FAILURES:
        raise HTTPException(status_code=429, detail="Too many failed PIN attempts; wait 60s")
    if not secrets.compare_digest(supplied, expected):
        bucket.append(now)
        raise HTTPException(status_code=401, detail="Invalid or missing organizer PIN")
    bucket.clear()


def require_organizer_pin(
    request: Request,
    x_auzolan_pin: str | None = Header(default=None),
    pin: str | None = Query(default=None),
) -> None:
    client_host = request.client.host if request.client else "unknown"
    _check_pin_or_raise(x_auzolan_pin or pin or "", client_host)


def require_read_pin_if_enabled(
    request: Request,
    x_auzolan_pin: str | None = Header(default=None),
    pin: str | None = Query(default=None),
) -> None:
    if not _protect_reads_enabled():
        return
    client_host = request.client.host if request.client else "unknown"
    _check_pin_or_raise(x_auzolan_pin or pin or "", client_host)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    reaper_task = asyncio.create_task(coordinator.reaper_loop(interval_s=1.0))
    try:
        yield
    finally:
        reaper_task.cancel()
        try:
            await reaper_task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Auzolan Coordinator", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sync_origin(request: Request) -> None:
    scheme = request.url.scheme or "http"
    host = request.headers.get("host")
    coordinator.update_network_origin(scheme=scheme, host_header=host)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "version": app.version,
        "cluster_id": coordinator.cluster.cluster_id,
        "lan_ip": coordinator.lan_ip,
        "auth_required": bool(coordinator.organizer_pin),
        "protect_reads": _protect_reads_enabled(),
        "worker_auth_required": bool(coordinator.worker_token),
    }


@app.get("/api/auth/verify", dependencies=[Depends(require_organizer_pin)])
async def verify_auth() -> dict[str, Any]:
    return {"ok": True}


# --- Cluster & QR ---


@app.get("/api/cluster", dependencies=[Depends(require_read_pin_if_enabled)])
async def get_cluster(request: Request) -> dict[str, Any]:
    _sync_origin(request)
    return coordinator.get_snapshot()


@app.post("/api/cluster", dependencies=[Depends(require_organizer_pin)])
async def create_cluster(req: CreateClusterRequest, request: Request) -> dict[str, Any]:
    _sync_origin(request)
    await coordinator.create_cluster(req)
    _sync_origin(request)
    return coordinator.get_snapshot()


@app.get("/api/cluster/qr")
async def get_cluster_qr(request: Request) -> Response:
    _sync_origin(request)
    img = qrcode.make(coordinator.cluster.join_url)
    buf = io.BytesIO()
    img.save(buf, kind="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


# --- Model Configuration & LAN Model Host ---


@app.get("/api/models")
async def get_models() -> dict[str, Any]:
    return {"local_models": list_local_models()}


@app.post("/api/cluster/model", dependencies=[Depends(require_organizer_pin)])
async def set_cluster_model(spec: ModelSpec) -> dict[str, Any]:
    if spec.source == "lan":
        slug = sanitize_slug(spec.model_id)
        model_dir = resolve_model_dir(slug)
        if not model_dir.exists() and "/" in spec.model_id:
            alt_slug = sanitize_slug(spec.model_id.replace("/", "--"))
            alt_dir = resolve_model_dir(alt_slug)
            if alt_dir.exists():
                slug, model_dir = alt_slug, alt_dir
        if not model_dir.exists():
            raise HTTPException(status_code=404, detail=f"Local model '{slug}' not found in backend/models/")
        spec.model_id = slug
        spec.lan_path = f"/models/{slug}/"
    await coordinator.set_model(spec)
    return coordinator.get_snapshot()


@app.post("/api/models/mirror", dependencies=[Depends(require_organizer_pin)])
async def mirror_model(req: MirrorModelRequest) -> dict[str, Any]:
    async def on_progress(idx: int, total: int, rel_path: str, downloaded_bytes: int) -> None:
        await coordinator.broadcast_dashboard(
            "model_mirror_progress",
            {
                "model_id": req.model_id,
                "file_index": idx,
                "total_files": total,
                "file": rel_path,
                "downloaded_bytes": downloaded_bytes,
            },
        )

    try:
        result = await mirror_hf_model(
            model_id=req.model_id,
            slug=req.slug,
            revision=req.revision,
            dtype=req.dtype,
            progress_cb=on_progress,
        )
        return {"ok": True, **result}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/upload", dependencies=[Depends(require_organizer_pin)])
async def upload_model_files(
    slug: str = Form(...),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    saved: list[str] = []
    for f in files:
        content = await f.read()
        rel = f.filename or "file.bin"
        dest = save_uploaded_model_file(slug, rel, content)
        saved.append(dest.name)
    return {"ok": True, "slug": sanitize_slug(slug), "lan_path": f"/models/{sanitize_slug(slug)}/", "files": saved}


@app.delete("/api/models/{slug}", dependencies=[Depends(require_organizer_pin)])
async def delete_model(slug: str, force: bool = Query(default=False)) -> dict[str, Any]:
    clean_slug = sanitize_slug(slug)
    active = coordinator.cluster.model
    if not force and active and active.source == "lan" and sanitize_slug(active.model_id) == clean_slug:
        raise HTTPException(
            status_code=409,
            detail=f"Model '{clean_slug}' is currently active on the cluster; pass ?force=true to delete anyway",
        )
    try:
        deleted = delete_local_model(clean_slug)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True, "deleted": deleted}


@app.get("/models/{slug}/{file_path:path}")
async def serve_lan_model_file(slug: str, file_path: str) -> FileResponse:
    try:
        model_dir = resolve_model_dir(slug)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    target = (model_dir / file_path).resolve()
    if not target.is_relative_to(model_dir.resolve()) or not target.is_file():
        raise HTTPException(status_code=404, detail="Model file not found")
    return FileResponse(
        path=target,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Cache-Control": "public, max-age=86400",
        },
    )


# --- Built-in Datasets ---


@app.get("/api/datasets")
async def api_list_datasets() -> dict[str, Any]:
    return {"datasets": list_datasets()}


@app.get("/api/datasets/{dataset_id}")
async def api_get_dataset(dataset_id: str) -> dict[str, Any]:
    try:
        items = get_dataset_items(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"dataset_id": dataset_id, "items": [it.model_dump() for it in items]}


# --- Jobs: Batch, Streaming & Export ---


def _parse_uploaded_items(raw_bytes: bytes, filename: str) -> list[WorkItemInput]:
    text = raw_bytes.decode("utf-8-sig")
    lower = filename.lower()
    items: list[WorkItemInput] = []

    if lower.endswith(".json"):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("JSON file must be an array of {text, label?, id?}")
        for row in data:
            items.append(WorkItemInput(**row))
        return items

    if lower.endswith(".jsonl") or lower.endswith(".ndjson"):
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            items.append(WorkItemInput(**json.loads(line)))
        return items

    if lower.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            item_text = (row.get("text") or row.get("input") or row.get("prompt") or "").strip()
            if not item_text:
                continue
            items.append(
                WorkItemInput(
                    id=(row.get("id") or "").strip() or None,
                    text=item_text,
                    label=(row.get("label") or row.get("target") or None),
                )
            )
        return items

    for line in text.splitlines():
        line = line.strip()
        if line:
            items.append(WorkItemInput(text=line))
    return items


@app.post("/api/jobs", dependencies=[Depends(require_organizer_pin)])
async def create_job(req: CreateJobRequest) -> dict[str, Any]:
    return await coordinator.create_job(req)


@app.post("/api/jobs/upload", dependencies=[Depends(require_organizer_pin)])
async def create_job_from_upload(
    file: UploadFile = File(...),
    name: str = Form("Uploaded Batch Job"),
    mode: JobMode = Form(JobMode.BATCH),
    min_chunk_size: int = Form(2),
    max_chunk_size: int = Form(32),
    cloud_cost_per_1k_items_usd: float = Form(0.25, ge=0.0),
) -> dict[str, Any]:
    raw = await file.read()
    try:
        items = _parse_uploaded_items(raw, file.filename or "items.txt")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed parsing upload: {exc}") from exc
    return await coordinator.create_job(
        CreateJobRequest(
            name=name,
            mode=mode,
            items=items,
            min_chunk_size=min_chunk_size,
            max_chunk_size=max_chunk_size,
            cloud_cost_per_1k_items_usd=cloud_cost_per_1k_items_usd,
        )
    )


@app.post("/api/jobs/{job_id}/items", dependencies=[Depends(require_organizer_pin)])
async def append_job_items(job_id: str, req: AppendItemsRequest) -> dict[str, Any]:
    try:
        return await coordinator.append_job_items(job_id, req.items)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/close", dependencies=[Depends(require_organizer_pin)])
async def close_job_stream(job_id: str) -> dict[str, Any]:
    try:
        return await coordinator.close_job_stream(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(require_organizer_pin)])
async def cancel_job(job_id: str) -> dict[str, Any]:
    try:
        return await coordinator.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/jobs", dependencies=[Depends(require_read_pin_if_enabled)])
async def list_jobs() -> dict[str, Any]:
    return {"jobs": coordinator.get_snapshot()["jobs"]}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_read_pin_if_enabled)])
async def get_job(job_id: str) -> dict[str, Any]:
    job = coordinator.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return coordinator._serialize_job(job)


@app.get("/api/jobs/{job_id}/chunks", dependencies=[Depends(require_read_pin_if_enabled)])
async def get_job_chunks(job_id: str) -> dict[str, Any]:
    try:
        chunks = coordinator.get_job_chunks(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"job_id": job_id, "chunks": chunks}


@app.get("/api/jobs/{job_id}/results", dependencies=[Depends(require_read_pin_if_enabled)])
async def get_job_results(
    job_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int | None = Query(default=None, ge=1, le=5000),
) -> dict[str, Any]:
    if job_id not in coordinator.jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    items_map = coordinator.job_items.get(job_id, {})
    all_results = list(coordinator.job_results[job_id].values())
    total_results = len(all_results)
    sliced = all_results[offset : offset + limit] if limit is not None else all_results[offset:]
    results = []
    for r in sliced:
        d = r.model_dump(mode="json")
        src = items_map.get(r.item_id)
        d["text"] = src.text if src else ""
        results.append(d)
    return {
        "job": coordinator._serialize_job(coordinator.jobs[job_id]),
        "total_results": total_results,
        "offset": offset,
        "limit": limit,
        "results": results,
    }


@app.get("/api/jobs/{job_id}/export", dependencies=[Depends(require_read_pin_if_enabled)])
async def export_job_results(
    job_id: str,
    format: str = Query(default="csv", pattern="^(csv|json)$"),
) -> Response:
    if job_id not in coordinator.jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job_meta = coordinator._serialize_job(coordinator.jobs[job_id])
    items_map = coordinator.job_items.get(job_id, {})
    rows = []
    for r in coordinator.job_results[job_id].values():
        src = items_map.get(r.item_id)
        rows.append(
            {
                "item_id": r.item_id,
                "text": src.text if src else "",
                "predicted_label": r.predicted_label,
                "ground_truth": r.ground_truth if r.ground_truth is not None else "",
                "is_correct": r.is_correct if r.is_correct is not None else "",
                "confidence": r.confidence if r.confidence is not None else "",
                "latency_ms": r.latency_ms if r.latency_ms is not None else "",
                "worker_id": r.worker_id,
                "chunk_id": r.chunk_id,
                "attempt_id": r.attempt_id,
            }
        )

    if format == "json":
        payload = json.dumps({"job": job_meta, "results": rows}, indent=2)
        return Response(
            content=payload,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{job_id}_results.json"'},
        )

    buf = io.StringIO()
    fieldnames = [
        "item_id",
        "text",
        "predicted_label",
        "ground_truth",
        "is_correct",
        "confidence",
        "latency_ms",
        "worker_id",
        "chunk_id",
        "attempt_id",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{job_id}_results.csv"'},
    )


# --- Benchmark Runner ---


@app.post("/api/benchmarks/run", dependencies=[Depends(require_organizer_pin)])
async def run_benchmark(
    req: BenchmarkRunRequest,
    wait: bool = Query(default=False),
) -> dict[str, Any]:
    if wait:
        try:
            report = await coordinator.run_benchmark(
                name=req.name,
                items=req.items,
                min_chunk_size=req.min_chunk_size,
                max_chunk_size=req.max_chunk_size,
            )
            return report.model_dump(mode="json")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    ready_count = sum(
        1 for w in coordinator.workers.values() if w.status.value in ("ready", "inferring")
    )
    if ready_count < 1:
        raise HTTPException(status_code=400, detail="At least 1 ready worker with a loaded model is required")

    coordinator.start_background_benchmark(
        name=req.name,
        items=req.items,
        min_chunk_size=req.min_chunk_size,
        max_chunk_size=req.max_chunk_size,
    )
    return {"ok": True, "started": True, "note": "Watch /ws/dashboard or GET /api/benchmarks for progress"}


@app.get("/api/benchmarks", dependencies=[Depends(require_read_pin_if_enabled)])
async def list_benchmarks() -> dict[str, Any]:
    return {"benchmarks": [b.model_dump(mode="json") for b in reversed(list(coordinator.benchmarks.values()))]}


@app.get("/api/metrics/history", dependencies=[Depends(require_read_pin_if_enabled)])
async def get_metrics_history(limit: int = Query(default=120, ge=1, le=300)) -> dict[str, Any]:
    return {"samples": coordinator.get_telemetry_history(limit=limit)}


# --- WebSockets: Worker, Dashboard, Streaming Ingest ---


@app.websocket("/ws/worker")
async def ws_worker(websocket: WebSocket, token: str | None = Query(default=None)) -> None:
    expected_token = coordinator.worker_token
    if expected_token and token is not None and not secrets.compare_digest(token, expected_token):
        await websocket.close(code=1008, reason="Invalid worker token")
        return
    await websocket.accept()
    worker_id: str | None = None
    try:
        while True:
            msg = await websocket.receive_json()
            msg_type = msg.get("type")

            if msg_type == "register":
                if expected_token:
                    supplied_token = token or str(msg.get("token") or "")
                    if not secrets.compare_digest(supplied_token, expected_token):
                        await websocket.close(code=1008, reason="Invalid or missing worker token")
                        return
                info = await coordinator.register_worker(websocket, msg)
                worker_id = info.worker_id
                continue

            if not worker_id:
                await websocket.send_json({"type": "error", "error": "Must register first"})
                continue

            if msg_type == "model_progress":
                await coordinator.handle_model_progress(worker_id, msg)
            elif msg_type == "worker_visibility":
                await coordinator.handle_visibility(worker_id, msg)
            elif msg_type == "request_work":
                await coordinator.assign_next_chunk(worker_id)
            elif msg_type == "heartbeat":
                await coordinator.handle_heartbeat(worker_id, msg)
            elif msg_type == "chunk_result":
                await coordinator.handle_chunk_result(worker_id, msg)
            elif msg_type == "chunk_error":
                await coordinator.handle_chunk_error(worker_id, msg)
    except WebSocketDisconnect:
        if worker_id:
            await coordinator.handle_disconnect(worker_id)
    except Exception:
        if worker_id:
            await coordinator.handle_disconnect(worker_id)


@app.websocket("/ws/dashboard")
async def ws_dashboard(websocket: WebSocket, pin: str | None = Query(default=None)) -> None:
    if _protect_reads_enabled():
        expected = coordinator.organizer_pin
        if expected and not secrets.compare_digest(pin or "", expected):
            await websocket.close(code=1008, reason="Invalid or missing organizer PIN")
            return
    await websocket.accept()
    coordinator.dashboard_sockets.add(websocket)
    try:
        await websocket.send_json({"type": "snapshot", "snapshot": coordinator.get_snapshot()})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        coordinator.dashboard_sockets.discard(websocket)
    except Exception:
        coordinator.dashboard_sockets.discard(websocket)


@app.websocket("/ws/ingest/{job_id}")
async def ws_ingest(websocket: WebSocket, job_id: str, pin: str | None = Query(default=None)) -> None:
    expected = coordinator.organizer_pin
    if expected and not secrets.compare_digest(pin or "", expected):
        await websocket.close(code=1008, reason="Invalid or missing organizer PIN")
        return
    if job_id not in coordinator.jobs:
        await websocket.close(code=1008, reason="Job not found")
        return
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_json()
            if msg.get("type") == "close":
                try:
                    job_data = await coordinator.close_job_stream(job_id)
                except (ValueError, KeyError) as exc:
                    await websocket.send_json({"type": "error", "error": str(exc)})
                    continue
                await websocket.send_json({"type": "closed", "job": job_data})
                break

            raw_items = msg.get("items")
            if raw_items is None and "text" in msg:
                raw_items = [msg]
            try:
                items = [WorkItemInput(**it) for it in (raw_items or [])]
                if items:
                    job_data = await coordinator.append_job_items(job_id, items)
                    await websocket.send_json({"type": "ack", "added": len(items), "job": job_data})
            except (ValidationError, ValueError, KeyError, TypeError) as exc:
                await websocket.send_json({"type": "error", "error": str(exc)})
    except WebSocketDisconnect:
        pass


# --- Organizer Console & Built Worker UI ---


@app.get("/", response_class=HTMLResponse)
async def organizer_console() -> HTMLResponse:
    html_path = STATIC_DIR / "organizer.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Auzolan Coordinator</h1><p>Organizer UI not found.</p>")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


if WORKER_DIST_DIR.exists():
    app.mount("/worker", StaticFiles(directory=str(WORKER_DIST_DIR), html=True), name="worker")
else:
    @app.get("/worker", response_class=HTMLResponse)
    async def worker_placeholder() -> HTMLResponse:
        return HTMLResponse(
            "<h1>Worker UI not built yet</h1><p>Run <code>npm run build</code> in <code>worker/</code>.</p>",
            status_code=503,
        )


if FRONTEND_DIST_DIR.exists():
    frontend_assets = FRONTEND_DIST_DIR / "assets"
    if frontend_assets.exists():
        app.mount("/app/assets", StaticFiles(directory=str(frontend_assets)), name="frontend-assets")

    @app.get("/app", response_class=HTMLResponse)
    @app.get("/app/{full_path:path}", response_class=Response)
    async def serve_frontend_spa(full_path: str = "") -> Response:
        if full_path:
            candidate = (FRONTEND_DIST_DIR / full_path).resolve()
            if candidate.is_relative_to(FRONTEND_DIST_DIR.resolve()) and candidate.is_file():
                return FileResponse(candidate)
        index_file = FRONTEND_DIST_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Frontend bundle index.html missing")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))
