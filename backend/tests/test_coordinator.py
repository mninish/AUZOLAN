from __future__ import annotations

import shutil
import threading
import time
from datetime import timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.coordinator import Coordinator
from app.lan_models import MODELS_DIR, _select_repo_files
from app.main import app, coordinator
from app.models import CreateJobRequest, JobMode, WorkItemInput, utc_now

AUTH_HEADERS = {"X-Auzolan-Pin": coordinator.organizer_pin} if coordinator.organizer_pin else {}


def _reset_cluster_sync(
    client: TestClient,
    timeout_s: float = 20.0,
    speculative_after_s: float = 3.0,
) -> None:
    res = client.post(
        "/api/cluster",
        headers=AUTH_HEADERS,
        json={
            "name": "Test Swarm",
            "heartbeat_interval_ms": 500,
            "heartbeat_timeout_s": timeout_s,
            "target_chunk_duration_s": 5.0,
            "speculative_after_s": speculative_after_s,
        },
    )
    assert res.status_code == 200


def test_organizer_pin_blocks_unauthorized_mutations() -> None:
    with TestClient(app) as client:
        if not coordinator.organizer_pin:
            return
        unauth = client.post("/api/cluster", json={"name": "Hijack"})
        assert unauth.status_code == 401
        bad = client.post("/api/cluster", headers={"X-Auzolan-Pin": "000000"}, json={"name": "Hijack"})
        assert bad.status_code == 401
        ok = client.get("/api/auth/verify", headers=AUTH_HEADERS)
        assert ok.status_code == 200


def test_cluster_model_then_batch_and_export() -> None:
    with TestClient(app) as client:
        _reset_cluster_sync(client)

        with client.websocket_connect("/ws/worker") as ws1, client.websocket_connect("/ws/worker") as ws2:
            ws1.send_json({
                "type": "register",
                "workerId": "wrk_alpha",
                "capabilities": {"backend": "webgpu", "deviceLabel": "Laptop"},
            })
            assert ws1.receive_json()["type"] == "registered"

            ws2.send_json({
                "type": "register",
                "workerId": "wrk_beta",
                "capabilities": {"backend": "wasm", "deviceLabel": "Phone"},
            })
            assert ws2.receive_json()["type"] == "registered"

            res = client.post(
                "/api/cluster/model",
                headers=AUTH_HEADERS,
                json={
                    "model_id": "Xenova/distilbert-base-uncased-finetuned-sst-2-english",
                    "source": "hf",
                    "task": "text-classification",
                    "dtype": "q8",
                },
            )
            assert res.status_code == 200

            assert ws1.receive_json()["type"] == "load_model"
            assert ws2.receive_json()["type"] == "load_model"

            ws1.send_json({"type": "model_progress", "modelId": "Xenova/distilbert-base-uncased-finetuned-sst-2-english", "status": "ready", "pct": 100})
            assert ws1.receive_json()["type"] == "no_work"
            ws2.send_json({"type": "model_progress", "modelId": "Xenova/distilbert-base-uncased-finetuned-sst-2-english", "status": "ready", "pct": 100})
            assert ws2.receive_json()["type"] == "no_work"

            job_res = client.post(
                "/api/jobs",
                headers=AUTH_HEADERS,
                json={
                    "name": "Batch Sentiment",
                    "mode": "batch",
                    "min_chunk_size": 2,
                    "max_chunk_size": 4,
                    "items": [
                        {"id": "i1", "text": "great product", "label": "POSITIVE"},
                        {"id": "i2", "text": "broken screen", "label": "NEGATIVE"},
                        {"id": "i3", "text": "love it", "label": "POSITIVE"},
                        {"id": "i4", "text": "terrible lag", "label": "NEGATIVE"},
                    ],
                },
            )
            assert job_res.status_code == 200
            job_id = job_res.json()["job_id"]

            for ws in (ws1, ws2):
                msg = ws.receive_json()
                if msg["type"] == "assign_chunk":
                    preds = [
                        {
                            "itemId": it["id"],
                            "label": "POSITIVE" if "great" in it["text"] or "love" in it["text"] else "NEGATIVE",
                            "confidence": 0.99,
                            "latencyMs": 12.0,
                        }
                        for it in msg["items"]
                    ]
                    ws.send_json({
                        "type": "chunk_result",
                        "jobId": msg["jobId"],
                        "chunkId": msg["chunkId"],
                        "attemptId": msg["attemptId"],
                        "predictions": preds,
                        "durationMs": 40.0,
                    })
                    ack = ws.receive_json()
                    assert ack["type"] == "ack_result"
                    assert ack["accepted"] is True

            final_job = client.get(f"/api/jobs/{job_id}").json()
            assert final_job["status"] == "completed"
            assert final_job["completed_items"] == 4
            assert final_job["accuracy"] == 1.0

            csv_res = client.get(f"/api/jobs/{job_id}/export?format=csv")
            assert csv_res.status_code == 200
            assert "item_id,text,predicted_label" in csv_res.text

            json_res = client.get(f"/api/jobs/{job_id}/export?format=json")
            assert json_res.status_code == 200
            assert len(json_res.json()["results"]) == 4


def test_builtin_datasets_available() -> None:
    with TestClient(app) as client:
        ds_list = client.get("/api/datasets").json()["datasets"]
        ids = {d["id"] for d in ds_list}
        assert {"sentiment-120", "support-tickets-120"}.issubset(ids)
        ds = client.get("/api/datasets/sentiment-120").json()
        assert len(ds["items"]) == 120


def test_duplicate_item_ids_in_batch_are_deduplicated() -> None:
    with TestClient(app) as client:
        _reset_cluster_sync(client)
        res = client.post(
            "/api/jobs",
            headers=AUTH_HEADERS,
            json={
                "name": "Dup IDs",
                "mode": "batch",
                "items": [
                    {"id": "dup", "text": "first item"},
                    {"id": "dup", "text": "second item"},
                ],
            },
        )
        assert res.status_code == 200
        job_id = res.json()["job_id"]
        assert len(coordinator.job_items[job_id]) == 2
        assert len(coordinator.job_pending_queues[job_id]) == 2


def test_streaming_job_append_and_close() -> None:
    with TestClient(app) as client:
        _reset_cluster_sync(client)
        client.post(
            "/api/cluster/model",
            headers=AUTH_HEADERS,
            json={"model_id": "test-model", "source": "hf", "task": "text-classification"},
        )

        with client.websocket_connect("/ws/worker") as ws:
            ws.send_json({"type": "register", "workerId": "wrk_stream", "capabilities": {"backend": "wasm"}})
            assert ws.receive_json()["type"] == "registered"
            assert ws.receive_json()["type"] == "load_model"
            ws.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})
            assert ws.receive_json()["type"] == "no_work"

            job = client.post(
                "/api/jobs",
                headers=AUTH_HEADERS,
                json={"name": "Live Stream", "mode": "stream", "items": [{"id": "s1", "text": "hello", "label": "POS"}]},
            ).json()
            job_id = job["job_id"]
            assert job["status"] == "streaming"

            msg1 = ws.receive_json()
            assert msg1["type"] == "assign_chunk"
            ws.send_json({
                "type": "chunk_result",
                "jobId": job_id,
                "chunkId": msg1["chunkId"],
                "attemptId": msg1["attemptId"],
                "predictions": [{"itemId": "s1", "label": "POS"}],
                "durationMs": 15.0,
            })
            assert ws.receive_json()["accepted"] is True
            assert ws.receive_json()["type"] == "no_work"

            mid = client.get(f"/api/jobs/{job_id}").json()
            assert mid["status"] == "streaming"
            assert mid["completed_items"] == 1

            client.post(
                f"/api/jobs/{job_id}/items",
                headers=AUTH_HEADERS,
                json={"items": [{"id": "s2", "text": "world", "label": "POS"}]},
            )
            msg2 = ws.receive_json()
            assert msg2["type"] == "assign_chunk"
            assert msg2["items"][0]["id"] == "s2"
            ws.send_json({
                "type": "chunk_result",
                "jobId": job_id,
                "chunkId": msg2["chunkId"],
                "attemptId": msg2["attemptId"],
                "predictions": [{"itemId": "s2", "label": "POS"}],
                "durationMs": 15.0,
            })
            assert ws.receive_json()["accepted"] is True
            assert ws.receive_json()["type"] == "no_work"

            closed = client.post(f"/api/jobs/{job_id}/close", headers=AUTH_HEADERS).json()
            assert closed["status"] == "completed"
            assert closed["completed_items"] == 2


def test_timeout_requeue_stale_attempt_and_reconnect_identity() -> None:
    with TestClient(app) as client:
        _reset_cluster_sync(client, timeout_s=3.0)
        client.post(
            "/api/cluster/model",
            headers=AUTH_HEADERS,
            json={"model_id": "test-model", "source": "hf", "task": "text-classification"},
        )

        with client.websocket_connect("/ws/worker") as ws1, client.websocket_connect("/ws/worker") as ws2:
            ws1.send_json({"type": "register", "workerId": "wrk_flaky", "capabilities": {"backend": "wasm"}})
            ws1.receive_json()
            ws1.receive_json()
            ws1.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})
            ws1.receive_json()

            ws2.send_json({"type": "register", "workerId": "wrk_steady", "capabilities": {"backend": "webgpu"}})
            ws2.receive_json()
            ws2.receive_json()
            ws2.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})
            ws2.receive_json()

            job = client.post(
                "/api/jobs",
                headers=AUTH_HEADERS,
                json={"name": "Fault Recovery", "mode": "batch", "items": [{"id": "x1", "text": "retry me", "label": "OK"}]},
            ).json()
            job_id = job["job_id"]

            assign1 = ws1.receive_json()
            assert assign1["type"] == "assign_chunk"
            assert ws2.receive_json()["type"] == "no_work"
            stale_attempt = assign1["attemptId"]

            coordinator.attempts[stale_attempt].last_heartbeat_at = utc_now() - timedelta(seconds=10)
            time.sleep(1.25)

            assign2 = ws2.receive_json()
            assert assign2["type"] == "assign_chunk"
            assert assign2["chunkId"] == assign1["chunkId"]
            assert assign2["attemptId"] != stale_attempt
            assert assign2["retryCount"] == 1

            ws2.send_json({
                "type": "chunk_result",
                "jobId": job_id,
                "chunkId": assign2["chunkId"],
                "attemptId": assign2["attemptId"],
                "predictions": [{"itemId": "x1", "label": "OK"}],
                "durationMs": 20.0,
            })
            assert ws2.receive_json()["accepted"] is True

            ws1.send_json({
                "type": "chunk_result",
                "jobId": job_id,
                "chunkId": assign1["chunkId"],
                "attemptId": stale_attempt,
                "predictions": [{"itemId": "x1", "label": "WRONG"}],
                "durationMs": 999.0,
            })
            stale_ack = ws1.receive_json()
            assert stale_ack["type"] == "ack_result"
            assert stale_ack["accepted"] is False
            assert stale_ack["reason"] == "already_completed"

            results = client.get(f"/api/jobs/{job_id}/results").json()
            assert results["job"]["requeued_chunks"] == 1
            assert results["job"]["accuracy"] == 1.0
            assert results["results"][0]["predicted_label"] == "OK"

        with client.websocket_connect("/ws/worker") as ws2_again:
            ws2_again.send_json({
                "type": "register",
                "workerId": "wrk_steady",
                "modelLoadedId": "test-model",
                "capabilities": {"backend": "webgpu"},
            })
            reg = ws2_again.receive_json()
            assert reg["workerId"] == "wrk_steady"
            snap = client.get("/api/cluster").json()
            steady = next(w for w in snap["workers"] if w["worker_id"] == "wrk_steady")
            assert steady["reconnect_count"] == 1
            assert steady["items_completed"] == 1


def test_worker_standby_on_visibility_change() -> None:
    with TestClient(app) as client:
        _reset_cluster_sync(client)
        client.post(
            "/api/cluster/model",
            headers=AUTH_HEADERS,
            json={"model_id": "test-model", "source": "hf", "task": "text-classification"},
        )
        with client.websocket_connect("/ws/worker") as ws:
            ws.send_json({"type": "register", "workerId": "wrk_phone", "capabilities": {"backend": "wasm"}})
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})
            ws.receive_json()

            # Switch tab away -> standby
            ws.send_json({"type": "worker_visibility", "state": "hidden"})
            time.sleep(0.05)
            snap = client.get("/api/cluster").json()
            phone = next(w for w in snap["workers"] if w["worker_id"] == "wrk_phone")
            assert phone["status"] == "standby"

            # Return to tab -> ready and immediately picks up pending job
            client.post(
                "/api/jobs",
                headers=AUTH_HEADERS,
                json={"name": "Wait for Return", "mode": "batch", "items": [{"id": "v1", "text": "hi"}]},
            )
            ws.send_json({"type": "worker_visibility", "state": "visible"})
            msg = ws.receive_json()
            assert msg["type"] == "assign_chunk"
            assert msg["items"][0]["id"] == "v1"


def test_speculative_backup_attempt_straggler() -> None:
    with TestClient(app) as client:
        _reset_cluster_sync(client, timeout_s=30.0, speculative_after_s=0.0)
        client.post(
            "/api/cluster/model",
            headers=AUTH_HEADERS,
            json={"model_id": "test-model", "source": "hf", "task": "text-classification"},
        )

        with client.websocket_connect("/ws/worker") as ws_slow, client.websocket_connect("/ws/worker") as ws_fast:
            ws_slow.send_json({"type": "register", "workerId": "wrk_slow", "capabilities": {"backend": "wasm"}})
            ws_slow.receive_json()
            ws_slow.receive_json()
            ws_slow.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})
            ws_slow.receive_json()

            job = client.post(
                "/api/jobs",
                headers=AUTH_HEADERS,
                json={"name": "Speculative Race", "mode": "batch", "items": [{"id": "sp1", "text": "race", "label": "FAST"}]},
            ).json()
            job_id = job["job_id"]

            primary = ws_slow.receive_json()
            assert primary["type"] == "assign_chunk"
            assert primary["isSpeculative"] is False

            # Fast worker joins late while slow worker is still running the tail chunk
            ws_fast.send_json({"type": "register", "workerId": "wrk_fast", "capabilities": {"backend": "webgpu"}})
            ws_fast.receive_json()
            ws_fast.receive_json()
            ws_fast.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})

            backup = ws_fast.receive_json()
            assert backup["type"] == "assign_chunk"
            assert backup["chunkId"] == primary["chunkId"]
            assert backup["isSpeculative"] is True

            # Fast worker finishes first
            ws_fast.send_json({
                "type": "chunk_result",
                "jobId": job_id,
                "chunkId": backup["chunkId"],
                "attemptId": backup["attemptId"],
                "predictions": [{"itemId": "sp1", "label": "FAST"}],
                "durationMs": 10.0,
            })
            assert ws_fast.receive_json()["accepted"] is True

            # Slow worker receives cancel_attempt
            cancel_msg = ws_slow.receive_json()
            assert cancel_msg["type"] == "cancel_attempt"
            assert cancel_msg["attemptId"] == primary["attemptId"]

            final_job = client.get(f"/api/jobs/{job_id}").json()
            assert final_job["status"] == "completed"
            assert final_job["accuracy"] == 1.0


def test_smart_mirror_dtype_selection_and_lan_serving() -> None:
    repo_tree = [
        {"type": "file", "path": "config.json"},
        {"type": "file", "path": "tokenizer.json"},
        {"type": "file", "path": "onnx/model.onnx"},
        {"type": "file", "path": "onnx/model_quantized.onnx"},
        {"type": "file", "path": "onnx/model_q4.onnx"},
    ]
    q8_files = [e["path"] for e in _select_repo_files(repo_tree, dtype="q8")]
    assert "onnx/model_quantized.onnx" in q8_files
    assert "onnx/model.onnx" not in q8_files
    assert "onnx/model_q4.onnx" not in q8_files

    try:
        with TestClient(app) as client:
            up = client.post(
                "/api/models/upload",
                headers=AUTH_HEADERS,
                data={"slug": "demo-tiny-model"},
                files=[("files", ("config.json", b'{"model_type":"bert"}', "application/json"))],
            )
            assert up.status_code == 200
            assert up.json()["lan_path"] == "/models/demo-tiny-model/"

            served = client.get("/models/demo-tiny-model/config.json")
            assert served.status_code == 200
            assert served.headers.get("access-control-allow-origin") == "*"
    finally:
        shutil.rmtree(MODELS_DIR / "demo-tiny-model", ignore_errors=True)


def test_sqlite_persistence_across_restart(tmp_path: Path) -> None:
    import asyncio

    db_file = tmp_path / "state.db"
    c1 = Coordinator(db_path=db_file, organizer_pin="123456")
    job = asyncio.run(
        c1.create_job(
            CreateJobRequest(
                name="Persisted Job",
                mode=JobMode.BATCH,
                items=[WorkItemInput(id="p1", text="persisted item", label="OK")],
            )
        )
    )
    c1.store.close()

    c2 = Coordinator(db_path=db_file, organizer_pin="123456")
    assert job["job_id"] in c2.jobs
    assert len(c2.job_pending_queues[job["job_id"]]) == 1
    c2.store.close()


def test_ws_ingest_and_benchmark_1_vs_n() -> None:
    with TestClient(app) as client:
        _reset_cluster_sync(client)
        client.post(
            "/api/cluster/model",
            headers=AUTH_HEADERS,
            json={"model_id": "test-model", "source": "hf", "task": "text-classification"},
        )

        stream_job = client.post(
            "/api/jobs",
            headers=AUTH_HEADERS,
            json={"name": "WS Stream", "mode": "stream", "items": []},
        ).json()
        sjid = stream_job["job_id"]
        pin_qs = f"?pin={coordinator.organizer_pin}" if coordinator.organizer_pin else ""
        with client.websocket_connect(f"/ws/ingest/{sjid}{pin_qs}") as ingest_ws:
            ingest_ws.send_json({"text": "live packet 1", "label": "OK"})
            ack = ingest_ws.receive_json()
            assert ack["type"] == "ack"
            assert ack["added"] == 1
            assert ack["job"]["total_items"] == 1

        stop_flag = threading.Event()

        def run_mock_worker(wid: str) -> None:
            with client.websocket_connect("/ws/worker") as ws:
                ws.send_json({"type": "register", "workerId": wid, "capabilities": {"backend": "webgpu"}})
                ws.receive_json()
                ws.receive_json()
                ws.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})
                while not stop_flag.is_set():
                    try:
                        msg = ws.receive_json()
                    except Exception:
                        break
                    if msg["type"] == "assign_chunk":
                        time.sleep(0.05)
                        ws.send_json({
                            "type": "chunk_result",
                            "jobId": msg["jobId"],
                            "chunkId": msg["chunkId"],
                            "attemptId": msg["attemptId"],
                            "predictions": [{"itemId": it["id"], "label": "OK"} for it in msg["items"]],
                            "durationMs": 50.0,
                        })
                    elif msg["type"] == "no_work":
                        if stop_flag.is_set():
                            break
                        time.sleep(0.05)
                        ws.send_json({"type": "request_work"})

        t1 = threading.Thread(target=run_mock_worker, args=("wrk_b1",), daemon=True)
        t2 = threading.Thread(target=run_mock_worker, args=("wrk_b2",), daemon=True)
        t1.start()
        t2.start()

        deadline = time.time() + 5.0
        while time.time() < deadline:
            snap = client.get("/api/cluster").json()
            if snap["stats"]["ready_workers"] == 2:
                break
            time.sleep(0.05)

        items = [{"id": f"bm_{i}", "text": f"sample {i}", "label": "OK"} for i in range(8)]
        bmk_res = client.post(
            "/api/benchmarks/run?wait=true",
            headers=AUTH_HEADERS,
            json={"name": "1v2 Test", "items": items, "min_chunk_size": 2, "max_chunk_size": 4},
        )
        stop_flag.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        assert bmk_res.status_code == 200
        bmk = bmk_res.json()
        assert bmk["status"] == "completed"
        assert bmk["single"]["workers_used"] == 1
        assert bmk["multi"]["workers_used"] >= 1
        assert bmk["single"]["items_completed"] == 8
        assert bmk["multi"]["items_completed"] == 8


def test_job_cancel_chunks_telemetry_and_in_chunk_progress() -> None:
    with TestClient(app) as client:
        _reset_cluster_sync(client)
        client.post(
            "/api/cluster/model",
            headers=AUTH_HEADERS,
            json={"model_id": "test-model", "source": "hf", "task": "text-classification"},
        )

        with client.websocket_connect("/ws/worker") as ws:
            ws.send_json({"type": "register", "workerId": "wrk_cancel", "capabilities": {"backend": "wasm"}})
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})
            ws.receive_json()

            job = client.post(
                "/api/jobs",
                headers=AUTH_HEADERS,
                json={
                    "name": "Cancellable Job",
                    "mode": "stream",
                    "items": [
                        {"id": "c1", "text": "one"},
                        {"id": "c2", "text": "two"},
                    ],
                },
            ).json()
            job_id = job["job_id"]

            assign = ws.receive_json()
            assert assign["type"] == "assign_chunk"

            # Send heartbeat with in-chunk progress
            ws.send_json({"type": "heartbeat", "attemptId": assign["attemptId"], "completedInChunk": 1})
            time.sleep(0.05)

            snap = client.get("/api/cluster").json()
            worker = next(w for w in snap["workers"] if w["worker_id"] == "wrk_cancel")
            assert worker["active_chunk_completed"] == 1
            assert worker["active_chunk_total"] == 2

            chunks_res = client.get(f"/api/jobs/{job_id}/chunks")
            assert chunks_res.status_code == 200
            chunks = chunks_res.json()["chunks"]
            assert len(chunks) == 1
            assert chunks[0]["status"] == "in_flight"
            assert chunks[0]["attempts"][0]["completed_in_chunk"] == 1

            # Cancel requires PIN if auth enabled
            if coordinator.organizer_pin:
                assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 401

            cancel_res = client.post(f"/api/jobs/{job_id}/cancel", headers=AUTH_HEADERS)
            assert cancel_res.status_code == 200
            assert cancel_res.json()["status"] == "cancelled"

            cancel_msg = ws.receive_json()
            assert cancel_msg["type"] == "cancel_attempt"
            assert cancel_msg["reason"] == "job_cancelled"

            # Appending after cancel returns 400
            assert client.post(
                f"/api/jobs/{job_id}/items",
                headers=AUTH_HEADERS,
                json={"items": [{"text": "late"}]},
            ).status_code == 400

            # Late result after cancel is rejected cleanly
            ws.send_json({
                "type": "chunk_result",
                "jobId": job_id,
                "chunkId": assign["chunkId"],
                "attemptId": assign["attemptId"],
                "predictions": [{"itemId": "c1", "label": "X"}],
                "durationMs": 5.0,
            })
            ack = ws.receive_json()
            assert ack["accepted"] is False
            assert ack["reason"] == "job_cancelled"


def test_results_pagination_model_persistence_and_health_version(tmp_path: Path) -> None:
    import asyncio
    from app.models import ModelSpec, ModelTask

    db_file = tmp_path / "model_persist.db"
    c1 = Coordinator(db_path=db_file, organizer_pin="654321")
    asyncio.run(c1.set_model(ModelSpec(model_id="Xenova/sst2", source="hf", task=ModelTask.TEXT_CLASSIFICATION)))
    c1.store.close()

    c2 = Coordinator(db_path=db_file, organizer_pin="654321")
    assert c2.cluster.model is not None
    assert c2.cluster.model.model_id == "Xenova/sst2"
    c2.store.close()

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["version"] == "0.2.0"
        assert "protect_reads" in health

        _reset_cluster_sync(client)
        client.post(
            "/api/cluster/model",
            headers=AUTH_HEADERS,
            json={"model_id": "test-model", "source": "hf", "task": "text-classification"},
        )
        with client.websocket_connect("/ws/worker") as ws:
            ws.send_json({"type": "register", "workerId": "wrk_page", "capabilities": {"backend": "wasm"}})
            ws.receive_json()
            ws.receive_json()
            ws.send_json({"type": "model_progress", "modelId": "test-model", "status": "ready", "pct": 100})
            ws.receive_json()

            job = client.post(
                "/api/jobs",
                headers=AUTH_HEADERS,
                json={"name": "Paginate", "mode": "batch", "items": [{"id": "a1", "text": "one"}, {"id": "a2", "text": "two"}]},
            ).json()
            assign = ws.receive_json()
            ws.send_json({
                "type": "chunk_result",
                "jobId": job["job_id"],
                "chunkId": assign["chunkId"],
                "attemptId": assign["attemptId"],
                "predictions": [{"itemId": "a1", "label": "A"}, {"itemId": "a2", "label": "B"}],
                "durationMs": 10.0,
            })
            ws.receive_json()

            paged = client.get(f"/api/jobs/{job['job_id']}/results?offset=1&limit=1").json()
            assert paged["total_results"] == 2
            assert len(paged["results"]) == 1
            assert paged["results"][0]["item_id"] == "a2"


def test_pin_rate_limit_and_ingest_ws_error_frame() -> None:
    from app.main import _pin_failures

    _pin_failures.clear()
    try:
        with TestClient(app) as client:
            if coordinator.organizer_pin:
                for _ in range(10):
                    assert client.post("/api/cluster", headers={"X-Auzolan-Pin": "wrong"}, json={"name": "X"}).status_code == 401
                assert client.post("/api/cluster", headers={"X-Auzolan-Pin": "wrong"}, json={"name": "X"}).status_code == 429
                _pin_failures.clear()

            _reset_cluster_sync(client)
            stream_job = client.post(
                "/api/jobs",
                headers=AUTH_HEADERS,
                json={"name": "Err Frame Stream", "mode": "stream", "items": []},
            ).json()
            sjid = stream_job["job_id"]
            pin_qs = f"?pin={coordinator.organizer_pin}" if coordinator.organizer_pin else ""
            with client.websocket_connect(f"/ws/ingest/{sjid}{pin_qs}") as ingest_ws:
                ingest_ws.send_json({"text": ""})
                err_frame = ingest_ws.receive_json()
                assert err_frame["type"] == "error"

                ingest_ws.send_json({"text": "valid item after error"})
                ack = ingest_ws.receive_json()
                assert ack["type"] == "ack"
                assert ack["added"] == 1
    finally:
        _pin_failures.clear()


def test_worker_join_token_and_metrics_history() -> None:
    import pytest
    from starlette.websockets import WebSocketDisconnect

    prev_token = coordinator.worker_token
    coordinator.worker_token = "tok_secret_99"
    try:
        with TestClient(app) as client:
            _reset_cluster_sync(client)
            health = client.get("/api/health").json()
            assert health["worker_auth_required"] is True

            snap = client.get("/api/cluster").json()
            assert "token=tok_secret_99" in snap["cluster"]["join_url"]

            # Bad query token rejected before accept
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("/ws/worker?token=wrong") as bad_ws:
                    bad_ws.receive_json()

            # Missing token rejected on register
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("/ws/worker") as no_tok_ws:
                    no_tok_ws.send_json({"type": "register", "workerId": "wrk_nope", "capabilities": {"backend": "wasm"}})
                    no_tok_ws.receive_json()

            # Valid token accepted
            with client.websocket_connect("/ws/worker?token=tok_secret_99") as ok_ws:
                ok_ws.send_json({"type": "register", "workerId": "wrk_ok", "capabilities": {"backend": "wasm"}})
                assert ok_ws.receive_json()["type"] == "registered"

            hist = client.get("/api/metrics/history?limit=10").json()
            assert len(hist["samples"]) >= 1
            assert "throughput_items_per_sec" in hist["samples"][-1]
    finally:
        coordinator.worker_token = prev_token


def test_delete_local_model_and_upload_custom_cost() -> None:
    try:
        with TestClient(app) as client:
            _reset_cluster_sync(client)
            client.post(
                "/api/models/upload",
                headers=AUTH_HEADERS,
                data={"slug": "deletable-model"},
                files=[("files", ("config.json", b'{"model_type":"bert"}', "application/json"))],
            )
            client.post(
                "/api/cluster/model",
                headers=AUTH_HEADERS,
                json={"model_id": "deletable-model", "source": "lan", "task": "text-classification"},
            )

            # Active model blocked without force=true
            assert client.delete("/api/models/deletable-model", headers=AUTH_HEADERS).status_code == 409
            del_ok = client.delete("/api/models/deletable-model?force=true", headers=AUTH_HEADERS)
            assert del_ok.status_code == 200
            assert del_ok.json()["deleted"] == "deletable-model"

            # Upload job with custom cloud_cost_per_1k_items_usd
            up_job = client.post(
                "/api/jobs/upload",
                headers=AUTH_HEADERS,
                data={"name": "CSV Cost", "mode": "batch", "cloud_cost_per_1k_items_usd": "1.5"},
                files={"file": ("batch.csv", b"text,label\nhello world,POSITIVE\n", "text/csv")},
            )
            assert up_job.status_code == 200
            assert up_job.json()["cost_assumptions"]["cloud_cost_per_1k_items_usd"] == 1.5
    finally:
        shutil.rmtree(MODELS_DIR / "deletable-model", ignore_errors=True)
