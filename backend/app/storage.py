from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

from .models import BenchmarkReport, ClusterInfo, ItemPrediction, Job, WorkItem, utc_now


class StateStore:
    """Lightweight SQLite persistence for cluster config/model, jobs, items, results, and benchmarks."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS cluster_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    seq INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS job_items (
                    job_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (job_id, item_id)
                );
                CREATE TABLE IF NOT EXISTS job_results (
                    job_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    PRIMARY KEY (job_id, item_id)
                );
                CREATE TABLE IF NOT EXISTS benchmarks (
                    benchmark_id TEXT PRIMARY KEY,
                    seq INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def save_cluster(self, cluster: ClusterInfo) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO cluster_state (id, payload, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (cluster.model_dump_json(), utc_now().isoformat()),
            )

    def clear_jobs(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM job_results")
            self._conn.execute("DELETE FROM job_items")
            self._conn.execute("DELETE FROM jobs")

    def clear_benchmarks(self) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM benchmarks")

    def save_job(self, job: Job, seq: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO jobs (job_id, seq, payload, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (job.job_id, seq, job.model_dump_json(), utc_now().isoformat()),
            )

    def save_items(self, job_id: str, items: list[tuple[int, WorkItem]]) -> None:
        if not items:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO job_items (job_id, item_id, seq, payload)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(job_id, item_id) DO UPDATE SET payload = excluded.payload
                """,
                [(job_id, it.id, seq, it.model_dump_json()) for seq, it in items],
            )

    def save_results(self, job_id: str, predictions: list[ItemPrediction]) -> None:
        if not predictions:
            return
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO job_results (job_id, item_id, payload)
                VALUES (?, ?, ?)
                ON CONFLICT(job_id, item_id) DO UPDATE SET payload = excluded.payload
                """,
                [(job_id, pred.item_id, pred.model_dump_json()) for pred in predictions],
            )

    def save_benchmark(self, report: BenchmarkReport, seq: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO benchmarks (benchmark_id, seq, payload, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(benchmark_id) DO UPDATE SET
                    payload = excluded.payload,
                    updated_at = excluded.updated_at
                """,
                (report.benchmark_id, seq, report.model_dump_json(), utc_now().isoformat()),
            )

    def load_all(self) -> dict[str, Any]:
        with self._lock:
            cluster_row = self._conn.execute("SELECT payload FROM cluster_state WHERE id = 1").fetchone()
            cluster = ClusterInfo.model_validate_json(cluster_row[0]) if cluster_row else None

            job_rows = self._conn.execute("SELECT payload FROM jobs ORDER BY seq ASC").fetchall()
            jobs = [Job.model_validate_json(row[0]) for row in job_rows]

            items_by_job: dict[str, list[WorkItem]] = {j.job_id: [] for j in jobs}
            item_rows = self._conn.execute(
                "SELECT job_id, payload FROM job_items ORDER BY seq ASC"
            ).fetchall()
            for jid, payload in item_rows:
                items_by_job.setdefault(jid, []).append(WorkItem.model_validate_json(payload))

            results_by_job: dict[str, dict[str, ItemPrediction]] = {j.job_id: {} for j in jobs}
            result_rows = self._conn.execute("SELECT job_id, item_id, payload FROM job_results").fetchall()
            for jid, iid, payload in result_rows:
                results_by_job.setdefault(jid, {})[iid] = ItemPrediction.model_validate_json(payload)

            bmk_rows = self._conn.execute("SELECT payload FROM benchmarks ORDER BY seq ASC").fetchall()
            benchmarks = [BenchmarkReport.model_validate_json(row[0]) for row in bmk_rows]

        return {
            "cluster": cluster,
            "jobs": jobs,
            "items_by_job": items_by_job,
            "results_by_job": results_by_job,
            "benchmarks": benchmarks,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
