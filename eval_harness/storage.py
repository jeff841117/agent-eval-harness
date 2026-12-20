"""SQLite 儲存層（標準庫 sqlite3）。

兩張表：
- `eval_runs`：一次 run 一列，欄位與 `RunSummary` 一一對應，可直接用 SQL 排序、篩選。
- `eval_case_results`：一題一列。常用欄位（通過與否、延遲、token、成本）展開成欄位供查詢；
  完整的 trace / grade / cost 以 JSON 保存，讀回時重建成模型，確保寫入與讀出完全相同。

一次 run 的彙總與逐題結果在同一個 transaction 內寫入，不會只寫一半。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from eval_harness.schemas import (
    AgentTrace,
    CaseResult,
    CostBreakdown,
    GradeResult,
    RunDetail,
    RunSummary,
)

SCHEMA_VERSION = 1

RUN_COLUMNS: tuple[str, ...] = tuple(RunSummary.model_fields)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id                      TEXT PRIMARY KEY,
    version_tag                 TEXT NOT NULL,
    model_name                  TEXT NOT NULL,
    dataset_name                TEXT NOT NULL,
    dataset_version             TEXT NOT NULL,
    created_at                  TEXT NOT NULL,
    total_cases                 INTEGER NOT NULL,
    passed_cases                INTEGER NOT NULL,
    pass_rate                   REAL NOT NULL,
    avg_latency_ms              REAL NOT NULL,
    p50_latency_ms              REAL NOT NULL,
    p95_latency_ms              REAL NOT NULL,
    total_input_tokens          INTEGER NOT NULL,
    total_output_tokens         INTEGER NOT NULL,
    total_cached_tokens         INTEGER NOT NULL,
    total_cost_usd              REAL NOT NULL,
    cost_per_task_usd           REAL NOT NULL,
    projected_monthly_cost_10k  REAL NOT NULL,
    projected_monthly_cost_100k REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_runs_created ON eval_runs (created_at);
CREATE INDEX IF NOT EXISTS idx_eval_runs_version ON eval_runs (version_tag, created_at);

CREATE TABLE IF NOT EXISTS eval_case_results (
    run_id          TEXT NOT NULL REFERENCES eval_runs (run_id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,
    case_id         TEXT NOT NULL,
    category        TEXT NOT NULL,
    overall_pass    INTEGER NOT NULL,
    tool_pass       INTEGER NOT NULL,
    format_pass     INTEGER NOT NULL,
    grounding_pass  INTEGER NOT NULL,
    latency_pass    INTEGER NOT NULL,
    latency_ms      REAL NOT NULL,
    input_tokens    INTEGER NOT NULL,
    output_tokens   INTEGER NOT NULL,
    cached_tokens   INTEGER NOT NULL,
    cost_usd        REAL NOT NULL,
    error           TEXT,
    failure_reasons TEXT NOT NULL,
    trace_json      TEXT NOT NULL,
    grade_json      TEXT NOT NULL,
    cost_json       TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id)
);
CREATE INDEX IF NOT EXISTS idx_case_results_case ON eval_case_results (case_id);
"""


class RunNotFoundError(LookupError):
    pass


class RunAlreadyExistsError(ValueError):
    pass


class EvalStore:
    """評測結果儲存。`path=":memory:"` 時資料只存在這個物件的生命週期內（測試用）。"""

    def __init__(self, path: str | Path = "eval_runs.sqlite3") -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._migrate()

    # --- 生命週期 -----------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> EvalStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
            except BaseException:
                self._conn.rollback()
                raise
            else:
                self._conn.commit()

    def _migrate(self) -> None:
        with self._transaction() as conn:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"資料庫 schema 版本 {version} 比程式支援的 {SCHEMA_VERSION} 新，請更新程式"
                )
            conn.executescript(_SCHEMA)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    # --- 寫入 ---------------------------------------------------------------

    def save_run(self, detail: RunDetail) -> None:
        """寫入一次完整 run；run_id 已存在時丟出 `RunAlreadyExistsError`，不覆蓋舊資料。"""
        summary = detail.summary
        run_row = summary.model_dump(mode="json")
        # 一律以 UTC 儲存，讓 created_at 的文字排序等於時間排序
        run_row["created_at"] = summary.created_at.astimezone(UTC).isoformat()
        placeholders = ", ".join("?" for _ in RUN_COLUMNS)
        try:
            with self._transaction() as conn:
                conn.execute(
                    f"INSERT INTO eval_runs ({', '.join(RUN_COLUMNS)}) VALUES ({placeholders})",
                    [run_row[c] for c in RUN_COLUMNS],
                )
                conn.executemany(
                    """
                    INSERT INTO eval_case_results (
                        run_id, seq, case_id, category, overall_pass, tool_pass, format_pass,
                        grounding_pass, latency_pass, latency_ms, input_tokens, output_tokens,
                        cached_tokens, cost_usd, error, failure_reasons, trace_json, grade_json,
                        cost_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [_case_row(summary.run_id, seq, r) for seq, r in enumerate(detail.results)],
                )
        except sqlite3.IntegrityError as exc:
            if self.has_run(summary.run_id):
                raise RunAlreadyExistsError(f"run_id {summary.run_id!r} 已存在") from exc
            raise

    # --- 查詢 ---------------------------------------------------------------

    def has_run(self, run_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM eval_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return row is not None

    def list_runs(
        self, *, version_tag: str | None = None, limit: int | None = 50
    ) -> list[RunSummary]:
        """歷史 run 列表，最新的在前；`limit=None` 時列出全部。"""
        if limit is not None and limit <= 0:
            raise ValueError("limit 必須是正整數")
        sql = f"SELECT {', '.join(RUN_COLUMNS)} FROM eval_runs"
        params: list[Any] = []
        if version_tag is not None:
            sql += " WHERE version_tag = ?"
            params.append(version_tag)
        sql += " ORDER BY created_at DESC, rowid DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [_summary_from_row(row) for row in rows]

    def get_summary(self, run_id: str) -> RunSummary:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {', '.join(RUN_COLUMNS)} FROM eval_runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            raise RunNotFoundError(f"找不到 run_id {run_id!r}")
        return _summary_from_row(row)

    def get_run(self, run_id: str) -> RunDetail:
        """依 run_id 讀取彙總與逐題明細（依原本的題目順序）。"""
        summary = self.get_summary(run_id)
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT case_id, category, trace_json, grade_json, cost_json
                FROM eval_case_results WHERE run_id = ? ORDER BY seq
                """,
                (run_id,),
            ).fetchall()
        results = [
            CaseResult(
                case_id=row["case_id"],
                category=row["category"],
                trace=AgentTrace.model_validate_json(row["trace_json"]),
                grade=GradeResult.model_validate_json(row["grade_json"]),
                cost=CostBreakdown.model_validate_json(row["cost_json"]),
            )
            for row in rows
        ]
        return RunDetail(summary=summary, results=results)

    def delete_run(self, run_id: str) -> None:
        with self._transaction() as conn:
            deleted = conn.execute("DELETE FROM eval_runs WHERE run_id = ?", (run_id,)).rowcount
        if deleted == 0:
            raise RunNotFoundError(f"找不到 run_id {run_id!r}")


def resolve_run_id(store: EvalStore, ref: str) -> str:
    """把 run 參照轉成 run_id：`latest` 是最新一次，`latest:<version_tag>` 是該版本最新一次，
    其他字串原樣當作 run_id（是否存在由之後的查詢判斷）。"""
    if ref == "latest" or ref.startswith("latest:"):
        tag = ref.partition(":")[2] or None
        runs = store.list_runs(version_tag=tag, limit=1)
        if not runs:
            scope = f"版本 {tag!r} " if tag else ""
            raise RunNotFoundError(f"資料庫中沒有{scope}任何 run（{ref}）")
        return runs[0].run_id
    return ref


def _case_row(run_id: str, seq: int, result: CaseResult) -> tuple[Any, ...]:
    trace, grade, cost = result.trace, result.grade, result.cost
    return (
        run_id,
        seq,
        result.case_id,
        result.category,
        int(grade.overall_pass),
        int(grade.tool_pass),
        int(grade.format_pass),
        int(grade.grounding_pass),
        int(grade.latency_pass),
        trace.latency_ms,
        trace.input_tokens,
        trace.output_tokens,
        trace.cached_tokens,
        cost.total_cost_usd,
        trace.error,
        json.dumps(grade.failure_reasons, ensure_ascii=False),
        trace.model_dump_json(),
        grade.model_dump_json(),
        cost.model_dump_json(),
    )


def _summary_from_row(row: sqlite3.Row) -> RunSummary:
    data = {key: row[key] for key in RUN_COLUMNS}
    data["created_at"] = datetime.fromisoformat(data["created_at"])
    return RunSummary.model_validate(data)
