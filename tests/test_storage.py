import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from eval_harness import storage
from eval_harness.runner import run_eval
from eval_harness.schemas import EvalDataset, RunDetail, RunSummary
from eval_harness.storage import EvalStore, RunAlreadyExistsError, RunNotFoundError
from targets.mock_agent import MockAgent

T0 = datetime(2026, 12, 19, 9, 0, tzinfo=UTC)


def _detail(golden: EvalDataset, version: str, run_id: str, created_at: datetime) -> RunDetail:
    return asyncio.run(run_eval(MockAgent(version), golden, run_id=run_id, created_at=created_at))


@pytest.fixture(scope="module")
def v1_detail(golden: EvalDataset) -> RunDetail:
    return _detail(golden, "v1_baseline", "run-v1", T0)


def test_tables_match_models(tmp_path: Path) -> None:
    with EvalStore(tmp_path / "eval.sqlite3") as store:
        conn = store._conn
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        run_cols = [r[1] for r in conn.execute("PRAGMA table_info(eval_runs)")]
    assert {"eval_runs", "eval_case_results"} <= tables
    assert run_cols == list(RunSummary.model_fields)


def test_round_trip_through_file_is_identical(tmp_path: Path, v1_detail: RunDetail) -> None:
    db = tmp_path / "eval.sqlite3"
    with EvalStore(db) as store:
        store.save_run(v1_detail)
    # 用全新的連線讀回，確認真的落地到檔案
    with EvalStore(db) as reopened:
        loaded = reopened.get_run("run-v1")
        listed = reopened.list_runs()
    assert loaded == v1_detail
    assert [r.case_id for r in loaded.results] == [r.case_id for r in v1_detail.results]
    assert listed == [v1_detail.summary]


def test_case_columns_match_models(tmp_path: Path, v1_detail: RunDetail) -> None:
    with EvalStore(tmp_path / "eval.sqlite3") as store:
        store.save_run(v1_detail)
        rows = store._conn.execute(
            "SELECT case_id, overall_pass, latency_ms, cost_usd FROM eval_case_results "
            "WHERE run_id = ? ORDER BY seq",
            ("run-v1",),
        ).fetchall()
    assert len(rows) == 30
    for row, result in zip(rows, v1_detail.results, strict=True):
        assert row["case_id"] == result.case_id
        assert bool(row["overall_pass"]) is result.grade.overall_pass
        assert row["latency_ms"] == result.trace.latency_ms
        assert row["cost_usd"] == result.cost.total_cost_usd


def test_list_runs_newest_first_with_filter_and_limit(golden: EvalDataset) -> None:
    taipei = timezone(timedelta(hours=8))
    details = [
        _detail(golden, "v1_baseline", "a", T0),
        _detail(golden, "v2_prompt_tuned", "b", T0 + timedelta(hours=1)),
        # 台北時間 18:30 = UTC 10:30，比 b 晚；以文字比較本地時間會排錯
        _detail(golden, "v1_baseline", "c", datetime(2026, 12, 19, 18, 30, tzinfo=taipei)),
    ]
    with EvalStore(":memory:") as store:
        for detail in details:
            store.save_run(detail)
        assert [s.run_id for s in store.list_runs()] == ["c", "b", "a"]
        assert [s.run_id for s in store.list_runs(version_tag="v1_baseline")] == ["c", "a"]
        assert [s.run_id for s in store.list_runs(limit=1)] == ["c"]
        assert store.get_summary("c").created_at == details[2].summary.created_at
        with pytest.raises(ValueError):
            store.list_runs(limit=0)


def test_duplicate_run_id_is_rejected_without_touching_existing(v1_detail: RunDetail) -> None:
    with EvalStore(":memory:") as store:
        store.save_run(v1_detail)
        with pytest.raises(RunAlreadyExistsError):
            store.save_run(v1_detail)
        assert store.get_run("run-v1") == v1_detail


def test_failed_write_leaves_nothing_behind(
    monkeypatch: pytest.MonkeyPatch, v1_detail: RunDetail
) -> None:
    original = storage._case_row

    def explode_on_third(run_id: str, seq: int, result: object) -> tuple:
        if seq == 2:
            raise RuntimeError("disk full")
        return original(run_id, seq, result)  # type: ignore[arg-type]

    monkeypatch.setattr(storage, "_case_row", explode_on_third)
    with EvalStore(":memory:") as store:
        with pytest.raises(RuntimeError, match="disk full"):
            store.save_run(v1_detail)
        assert not store.has_run("run-v1")
        assert store._conn.execute("SELECT COUNT(*) FROM eval_case_results").fetchone()[0] == 0


def test_unknown_run_raises() -> None:
    with EvalStore(":memory:") as store:
        with pytest.raises(RunNotFoundError):
            store.get_run("nope")
        with pytest.raises(RunNotFoundError):
            store.delete_run("nope")


def test_delete_run_cascades_to_case_results(v1_detail: RunDetail) -> None:
    with EvalStore(":memory:") as store:
        store.save_run(v1_detail)
        store.delete_run("run-v1")
        assert store.list_runs() == []
        assert store._conn.execute("SELECT COUNT(*) FROM eval_case_results").fetchone()[0] == 0


def test_newer_schema_version_is_refused(tmp_path: Path) -> None:
    db = tmp_path / "future.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute(f"PRAGMA user_version = {storage.SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(RuntimeError, match="比程式支援的"):
        EvalStore(db)
