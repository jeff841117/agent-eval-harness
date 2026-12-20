import asyncio
import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from eval_harness.api import DB_ENV_VAR, TargetSpec, create_app
from eval_harness.cli import EXIT_OK, EXIT_USAGE
from eval_harness.cli import main as cli_main
from eval_harness.diff import GatePolicy, compare_runs, evaluate_gate
from eval_harness.report import CSV_COLUMNS, render_markdown
from eval_harness.runner import run_eval
from eval_harness.schemas import (
    AgentRequest,
    AgentTrace,
    CaseResult,
    EvalDataset,
    RunDetail,
    RunSummary,
)
from eval_harness.storage import EvalStore
from targets.base import AgentTarget
from targets.mock_agent import MOCK_MODEL_NAME, MOCK_VERSIONS, MockAgent
from tests.conftest import GOLDEN_PATH, ROOT, RUN_TIME

V1, V2, V3 = "v1_baseline", "v2_prompt_tuned", "v3_regressed_costly"
RUN = {v: f"run-{v}" for v in MOCK_VERSIONS}
V1_FAILED = ["TOOL-004", "JSON-004", "JSON-007", "HALU-004", "EDGE-002"]
EXPECTED_PASSED = {V1: 25, V2: 28, V3: 22}


@pytest.fixture
def store(mock_runs: dict[str, RunDetail]) -> Iterator[EvalStore]:
    with EvalStore(":memory:") as s:
        for version in MOCK_VERSIONS:
            s.save_run(mock_runs[version])
        yield s


@pytest.fixture
def client(store: EvalStore) -> Iterator[TestClient]:
    with TestClient(create_app(store=store, dataset_path=GOLDEN_PATH)) as c:
        yield c


def _run(target: AgentTarget, dataset: EvalDataset, run_id: str) -> RunDetail:
    return asyncio.run(run_eval(target, dataset, run_id=run_id, created_at=RUN_TIME))


def _renamed(detail: RunDetail, run_id: str) -> RunDetail:
    """同一份結果換個 run_id（model_copy 不重新驗證，只改識別碼）。"""
    return detail.model_copy(
        update={"summary": detail.summary.model_copy(update={"run_id": run_id})}
    )


def _summary(item: dict[str, Any]) -> RunSummary:
    return RunSummary.model_validate_json(json.dumps(item))


def _pair(baseline: str, candidate: str, **extra: str) -> dict[str, str]:
    return {"baseline": baseline, "candidate": candidate, **extra}


# --- 儀表板頁面與 meta ------------------------------------------------------------


def test_root_serves_dashboard(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert response.content == (ROOT / "dashboard" / "index.html").read_bytes()


def test_root_reports_missing_dashboard(store: EvalStore, tmp_path: Path) -> None:
    app = create_app(store=store, dashboard_path=tmp_path / "missing.html")
    with TestClient(app) as c:
        assert c.get("/").status_code == 404


def test_meta_lists_targets_dataset_and_policy(client: TestClient) -> None:
    body = client.get("/api/meta").json()
    assert [t["version"] for t in body["targets"]] == list(MOCK_VERSIONS)
    assert all(t["model_name"] == MOCK_MODEL_NAME and t["summary"] for t in body["targets"])
    assert body["dataset"] == {
        "name": "golden_30",
        "version": "1.1.0",
        "total_cases": 30,
        "categories": ["tool_call", "json_format", "hallucination_trap", "edge_case"],
    }
    assert body["gate_policy"] == GatePolicy().model_dump(mode="json")


def test_openapi_documents_every_endpoint(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {
        "/api/meta",
        "/api/runs",
        "/api/runs/{run_id}",
        "/api/compare",
        "/api/compare/export",
        "/api/runs/trigger",
    }
    assert set(paths["/api/runs/trigger"]) == {"post"}


def test_unknown_api_path_is_404(client: TestClient) -> None:
    assert client.get("/api/nope").status_code == 404


# --- GET /api/runs ----------------------------------------------------------------


def test_list_runs_returns_every_summary(client: TestClient, store: EvalStore) -> None:
    response = client.get("/api/runs")
    assert response.status_code == 200
    assert [_summary(item) for item in response.json()] == store.list_runs(limit=None)
    assert {item["run_id"] for item in response.json()} == set(RUN.values())


def test_list_runs_is_not_capped(store: EvalStore, mock_runs: dict[str, RunDetail]) -> None:
    for i in range(55):  # 超過 storage.list_runs 的預設上限 50
        store.save_run(_renamed(mock_runs[V2], f"extra-{i:02d}"))
    with TestClient(create_app(store=store)) as c:
        assert len(c.get("/api/runs").json()) == 58


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"version": V2}, [RUN[V2]]),
        ({"version": "v9_unknown"}, []),
        ({"limit": 1}, None),
    ],
)
def test_list_runs_filters(
    client: TestClient, params: dict[str, Any], expected: list[str] | None
) -> None:
    body = client.get("/api/runs", params=params).json()
    if expected is None:
        assert len(body) == params["limit"]
    else:
        assert [item["run_id"] for item in body] == expected


@pytest.mark.parametrize("limit", ["0", "-1", "abc"])
def test_list_runs_rejects_bad_limit(client: TestClient, limit: str) -> None:
    assert client.get("/api/runs", params={"limit": limit}).status_code == 422


def test_list_runs_on_empty_database() -> None:
    with EvalStore(":memory:") as empty, TestClient(create_app(store=empty)) as c:
        assert c.get("/api/runs").json() == []


# --- GET /api/runs/{run_id} ---------------------------------------------------------


def test_run_detail_returns_summary_and_all_results(
    client: TestClient, mock_runs: dict[str, RunDetail], golden: EvalDataset
) -> None:
    body = client.get(f"/api/runs/{RUN[V1]}").json()
    detail = mock_runs[V1]
    assert _summary(body["summary"]) == detail.summary
    assert body["filters"] == {"status": None, "category": None}
    assert body["total_cases"] == body["matched_cases"] == len(body["results"]) == 30

    cases = golden.by_id()
    for item, original in zip(body["results"], detail.results, strict=True):
        stored = {k: item[k] for k in ("case_id", "category", "trace", "grade", "cost")}
        assert CaseResult.model_validate_json(json.dumps(stored)) == original
        case = cases[item["case_id"]]
        assert item["expected"]["expected_tools"] == [
            t.model_dump(mode="json") for t in case.expected_tools
        ]
        assert item["expected"]["required_facts"] == case.required_facts
        assert item["expected"]["max_latency_ms"] == case.max_latency_ms


@pytest.mark.parametrize(
    ("params", "expected_ids"),
    [
        ({"status": "failed"}, V1_FAILED),
        ({"status": "failed", "category": "json_format"}, ["JSON-004", "JSON-007"]),
        ({"category": "hallucination_trap"}, [f"HALU-{i:03d}" for i in range(1, 8)]),
    ],
)
def test_run_detail_filters(
    client: TestClient, params: dict[str, str], expected_ids: list[str]
) -> None:
    body = client.get(f"/api/runs/{RUN[V1]}", params=params).json()
    assert [r["case_id"] for r in body["results"]] == expected_ids
    assert body["matched_cases"] == len(expected_ids)
    assert body["total_cases"] == 30
    assert body["summary"]["passed_cases"] == 25  # 摘要不受篩選影響
    assert body["filters"] == {"status": None, "category": None} | params


def test_run_detail_passed_filter(client: TestClient) -> None:
    body = client.get(f"/api/runs/{RUN[V1]}", params={"status": "passed"}).json()
    assert body["matched_cases"] == 25
    assert all(r["grade"]["overall_pass"] for r in body["results"])
    assert not {r["case_id"] for r in body["results"]} & set(V1_FAILED)


def test_run_detail_accepts_latest_reference(client: TestClient) -> None:
    body = client.get(f"/api/runs/latest:{V2}").json()
    assert body["summary"]["run_id"] == RUN[V2]


@pytest.mark.parametrize(
    "params", [{"status": "broken"}, {"category": "unknown"}, {"status": "FAILED"}]
)
def test_run_detail_rejects_invalid_filters(client: TestClient, params: dict[str, str]) -> None:
    assert client.get(f"/api/runs/{RUN[V1]}", params=params).status_code == 422


@pytest.mark.parametrize("ref", ["does-not-exist", "latest:v9_unknown"])
def test_run_detail_unknown_run_is_404(client: TestClient, ref: str) -> None:
    response = client.get(f"/api/runs/{ref}")
    assert response.status_code == 404
    assert "detail" in response.json()


def test_run_detail_omits_expectations_for_other_dataset(
    store: EvalStore, golden: EvalDataset
) -> None:
    other = golden.model_copy(update={"version": "9.9.9"})
    store.save_run(_run(MockAgent(V1), other, "other-dataset"))
    with TestClient(create_app(store=store, dataset_path=GOLDEN_PATH)) as c:
        body = c.get("/api/runs/other-dataset").json()
    assert body["total_cases"] == 30
    assert all(r["expected"] is None for r in body["results"])


# --- GET /api/compare -------------------------------------------------------------


def test_compare_v1_to_v2_passes(client: TestClient) -> None:
    body = client.get("/api/compare", params=_pair(RUN[V1], RUN[V2])).json()
    assert body["gate"]["status"] == "PASS"
    assert body["report"]["regressed_cases"] == []
    assert body["report"]["fixed_cases"] == ["TOOL-004", "JSON-007", "HALU-004"]


def test_compare_v1_to_v3_is_blocked(client: TestClient) -> None:
    body = client.get("/api/compare", params=_pair(RUN[V1], RUN[V3])).json()
    gate, report = body["gate"], body["report"]
    assert gate["status"] == "FAIL"
    failed = {c["name"] for c in gate["checks"] if not c["passed"]}
    assert failed == {"pass_rate", "cost_per_task", "hallucination"}
    assert sorted(report["regressed_cases"]) == ["EDGE-003", "HALU-001", "HALU-006", "JSON-001"]
    assert sorted(report["new_hallucination_cases"]) == ["EDGE-003", "HALU-001", "HALU-006"]
    assert report["cost_per_task_delta_pct"] > 200


def test_compare_matches_library_output(
    client: TestClient, mock_runs: dict[str, RunDetail]
) -> None:
    body = client.get("/api/compare", params=_pair(f"latest:{V1}", f"latest:{V3}")).json()
    report = compare_runs(mock_runs[V1], mock_runs[V3])
    assert body["report"] == report.model_dump(mode="json")
    assert body["gate"] == evaluate_gate(report).model_dump(mode="json")


def test_compare_uses_configured_policy(store: EvalStore) -> None:
    relaxed = GatePolicy(
        max_pass_rate_drop_pp=50,
        max_cost_per_task_increase_pct=500,
        fail_on_new_hallucination=False,
    )
    with TestClient(create_app(store=store, policy=relaxed)) as c:
        body = c.get("/api/compare", params=_pair(RUN[V1], RUN[V3])).json()
    assert body["gate"]["status"] == "PASS"
    assert body["gate"]["policy"] == relaxed.model_dump(mode="json")


@pytest.mark.parametrize(
    "params",
    [{"baseline": RUN[V1]}, {"candidate": RUN[V1]}, {}, {"baseline": "", "candidate": RUN[V1]}],
)
def test_compare_requires_both_runs(client: TestClient, params: dict[str, str]) -> None:
    assert client.get("/api/compare", params=params).status_code == 422


def test_compare_unknown_run_is_404(client: TestClient) -> None:
    response = client.get("/api/compare", params=_pair(RUN[V1], "missing"))
    assert response.status_code == 404
    assert "missing" in response.json()["detail"]


# --- GET /api/compare/export ------------------------------------------------------


def _attachment_name(response: Any) -> str:
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment; filename=")
    return disposition.split("filename=", 1)[1].strip('"')


def test_export_markdown(client: TestClient, mock_runs: dict[str, RunDetail]) -> None:
    response = client.get("/api/compare/export", params=_pair(RUN[V1], RUN[V3], format="md"))
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/markdown; charset=utf-8"
    name = _attachment_name(response)
    assert name.endswith(".md") and RUN[V1] in name and RUN[V3] in name
    report = compare_runs(mock_runs[V1], mock_runs[V3])
    assert response.text == render_markdown(report, evaluate_gate(report))
    assert response.text.startswith("## Agent Eval 對比報告：❌ FAIL")


def test_export_csv(client: TestClient) -> None:
    response = client.get("/api/compare/export", params=_pair(RUN[V1], RUN[V3], format="csv"))
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/csv; charset=utf-8"
    assert _attachment_name(response).endswith(".csv")
    assert response.content.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))))
    assert len(rows) == 30
    assert tuple(rows[0]) == CSV_COLUMNS
    assert sorted(r["case_id"] for r in rows if r["status"] == "regressed") == [
        "EDGE-003",
        "HALU-001",
        "HALU-006",
        "JSON-001",
    ]


def test_export_defaults_to_markdown(client: TestClient) -> None:
    response = client.get("/api/compare/export", params=_pair(RUN[V1], RUN[V2]))
    assert response.headers["content-type"].startswith("text/markdown")
    assert response.text.startswith("## Agent Eval 對比報告：✅ PASS")


@pytest.mark.parametrize("fmt", ["pdf", "MD", ""])
def test_export_rejects_unknown_format(client: TestClient, fmt: str) -> None:
    response = client.get("/api/compare/export", params=_pair(RUN[V1], RUN[V2], format=fmt))
    assert response.status_code == 422


def test_export_unknown_run_is_404(client: TestClient) -> None:
    response = client.get("/api/compare/export", params=_pair("missing", RUN[V2], format="csv"))
    assert response.status_code == 404


def test_export_filename_is_sanitized(store: EvalStore, mock_runs: dict[str, RunDetail]) -> None:
    weird = 'odd "run"/../名稱'
    store.save_run(_renamed(mock_runs[V2], weird))
    with TestClient(create_app(store=store)) as c:
        response = c.get("/api/compare/export", params=_pair(RUN[V1], weird, format="csv"))
    name = _attachment_name(response)
    assert response.status_code == 200
    assert all(ch.isascii() and (ch.isalnum() or ch in "._-") for ch in name)


# --- POST /api/runs/trigger ------------------------------------------------------


@pytest.mark.parametrize("version", MOCK_VERSIONS)
def test_trigger_runs_and_persists(client: TestClient, store: EvalStore, version: str) -> None:
    response = client.post("/api/runs/trigger", json={"version": version})
    assert response.status_code == 201
    summary = _summary(response.json())
    assert summary.version_tag == version
    assert summary.total_cases == 30
    assert summary.passed_cases == EXPECTED_PASSED[version]
    assert store.get_summary(summary.run_id) == summary
    assert summary.run_id in {item["run_id"] for item in client.get("/api/runs").json()}
    detail = client.get(f"/api/runs/{summary.run_id}").json()
    assert detail["matched_cases"] == 30


@pytest.mark.parametrize(
    "body",
    [{"version": "v9_unknown"}, {}, {"version": 1}, {"version": ""}, {"version": V1, "x": 1}],
)
def test_trigger_rejects_invalid_body(client: TestClient, store: EvalStore, body: Any) -> None:
    before = len(store.list_runs(limit=None))
    response = client.post("/api/runs/trigger", json=body)
    assert response.status_code == 422
    assert len(store.list_runs(limit=None)) == before


def test_trigger_unknown_version_lists_choices(client: TestClient) -> None:
    detail = client.post("/api/runs/trigger", json={"version": "v9"}).json()["detail"]
    assert all(v in detail for v in MOCK_VERSIONS)


def test_trigger_requires_post(client: TestClient) -> None:
    assert client.put("/api/runs/trigger", json={"version": V1}).status_code == 405


def test_trigger_while_busy_is_409(store: EvalStore) -> None:
    app = create_app(store=store)
    lock = app.state.harness.trigger_lock
    with TestClient(app) as c:
        assert lock.acquire(blocking=False)
        try:
            response = c.post("/api/runs/trigger", json={"version": V1})
            assert response.status_code == 409
        finally:
            lock.release()
        assert c.post("/api/runs/trigger", json={"version": V1}).status_code == 201


class _FailsOn(AgentTarget):
    version_tag = "v1_flaky"
    model_name = MOCK_MODEL_NAME

    def __init__(self, case_id: str) -> None:
        self.case_id = case_id
        self.inner = MockAgent(V1)

    def invoke(self, request: AgentRequest) -> AgentTrace:
        if request.case_id == self.case_id:
            raise TimeoutError("upstream timed out")
        return self.inner.invoke(request)


def test_trigger_isolates_case_errors(store: EvalStore) -> None:
    targets = {"v1_flaky": TargetSpec(lambda: _FailsOn("TOOL-001"), MOCK_MODEL_NAME)}
    with TestClient(create_app(store=store, targets=targets)) as c:
        response = c.post("/api/runs/trigger", json={"version": "v1_flaky"})
        assert response.status_code == 201
        assert response.json()["passed_cases"] == 24
        run_id = response.json()["run_id"]
        failed = c.get(f"/api/runs/{run_id}", params={"status": "failed"}).json()["results"]
    errored = [r for r in failed if r["trace"]["error"]]
    assert [r["case_id"] for r in errored] == ["TOOL-001"]


def test_trigger_releases_lock_after_crash(store: EvalStore) -> None:
    def broken() -> AgentTarget:
        raise RuntimeError("cannot build target")

    targets = {
        "broken": TargetSpec(broken, MOCK_MODEL_NAME),
        V1: TargetSpec(lambda: MockAgent(V1), MOCK_MODEL_NAME),
    }
    with TestClient(create_app(store=store, targets=targets), raise_server_exceptions=False) as c:
        assert c.post("/api/runs/trigger", json={"version": "broken"}).status_code == 500
        assert c.post("/api/runs/trigger", json={"version": V1}).status_code == 201


# --- 資料庫路徑與 serve ---------------------------------------------------------------


def test_db_path_is_opened_lazily_and_persists(tmp_path: Path) -> None:
    db = tmp_path / "nested" / "runs.sqlite3"
    app = create_app(db_path=db)
    assert not db.exists()  # 建立 app 不會產生檔案
    with TestClient(app) as c:
        assert c.get("/api/runs").json() == []
        run_id = c.post("/api/runs/trigger", json={"version": V2}).json()["run_id"]
    assert db.exists()
    with TestClient(create_app(db_path=db)) as c:
        assert [item["run_id"] for item in c.get("/api/runs").json()] == [run_id]


def test_db_path_defaults_to_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "env.sqlite3"
    monkeypatch.setenv(DB_ENV_VAR, str(db))
    with TestClient(create_app()) as c:
        c.post("/api/runs/trigger", json={"version": V1})
    with EvalStore(db) as s:
        assert len(s.list_runs()) == 1


def test_create_app_rejects_bad_concurrency() -> None:
    with pytest.raises(ValueError, match="concurrency"):
        create_app(concurrency=0)


def test_cli_serve_starts_uvicorn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append({"app": app, **kw}))
    db = tmp_path / "serve.sqlite3"
    assert cli_main(["serve", "--db", str(db), "--port", "8123"]) == EXIT_OK
    [call] = calls
    assert (call["host"], call["port"]) == ("127.0.0.1", 8123)
    assert isinstance(call["app"], FastAPI)
    assert Path(call["app"].state.harness.db_path) == db
    assert not db.exists()  # 真正收到請求前不開資料庫


@pytest.mark.parametrize("port", ["0", "70000"])
def test_cli_serve_rejects_bad_port(port: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["serve", "--port", port]) == EXIT_USAGE
    assert "--port" in capsys.readouterr().err
