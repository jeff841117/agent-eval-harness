"""邊界防呆：空資料集、非法 JSON 輸出、超時異常、未知模型計費、同一 run 自己比自己。

每一類都盡量走完整流程（runner → 評分 → 計價 → SQLite，或 CLI / API），
確認單題出狀況時整批照常完成、資料完整保存，錯誤訊息講得出原因。
"""

import asyncio
import csv
import io
import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from eval_harness.api import TargetSpec, create_app
from eval_harness.cli import EXIT_GATE_FAIL, EXIT_OK, EXIT_USAGE
from eval_harness.cli import main as cli_main
from eval_harness.diff import compare_runs, evaluate_gate
from eval_harness.pricing import CONSERVATIVE_FALLBACK, PriceBook, UnknownModelError
from eval_harness.runner import run_eval
from eval_harness.schemas import (
    REPLACEMENT_CHAR,
    AgentRequest,
    AgentTrace,
    EvalCase,
    EvalDataset,
    RunDetail,
    load_dataset,
    parse_json_output,
)
from eval_harness.storage import EvalStore, RunAlreadyExistsError
from targets.base import AgentTarget
from targets.mock_agent import MOCK_MODEL_NAME, MockAgent
from tests.conftest import GOLDEN_PATH, RUN_TIME

V1, V3 = "v1_baseline", "v3_regressed_costly"
BS = chr(92)  # 反斜線：用來組出 JSON 文字裡的 \ud800 跳脫，避免原始碼本身含跳脫序列
Rewrite = Callable[[AgentRequest, AgentTrace], AgentTrace]


class _Override(AgentTarget):
    """大部分題目照 v1 mock 回答，只有指定題目改寫（或丟例外）。"""

    version_tag = "v1_override"

    def __init__(self, rewrites: dict[str, Rewrite], model: str = MOCK_MODEL_NAME) -> None:
        self.rewrites = rewrites
        self.model = model
        self.inner = MockAgent(V1)
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self.model

    def invoke(self, request: AgentRequest) -> AgentTrace:
        self.calls += 1
        base = self.inner.invoke(request)
        if self.model != MOCK_MODEL_NAME:
            base = _edit(base, model_name=self.model)
        rewrite = self.rewrites.get(request.case_id)
        return rewrite(request, base) if rewrite else base


def _edit(trace: AgentTrace, **changes: Any) -> AgentTrace:
    """改寫 trace 的欄位並重新驗證（parsed_output 由新的 raw_output 推導）。"""
    return AgentTrace.model_validate({**trace.model_dump(exclude={"parsed_output"}), **changes})


def _run(target: AgentTarget, dataset: EvalDataset, **kwargs: Any) -> RunDetail:
    kwargs.setdefault("run_id", "edge")
    return asyncio.run(run_eval(target, dataset, created_at=RUN_TIME, **kwargs))


def _result(detail: RunDetail, case_id: str) -> Any:
    return next(r for r in detail.results if r.case_id == case_id)


@pytest.fixture
def db(tmp_path: Path, mock_runs: dict[str, RunDetail]) -> Path:
    path = tmp_path / "runs.sqlite3"
    with EvalStore(path) as store:
        for detail in mock_runs.values():
            store.save_run(detail)
    return path


# ===========================================================================
# 1. 空資料集
# ===========================================================================


def _golden_json() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_dataset_without_cases_is_rejected_on_load(tmp_path: Path) -> None:
    data = _golden_json() | {"cases": []}
    path = tmp_path / "empty.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValidationError, match="cases"):
        load_dataset(path)


def test_run_eval_refuses_dataset_without_cases(golden: EvalDataset) -> None:
    empty = golden.model_copy(update={"cases": []})  # 繞過模型驗證，模擬程式內組出的空資料集
    target = _Override({})
    with pytest.raises(ValueError, match="沒有任何題目"):
        _run(target, empty)
    assert target.calls == 0


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"name": "x", "version": "1", "tool_catalog": ["get_order"], "cases": []}),
        "",
        "這不是 JSON",
        "[]",
    ],
    ids=["cases 為空", "空檔案", "不是 JSON", "頂層是陣列"],
)
def test_cli_run_with_unusable_dataset_exits_2_without_creating_db(
    tmp_path: Path, content: str, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "bad.json"
    dataset.write_text(content, encoding="utf-8")
    db = tmp_path / "runs.sqlite3"
    args = ["run", "--version", V1, "--dataset", str(dataset), "--db", str(db)]
    assert cli_main(args) == EXIT_USAGE
    assert capsys.readouterr().err.startswith("錯誤：")
    assert not db.exists()


def test_api_with_broken_dataset_explains_and_still_serves_history(
    tmp_path: Path, mock_runs: dict[str, RunDetail]
) -> None:
    broken = tmp_path / "empty.json"
    broken.write_text(json.dumps(_golden_json() | {"cases": []}), encoding="utf-8")
    with EvalStore(":memory:") as store:
        store.save_run(mock_runs[V1])
        with TestClient(create_app(store=store, dataset_path=broken)) as client:
            assert client.get("/api/runs").status_code == 200
            detail = client.get(f"/api/runs/run-{V1}").json()
            assert all(r["expected"] is None for r in detail["results"])  # 看得到歷史，只是沒有期望
            meta = client.get("/api/meta")
            assert meta.status_code == 500
            assert "無法載入" in meta.json()["detail"]
            trigger = client.post("/api/runs/trigger", json={"version": V1})
            assert trigger.status_code == 500
            assert "無法載入" in trigger.json()["detail"]
        assert len(store.list_runs()) == 1


# ===========================================================================
# 2. 非法 JSON 輸出
# ===========================================================================

MALFORMED_OUTPUTS = {
    "截斷": '{"order_id": "ORD-10045", "items": [',
    "尾逗號": '{"order_id": "ORD-10045",}',
    "單引號": "{'order_id': 'ORD-10045'}",
    "NaN": '{"order_id": "ORD-10045", "total": NaN}',
    "code fence": '```json\n{"order_id": "ORD-10045"}\n```',
    "前後夾說明": '結果如下：{"order_id": "ORD-10045"}',
    "空字串": "",
    "頂層是字串": '"ORD-10045"',
}


@pytest.mark.parametrize("raw", MALFORMED_OUTPUTS.values(), ids=MALFORMED_OUTPUTS.keys())
def test_malformed_json_fails_format_for_that_case_only(
    golden: EvalDataset, mock_runs: dict[str, RunDetail], raw: str
) -> None:
    target = _Override({"JSON-001": lambda req, base: _edit(base, raw_output=raw)})
    with EvalStore(":memory:") as store:
        detail = _run(target, golden, store=store)
        assert store.get_run("edge") == detail  # 怪異輸出也能完整寫入、讀回

    result = _result(detail, "JSON-001")
    assert result.trace.parsed_output is None
    assert not result.grade.format_pass
    assert result.grade.format_score == 0.0
    assert any(reason.startswith("[format]") for reason in result.grade.failure_reasons)
    others = [r.grade for r in detail.results if r.case_id != "JSON-001"]
    assert others == [r.grade for r in mock_runs[V1].results if r.case_id != "JSON-001"]


def test_json_escaped_lone_surrogate_is_replaced_not_fatal(golden: EvalDataset) -> None:
    raw = '{"order_id": "ORD-10045", "note": "' + BS + 'ud800"}'
    assert parse_json_output(raw) == {"order_id": "ORD-10045", "note": REPLACEMENT_CHAR}
    target = _Override({"JSON-001": lambda req, base: _edit(base, raw_output=raw)})
    with EvalStore(":memory:") as store:
        detail = _run(target, golden, store=store)
        assert store.get_run("edge") == detail
    assert _result(detail, "JSON-001").trace.parsed_output["note"] == REPLACEMENT_CHAR


def test_raw_lone_surrogates_in_output_and_tool_args_do_not_lose_the_run(
    golden: EvalDataset, mock_runs: dict[str, RunDetail]
) -> None:
    """SDK 解碼 `\\ud800` 會得到單獨代理字元；修正前整次 run 會在寫入資料庫時失敗。"""

    def corrupt(_: AgentRequest, base: AgentTrace) -> AgentTrace:
        tools = [
            {"name": t.name, "args": {**t.args, "note": "x" + chr(0xDCFF)}}
            for t in base.actual_tools
        ]
        return _edit(base, raw_output=base.raw_output + chr(0xD800), actual_tools=tools)

    with EvalStore(":memory:") as store:
        detail = _run(_Override({"TOOL-001": corrupt}), golden, store=store)
        stored = store.get_run("edge")
    assert stored == detail
    result = _result(detail, "TOOL-001")
    assert result.trace.raw_output.endswith(REPLACEMENT_CHAR)
    assert result.trace.actual_tools[0].args["note"] == "x" + REPLACEMENT_CHAR
    assert result.grade.overall_pass == _result(mock_runs[V1], "TOOL-001").grade.overall_pass
    assert detail.summary.passed_cases == mock_runs[V1].summary.passed_cases


# ===========================================================================
# 3. 超時異常
# ===========================================================================


class _HangsAsync(_Override):
    """原生非同步 target：指定題目會等很久才回應。"""

    def __init__(self, case_id: str, seconds: float) -> None:
        super().__init__({})
        self.case_id = case_id
        self.seconds = seconds

    async def arun_case(self, case: EvalCase) -> AgentTrace:
        if case.id == self.case_id:
            await asyncio.sleep(self.seconds)
        return await super().arun_case(case)


class _HangsSync(_Override):
    """同步 target：指定題目卡住，直到測試放行。"""

    def __init__(self, case_id: str, release: threading.Event) -> None:
        super().__init__({})
        self.case_id = case_id
        self.release = release

    def invoke(self, request: AgentRequest) -> AgentTrace:
        if request.case_id == self.case_id:
            self.release.wait(30)
        return super().invoke(request)


def _assert_timed_out(detail: RunDetail, case_id: str, limit: str) -> None:
    result = _result(detail, case_id)
    assert result.trace.error == f"TimeoutError: 超過單題時限 {limit} 秒"
    assert result.grade.execution_error is not None
    assert not result.grade.overall_pass
    assert detail.summary.passed_cases == 24  # v1 原本 25 題通過，TOOL-001 被判逾時


def test_hanging_async_target_is_cut_off(golden: EvalDataset) -> None:
    started = time.perf_counter()
    detail = _run(_HangsAsync("TOOL-001", 30), golden, case_timeout_s=0.2)
    assert time.perf_counter() - started < 10
    _assert_timed_out(detail, "TOOL-001", "0.2")


def test_hanging_sync_target_does_not_block_exit(golden: EvalDataset) -> None:
    """同步 target 卡住時，asyncio.run 也要能立刻結束，不能等卡住的執行緒跑完。"""
    release = threading.Event()
    started = time.perf_counter()
    try:
        detail = _run(_HangsSync("TOOL-001", release), golden, case_timeout_s=0.2)
        elapsed = time.perf_counter() - started
    finally:
        release.set()
    assert elapsed < 10
    _assert_timed_out(detail, "TOOL-001", "0.2")


def test_target_raised_timeout_keeps_its_own_message(golden: EvalDataset) -> None:
    def upstream_timeout(_: AgentRequest, __: AgentTrace) -> AgentTrace:
        raise TimeoutError("upstream API timed out")

    detail = _run(_Override({"TOOL-001": upstream_timeout}), golden)
    error = _result(detail, "TOOL-001").trace.error
    assert error is not None and "upstream API timed out" in error
    assert "單題時限" not in error


def test_latency_over_budget_fails_latency_dimension_only(golden: EvalDataset) -> None:
    budget = golden.by_id()["TOOL-001"].max_latency_ms

    def slow(_: AgentRequest, base: AgentTrace) -> AgentTrace:
        return _edit(base, latency_ms=float(budget + 1))

    grade = _result(_run(_Override({"TOOL-001": slow}), golden), "TOOL-001").grade
    assert (grade.tool_pass, grade.format_pass, grade.grounding_pass) == (True, True, True)
    assert not grade.latency_pass
    assert grade.failure_reasons and all(r.startswith("[latency]") for r in grade.failure_reasons)


@pytest.mark.parametrize("value", [0, -1, math.nan])
def test_case_timeout_must_be_positive(golden: EvalDataset, value: float) -> None:
    with pytest.raises(ValueError, match="case_timeout_s"):
        _run(_Override({}), golden, case_timeout_s=value)
    with pytest.raises(ValueError, match="case_timeout_s"):
        create_app(case_timeout_s=value)


def test_cli_case_timeout_flag(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "runs.sqlite3"
    assert cli_main(["run", "--version", V1, "--db", str(db), "--case-timeout", "-1"]) == EXIT_USAGE
    assert "--case-timeout" in capsys.readouterr().err
    assert not db.exists()
    # 0 代表不限時，正常跑完
    assert cli_main(["run", "--version", V1, "--db", str(db), "--case-timeout", "0"]) == EXIT_OK


# ===========================================================================
# 4. 未知模型計費
# ===========================================================================

UNKNOWN_MODEL = "gpt-unpriced-2027"


def test_unknown_model_stops_before_any_case_runs(golden: EvalDataset) -> None:
    target = _Override({}, model=UNKNOWN_MODEL)
    with EvalStore(":memory:") as store:
        with pytest.raises(UnknownModelError, match=UNKNOWN_MODEL):
            _run(target, golden, store=store)
        assert store.list_runs() == []
    assert target.calls == 0  # 費率表缺模型是設定錯誤，開跑前就擋下，不浪費任何一次 API 呼叫


def test_conservative_pricing_prices_unknown_model_at_highest_rates(
    golden: EvalDataset, mock_runs: dict[str, RunDetail]
) -> None:
    book = PriceBook(unknown_model="conservative")
    detail = _run(_Override({}, model=UNKNOWN_MODEL), golden, price_book=book)
    assert all(
        r.cost.is_fallback and r.cost.priced_as == CONSERVATIVE_FALLBACK for r in detail.results
    )
    # 保守預設取費率表中每一項的最高單價（目前是 mock-llm-large）
    expected = sum(
        PriceBook()
        .cost(
            model_name="mock-llm-large",
            input_tokens=r.trace.input_tokens,
            output_tokens=r.trace.output_tokens,
            cached_tokens=r.trace.cached_tokens,
        )
        .total_cost_usd
        for r in detail.results
    )
    assert detail.summary.total_cost_usd == pytest.approx(expected)
    # 高估的成本會被 Gate 看到，而不是悄悄算成 0
    gate = evaluate_gate(compare_runs(mock_runs[V1], detail))
    assert "cost_per_task" in {c.name for c in gate.checks if not c.passed}


def test_api_trigger_with_unpriced_model_explains_and_writes_nothing(
    mock_runs: dict[str, RunDetail],
) -> None:
    targets = {
        "unpriced": TargetSpec(lambda: _Override({}, model=UNKNOWN_MODEL), UNKNOWN_MODEL),
        V1: TargetSpec(lambda: MockAgent(V1), MOCK_MODEL_NAME),
    }
    with (
        EvalStore(":memory:") as store,
        TestClient(create_app(store=store, targets=targets)) as client,
    ):
        response = client.post("/api/runs/trigger", json={"version": "unpriced"})
        assert response.status_code == 500
        assert UNKNOWN_MODEL in response.json()["detail"]
        assert store.list_runs() == []
        # 失敗後鎖有釋放，可以繼續觸發其他版本
        assert client.post("/api/runs/trigger", json={"version": V1}).status_code == 201


@pytest.mark.parametrize(
    "content",
    [None, "不是 JSON", json.dumps({"m": {"input_per_mtok": -1, "output_per_mtok": 1}})],
    ids=["檔案不存在", "不是 JSON", "負的單價"],
)
def test_cli_run_with_unusable_price_file_exits_2(
    tmp_path: Path, content: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    prices = tmp_path / "prices.json"
    if content is not None:
        prices.write_text(content, encoding="utf-8")
    db = tmp_path / "runs.sqlite3"
    assert cli_main(["run", "--version", V1, "--db", str(db), "--prices", str(prices)]) == 2
    assert capsys.readouterr().err.startswith("錯誤：")


# ===========================================================================
# 5. 同一 run_id 自己比自己
# ===========================================================================


@pytest.mark.parametrize("ref", [f"run-{V3}", f"latest:{V3}"])
def test_cli_gate_run_against_itself_passes_with_warning(
    db: Path, ref: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["gate", "--db", str(db), "--baseline", ref, "--candidate", ref]
    assert cli_main(args) == EXIT_OK
    out, err = capsys.readouterr()
    assert "同一次 run" in err
    assert "Gate: PASS" in out
    assert "退化 0" in out


def test_cli_gate_still_blocks_real_regressions(db: Path) -> None:
    args = ["gate", "--db", str(db), "--baseline", f"run-{V1}", "--candidate", f"run-{V3}"]
    assert cli_main(args) == EXIT_GATE_FAIL


@pytest.fixture
def client(mock_runs: dict[str, RunDetail]) -> Iterator[TestClient]:
    with EvalStore(":memory:") as store:
        store.save_run(mock_runs[V1])
        with TestClient(create_app(store=store)) as c:
            yield c


def test_api_compare_run_with_itself_has_zero_deltas(client: TestClient) -> None:
    params = {"baseline": f"run-{V1}", "candidate": f"run-{V1}"}
    body = client.get("/api/compare", params=params).json()
    report = body["report"]
    for key in (
        "pass_rate_delta",
        "avg_latency_delta_ms",
        "p50_latency_delta_ms",
        "p95_latency_delta_ms",
        "cost_per_task_delta_usd",
        "cost_per_task_delta_pct",
        "monthly_cost_delta_usd",
        "tokens_per_task_delta_pct",
    ):
        assert report[key] == 0, key
    assert report["regressed_cases"] == report["fixed_cases"] == []
    assert report["new_hallucination_cases"] == []
    assert len(report["persistent_failures"]) == 5
    assert body["gate"]["status"] == "PASS"

    export = client.get("/api/compare/export", params=params | {"format": "csv"})
    rows = list(csv.DictReader(io.StringIO(export.content.decode("utf-8-sig"))))
    statuses = [r["status"] for r in rows]
    assert (statuses.count("stable_pass"), statuses.count("persistent_failure")) == (25, 5)


def test_duplicate_run_id_is_refused_before_running(
    db: Path, golden: EvalDataset, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["run", "--version", V1, "--db", str(db), "--run-id", f"run-{V1}"]
    assert cli_main(args) == EXIT_USAGE
    assert "已存在" in capsys.readouterr().err
    target = _Override({})
    with EvalStore(db) as store:
        with pytest.raises(RunAlreadyExistsError):
            _run(target, golden, store=store, run_id=f"run-{V1}")
        assert len(store.list_runs()) == 3  # 沒有覆蓋、沒有多寫
    assert target.calls == 0
