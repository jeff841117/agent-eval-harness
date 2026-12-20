import asyncio
import math
from datetime import UTC, datetime
from pathlib import Path

import pytest

from eval_harness.graders import CaseGrader
from eval_harness.pricing import PriceBook, UnknownModelError
from eval_harness.runner import main, percentile, run_eval
from eval_harness.schemas import AgentRequest, AgentTrace, EvalCase, EvalDataset, RunDetail
from eval_harness.storage import EvalStore, RunAlreadyExistsError
from targets.base import AgentTarget
from targets.mock_agent import MOCK_MODEL_NAME, MockAgent

T0 = datetime(2026, 12, 19, 9, 0, tzinfo=UTC)


def _run(target: AgentTarget, golden: EvalDataset, **kwargs: object) -> RunDetail:
    kwargs.setdefault("run_id", "run-test")
    kwargs.setdefault("created_at", T0)
    return asyncio.run(run_eval(target, golden, **kwargs))  # type: ignore[arg-type]


class _WrappedMock(AgentTarget):
    """包住 v1 mock，讓測試可以改寫 arun_case 的行為。"""

    version_tag = "v1_baseline"
    model_name = MOCK_MODEL_NAME

    def __init__(self) -> None:
        self.inner = MockAgent("v1_baseline")

    def invoke(self, request: AgentRequest) -> AgentTrace:
        return self.inner.invoke(request)


# --- 百分位數 -------------------------------------------------------------------


def test_percentile_uses_linear_interpolation() -> None:
    values = [10, 1, 9, 2, 8, 3, 7, 4, 6, 5]
    assert percentile(values, 50) == pytest.approx(5.5)
    assert percentile(values, 95) == pytest.approx(9.55)
    assert percentile(values, 0) == 1 and percentile(values, 100) == 10
    assert percentile([42.0], 95) == 42.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1.0], 101)


# --- 完整 run --------------------------------------------------------------------


def test_full_v1_run_produces_consistent_summary(golden: EvalDataset) -> None:
    detail = _run(MockAgent("v1_baseline"), golden)
    s = detail.summary
    assert (s.total_cases, s.passed_cases) == (30, 25)
    assert s.pass_rate == pytest.approx(25 / 30)
    latencies = [r.trace.latency_ms for r in detail.results]
    assert s.p50_latency_ms == pytest.approx(percentile(latencies, 50))
    assert s.p95_latency_ms == pytest.approx(percentile(latencies, 95))
    assert s.total_cost_usd == pytest.approx(
        math.fsum(r.cost.total_cost_usd for r in detail.results)
    )
    assert s.projected_monthly_cost_100k == pytest.approx(s.projected_monthly_cost_10k * 10)
    assert [r.case_id for r in detail.results] == [c.id for c in golden.cases]
    assert (s.version_tag, s.model_name, s.dataset_name) == (
        "v1_baseline",
        MOCK_MODEL_NAME,
        "golden_30",
    )


def test_runs_are_reproducible(golden: EvalDataset) -> None:
    assert _run(MockAgent("v3_regressed_costly"), golden) == _run(
        MockAgent("v3_regressed_costly"), golden
    )


def test_v3_costs_more_than_double_v1(golden: EvalDataset) -> None:
    v1 = _run(MockAgent("v1_baseline"), golden).summary
    v3 = _run(MockAgent("v3_regressed_costly"), golden).summary
    assert v3.total_cost_usd > 2 * v1.total_cost_usd
    assert v3.p95_latency_ms > v1.p95_latency_ms


def test_run_is_written_to_store(golden: EvalDataset, tmp_path: Path) -> None:
    db = tmp_path / "eval.sqlite3"
    with EvalStore(db) as store:
        detail = _run(MockAgent(), golden, store=store)
        with pytest.raises(RunAlreadyExistsError):
            _run(MockAgent(), golden, store=store)
    with EvalStore(db) as reopened:
        assert reopened.get_run("run-test") == detail


# --- 並發控制 ----------------------------------------------------------------------


class _ConcurrencyProbe(_WrappedMock):
    def __init__(self) -> None:
        super().__init__()
        self.in_flight = 0
        self.max_in_flight = 0

    async def arun_case(self, case: EvalCase) -> AgentTrace:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0.005)
            return self.inner.run_case(case)
        finally:
            self.in_flight -= 1


@pytest.mark.parametrize(("concurrency", "expected"), [(None, 5), (1, 1), (8, 8), (100, 30)])
def test_semaphore_limits_in_flight_cases(
    golden: EvalDataset, concurrency: int | None, expected: int
) -> None:
    probe = _ConcurrencyProbe()
    kwargs = {} if concurrency is None else {"concurrency": concurrency}
    detail = _run(probe, golden, **kwargs)
    assert probe.max_in_flight == expected
    assert detail.summary.passed_cases == 25


def test_concurrency_must_be_positive(golden: EvalDataset) -> None:
    with pytest.raises(ValueError, match="concurrency"):
        _run(MockAgent(), golden, concurrency=0)


# --- 單題例外隔離 ---------------------------------------------------------------------


class _FlakyTarget(_WrappedMock):
    def __init__(self, raise_in_async: set[str], raise_in_invoke: set[str]) -> None:
        super().__init__()
        self.raise_in_async = raise_in_async
        self.raise_in_invoke = raise_in_invoke

    async def arun_case(self, case: EvalCase) -> AgentTrace:
        if case.id in self.raise_in_async:
            raise RuntimeError(f"connection reset on {case.id}")
        return await super().arun_case(case)

    def invoke(self, request: AgentRequest) -> AgentTrace:
        if request.case_id in self.raise_in_invoke:
            raise TimeoutError("upstream timed out")
        return super().invoke(request)


def test_one_case_exception_does_not_stop_the_run(golden: EvalDataset) -> None:
    baseline = _run(MockAgent(), golden)
    flaky = _FlakyTarget(raise_in_async={"TOOL-001"}, raise_in_invoke={"JSON-002"})
    detail = _run(flaky, golden)

    assert detail.summary.total_cases == 30
    by_id = {r.case_id: r for r in detail.results}
    assert by_id["TOOL-001"].grade.execution_error == (
        "target 執行失敗：RuntimeError: connection reset on TOOL-001"
    )
    assert by_id["JSON-002"].grade.execution_error == (
        "target 執行失敗：TimeoutError: upstream timed out"
    )
    for cid in ("TOOL-001", "JSON-002"):
        assert not by_id[cid].grade.overall_pass
        assert by_id[cid].cost.total_cost_usd == 0
    # 其他 28 題結果與正常 run 完全相同
    for expected in baseline.results:
        if expected.case_id not in {"TOOL-001", "JSON-002"}:
            assert by_id[expected.case_id] == expected
    assert detail.summary.passed_cases == 23


class _WrongIdTarget(_WrappedMock):
    async def arun_case(self, case: EvalCase) -> AgentTrace:
        trace = await super().arun_case(case)
        if case.id == "TOOL-002":
            return trace.model_copy(update={"case_id": "TOOL-003"})
        return trace


def test_trace_for_wrong_case_is_recorded_as_error(golden: EvalDataset) -> None:
    detail = _run(_WrongIdTarget(), golden)
    result = next(r for r in detail.results if r.case_id == "TOOL-002")
    assert result.trace.error is not None and "不符" in result.trace.error
    assert not result.grade.overall_pass


class _ExplodingGrader(CaseGrader):
    def grade(self, case: EvalCase, trace: AgentTrace):  # type: ignore[override]
        if case.id == "HALU-002":
            raise RuntimeError("grader bug")
        return super().grade(case, trace)


def test_grader_exception_is_isolated(golden: EvalDataset) -> None:
    detail = _run(MockAgent(), golden, grader=_ExplodingGrader())
    result = next(r for r in detail.results if r.case_id == "HALU-002")
    assert result.grade.execution_error == "評分失敗：RuntimeError: grader bug"
    assert detail.summary.passed_cases == 24


class _OtherModelTarget(_WrappedMock):
    async def arun_case(self, case: EvalCase) -> AgentTrace:
        trace = await super().arun_case(case)
        if case.id == "EDGE-001":
            return trace.model_copy(update={"model_name": "unlisted-model"})
        return trace


def test_unpriced_trace_is_isolated(golden: EvalDataset) -> None:
    detail = _run(_OtherModelTarget(), golden)
    result = next(r for r in detail.results if r.case_id == "EDGE-001")
    assert result.cost.priced_as == "unpriced" and result.cost.total_cost_usd == 0
    assert result.grade.execution_error is not None
    assert result.grade.execution_error.startswith("計價失敗：UnknownModelError")
    assert detail.summary.total_cases == 30


class _CountingTarget(_WrappedMock):
    model_name = "unlisted-model"

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def arun_case(self, case: EvalCase) -> AgentTrace:
        self.calls += 1
        return await super().arun_case(case)


def test_unknown_target_model_fails_before_running(golden: EvalDataset) -> None:
    target = _CountingTarget()
    with pytest.raises(UnknownModelError):
        _run(target, golden)
    assert target.calls == 0
    conservative = _run(target, golden, price_book=PriceBook(unknown_model="conservative"))
    assert conservative.summary.total_cases == 30


# --- 命令列 -----------------------------------------------------------------------


def test_cli_runs_and_writes_database(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "cli.sqlite3"
    assert main(["--target", "v2_prompt_tuned", "--db", str(db), "--concurrency", "3"]) == 0
    out = capsys.readouterr().out
    assert "28/30" in out and "P95" in out and "10 萬次" in out
    with EvalStore(db) as store:
        runs = store.list_runs()
    assert len(runs) == 1 and runs[0].version_tag == "v2_prompt_tuned"
