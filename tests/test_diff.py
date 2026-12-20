import asyncio
from typing import Any

import pytest
from pydantic import ValidationError

from eval_harness.diff import DiffReport, GatePolicy, GateResult, compare_runs, evaluate_gate
from eval_harness.pricing import DEFAULT_PRICES, ModelPrice, PriceBook
from eval_harness.runner import run_eval
from eval_harness.schemas import AgentRequest, AgentTrace, EvalDataset, RunDetail
from targets.base import AgentTarget
from targets.mock_agent import MOCK_MODEL_NAME, MockAgent
from tests.conftest import RUN_TIME

V1, V2, V3 = "v1_baseline", "v2_prompt_tuned", "v3_regressed_costly"


def _run(target: AgentTarget, dataset: EvalDataset, run_id: str, **kwargs: Any) -> RunDetail:
    return asyncio.run(run_eval(target, dataset, run_id=run_id, created_at=RUN_TIME, **kwargs))


def _failed_checks(gate: GateResult) -> set[str]:
    return {c.name for c in gate.checks if not c.passed}


# --- v1 vs v2 / v3 ----------------------------------------------------------------


def test_v1_to_v2_is_pure_improvement(mock_runs: dict[str, RunDetail]) -> None:
    report = compare_runs(mock_runs[V1], mock_runs[V2])
    assert report.regressed_cases == []
    assert report.fixed_cases == ["TOOL-004", "JSON-007", "HALU-004"]
    assert report.persistent_failures == ["JSON-004", "EDGE-002"]
    assert report.new_hallucination_cases == []
    assert report.pass_rate_delta == pytest.approx(0.1)
    assert report.cost_per_task_delta_pct is not None and report.cost_per_task_delta_pct < 0
    gate = evaluate_gate(report)
    assert gate.status == "PASS" and gate.reasons == []


def test_v1_to_v3_regressions_are_identified(mock_runs: dict[str, RunDetail]) -> None:
    report = compare_runs(mock_runs[V1], mock_runs[V3])
    assert sorted(report.regressed_cases) == ["EDGE-003", "HALU-001", "HALU-006", "JSON-001"]
    assert report.fixed_cases == ["JSON-007"]
    assert sorted(report.persistent_failures) == ["EDGE-002", "HALU-004", "JSON-004", "TOOL-004"]
    assert sorted(report.new_hallucination_cases) == ["EDGE-003", "HALU-001", "HALU-006"]
    by_id = {c.case_id: c for c in report.cases}
    assert by_id["JSON-001"].newly_failed == ["format"]
    assert by_id["EDGE-003"].newly_failed == ["tool", "grounding"]
    assert by_id["JSON-007"].newly_passed == ["format"]
    assert by_id["TOOL-001"].status == "stable_pass"


def test_v1_to_v3_gate_fails_on_accuracy_cost_and_hallucination(
    mock_runs: dict[str, RunDetail],
) -> None:
    report = compare_runs(mock_runs[V1], mock_runs[V3])
    gate = evaluate_gate(report)
    assert gate.status == "FAIL"
    assert _failed_checks(gate) == {"pass_rate", "cost_per_task", "hallucination"}
    assert report.cost_per_task_delta_pct is not None and report.cost_per_task_delta_pct > 200
    assert any("單次成本上升超過 15%" in r for r in gate.reasons)
    assert any("準確率下降超過 2 個百分點" in r for r in gate.reasons)


def test_metric_deltas_match_summaries(mock_runs: dict[str, RunDetail]) -> None:
    b, c = mock_runs[V1].summary, mock_runs[V3].summary
    report = compare_runs(mock_runs[V1], mock_runs[V3])
    assert report.pass_rate_delta == pytest.approx(c.pass_rate - b.pass_rate)
    assert report.avg_latency_delta_ms == pytest.approx(c.avg_latency_ms - b.avg_latency_ms)
    assert report.p95_latency_delta_ms == pytest.approx(c.p95_latency_ms - b.p95_latency_ms)
    assert report.cost_per_task_delta_pct == pytest.approx(
        (c.cost_per_task_usd - b.cost_per_task_usd) / b.cost_per_task_usd * 100
    )
    assert report.monthly_cost_delta_usd == pytest.approx(
        c.projected_monthly_cost_10k - b.projected_monthly_cost_10k
    )
    assert report.monthly_cost_delta_usd_100k == pytest.approx(report.monthly_cost_delta_usd * 10)


def test_comparing_a_run_with_itself_passes(mock_runs: dict[str, RunDetail]) -> None:
    report = compare_runs(mock_runs[V1], mock_runs[V1])
    assert report.regressed_cases == [] and report.fixed_cases == []
    assert len(report.persistent_failures) == 5
    assert report.pass_rate_delta == 0 and report.cost_per_task_delta_pct == 0
    assert evaluate_gate(report).passed


# --- 門檻邊界 -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def same(mock_runs: dict[str, RunDetail]) -> DiffReport:
    return compare_runs(mock_runs[V1], mock_runs[V1])


@pytest.mark.parametrize(
    ("update", "failed"),
    [
        ({"pass_rate_delta": -0.02}, set()),
        ({"pass_rate_delta": -0.0201}, {"pass_rate"}),
        ({"pass_rate_delta": 0.5}, set()),
        ({"cost_per_task_delta_pct": 15.0}, set()),
        ({"cost_per_task_delta_pct": 15.01}, {"cost_per_task"}),
        ({"cost_per_task_delta_pct": -80.0}, set()),
        ({"cost_per_task_delta_pct": None}, {"cost_per_task"}),
        ({"new_hallucination_cases": ["HALU-001"]}, {"hallucination"}),
        ({"same_dataset": False}, {"dataset"}),
    ],
)
def test_gate_thresholds(same: DiffReport, update: dict[str, Any], failed: set[str]) -> None:
    # model_copy 不重新驗證，可單獨調整某個指標來測門檻
    gate = evaluate_gate(same.model_copy(update=update))
    assert _failed_checks(gate) == failed
    assert gate.status == ("FAIL" if failed else "PASS")


def test_gate_policy_is_configurable(mock_runs: dict[str, RunDetail]) -> None:
    report = compare_runs(mock_runs[V1], mock_runs[V3])
    relaxed = GatePolicy(
        max_pass_rate_drop_pp=10.0,
        max_cost_per_task_increase_pct=300.0,
        fail_on_new_hallucination=False,
    )
    gate = evaluate_gate(report, relaxed)
    assert gate.passed
    assert "hallucination" not in {c.name for c in gate.checks}

    strict_latency = GatePolicy(
        max_pass_rate_drop_pp=100.0,
        max_cost_per_task_increase_pct=1000.0,
        fail_on_new_hallucination=False,
        max_p95_latency_increase_pct=20.0,
    )
    assert _failed_checks(evaluate_gate(report, strict_latency)) == {"p95_latency"}


@pytest.mark.parametrize(("factor", "passed"), [(1.15, True), (1.16, False)])
def test_cost_boundary_with_real_runs(
    golden: EvalDataset, mock_runs: dict[str, RunDetail], factor: float, passed: bool
) -> None:
    base = DEFAULT_PRICES[MOCK_MODEL_NAME]
    pricier = PriceBook(
        {
            MOCK_MODEL_NAME: ModelPrice(
                input_per_mtok=base.input_per_mtok * factor,
                output_per_mtok=base.output_per_mtok * factor,
                cached_input_per_mtok=base.cached_input_per_mtok * factor,
            )
        }
    )
    candidate = _run(MockAgent(V1), golden, f"pricier-{factor}", price_book=pricier)
    report = compare_runs(mock_runs[V1], candidate)
    assert report.cost_per_task_delta_pct == pytest.approx((factor - 1) * 100)
    assert evaluate_gate(report).passed is passed


def test_zero_cost_baseline_cannot_compute_increase(
    golden: EvalDataset, mock_runs: dict[str, RunDetail]
) -> None:
    free = PriceBook(
        {MOCK_MODEL_NAME: ModelPrice(input_per_mtok=0, output_per_mtok=0, cached_input_per_mtok=0)}
    )
    baseline = _run(MockAgent(V1), golden, "free", price_book=free)
    report = compare_runs(baseline, mock_runs[V1])
    assert report.cost_per_task_delta_pct is None
    assert "cost_per_task" in _failed_checks(evaluate_gate(report))
    assert compare_runs(baseline, baseline).cost_per_task_delta_pct == 0


# --- 特殊情況 --------------------------------------------------------------------------


class _TimeoutOn(AgentTarget):
    version_tag = "v1_timeout"
    model_name = MOCK_MODEL_NAME

    def __init__(self, case_id: str) -> None:
        self.case_id = case_id
        self.inner = MockAgent(V1)

    def invoke(self, request: AgentRequest) -> AgentTrace:
        if request.case_id == self.case_id:
            raise TimeoutError("upstream timed out")
        return self.inner.invoke(request)


def test_execution_error_is_a_regression_but_not_a_hallucination(
    golden: EvalDataset, mock_runs: dict[str, RunDetail]
) -> None:
    candidate = _run(_TimeoutOn("TOOL-001"), golden, "timeout")
    report = compare_runs(mock_runs[V1], candidate)
    assert report.regressed_cases == ["TOOL-001"]
    diff = report.cases[0]
    assert "grounding" in diff.newly_failed
    assert not diff.new_hallucination
    assert report.new_hallucination_cases == []


def test_different_datasets_are_flagged(
    golden: EvalDataset, mock_runs: dict[str, RunDetail]
) -> None:
    extra = golden.cases[0].model_copy(update={"id": "TOOL-099"})
    changed = golden.model_copy(update={"version": "2.0.0", "cases": [*golden.cases[1:], extra]})
    candidate = _run(MockAgent(V1), changed, "changed")
    report = compare_runs(mock_runs[V1], candidate)
    assert not report.same_dataset
    assert report.added_cases == ["TOOL-099"]
    assert report.removed_cases == ["TOOL-001"]
    assert [c.case_id for c in report.cases][-1] == "TOOL-001"
    gate = evaluate_gate(report)
    assert "dataset" in _failed_checks(gate)
    assert "dataset" not in {
        c.name for c in evaluate_gate(report, GatePolicy(require_same_dataset=False)).checks
    }


def test_report_lists_must_match_cases(mock_runs: dict[str, RunDetail]) -> None:
    data = compare_runs(mock_runs[V1], mock_runs[V3]).model_dump()
    data["regressed_cases"] = ["JSON-001"]
    with pytest.raises(ValidationError, match="regressed_cases"):
        DiffReport.model_validate(data)


def test_gate_status_must_match_checks(mock_runs: dict[str, RunDetail]) -> None:
    gate = evaluate_gate(compare_runs(mock_runs[V1], mock_runs[V3]))
    data = gate.model_dump()
    data["status"] = "PASS"
    with pytest.raises(ValidationError, match="status"):
        GateResult.model_validate(data)


def test_negative_thresholds_are_rejected() -> None:
    with pytest.raises(ValidationError):
        GatePolicy(max_pass_rate_drop_pp=-1)
