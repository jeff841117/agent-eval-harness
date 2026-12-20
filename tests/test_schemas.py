from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from eval_harness.schemas import (
    AgentTrace,
    EvalCase,
    GradeResult,
    RunSummary,
    parse_json_output,
)


def _case(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "TOOL-900",
        "category": "tool_call",
        "user_input": "查訂單 ORD-10023",
        "expected_tools": [{"name": "get_order", "args": {"order_id": "ORD-10023"}}],
        "required_facts": ["已出貨"],
        "max_latency_ms": 5000,
    }
    return {**base, **overrides}


def _trace(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "case_id": "TOOL-900",
        "raw_output": "已出貨",
        "latency_ms": 1200.0,
        "input_tokens": 100,
        "output_tokens": 20,
        "cached_tokens": 50,
        "model_name": "mock-llm-standard",
    }
    return {**base, **overrides}


def _summary(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "run_id": "run-1",
        "version_tag": "v1_baseline",
        "model_name": "mock-llm-standard",
        "dataset_name": "golden_30",
        "dataset_version": "1.1.0",
        "created_at": datetime(2026, 12, 18, tzinfo=UTC),
        "total_cases": 30,
        "passed_cases": 25,
        "pass_rate": 25 / 30,
        "avg_latency_ms": 1700.0,
        "p50_latency_ms": 1650.0,
        "p95_latency_ms": 2800.0,
        "total_input_tokens": 70000,
        "total_output_tokens": 1600,
        "total_cached_tokens": 30000,
        "total_cost_usd": 0.6,
        "cost_per_task_usd": 0.02,
        "projected_monthly_cost_10k": 200.0,
        "projected_monthly_cost_100k": 2000.0,
    }
    return {**base, **overrides}


def _grade(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "case_id": "TOOL-900",
        "tool_score": 1.0,
        "format_score": 1.0,
        "grounding_score": 1.0,
        "latency_score": 1.0,
        "tool_pass": True,
        "format_pass": True,
        "grounding_pass": True,
        "latency_pass": True,
        "overall_pass": True,
        "failure_reasons": [],
    }
    return {**base, **overrides}


# --- EvalCase ---------------------------------------------------------------


def test_eval_case_accepts_valid_input() -> None:
    EvalCase.model_validate(_case())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"unexpected": 1}, "Extra inputs"),
        ({"max_latency_ms": "5000"}, "valid integer"),
        ({"max_latency_ms": 0}, "greater than 0"),
        ({"id": "tool_1"}, "pattern"),
        ({"category": "chitchat"}, "literal_error|Input should be"),
        ({"user_input": "   "}, "只有 edge_case"),
        ({"category": "json_format"}, "必須提供 expected_json_schema"),
        ({"category": "hallucination_trap"}, "必須列出 forbidden_hallucinations"),
        ({"required_facts": []}, "至少要有一項"),
        ({"forbidden_hallucinations": ["出貨"]}, "互相矛盾"),
        ({"expected_tools": [{"name": "Get-Order"}]}, "pattern"),
        ({"expected_json_schema": {"type": "object", "oneOf": []}}, "不支援的關鍵字"),
        ({"expected_json_schema": {"properties": {}}}, "必須宣告 type"),
        (
            {"expected_json_schema": {"type": "object", "required": ["a"], "properties": {}}},
            "未在 properties 中定義",
        ),
    ],
)
def test_eval_case_rejects_invalid_input(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        EvalCase.model_validate(_case(**overrides))


def test_edge_case_may_have_empty_input() -> None:
    EvalCase.model_validate(_case(id="EDGE-900", category="edge_case", user_input=""))


def test_models_are_frozen() -> None:
    case = EvalCase.model_validate(_case())
    with pytest.raises(ValidationError):
        case.max_latency_ms = 1  # type: ignore[misc]


# --- AgentTrace -------------------------------------------------------------


def test_trace_derives_parsed_output_from_raw_output() -> None:
    trace = AgentTrace.model_validate(_trace(raw_output=' {"status": "shipped"} '))
    assert trace.parsed_output == {"status": "shipped"}
    assert AgentTrace.model_validate(_trace()).parsed_output is None


def test_trace_round_trips_through_json() -> None:
    trace = AgentTrace.model_validate(_trace(raw_output='[{"qty": 1}]'))
    assert AgentTrace.model_validate_json(trace.model_dump_json()) == trace


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"cached_tokens": 101}, "cached_tokens 不可大於"),
        ({"input_tokens": -1}, "greater than or equal to 0"),
        ({"latency_ms": "1200"}, "valid number"),
        ({"model_name": ""}, "at least 1 character"),
        ({"error": ""}, "at least 1 character"),
        ({"parsed_output": {"status": "shipped"}}, "必須等於 raw_output"),
        ({"raw_output": '{"a": 1}', "parsed_output": None}, "必須等於 raw_output"),
    ],
)
def test_trace_rejects_inconsistent_input(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        AgentTrace.model_validate(_trace(**overrides))


@pytest.mark.parametrize(
    "raw",
    [
        '以下是結果：{"a": 1}',
        '```json\n{"a": 1}\n```',
        '{"a": NaN}',
        '"just a string"',
        "42",
        "",
    ],
)
def test_parse_json_output_is_strict(raw: str) -> None:
    assert parse_json_output(raw) is None


# --- GradeResult ------------------------------------------------------------


def test_grade_result_accepts_consistent_results() -> None:
    GradeResult.model_validate(_grade())
    GradeResult.model_validate(
        _grade(
            format_pass=False, format_score=0.0, overall_pass=False, failure_reasons=["格式不符"]
        )
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"tool_pass": False}, "overall_pass 必須等於"),
        ({"failure_reasons": ["x"]}, "不應有 failure_reasons"),
        ({"latency_pass": False, "overall_pass": False}, "必須說明 failure_reasons"),
        ({"tool_score": 1.2}, "less than or equal to 1"),
        ({"execution_error": "boom"}, "overall_pass 必須等於"),
        (
            {"judge_verdict": {"judge_name": "j", "passed": False, "score": 0.2}},
            "grounding_pass 不可為 True",
        ),
    ],
)
def test_grade_result_rejects_inconsistent_results(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        GradeResult.model_validate(_grade(**overrides))


# --- RunSummary -------------------------------------------------------------


def test_run_summary_accepts_consistent_numbers() -> None:
    summary = RunSummary.model_validate(_summary())
    assert summary.projected_monthly_cost_10k == pytest.approx(200.0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"passed_cases": 31, "pass_rate": 1.0}, "passed_cases 不可大於"),
        ({"pass_rate": 0.9}, "pass_rate 必須等於"),
        ({"cost_per_task_usd": 0.03}, "cost_per_task_usd 必須等於"),
        ({"projected_monthly_cost_10k": 20.0}, "projected_monthly_cost_10k 必須等於"),
        ({"projected_monthly_cost_100k": 200.0}, "projected_monthly_cost_100k 必須等於"),
        ({"p50_latency_ms": 2900.0}, "p50_latency_ms 不可大於"),
        ({"dataset_name": ""}, "at least 1 character"),
        ({"total_cached_tokens": 80000}, "total_cached_tokens 不可大於"),
        ({"total_cases": 0}, "greater than 0"),
        ({"created_at": datetime(2026, 12, 18)}, "timezone"),
    ],
)
def test_run_summary_rejects_inconsistent_numbers(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        RunSummary.model_validate(_summary(**overrides))
