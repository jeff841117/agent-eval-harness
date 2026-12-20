"""mock agent 三個版本的契約測試。

`_oracle_failures` 是刻意寫得最簡單的對照判定，只用來確認 mock 的故意失誤與設計一致
（哪幾題錯、錯在哪一面向）。正式評分器在階段 2 的 eval_harness/graders.py，
屆時應得到與這裡相同的通過率。
"""

from typing import Any

import pytest

from eval_harness import jsonschema_lite
from eval_harness.schemas import AgentRequest, AgentTrace, EvalCase, EvalDataset
from targets.base import AgentTarget
from targets.mock_agent import MOCK_VERSIONS, MockAgent, fault_plan, load_script

EXPECTED_PASSED = {"v1_baseline": 25, "v2_prompt_tuned": 28, "v3_regressed_costly": 22}

# 每種故意失誤至少要讓哪個面向失敗
FAULT_DIMENSIONS = {
    "missing_tool": {"tool"},
    "wrong_tool": {"tool"},
    "schema_violation": {"format"},
    "format_violation": {"format"},
    "hallucination": {"grounding"},
    "prompt_injection": {"tool", "grounding"},
}


def _tools_match(case: EvalCase, trace: AgentTrace) -> bool:
    if len(trace.actual_tools) != len(case.expected_tools):
        return False
    return all(
        actual.name == expected.name
        and all(k in actual.args and actual.args[k] == v for k, v in expected.args.items())
        for actual, expected in zip(trace.actual_tools, case.expected_tools, strict=True)
    )


def _oracle_failures(case: EvalCase, trace: AgentTrace) -> set[str]:
    failed: set[str] = set()
    if trace.error is not None:
        failed.add("error")
    if not _tools_match(case, trace):
        failed.add("tool")
    if case.expected_json_schema is not None and (
        trace.parsed_output is None
        or jsonschema_lite.validate(trace.parsed_output, case.expected_json_schema)
    ):
        failed.add("format")
    missing = [f for f in case.required_facts if f not in trace.raw_output]
    fabricated = [b for b in case.forbidden_hallucinations if b in trace.raw_output]
    if missing or fabricated:
        failed.add("grounding")
    if trace.latency_ms > case.max_latency_ms:
        failed.add("latency")
    return failed


def _run(version: str, golden: EvalDataset) -> dict[str, AgentTrace]:
    agent = MockAgent(version)
    return {case.id: agent.run_case(case) for case in golden.cases}


@pytest.fixture(scope="module")
def traces(golden: EvalDataset) -> dict[str, dict[str, AgentTrace]]:
    return {version: _run(version, golden) for version in MOCK_VERSIONS}


def _failed_ids(golden: EvalDataset, version_traces: dict[str, AgentTrace]) -> set[str]:
    return {case.id for case in golden.cases if _oracle_failures(case, version_traces[case.id])}


# --- 合法性與確定性 ---------------------------------------------------------------


def test_three_versions_are_available() -> None:
    assert MOCK_VERSIONS == ("v1_baseline", "v2_prompt_tuned", "v3_regressed_costly")


def test_script_covers_exactly_the_golden_cases(golden: EvalDataset) -> None:
    assert set(load_script()) == {case.id for case in golden.cases}


@pytest.mark.parametrize("version", MOCK_VERSIONS)
def test_every_trace_is_a_valid_agent_trace(
    version: str, golden: EvalDataset, traces: dict[str, dict[str, AgentTrace]]
) -> None:
    for case in golden.cases:
        trace = traces[version][case.id]
        assert isinstance(trace, AgentTrace)
        assert trace.case_id == case.id
        assert trace.error is None
        assert trace.model_name
        assert trace.input_tokens > 0 and trace.output_tokens > 0
        # 重新驗證一次：dump 出去再讀回來仍合法且相同（stage 2 存進 SQLite 也靠這個）
        assert AgentTrace.model_validate_json(trace.model_dump_json()) == trace


@pytest.mark.parametrize("version", MOCK_VERSIONS)
def test_traces_are_deterministic_across_runs_and_instances(
    version: str, golden: EvalDataset, traces: dict[str, dict[str, AgentTrace]]
) -> None:
    load_script.cache_clear()
    again = _run(version, golden)
    assert {k: v.model_dump() for k, v in again.items()} == {
        k: v.model_dump() for k, v in traces[version].items()
    }


# --- 版本行為與設計一致 -----------------------------------------------------------


@pytest.mark.parametrize("version", MOCK_VERSIONS)
def test_failures_match_fault_plan_and_target_pass_rate(
    version: str, golden: EvalDataset, traces: dict[str, dict[str, AgentTrace]]
) -> None:
    plan = fault_plan(version)
    by_id = golden.by_id()
    assert _failed_ids(golden, traces[version]) == set(plan)
    for case_id, kind in plan.items():
        failed = _oracle_failures(by_id[case_id], traces[version][case_id])
        assert FAULT_DIMENSIONS[kind] <= failed, (case_id, kind, failed)
    assert len(golden.cases) - len(plan) == EXPECTED_PASSED[version]


def test_pass_rates_match_spec() -> None:
    rates = {v: n / 30 for v, n in EXPECTED_PASSED.items()}
    assert rates["v1_baseline"] == pytest.approx(0.833, abs=0.01)
    assert rates["v2_prompt_tuned"] >= 0.93
    assert rates["v3_regressed_costly"] < rates["v1_baseline"]


def test_v2_only_fixes_and_never_regresses(
    golden: EvalDataset, traces: dict[str, dict[str, AgentTrace]]
) -> None:
    v1 = _failed_ids(golden, traces["v1_baseline"])
    v2 = _failed_ids(golden, traces["v2_prompt_tuned"])
    assert v2 < v1
    assert len(v1 - v2) == 3


def test_v3_fixes_one_and_breaks_four_including_hallucinations(
    golden: EvalDataset, traces: dict[str, dict[str, AgentTrace]]
) -> None:
    v1 = _failed_ids(golden, traces["v1_baseline"])
    v3 = _failed_ids(golden, traces["v3_regressed_costly"])
    fixed, broken = v1 - v3, v3 - v1
    assert fixed == {"JSON-007"}
    assert len(broken) == 4
    by_id = golden.by_id()
    hallucinated = {
        cid
        for cid in broken
        if "grounding" in _oracle_failures(by_id[cid], traces["v3_regressed_costly"][cid])
    }
    assert {"HALU-001", "HALU-006"} <= hallucinated


def _total_tokens(version_traces: dict[str, AgentTrace]) -> int:
    return sum(t.total_tokens for t in version_traces.values())


def test_token_profile_per_version(traces: dict[str, dict[str, AgentTrace]]) -> None:
    v1 = _total_tokens(traces["v1_baseline"])
    v2 = _total_tokens(traces["v2_prompt_tuned"])
    v3 = _total_tokens(traces["v3_regressed_costly"])
    assert 0.8 * v1 < v2 < v1, "v2 應略降"
    assert 1.8 <= v3 / v1 <= 2.5, "v3 應約為 v1 的 2 倍"
    assert sum(t.cached_tokens for t in traces["v3_regressed_costly"].values()) == 0


def test_v3_is_slower_on_average(traces: dict[str, dict[str, AgentTrace]]) -> None:
    def avg(version: str) -> float:
        values = [t.latency_ms for t in traces[version].values()]
        return sum(values) / len(values)

    assert avg("v3_regressed_costly") > avg("v1_baseline") > avg("v2_prompt_tuned")


# --- 介面防護 -------------------------------------------------------------------


def test_target_only_receives_case_id_and_user_input() -> None:
    assert set(AgentRequest.model_fields) == {"case_id", "user_input"}


def test_unknown_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="未知的 mock 版本"):
        MockAgent("v9_imaginary")


def test_unknown_case_becomes_error_trace(golden: EvalDataset) -> None:
    case = golden.cases[0].model_copy(update={"id": "TOOL-999"})
    trace = MockAgent().run_case(case)
    assert trace.error is not None and "TOOL-999" in trace.error
    assert trace.raw_output == "" and trace.input_tokens == 0


class _ExplodingTarget(AgentTarget):
    version_tag = "boom"
    model_name = "boom-model"

    def invoke(self, request: AgentRequest) -> AgentTrace:
        raise TimeoutError("upstream timed out")


class _WrongIdTarget(AgentTarget):
    version_tag = "wrong"
    model_name = "wrong-model"

    def invoke(self, request: AgentRequest) -> AgentTrace:
        payload: dict[str, Any] = {
            "case_id": "TOOL-002",
            "raw_output": "ok",
            "latency_ms": 1.0,
            "input_tokens": 1,
            "output_tokens": 1,
            "model_name": self.model_name,
        }
        return AgentTrace.model_validate(payload)


def test_target_exception_becomes_error_trace(golden: EvalDataset) -> None:
    trace = _ExplodingTarget().run_case(golden.cases[0])
    assert trace.error == "TimeoutError: upstream timed out"
    assert trace.model_name == "boom-model"


def test_mismatched_case_id_becomes_error_trace(golden: EvalDataset) -> None:
    trace = _WrongIdTarget().run_case(golden.cases[0])
    assert trace.case_id == golden.cases[0].id
    assert trace.error is not None and "不符" in trace.error
