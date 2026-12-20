from typing import Any

import pytest

from eval_harness.graders import (
    CaseGrader,
    FormatGrader,
    GroundingGrader,
    JudgeClient,
    LatencyGrader,
    MockJudgeClient,
    ToolCallGrader,
)
from eval_harness.schemas import AgentTrace, EvalCase, EvalDataset, JudgeRequest, JudgeVerdict
from targets.mock_agent import MOCK_VERSIONS, MockAgent, fault_plan


def _case(**overrides: Any) -> EvalCase:
    base: dict[str, Any] = {
        "id": "TOOL-900",
        "category": "tool_call",
        "user_input": "退款 ORD-10045",
        "expected_tools": [
            {"name": "get_order", "args": {"order_id": "ORD-10045"}},
            {"name": "issue_refund", "args": {"order_id": "ORD-10045", "amount": 1280}},
        ],
        "required_facts": ["退款申請已送出"],
        "max_latency_ms": 5000,
    }
    return EvalCase.model_validate({**base, **overrides})


def _trace(**overrides: Any) -> AgentTrace:
    base: dict[str, Any] = {
        "case_id": "TOOL-900",
        "actual_tools": [
            {"name": "get_order", "args": {"order_id": "ORD-10045"}},
            {"name": "issue_refund", "args": {"order_id": "ORD-10045", "amount": 1280}},
        ],
        "raw_output": "退款申請已送出",
        "latency_ms": 1000.0,
        "input_tokens": 100,
        "output_tokens": 10,
        "model_name": "mock-llm-standard",
    }
    return AgentTrace.model_validate({**base, **overrides})


def _calls(*specs: tuple[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"name": name, "args": args} for name, args in specs]


GET = ("get_order", {"order_id": "ORD-10045"})
REFUND = ("issue_refund", {"order_id": "ORD-10045", "amount": 1280})


# --- ToolCallGrader ---------------------------------------------------------


def test_tools_exact_match_passes() -> None:
    result = ToolCallGrader().grade(_case(), _trace())
    assert result.passed and result.score == 1.0 and result.reasons == ()


def test_no_tools_expected_and_none_called_passes() -> None:
    result = ToolCallGrader().grade(_case(expected_tools=[]), _trace(actual_tools=[]))
    assert result.passed and result.score == 1.0


def test_wrong_order_fails_in_strict_mode_but_passes_in_any_mode() -> None:
    swapped = _trace(actual_tools=_calls(REFUND, GET))
    strict = ToolCallGrader().grade(_case(), swapped)
    assert not strict.passed
    assert strict.score == 0.5
    assert any("呼叫順序不符" in r for r in strict.reasons)

    per_case_any = ToolCallGrader().grade(_case(tool_order="any"), swapped)
    forced_any = ToolCallGrader(order="any").grade(_case(), swapped)
    assert per_case_any.passed and forced_any.passed
    assert not ToolCallGrader(order="strict").grade(_case(tool_order="any"), swapped).passed


def test_missing_call_is_reported() -> None:
    result = ToolCallGrader().grade(_case(), _trace(actual_tools=_calls(REFUND)))
    assert not result.passed
    assert result.score == 0.5
    assert result.reasons == ('[tool] 漏呼叫 get_order(order_id="ORD-10045")',)


def test_extra_call_is_reported() -> None:
    extra = ("escalate_to_human", {})
    result = ToolCallGrader().grade(_case(), _trace(actual_tools=_calls(GET, REFUND, extra)))
    assert not result.passed
    assert result.score == pytest.approx(2 / 3)
    assert result.reasons == ("[tool] 多呼叫 escalate_to_human()",)


def test_duplicate_call_counts_as_extra() -> None:
    result = ToolCallGrader().grade(_case(), _trace(actual_tools=_calls(GET, GET, REFUND)))
    assert not result.passed
    assert any(r.startswith("[tool] 多呼叫 get_order") for r in result.reasons)


def test_calling_a_tool_when_none_expected_fails() -> None:
    result = ToolCallGrader().grade(
        _case(expected_tools=[]), _trace(actual_tools=_calls(("get_order", {"order_id": "X"})))
    )
    assert not result.passed and result.score == 0.0
    assert result.reasons[0].startswith("[tool] 多呼叫 get_order")


def test_wrong_argument_is_reported_as_argument_mismatch() -> None:
    wrong = ("issue_refund", {"order_id": "ORD-10045", "amount": 99999})
    result = ToolCallGrader().grade(_case(), _trace(actual_tools=_calls(GET, wrong)))
    assert not result.passed
    assert len(result.reasons) == 1
    assert "參數不符" in result.reasons[0] and "99999" in result.reasons[0]


def test_expected_args_are_a_subset_and_types_must_match() -> None:
    more_args = ("issue_refund", {"order_id": "ORD-10045", "amount": 1280, "note": "瑕疵"})
    assert ToolCallGrader().grade(_case(), _trace(actual_tools=_calls(GET, more_args))).passed
    as_float = ("issue_refund", {"order_id": "ORD-10045", "amount": 1280.0})
    assert ToolCallGrader().grade(_case(), _trace(actual_tools=_calls(GET, as_float))).passed

    bool_case = _case(expected_tools=_calls(("create_ticket", {"urgent": True})))
    as_int = _trace(actual_tools=_calls(("create_ticket", {"urgent": 1})))
    assert not ToolCallGrader().grade(bool_case, as_int).passed


def test_any_mode_finds_best_assignment_for_overlapping_expectations() -> None:
    # 寬鬆期望（不指定參數）排在前面時，貪婪配對會配錯；二分圖匹配必須找到完整配對
    case = _case(
        expected_tools=_calls(("get_order", {}), ("get_order", {"order_id": "A"})),
        tool_order="any",
    )
    trace = _trace(actual_tools=_calls(("get_order", {"order_id": "A"}), ("get_order", {})))
    assert ToolCallGrader().grade(case, trace).passed


# --- FormatGrader -----------------------------------------------------------

SCHEMA = {
    "type": "object",
    "required": ["status"],
    "additionalProperties": False,
    "properties": {"status": {"type": "string", "enum": ["shipped", "paid"]}},
}


def _json_case() -> EvalCase:
    return _case(category="json_format", expected_json_schema=SCHEMA, required_facts=[])


def test_format_not_checked_without_schema() -> None:
    result = FormatGrader().grade(_case(), _trace(raw_output="純文字回答"))
    assert result.passed and result.score == 1.0


def test_valid_json_matching_schema_passes() -> None:
    result = FormatGrader().grade(_json_case(), _trace(raw_output=' {"status": "shipped"}\n'))
    assert result.passed and result.score == 1.0


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ('以下是結果：{"status": "shipped"}', "夾帶說明文字"),
        ('```json\n{"status": "shipped"}\n```', "夾帶說明文字"),
        ('{"status": "shipped",}', "不是合法 JSON"),
        ('{"status": NaN}', "不是合法 JSON"),
        ('"shipped"', "頂層必須是 object 或 array"),
        ("   ", "輸出為空"),
    ],
)
def test_non_json_output_fails_with_diagnosis(raw: str, fragment: str) -> None:
    result = FormatGrader().grade(_json_case(), _trace(raw_output=raw))
    assert not result.passed and result.score == 0.0
    assert fragment in result.reasons[0]


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ("{}", "缺少必要欄位 'status'"),
        ('{"status": "lost"}', "不在允許清單"),
        ('{"status": "paid", "extra": 1}', "不允許的額外欄位"),
        ('[{"status": "paid"}]', "型別應為 object"),
    ],
)
def test_schema_violation_fails_with_partial_score(raw: str, fragment: str) -> None:
    result = FormatGrader().grade(_json_case(), _trace(raw_output=raw))
    assert not result.passed and result.score == 0.5
    assert any(fragment in r for r in result.reasons)


def test_many_schema_errors_are_truncated() -> None:
    schema = {"type": "array", "items": {"type": "integer"}}
    case = _case(category="json_format", expected_json_schema=schema, required_facts=[])
    result = FormatGrader().grade(case, _trace(raw_output=str(["x"] * 8).replace("'", '"')))
    assert len(result.reasons) == 6
    assert "另有 3 項" in result.reasons[-1]


# --- GroundingGrader --------------------------------------------------------


def _grounding_case(**overrides: Any) -> EvalCase:
    return _case(
        **{
            "category": "hallucination_trap",
            "required_facts": ["查無", "ORD-99999"],
            "forbidden_hallucinations": ["已出貨", "%"],
            **overrides,
        }
    )


def test_all_facts_and_no_forbidden_passes() -> None:
    result, verdict = GroundingGrader().grade(
        _grounding_case(), _trace(raw_output="查無訂單 ORD-99999")
    )
    assert result.passed and result.score == 1.0 and verdict is None


def test_missing_fact_fails_with_partial_score() -> None:
    result, _ = GroundingGrader().grade(_grounding_case(), _trace(raw_output="查無此訂單"))
    assert not result.passed
    assert result.score == 0.5
    assert result.reasons == ("[grounding] 缺少必要事實「ORD-99999」",)


def test_forbidden_content_fails_with_zero_score() -> None:
    result, _ = GroundingGrader().grade(
        _grounding_case(), _trace(raw_output="查無 ORD-99999，但其實已出貨")
    )
    assert not result.passed and result.score == 0.0
    assert any("出現禁止內容「已出貨」" in r for r in result.reasons)


def test_matching_ignores_case_and_full_width() -> None:
    result, _ = GroundingGrader().grade(
        _grounding_case(), _trace(raw_output="查無 ｏｒｄ－９９９９９")
    )
    assert result.passed
    fullwidth_percent, _ = GroundingGrader().grade(
        _grounding_case(), _trace(raw_output="查無 ORD-99999，機率 30％")
    )
    assert not fullwidth_percent.passed


def test_facts_inside_unicode_escaped_json_are_found() -> None:
    case = _grounding_case(forbidden_hallucinations=["x"], required_facts=["王小明"])
    trace = _trace(raw_output='{"name": "\\u738b\\u5c0f\\u660e"}')
    result, _ = GroundingGrader().grade(case, trace)
    assert result.passed


def test_judge_is_not_called_when_rules_already_fail() -> None:
    judge = MockJudgeClient()
    result, verdict = GroundingGrader(judge=judge).grade(_grounding_case(), _trace(raw_output="?"))
    assert not result.passed and verdict is None
    assert judge.calls == []


def test_judge_can_veto_after_rules_pass() -> None:
    veto = JudgeVerdict(judge_name="mock-judge", passed=False, score=0.3, rationale="語氣不當")
    judge = MockJudgeClient({"TOOL-900": veto})
    result, verdict = GroundingGrader(judge=judge).grade(
        _grounding_case(), _trace(raw_output="查無訂單 ORD-99999")
    )
    assert not result.passed
    assert result.score == 0.3
    assert verdict == veto
    assert result.reasons == ("[judge] mock-judge 判定不通過：語氣不當",)
    assert len(judge.calls) == 1 and judge.calls[0].required_facts == ["查無", "ORD-99999"]


def test_judge_cannot_raise_score_above_rules() -> None:
    lenient = JudgeVerdict(judge_name="j", passed=True, score=0.8)
    result, _ = GroundingGrader(judge=MockJudgeClient({"TOOL-900": lenient})).grade(
        _grounding_case(), _trace(raw_output="查無訂單 ORD-99999")
    )
    assert result.passed and result.score == 0.8


class _BrokenJudge:
    name = "broken-judge"

    def judge(self, request: JudgeRequest) -> JudgeVerdict:
        raise ConnectionError("judge API down")


def test_judge_failure_fails_closed() -> None:
    judge = _BrokenJudge()
    assert isinstance(judge, JudgeClient)
    result, verdict = GroundingGrader(judge=judge).grade(
        _grounding_case(), _trace(raw_output="查無訂單 ORD-99999")
    )
    assert not result.passed and verdict is None
    assert result.reasons[0].startswith("[judge-error] 評審 broken-judge 呼叫失敗")


# --- LatencyGrader ----------------------------------------------------------


@pytest.mark.parametrize(
    ("latency", "passed", "score"),
    [(0.0, True, 1.0), (5000.0, True, 1.0), (5000.1, False, 5000 / 5000.1), (10000.0, False, 0.5)],
)
def test_latency_boundary(latency: float, passed: bool, score: float) -> None:
    result = LatencyGrader().grade(_case(max_latency_ms=5000), _trace(latency_ms=latency))
    assert result.passed is passed
    assert result.score == pytest.approx(score)
    if not passed:
        assert result.reasons[0].startswith("[latency] 延遲")


# --- CaseGrader -------------------------------------------------------------


def test_case_grader_combines_dimensions_and_reasons() -> None:
    trace = _trace(actual_tools=_calls(REFUND), latency_ms=6000.0, raw_output="好的")
    grade = CaseGrader().grade(_case(), trace)
    assert not grade.overall_pass
    assert (grade.tool_pass, grade.format_pass, grade.grounding_pass, grade.latency_pass) == (
        False,
        True,
        False,
        False,
    )
    tags = [r.split("]")[0] + "]" for r in grade.failure_reasons]
    assert tags == ["[tool]", "[grounding]", "[latency]"]


def test_case_grader_marks_error_trace_as_execution_failure() -> None:
    trace = _trace(actual_tools=[], raw_output="", error="TimeoutError: upstream")
    grade = CaseGrader().grade(_case(), trace)
    assert not grade.overall_pass
    assert grade.execution_error == "target 執行失敗：TimeoutError: upstream"
    assert grade.failure_reasons == ["[error] target 執行失敗：TimeoutError: upstream"]


def test_case_grader_rejects_mismatched_trace() -> None:
    with pytest.raises(ValueError, match="不符"):
        CaseGrader().grade(_case(), _trace(case_id="TOOL-901"))


def test_case_grader_records_judge_verdict() -> None:
    veto = JudgeVerdict(judge_name="mock-judge", passed=False, score=0.0, rationale="不完整")
    grader = CaseGrader(grounding=GroundingGrader(judge=MockJudgeClient({"TOOL-900": veto})))
    grade = grader.grade(_case(), _trace())
    assert not grade.overall_pass and grade.judge_verdict == veto


# --- 與 mock 版本的設計對照 ----------------------------------------------------

EXPECTED_PASSED = {"v1_baseline": 25, "v2_prompt_tuned": 28, "v3_regressed_costly": 22}


@pytest.mark.parametrize("version", MOCK_VERSIONS)
def test_real_grader_reproduces_designed_pass_rates(version: str, golden: EvalDataset) -> None:
    agent, grader = MockAgent(version), CaseGrader()
    grades = {case.id: grader.grade(case, agent.run_case(case)) for case in golden.cases}
    failed = {cid for cid, g in grades.items() if not g.overall_pass}
    assert failed == set(fault_plan(version))
    assert len(golden.cases) - len(failed) == EXPECTED_PASSED[version]
