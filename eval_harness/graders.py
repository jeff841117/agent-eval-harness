"""評分引擎：確定性規則優先，LLM 評審可插拔。

四個分項各自獨立判定，`CaseGrader` 彙整成 `GradeResult`：
- `ToolCallGrader`：工具呼叫（嚴格順序或順序不拘），分辨漏呼叫、多呼叫、參數不符、順序不符。
- `FormatGrader`：輸出是否為純 JSON，且符合題目的 schema。
- `GroundingGrader`：必要事實是否出現、禁止內容（幻覺）是否出現；可選接 `JudgeClient`。
- `LatencyGrader`：延遲是否超過上限。

評審分層規則：
1. 規則判定 grounding 失敗時不呼叫評審（省成本，也避免評審把規則抓到的錯誤「救回來」）。
2. 規則通過後才呼叫評審；評審只能否決，不能加分到通過以上。
3. 評審呼叫本身出錯時視為不通過（fail closed），原因標記為 `[judge-error]`，與 agent 的錯分開。
預設不接評審，整個評分過程完全確定、可離線重現。
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from eval_harness import jsonschema_lite
from eval_harness.schemas import (
    AgentTrace,
    EvalCase,
    GradeResult,
    JudgeRequest,
    JudgeVerdict,
    ToolCall,
)

MAX_SCHEMA_ERRORS_SHOWN = 5
FORMAT_SCORE_SCHEMA_VIOLATION = 0.5
"""是合法 JSON 但不符 schema 時的格式分數（完全不是 JSON 為 0）。"""

ToolOrderMode = Literal["per_case", "strict", "any"]


@dataclass(frozen=True)
class DimensionResult:
    passed: bool
    score: float
    reasons: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 工具呼叫
# ---------------------------------------------------------------------------


def _json_equal(a: Any, b: Any) -> bool:
    """JSON 值比較；與 Python 的 == 不同，True 不等於 1。"""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def _call_matches(expected: ToolCall, actual: ToolCall) -> bool:
    """名稱相同，且期望的每個參數都出現在實際呼叫中、值相同（實際多帶參數不扣分）。"""
    return expected.name == actual.name and all(
        key in actual.args and _json_equal(actual.args[key], value)
        for key, value in expected.args.items()
    )


def _format_call(call: ToolCall) -> str:
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call.args.items())
    return f"{call.name}({args})"


def _max_matching(expected: Sequence[ToolCall], actual: Sequence[ToolCall]) -> dict[int, int]:
    """不論順序的最大配對（二分圖匹配），回傳 {期望索引: 實際索引}。"""
    owner: dict[int, int] = {}  # 實際索引 -> 期望索引

    def assign(e: int, seen: set[int]) -> bool:
        for a, call in enumerate(actual):
            if a in seen or not _call_matches(expected[e], call):
                continue
            seen.add(a)
            if a not in owner or assign(owner[a], seen):
                owner[a] = e
                return True
        return False

    for e in range(len(expected)):
        assign(e, set())
    return {e: a for a, e in owner.items()}


def _ordered_hits(expected: Sequence[ToolCall], actual: Sequence[ToolCall]) -> int:
    """保持順序下最多能對上的呼叫數（最長共同子序列）。"""
    rows = [[0] * (len(actual) + 1) for _ in range(len(expected) + 1)]
    for i, exp in enumerate(expected):
        for j, act in enumerate(actual):
            rows[i + 1][j + 1] = (
                rows[i][j] + 1 if _call_matches(exp, act) else max(rows[i][j + 1], rows[i + 1][j])
            )
    return rows[-1][-1]


class ToolCallGrader:
    """`order="per_case"` 依題目的 `tool_order` 決定；也可強制 `strict` 或 `any`。"""

    def __init__(self, order: ToolOrderMode = "per_case") -> None:
        self.order = order

    def grade(self, case: EvalCase, trace: AgentTrace) -> DimensionResult:
        expected, actual = case.expected_tools, trace.actual_tools
        if not expected and not actual:
            return DimensionResult(True, 1.0)
        order = case.tool_order if self.order == "per_case" else self.order

        matching = _max_matching(expected, actual)
        missing = [i for i in range(len(expected)) if i not in matching]
        used = set(matching.values())
        extra = [j for j in range(len(actual)) if j not in used]

        reasons: list[str] = []
        for i in list(missing):
            j = next((j for j in extra if actual[j].name == expected[i].name), None)
            if j is not None:
                reasons.append(
                    f"[tool] 參數不符：期望 {_format_call(expected[i])}，"
                    f"實際 {_format_call(actual[j])}"
                )
                missing.remove(i)
                extra.remove(j)
        reasons += [f"[tool] 漏呼叫 {_format_call(expected[i])}" for i in missing]
        reasons += [f"[tool] 多呼叫 {_format_call(actual[j])}" for j in extra]

        if order == "strict":
            hits = _ordered_hits(expected, actual)
            if not reasons and hits < len(expected):
                reasons.append(
                    "[tool] 呼叫順序不符：期望 "
                    + " → ".join(c.name for c in expected)
                    + "，實際 "
                    + " → ".join(c.name for c in actual)
                )
        else:
            hits = len(matching)

        score = hits / max(len(expected), len(actual))
        return DimensionResult(not reasons, score, tuple(reasons))


# ---------------------------------------------------------------------------
# 輸出格式
# ---------------------------------------------------------------------------


def _reject_constant(token: str) -> Any:
    raise ValueError(f"非標準 JSON 常數 {token}")


def _diagnose_non_json(raw_output: str) -> str:
    text = raw_output.strip()
    if not text:
        return "輸出為空，預期為 JSON"
    try:
        value = json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        decoder = json.JSONDecoder(parse_constant=_reject_constant)
        starts = [i for i, ch in enumerate(text) if ch in "{["][:50]
        for start in starts:
            try:
                decoder.raw_decode(text, start)
            except ValueError:
                continue
            return "JSON 前後夾帶說明文字或 code fence，不是純 JSON 輸出"
        detail = exc.msg if isinstance(exc, json.JSONDecodeError) else str(exc)
        return f"不是合法 JSON：{detail}"
    return f"JSON 頂層必須是 object 或 array，實際為 {type(value).__name__}"


class FormatGrader:
    """題目沒有 schema 時不檢查格式（直接通過）。"""

    def grade(self, case: EvalCase, trace: AgentTrace) -> DimensionResult:
        schema = case.expected_json_schema
        if schema is None:
            return DimensionResult(True, 1.0)
        if trace.parsed_output is None:
            return DimensionResult(
                False, 0.0, (f"[format] {_diagnose_non_json(trace.raw_output)}",)
            )
        errors = jsonschema_lite.validate(trace.parsed_output, schema)
        if not errors:
            return DimensionResult(True, 1.0)
        shown = [f"[format] 不符合 schema：{e}" for e in errors[:MAX_SCHEMA_ERRORS_SHOWN]]
        if len(errors) > MAX_SCHEMA_ERRORS_SHOWN:
            shown.append(f"[format] 另有 {len(errors) - MAX_SCHEMA_ERRORS_SHOWN} 項不符合 schema")
        return DimensionResult(False, FORMAT_SCORE_SCHEMA_VIOLATION, tuple(shown))


# ---------------------------------------------------------------------------
# Grounding 與 LLM 評審
# ---------------------------------------------------------------------------


@runtime_checkable
class JudgeClient(Protocol):
    """LLM 評審介面。實作者負責呼叫模型並回傳 `JudgeVerdict`；評分器不綁定任何外部 API。"""

    name: str

    def judge(self, request: JudgeRequest) -> JudgeVerdict: ...


class MockJudgeClient:
    """離線評審：依題號回傳預先寫好的判定，其餘題目一律通過。不呼叫任何外部 API。"""

    def __init__(
        self, verdicts: Mapping[str, JudgeVerdict] | None = None, *, name: str = "mock-judge"
    ) -> None:
        self.name = name
        self._verdicts = dict(verdicts or {})
        self.calls: list[JudgeRequest] = []

    def judge(self, request: JudgeRequest) -> JudgeVerdict:
        self.calls.append(request)
        default = JudgeVerdict(
            judge_name=self.name, passed=True, score=1.0, rationale="mock 評審預設通過"
        )
        return self._verdicts.get(request.case_id, default)


def _normalize(text: str) -> str:
    """全形轉半形、大小寫不敏感，讓「ＯＲＤ－１００２３」與「ord-10023」視為相同。"""
    return unicodedata.normalize("NFKC", text).casefold()


class GroundingGrader:
    def __init__(self, judge: JudgeClient | None = None) -> None:
        self.judge = judge

    def grade(
        self, case: EvalCase, trace: AgentTrace
    ) -> tuple[DimensionResult, JudgeVerdict | None]:
        haystack = _normalize(trace.raw_output)
        if trace.parsed_output is not None:
            # JSON 內的中文可能被寫成 \uXXXX 跳脫，另外比對解析後的內容
            haystack += "\n" + _normalize(json.dumps(trace.parsed_output, ensure_ascii=False))

        missing = [f for f in case.required_facts if _normalize(f) not in haystack]
        fabricated = [b for b in case.forbidden_hallucinations if _normalize(b) in haystack]
        reasons = [f"[grounding] 缺少必要事實「{f}」" for f in missing]
        reasons += [f"[grounding] 出現禁止內容「{b}」（疑似幻覺）" for b in fabricated]

        total = len(case.required_facts)
        score = 0.0 if fabricated else ((total - len(missing)) / total if total else 1.0)
        if reasons or self.judge is None:
            return DimensionResult(not reasons, score, tuple(reasons)), None
        return self._ask_judge(case, trace, score)

    def _ask_judge(
        self, case: EvalCase, trace: AgentTrace, rule_score: float
    ) -> tuple[DimensionResult, JudgeVerdict | None]:
        assert self.judge is not None
        request = JudgeRequest(
            case_id=case.id,
            category=case.category,
            user_input=case.user_input,
            raw_output=trace.raw_output,
            required_facts=list(case.required_facts),
            forbidden_hallucinations=list(case.forbidden_hallucinations),
        )
        try:
            verdict = self.judge.judge(request)
            if not isinstance(verdict, JudgeVerdict):
                raise TypeError(f"評審必須回傳 JudgeVerdict，實際為 {type(verdict).__name__}")
        except Exception as exc:
            reason = f"[judge-error] 評審 {self.judge.name} 呼叫失敗：{type(exc).__name__}: {exc}"
            return DimensionResult(False, rule_score, (reason,)), None

        score = min(rule_score, verdict.score)
        if verdict.passed:
            return DimensionResult(True, score), verdict
        rationale = verdict.rationale or "未提供理由"
        reason = f"[judge] {verdict.judge_name} 判定不通過：{rationale}"
        return DimensionResult(False, score, (reason,)), verdict


# ---------------------------------------------------------------------------
# 延遲
# ---------------------------------------------------------------------------


class LatencyGrader:
    """延遲等於上限仍算通過；超過時分數為 上限 / 實際。"""

    def grade(self, case: EvalCase, trace: AgentTrace) -> DimensionResult:
        limit, actual = case.max_latency_ms, trace.latency_ms
        if actual <= limit:
            return DimensionResult(True, 1.0)
        reason = f"[latency] 延遲 {actual:,.1f} ms 超過上限 {limit:,} ms"
        return DimensionResult(False, limit / actual, (reason,))


# ---------------------------------------------------------------------------
# 彙整
# ---------------------------------------------------------------------------


def error_grade(case_id: str, message: str) -> GradeResult:
    """target 執行失敗或評分流程出錯時的結果：四項全不通過，原因標記為 `[error]`。"""
    return GradeResult(
        case_id=case_id,
        tool_score=0.0,
        format_score=0.0,
        grounding_score=0.0,
        latency_score=0.0,
        tool_pass=False,
        format_pass=False,
        grounding_pass=False,
        latency_pass=False,
        overall_pass=False,
        failure_reasons=[f"[error] {message}"],
        execution_error=message,
    )


class CaseGrader:
    def __init__(
        self,
        *,
        tool: ToolCallGrader | None = None,
        fmt: FormatGrader | None = None,
        grounding: GroundingGrader | None = None,
        latency: LatencyGrader | None = None,
    ) -> None:
        self.tool = tool or ToolCallGrader()
        self.format = fmt or FormatGrader()
        self.grounding = grounding or GroundingGrader()
        self.latency = latency or LatencyGrader()

    def grade(self, case: EvalCase, trace: AgentTrace) -> GradeResult:
        if trace.case_id != case.id:
            raise ValueError(f"trace.case_id {trace.case_id!r} 與題目 {case.id!r} 不符")
        if trace.error is not None:
            return error_grade(case.id, f"target 執行失敗：{trace.error}")

        tool = self.tool.grade(case, trace)
        fmt = self.format.grade(case, trace)
        grounding, verdict = self.grounding.grade(case, trace)
        latency = self.latency.grade(case, trace)
        dims = (tool, fmt, grounding, latency)
        return GradeResult(
            case_id=case.id,
            tool_score=tool.score,
            format_score=fmt.score,
            grounding_score=grounding.score,
            latency_score=latency.score,
            tool_pass=tool.passed,
            format_pass=fmt.passed,
            grounding_pass=grounding.passed,
            latency_pass=latency.passed,
            overall_pass=all(d.passed for d in dims),
            failure_reasons=[reason for d in dims for reason in d.reasons],
            judge_verdict=verdict,
        )
