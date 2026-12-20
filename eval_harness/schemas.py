"""評測核心資料模型（Pydantic v2，全部 strict + extra="forbid" + frozen）。

分層約定：
- `EvalCase` / `EvalDataset`：題目與期望，只給評分器看。
- `AgentRequest`：真正送給受測 agent 的內容，只有題目 ID 與使用者輸入，不含任何期望答案。
- `AgentTrace`：agent 一次執行的完整紀錄（工具、輸出、延遲、token）。
- `GradeResult`：評分結果。四個分項以確定性規則判定；LLM 評審（`JudgeVerdict`）只能在規則
  通過後追加否決，結果另存於 `judge_verdict`，不能把規則判定的失敗改成通過。
- `CostBreakdown`：單題成本明細（快取 token 以折扣價計）。
- `CaseResult` / `RunSummary` / `RunDetail`：單題結果、一次 run 的彙總與完整明細，
  數值之間的關係在模型內強制一致。
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    StringConstraints,
    field_validator,
    model_validator,
)

from eval_harness import jsonschema_lite

MONTHLY_VOLUME_10K = 10_000
MONTHLY_VOLUME_100K = 100_000
"""`projected_monthly_cost_10k` / `_100k` 假設的每月任務量。"""

CaseCategory = Literal["tool_call", "json_format", "hallucination_trap", "edge_case"]
CASE_CATEGORIES: tuple[str, ...] = ("tool_call", "json_format", "hallucination_trap", "edge_case")

NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]
CaseId = Annotated[str, StringConstraints(pattern=r"^[A-Z]+-\d{3}$")]
ToolName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]
Score = Annotated[float, Field(ge=0.0, le=1.0)]
Ratio = Annotated[float, Field(ge=0.0, le=1.0)]
ToolOrder = Literal["strict", "any"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)


def _reject_constant(token: str) -> Any:
    raise ValueError(f"非標準 JSON 常數：{token}")


_LONE_SURROGATE = re.compile("[" + chr(0xD800) + "-" + chr(0xDFFF) + "]")
REPLACEMENT_CHAR = "\N{REPLACEMENT CHARACTER}"


def scrub_surrogates(value: Any) -> Any:
    """把字串（含巢狀 dict / list 的鍵與值）裡的單獨代理字元（U+D800～U+DFFF）換成 U+FFFD。

    模型輸出或 JSON 裡的 `\\ud800` 這類跳脫會解碼成單獨代理字元；它們無法編碼成 UTF-8，
    不處理的話整次 run 會在寫入資料庫時失敗。
    """
    if isinstance(value, str):
        return _LONE_SURROGATE.sub(REPLACEMENT_CHAR, value)
    if isinstance(value, dict):
        return {scrub_surrogates(k): scrub_surrogates(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_surrogates(v) for v in value]
    return value


def parse_json_output(raw_output: str) -> dict[str, Any] | list[Any] | None:
    """嚴格解析：整段輸出（去除前後空白）必須是單一 JSON object 或 array，否則回傳 None。

    前後夾帶說明文字、markdown code fence、NaN/Infinity 都視為不合規。
    解析出的字串若含單獨代理字元，會換成 U+FFFD（見 `scrub_surrogates`）。
    """
    try:
        value = json.loads(raw_output.strip(), parse_constant=_reject_constant)
    except ValueError:
        return None
    return scrub_surrogates(value) if isinstance(value, dict | list) else None


# ---------------------------------------------------------------------------
# 題目
# ---------------------------------------------------------------------------


class ToolCall(StrictModel):
    """一次工具呼叫。用在期望值時，`args` 是「必須相符的參數子集」。"""

    name: ToolName
    args: dict[str, JsonValue] = Field(default_factory=dict)


class EvalCase(StrictModel):
    id: CaseId
    category: CaseCategory
    description: str = Field(default="", description="這題在測什麼，給人看的說明")
    user_input: str
    expected_tools: list[ToolCall] = Field(description="應呼叫的工具；空陣列代表不應呼叫任何工具")
    tool_order: ToolOrder = Field(
        default="strict",
        description="strict：呼叫順序必須與 expected_tools 相同；any：順序不拘",
    )
    expected_json_schema: dict[str, Any] | None = Field(
        default=None, description="輸出必須符合的 JSON Schema（jsonschema_lite 子集）"
    )
    required_facts: list[NonEmptyStr] = Field(
        default_factory=list, description="輸出中必須出現的字串（全部）"
    )
    forbidden_hallucinations: list[NonEmptyStr] = Field(
        default_factory=list, description="輸出中不得出現的字串（任一出現即判定幻覺）"
    )
    max_latency_ms: PositiveInt

    @field_validator("expected_json_schema")
    @classmethod
    def _schema_is_supported(cls, schema: dict[str, Any] | None) -> dict[str, Any] | None:
        if schema is not None:
            errors = jsonschema_lite.check_schema(schema)
            if errors:
                raise ValueError("expected_json_schema 不合法：" + "；".join(errors))
        return schema

    @model_validator(mode="after")
    def _category_rules(self) -> Self:
        if self.category != "edge_case" and not self.user_input.strip():
            raise ValueError("只有 edge_case 可以使用空白的 user_input")
        if self.category == "json_format" and self.expected_json_schema is None:
            raise ValueError("json_format 題目必須提供 expected_json_schema")
        if self.category == "hallucination_trap" and not self.forbidden_hallucinations:
            raise ValueError("hallucination_trap 題目必須列出 forbidden_hallucinations")
        if not self.required_facts and self.expected_json_schema is None:
            raise ValueError("required_facts 與 expected_json_schema 至少要有一項作為判定依據")
        conflicts = [
            f"{fact!r} 含 {bad!r}"
            for fact in self.required_facts
            for bad in self.forbidden_hallucinations
            if bad in fact
        ]
        if conflicts:
            raise ValueError(
                "required_facts 與 forbidden_hallucinations 互相矛盾：" + "、".join(conflicts)
            )
        return self


class EvalDataset(StrictModel):
    name: NonEmptyStr
    version: NonEmptyStr
    description: str = ""
    tool_catalog: list[ToolName] = Field(min_length=1, description="受測 agent 可用的工具清單")
    cases: list[EvalCase] = Field(min_length=1)

    @model_validator(mode="after")
    def _integrity(self) -> Self:
        if len(set(self.tool_catalog)) != len(self.tool_catalog):
            raise ValueError("tool_catalog 有重複的工具名稱")
        duplicates = sorted(cid for cid, n in Counter(c.id for c in self.cases).items() if n > 1)
        if duplicates:
            raise ValueError(f"題目 ID 重複：{duplicates}")
        catalog = set(self.tool_catalog)
        unknown = sorted(
            {
                f"{c.id}:{t.name}"
                for c in self.cases
                for t in c.expected_tools
                if t.name not in catalog
            }
        )
        if unknown:
            raise ValueError(f"expected_tools 使用了 tool_catalog 以外的工具：{unknown}")
        return self

    def by_id(self) -> dict[str, EvalCase]:
        return {case.id: case for case in self.cases}


def load_dataset(path: str | Path) -> EvalDataset:
    """讀取並驗證資料集檔案；任何格式或完整性問題都會丟出 ValidationError。"""
    return EvalDataset.model_validate_json(Path(path).read_bytes())


# ---------------------------------------------------------------------------
# 執行紀錄
# ---------------------------------------------------------------------------


class AgentRequest(StrictModel):
    """送進受測 agent 的唯一內容：刻意不含期望答案，避免 target 偷看。"""

    case_id: CaseId
    user_input: str


class AgentTrace(StrictModel):
    case_id: CaseId
    actual_tools: list[ToolCall] = Field(default_factory=list)
    raw_output: str
    parsed_output: dict[str, JsonValue] | list[JsonValue] | None = Field(
        default=None,
        description="raw_output 的嚴格 JSON 解析結果；未提供時自動由 raw_output 推導",
    )
    latency_ms: NonNegativeFloat
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    cached_tokens: NonNegativeInt = 0
    model_name: NonEmptyStr
    error: NonEmptyStr | None = None

    @model_validator(mode="before")
    @classmethod
    def _derive_parsed_output(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and "parsed_output" not in data
            and isinstance(data.get("raw_output"), str)
        ):
            data = {**data, "parsed_output": parse_json_output(data["raw_output"])}
        return data

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.cached_tokens > self.input_tokens:
            raise ValueError("cached_tokens 不可大於 input_tokens")
        if self.parsed_output != parse_json_output(self.raw_output):
            raise ValueError("parsed_output 必須等於 raw_output 的嚴格 JSON 解析結果")
        return self

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ---------------------------------------------------------------------------
# 評分與彙總
# ---------------------------------------------------------------------------


class JudgeRequest(StrictModel):
    """送給 LLM 評審的內容。評審屬於評分層，可以看到期望答案。"""

    case_id: CaseId
    category: CaseCategory
    user_input: str
    raw_output: str
    required_facts: list[str]
    forbidden_hallucinations: list[str]


class JudgeVerdict(StrictModel):
    judge_name: NonEmptyStr
    passed: bool
    score: Score
    rationale: str = ""


class GradeResult(StrictModel):
    """單題評分結果：四個分項各有 0~1 分數與通過判定。

    - `execution_error`：target 執行失敗或評分流程出錯時的訊息；有值時整題不通過。
    - `judge_verdict`：LLM 評審的原始判定（有啟用時才有）。評審只在規則判定 grounding 通過後
      才會被呼叫，且只能否決，所以評審不通過時 `grounding_pass` 必為 False。
    """

    case_id: CaseId
    tool_score: Score
    format_score: Score
    grounding_score: Score
    latency_score: Score
    tool_pass: bool
    format_pass: bool
    grounding_pass: bool
    latency_pass: bool
    overall_pass: bool
    failure_reasons: list[NonEmptyStr] = Field(default_factory=list)
    execution_error: NonEmptyStr | None = None
    judge_verdict: JudgeVerdict | None = None

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        expected = (
            self.tool_pass
            and self.format_pass
            and self.grounding_pass
            and self.latency_pass
            and self.execution_error is None
        )
        if self.overall_pass != expected:
            raise ValueError("overall_pass 必須等於四個分項判定全部通過且沒有 execution_error")
        if self.overall_pass and self.failure_reasons:
            raise ValueError("通過的題目不應有 failure_reasons")
        if not self.overall_pass and not self.failure_reasons:
            raise ValueError("未通過的題目必須說明 failure_reasons")
        if self.judge_verdict is not None and not self.judge_verdict.passed and self.grounding_pass:
            raise ValueError("評審判定不通過時，grounding_pass 不可為 True")
        return self


class CostBreakdown(StrictModel):
    """單題成本明細（USD）。`cached_tokens` 是 input 的一部分，以快取價計費。"""

    model_name: NonEmptyStr
    priced_as: NonEmptyStr = Field(description="實際採用的費率項目；保守預設時與 model_name 不同")
    is_fallback: bool
    uncached_input_tokens: NonNegativeInt
    cached_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    input_cost_usd: NonNegativeFloat
    cached_input_cost_usd: NonNegativeFloat
    output_cost_usd: NonNegativeFloat
    cache_savings_usd: NonNegativeFloat = Field(
        description="快取 token 若以一般 input 價計會多付的金額"
    )
    total_cost_usd: NonNegativeFloat

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        parts = self.input_cost_usd + self.cached_input_cost_usd + self.output_cost_usd
        if not _close(self.total_cost_usd, parts):
            raise ValueError("total_cost_usd 必須等於三項成本之和")
        return self

    @property
    def input_tokens(self) -> int:
        return self.uncached_input_tokens + self.cached_tokens


class CaseResult(StrictModel):
    case_id: CaseId
    category: CaseCategory
    trace: AgentTrace
    grade: GradeResult
    cost: CostBreakdown

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if not (self.case_id == self.trace.case_id == self.grade.case_id):
            raise ValueError("case_id、trace.case_id、grade.case_id 必須一致")
        if self.trace.error is not None and self.grade.overall_pass:
            raise ValueError("執行失敗的題目不可判定為通過")
        if (
            self.cost.model_name != self.trace.model_name
            or self.cost.input_tokens != self.trace.input_tokens
            or self.cost.cached_tokens != self.trace.cached_tokens
            or self.cost.output_tokens != self.trace.output_tokens
        ):
            raise ValueError("cost 的模型與 token 數必須與 trace 一致")
        return self


class RunSummary(StrictModel):
    run_id: NonEmptyStr
    version_tag: NonEmptyStr
    model_name: NonEmptyStr
    dataset_name: NonEmptyStr
    dataset_version: NonEmptyStr
    created_at: AwareDatetime
    total_cases: PositiveInt
    passed_cases: NonNegativeInt
    pass_rate: Ratio
    avg_latency_ms: NonNegativeFloat
    p50_latency_ms: NonNegativeFloat
    p95_latency_ms: NonNegativeFloat
    total_input_tokens: NonNegativeInt
    total_output_tokens: NonNegativeInt
    total_cached_tokens: NonNegativeInt
    total_cost_usd: NonNegativeFloat
    cost_per_task_usd: NonNegativeFloat
    projected_monthly_cost_10k: NonNegativeFloat = Field(
        description=f"以每月 {MONTHLY_VOLUME_10K:,} 次任務推估的月成本（USD）"
    )
    projected_monthly_cost_100k: NonNegativeFloat = Field(
        description=f"以每月 {MONTHLY_VOLUME_100K:,} 次任務推估的月成本（USD）"
    )

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        if self.passed_cases > self.total_cases:
            raise ValueError("passed_cases 不可大於 total_cases")
        if not _close(self.pass_rate, self.passed_cases / self.total_cases):
            raise ValueError("pass_rate 必須等於 passed_cases / total_cases")
        if self.total_cached_tokens > self.total_input_tokens:
            raise ValueError("total_cached_tokens 不可大於 total_input_tokens")
        if self.p50_latency_ms > self.p95_latency_ms:
            raise ValueError("p50_latency_ms 不可大於 p95_latency_ms")
        if not _close(self.cost_per_task_usd, self.total_cost_usd / self.total_cases):
            raise ValueError("cost_per_task_usd 必須等於 total_cost_usd / total_cases")
        for field_name, volume in (
            ("projected_monthly_cost_10k", MONTHLY_VOLUME_10K),
            ("projected_monthly_cost_100k", MONTHLY_VOLUME_100K),
        ):
            if not _close(getattr(self, field_name), self.cost_per_task_usd * volume):
                raise ValueError(f"{field_name} 必須等於 cost_per_task_usd × {volume}")
        return self


class RunDetail(StrictModel):
    """一次 run 的彙總與逐題結果；彙總數字必須能由逐題結果重算出來。"""

    summary: RunSummary
    results: list[CaseResult]

    @model_validator(mode="after")
    def _consistency(self) -> Self:
        s, results = self.summary, self.results
        ids = [r.case_id for r in results]
        if len(set(ids)) != len(ids):
            raise ValueError("results 中有重複的 case_id")
        if len(results) != s.total_cases:
            raise ValueError("results 筆數必須等於 summary.total_cases")
        if sum(r.grade.overall_pass for r in results) != s.passed_cases:
            raise ValueError("通過題數與 summary.passed_cases 不符")
        totals = (
            sum(r.trace.input_tokens for r in results),
            sum(r.trace.output_tokens for r in results),
            sum(r.trace.cached_tokens for r in results),
        )
        if totals != (s.total_input_tokens, s.total_output_tokens, s.total_cached_tokens):
            raise ValueError("token 總數與 summary 不符")
        if not _close(sum(r.cost.total_cost_usd for r in results), s.total_cost_usd):
            raise ValueError("成本總和與 summary.total_cost_usd 不符")
        return self


__all__ = [
    "CASE_CATEGORIES",
    "MONTHLY_VOLUME_10K",
    "MONTHLY_VOLUME_100K",
    "AgentRequest",
    "AgentTrace",
    "CaseCategory",
    "CaseResult",
    "CostBreakdown",
    "EvalCase",
    "EvalDataset",
    "GradeResult",
    "JudgeRequest",
    "JudgeVerdict",
    "RunDetail",
    "RunSummary",
    "ToolCall",
    "ToolOrder",
    "load_dataset",
    "parse_json_output",
    "scrub_surrogates",
]
