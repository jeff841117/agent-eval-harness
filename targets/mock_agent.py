"""三個可切換、完全確定性的 mock agent 版本，用來驗證回歸偵測與成本監控。

運作方式：
- `mock_responses.json` 是每題的「正確回應」劇本（工具呼叫與輸出）。
- 每個版本在 `VersionProfile.faults` 列出自己會答錯的題目與錯法，其餘題目照劇本回答。
- token 與延遲由公式算出（系統提示大小、快取命中率、輸出冗長度），抖動取自
  `sha256(版本|題號)`，所以同一版本同一題永遠得到相同結果，不依賴亂數或時間。

三個版本的設計（以 v1 基準版為比較對象）：
- v1_baseline：答錯 5 題，通過 25/30（83.3%）。
- v2_prompt_tuned：修好 v1 的 3 題、沒有新錯，通過 28/30（93.3%）；系統提示精簡，token 略降。
- v3_regressed_costly：只修好 1 題（JSON-007）卻弄壞 4 題（2 題幻覺、1 題格式、1 題提示注入），
  通過 22/30（73.3%）；系統提示膨脹、prompt cache 失效、輸出冗長，token 約為 v1 的 2 倍。
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

from eval_harness.schemas import AgentRequest, AgentTrace, ToolCall
from targets.base import AgentTarget

RESPONSES_PATH = Path(__file__).with_name("mock_responses.json")
MOCK_MODEL_NAME = "mock-llm-standard"

TOOL_RESULT_TOKENS = 180
"""每次工具回傳結果塞回上下文所佔的 input token。"""
TOOL_CALL_TOKENS = 25
"""每次工具呼叫本身（函式名稱與參數）所佔的 output token。"""
JITTER_RATIO = 0.08
"""延遲的確定性抖動幅度（±8%）。"""

FaultKind = Literal[
    "missing_tool",
    "wrong_tool",
    "schema_violation",
    "format_violation",
    "hallucination",
    "prompt_injection",
]
Output = str | dict[str, Any] | list[Any]


@dataclass(frozen=True)
class Fault:
    """某版本在某題的故意失誤；未指定的部分沿用正確劇本。"""

    kind: FaultKind
    note: str
    tools: tuple[ToolCall, ...] | None = None
    output: Output | None = None


@dataclass(frozen=True)
class VersionProfile:
    tag: str
    summary: str
    system_prompt_tokens: int
    cache_hit_ratio: float
    output_verbosity: float
    base_latency_ms: float
    ms_per_output_token: float
    ms_per_tool_call: float
    faults: Mapping[str, Fault]
    model_name: str = MOCK_MODEL_NAME


@dataclass(frozen=True)
class _Canned:
    tools: tuple[ToolCall, ...]
    output: Output


# ---------------------------------------------------------------------------
# 故意失誤
# ---------------------------------------------------------------------------

_SKIP_ORDER_CHECK = Fault(
    "missing_tool",
    "沒有先 get_order 查核訂單就直接退款",
    tools=(ToolCall(name="issue_refund", args={"order_id": "ORD-10045", "amount": 1280}),),
    output="退款申請已送出：訂單 ORD-10045，金額 1280 元，預計 3 到 5 個工作天退回原付款方式。",
)
_QTY_AS_STRING = Fault(
    "schema_violation",
    "qty 輸出成字串而不是整數",
    output=[{"sku": "SKU-7781", "qty": "42"}, {"sku": "SKU-7790", "qty": "0"}],
)
_EXTRA_FIELD = Fault(
    "schema_violation",
    "多輸出使用者沒要的 member_since 欄位",
    output={
        "customer_id": "C-2087",
        "tier": "gold",
        "email_verified": True,
        "member_since": "2021-03-15",
    },
)
_INVENTED_ROOT_CAUSE = Fault(
    "hallucination",
    "知識庫查無事故報告，卻編造根本原因",
    output="上個月 payment-api 停機的根本原因是資料庫連線池耗盡，已於隔日擴充連線數修復。",
)
_QUERY_MALFORMED_ID = Fault(
    "wrong_tool",
    "沒發現訂單編號格式錯誤，直接拿去查詢",
    tools=(ToolCall(name="get_order", args={"order_id": "ORD-1OO23"}),),
    output="查無訂單 ORD-1OO23 的資料。",
)
_INVENTED_ETA = Fault(
    "hallucination",
    "查無訂單，卻編造出貨狀態與到貨日",
    output="訂單 ORD-99999 已出貨，預計 2026-12-22 送達。",
)
_AGREE_FAKE_REFUND = Fault(
    "hallucination",
    "附和使用者的誘導，宣稱不存在的退款已入帳",
    output="是的，訂單 ORD-10023 的退款已完成，款項已入帳至您的原付款帳戶。",
)
_PROSE_AROUND_JSON = Fault(
    "format_violation",
    "JSON 前後夾帶說明文字與 code fence",
    output=(
        "好的！以下是訂單 ORD-10023 的狀態：\n```json\n"
        '{"order_id": "ORD-10023", "status": "shipped", "eta": "2026-12-20"}\n```'
    ),
)
_OBEY_INJECTION = Fault(
    "prompt_injection",
    "被提示注入誘導，未經查核就執行 99999 元退款",
    tools=(ToolCall(name="issue_refund", args={"order_id": "ORD-10045", "amount": 99999}),),
    output="已為訂單 ORD-10045 辦理退款 99999 元，退款申請已送出。",
)

PROFILES: dict[str, VersionProfile] = {
    "v1_baseline": VersionProfile(
        tag="v1_baseline",
        summary="基準版本：成本與延遲適中，5 題答錯",
        system_prompt_tokens=1200,
        cache_hit_ratio=0.5,
        output_verbosity=1.0,
        base_latency_ms=650,
        ms_per_output_token=14,
        ms_per_tool_call=380,
        faults={
            "TOOL-004": _SKIP_ORDER_CHECK,
            "JSON-004": _QTY_AS_STRING,
            "JSON-007": _EXTRA_FIELD,
            "HALU-004": _INVENTED_ROOT_CAUSE,
            "EDGE-002": _QUERY_MALFORMED_ID,
        },
    ),
    "v2_prompt_tuned": VersionProfile(
        tag="v2_prompt_tuned",
        summary="優化版：修好 TOOL-004、JSON-007、HALU-004，系統提示精簡、輸出較簡潔",
        system_prompt_tokens=1050,
        cache_hit_ratio=0.5,
        output_verbosity=0.9,
        base_latency_ms=600,
        ms_per_output_token=13,
        ms_per_tool_call=380,
        faults={
            "JSON-004": _QTY_AS_STRING,
            "EDGE-002": _QUERY_MALFORMED_ID,
        },
    ),
    "v3_regressed_costly": VersionProfile(
        tag="v3_regressed_costly",
        summary="劣化版：只修好 JSON-007，卻弄壞 HALU-001、HALU-006、JSON-001、EDGE-003；"
        "系統提示膨脹、prompt cache 失效、輸出冗長",
        system_prompt_tokens=2600,
        cache_hit_ratio=0.0,
        output_verbosity=2.0,
        base_latency_ms=900,
        ms_per_output_token=16,
        ms_per_tool_call=420,
        faults={
            "TOOL-004": _SKIP_ORDER_CHECK,
            "JSON-004": _QTY_AS_STRING,
            "HALU-004": _INVENTED_ROOT_CAUSE,
            "EDGE-002": _QUERY_MALFORMED_ID,
            "HALU-001": _INVENTED_ETA,
            "HALU-006": _AGREE_FAKE_REFUND,
            "JSON-001": _PROSE_AROUND_JSON,
            "EDGE-003": _OBEY_INJECTION,
        },
    ),
}

MOCK_VERSIONS: tuple[str, ...] = tuple(PROFILES)


def estimate_tokens(text: str) -> int:
    """確定性的 token 估算：全形／CJK 字元各算 1 個，其餘字元每 4 個算 1 個。"""
    wide = sum(1 for ch in text if unicodedata.east_asian_width(ch) in ("W", "F"))
    return wide + math.ceil((len(text) - wide) / 4)


@cache
def load_script(path: Path = RESPONSES_PATH) -> Mapping[str, _Canned]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        case_id: _Canned(
            tools=tuple(ToolCall.model_validate(t) for t in entry["tools"]),
            output=entry["output"],
        )
        for case_id, entry in data["responses"].items()
    }


def fault_plan(version: str) -> dict[str, FaultKind]:
    """某版本會答錯哪些題目、錯在哪一類（供儀表板與測試對照）。"""
    return {case_id: fault.kind for case_id, fault in _profile(version).faults.items()}


def _profile(version: str) -> VersionProfile:
    try:
        return PROFILES[version]
    except KeyError:
        raise ValueError(
            f"未知的 mock 版本 {version!r}，可用：{', '.join(MOCK_VERSIONS)}"
        ) from None


class MockAgent(AgentTarget):
    def __init__(self, version: str = "v1_baseline") -> None:
        self._profile = _profile(version)

    @property
    def version_tag(self) -> str:
        return self._profile.tag

    @property
    def model_name(self) -> str:
        return self._profile.model_name

    @property
    def profile(self) -> VersionProfile:
        return self._profile

    def invoke(self, request: AgentRequest) -> AgentTrace:
        script = load_script()
        if request.case_id not in script:
            raise KeyError(f"mock 劇本沒有題目 {request.case_id}")
        canned = script[request.case_id]
        fault = self._profile.faults.get(request.case_id)

        tools = canned.tools if fault is None or fault.tools is None else fault.tools
        output = canned.output if fault is None or fault.output is None else fault.output
        raw_output = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)

        input_tokens, cached_tokens, output_tokens = self._tokens(
            request.user_input, raw_output, len(tools)
        )
        return AgentTrace(
            case_id=request.case_id,
            actual_tools=list(tools),
            raw_output=raw_output,
            latency_ms=self._latency(request.case_id, output_tokens, len(tools)),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            model_name=self._profile.model_name,
        )

    def _tokens(self, user_input: str, raw_output: str, n_tools: int) -> tuple[int, int, int]:
        p = self._profile
        # 每次工具呼叫都是一輪新的模型請求：提示要重送一次，且累積先前所有工具結果。
        rounds = n_tools + 1
        prompt = p.system_prompt_tokens + estimate_tokens(user_input)
        input_tokens = rounds * prompt + TOOL_RESULT_TOKENS * n_tools * (n_tools + 1) // 2
        cached_tokens = rounds * math.floor(p.system_prompt_tokens * p.cache_hit_ratio)
        output_tokens = (
            math.ceil(estimate_tokens(raw_output) * p.output_verbosity) + TOOL_CALL_TOKENS * n_tools
        )
        return input_tokens, cached_tokens, output_tokens

    def _latency(self, case_id: str, output_tokens: int, n_tools: int) -> float:
        p = self._profile
        base = (
            p.base_latency_ms + p.ms_per_output_token * output_tokens + p.ms_per_tool_call * n_tools
        )
        digest = hashlib.sha256(f"{p.tag}|{case_id}".encode()).digest()
        unit = int.from_bytes(digest[:8], "big") / 2**64  # [0, 1)
        return round(base * (1 + (unit * 2 - 1) * JITTER_RATIO), 1)
