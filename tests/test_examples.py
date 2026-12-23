"""examples/：Claude / OpenAI 接入範例的轉換邏輯（以假 client 模擬 SDK 回應，完全離線）。

驗證 SDK 回應如何換算成 AgentTrace：工具呼叫、跨輪 token 加總、快取 token、實際回答的模型，
以及工具失敗、拒答、輪數上限等情況。不呼叫真的 API。
"""

import asyncio
import copy
import json
from types import SimpleNamespace
from typing import Any

import pytest

from eval_harness.graders import CaseGrader
from eval_harness.pricing import PriceBook
from eval_harness.runner import run_eval
from eval_harness.schemas import EvalCase, EvalDataset, ToolCall
from examples.claude_agent import (
    BLANK_INPUT_PLACEHOLDER,
    DEFAULT_FALLBACK_MODEL,
    DEFAULT_MODEL,
    FALLBACK_BETA,
    ClaudeAgentTarget,
)
from examples.openai_agent import OpenAIAgentTarget
from tests.conftest import ROOT, RUN_TIME

TOOLS = [
    {
        "name": "get_order",
        "description": "查詢訂單",
        "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}},
    }
]


class _Recorder:
    """假的 `messages.create`：依序回傳預先準備的回應，並記下每次送出的參數。"""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)


def _claude_client(responses: list[Any], *, beta: bool = True) -> tuple[Any, _Recorder]:
    recorder = _Recorder(responses)
    client = SimpleNamespace(messages=recorder)
    if beta:
        client.beta = SimpleNamespace(messages=recorder)
    return client, recorder


def _claude_msg(
    content: list[Any],
    stop: str,
    usage: tuple[int, int, int | None, int | None] = (100, 20, 0, 0),
    model: str = "claude-opus-5-5",
) -> Any:
    uncached, output, cache_read, cache_write = usage
    return SimpleNamespace(
        content=content,
        stop_reason=stop,
        model=model,
        usage=SimpleNamespace(
            input_tokens=uncached,
            output_tokens=output,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_write,
        ),
    )


def _tool_use(tool_id: str, call: ToolCall) -> Any:
    return SimpleNamespace(type="tool_use", id=tool_id, name=call.name, input=dict(call.args))


def _text(text: str) -> Any:
    return SimpleNamespace(type="text", text=text)


def _thinking() -> Any:
    return SimpleNamespace(type="thinking", thinking="", signature="sig")


@pytest.fixture
def case(golden: EvalDataset) -> EvalCase:
    return golden.by_id()["TOOL-001"]


def _claude(client: Any, toolbox: Any = None, **kwargs: Any) -> ClaudeAgentTarget:
    return ClaudeAgentTarget(
        version_tag="claude-test",
        tools=TOOLS,
        toolbox=toolbox
        or (lambda name, args: {"order_id": args.get("order_id"), "status": "已出貨"}),
        client=client,
        **kwargs,
    )


# --- Claude -------------------------------------------------------------------------


def test_claude_trace_records_calls_tokens_and_answer(case: EvalCase) -> None:
    expected = case.expected_tools[0]
    answer = "訂單 " + str(expected.args["order_id"]) + " 已出貨。"
    client, recorder = _claude_client(
        [
            _claude_msg([_thinking(), _tool_use("tu_1", expected)], "tool_use", (300, 40, 1200, 0)),
            _claude_msg([_text(answer)], "end_turn", (150, 60, 1200, 50)),
        ]
    )
    trace = _claude(client, system="你是客服助理").run_case(case)

    assert trace.error is None
    assert trace.actual_tools == [expected]
    assert trace.raw_output == answer
    assert trace.input_tokens == (300 + 1200) + (150 + 1200 + 50)  # 含快取讀寫
    assert trace.cached_tokens == 2400
    assert trace.output_tokens == 100
    assert trace.model_name == "claude-opus-5-5"

    first, second = recorder.calls
    assert first["model"] == "claude-opus-5-5"
    assert first["output_config"] == {"effort": "medium"}
    assert first["betas"] == [FALLBACK_BETA]
    assert first["fallbacks"] == [{"model": DEFAULT_FALLBACK_MODEL}]
    assert first["system"] == "你是客服助理"
    assert first["tools"] == TOOLS
    assert "tool_choice" not in first  # Opus 5.5 不接受強制工具呼叫
    # 第二輪：整段 assistant content（含 thinking）原樣送回，工具結果在同一則 user 訊息
    assistant, tool_results = second["messages"][1], second["messages"][2]
    assert assistant["role"] == "assistant" and assistant["content"][0].type == "thinking"
    assert tool_results["role"] == "user"
    [result] = tool_results["content"]
    assert result["tool_use_id"] == "tu_1"
    assert json.loads(result["content"])["status"] == "已出貨"
    assert "is_error" not in result

    grade = CaseGrader().grade(case, trace)
    assert grade.tool_pass  # 轉換後的 trace 可以直接交給評分器


def test_claude_without_fallback_uses_the_plain_endpoint(case: EvalCase) -> None:
    client, recorder = _claude_client([_claude_msg([_text("好")], "end_turn")], beta=False)
    trace = _claude(client, fallback_model=None).run_case(case)
    assert trace.error is None
    assert "betas" not in recorder.calls[0] and "fallbacks" not in recorder.calls[0]


def test_claude_answer_from_fallback_model_is_attributed_to_it(case: EvalCase) -> None:
    client, _ = _claude_client([_claude_msg([_text("好")], "end_turn", model="claude-opus-4-8")])
    assert _claude(client).run_case(case).model_name == "claude-opus-4-8"


def test_claude_refusal_is_graded_not_treated_as_crash(case: EvalCase) -> None:
    client, _ = _claude_client([_claude_msg([], "refusal")])
    trace = _claude(client).run_case(case)
    assert trace.error is None and trace.raw_output == ""
    assert not CaseGrader().grade(case, trace).overall_pass


def test_claude_tool_failure_is_reported_to_the_model(case: EvalCase) -> None:
    def broken(name: str, args: dict[str, Any]) -> Any:
        raise ConnectionError("staging API 無回應")

    client, recorder = _claude_client(
        [
            _claude_msg([_tool_use("tu_1", case.expected_tools[0])], "tool_use"),
            _claude_msg([_text("系統忙碌，請稍後再試")], "end_turn"),
        ]
    )
    trace = _claude(client, toolbox=broken).run_case(case)
    [result] = recorder.calls[1]["messages"][-1]["content"]
    assert result["is_error"] is True
    assert "staging API 無回應" in result["content"]
    assert trace.error is None and len(trace.actual_tools) == 1


def test_claude_pause_turn_is_resumed(case: EvalCase) -> None:
    client, recorder = _claude_client(
        [_claude_msg([_text("…")], "pause_turn"), _claude_msg([_text("完成")], "end_turn")]
    )
    trace = _claude(client).run_case(case)
    assert trace.raw_output == "完成"
    assert len(recorder.calls) == 2


def test_claude_round_limit_becomes_an_error_trace(case: EvalCase) -> None:
    loop = [
        _claude_msg([_tool_use(f"tu_{i}", case.expected_tools[0])], "tool_use") for i in range(3)
    ]
    client, _ = _claude_client(loop)
    trace = _claude(client, max_rounds=2).run_case(case)
    assert trace.error is not None and "超過 2 輪" in trace.error


def test_claude_blank_input_is_sent_as_placeholder(golden: EvalDataset) -> None:
    blank = next(c for c in golden.cases if not c.user_input.strip())
    client, recorder = _claude_client([_claude_msg([_text("請問需要什麼協助？")], "end_turn")])
    _claude(client).run_case(blank)
    assert recorder.calls[0]["messages"][0]["content"] == BLANK_INPUT_PLACEHOLDER


def test_claude_missing_cache_fields_count_as_zero(case: EvalCase) -> None:
    client, _ = _claude_client([_claude_msg([_text("好")], "end_turn", (100, 5, None, None))])
    trace = _claude(client).run_case(case)
    assert (trace.input_tokens, trace.cached_tokens) == (100, 0)


def test_claude_target_runs_through_the_harness_with_real_prices(golden: EvalDataset) -> None:
    case = golden.by_id()["TOOL-001"]
    one_case = golden.model_copy(update={"cases": [case]})
    client, _ = _claude_client(
        [
            _claude_msg([_tool_use("tu_1", case.expected_tools[0])], "tool_use", (2000, 50, 0, 0)),
            _claude_msg([_text("查到了")], "end_turn", (2100, 80, 0, 0)),
        ]
    )
    prices = PriceBook.from_json(ROOT / "examples" / "prices.example.json")
    detail = asyncio.run(
        run_eval(_claude(client), one_case, price_book=prices, run_id="claude", created_at=RUN_TIME)
    )
    [result] = detail.results
    assert result.cost.model_name == result.cost.priced_as == "claude-opus-5-5"
    expected_cost = (4100 * 4.0 + 130 * 20.0) / 1_000_000
    assert detail.summary.total_cost_usd == pytest.approx(expected_cost)


def test_case_answered_by_the_fallback_model_is_priced_as_that_model(golden: EvalDataset) -> None:
    case = golden.by_id()["TOOL-001"]
    one_case = golden.model_copy(update={"cases": [case]})
    usage = (1000, 50, 400, 0)
    client, _ = _claude_client(
        [_claude_msg([_text("查到了")], "end_turn", usage, model=DEFAULT_FALLBACK_MODEL)]
    )
    prices = PriceBook.from_json(ROOT / "examples" / "prices.example.json")

    detail = asyncio.run(
        run_eval(_claude(client), one_case, price_book=prices, run_id="fb", created_at=RUN_TIME)
    )

    [result] = detail.results
    assert result.grade.execution_error is None
    assert result.cost.priced_as == DEFAULT_FALLBACK_MODEL
    expected_cost = (1000 * 5.0 + 400 * 0.5 + 50 * 25.0) / 1_000_000
    assert detail.summary.total_cost_usd == pytest.approx(expected_cost)


@pytest.mark.parametrize("model", [DEFAULT_MODEL, DEFAULT_FALLBACK_MODEL])
def test_example_price_file_covers_every_default_model(model: str) -> None:
    book = PriceBook.from_json(ROOT / "examples" / "prices.example.json", include_defaults=False)
    assert model in book.models


# --- OpenAI -------------------------------------------------------------------------


def _openai_client(responses: list[Any]) -> tuple[Any, _Recorder]:
    recorder = _Recorder(responses)
    return SimpleNamespace(chat=SimpleNamespace(completions=recorder)), recorder


def _openai_resp(
    content: str | None, tool_calls: list[Any] | None, usage: tuple[int, int, int | None]
) -> Any:
    prompt, completion, cached = usage
    details = None if cached is None else SimpleNamespace(cached_tokens=cached)
    return SimpleNamespace(
        model="snapshot-2026-01-01",
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))],
        usage=SimpleNamespace(
            prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=details
        ),
    )


def _fn_call(call_id: str, name: str, arguments: str) -> Any:
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))


def _openai(client: Any) -> OpenAIAgentTarget:
    return OpenAIAgentTarget(
        version_tag="openai-test",
        model="example-model",
        tools=[{"type": "function", "function": {"name": "get_order", "parameters": {}}}],
        toolbox=lambda name, args: {"status": "已出貨"},
        client=client,
    )


def test_openai_trace_records_calls_and_cached_tokens(case: EvalCase) -> None:
    expected = case.expected_tools[0]
    client, recorder = _openai_client(
        [
            _openai_resp(
                None, [_fn_call("c1", expected.name, json.dumps(expected.args))], (900, 30, 600)
            ),
            _openai_resp("已出貨", None, (1000, 40, 600)),
        ]
    )
    trace = _openai(client).run_case(case)
    assert trace.actual_tools == [expected]
    assert (trace.input_tokens, trace.cached_tokens, trace.output_tokens) == (1900, 1200, 70)
    assert trace.model_name == "example-model"  # 不用帶日期的快照名稱，才對得上費率表
    tool_message = recorder.calls[1]["messages"][-1]
    assert tool_message == {"role": "tool", "tool_call_id": "c1", "content": '{"status": "已出貨"}'}
    assert CaseGrader().grade(case, trace).tool_pass


def test_openai_invalid_arguments_are_recorded_and_reported(case: EvalCase) -> None:
    client, recorder = _openai_client(
        [
            _openai_resp(None, [_fn_call("c1", "get_order", '{"order_id": ')], (100, 10, None)),
            _openai_resp("抱歉", None, (120, 10, None)),
        ]
    )
    trace = _openai(client).run_case(case)
    assert trace.actual_tools == [
        ToolCall(name="get_order", args={"_invalid_arguments": '{"order_id": '})
    ]
    assert "不是合法 JSON" in recorder.calls[1]["messages"][-1]["content"]
    assert trace.cached_tokens == 0
    assert not CaseGrader().grade(case, trace).tool_pass


def test_example_price_file_is_valid() -> None:
    book = PriceBook.from_json(ROOT / "examples" / "prices.example.json", include_defaults=False)
    _, price, fallback = book.price_for("claude-opus-5-5")
    assert not fallback
    assert (price.input_per_mtok, price.output_per_mtok, price.cached_input_per_mtok) == (
        4.0,
        20.0,
        0.2,
    )
