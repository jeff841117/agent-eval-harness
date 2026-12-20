"""範例：把 OpenAI（Chat Completions + function calling）接成受測 target。

    pip install openai
    export OPENAI_API_KEY=...

結構與 `examples/claude_agent.py` 相同，差在 SDK 的欄位：
- 工具定義是 `{"type": "function", "function": {"name", "description", "parameters"}}`。
- 工具參數是 JSON 字串（`tool_call.function.arguments`），要自己解析；解析失敗也照實記錄。
- `usage.prompt_tokens` 已經包含快取，快取部分在 `usage.prompt_tokens_details.cached_tokens`。
- `response.model` 會回傳帶日期的快照名稱，對不上費率表，所以 trace 一律記建構時給的模型名稱。

本檔依 OpenAI Python SDK 的 Chat Completions 介面撰寫，只用假 client 驗證過轉換邏輯；
接上前請以實際使用的 SDK 版本確認欄位。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from eval_harness.schemas import AgentRequest, AgentTrace, ToolCall
from targets.base import AgentTarget

Toolbox = Callable[[str, dict[str, Any]], Any]


class OpenAIAgentTarget(AgentTarget):
    def __init__(
        self,
        *,
        version_tag: str,
        model: str,
        tools: Sequence[Mapping[str, Any]],
        toolbox: Toolbox,
        system: str = "",
        max_rounds: int = 8,
        client: Any = None,
    ) -> None:
        if client is None:
            from openai import OpenAI  # 延後匯入：沒裝 SDK 也能匯入這個模組

            client = OpenAI()
        self._client = client
        self._version_tag = version_tag
        self._model = model
        self._tools = [dict(tool) for tool in tools]
        self._toolbox = toolbox
        self._system = system
        self._max_rounds = max_rounds

    @property
    def version_tag(self) -> str:
        return self._version_tag

    @property
    def model_name(self) -> str:
        return self._model

    def invoke(self, request: AgentRequest) -> AgentTrace:
        started = time.perf_counter()
        messages: list[dict[str, Any]] = []
        if self._system:
            messages.append({"role": "system", "content": self._system})
        messages.append({"role": "user", "content": request.user_input})
        calls: list[ToolCall] = []
        input_tokens = cached_tokens = output_tokens = 0

        for _ in range(self._max_rounds):
            response = self._client.chat.completions.create(
                model=self._model, messages=messages, tools=self._tools
            )
            usage = response.usage
            details = getattr(usage, "prompt_tokens_details", None)
            input_tokens += usage.prompt_tokens  # 已包含快取
            cached_tokens += (getattr(details, "cached_tokens", None) or 0) if details else 0
            output_tokens += usage.completion_tokens

            message = response.choices[0].message
            tool_calls = list(message.tool_calls or [])
            if not tool_calls:
                return AgentTrace(
                    case_id=request.case_id,
                    actual_tools=calls,
                    raw_output=message.content or "",
                    latency_ms=round((time.perf_counter() - started) * 1000, 1),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cached_tokens=cached_tokens,
                    model_name=self._model,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in tool_calls
                    ],
                }
            )
            for call in tool_calls:
                messages.append(self._run_tool(call, calls))

        raise RuntimeError(f"超過 {self._max_rounds} 輪工具呼叫仍未結束")

    def _run_tool(self, call: Any, calls: list[ToolCall]) -> dict[str, Any]:
        name, raw = call.function.name, call.function.arguments or "{}"
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("工具參數必須是 JSON 物件")
        except ValueError as exc:
            # 模型產生了不合法的參數：照實記錄，評分器會判定參數不符
            calls.append(ToolCall(name=name, args={"_invalid_arguments": raw}))
            return {"role": "tool", "tool_call_id": call.id, "content": f"參數不是合法 JSON：{exc}"}
        calls.append(ToolCall(name=name, args=args))
        try:
            result = self._toolbox(name, args)
        except Exception as exc:
            result = f"{type(exc).__name__}: {exc}"
        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        return {"role": "tool", "tool_call_id": call.id, "content": content}
