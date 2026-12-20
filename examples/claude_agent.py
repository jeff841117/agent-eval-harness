"""範例：把 Claude（Anthropic Messages API + 工具呼叫）接成受測 target。

    pip install anthropic
    ant auth login              # 或設定 ANTHROPIC_API_KEY

這個檔案示範如何實作 `targets.base.AgentTarget`：
- 手動 agent 迴圈：每一輪都記下工具呼叫與 token 用量，評測需要逐輪資料，
  所以不用 SDK 的 tool runner。
- 工具實際怎麼執行由呼叫端提供（staging API、沙箱或固定回應）；評測只看 agent 呼叫了什麼。
- token 換算：Anthropic 的 `usage.input_tokens` 不含快取；harness 的 `input_tokens` 含快取，
  `cached_tokens` 是其中以快取價計費的部分（`cache_read_input_tokens`）。
  寫入快取（`cache_creation_input_tokens`）實際以 1.25 倍計價，這裡當一般 input 計，會略為低估。
- 拒答備援（server-side fallbacks）預設開啟：模型拒答時 API 在同一次呼叫裡改用備援模型重跑。
  實際回答的模型（`response.model`）會記進 trace，並以該模型的費率計價，評測結果不會張冠李戴。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from eval_harness.schemas import AgentRequest, AgentTrace, ToolCall
from targets.base import AgentTarget

Toolbox = Callable[[str, dict[str, Any]], Any]
"""執行工具：收到工具名稱與參數，回傳結果（字串或可轉成 JSON 的物件）；失敗時丟出例外。"""

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_FALLBACK_MODEL = "claude-opus-4-8"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
BLANK_INPUT_PLACEHOLDER = "（使用者沒有輸入任何內容）"


class ClaudeAgentTarget(AgentTarget):
    def __init__(
        self,
        *,
        version_tag: str,
        tools: Sequence[Mapping[str, Any]],
        toolbox: Toolbox,
        system: str = "",
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        fallback_model: str | None = DEFAULT_FALLBACK_MODEL,
        max_rounds: int = 8,
        max_tokens: int = 16000,
        client: Any = None,
    ) -> None:
        """`tools` 是 Messages API 的工具定義（name / description / input_schema）。

        `effort` 是 Claude Opus 5.5 主要的品質／成本旋鈕（預設 medium）。
        不同 effort 可以當成不同版本評測，例如 `version_tag="claude-opus-5-5-high"`，
        讓 Gate 判斷提高 effort 換來的準確率值不值得。
        """
        if client is None:
            import anthropic  # 延後匯入：沒裝 SDK 也能匯入這個模組（測試用假 client）

            client = anthropic.Anthropic()
        self._client = client
        self._version_tag = version_tag
        self._tools = [dict(tool) for tool in tools]
        self._toolbox = toolbox
        self._system = system
        self._model = model
        self._effort = effort
        self._fallback_model = fallback_model
        self._max_rounds = max_rounds
        self._max_tokens = max_tokens

    @property
    def version_tag(self) -> str:
        return self._version_tag

    @property
    def model_name(self) -> str:
        return self._model

    def invoke(self, request: AgentRequest) -> AgentTrace:
        started = time.perf_counter()
        # API 不接受空白的文字內容；邊界題的空白輸入改送固定的說明文字
        prompt = request.user_input if request.user_input.strip() else BLANK_INPUT_PLACEHOLDER
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        calls: list[ToolCall] = []
        input_tokens = cached_tokens = output_tokens = 0
        served_by = self._model

        for _ in range(self._max_rounds):
            response = self._create(messages)
            usage = response.usage
            cache_read = usage.cache_read_input_tokens or 0
            input_tokens += (
                usage.input_tokens + cache_read + (usage.cache_creation_input_tokens or 0)
            )
            cached_tokens += cache_read
            output_tokens += usage.output_tokens
            served_by = response.model or served_by

            if response.stop_reason == "pause_turn":  # 伺服器端工具暫停，原樣送回讓它繼續
                messages.append({"role": "assistant", "content": response.content})
                continue
            tool_uses = [block for block in response.content if block.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                # end_turn、max_tokens、refusal 都在這裡結束：拒答或被截斷的輸出照實交給評分器
                text = "".join(block.text for block in response.content if block.type == "text")
                return AgentTrace(
                    case_id=request.case_id,
                    actual_tools=calls,
                    raw_output=text,
                    latency_ms=round((time.perf_counter() - started) * 1000, 1),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cached_tokens=cached_tokens,
                    model_name=served_by,
                )

            # 整段 content 原樣送回（含 thinking 區塊），同一輪的所有工具結果放在同一則訊息
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in tool_uses:
                args = dict(block.input)
                calls.append(ToolCall(name=block.name, args=args))
                results.append(self._run_tool(block.id, block.name, args))
            messages.append({"role": "user", "content": results})

        raise RuntimeError(f"超過 {self._max_rounds} 輪工具呼叫仍未結束")

    def _create(self, messages: list[dict[str, Any]]) -> Any:
        params: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "tools": self._tools,
            "messages": messages,
            "output_config": {"effort": self._effort},
        }
        if self._system:
            params["system"] = self._system
        if self._fallback_model is None:
            return self._client.messages.create(**params)
        return self._client.beta.messages.create(
            betas=[FALLBACK_BETA], fallbacks=[{"model": self._fallback_model}], **params
        )

    def _run_tool(self, tool_use_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            result = self._toolbox(name, args)
        except Exception as exc:  # 工具失敗也回報給模型，讓它自己決定下一步
            return {
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": f"{type(exc).__name__}: {exc}",
                "is_error": True,
            }
        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        return {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
