"""受測 agent 的抽象介面。

Runner 只透過 `run_case` 呼叫 target：
- target 只會收到 `AgentRequest`（題目 ID 與使用者輸入），看不到期望答案。
- target 拋出的任何例外都會轉成帶 `error` 的 `AgentTrace`，單題失敗不會中斷整個 run。
- 同步的 `invoke` 在每題專用的 daemon 執行緒裡跑：單題逾時後 runner 直接往下走，
  卡住的執行緒不會拖住事件迴圈的結束（`asyncio.to_thread` 的執行緒池會等它跑完）。
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import threading
import time
from abc import ABC, abstractmethod
from typing import Any

from eval_harness.schemas import AgentRequest, AgentTrace, EvalCase


class AgentTarget(ABC):
    @property
    @abstractmethod
    def version_tag(self) -> str:
        """這個 target 的版本標籤，例如 `v1_baseline`。"""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """底層模型名稱，供成本換算使用。"""

    @abstractmethod
    def invoke(self, request: AgentRequest) -> AgentTrace:
        """執行一次 agent，回傳完整紀錄。實作者自行負責量測延遲與 token。"""

    def run_case(self, case: EvalCase) -> AgentTrace:
        request = AgentRequest(case_id=case.id, user_input=case.user_input)
        started = time.perf_counter()
        try:
            trace = self.invoke(request)
        except Exception as exc:
            return self._error_trace(case.id, started, f"{type(exc).__name__}: {exc}")
        if trace.case_id != case.id:
            return self._error_trace(
                case.id, started, f"target 回傳的 case_id {trace.case_id!r} 與請求不符"
            )
        return trace

    async def arun_case(self, case: EvalCase) -> AgentTrace:
        """非同步版本，runner 用這個。預設在專用的 daemon 執行緒裡跑同步的 `run_case`；
        原生非同步的 target（例如直接呼叫 HTTP API）可以覆寫。

        不用 `asyncio.to_thread`：它的執行緒池在 `asyncio.run` 結束時會等所有執行緒跑完，
        某題卡住時即使已經逾時，整個程式也要等它結束才能退出。
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[AgentTrace] = loop.create_future()
        context = contextvars.copy_context()

        def deliver(setter: str, value: Any) -> None:
            if not future.done():  # 逾時被取消後才跑完的結果直接丟掉
                getattr(future, setter)(value)

        def work() -> None:
            try:
                outcome: tuple[str, Any] = ("set_result", context.run(self.run_case, case))
            except BaseException as exc:  # run_case 已攔下一般例外，這裡只會遇到極端情況
                outcome = ("set_exception", exc)
            # 事件迴圈已關閉（評測早已結束）時會丟 RuntimeError；結果已經沒有人要了
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(deliver, *outcome)

        threading.Thread(target=work, name=f"agent-target-{case.id}", daemon=True).start()
        return await future

    def _error_trace(self, case_id: str, started: float, message: str) -> AgentTrace:
        return AgentTrace(
            case_id=case_id,
            raw_output="",
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            input_tokens=0,
            output_tokens=0,
            model_name=self.model_name,
            error=message,
        )
