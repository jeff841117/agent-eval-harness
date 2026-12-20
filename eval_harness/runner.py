"""評測執行器：並發跑完資料集、評分、計價、彙總，並寫入 SQLite。

- 以 `asyncio.Semaphore` 限制同時執行的題數（預設 5）。
- 單題的任何例外（target 執行、評分、計價）都會被攔下，記成該題失敗並寫明原因，不中斷整批。
- 單題時限（預設 120 秒）：target 超時記成該題失敗，不會讓整次評測卡住。
  同步 target 在執行緒裡跑，逾時後該題照樣判定失敗，
  但執行緒會跑到結束（Python 無法強制中止執行緒）。
- agent 輸出裡無法編碼成 UTF-8 的單獨代理字元會換成 U+FFFD，避免整次 run 寫入資料庫失敗。
- 延遲統計使用 trace 自己回報的 `latency_ms`（mock 為確定性模擬值），因此結果可重現。

命令列：

    python -m eval_harness.runner --target v1_baseline --db eval_runs.sqlite3
"""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel
from pydantic_core import PydanticSerializationError

from eval_harness.graders import CaseGrader, error_grade
from eval_harness.pricing import DEFAULT_MONTHLY_VOLUMES, PriceBook, project_monthly_cost
from eval_harness.schemas import (
    MONTHLY_VOLUME_10K,
    MONTHLY_VOLUME_100K,
    AgentTrace,
    CaseResult,
    CostBreakdown,
    EvalCase,
    EvalDataset,
    RunDetail,
    RunSummary,
    scrub_surrogates,
)
from eval_harness.storage import EvalStore, RunAlreadyExistsError
from targets.base import AgentTarget

DEFAULT_CONCURRENCY = 5
DEFAULT_CASE_TIMEOUT_S = 120.0
"""單題時限（秒）。`None` 代表不限時。"""

_Model = TypeVar("_Model", bound=BaseModel)
DEFAULT_DATASET = Path(__file__).resolve().parent.parent / "datasets" / "golden_30.json"


def percentile(values: Sequence[float], q: float) -> float:
    """線性內插百分位數（與 numpy 預設相同）。q 介於 0 到 100。"""
    if not values:
        raise ValueError("values 不可為空")
    if not 0 <= q <= 100:
        raise ValueError("q 必須介於 0 到 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def new_run_id(version_tag: str, created_at: datetime) -> str:
    stamp = created_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{version_tag}-{stamp}-{uuid.uuid4().hex[:6]}"


def summarize(
    results: Sequence[CaseResult],
    *,
    run_id: str,
    version_tag: str,
    model_name: str,
    dataset: EvalDataset,
    created_at: datetime,
) -> RunSummary:
    total = len(results)
    latencies = [r.trace.latency_ms for r in results]
    total_cost = math.fsum(r.cost.total_cost_usd for r in results)
    cost_per_task = total_cost / total
    monthly = project_monthly_cost(cost_per_task, DEFAULT_MONTHLY_VOLUMES)
    passed = sum(r.grade.overall_pass for r in results)
    return RunSummary(
        run_id=run_id,
        version_tag=version_tag,
        model_name=model_name,
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        created_at=created_at,
        total_cases=total,
        passed_cases=passed,
        pass_rate=passed / total,
        avg_latency_ms=math.fsum(latencies) / total,
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        total_input_tokens=sum(r.trace.input_tokens for r in results),
        total_output_tokens=sum(r.trace.output_tokens for r in results),
        total_cached_tokens=sum(r.trace.cached_tokens for r in results),
        total_cost_usd=total_cost,
        cost_per_task_usd=cost_per_task,
        projected_monthly_cost_10k=monthly[MONTHLY_VOLUME_10K],
        projected_monthly_cost_100k=monthly[MONTHLY_VOLUME_100K],
    )


def _error_trace(case: EvalCase, model_name: str, started: float, message: str) -> AgentTrace:
    return AgentTrace(
        case_id=case.id,
        raw_output="",
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
        input_tokens=0,
        output_tokens=0,
        model_name=model_name,
        error=message,
    )


def _unpriced(trace: AgentTrace) -> CostBreakdown:
    return CostBreakdown(
        model_name=trace.model_name,
        priced_as="unpriced",
        is_fallback=True,
        uncached_input_tokens=trace.input_tokens - trace.cached_tokens,
        cached_tokens=trace.cached_tokens,
        output_tokens=trace.output_tokens,
        input_cost_usd=0.0,
        cached_input_cost_usd=0.0,
        output_cost_usd=0.0,
        cache_savings_usd=0.0,
        total_cost_usd=0.0,
    )


def _json_safe(model: _Model) -> _Model:
    """模型能序列化成 JSON 就原樣回傳；含單獨代理字元時換成 U+FFFD 後重建。"""
    try:
        model.model_dump_json()
    except PydanticSerializationError:
        # parsed_output 由清理後的 raw_output 重新推導，兩者才會一致
        exclude = {"parsed_output"} if isinstance(model, AgentTrace) else None
        return type(model).model_validate(scrub_surrogates(model.model_dump(exclude=exclude)))
    return model


async def _collect_trace(
    target: AgentTarget, case: EvalCase, timeout_s: float | None
) -> AgentTrace:
    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout_s) as scope:
            trace = await target.arun_case(case)
    except TimeoutError as exc:
        # 區分「超過單題時限」與 target 自己丟出的 TimeoutError（例如上游 API 逾時）
        message = (
            f"TimeoutError: 超過單題時限 {timeout_s:g} 秒"
            if scope.expired()
            else f"{type(exc).__name__}: {exc}"
        )
        return _error_trace(case, target.model_name, started, message)
    except Exception as exc:
        return _error_trace(case, target.model_name, started, f"{type(exc).__name__}: {exc}")
    if not isinstance(trace, AgentTrace):
        message = f"target 回傳了 {type(trace).__name__}，不是 AgentTrace"
        return _error_trace(case, target.model_name, started, message)
    if trace.case_id != case.id:
        message = f"target 回傳的 case_id {trace.case_id!r} 與請求不符"
        return _error_trace(case, target.model_name, started, message)
    try:
        return _json_safe(trace)
    except Exception as exc:
        message = f"trace 含無法保存的內容：{type(exc).__name__}: {exc}"
        return _error_trace(case, target.model_name, started, message)


async def _evaluate_case(
    case: EvalCase,
    target: AgentTarget,
    grader: CaseGrader,
    price_book: PriceBook,
    semaphore: asyncio.Semaphore,
    timeout_s: float | None,
) -> CaseResult:
    async with semaphore:
        trace = await _collect_trace(target, case, timeout_s)
        try:
            # 評審可能呼叫外部模型，放進執行緒池以免卡住事件迴圈
            grade = _json_safe(await asyncio.to_thread(grader.grade, case, trace))
        except Exception as exc:
            grade = error_grade(case.id, f"評分失敗：{type(exc).__name__}: {exc}")
    try:
        cost = price_book.cost_of(trace)
    except Exception as exc:
        cost = _unpriced(trace)
        grade = error_grade(case.id, f"計價失敗：{type(exc).__name__}: {exc}")
    return CaseResult(case_id=case.id, category=case.category, trace=trace, grade=grade, cost=cost)


async def run_eval(
    target: AgentTarget,
    dataset: EvalDataset,
    *,
    grader: CaseGrader | None = None,
    price_book: PriceBook | None = None,
    store: EvalStore | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    run_id: str | None = None,
    created_at: datetime | None = None,
    case_timeout_s: float | None = DEFAULT_CASE_TIMEOUT_S,
) -> RunDetail:
    """對整個資料集跑一次評測；有給 `store` 時寫入 SQLite。

    `case_timeout_s`：單題時限（秒），超過時該題記為 TimeoutError；`None` 代表不限時。
    """
    if concurrency < 1:
        raise ValueError("concurrency 至少為 1")
    if case_timeout_s is not None and not case_timeout_s > 0:
        raise ValueError("case_timeout_s 必須大於 0（None 代表不限時）")
    if not dataset.cases:
        raise ValueError(f"資料集 {dataset.name!r} 沒有任何題目，無法評測")
    grader = grader or CaseGrader()
    price_book = price_book or PriceBook()
    # 設定錯誤（費率表沒有這個模型）在開跑前就報，不要跑完 30 題才發現
    price_book.price_for(target.model_name)
    created_at = created_at or datetime.now(UTC)
    run_id = run_id or new_run_id(target.version_tag, created_at)
    if store is not None and store.has_run(run_id):
        raise RunAlreadyExistsError(f"run_id {run_id!r} 已存在")

    semaphore = asyncio.Semaphore(concurrency)
    results = await asyncio.gather(
        *(
            _evaluate_case(case, target, grader, price_book, semaphore, case_timeout_s)
            for case in dataset.cases
        )
    )
    summary = summarize(
        results,
        run_id=run_id,
        version_tag=target.version_tag,
        model_name=target.model_name,
        dataset=dataset,
        created_at=created_at,
    )
    detail = RunDetail(summary=summary, results=list(results))
    if store is not None:
        store.save_run(detail)
    return detail


def format_summary(detail: RunDetail) -> str:
    s = detail.summary
    lines = [
        f"Run {s.run_id}",
        f"  版本 {s.version_tag} | 模型 {s.model_name}"
        f" | 資料集 {s.dataset_name} v{s.dataset_version}",
        f"  通過率   {s.passed_cases}/{s.total_cases}（{s.pass_rate:.1%}）",
        f"  延遲     平均 {s.avg_latency_ms:,.0f} ms | P50 {s.p50_latency_ms:,.0f} ms"
        f" | P95 {s.p95_latency_ms:,.0f} ms",
        f"  Token    input {s.total_input_tokens:,}（快取 {s.total_cached_tokens:,}）"
        f" | output {s.total_output_tokens:,}",
        f"  成本     總計 ${s.total_cost_usd:.4f} | 每題 ${s.cost_per_task_usd:.6f}",
        f"  月預估   1 萬次 ${s.projected_monthly_cost_10k:,.2f}"
        f" | 10 萬次 ${s.projected_monthly_cost_100k:,.2f}",
    ]
    failed = [r for r in detail.results if not r.grade.overall_pass]
    if failed:
        lines.append(f"  未通過（{len(failed)} 題）：")
        for r in failed:
            lines.append(f"    {r.case_id}  " + "；".join(r.grade.failure_reasons))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """相容階段 2 的用法（`--target`，預設 v1_baseline）；等同 `python -m eval_harness.cli run`。"""
    from eval_harness.cli import main as cli_main

    return cli_main(["run", "--version", "v1_baseline", *(argv or [])])


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
