"""FastAPI 後端：儀表板頁面，以及查詢、對比、匯出、觸發評測的 JSON API。

啟動（擇一）：
    python -m eval_harness.cli serve --db eval_runs.sqlite3   # 預設 http://127.0.0.1:8000
    uvicorn eval_harness.api:app                              # 資料庫路徑讀環境變數 EVAL_HARNESS_DB

Endpoint：
    GET  /                    儀表板（dashboard/index.html）
    GET  /api/meta            可觸發的版本、資料集資訊、預設 Gate 門檻
    GET  /api/runs            歷史 run 摘要，最新在前（?version=、?limit=）
    GET  /api/runs/{run_id}   摘要與逐題明細（?status=failed|passed、?category=）
    GET  /api/compare         ?baseline=&candidate=：版本對比與 Gate 判定
    GET  /api/compare/export  同上，再加 ?format=md|csv，以附件下載
    POST /api/runs/trigger    {"version": "..."}：立即跑一次完整評測並寫入資料庫

run 可以用 run_id、`latest` 或 `latest:<version_tag>` 指定。
錯誤碼：找不到 run 為 404；參數不合法為 422；已有評測在執行為 409；
伺服器設定問題（資料集無法載入、費率表缺少模型）為 500，並附上原因。

API 只負責讀寫資料與呼叫既有的評測、對比模組，不自己計算任何指標。
"""

import os
import re
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from eval_harness.diff import DiffReport, GatePolicy, GateResult, compare_runs, evaluate_gate
from eval_harness.pricing import PriceBook, UnknownModelError
from eval_harness.report import render_csv, render_markdown
from eval_harness.runner import (
    DEFAULT_CASE_TIMEOUT_S,
    DEFAULT_CONCURRENCY,
    DEFAULT_DATASET,
    run_eval,
)
from eval_harness.schemas import (
    CASE_CATEGORIES,
    AgentTrace,
    CaseCategory,
    CaseResult,
    CostBreakdown,
    EvalCase,
    EvalDataset,
    GradeResult,
    RunSummary,
    ToolCall,
    ToolOrder,
    load_dataset,
)
from eval_harness.storage import EvalStore, RunNotFoundError, resolve_run_id
from targets.base import AgentTarget
from targets.mock_agent import PROFILES, MockAgent

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "index.html"
DB_ENV_VAR = "EVAL_HARNESS_DB"
DEFAULT_DB_PATH = Path("eval_runs.sqlite3")

StatusFilter = Literal["passed", "failed"]
ExportFormat = Literal["md", "csv"]
EXPORT_MEDIA_TYPES: dict[str, str] = {
    "md": "text/markdown; charset=utf-8",
    "csv": "text/csv; charset=utf-8",
}


class DatasetLoadError(RuntimeError):
    """伺服器設定的資料集檔案不存在或格式錯誤。"""


# ---------------------------------------------------------------------------
# 可觸發的受測版本
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetSpec:
    """一個可以從 API 觸發的受測版本。"""

    factory: Callable[[], AgentTarget]
    model_name: str
    summary: str = ""


def mock_targets() -> dict[str, TargetSpec]:
    """預設可觸發的版本：三個確定性 mock agent。"""
    return {
        tag: TargetSpec(partial(MockAgent, tag), profile.model_name, profile.summary)
        for tag, profile in PROFILES.items()
    }


# ---------------------------------------------------------------------------
# 回應模型
# ---------------------------------------------------------------------------


class _ApiModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class TargetInfo(_ApiModel):
    version: str
    model_name: str
    summary: str


class DatasetInfo(_ApiModel):
    name: str
    version: str
    total_cases: int
    categories: list[str]


class MetaResponse(_ApiModel):
    targets: list[TargetInfo] = Field(description="可用 POST /api/runs/trigger 觸發的版本")
    dataset: DatasetInfo = Field(description="觸發評測時使用的資料集")
    gate_policy: GatePolicy = Field(description="/api/compare 採用的 Gate 門檻")


class CaseExpectation(_ApiModel):
    """資料集中這一題的期望，供儀表板對照「預期 vs. 實際」。"""

    description: str
    user_input: str
    expected_tools: list[ToolCall]
    tool_order: ToolOrder
    expected_json_schema: dict[str, Any] | None
    required_facts: list[str]
    forbidden_hallucinations: list[str]
    max_latency_ms: int

    @classmethod
    def from_case(cls, case: EvalCase) -> "CaseExpectation":
        return cls(
            description=case.description,
            user_input=case.user_input,
            expected_tools=case.expected_tools,
            tool_order=case.tool_order,
            expected_json_schema=case.expected_json_schema,
            required_facts=case.required_facts,
            forbidden_hallucinations=case.forbidden_hallucinations,
            max_latency_ms=case.max_latency_ms,
        )


class CaseResultView(_ApiModel):
    case_id: str
    category: CaseCategory
    trace: AgentTrace
    grade: GradeResult
    cost: CostBreakdown
    expected: CaseExpectation | None = Field(
        description="這題的期望；run 使用的資料集與伺服器載入的資料集名稱、版本相同時才有"
    )

    @classmethod
    def build(cls, result: CaseResult, expected: CaseExpectation | None) -> "CaseResultView":
        return cls(
            case_id=result.case_id,
            category=result.category,
            trace=result.trace,
            grade=result.grade,
            cost=result.cost,
            expected=expected,
        )


class RunFilters(_ApiModel):
    status: StatusFilter | None
    category: CaseCategory | None


class RunDetailResponse(_ApiModel):
    summary: RunSummary = Field(description="整次 run 的彙總（不受篩選影響）")
    filters: RunFilters
    total_cases: int
    matched_cases: int
    results: list[CaseResultView]


class CompareResponse(_ApiModel):
    report: DiffReport
    gate: GateResult


class TriggerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1, description="要觸發的版本，可用值見 GET /api/meta")


# ---------------------------------------------------------------------------
# 共用資源
# ---------------------------------------------------------------------------


class HarnessState:
    """API 共用的資源。資料庫與資料集在第一次用到時才開啟，匯入模組不會產生任何檔案。"""

    def __init__(
        self,
        *,
        db_path: str | Path,
        store: EvalStore | None,
        dataset_path: str | Path,
        price_book: PriceBook,
        policy: GatePolicy,
        targets: Mapping[str, TargetSpec],
        concurrency: int,
        case_timeout_s: float | None,
        dashboard_path: Path,
    ) -> None:
        self.db_path = db_path
        self.dataset_path = dataset_path
        self.price_book = price_book
        self.policy = policy
        self.targets = dict(targets)
        self.concurrency = concurrency
        self.case_timeout_s = case_timeout_s
        self.dashboard_path = dashboard_path
        self.trigger_lock = threading.Lock()
        """同一時間只跑一次觸發的評測；已在執行時再觸發回 409。"""
        self._store = store
        self._owns_store = store is None
        self._dataset: EvalDataset | None = None
        self._init_lock = threading.Lock()

    @property
    def store(self) -> EvalStore:
        with self._init_lock:
            if self._store is None:
                self._store = EvalStore(self.db_path)
            return self._store

    @property
    def dataset(self) -> EvalDataset:
        with self._init_lock:
            if self._dataset is None:
                try:
                    self._dataset = load_dataset(self.dataset_path)
                except (OSError, ValueError) as exc:  # pydantic 的 ValidationError 屬於 ValueError
                    first_lines = "；".join(str(exc).splitlines()[:3])
                    raise DatasetLoadError(
                        f"資料集 {self.dataset_path} 無法載入：{first_lines}"
                    ) from exc
            return self._dataset

    def expectations_for(self, summary: RunSummary) -> dict[str, CaseExpectation]:
        """run 用的資料集與目前載入的相同時，回傳每題的期望；不同時回傳空 dict，避免對錯題目。"""
        try:
            dataset = self.dataset
        except DatasetLoadError:
            return {}  # 資料集壞掉時仍可瀏覽歷史 run，只是看不到期望答案
        if (summary.dataset_name, summary.dataset_version) != (dataset.name, dataset.version):
            return {}
        return {case.id: CaseExpectation.from_case(case) for case in dataset.cases}

    def compare(self, baseline: str, candidate: str) -> tuple[DiffReport, GateResult]:
        store = self.store
        base = store.get_run(resolve_run_id(store, baseline))
        cand = store.get_run(resolve_run_id(store, candidate))
        report = compare_runs(base, cand)
        return report, evaluate_gate(report, self.policy)

    def close(self) -> None:
        with self._init_lock:
            if self._owns_store and self._store is not None:
                self._store.close()
                self._store = None


def _download_name(report: DiffReport, fmt: str) -> str:
    stem = f"eval-compare_{report.baseline.run_id}_vs_{report.candidate.run_id}"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:150] + f".{fmt}"


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def create_app(
    *,
    db_path: str | Path | None = None,
    store: EvalStore | None = None,
    dataset_path: str | Path = DEFAULT_DATASET,
    price_book: PriceBook | None = None,
    policy: GatePolicy | None = None,
    targets: Mapping[str, TargetSpec] | None = None,
    concurrency: int = DEFAULT_CONCURRENCY,
    case_timeout_s: float | None = DEFAULT_CASE_TIMEOUT_S,
    dashboard_path: Path = DASHBOARD_PATH,
) -> FastAPI:
    """建立 API。

    - `store`：直接使用這個 EvalStore（呼叫端負責關閉），測試用。
    - `db_path`：未給 `store` 時開啟的資料庫；預設讀環境變數 EVAL_HARNESS_DB，再預設
      `eval_runs.sqlite3`。檔案不存在時會建立空的資料庫。
    """
    if concurrency < 1:
        raise ValueError("concurrency 至少為 1")
    if case_timeout_s is not None and not case_timeout_s > 0:
        raise ValueError("case_timeout_s 必須大於 0（None 代表不限時）")
    state = HarnessState(
        db_path=db_path or os.environ.get(DB_ENV_VAR) or DEFAULT_DB_PATH,
        store=store,
        dataset_path=dataset_path,
        price_book=price_book or PriceBook(),
        policy=policy or GatePolicy(),
        targets=mock_targets() if targets is None else targets,
        concurrency=concurrency,
        case_timeout_s=case_timeout_s,
        dashboard_path=dashboard_path,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            state.close()

    app = FastAPI(
        title="Agent Eval & Ops Harness",
        summary="Agent 自動化評測與成本監控台 API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.harness = state

    @app.exception_handler(RunNotFoundError)
    async def _run_not_found(_: Request, exc: RunNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(DatasetLoadError)
    async def _dataset_error(_: Request, exc: DatasetLoadError) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.exception_handler(UnknownModelError)
    async def _unpriced_model(_: Request, exc: UnknownModelError) -> JSONResponse:
        # 伺服器的費率表缺少這個版本使用的模型：設定問題，評測在開跑前就停下，不會寫入資料庫
        return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        if not state.dashboard_path.is_file():
            raise HTTPException(status_code=404, detail=f"找不到儀表板 {state.dashboard_path}")
        return FileResponse(
            state.dashboard_path,
            media_type="text/html; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/meta", response_model=MetaResponse, summary="可觸發的版本與預設設定")
    def meta() -> MetaResponse:
        dataset = state.dataset
        return MetaResponse(
            targets=[
                TargetInfo(version=tag, model_name=spec.model_name, summary=spec.summary)
                for tag, spec in state.targets.items()
            ],
            dataset=DatasetInfo(
                name=dataset.name,
                version=dataset.version,
                total_cases=len(dataset.cases),
                categories=list(CASE_CATEGORIES),
            ),
            gate_policy=state.policy,
        )

    @app.get("/api/runs", response_model=list[RunSummary], summary="歷史 run 摘要")
    def list_runs(
        version: Annotated[str | None, Query(description="只列出這個版本")] = None,
        limit: Annotated[int | None, Query(ge=1, description="最多幾筆；不填則全部")] = None,
    ) -> list[RunSummary]:
        return state.store.list_runs(version_tag=version, limit=limit)

    @app.get(
        "/api/runs/{run_id}",
        response_model=RunDetailResponse,
        summary="單次 run 的摘要與逐題明細",
        responses={404: {"description": "找不到 run"}},
    )
    def run_detail(
        run_id: str,
        status_filter: Annotated[
            StatusFilter | None, Query(alias="status", description="只看通過或未通過的題目")
        ] = None,
        category: Annotated[CaseCategory | None, Query(description="只看這個類別")] = None,
    ) -> RunDetailResponse:
        store = state.store
        detail = store.get_run(resolve_run_id(store, run_id))
        expected = state.expectations_for(detail.summary)
        matched = [
            r
            for r in detail.results
            if (status_filter is None or r.grade.overall_pass == (status_filter == "passed"))
            and (category is None or r.category == category)
        ]
        return RunDetailResponse(
            summary=detail.summary,
            filters=RunFilters(status=status_filter, category=category),
            total_cases=len(detail.results),
            matched_cases=len(matched),
            results=[CaseResultView.build(r, expected.get(r.case_id)) for r in matched],
        )

    @app.get(
        "/api/compare",
        response_model=CompareResponse,
        summary="版本對比與 Gate 判定",
        responses={404: {"description": "找不到 run"}},
    )
    def compare(
        baseline: Annotated[str, Query(min_length=1, description="基準 run")],
        candidate: Annotated[str, Query(min_length=1, description="候選 run")],
    ) -> CompareResponse:
        report, gate = state.compare(baseline, candidate)
        return CompareResponse(report=report, gate=gate)

    @app.get(
        "/api/compare/export",
        response_class=Response,
        summary="下載對比報告（Markdown 或 CSV）",
        responses={
            200: {"content": {"text/markdown": {}, "text/csv": {}}},
            404: {"description": "找不到 run"},
        },
    )
    def export_compare(
        baseline: Annotated[str, Query(min_length=1, description="基準 run")],
        candidate: Annotated[str, Query(min_length=1, description="候選 run")],
        fmt: Annotated[ExportFormat, Query(alias="format", description="md 或 csv")] = "md",
    ) -> Response:
        report, gate = state.compare(baseline, candidate)
        # CSV 加 BOM，Excel 直接開啟中文不會亂碼（與 CLI 匯出的檔案相同）
        body = render_markdown(report, gate) if fmt == "md" else "\ufeff" + render_csv(report)
        return Response(
            content=body.encode("utf-8"),
            media_type=EXPORT_MEDIA_TYPES[fmt],
            headers={
                "Content-Disposition": f'attachment; filename="{_download_name(report, fmt)}"',
                "Cache-Control": "no-store",
            },
        )

    @app.post(
        "/api/runs/trigger",
        response_model=RunSummary,
        status_code=201,
        summary="立即跑一次完整評測並寫入資料庫",
        responses={409: {"description": "已有評測在執行"}, 422: {"description": "未知的版本"}},
    )
    async def trigger_run(body: TriggerRequest) -> RunSummary:
        spec = state.targets.get(body.version)
        if spec is None:
            raise HTTPException(
                status_code=422,
                detail=f"未知的版本 {body.version!r}，可用：{', '.join(state.targets)}",
            )
        if not state.trigger_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="已有評測在執行中，請稍後再試")
        try:
            detail = await run_eval(
                spec.factory(),
                state.dataset,
                price_book=state.price_book,
                store=state.store,
                concurrency=state.concurrency,
                case_timeout_s=state.case_timeout_s,
            )
        finally:
            state.trigger_lock.release()
        return detail.summary

    return app


app = create_app()
"""`uvicorn eval_harness.api:app` 用的預設 app（資料庫路徑讀 EVAL_HARNESS_DB）。"""
