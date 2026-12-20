"""兩次 run 的版本對比與 CI Gate 判定。

`compare_runs(baseline, candidate)` 產出 `DiffReport`：
- 關鍵指標變化量（通過率、延遲、單次成本、月成本、token）。
- 逐題比對，分成 regressed（原本過、現在壞）、fixed（原本壞、現在過）、
  persistent_failure（兩次都壞）、stable_pass（兩次都過），以及只出現在一邊的 added / removed。

`evaluate_gate(report, policy)` 依門檻判定 PASS / FAIL，預設：
- 準確率下降超過 2 個百分點（通過率相減，例如 83.3% → 81.0%）
- 單次任務成本上升超過 15%
- 新增任何幻覺失敗：某題 grounding_pass 由 True 變 False（target 執行失敗不算幻覺）
- 兩次 run 的資料集名稱或版本不同（題目不同時，比較結果不可靠）
門檻剛好等於上限時判定通過。
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, NonNegativeFloat, model_validator

from eval_harness.schemas import (
    CaseCategory,
    CaseId,
    CaseResult,
    NonEmptyStr,
    RunDetail,
    RunSummary,
    StrictModel,
)

CaseStatus = Literal["regressed", "fixed", "persistent_failure", "stable_pass", "added", "removed"]
Dimension = Literal["tool", "format", "grounding", "latency"]
DIMENSIONS: tuple[Dimension, ...] = ("tool", "format", "grounding", "latency")

_EPSILON = 1e-9
"""浮點誤差容忍：門檻比較時，差距在此範圍內視為相等。"""


# ---------------------------------------------------------------------------
# 對比
# ---------------------------------------------------------------------------


class CaseDiff(StrictModel):
    case_id: CaseId
    category: CaseCategory
    status: CaseStatus
    baseline_pass: bool | None = None
    candidate_pass: bool | None = None
    newly_failed: list[Dimension] = Field(default_factory=list, description="由通過變不通過的面向")
    newly_passed: list[Dimension] = Field(default_factory=list, description="由不通過變通過的面向")
    new_hallucination: bool = Field(
        default=False, description="grounding 由通過變不通過，且不是 target 執行失敗造成"
    )
    baseline_reasons: list[str] = Field(default_factory=list)
    candidate_reasons: list[str] = Field(default_factory=list)
    baseline_latency_ms: float | None = None
    candidate_latency_ms: float | None = None
    baseline_cost_usd: float | None = None
    candidate_cost_usd: float | None = None

    @property
    def latency_delta_ms(self) -> float | None:
        if self.baseline_latency_ms is None or self.candidate_latency_ms is None:
            return None
        return self.candidate_latency_ms - self.baseline_latency_ms

    @property
    def cost_delta_usd(self) -> float | None:
        if self.baseline_cost_usd is None or self.candidate_cost_usd is None:
            return None
        return self.candidate_cost_usd - self.baseline_cost_usd


class DiffReport(StrictModel):
    baseline: RunSummary
    candidate: RunSummary
    same_dataset: bool

    pass_rate_delta: float = Field(description="通過率相減（比例），-0.1 代表下降 10 個百分點")
    avg_latency_delta_ms: float
    p50_latency_delta_ms: float
    p95_latency_delta_ms: float
    cost_per_task_delta_usd: float
    cost_per_task_delta_pct: float | None = Field(
        description="單次成本變化百分比；baseline 成本為 0 且 candidate 大於 0 時無法計算，為 None"
    )
    monthly_cost_delta_usd: float = Field(description="每月 1 萬次任務的月成本差（USD）")
    monthly_cost_delta_usd_100k: float = Field(description="每月 10 萬次任務的月成本差（USD）")
    tokens_per_task_delta_pct: float | None

    cases: list[CaseDiff]
    regressed_cases: list[CaseId]
    fixed_cases: list[CaseId]
    persistent_failures: list[CaseId]
    new_hallucination_cases: list[CaseId]
    added_cases: list[CaseId]
    removed_cases: list[CaseId]

    @model_validator(mode="after")
    def _lists_match_cases(self) -> Self:
        def ids(status: CaseStatus) -> list[str]:
            return [c.case_id for c in self.cases if c.status == status]

        expected = {
            "regressed_cases": ids("regressed"),
            "fixed_cases": ids("fixed"),
            "persistent_failures": ids("persistent_failure"),
            "added_cases": ids("added"),
            "removed_cases": ids("removed"),
            "new_hallucination_cases": [c.case_id for c in self.cases if c.new_hallucination],
        }
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(f"{name} 與 cases 的分類不一致")
        return self

    def by_status(self, status: CaseStatus) -> list[CaseDiff]:
        return [c for c in self.cases if c.status == status]


def _pct_change(before: float, after: float) -> float | None:
    if before == 0:
        return 0.0 if after == 0 else None
    return (after - before) / before * 100


def _dimension_flags(result: CaseResult) -> dict[Dimension, bool]:
    grade = result.grade
    return {
        "tool": grade.tool_pass,
        "format": grade.format_pass,
        "grounding": grade.grounding_pass,
        "latency": grade.latency_pass,
    }


def _case_diff(baseline: CaseResult | None, candidate: CaseResult | None) -> CaseDiff:
    present = candidate or baseline
    assert present is not None
    common = {"case_id": present.case_id, "category": present.category}
    if baseline is None:
        assert candidate is not None
        return CaseDiff(
            **common,
            status="added",
            candidate_pass=candidate.grade.overall_pass,
            candidate_reasons=list(candidate.grade.failure_reasons),
            candidate_latency_ms=candidate.trace.latency_ms,
            candidate_cost_usd=candidate.cost.total_cost_usd,
        )
    if candidate is None:
        return CaseDiff(
            **common,
            status="removed",
            baseline_pass=baseline.grade.overall_pass,
            baseline_reasons=list(baseline.grade.failure_reasons),
            baseline_latency_ms=baseline.trace.latency_ms,
            baseline_cost_usd=baseline.cost.total_cost_usd,
        )

    before, after = baseline.grade.overall_pass, candidate.grade.overall_pass
    status: CaseStatus = {
        (True, True): "stable_pass",
        (True, False): "regressed",
        (False, True): "fixed",
        (False, False): "persistent_failure",
    }[(before, after)]
    old, new = _dimension_flags(baseline), _dimension_flags(candidate)
    return CaseDiff(
        **common,
        status=status,
        baseline_pass=before,
        candidate_pass=after,
        newly_failed=[d for d in DIMENSIONS if old[d] and not new[d]],
        newly_passed=[d for d in DIMENSIONS if not old[d] and new[d]],
        new_hallucination=(
            old["grounding"] and not new["grounding"] and candidate.grade.execution_error is None
        ),
        baseline_reasons=list(baseline.grade.failure_reasons),
        candidate_reasons=list(candidate.grade.failure_reasons),
        baseline_latency_ms=baseline.trace.latency_ms,
        candidate_latency_ms=candidate.trace.latency_ms,
        baseline_cost_usd=baseline.cost.total_cost_usd,
        candidate_cost_usd=candidate.cost.total_cost_usd,
    )


def compare_runs(baseline_run: RunDetail, candidate_run: RunDetail) -> DiffReport:
    """以 baseline 為基準比對 candidate。題目依 candidate 的順序，只在 baseline 的題目排在最後。"""
    b, c = baseline_run.summary, candidate_run.summary
    base_by_id = {r.case_id: r for r in baseline_run.results}
    cand_by_id = {r.case_id: r for r in candidate_run.results}
    order = [r.case_id for r in candidate_run.results] + [
        r.case_id for r in baseline_run.results if r.case_id not in cand_by_id
    ]
    cases = [_case_diff(base_by_id.get(cid), cand_by_id.get(cid)) for cid in order]

    def tokens_per_task(s: RunSummary) -> float:
        return (s.total_input_tokens + s.total_output_tokens) / s.total_cases

    return DiffReport(
        baseline=b,
        candidate=c,
        same_dataset=(b.dataset_name, b.dataset_version) == (c.dataset_name, c.dataset_version),
        pass_rate_delta=c.pass_rate - b.pass_rate,
        avg_latency_delta_ms=c.avg_latency_ms - b.avg_latency_ms,
        p50_latency_delta_ms=c.p50_latency_ms - b.p50_latency_ms,
        p95_latency_delta_ms=c.p95_latency_ms - b.p95_latency_ms,
        cost_per_task_delta_usd=c.cost_per_task_usd - b.cost_per_task_usd,
        cost_per_task_delta_pct=_pct_change(b.cost_per_task_usd, c.cost_per_task_usd),
        monthly_cost_delta_usd=c.projected_monthly_cost_10k - b.projected_monthly_cost_10k,
        monthly_cost_delta_usd_100k=c.projected_monthly_cost_100k - b.projected_monthly_cost_100k,
        tokens_per_task_delta_pct=_pct_change(tokens_per_task(b), tokens_per_task(c)),
        cases=cases,
        regressed_cases=[d.case_id for d in cases if d.status == "regressed"],
        fixed_cases=[d.case_id for d in cases if d.status == "fixed"],
        persistent_failures=[d.case_id for d in cases if d.status == "persistent_failure"],
        new_hallucination_cases=[d.case_id for d in cases if d.new_hallucination],
        added_cases=[d.case_id for d in cases if d.status == "added"],
        removed_cases=[d.case_id for d in cases if d.status == "removed"],
    )


# ---------------------------------------------------------------------------
# CI Gate
# ---------------------------------------------------------------------------


class GatePolicy(StrictModel):
    max_pass_rate_drop_pp: NonNegativeFloat = Field(
        default=2.0, description="通過率最多可下降幾個百分點"
    )
    max_cost_per_task_increase_pct: NonNegativeFloat = Field(
        default=15.0, description="單次任務成本最多可上升幾 %"
    )
    fail_on_new_hallucination: bool = True
    require_same_dataset: bool = True
    max_p95_latency_increase_pct: NonNegativeFloat | None = Field(
        default=None, description="P95 延遲最多可上升幾 %；None 表示不檢查"
    )


GateCheckName = Literal["dataset", "pass_rate", "cost_per_task", "hallucination", "p95_latency"]


class GateCheck(StrictModel):
    name: GateCheckName
    label: NonEmptyStr
    passed: bool
    detail: NonEmptyStr


class GateResult(StrictModel):
    status: Literal["PASS", "FAIL"]
    policy: GatePolicy
    checks: list[GateCheck]

    @model_validator(mode="after")
    def _status_matches_checks(self) -> Self:
        expected = "PASS" if all(c.passed for c in self.checks) else "FAIL"
        if self.status != expected:
            raise ValueError("status 必須與各項檢查結果一致")
        return self

    @property
    def passed(self) -> bool:
        return self.status == "PASS"

    @property
    def reasons(self) -> list[str]:
        """觸發 FAIL 的原因。"""
        return [c.detail for c in self.checks if not c.passed]


def _exceeds(value: float, limit: float) -> bool:
    return value > limit + _EPSILON


def evaluate_gate(report: DiffReport, policy: GatePolicy | None = None) -> GateResult:
    policy = policy or GatePolicy()
    b, c = report.baseline, report.candidate
    checks: list[GateCheck] = []

    if policy.require_same_dataset:
        same = report.same_dataset
        detail = (
            f"資料集相同：{c.dataset_name} v{c.dataset_version}"
            if same
            else f"資料集不同：baseline {b.dataset_name} v{b.dataset_version}，"
            f"candidate {c.dataset_name} v{c.dataset_version}，比較結果不可靠"
        )
        checks.append(GateCheck(name="dataset", label="資料集一致", passed=same, detail=detail))

    drop_pp = -report.pass_rate_delta * 100
    rate_ok = not _exceeds(drop_pp, policy.max_pass_rate_drop_pp)
    movement = (
        f"{b.pass_rate:.1%} → {c.pass_rate:.1%}（{report.pass_rate_delta * 100:+.1f} 個百分點）"
    )
    checks.append(
        GateCheck(
            name="pass_rate",
            label="準確率",
            passed=rate_ok,
            detail=(
                f"準確率 {movement}"
                if rate_ok
                else f"準確率下降超過 {policy.max_pass_rate_drop_pp:g} 個百分點：{movement}"
            ),
        )
    )

    pct = report.cost_per_task_delta_pct
    cost_move = f"${b.cost_per_task_usd:.6f} → ${c.cost_per_task_usd:.6f}"
    if pct is None:
        cost_ok, cost_detail = False, f"baseline 單次成本為 0，無法計算漲幅：{cost_move}"
    else:
        cost_ok = not _exceeds(pct, policy.max_cost_per_task_increase_pct)
        cost_detail = (
            f"單次成本 {cost_move}（{pct:+.1f}%）"
            if cost_ok
            else f"單次成本上升超過 {policy.max_cost_per_task_increase_pct:g}%："
            f"{cost_move}（{pct:+.1f}%）"
        )
    checks.append(
        GateCheck(name="cost_per_task", label="單次成本", passed=cost_ok, detail=cost_detail)
    )

    if policy.fail_on_new_hallucination:
        new = report.new_hallucination_cases
        checks.append(
            GateCheck(
                name="hallucination",
                label="新增幻覺",
                passed=not new,
                detail=(
                    f"新增 {len(new)} 題幻覺失敗（grounding 由通過變不通過）：{'、'.join(new)}"
                    if new
                    else "沒有新增幻覺失敗"
                ),
            )
        )

    if policy.max_p95_latency_increase_pct is not None:
        p95_pct = _pct_change(b.p95_latency_ms, c.p95_latency_ms)
        limit = policy.max_p95_latency_increase_pct
        p95_ok = p95_pct is not None and not _exceeds(p95_pct, limit)
        p95_move = f"{b.p95_latency_ms:,.0f} ms → {c.p95_latency_ms:,.0f} ms"
        if p95_pct is not None:
            p95_move += f"（{p95_pct:+.1f}%）"
        checks.append(
            GateCheck(
                name="p95_latency",
                label="P95 延遲",
                passed=p95_ok,
                detail=f"P95 延遲 {p95_move}"
                if p95_ok
                else f"P95 延遲上升超過 {limit:g}%：{p95_move}",
            )
        )

    status: Literal["PASS", "FAIL"] = "PASS" if all(ch.passed for ch in checks) else "FAIL"
    return GateResult(status=status, policy=policy, checks=checks)
