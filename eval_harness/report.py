"""對比報告匯出：Markdown（可直接貼進 PR comment）、CSV（逐題明細）、終端機文字摘要。"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Sequence
from pathlib import Path

from eval_harness.diff import CaseDiff, DiffReport, GateResult

STATUS_LABELS = {
    "regressed": "退化",
    "fixed": "修好",
    "persistent_failure": "持續失敗",
    "stable_pass": "持續通過",
    "added": "新增題目",
    "removed": "移除題目",
}
DIMENSION_LABELS = {"tool": "工具", "format": "格式", "grounding": "grounding", "latency": "延遲"}

CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "category",
    "status",
    "baseline_pass",
    "candidate_pass",
    "newly_failed",
    "newly_passed",
    "new_hallucination",
    "baseline_latency_ms",
    "candidate_latency_ms",
    "latency_delta_ms",
    "baseline_cost_usd",
    "candidate_cost_usd",
    "cost_delta_usd",
    "baseline_failure_reasons",
    "candidate_failure_reasons",
)


# ---------------------------------------------------------------------------
# 數字格式
# ---------------------------------------------------------------------------


def _usd(value: float, digits: int = 2) -> str:
    return f"${value:,.{digits}f}"


def _signed_usd(value: float, digits: int = 2) -> str:
    sign = "+" if value >= 0 else "-"
    return f"{sign}${abs(value):,.{digits}f}"


def _signed_pct(value: float | None) -> str:
    return "無法計算" if value is None else f"{value:+.1f}%"


def _ms(value: float) -> str:
    return f"{value:,.0f} ms"


def _signed_ms(value: float) -> str:
    return f"{value:+,.0f} ms"


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _cell(text: str) -> str:
    """表格儲存格：跳脫 `|`，換行改為 <br>，避免破壞表格。"""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]], align: str = "") -> list[str]:
    aligns = align or "l" * len(headers)
    marks = {"l": "---", "r": "---:", "c": ":---:"}
    lines = [
        "| " + " | ".join(_cell(h) for h in headers) + " |",
        "| " + " | ".join(marks[a] for a in aligns) + " |",
    ]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return lines


def _reasons(reasons: Sequence[str]) -> str:
    return "\n".join(reasons) if reasons else "—"


def _dims(dims: Sequence[str]) -> str:
    return "、".join(DIMENSION_LABELS[d] for d in dims) if dims else "—"


def render_markdown(report: DiffReport, gate: GateResult | None = None) -> str:
    b, c = report.baseline, report.candidate
    title = "Agent Eval 對比報告"
    if gate is not None:
        title += f"：{'✅ PASS' if gate.passed else '❌ FAIL'}"
    lines = [
        f"## {title}",
        "",
        f"- **Baseline**：`{b.version_tag}`（run `{b.run_id}`，{b.created_at:%Y-%m-%d %H:%M %Z}）",
        f"- **Candidate**：`{c.version_tag}`（run `{c.run_id}`，{c.created_at:%Y-%m-%d %H:%M %Z}）",
        f"- **資料集**：{b.dataset_name} v{b.dataset_version}"
        + ("" if report.same_dataset else f" → {c.dataset_name} v{c.dataset_version}（不同！）"),
        f"- **模型**：{b.model_name}"
        + ("" if b.model_name == c.model_name else f" → {c.model_name}"),
        "",
        "### 關鍵指標",
        "",
    ]
    lines += _table(
        ["指標", "Baseline", "Candidate", "變化"],
        [
            [
                "通過率",
                f"{b.pass_rate:.1%}（{b.passed_cases}/{b.total_cases}）",
                f"{c.pass_rate:.1%}（{c.passed_cases}/{c.total_cases}）",
                f"{report.pass_rate_delta * 100:+.1f} pp",
            ],
            [
                "平均延遲",
                _ms(b.avg_latency_ms),
                _ms(c.avg_latency_ms),
                _signed_ms(report.avg_latency_delta_ms),
            ],
            [
                "P50 延遲",
                _ms(b.p50_latency_ms),
                _ms(c.p50_latency_ms),
                _signed_ms(report.p50_latency_delta_ms),
            ],
            [
                "P95 延遲",
                _ms(b.p95_latency_ms),
                _ms(c.p95_latency_ms),
                _signed_ms(report.p95_latency_delta_ms),
            ],
            [
                "單次成本",
                _usd(b.cost_per_task_usd, 6),
                _usd(c.cost_per_task_usd, 6),
                _signed_pct(report.cost_per_task_delta_pct),
            ],
            [
                "月成本（1 萬次）",
                _usd(b.projected_monthly_cost_10k),
                _usd(c.projected_monthly_cost_10k),
                _signed_usd(report.monthly_cost_delta_usd),
            ],
            [
                "月成本（10 萬次）",
                _usd(b.projected_monthly_cost_100k),
                _usd(c.projected_monthly_cost_100k),
                _signed_usd(report.monthly_cost_delta_usd_100k),
            ],
            [
                "每題 token",
                f"{(b.total_input_tokens + b.total_output_tokens) / b.total_cases:,.0f}",
                f"{(c.total_input_tokens + c.total_output_tokens) / c.total_cases:,.0f}",
                _signed_pct(report.tokens_per_task_delta_pct),
            ],
        ],
        align="lrrr",
    )

    if gate is not None:
        lines += ["", "### CI Gate", ""]
        lines += _table(
            ["檢查", "結果", "說明"],
            [[ch.label, "✅ 通過" if ch.passed else "❌ 未通過", ch.detail] for ch in gate.checks],
            align="lcl",
        )

    regressed = report.by_status("regressed")
    lines += ["", f"### 退化題目（{len(regressed)}）", ""]
    if regressed:
        lines += _table(
            ["題目", "類別", "新失敗面向", "幻覺", "Candidate 失敗原因"],
            [
                [
                    d.case_id,
                    d.category,
                    _dims(d.newly_failed),
                    "是" if d.new_hallucination else "—",
                    _reasons(d.candidate_reasons),
                ]
                for d in regressed
            ],
        )
    else:
        lines.append("沒有退化題目。")

    fixed = report.by_status("fixed")
    lines += ["", f"### 修好的題目（{len(fixed)}）", ""]
    if fixed:
        lines += _table(
            ["題目", "類別", "Baseline 失敗原因"],
            [[d.case_id, d.category, _reasons(d.baseline_reasons)] for d in fixed],
        )
    else:
        lines.append("沒有修好的題目。")

    persistent = report.by_status("persistent_failure")
    lines += ["", f"<details><summary>持續失敗（{len(persistent)}）</summary>", ""]
    if persistent:
        lines += _table(
            ["題目", "類別", "新失敗面向", "Candidate 失敗原因"],
            [
                [d.case_id, d.category, _dims(d.newly_failed), _reasons(d.candidate_reasons)]
                for d in persistent
            ],
        )
    else:
        lines.append("沒有持續失敗的題目。")
    lines += ["", "</details>"]

    changed_set = [d for d in report.cases if d.status in ("added", "removed")]
    if changed_set:
        lines += ["", f"### 題目集合變動（{len(changed_set)}）", ""]
        lines += _table(
            ["題目", "類別", "變動"],
            [[d.case_id, d.category, STATUS_LABELS[d.status]] for d in changed_set],
        )

    return "\n".join(lines) + "\n"


def write_markdown(path: str | Path, report: DiffReport, gate: GateResult | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown(report, gate), encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


def _safe_text(value: str) -> str:
    """避免試算表把開頭為 = + - @ 的文字當成公式執行（CSV injection）。"""
    return "'" + value if value[:1] in ("=", "+", "-", "@") else value


def _flag(value: bool | None) -> str:
    return "" if value is None else str(value).lower()


def _num(value: float | None) -> str:
    return "" if value is None else repr(value)


def _csv_row(d: CaseDiff) -> dict[str, str]:
    return {
        "case_id": d.case_id,
        "category": d.category,
        "status": d.status,
        "baseline_pass": _flag(d.baseline_pass),
        "candidate_pass": _flag(d.candidate_pass),
        "newly_failed": ";".join(d.newly_failed),
        "newly_passed": ";".join(d.newly_passed),
        "new_hallucination": _flag(d.new_hallucination),
        "baseline_latency_ms": _num(d.baseline_latency_ms),
        "candidate_latency_ms": _num(d.candidate_latency_ms),
        "latency_delta_ms": _num(d.latency_delta_ms),
        "baseline_cost_usd": _num(d.baseline_cost_usd),
        "candidate_cost_usd": _num(d.candidate_cost_usd),
        "cost_delta_usd": _num(d.cost_delta_usd),
        "baseline_failure_reasons": _safe_text(" | ".join(d.baseline_reasons)),
        "candidate_failure_reasons": _safe_text(" | ".join(d.candidate_reasons)),
    }


def render_csv(report: DiffReport) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(_csv_row(d) for d in report.cases)
    return buffer.getvalue()


def write_csv(path: str | Path, report: DiffReport) -> Path:
    """以 UTF-8 BOM 寫入，Excel 直接開啟中文不會亂碼。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_csv(report), encoding="utf-8-sig", newline="")
    return target


# ---------------------------------------------------------------------------
# 終端機摘要
# ---------------------------------------------------------------------------


def format_text(report: DiffReport, gate: GateResult | None = None) -> str:
    b, c = report.baseline, report.candidate
    lines = [
        f"Baseline  {b.version_tag}  ({b.run_id})",
        f"Candidate {c.version_tag}  ({c.run_id})",
        f"  通過率     {b.pass_rate:.1%} -> {c.pass_rate:.1%}"
        f"（{report.pass_rate_delta * 100:+.1f} pp）",
        f"  平均延遲   {_ms(b.avg_latency_ms)} -> {_ms(c.avg_latency_ms)}"
        f"（{_signed_ms(report.avg_latency_delta_ms)}）",
        f"  P95 延遲   {_ms(b.p95_latency_ms)} -> {_ms(c.p95_latency_ms)}"
        f"（{_signed_ms(report.p95_latency_delta_ms)}）",
        f"  單次成本   {_usd(b.cost_per_task_usd, 6)} -> {_usd(c.cost_per_task_usd, 6)}"
        f"（{_signed_pct(report.cost_per_task_delta_pct)}）",
        f"  月成本     1 萬次 {_signed_usd(report.monthly_cost_delta_usd)}"
        f" | 10 萬次 {_signed_usd(report.monthly_cost_delta_usd_100k)}",
        f"  退化 {len(report.regressed_cases)}：{', '.join(report.regressed_cases) or '-'}",
        f"  修好 {len(report.fixed_cases)}：{', '.join(report.fixed_cases) or '-'}",
        f"  持續失敗 {len(report.persistent_failures)}："
        f"{', '.join(report.persistent_failures) or '-'}",
    ]
    if not report.same_dataset:
        lines.append("  注意：兩次 run 的資料集不同")
    if gate is not None:
        lines.append(f"Gate: {gate.status}")
        lines += [f"  [{'OK' if ch.passed else 'FAIL'}] {ch.detail}" for ch in gate.checks]
    return "\n".join(lines)
