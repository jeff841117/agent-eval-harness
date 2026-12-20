import csv
import re
from pathlib import Path

import pytest

from eval_harness.diff import DiffReport, compare_runs, evaluate_gate
from eval_harness.report import (
    CSV_COLUMNS,
    _cell,
    _safe_text,
    format_text,
    render_markdown,
    write_csv,
    write_markdown,
)
from eval_harness.schemas import RunDetail

V1, V2, V3 = "v1_baseline", "v2_prompt_tuned", "v3_regressed_costly"
_UNESCAPED_PIPE = re.compile(r"(?<!\\)\|")


def _tables(markdown: str) -> list[list[str]]:
    tables: list[list[str]] = []
    current: list[str] = []
    for line in markdown.splitlines():
        if line.startswith("|"):
            current.append(line)
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


def _assert_well_formed_tables(markdown: str) -> int:
    tables = _tables(markdown)
    for table in tables:
        widths = {len(_UNESCAPED_PIPE.findall(row)) for row in table}
        assert len(widths) == 1, f"表格欄數不一致：{table}"
        assert len(table) >= 3, "表格至少要有標題列、分隔列與一列資料"
        assert re.fullmatch(r"\|( :?-{3}:? \|)+", table[1]), f"分隔列格式錯誤：{table[1]}"
    return len(tables)


@pytest.fixture(scope="module")
def v3_report(mock_runs: dict[str, RunDetail]) -> DiffReport:
    return compare_runs(mock_runs[V1], mock_runs[V3])


# --- Markdown ---------------------------------------------------------------------


def test_markdown_for_failing_gate(v3_report: DiffReport) -> None:
    md = render_markdown(v3_report, evaluate_gate(v3_report))
    assert md.startswith("## Agent Eval 對比報告：❌ FAIL\n")
    for heading in ("### 關鍵指標", "### CI Gate", "### 退化題目（4）", "### 修好的題目（1）"):
        assert heading in md
    assert "<details><summary>持續失敗（4）</summary>" in md and "</details>" in md
    for case_id in ("HALU-001", "HALU-006", "JSON-001", "EDGE-003", "JSON-007"):
        assert f"| {case_id} |" in md
    assert "-10.0 pp" in md and "+225.2%" in md
    assert _assert_well_formed_tables(md) == 5


def test_markdown_for_passing_gate(mock_runs: dict[str, RunDetail]) -> None:
    report = compare_runs(mock_runs[V1], mock_runs[V2])
    md = render_markdown(report, evaluate_gate(report))
    assert md.startswith("## Agent Eval 對比報告：✅ PASS\n")
    assert "沒有退化題目。" in md
    _assert_well_formed_tables(md)


def test_markdown_without_gate_has_no_gate_section(v3_report: DiffReport) -> None:
    md = render_markdown(v3_report)
    assert md.startswith("## Agent Eval 對比報告\n")
    assert "### CI Gate" not in md


def test_table_cells_are_escaped() -> None:
    assert _cell("a|b\nc") == "a\\|b<br>c"
    assert _cell("C:\\temp") == "C:\\\\temp"


def test_write_markdown_creates_non_empty_file(tmp_path: Path, v3_report: DiffReport) -> None:
    path = write_markdown(tmp_path / "nested" / "report.md", v3_report, evaluate_gate(v3_report))
    text = path.read_text(encoding="utf-8")
    assert text.strip() and text.endswith("\n")
    _assert_well_formed_tables(text)


# --- CSV ---------------------------------------------------------------------------


def test_csv_has_one_row_per_case(tmp_path: Path, v3_report: DiffReport) -> None:
    path = write_csv(tmp_path / "out" / "report.csv", v3_report)
    raw = path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "應以 UTF-8 BOM 開頭，Excel 才能正確顯示中文"
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 30
    statuses = [r["status"] for r in rows]
    assert statuses.count("regressed") == 4
    assert statuses.count("fixed") == 1
    assert statuses.count("persistent_failure") == 4
    assert statuses.count("stable_pass") == 21

    by_id = {r["case_id"]: r for r in rows}
    halu = by_id["HALU-001"]
    assert (halu["baseline_pass"], halu["candidate_pass"]) == ("true", "false")
    assert halu["new_hallucination"] == "true"
    assert halu["newly_failed"] == "grounding"
    assert "疑似幻覺" in halu["candidate_failure_reasons"]
    for row in rows:
        for column in ("baseline_latency_ms", "candidate_latency_ms", "cost_delta_usd"):
            float(row[column])
        assert float(row["latency_delta_ms"]) == pytest.approx(
            float(row["candidate_latency_ms"]) - float(row["baseline_latency_ms"])
        )


def test_csv_text_cannot_start_a_formula() -> None:
    assert _safe_text("=HYPERLINK(1)") == "'=HYPERLINK(1)"
    assert _safe_text("[tool] 漏呼叫") == "[tool] 漏呼叫"
    assert _safe_text("") == ""


# --- 終端機摘要 --------------------------------------------------------------------


def test_text_summary_mentions_gate_and_cases(v3_report: DiffReport) -> None:
    text = format_text(v3_report, evaluate_gate(v3_report))
    assert "Gate: FAIL" in text
    assert "JSON-001" in text and "JSON-007" in text
