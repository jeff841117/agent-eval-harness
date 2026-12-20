"""README 與實測一致：數據表、內文引用的數字、貼上的終端機輸出、程式碼範例的語法。"""

import re
from pathlib import Path

import pytest

from scripts import demo_ci_flow as demo
from tests.conftest import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> demo.FlowResult:
    db = tmp_path_factory.mktemp("readme") / "demo.sqlite3"
    return demo.run_flow(db, stress_runs=0, log=lambda _: None)


def _marked_table() -> str:
    match = re.search(
        re.escape(demo.TABLE_START) + r"\n(.*?)\n" + re.escape(demo.TABLE_END), README, re.S
    )
    assert match, "README 缺少 demo-table 標記"
    return match.group(1)


def test_readme_table_is_exactly_what_the_demo_measures(flow: demo.FlowResult) -> None:
    assert _marked_table() == demo.markdown_table(flow)


def test_pasted_terminal_output_shows_the_same_table(flow: demo.FlowResult) -> None:
    # 一次在標記區塊，一次在貼上的完整終端機輸出裡
    assert README.count(demo.markdown_table(flow)) == 2


def test_numbers_quoted_in_prose_match_the_demo(flow: demo.FlowResult) -> None:
    v2, v3 = (c.report for c in flow.candidates)
    quoted = [
        f"準確率 {v2.pass_rate_delta * 100:+.1f} pp",
        f"修好 {'、'.join(v2.fixed_cases)} 三題",
        f"單次成本 {v2.cost_per_task_delta_pct:+.1f}%，P95 快 {-v2.p95_latency_delta_ms:,.0f} ms",
        f"準確率 {v3.pass_rate_delta * 100:+.1f} pp",
        f"單次成本 {v3.cost_per_task_delta_pct:+.1f}%，"
        f"每月 1 萬次就多花 ${v3.monthly_cost_delta_usd:,.2f}",
        f"新增 {len(v3.new_hallucination_cases)} 題幻覺：{'、'.join(v3.new_hallucination_cases)}",
        f"{len(v3.regressed_cases)} 題退化逐題列出：{'、'.join(v3.regressed_cases)}",
    ]
    missing = [text for text in quoted if text not in README]
    assert missing == []


def test_architecture_diagram_separates_the_two_grading_layers() -> None:
    diagram = re.search(r"```mermaid\n(.*?)```", README, re.S)
    assert diagram, "README 缺少 Mermaid 架構圖"
    body = diagram.group(1)
    assert 'subgraph DET["確定性評分層' in body
    assert 'subgraph LLM["可插拔 LLM 評分層' in body
    for grader in (
        "ToolCallGrader",
        "FormatGrader",
        "GroundingGrader",
        "LatencyGrader",
        "JudgeClient",
    ):
        assert grader in body


@pytest.mark.parametrize(
    "block", re.findall(r"```python\n(.*?)```", README, re.S), ids=lambda b: b.split("\n")[0][:40]
)
def test_python_examples_are_valid_syntax(block: str) -> None:
    compile(block, "README.md", "exec")


def test_referenced_paths_exist() -> None:
    for path in re.findall(
        r"`((?:eval_harness|targets|examples|scripts|tests|dashboard|datasets)/[\w./-]+)`", README
    ):
        assert (ROOT / Path(path)).exists(), path
