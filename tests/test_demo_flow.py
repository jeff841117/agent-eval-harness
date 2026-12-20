"""scripts/demo_ci_flow.py：端到端 CI 流程（v1 → v2 PASS → v3 BLOCKED）與並發壓測。"""

import re
from pathlib import Path

import pytest

from eval_harness.cli import EXIT_GATE_FAIL, EXIT_OK
from scripts import demo_ci_flow as demo
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> tuple[demo.FlowResult, list[str], Path]:
    tmp = tmp_path_factory.mktemp("demo")
    lines: list[str] = []
    result = demo.run_flow(
        tmp / "demo.sqlite3", reports=tmp / "reports", stress_runs=4, log=lines.append
    )
    return result, lines, tmp / "reports"


def test_flow_gates_v2_pass_and_v3_blocked(flow: tuple[demo.FlowResult, list[str], Path]) -> None:
    result, _, _ = flow
    assert result.ok
    v2, v3 = result.candidates
    assert (v2.summary.version_tag, v2.exit_code, v2.gate.status) == (
        "v2_prompt_tuned",
        EXIT_OK,
        "PASS",
    )
    assert (v3.summary.version_tag, v3.exit_code, v3.gate.status) == (
        "v3_regressed_costly",
        EXIT_GATE_FAIL,
        "FAIL",
    )
    assert sorted(v3.report.regressed_cases) == ["EDGE-003", "HALU-001", "HALU-006", "JSON-001"]
    assert v2.report.regressed_cases == []


def test_flow_measures_the_headline_numbers(flow: tuple[demo.FlowResult, list[str], Path]) -> None:
    result, lines, _ = flow
    v3 = result.candidates[1]
    assert result.baseline.passed_cases == 25
    assert v3.report.cost_per_task_delta_pct == pytest.approx(225.2, abs=0.05)
    assert v3.report.monthly_cost_delta_usd == pytest.approx(115.82, abs=0.005)
    text = "\n".join(lines)
    assert "-> exit 0：PASS" in text
    assert "-> exit 1：BLOCKED" in text
    assert "擋下 4 題退化，其中 3 題是新增幻覺" in text


def test_flow_exports_gate_reports(flow: tuple[demo.FlowResult, list[str], Path]) -> None:
    _, _, reports = flow
    for name in ("v1_baseline_vs_v2_prompt_tuned", "v1_baseline_vs_v3_regressed_costly"):
        assert (reports / f"{name}.md").read_text(encoding="utf-8").startswith("## Agent Eval")
        assert (reports / f"{name}.csv").stat().st_size > 0


def test_stress_runs_are_identical_and_persisted(
    flow: tuple[demo.FlowResult, list[str], Path],
) -> None:
    stress = flow[0].stress
    assert stress is not None
    assert (stress.runs, stress.cases, stress.errors) == (4, 120, 0)
    assert stress.identical and stress.persisted


def test_main_returns_0_and_prints_summary_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert demo.main(["--db", str(tmp_path / "d.sqlite3"), "--stress-runs", "0"]) == 0
    out = capsys.readouterr().out
    assert "結論：符合預期" in out
    assert "| `v3_regressed_costly` |" in out
    assert "[壓測]" not in out


def test_main_returns_1_when_outcome_is_unexpected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 假設有人把 v3 標成「預期通過」：Gate 實際擋下，示範必須回報不符合預期
    monkeypatch.setattr(demo, "CANDIDATES", (("v3_regressed_costly", EXIT_OK),))
    assert demo.main(["--db", str(tmp_path / "d.sqlite3"), "--stress-runs", "0"]) == 1
    out = capsys.readouterr().out
    assert "不符合預期" in out


def test_default_database_is_temporary(capsys: pytest.CaptureFixture[str]) -> None:
    assert demo.main(["--stress-runs", "0"]) == 0
    path = re.search(r"資料庫 (.+demo\.sqlite3)", capsys.readouterr().out)
    assert path and not Path(path.group(1)).exists()


def test_script_does_not_touch_the_project_database() -> None:
    assert "eval_runs.sqlite3" not in (ROOT / "scripts" / "demo_ci_flow.py").read_text("utf-8")
