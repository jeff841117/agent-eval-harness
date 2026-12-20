import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

from eval_harness.cli import EXIT_GATE_FAIL, EXIT_OK, EXIT_USAGE, main
from tests.conftest import ROOT

V1, V2, V3 = "v1_baseline", "v2_prompt_tuned", "v3_regressed_costly"


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("cli") / "eval.sqlite3"
    for version in (V1, V2, V3):
        assert main(["run", "--version", version, "--db", str(path), "--run-id", version]) == 0
    return path


def _gate(db: Path, baseline: str, candidate: str, *extra: str) -> int:
    return main(["gate", "--db", str(db), "--baseline", baseline, "--candidate", candidate, *extra])


# --- DoD：gate 的 exit code ----------------------------------------------------------


def test_gate_passes_for_v2(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _gate(db, V1, V2) == EXIT_OK
    assert "Gate: PASS" in capsys.readouterr().out


def test_gate_fails_for_v3_with_regressions_and_cost(
    db: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _gate(db, V1, V3) == EXIT_GATE_FAIL
    out = capsys.readouterr().out
    assert "Gate: FAIL" in out
    assert "退化 4：JSON-001, HALU-001, HALU-006, EDGE-003" in out
    assert "單次成本上升超過 15%" in out
    assert "新增 3 題幻覺失敗" in out


def test_gate_as_a_real_process(db: Path) -> None:
    """CI 會直接執行指令並看 exit code，這裡用子程序確認。"""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

    def run(candidate: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "eval_harness.cli", "gate", "--db", str(db),
             "--baseline", V1, "--candidate", candidate],
            cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", check=False,
        )  # fmt: skip

    passed, failed = run(V2), run(V3)
    assert passed.returncode == 0, passed.stderr
    assert failed.returncode == 1, failed.stderr
    assert "Gate: FAIL" in failed.stdout


def test_gate_thresholds_from_flags(db: Path) -> None:
    relaxed = ("--max-pass-rate-drop", "15", "--max-cost-increase", "300")
    assert _gate(db, V1, V3, *relaxed) == EXIT_GATE_FAIL  # 幻覺仍會擋
    assert _gate(db, V1, V3, *relaxed, "--allow-new-hallucinations") == EXIT_OK
    assert _gate(db, V1, V2, "--max-p95-increase", "0") == EXIT_OK  # v2 比 v1 快


def test_latest_refs(db: Path) -> None:
    assert _gate(db, f"latest:{V1}", f"latest:{V3}") == EXIT_GATE_FAIL
    assert _gate(db, f"latest:{V1}", f"latest:{V2}") == EXIT_OK


# --- 匯出 ------------------------------------------------------------------------------


def test_compare_exports_markdown_and_csv(db: Path, tmp_path: Path) -> None:
    md, csv_path = tmp_path / "report.md", tmp_path / "report.csv"
    code = main([
        "compare", "--db", str(db), "--baseline", V1, "--candidate", V3,
        "--export-md", str(md), "--export-csv", str(csv_path),
    ])  # fmt: skip
    assert code == EXIT_OK  # compare 只報告，不擋
    text = md.read_text(encoding="utf-8")
    assert text.startswith("## Agent Eval 對比報告：❌ FAIL")
    assert "### 退化題目（4）" in text
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
    assert {r["case_id"] for r in rows if r["status"] == "regressed"} == {
        "JSON-001", "HALU-001", "HALU-006", "EDGE-003",
    }  # fmt: skip


def test_gate_can_export_report_too(db: Path, tmp_path: Path) -> None:
    md = tmp_path / "gate.md"
    assert _gate(db, V1, V2, "--export-md", str(md)) == EXIT_OK
    assert md.read_text(encoding="utf-8").startswith("## Agent Eval 對比報告：✅ PASS")


# --- 其他子指令與錯誤 --------------------------------------------------------------------


def test_list_shows_runs(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", "--db", str(db)]) == EXIT_OK
    out = capsys.readouterr().out
    assert all(v in out for v in (V1, V2, V3))
    assert main(["list", "--db", str(db), "--version", V2]) == EXIT_OK
    out = capsys.readouterr().out
    assert V2 in out and V3 not in out


@pytest.mark.parametrize(
    "args",
    [
        ["gate", "--baseline", "nope", "--candidate", V2],
        ["gate", "--baseline", "latest:v9", "--candidate", V2],
        ["gate", "--baseline", V1, "--candidate", V2, "--max-pass-rate-drop", "-1"],
        ["run", "--version", V1, "--run-id", V1],
        ["run", "--version", V1, "--concurrency", "0"],
        ["run", "--version", V1, "--dataset", "missing.json"],
    ],
)
def test_usage_errors_exit_2(db: Path, args: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*args, "--db", str(db)]) == EXIT_USAGE
    assert capsys.readouterr().err.startswith("錯誤：")


def test_missing_database_exits_2(tmp_path: Path) -> None:
    missing = tmp_path / "none.sqlite3"
    assert _gate(missing, V1, V2) == EXIT_USAGE
    assert not missing.exists(), "gate 不應建立空資料庫"


def test_argparse_errors_exit_2() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["gate", "--baseline", V1])
    assert exc.value.code == EXIT_USAGE
