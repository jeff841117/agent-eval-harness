"""端到端 CI 流程示範：依序評測 v1_baseline → v2_prompt_tuned → v3_regressed_costly，
每個候選版本都用 CLI 的 `gate` 與 v1 比較，就像 PR 的 CI 會做的事；最後做一次並發壓測。

    python scripts/demo_ci_flow.py                          # 用暫存資料庫，跑完即刪
    python scripts/demo_ci_flow.py --db demo.sqlite3 --reports reports/demo
    python scripts/demo_ci_flow.py --stress-runs 50         # 壓測次數（0 = 不壓測）

exit code：v2 判定 PASS、v3 判定 BLOCKED（符合預期），且壓測結果全部一致時為 0，否則為 1。

所有評測數字都來自確定性的 mock agent（延遲與 token 由公式模擬，成本依 mock 費率計算），
任何機器重跑都完全相同；只有壓測耗時會因機器而異。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # 讓 `python scripts/demo_ci_flow.py` 不必先安裝套件
    sys.path.insert(0, str(ROOT))

from eval_harness.cli import EXIT_GATE_FAIL, EXIT_OK  # noqa: E402
from eval_harness.cli import main as cli_main  # noqa: E402
from eval_harness.diff import DiffReport, GateResult, compare_runs, evaluate_gate  # noqa: E402
from eval_harness.runner import DEFAULT_DATASET, new_run_id, run_eval  # noqa: E402
from eval_harness.schemas import RunDetail, RunSummary, load_dataset  # noqa: E402
from eval_harness.storage import EvalStore  # noqa: E402
from targets.mock_agent import MockAgent  # noqa: E402

BASELINE = "v1_baseline"
CANDIDATES: tuple[tuple[str, int], ...] = (
    ("v2_prompt_tuned", EXIT_OK),  # 預期 Gate PASS
    ("v3_regressed_costly", EXIT_GATE_FAIL),  # 預期 Gate BLOCKED
)
DEFAULT_STRESS_RUNS = 50
TABLE_START = "<!-- demo-table:start -->"
TABLE_END = "<!-- demo-table:end -->"

Log = Callable[[str], None]


@dataclass(frozen=True)
class CandidateResult:
    summary: RunSummary
    report: DiffReport
    gate: GateResult
    exit_code: int
    expected_exit: int

    @property
    def as_expected(self) -> bool:
        return self.exit_code == self.expected_exit and self.gate.passed == (
            self.exit_code == EXIT_OK
        )


@dataclass(frozen=True)
class StressResult:
    runs: int
    cases: int
    elapsed_s: float
    errors: int
    identical: bool
    persisted: bool

    @property
    def ok(self) -> bool:
        return self.errors == 0 and self.identical and self.persisted


@dataclass
class FlowResult:
    baseline: RunSummary
    candidates: list[CandidateResult] = field(default_factory=list)
    stress: StressResult | None = None

    @property
    def ok(self) -> bool:
        stress_ok = self.stress is None or self.stress.ok
        return stress_ok and all(c.as_expected for c in self.candidates)


# ---------------------------------------------------------------------------
# 數字格式（與 CLI / Markdown 報告一致）
# ---------------------------------------------------------------------------


def _usd(value: float, digits: int = 2) -> str:
    return f"${value:,.{digits}f}"


def _signed_usd(value: float) -> str:
    return f"{'+' if value >= 0 else '-'}${abs(value):,.2f}"


def _rate(s: RunSummary) -> str:
    return f"{s.pass_rate:.1%}（{s.passed_cases}/{s.total_cases}）"


def _ms(value: float) -> str:
    return f"{value:,.0f} ms"


def markdown_table(result: FlowResult) -> str:
    """v1 / v2 / v3 數據對比表（README 直接嵌入這張表，測試會比對兩者完全相同）。"""
    b = result.baseline
    lines = [
        "| 版本 | 準確率 | P95 延遲 | 單次成本 | 月成本（1 萬次） | 月成本差（vs v1） "
        "| 退化 / 修好 | CI Gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        f"| `{b.version_tag}` | {_rate(b)} | {_ms(b.p95_latency_ms)} "
        f"| {_usd(b.cost_per_task_usd, 6)} | {_usd(b.projected_monthly_cost_10k)} | — | — | 基準 |",
    ]
    for c in result.candidates:
        s, r = c.summary, c.report
        pct = (
            "無法計算"
            if r.cost_per_task_delta_pct is None
            else f"{r.cost_per_task_delta_pct:+.1f}%"
        )
        verdict = "**PASS**" if c.gate.passed else "**BLOCKED**"
        lines.append(
            f"| `{s.version_tag}` | {_rate(s)} | {_ms(s.p95_latency_ms)} "
            f"| {_usd(s.cost_per_task_usd, 6)}（{pct}） | {_usd(s.projected_monthly_cost_10k)} "
            f"| {_signed_usd(r.monthly_cost_delta_usd)} "
            f"| {len(r.regressed_cases)} / {len(r.fixed_cases)} | {verdict} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 流程
# ---------------------------------------------------------------------------


def _cli(args: Sequence[str]) -> tuple[int, str]:
    """在同一個行程裡呼叫 CLI（與 `python -m eval_harness.cli ...` 走同一段程式），收下輸出。"""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        code = cli_main(list(args))
    return code, buffer.getvalue()


def _command(args: Sequence[str]) -> str:
    shown = [a for i, a in enumerate(args) if a != "--db" and (i == 0 or args[i - 1] != "--db")]
    return "  $ eval-harness " + " ".join(shown)


def _run_version(version: str, db: Path, dataset: Path, log: Log) -> RunSummary:
    run_id = new_run_id(version, datetime.now(UTC))
    args = ["run", "--version", version, "--dataset", str(dataset), "--db", str(db)]
    args += ["--run-id", run_id]
    log(_command([a for a in args if a not in (str(dataset), "--dataset")]))
    code, output = _cli(args)
    if code != EXIT_OK:
        raise RuntimeError(f"評測 {version} 失敗（exit {code}）：\n{output}")
    with EvalStore(db) as store:
        s = store.get_summary(run_id)
    log(
        f"    準確率 {_rate(s)} | P95 {_ms(s.p95_latency_ms)}"
        f" | 單次成本 {_usd(s.cost_per_task_usd, 6)}"
        f" | 月成本（1 萬次） {_usd(s.projected_monthly_cost_10k)}"
    )
    return s


def _gate(
    baseline: RunSummary,
    candidate: RunSummary,
    expected_exit: int,
    db: Path,
    reports: Path | None,
    log: Log,
) -> CandidateResult:
    args = ["gate", "--db", str(db), "--baseline", baseline.run_id, "--candidate", candidate.run_id]
    if reports is not None:
        stem = reports / f"{baseline.version_tag}_vs_{candidate.version_tag}"
        args += ["--export-md", f"{stem}.md", "--export-csv", f"{stem}.csv"]
    log(_command(args[:7]))
    code, _ = _cli(args)
    with EvalStore(db) as store:
        report = compare_runs(store.get_run(baseline.run_id), store.get_run(candidate.run_id))
    gate = evaluate_gate(report)
    result = CandidateResult(candidate, report, gate, code, expected_exit)

    verdict = "PASS（准許合併）" if code == EXIT_OK else "BLOCKED（擋下合併）"
    log(f"    -> exit {code}：{verdict}{'' if result.as_expected else '  <-- 不符合預期！'}")
    log(
        f"       準確率 {report.pass_rate_delta * 100:+.1f} pp"
        f" | P95 {report.p95_latency_delta_ms:+,.0f} ms"
        f" | 單次成本 {report.cost_per_task_delta_pct:+.1f}%"
        f" | 月成本（1 萬次） {_signed_usd(report.monthly_cost_delta_usd)}"
    )
    log(f"       修好 {len(report.fixed_cases)} 題：{', '.join(report.fixed_cases) or '-'}")
    log(f"       退化 {len(report.regressed_cases)} 題：{', '.join(report.regressed_cases) or '-'}")
    if not gate.passed:
        failed = [c.label for c in gate.checks if not c.passed]
        log(f"       未通過的檢查：{'、'.join(failed)}")
        log(
            f"       擋下 {len(report.regressed_cases)} 題退化，其中 "
            f"{len(report.new_hallucination_cases)} 題是新增幻覺："
            f"{', '.join(report.new_hallucination_cases) or '-'}"
        )
    if reports is not None:
        log(f"       報告：{stem}.md、{stem}.csv")
    return result


async def _stress_async(dataset_path: Path, reference: RunDetail, runs: int) -> StressResult:
    dataset = load_dataset(dataset_path)
    with EvalStore(":memory:") as store:
        started = time.perf_counter()
        outcomes = await asyncio.gather(
            *(
                run_eval(
                    MockAgent(BASELINE),
                    dataset,
                    store=store,
                    run_id=f"stress-{i:03d}",
                    created_at=reference.summary.created_at,
                )
                for i in range(runs)
            ),
            return_exceptions=True,
        )
        elapsed = time.perf_counter() - started
        details = [o for o in outcomes if isinstance(o, RunDetail)]
        expected_summary = reference.summary.model_dump(exclude={"run_id"})
        identical = len(details) == runs and all(
            d.results == reference.results
            and d.summary.model_dump(exclude={"run_id"}) == expected_summary
            for d in details
        )
        persisted = len(store.list_runs(limit=None)) == runs and all(
            store.get_run(d.summary.run_id) == d for d in details
        )
    return StressResult(
        runs=runs,
        cases=runs * len(dataset.cases),
        elapsed_s=elapsed,
        errors=runs - len(details),
        identical=identical,
        persisted=persisted,
    )


def run_flow(
    db: Path,
    *,
    dataset: Path = DEFAULT_DATASET,
    reports: Path | None = None,
    stress_runs: int = DEFAULT_STRESS_RUNS,
    log: Log = print,
) -> FlowResult:
    log(f"[1/{len(CANDIDATES) + 1}] 建立基準：{BASELINE}")
    baseline = _run_version(BASELINE, db, dataset, log)
    result = FlowResult(baseline=baseline)
    for step, (version, expected_exit) in enumerate(CANDIDATES, start=2):
        expected = "PASS" if expected_exit == EXIT_OK else "BLOCKED"
        log("")
        log(f"[{step}/{len(CANDIDATES) + 1}] 候選版本：{version}（預期 Gate {expected}）")
        candidate = _run_version(version, db, dataset, log)
        result.candidates.append(_gate(baseline, candidate, expected_exit, db, reports, log))

    if stress_runs > 0:
        with EvalStore(db) as store:
            reference = store.get_run(baseline.run_id)
        log("")
        log(
            f"[壓測] 同時跑 {stress_runs} 次 {BASELINE}（每次並發 5 題），"
            "全部寫進同一個 SQLite，再逐筆比對"
        )
        stress = asyncio.run(_stress_async(dataset, reference, stress_runs))
        result.stress = stress
        rate = stress.cases / stress.elapsed_s if stress.elapsed_s else float("inf")
        log(
            f"    {stress.cases:,} 題，耗時 {stress.elapsed_s:.2f} 秒"
            f"（約 {rate:,.0f} 題/秒，因機器而異）"
            f" | 例外 {stress.errors}"
        )
        log(
            f"    結果與基準完全一致：{'是' if stress.identical else '否'}"
            f" | {stress.runs} 次都完整寫入並讀回：{'是' if stress.persisted else '否'}"
        )
    return result


# ---------------------------------------------------------------------------
# 命令列
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="端到端 CI 流程示範（v1 → v2 → v3）")
    parser.add_argument("--db", type=Path, help="SQLite 檔案（預設用暫存資料庫，跑完即刪）")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="資料集 JSON")
    parser.add_argument("--reports", type=Path, help="把兩次 Gate 的 Markdown / CSV 報告存到這裡")
    parser.add_argument(
        "--stress-runs",
        type=int,
        default=DEFAULT_STRESS_RUNS,
        help="壓測時同時跑幾次評測（預設 %(default)s；0 = 不壓測）",
    )
    args = parser.parse_args(argv)
    if args.stress_runs < 0:
        parser.error("--stress-runs 不可為負數")
    # 非 UTF-8 終端機（例如 Windows 導向檔案時）遇到無法顯示的字元以 ? 取代，不讓示範中斷
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    with tempfile.TemporaryDirectory(prefix="eval-demo-", ignore_cleanup_errors=True) as tmp:
        db = args.db or Path(tmp) / "demo.sqlite3"
        dataset = load_dataset(args.dataset)
        print("Agent Eval & Ops Harness：CI 流程示範")
        print(f"資料集 {dataset.name} v{dataset.version}（{len(dataset.cases)} 題）| 資料庫 {db}")
        print("")
        result = run_flow(
            db, dataset=args.dataset, reports=args.reports, stress_runs=args.stress_runs
        )

    print("")
    print("彙總（mock agent 確定性數據，任何機器重跑都相同）：")
    print("")
    print(markdown_table(result))
    print("")
    if result.ok:
        print("結論：符合預期。v2 通過 Gate；v3 的退化與成本暴增被擋下。")
        return 0
    print("結論：不符合預期，請檢查上面標示的步驟。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
