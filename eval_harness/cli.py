"""命令列入口：`python -m eval_harness.cli <子指令>`（安裝後也可用 `eval-harness`）。

子指令：
  run      跑一次評測並寫入 SQLite
  list     列出歷史 run
  compare  比對兩次 run，可匯出 Markdown / CSV
  gate     CI 回歸門檻：通過 exit 0，未通過 exit 1
  serve    啟動 API 與儀表板（需要 uvicorn）

`--baseline` / `--candidate` 可以填 run_id，或 `latest`、`latest:<version_tag>`（該版本最新一次）。

exit code：0 成功或 Gate 通過；1 Gate 未通過；2 使用錯誤（參數錯、找不到 run、費率表缺模型等）。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from eval_harness.diff import DiffReport, GatePolicy, GateResult, compare_runs, evaluate_gate
from eval_harness.pricing import PriceBook, UnknownModelError
from eval_harness.report import format_text, write_csv, write_markdown
from eval_harness.runner import (
    DEFAULT_CASE_TIMEOUT_S,
    DEFAULT_CONCURRENCY,
    DEFAULT_DATASET,
    format_summary,
    run_eval,
)
from eval_harness.schemas import RunDetail, load_dataset
from eval_harness.storage import (
    EvalStore,
    RunAlreadyExistsError,
    RunNotFoundError,
    resolve_run_id,
)

EXIT_OK = 0
EXIT_GATE_FAIL = 1
EXIT_USAGE = 2
DEFAULT_DB = Path("eval_runs.sqlite3")


class CliError(Exception):
    """使用錯誤：印出訊息並以 exit code 2 結束。"""


def _case_timeout(value: float) -> float | None:
    """`--case-timeout`：秒數，0 代表不限時。"""
    if value < 0 or value != value:  # 負數或 NaN
        raise CliError("--case-timeout 必須大於或等於 0（0 代表不限時）")
    return None if value == 0 else value


def _load_pair(store: EvalStore, baseline: str, candidate: str) -> tuple[RunDetail, RunDetail]:
    base_id, cand_id = resolve_run_id(store, baseline), resolve_run_id(store, candidate)
    if base_id == cand_id:
        print(f"警告：baseline 與 candidate 是同一次 run（{base_id}）", file=sys.stderr)
    return store.get_run(base_id), store.get_run(cand_id)


def _policy(args: argparse.Namespace) -> GatePolicy:
    return GatePolicy(
        max_pass_rate_drop_pp=args.max_pass_rate_drop,
        max_cost_per_task_increase_pct=args.max_cost_increase,
        fail_on_new_hallucination=not args.allow_new_hallucinations,
        require_same_dataset=not args.allow_dataset_mismatch,
        max_p95_latency_increase_pct=args.max_p95_increase,
    )


def _open_existing_store(path: Path) -> EvalStore:
    if not path.exists():
        raise CliError(f"找不到資料庫 {path}，請先執行 run")
    return EvalStore(path)


# ---------------------------------------------------------------------------
# 子指令
# ---------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    from targets.mock_agent import MockAgent

    if args.concurrency < 1:
        raise CliError("--concurrency 至少為 1")
    _case_timeout(args.case_timeout)  # 開資料庫前先檢查參數
    dataset = load_dataset(args.dataset)
    price_book = PriceBook.from_json(args.prices) if args.prices else PriceBook()
    with EvalStore(args.db) as store:
        detail = asyncio.run(
            run_eval(
                MockAgent(args.version),
                dataset,
                price_book=price_book,
                store=store,
                concurrency=args.concurrency,
                run_id=args.run_id,
                case_timeout_s=_case_timeout(args.case_timeout),
            )
        )
    print(format_summary(detail))
    print(f"  已寫入   {Path(args.db).resolve()}")
    return EXIT_OK


def cmd_list(args: argparse.Namespace) -> int:
    with _open_existing_store(args.db) as store:
        runs = store.list_runs(version_tag=args.version, limit=args.limit)
    if not runs:
        print("沒有任何 run")
        return EXIT_OK
    widths = (19, 7, 9, 11, 22)
    header = ("建立時間 (UTC)", "通過率", "P95", "單次成本", "版本")
    print(_row(header, widths) + "  run_id")
    for s in runs:
        cells = (
            s.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            f"{s.pass_rate:.1%}",
            f"{s.p95_latency_ms:,.0f}ms",
            f"${s.cost_per_task_usd:.6f}",
            s.version_tag,
        )
        print(_row(cells, widths) + f"  {s.run_id}")
    return EXIT_OK


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _row(cells: Sequence[str], widths: Sequence[int]) -> str:
    """終端機表格列：中文字佔兩格；第一欄與最後一欄靠左，數字欄靠右。"""
    parts = []
    for index, (text, width) in enumerate(zip(cells, widths, strict=True)):
        pad = " " * max(width - _display_width(text), 0)
        numeric = 0 < index < len(cells) - 1
        parts.append(pad + text if numeric else text + pad)
    return "  ".join(parts)


def _export(args: argparse.Namespace, report: DiffReport, gate: GateResult) -> None:
    if args.export_md:
        print(f"已匯出 Markdown：{write_markdown(args.export_md, report, gate)}")
    if args.export_csv:
        print(f"已匯出 CSV：{write_csv(args.export_csv, report)}")


def cmd_compare(args: argparse.Namespace) -> int:
    with _open_existing_store(args.db) as store:
        baseline, candidate = _load_pair(store, args.baseline, args.candidate)
    report = compare_runs(baseline, candidate)
    gate = evaluate_gate(report, _policy(args))
    print(format_text(report, gate))
    _export(args, report, gate)
    return EXIT_OK


def cmd_gate(args: argparse.Namespace) -> int:
    with _open_existing_store(args.db) as store:
        baseline, candidate = _load_pair(store, args.baseline, args.candidate)
    report = compare_runs(baseline, candidate)
    gate = evaluate_gate(report, _policy(args))
    print(format_text(report, gate))
    _export(args, report, gate)
    return EXIT_OK if gate.passed else EXIT_GATE_FAIL


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        raise CliError("serve 需要 uvicorn，請先執行 pip install uvicorn") from exc
    from eval_harness.api import create_app

    if not 0 < args.port < 65536:
        raise CliError("--port 必須介於 1 到 65535")
    app = create_app(
        db_path=args.db,
        dataset_path=args.dataset,
        price_book=PriceBook.from_json(args.prices) if args.prices else None,
        case_timeout_s=_case_timeout(args.case_timeout),
    )
    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(
        f"儀表板：http://{shown_host}:{args.port}/   API 文件：http://{shown_host}:{args.port}/docs"
    )
    print(f"資料庫：{Path(args.db).resolve()}（按 Ctrl+C 結束）")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return EXIT_OK


# ---------------------------------------------------------------------------
# 參數
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    from targets.mock_agent import MOCK_VERSIONS

    db = argparse.ArgumentParser(add_help=False)
    db.add_argument("--db", type=Path, default=DEFAULT_DB, help=f"SQLite 檔案（預設 {DEFAULT_DB}）")

    pair = argparse.ArgumentParser(add_help=False)
    pair.add_argument("--baseline", required=True, help="基準 run：run_id、latest 或 latest:<版本>")
    pair.add_argument(
        "--candidate", required=True, help="候選 run：run_id、latest 或 latest:<版本>"
    )
    pair.add_argument("--export-md", type=Path, help="匯出 Markdown 對比報告")
    pair.add_argument("--export-csv", type=Path, help="匯出逐題 CSV 明細")

    defaults = GatePolicy()
    policy = argparse.ArgumentParser(add_help=False)
    policy.add_argument(
        "--max-pass-rate-drop",
        type=float,
        default=defaults.max_pass_rate_drop_pp,
        help="通過率最多可下降幾個百分點（預設 %(default)s）",
    )
    policy.add_argument(
        "--max-cost-increase",
        type=float,
        default=defaults.max_cost_per_task_increase_pct,
        help="單次成本最多可上升幾 %%（預設 %(default)s）",
    )
    policy.add_argument(
        "--max-p95-increase",
        type=float,
        default=defaults.max_p95_latency_increase_pct,
        help="P95 延遲最多可上升幾 %%（預設不檢查）",
    )
    policy.add_argument(
        "--allow-new-hallucinations", action="store_true", help="新增幻覺失敗時不判定 FAIL"
    )
    policy.add_argument(
        "--allow-dataset-mismatch", action="store_true", help="資料集不同時不判定 FAIL"
    )

    parser = argparse.ArgumentParser(
        prog="eval-harness", description="Agent 自動化評測與成本監控台"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="<子指令>")

    run = sub.add_parser("run", parents=[db], help="跑一次評測並寫入 SQLite")
    run.add_argument(
        "--version",
        "--target",
        dest="version",
        required=True,
        choices=MOCK_VERSIONS,
        help="受測版本",
    )
    run.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="資料集 JSON")
    run.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="並發上限")
    run.add_argument("--prices", type=Path, help="額外的費率 JSON")
    run.add_argument("--run-id", help="指定 run_id（預設自動產生）")
    run.add_argument(
        "--case-timeout",
        type=float,
        default=DEFAULT_CASE_TIMEOUT_S,
        help="單題時限（秒，預設 %(default)s；0 代表不限時）",
    )
    run.set_defaults(handler=cmd_run)

    lst = sub.add_parser("list", parents=[db], help="列出歷史 run")
    lst.add_argument("--version", help="只列出這個版本")
    lst.add_argument("--limit", type=int, default=20)
    lst.set_defaults(handler=cmd_list)

    compare = sub.add_parser("compare", parents=[db, pair, policy], help="比對兩次 run 並匯出報告")
    compare.set_defaults(handler=cmd_compare)

    gate = sub.add_parser(
        "gate", parents=[db, pair, policy], help="CI 門檻判定（通過 0／未通過 1）"
    )
    gate.set_defaults(handler=cmd_gate)

    serve = sub.add_parser("serve", parents=[db], help="啟動 API 與儀表板")
    serve.add_argument("--host", default="127.0.0.1", help="監聽位址（預設只接受本機連線）")
    serve.add_argument("--port", type=int, default=8000, help="連接埠（預設 8000）")
    serve.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="觸發評測用的資料集")
    serve.add_argument("--prices", type=Path, help="額外的費率 JSON")
    serve.add_argument(
        "--case-timeout",
        type=float,
        default=DEFAULT_CASE_TIMEOUT_S,
        help="觸發評測時的單題時限（秒，預設 %(default)s；0 代表不限時）",
    )
    serve.add_argument(
        "--log-level", default="info", choices=("critical", "error", "warning", "info", "debug")
    )
    serve.set_defaults(handler=cmd_serve)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (
        CliError,
        RunNotFoundError,
        RunAlreadyExistsError,
        UnknownModelError,
        FileNotFoundError,
        ValidationError,
        ValueError,
    ) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
