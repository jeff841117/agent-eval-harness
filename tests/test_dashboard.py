"""儀表板靜態檢查：HTML 結構、JS 語法、安全的 DOM 寫法，以及與後端 API 的完整對齊
（路徑、HTTP 方法、查詢參數、request body 欄位、前端讀取的回應欄位）。"""

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from pydantic import BaseModel

from eval_harness.api import (
    DASHBOARD_PATH,
    CaseExpectation,
    CaseResultView,
    DatasetInfo,
    RunDetailResponse,
    TargetInfo,
    TriggerRequest,
    create_app,
)
from eval_harness.diff import CaseDiff, DiffReport, GateCheck, GatePolicy, GateResult
from eval_harness.schemas import (
    AgentTrace,
    CostBreakdown,
    GradeResult,
    JudgeVerdict,
    RunSummary,
    ToolCall,
)

VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source"}
ALLOWED_CDN = (
    "https://cdn.jsdelivr.net/npm/@tailwindcss/browser@",
    "https://cdn.jsdelivr.net/npm/chart.js@",
)


class _PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, int]] = []
        self.errors: list[str] = []
        self.ids: list[str] = []
        self.scripts: list[tuple[dict[str, str | None], str]] = []
        self.external: list[str] = []
        self._script: tuple[dict[str, str | None], list[str]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if attributes.get("id"):
            self.ids.append(str(attributes["id"]))
        for key in ("src", "href"):
            value = attributes.get(key) or ""
            if value.startswith(("http:", "https:", "//")):
                self.external.append(value)
        if tag == "script":
            self._script = (attributes, [])
        if tag not in VOID_TAGS:
            self.stack.append((tag, self.getpos()[0]))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.errors.append(f"第 {self.getpos()[0]} 行：<{tag} /> 自我閉合寫法")

    def handle_endtag(self, tag: str) -> None:
        line = self.getpos()[0]
        if tag in VOID_TAGS:
            self.errors.append(f"第 {line} 行：void 元素 <{tag}> 不應有結束標籤")
            return
        if not self.stack:
            self.errors.append(f"第 {line} 行：多出的 </{tag}>")
            return
        opened, opened_line = self.stack.pop()
        if opened != tag:
            self.errors.append(f"第 {line} 行：</{tag}> 關到第 {opened_line} 行的 <{opened}>")
        if tag == "script" and self._script is not None:
            self.scripts.append((self._script[0], "".join(self._script[1])))
            self._script = None

    def handle_data(self, data: str) -> None:
        if self._script is not None:
            self._script[1].append(data)


@pytest.fixture(scope="module")
def html() -> str:
    return DASHBOARD_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def page(html: str) -> _PageParser:
    parser = _PageParser()
    parser.feed(html)
    parser.close()
    return parser


@pytest.fixture(scope="module")
def script(page: _PageParser) -> str:
    inline = [body for attrs, body in page.scripts if "src" not in attrs]
    assert len(inline) == 1, "儀表板應只有一段內嵌 script"
    return inline[0]


@pytest.fixture(scope="module")
def api_routes() -> dict[str, APIRoute]:
    app = create_app()
    return {
        _normalize(route.path): route
        for route in app.routes
        if isinstance(route, APIRoute) and route.path.startswith("/api/")
    }


@pytest.fixture(scope="module")
def openapi() -> dict:
    return create_app().openapi()


def _normalize(path: str) -> str:
    """`/api/runs/${enc(id)}` 與 `/api/runs/{run_id}` 都轉成 `/api/runs/{}`。"""
    return re.sub(r"\{[^}]*\}", "{}", re.sub(r"\$\{[^}]*\}", "{}", path))


def _api_table(script: str) -> dict[str, tuple[str, set[str] | None]]:
    """解析 JS 的 `const API = {...}`：名稱 → (正規化路徑, 查詢參數名稱或 None)。"""
    block = re.search(r"const API = \{(.*?)\n\s*\};", script, re.S)
    assert block, "找不到 const API = {...} 定義"
    entries = re.findall(
        r"(\w+):\s*\([^)]*\)\s*=>\s*[`'](/api/[^`'?]*)(?:\?\$\{qs\(\{([^}]*)\}\)\})?[`']",
        block.group(1),
    )
    table = {}
    for name, path, query in entries:
        keys = {k.split(":")[0].strip() for k in query.split(",")} if query else None
        table[name] = (_normalize(path), keys)
    return table


# --- HTML 結構 ----------------------------------------------------------------------


def test_html_is_well_formed(html: str, page: _PageParser) -> None:
    assert html.startswith("<!DOCTYPE html>")
    assert page.errors == []
    assert page.stack == [], f"未關閉的標籤：{page.stack}"
    assert '<html lang="zh-Hant">' in html
    assert '<meta charset="utf-8">' in html


def test_element_ids_are_unique(page: _PageParser) -> None:
    duplicates = {i for i in page.ids if page.ids.count(i) > 1}
    assert duplicates == set()


def test_only_pinned_cdn_assets_with_integrity(page: _PageParser) -> None:
    external_scripts = [attrs for attrs, _ in page.scripts if "src" in attrs]
    assert len(external_scripts) == 2
    for attrs in external_scripts:
        src = str(attrs["src"])
        assert src.startswith(ALLOWED_CDN), src
        assert re.search(r"@\d+\.\d+\.\d+/", src), f"CDN 版本必須固定：{src}"
        assert str(attrs.get("integrity", "")).startswith("sha384-")
        assert attrs.get("crossorigin") == "anonymous"
    # 除了這兩個 CDN script，不載入任何外部資源（API 文件連結是同源相對路徑）
    assert sorted(page.external) == sorted(str(a["src"]) for a in external_scripts)


def test_four_core_sections_exist(page: _PageParser) -> None:
    required = {
        # 1. 頂部控制列
        "baseline-select",
        "candidate-select",
        "swap-btn",
        "trigger-select",
        "trigger-btn",
        "export-md",
        "export-csv",
        # 2. KPI 卡片區
        "kpi-grid",
        # 3. 視覺化圖表區
        "tradeoff-chart",
        "category-chart",
        # 4. 逐題回歸檢視表
        "case-filters",
        "case-rows",
    }
    assert required <= set(page.ids)


def test_kpi_cards_cover_required_metrics(script: str) -> None:
    for title in (
        "任務成功率",
        "平均 / P95 延遲",
        "單次任務成本",
        "預估月成本（10k 次/月）",
        "CI Gate",
    ):
        assert f"kpiCard('{title}'" in script
    assert "'PASS'" in script and "'BLOCKED'" in script


# --- JavaScript ---------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="沒有安裝 Node.js，無法檢查 JS 語法")
def test_script_has_no_syntax_errors(script: str, tmp_path: Path) -> None:
    source = tmp_path / "dashboard.js"
    source.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [str(shutil.which("node")), "--check", str(source)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_script_never_injects_html(script: str) -> None:
    # 資料庫裡的 agent 輸出、失敗原因都是不可信文字，只能用 textContent 寫入
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in script


def test_referenced_element_ids_exist(script: str, page: _PageParser) -> None:
    referenced = set(re.findall(r"\$\('([\w-]+)'\)", script))
    referenced |= {
        f"{name}-{part}" for name in ("tradeoff", "category") for part in ("fallback", "details")
    }
    referenced |= set(re.findall(r"\['([\w-]+-select)',", script))
    assert referenced, "沒有找到任何 $('id') 呼叫"
    assert referenced - set(page.ids) == set()


# --- 與後端 API 對齊 -----------------------------------------------------------------


def test_api_paths_match_backend_routes(script: str, api_routes: dict[str, APIRoute]) -> None:
    table = _api_table(script)
    assert {path for path, _ in table.values()} == set(api_routes)


def test_api_query_parameters_match_backend(script: str, openapi: dict) -> None:
    by_normalized = {_normalize(p): spec for p, spec in openapi["paths"].items()}
    for name, (path, keys) in _api_table(script).items():
        params = [
            p
            for operation in by_normalized[path].values()
            for p in operation.get("parameters", [])
            if p["in"] == "query"
        ]
        accepted = {p["name"] for p in params}
        required = {p["name"] for p in params if p.get("required")}
        used = keys or set()
        assert used <= accepted, f"API.{name} 傳了後端不認得的參數：{used - accepted}"
        assert required <= used, f"API.{name} 缺少必填參數：{required - used}"


def test_api_methods_match_backend(script: str, api_routes: dict[str, APIRoute]) -> None:
    table = _api_table(script)
    calls = re.findall(r"request\(\s*'([A-Z]+)'\s*,\s*API\.(\w+)\(", script)
    links = set(re.findall(r"href = API\.(\w+)\(", script))
    assert calls, "沒有找到任何 request(...) 呼叫"
    for method, name in calls:
        route = api_routes[table[name][0]]
        assert method in route.methods, f"API.{name} 用 {method}，後端只接受 {route.methods}"
    for name in links:
        assert "GET" in api_routes[table[name][0]].methods
    used = {name for _, name in calls} | links
    assert used == set(table), f"定義了但沒用到：{set(table) - used}"
    # 每個非 GET 的路由都要有前端以正確方法呼叫
    for path, route in api_routes.items():
        for method in route.methods - {"GET", "HEAD"}:
            assert (method, next(n for n, (p, _) in table.items() if p == path)) in calls


def test_trigger_body_matches_request_model(script: str) -> None:
    match = re.search(r"request\('POST',\s*API\.trigger\(\),\s*\{([^}]*)\}\)", script)
    assert match, "找不到觸發評測的 POST 呼叫"
    sent = {k.split(":")[0].strip() for k in match.group(1).split(",")}
    required = {n for n, f in TriggerRequest.model_fields.items() if f.is_required()}
    assert required <= sent <= set(TriggerRequest.model_fields)


# 前端以這些變數名稱讀取回應欄位；每個 `變數.欄位` 都必須是對應模型真的有的欄位，
# 欄位改名或打錯字時這裡會失敗，而不是在畫面上默默顯示 undefined。
FIELD_OWNERS: dict[str, type[BaseModel]] = {
    "report": DiffReport,
    "gate": GateResult,
    "policy": GatePolicy,
    "check": GateCheck,
    "diff": CaseDiff,
    "summary": RunSummary,
    "run": RunSummary,
    "b": RunSummary,
    "c": RunSummary,
    "detail": RunDetailResponse,
    "result": CaseResultView,
    "trace": AgentTrace,
    "grade": GradeResult,
    "cost": CostBreakdown,
    "expected": CaseExpectation,
    "verdict": JudgeVerdict,
    "call": ToolCall,
    "dataset": DatasetInfo,
    "target": TargetInfo,
}


def test_response_fields_read_by_dashboard_exist(script: str) -> None:
    unknown = []
    checked = 0
    for var, model in FIELD_OWNERS.items():
        for field in re.findall(rf"(?<![\w.$]){var}\.(\w+)", script):
            checked += 1
            if field not in model.model_fields:
                unknown.append(f"{var}.{field}（{model.__name__}）")
    assert unknown == []
    assert checked > 50


def test_dashboard_file_is_what_root_serves() -> None:
    assert Path(__file__).resolve().parent.parent / "dashboard" / "index.html" == DASHBOARD_PATH


# --- 數字格式與後端一致 -----------------------------------------------------------------

FORMAT_CASES = [
    (167.255, 2),  # Intl.NumberFormat 會得到 167.26；Python 與報告是 167.25
    (1.005, 2),
    (0.125, 2),  # 剛好一半：取偶數
    (0.375, 2),
    (2.5, 0),
    (3.5, 0),
    (2494.5, 0),
    (1234567.891, 2),
    (0.0, 2),
    (0.005144333333, 6),
    (115.82499999999999, 2),
    (1672.55, 2),
    (83.33333333333334, 1),
    (99.95, 1),
]


@pytest.mark.skipif(shutil.which("node") is None, reason="沒有安裝 Node.js，無法執行 JS")
def test_number_formatting_matches_python_reports(script: str, tmp_path: Path) -> None:
    block = re.search(r"// --- format:start.*?// --- format:end ---", script, re.S)
    assert block, "找不到 format:start / format:end 區塊"
    ratios = [25 / 30, 28 / 30, 22 / 30, 2 / 3]
    harness = (
        block.group(0)
        + "\nconst cases = "
        + json.dumps(FORMAT_CASES)
        + ";\nconst ratios = "
        + json.dumps(ratios)
        + ";\nconsole.log(JSON.stringify({"
        + "nums: cases.map(([v, d]) => num(v, d)),"
        + "pcts: ratios.map((r) => `${num(r * 100, 1)}%`),"
        + "negatives: [num(-3.85, 2), num(-0.001, 2), num(-1234.5, 1)]}));\n"
    )
    source = tmp_path / "format.js"
    source.write_text(harness, encoding="utf-8")
    result = subprocess.run(
        [str(shutil.which("node")), str(source)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["nums"] == [f"{value:,.{digits}f}" for value, digits in FORMAT_CASES]
    assert out["pcts"] == [f"{r:.1%}" for r in ratios]
    assert out["negatives"] == ["-3.85", "0.00", "-1,234.5"]
