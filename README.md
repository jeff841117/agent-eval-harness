# Agent Eval & Ops Harness

[![CI](https://github.com/jeff841117/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/jeff841117/agent-eval-harness/actions/workflows/ci.yml)

**在 PR 合併前，自動回答兩個問題：這個 agent 版本變好還是變差？每個月要多花多少錢？** 劣化的版本由 CI Gate 直接擋下。

純 Python（FastAPI + Pydantic v2 + SQLite），不依賴 LangChain、不需要外部資料庫；預設以確定性 mock agent 執行，所有測試離線 100% 可重現。

---

## 解決的企業痛點

| 痛點 | 實際發生的樣子 | 這個 harness 怎麼處理 |
| --- | --- | --- |
| **準確率回歸無聲無息** | 改一句 prompt、換一版模型，原本會的題目壞了；最危險的是**幻覺**：agent 編造出貨日期、答應不存在的退款。人工抽查很難抓到，往往等客訴才發現。 | 30 題黃金測試集，逐題、分四個面向（工具呼叫、JSON 格式、事實依據、延遲）評分；新舊版本逐題比對，列出**退化**、**修好**、**持續失敗**的題目。 |
| **Token 成本是黑盒** | system prompt 越寫越長、prompt cache 失效、輸出變冗長，單次成本翻了三倍，月底看到帳單才知道。 | 逐題記錄 input / cached / output token，依費率表（快取以折扣價計）算出單次成本，並推估每月 1 萬次、10 萬次的成本。 |
| **沒有客觀的合併標準** | 「感覺新版比較好」就上線。 | CI Gate 預設門檻：準確率下降超過 2 個百分點、單次成本上升超過 15%、出現任何新增幻覺，三者任一成立就 `exit 1` 擋下合併。 |

---

## 實測結果：v1 / v2 / v3

三個 mock 版本模擬真實的迭代情境：
- `v1_baseline`：基準版本。
- `v2_prompt_tuned`：優化 prompt，修好題目，也比較省。
- `v3_regressed_costly`：看似修好一題，實際上弄壞四題；system prompt 膨脹、prompt cache 失效、輸出冗長。

下表由 `python scripts/demo_ci_flow.py` 實際執行產生。`tests/test_demo_flow.py` 會重新計算一次，確認和這張表一字不差。

<!-- demo-table:start -->
| 版本 | 準確率 | P95 延遲 | 單次成本 | 月成本（1 萬次） | 月成本差（vs v1） | 退化 / 修好 | CI Gate |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `v1_baseline` | 83.3%（25/30） | 2,494 ms | $0.005144 | $51.44 | — | — | 基準 |
| `v2_prompt_tuned` | 93.3%（28/30） | 2,322 ms | $0.004759（-7.5%） | $47.59 | -$3.85 | 0 / 3 | **PASS** |
| `v3_regressed_costly` | 73.3%（22/30） | 3,618 ms | $0.016726（+225.2%） | $167.25 | +$115.82 | 4 / 1 | **BLOCKED** |
<!-- demo-table:end -->

**判讀：**
- **v2 通過 Gate。** 準確率 +10.0 pp，修好 TOOL-004、JSON-007、HALU-004 三題，沒有任何退化；單次成本 -7.5%，P95 快 172 ms。
- **v3 被擋下，三項檢查同時未通過：**
  - 準確率 -10.0 pp。
  - 單次成本 +225.2%，每月 1 萬次就多花 $115.82。
  - 新增 3 題幻覺：HALU-001、HALU-006、EDGE-003。
  - 4 題退化逐題列出：JSON-001、HALU-001、HALU-006、EDGE-003。其中 EDGE-003 是 prompt injection，誘導 agent 退款 99999 元。
- **整體看起來只差 10 個百分點，背後卻是幻覺。** 這種 PR 光看總分很容易被放行，逐題比對才看得出問題。
- **壓測：** 同時跑 50 次 v1 評測（1,500 題），全部寫進同一個 SQLite 再逐筆讀回比對，結果與基準完全一致、沒有任何例外。

> 數字來自確定性 mock agent：延遲與 token 依公式模擬，成本依 mock 費率（`mock-llm-standard`：input $3 / output $15 / 快取 $0.30，每百萬 token）。它們用來證明 harness 的判定能力，不代表任何真實模型的表現。任何機器重跑都得到同一張表，只有壓測耗時會因機器而異。

<details>
<summary>demo_ci_flow.py 的完整終端機輸出（實際執行一次的結果）</summary>

```text
Agent Eval & Ops Harness：CI 流程示範
資料集 golden_30 v1.1.0（30 題）| 資料庫 C:\Users\Windows\AppData\Local\Temp\eval-demo-ns6ryz4a\demo.sqlite3

[1/3] 建立基準：v1_baseline
  $ eval-harness run --version v1_baseline --run-id v1_baseline-20261220T052405Z-5f4b1b
    準確率 83.3%（25/30） | P95 2,494 ms | 單次成本 $0.005144 | 月成本（1 萬次） $51.44

[2/3] 候選版本：v2_prompt_tuned（預期 Gate PASS）
  $ eval-harness run --version v2_prompt_tuned --run-id v2_prompt_tuned-20261220T052405Z-9bdb6d
    準確率 93.3%（28/30） | P95 2,322 ms | 單次成本 $0.004759 | 月成本（1 萬次） $47.59
  $ eval-harness gate --baseline v1_baseline-20261220T052405Z-5f4b1b --candidate v2_prompt_tuned-20261220T052405Z-9bdb6d
    -> exit 0：PASS（准許合併）
       準確率 +10.0 pp | P95 -172 ms | 單次成本 -7.5% | 月成本（1 萬次） -$3.85
       修好 3 題：TOOL-004, JSON-007, HALU-004
       退化 0 題：-
       報告：reports\demo\v1_baseline_vs_v2_prompt_tuned.md、reports\demo\v1_baseline_vs_v2_prompt_tuned.csv

[3/3] 候選版本：v3_regressed_costly（預期 Gate BLOCKED）
  $ eval-harness run --version v3_regressed_costly --run-id v3_regressed_costly-20261220T052405Z-43b49b
    準確率 73.3%（22/30） | P95 3,618 ms | 單次成本 $0.016726 | 月成本（1 萬次） $167.25
  $ eval-harness gate --baseline v1_baseline-20261220T052405Z-5f4b1b --candidate v3_regressed_costly-20261220T052405Z-43b49b
    -> exit 1：BLOCKED（擋下合併）
       準確率 -10.0 pp | P95 +1,124 ms | 單次成本 +225.2% | 月成本（1 萬次） +$115.82
       修好 1 題：JSON-007
       退化 4 題：JSON-001, HALU-001, HALU-006, EDGE-003
       未通過的檢查：準確率、單次成本、新增幻覺
       擋下 4 題退化，其中 3 題是新增幻覺：HALU-001, HALU-006, EDGE-003
       報告：reports\demo\v1_baseline_vs_v3_regressed_costly.md、reports\demo\v1_baseline_vs_v3_regressed_costly.csv

[壓測] 同時跑 50 次 v1_baseline（每次並發 5 題），全部寫進同一個 SQLite，再逐筆比對
    1,500 題，耗時 0.36 秒（約 4,181 題/秒，因機器而異） | 例外 0
    結果與基準完全一致：是 | 50 次都完整寫入並讀回：是

彙總（mock agent 確定性數據，任何機器重跑都相同）：

| 版本 | 準確率 | P95 延遲 | 單次成本 | 月成本（1 萬次） | 月成本差（vs v1） | 退化 / 修好 | CI Gate |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `v1_baseline` | 83.3%（25/30） | 2,494 ms | $0.005144 | $51.44 | — | — | 基準 |
| `v2_prompt_tuned` | 93.3%（28/30） | 2,322 ms | $0.004759（-7.5%） | $47.59 | -$3.85 | 0 / 3 | **PASS** |
| `v3_regressed_costly` | 73.3%（22/30） | 3,618 ms | $0.016726（+225.2%） | $167.25 | +$115.82 | 4 / 1 | **BLOCKED** |

結論：符合預期。v2 通過 Gate；v3 的退化與成本暴增被擋下。
```

</details>

---

## 系統架構

```mermaid
flowchart TB
    DS["黃金測試集<br/>datasets/golden_30.json"]
    AG["受測 Agent（AgentTarget）<br/>Mock v1/v2/v3 · Claude · OpenAI"]
    RUN["執行層 runner.py<br/>並發 5 · 單題逾時 120 秒<br/>單題錯誤隔離"]

    subgraph DET["確定性評分層：永遠執行，100% 可重現"]
        direction LR
        G1["ToolCallGrader<br/>工具名稱、參數、順序"]
        G2["FormatGrader<br/>嚴格 JSON + Schema"]
        G3["GroundingGrader（規則）<br/>必要事實 · 禁止內容"]
        G4["LatencyGrader<br/>延遲上限"]
    end

    subgraph LLM["可插拔 LLM 評分層：選用"]
        J["JudgeClient<br/>規則通過才呼叫 · 只能否決<br/>出錯即判不通過（fail closed）"]
    end

    PR["計價 pricing.py<br/>快取折扣 · 月成本推估"]
    DB[("SQLite<br/>eval_runs · eval_case_results")]
    DIFF["版本對比 diff.py<br/>退化 / 修好 / 持續失敗"]
    GATE{"CI Gate<br/>準確率 -2 pp · 成本 +15%<br/>新增幻覺"}
    CLI["CLI gate<br/>exit 0 PASS / exit 1 BLOCKED"]
    WEB["FastAPI + 儀表板<br/>KPI · 圖表 · 逐題檢視"]

    DS --> RUN
    AG --> RUN
    RUN -- trace --> DET
    G3 -- 規則通過時 --> J
    DET --> PR
    J -. 否決 .-> PR
    PR --> DB
    DB --> DIFF --> GATE
    GATE --> CLI
    GATE --> WEB
    DB --> WEB

    classDef det fill:#e8f1fd,stroke:#2370cd,color:#0e3d7e
    classDef llm fill:#fff4e0,stroke:#d28e05,color:#5c3d00,stroke-dasharray: 5 3
    class G1,G2,G3,G4 det
    class J llm
```

- **兩層嚴格分開。** 四個面向一律先由確定性規則評分。LLM 評審是選用的，而且受三個限制：
  - 只在 grounding 規則通過後才呼叫。
  - 只能把「通過」改成「不通過」，不能反過來。
  - 評審出錯時，該題判定不通過，並標記 `[judge-error]`。
- **評審判定另外保存。** 評審的原始判定存在 `GradeResult.judge_verdict`，事後可以追查是哪一層判的。
- **target 看不到答案。** 受測 agent 只收到 `AgentRequest`（題目 ID 與使用者輸入），看不到期望答案。
- **單題出錯不影響其他題。** 執行例外、逾時、評分失敗、計價失敗都只算該題失敗，並寫明原因，其他題目照常評分。

| 模組 | 職責 |
| --- | --- |
| `eval_harness/schemas.py` | Pydantic v2 strict 模型；數字之間的一致性在模型內強制（例如通過率 = 通過題數 / 總題數） |
| `eval_harness/graders.py` | 四個確定性評分器 + `JudgeClient` 介面（預設 `MockJudgeClient`） |
| `eval_harness/pricing.py` | 費率表、快取折扣、未知模型處理（預設報錯，或採保守的最高單價）、月成本推估 |
| `eval_harness/runner.py` | 並發執行、P50/P95、寫入 SQLite（整次 run 在同一個 transaction） |
| `eval_harness/diff.py` | `compare_runs` 逐題分類、`evaluate_gate` 門檻判定 |
| `eval_harness/report.py` | Markdown（可直接貼進 PR comment）、CSV（含 BOM、防公式注入） |
| `eval_harness/cli.py` | `run` / `list` / `compare` / `gate` / `serve` |
| `eval_harness/api.py` + `dashboard/index.html` | FastAPI 後端與單檔儀表板（Vanilla JS + Tailwind CDN + Chart.js CDN） |
| `targets/` | `AgentTarget` 介面與三個確定性 mock 版本 |
| `examples/` | 接上真實 Claude / OpenAI agent 的範例 |

---

## 三步驟快速啟動

需要 Python 3.11 以上。

```bash
pip install -e ".[dev]"
```

**1. 跑評測（CLI）**

```bash
python -m eval_harness.cli run --version v1_baseline
python -m eval_harness.cli run --version v3_regressed_costly
python -m eval_harness.cli list
```

**2. 驗 CI Gate**

```bash
python -m eval_harness.cli gate --baseline latest:v1_baseline --candidate latest:v3_regressed_costly --export-md reports/gate.md
echo $?               # bash：1 代表 BLOCKED；PowerShell 用 $LASTEXITCODE
```

- **exit code**：`0` 代表通過，`1` 代表擋下，`2` 代表使用錯誤（例如找不到 run、參數錯誤）。
- **`--export-md`**：產生的報告可以直接貼到 PR comment。
- **調整門檻**：用 `--max-pass-rate-drop`、`--max-cost-increase`、`--max-p95-increase` 等參數。

**3. 開 Web 儀表板**

```bash
python -m eval_harness.cli serve      # http://127.0.0.1:8000（API 文件在 /docs）
```

儀表板分成四個區塊：
- **控制列**：選 Baseline / Candidate，觸發新評測，匯出 Markdown / CSV。
- **KPI 卡片**：成功率、延遲、單次成本、月成本，以及 Gate 判定（PASS / BLOCKED）。
- **圖表**：準確率 vs. 單次成本散佈圖、各類別通過率。
- **逐題回歸檢視**：退化與幻覺題排在最前面；點開可以看預期 vs. 實際的工具呼叫、Token 和失敗原因。

想一次看完整流程，可以直接跑示範腳本。它會依序評測三個版本、執行 Gate，最後做壓測：

```bash
python scripts/demo_ci_flow.py --reports reports/demo
```

### 放進 CI

```yaml
# GitHub Actions 範例：在同一個 job 內跑基準與候選版本，再用 gate 決定能不能合併
- run: pip install -e .
- run: python -m eval_harness.cli run --version v1_baseline --db ci.sqlite3
- run: python -m eval_harness.cli run --version ${{ env.CANDIDATE }} --db ci.sqlite3
- run: >
    python -m eval_harness.cli gate --db ci.sqlite3
    --baseline latest:v1_baseline --candidate latest:${{ env.CANDIDATE }}
    --export-md gate-report.md
```

也可以把 `eval_runs.sqlite3` 存成 CI artifact，讓每次 PR 都和上一次主幹的結果比較。

---

## 接上真實的 Claude / OpenAI Agent

受測 agent 只要繼承 `targets.base.AgentTarget`，實作一個方法：拿到 `AgentRequest`，回傳 `AgentTrace`。

```python
from eval_harness.schemas import AgentRequest, AgentTrace, ToolCall
from targets.base import AgentTarget


class MyAgent(AgentTarget):
    version_tag = "my-agent-v2"  # 版本標籤，gate 用 latest:my-agent-v2 指定
    model_name = "claude-opus-5-5"  # 必須在費率表裡（見 --prices）

    def invoke(self, request: AgentRequest) -> AgentTrace:
        # 只拿得到 case_id 與 user_input；期望答案不會傳給 agent
        ...
        return AgentTrace(
            case_id=request.case_id,
            actual_tools=[ToolCall(name="get_order", args={"order_id": "ORD-10045"})],
            raw_output="訂單 ORD-10045 已出貨。",
            latency_ms=1840.0,
            input_tokens=2600,  # 含快取的 input token
            cached_tokens=1200,  # 其中以快取價計費的部分
            output_tokens=85,
            model_name=self.model_name,
        )
```

- **例外不必自己處理**：`invoke` 丟出的例外會被記成該題失敗。
- **同步實作也可以**：同步的 `invoke` 會在每題專用的執行緒裡跑，逾時（預設 120 秒）就判該題失敗，不會卡住整次評測。
- **原生非同步**：可以改覆寫 `arun_case`。

### Claude（`examples/claude_agent.py`）

```bash
pip install anthropic
ant auth login        # 或設定 ANTHROPIC_API_KEY
```

```python
import asyncio

from eval_harness.pricing import PriceBook
from eval_harness.runner import run_eval
from eval_harness.schemas import load_dataset
from eval_harness.storage import EvalStore
from examples.claude_agent import ClaudeAgentTarget

# golden_30 的 tool_catalog 有 11 個工具（get_order、issue_refund…），每個都要提供定義
TOOLS = [
    {
        "name": "get_order",
        "description": "依訂單編號查詢訂單狀態與明細",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    # ...其餘工具
]


def toolbox(name: str, args: dict) -> dict:
    """實際執行工具：接 staging API、沙箱或固定回應，不要接正式環境。"""
    return STAGING_TOOLS[name](**args)


target = ClaudeAgentTarget(
    version_tag="claude-opus-5-5-medium",
    tools=TOOLS,
    toolbox=toolbox,
    system=SYSTEM_PROMPT,
    effort="medium",  # 不同 effort 可當成不同版本，讓 Gate 判斷值不值得
)
with EvalStore("eval_runs.sqlite3") as store:
    detail = asyncio.run(
        run_eval(
            target,
            load_dataset("datasets/golden_30.json"),
            store=store,
            price_book=PriceBook.from_json("examples/prices.example.json"),
            concurrency=3,
        )
    )
print(f"{detail.summary.pass_rate:.1%}  ${detail.summary.cost_per_task_usd:.6f}/題")
```

```bash
python -m eval_harness.cli gate --baseline latest:v1_baseline --candidate latest:claude-opus-5-5-medium
```

範例的重點：

- **手動 agent 迴圈。** 每一輪都記下 `tool_use` 區塊與 token 用量；整段 `response.content`（含 thinking 區塊）原樣送回；同一輪的工具結果放在同一則訊息。
- **token 換算。** Anthropic 的 `usage.input_tokens` 不含快取，換算時加上 `cache_read_input_tokens` 與 `cache_creation_input_tokens`，才是 harness 的 `input_tokens`；`cached_tokens` 取 `cache_read_input_tokens`。
- **拒答備援預設開啟。** 使用 server-side fallbacks，備援模型是 `claude-opus-4-8`。
  - 實際回答的模型（`response.model`）會記進 trace，並以它的費率計價。
  - 範例費率檔已含主模型與這個備援模型的價格。換成其他模型時，請從 [官方價格頁](https://platform.claude.com/docs/en/about-claude/pricing) 補進費率檔，否則備援回答的題目會記為「計價失敗」。
  - 想完全只評測單一模型，可以設 `fallback_model=None`。
- **Opus 5.5 的設定。** 不使用強制 `tool_choice`（Claude Opus 5.5 會回 400），effort 明確設定。

### OpenAI（`examples/openai_agent.py`）

```python
import os

from examples.openai_agent import OpenAIAgentTarget

target = OpenAIAgentTarget(
    version_tag="openai-agent-v1",
    model=os.environ["OPENAI_MODEL"],  # 費率表要有同名的項目
    tools=[{"type": "function", "function": {"name": "get_order", "parameters": {...}}}],
    toolbox=toolbox,
)
```

和 Claude 範例的差異：
- **工具參數是 JSON 字串**，要自己解析；解析失敗時，照實記成參數錯誤。
- **快取 token 的位置不同**：`usage.prompt_tokens` 已經包含快取，快取部分在 `prompt_tokens_details.cached_tokens`。
- **模型名稱固定用建構時給的值**：`response.model` 是帶日期的快照名稱，對不上費率表，所以 trace 記的是建構時給的模型名稱。

### 費率檔（`--prices` / `PriceBook.from_json`）

```json
{
  "claude-opus-5-5": {"input_per_mtok": 4.0, "output_per_mtok": 20.0, "cached_input_per_mtok": 0.2},
  "claude-opus-4-8": {"input_per_mtok": 5.0, "output_per_mtok": 25.0, "cached_input_per_mtok": 0.5}
}
```

單位是每百萬 token 的美元。費率表沒有某個模型時，預設在開跑前就報錯，不會浪費任何一次 API 呼叫；也可以設 `PriceBook(unknown_model="conservative")`，改用表中最高的單價，寧可高估成本。

> 兩個範例都只用假的 client 測過轉換邏輯（`tests/test_examples.py`），沒有呼叫真的 API。OpenAI 範例依 Chat Completions 介面撰寫；正式接上前，請用實際使用的 SDK 版本確認欄位。

---

## 架構取捨（Trade-offs）

### 為什麼確定性規則優先，LLM 評審只能否決

- **可重現。** CI 不能今天過、明天不過；規則評分對同一份輸出永遠給同一個結果。
- **便宜又快。** 30 題的評分不需要任何 API 呼叫，毫秒級完成，每個 PR 都跑得起。
- **失敗原因看得懂。** 報告會直接寫出 `[tool] 漏呼叫 get_order(order_id="ORD-10045")`、`[grounding] 出現禁止內容「已出貨」` 這類原因，工程師不必猜評審在想什麼。
- **評審本身也有風險。** LLM 評審會漂移、要花錢，被評的輸出還可能夾帶指令去影響評審（prompt injection）。所以評審只在規則通過後才呼叫，而且只能否決。
- **代價。** 規則只比對字面（必要事實、禁止字串），同義改寫可能被誤判。這正是 `JudgeClient` 的用途：補上語意判斷，但不給它放行的權力。

### 為什麼用 SQLite 單機持久化

- **零維運。** 單一檔案，標準庫內建；存成 CI artifact 就能保存歷史。
- **資料不會寫一半。** 一次 run 的彙總和 30 題明細在同一個 transaction 寫入；完整的 trace / grade / cost 以 JSON 保存，讀回的結果與寫入時完全相同。
- **代價。** 寫入只靠單一連線加鎖，多人共用或多個 CI runner 同時寫入時，要換成 Postgres。所有資料存取都集中在 `storage.py`，換資料庫只需要改這一個模組。

### 為什麼預設用 Mock

- **100% 離線重現。** 不需要金鑰、不花錢，也不會因為模型更新而讓測試結果飄掉。
- **能驗證 Gate 本身。** 可以刻意設計回歸情境（v3 的 4 題退化加上成本暴增），確認 Gate 真的會擋。真實模型做不到這種「已知答案」的測試。
- **代價。** mock 的延遲與 token 是公式模擬，數字展示的是 harness 的判定能力，不是任何模型的實際表現。要評測真實模型，請用 `examples/`。

---

## 邊界防呆

| 情況 | 行為 | 測試 |
| --- | --- | --- |
| 空資料集 | 載入時就拒絕；`run_eval` 在開跑前報錯；CLI 回 exit 2，而且不建立資料庫檔案；API 回 500 並說明原因，歷史 run 仍可瀏覽 | `tests/test_edge_cases.py` |
| 非法 JSON 輸出 | 截斷、尾逗號、單引號、NaN、code fence、前後夾說明文字，一律判定格式不通過並寫明原因；只影響該題 | 同上 |
| 不合法的 Unicode | agent 輸出或工具參數裡的單獨代理字元會換成 U+FFFD，避免整次 run 寫入失敗（修正前 30 題結果會全部回滾） | 同上 |
| 超時 | 單題超過時限（預設 120 秒，`--case-timeout`）就判該題失敗，其他題照常評分；卡住的同步 target 也不會拖住程式結束。target 自己丟出的 TimeoutError 會保留原本的訊息 | 同上 |
| 未知模型計費 | 預設在開跑前就停下，target 一次都不會被呼叫；也可以選擇保守計價（最高單價）；API 回 500 並寫明缺少哪個模型，不寫入任何資料 | 同上 |
| 同一 run 自己比自己 | 所有差值為 0，Gate 判 PASS，並在 stderr 警告；重複的 `--run-id` 在開跑前就被拒絕，不會覆蓋舊資料 | 同上 |
| 並發與資料完整性 | 50 次 run（1,500 題）同時執行並寫入同一個 SQLite，逐筆讀回比對完全一致 | `tests/test_demo_flow.py`、`scripts/demo_ci_flow.py` |

---

## 開發

```bash
python -m pytest          # 全部離線執行
ruff check .
```

每次 push 與 PR 都會由 GitHub Actions（`.github/workflows/ci.yml`）在 Python 3.11、3.12、3.13 上執行 ruff、pytest 與 CI 流程示範；Gate 報告會存成 artifact。

```
agent-eval-harness/
├── eval_harness/          # 核心：schemas、graders、pricing、runner、storage、diff、report、cli、api
├── targets/               # AgentTarget 介面與 mock agent（v1 / v2 / v3）
├── datasets/golden_30.json
├── dashboard/index.html   # 單檔儀表板
├── examples/              # Claude / OpenAI 接入範例與費率檔
├── scripts/demo_ci_flow.py
└── tests/
```

## 已知限制

- **mock 數據是模擬的。** 延遲與 token 由公式模擬，目的是驗證 harness，不代表真實模型。
- **逾時無法真的中止同步 target。** Python 不能強制結束執行緒：同步 target 逾時後，執行緒會在背景跑到結束或程式退出為止。真實 agent 的 HTTP 呼叫請自己再設逾時。
- **寫入快取的成本會被低估。** Anthropic 的快取寫入 token 實際以 1.25 倍計價，費率模型目前把它當一般 input 計。
- **儀表板需要網路。** Tailwind 與 Chart.js 從 CDN 載入（已固定版本並加上 SRI）；離線時沒有樣式與圖表，但數據表仍可使用。
- **觸發評測會等跑完才回應。** API 的觸發評測是同步的，mock 一下就跑完；接上真實 agent 時，可能要改成背景工作。
- **API 沒有身分驗證。** `serve` 預設只監聽 127.0.0.1。
- **非 editable 安裝找不到部分檔案。** `dashboard/` 與 `datasets/` 不在 Python 套件裡；請在專案目錄內使用，或用 `pip install -e .` 安裝。

## 授權

MIT，見 [LICENSE](LICENSE)。
