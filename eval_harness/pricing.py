"""模型費率表與成本計算。

計費公式（單價皆為 USD / 每百萬 token）：

    成本 = (input_tokens − cached_tokens) × input 單價
         + cached_tokens × cached_input 單價
         + output_tokens × output 單價

`cached_tokens` 是 input 的一部分（prompt cache 命中的部分），以折扣價計費，不另外加算。

內建費率表只有 mock 模型。真實模型的單價請依合約或官方價目表寫成 JSON，
用 `PriceBook.from_json` 載入，不要寫死在程式碼裡。JSON 格式：

    {"model-name": {"input_per_mtok": 3.0, "output_per_mtok": 15.0, "cached_input_per_mtok": 0.3}}
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import NonNegativeFloat, model_validator

from eval_harness.schemas import (
    MONTHLY_VOLUME_10K,
    MONTHLY_VOLUME_100K,
    AgentTrace,
    CostBreakdown,
    StrictModel,
)

TOKENS_PER_UNIT = 1_000_000
DEFAULT_MONTHLY_VOLUMES: tuple[int, ...] = (MONTHLY_VOLUME_10K, MONTHLY_VOLUME_100K)
CONSERVATIVE_FALLBACK = "conservative-fallback"

UnknownModelPolicy = Literal["error", "conservative"]


class ModelPrice(StrictModel):
    input_per_mtok: NonNegativeFloat
    output_per_mtok: NonNegativeFloat
    cached_input_per_mtok: NonNegativeFloat

    @model_validator(mode="after")
    def _cache_not_pricier(self) -> Self:
        if self.cached_input_per_mtok > self.input_per_mtok:
            raise ValueError("cached_input_per_mtok 不可高於 input_per_mtok")
        return self


DEFAULT_PRICES: dict[str, ModelPrice] = {
    # mock 模型的虛構單價，只用於離線評測；快取讀取價為一般 input 的 10%。
    "mock-llm-mini": ModelPrice(
        input_per_mtok=0.8, output_per_mtok=4.0, cached_input_per_mtok=0.08
    ),
    "mock-llm-standard": ModelPrice(
        input_per_mtok=3.0, output_per_mtok=15.0, cached_input_per_mtok=0.3
    ),
    "mock-llm-large": ModelPrice(
        input_per_mtok=15.0, output_per_mtok=75.0, cached_input_per_mtok=1.5
    ),
}


class UnknownModelError(LookupError):
    def __init__(self, model_name: str, known: Sequence[str]) -> None:
        self.model_name = model_name
        super().__init__(
            f"費率表沒有模型 {model_name!r}（已知：{', '.join(sorted(known))}）。"
            "請在費率 JSON 補上單價，或改用 unknown_model='conservative' 以最高單價估算。"
        )


class PriceBook:
    """費率表。未知模型預設直接報錯；`unknown_model="conservative"` 時改用表中各項最高單價，
    寧可高估也不低估成本，並在 `CostBreakdown.is_fallback` 標記出來。"""

    def __init__(
        self,
        prices: Mapping[str, ModelPrice] | None = None,
        *,
        unknown_model: UnknownModelPolicy = "error",
    ) -> None:
        self._prices = dict(DEFAULT_PRICES if prices is None else prices)
        if not self._prices:
            raise ValueError("費率表至少要有一個模型")
        self.unknown_model = unknown_model

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        include_defaults: bool = True,
        unknown_model: UnknownModelPolicy = "error",
    ) -> PriceBook:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        loaded = {name: ModelPrice.model_validate(entry) for name, entry in raw.items()}
        prices = {**DEFAULT_PRICES, **loaded} if include_defaults else loaded
        return cls(prices, unknown_model=unknown_model)

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(self._prices)

    def price_for(self, model_name: str) -> tuple[str, ModelPrice, bool]:
        """回傳 (採用的費率名稱, 單價, 是否為保守預設)。"""
        if model_name in self._prices:
            return model_name, self._prices[model_name], False
        if self.unknown_model == "error":
            raise UnknownModelError(model_name, list(self._prices))
        conservative = ModelPrice(
            input_per_mtok=max(p.input_per_mtok for p in self._prices.values()),
            output_per_mtok=max(p.output_per_mtok for p in self._prices.values()),
            cached_input_per_mtok=max(p.cached_input_per_mtok for p in self._prices.values()),
        )
        return CONSERVATIVE_FALLBACK, conservative, True

    def cost(
        self,
        *,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> CostBreakdown:
        if min(input_tokens, output_tokens, cached_tokens) < 0:
            raise ValueError("token 數不可為負")
        if cached_tokens > input_tokens:
            raise ValueError("cached_tokens 不可大於 input_tokens")
        priced_as, price, is_fallback = self.price_for(model_name)
        uncached = input_tokens - cached_tokens
        input_cost = uncached * price.input_per_mtok / TOKENS_PER_UNIT
        cached_cost = cached_tokens * price.cached_input_per_mtok / TOKENS_PER_UNIT
        output_cost = output_tokens * price.output_per_mtok / TOKENS_PER_UNIT
        savings = cached_tokens * (price.input_per_mtok - price.cached_input_per_mtok)
        return CostBreakdown(
            model_name=model_name,
            priced_as=priced_as,
            is_fallback=is_fallback,
            uncached_input_tokens=uncached,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            input_cost_usd=input_cost,
            cached_input_cost_usd=cached_cost,
            output_cost_usd=output_cost,
            cache_savings_usd=savings / TOKENS_PER_UNIT,
            total_cost_usd=input_cost + cached_cost + output_cost,
        )

    def cost_of(self, trace: AgentTrace) -> CostBreakdown:
        return self.cost(
            model_name=trace.model_name,
            input_tokens=trace.input_tokens,
            output_tokens=trace.output_tokens,
            cached_tokens=trace.cached_tokens,
        )


def project_monthly_cost(
    cost_per_task_usd: float, volumes: Sequence[int] = DEFAULT_MONTHLY_VOLUMES
) -> dict[int, float]:
    """以單次任務成本推估每月成本：{每月任務量: USD}。預設估 1 萬次與 10 萬次。"""
    if cost_per_task_usd < 0:
        raise ValueError("cost_per_task_usd 不可為負")
    if any(v <= 0 for v in volumes):
        raise ValueError("每月任務量必須是正整數")
    return {volume: cost_per_task_usd * volume for volume in volumes}
