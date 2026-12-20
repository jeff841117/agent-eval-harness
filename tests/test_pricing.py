import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from eval_harness.pricing import (
    CONSERVATIVE_FALLBACK,
    DEFAULT_PRICES,
    ModelPrice,
    PriceBook,
    UnknownModelError,
    project_monthly_cost,
)
from eval_harness.schemas import AgentTrace

# mock-llm-standard：input $3、cached input $0.3、output $15（每百萬 token）


def test_cached_tokens_are_billed_at_discount_rate() -> None:
    cost = PriceBook().cost(
        model_name="mock-llm-standard",
        input_tokens=1_000_000,
        cached_tokens=400_000,
        output_tokens=100_000,
    )
    assert cost.uncached_input_tokens == 600_000
    assert cost.input_cost_usd == pytest.approx(1.8)  # 600k × $3
    assert cost.cached_input_cost_usd == pytest.approx(0.12)  # 400k × $0.3
    assert cost.output_cost_usd == pytest.approx(1.5)  # 100k × $15
    assert cost.total_cost_usd == pytest.approx(3.42)
    assert cost.cache_savings_usd == pytest.approx(1.08)  # 400k × ($3 − $0.3)
    assert not cost.is_fallback


def test_cache_discount_equals_difference_from_uncached_cost() -> None:
    book = PriceBook()
    with_cache = book.cost(
        model_name="mock-llm-standard", input_tokens=50_000, cached_tokens=20_000, output_tokens=800
    )
    without_cache = book.cost(
        model_name="mock-llm-standard", input_tokens=50_000, cached_tokens=0, output_tokens=800
    )
    assert without_cache.total_cost_usd - with_cache.total_cost_usd == pytest.approx(
        with_cache.cache_savings_usd
    )


def test_fully_cached_input_and_zero_tokens() -> None:
    book = PriceBook()
    all_cached = book.cost(
        model_name="mock-llm-standard", input_tokens=10_000, cached_tokens=10_000, output_tokens=0
    )
    assert all_cached.input_cost_usd == 0
    assert all_cached.total_cost_usd == pytest.approx(10_000 * 0.3 / 1_000_000)
    zero = book.cost(model_name="mock-llm-standard", input_tokens=0, output_tokens=0)
    assert zero.total_cost_usd == 0


def test_cost_of_trace_uses_trace_fields() -> None:
    trace = AgentTrace(
        case_id="TOOL-001",
        raw_output="ok",
        latency_ms=10.0,
        input_tokens=2_000,
        cached_tokens=1_000,
        output_tokens=100,
        model_name="mock-llm-mini",
    )
    cost = PriceBook().cost_of(trace)
    assert cost.total_cost_usd == pytest.approx((1_000 * 0.8 + 1_000 * 0.08 + 100 * 4.0) / 1e6)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"input_tokens": 10, "cached_tokens": 11, "output_tokens": 0}, "不可大於"),
        ({"input_tokens": -1, "output_tokens": 0}, "不可為負"),
    ],
)
def test_invalid_token_counts_are_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PriceBook().cost(model_name="mock-llm-standard", **kwargs)


def test_unknown_model_raises_by_default() -> None:
    with pytest.raises(UnknownModelError, match="gpt-imaginary"):
        PriceBook().cost(model_name="gpt-imaginary", input_tokens=1, output_tokens=1)


def test_unknown_model_conservative_uses_highest_prices() -> None:
    book = PriceBook(unknown_model="conservative")
    cost = book.cost(model_name="gpt-imaginary", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost.is_fallback
    assert cost.priced_as == CONSERVATIVE_FALLBACK
    highest = max(p.input_per_mtok for p in DEFAULT_PRICES.values()) + max(
        p.output_per_mtok for p in DEFAULT_PRICES.values()
    )
    assert cost.total_cost_usd == pytest.approx(highest)
    known = book.cost(model_name="mock-llm-large", input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost.total_cost_usd >= known.total_cost_usd


def test_price_json_overrides_and_extends_defaults(tmp_path: Path) -> None:
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps(
            {
                "contract-model": {
                    "input_per_mtok": 1.0,
                    "output_per_mtok": 2.0,
                    "cached_input_per_mtok": 0.1,
                },
                "mock-llm-standard": {
                    "input_per_mtok": 2.0,
                    "output_per_mtok": 10.0,
                    "cached_input_per_mtok": 0.2,
                },
            }
        ),
        encoding="utf-8",
    )
    book = PriceBook.from_json(path)
    assert "contract-model" in book.models and "mock-llm-mini" in book.models
    assert book.price_for("mock-llm-standard")[1].input_per_mtok == 2.0
    only_file = PriceBook.from_json(path, include_defaults=False)
    assert set(only_file.models) == {"contract-model", "mock-llm-standard"}


def test_model_price_rejects_cache_pricier_than_input() -> None:
    with pytest.raises(ValidationError, match="cached_input_per_mtok"):
        ModelPrice(input_per_mtok=1.0, output_per_mtok=1.0, cached_input_per_mtok=2.0)


def test_monthly_projection_defaults_to_10k_and_100k() -> None:
    assert project_monthly_cost(0.005) == pytest.approx({10_000: 50.0, 100_000: 500.0})
    assert project_monthly_cost(0.01, volumes=[1_000]) == pytest.approx({1_000: 10.0})
    with pytest.raises(ValueError):
        project_monthly_cost(-1.0)
    with pytest.raises(ValueError):
        project_monthly_cost(1.0, volumes=[0])
