import json
from collections import Counter

import pytest
from pydantic import ValidationError

from eval_harness.schemas import CASE_CATEGORIES, EvalCase, EvalDataset
from tests.conftest import GOLDEN_PATH


def _raw() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_golden_has_exactly_30_cases(golden: EvalDataset) -> None:
    assert len(golden.cases) == 30


def test_every_case_individually_matches_eval_case_schema() -> None:
    for item in _raw()["cases"]:
        EvalCase.model_validate(item)


def test_case_ids_are_unique() -> None:
    ids = [item["id"] for item in _raw()["cases"]]
    duplicates = [cid for cid, n in Counter(ids).items() if n > 1]
    assert duplicates == []


def test_all_four_categories_are_covered(golden: EvalDataset) -> None:
    counts = Counter(case.category for case in golden.cases)
    assert set(counts) == set(CASE_CATEGORIES)
    assert all(n >= 5 for n in counts.values()), counts


def test_expected_tools_only_use_catalog_tools(golden: EvalDataset) -> None:
    catalog = set(golden.tool_catalog)
    for case in golden.cases:
        assert {t.name for t in case.expected_tools} <= catalog, case.id


def test_dataset_rejects_duplicate_ids() -> None:
    data = _raw()
    data["cases"].append(data["cases"][0])
    with pytest.raises(ValidationError, match="題目 ID 重複"):
        EvalDataset.model_validate(data)


def test_dataset_rejects_tools_outside_catalog() -> None:
    data = _raw()
    data["cases"][0]["expected_tools"] = [{"name": "delete_everything", "args": {}}]
    with pytest.raises(ValidationError, match="tool_catalog 以外"):
        EvalDataset.model_validate(data)
