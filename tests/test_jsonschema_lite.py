import pytest

from eval_harness.jsonschema_lite import check_schema, validate

ORDER = {
    "type": "object",
    "required": ["order_id", "qty", "paid"],
    "additionalProperties": False,
    "properties": {
        "order_id": {"type": "string", "pattern": "^ORD-\\d{5}$"},
        "qty": {"type": "integer", "minimum": 0},
        "paid": {"type": "boolean"},
        "status": {"type": "string", "enum": ["paid", "shipped"]},
    },
}


def test_valid_instance_has_no_errors() -> None:
    assert check_schema(ORDER) == []
    assert validate({"order_id": "ORD-10023", "qty": 2, "paid": True}, ORDER) == []


@pytest.mark.parametrize(
    ("instance", "fragment"),
    [
        ({"order_id": "ORD-10023", "qty": 2}, "缺少必要欄位 'paid'"),
        ({"order_id": "ORD-10023", "qty": "2", "paid": True}, "型別應為 integer"),
        ({"order_id": "ORD-10023", "qty": True, "paid": True}, "型別應為 integer"),
        ({"order_id": "ORD-10023", "qty": 2, "paid": 1}, "型別應為 boolean"),
        ({"order_id": "ORD-10023", "qty": -1, "paid": True}, "不可小於 0"),
        ({"order_id": "ORD-1OO23", "qty": 2, "paid": True}, "不符合格式"),
        ({"order_id": "ORD-10023", "qty": 2, "paid": True, "x": 1}, "不允許的額外欄位 'x'"),
        ({"order_id": "ORD-10023", "qty": 2, "paid": True, "status": "lost"}, "不在允許清單"),
        ([], "型別應為 object"),
    ],
)
def test_violations_are_reported(instance: object, fragment: str) -> None:
    assert any(fragment in error for error in validate(instance, ORDER))


def test_array_items_and_bounds() -> None:
    schema = {"type": "array", "minItems": 2, "items": {"type": "number"}}
    assert validate([1, 2.5], schema) == []
    assert any("至少需要 2 筆" in e for e in validate([1], schema))
    assert any("$[1]" in e for e in validate([1, "2"], schema))


@pytest.mark.parametrize(
    ("schema", "fragment"),
    [
        ({"type": "object", "anyOf": []}, "不支援的關鍵字"),
        ({"type": "string", "minimum": 1}, "不適用於 type 'string'"),
        ({"type": "string", "pattern": "("}, "不是合法的正規表示式"),
        ({"type": "object", "additionalProperties": {"type": "string"}}, "只支援布林值"),
        ({"type": "array", "items": {"type": "date"}}, "必須宣告 type"),
    ],
)
def test_unsupported_schemas_are_rejected(schema: dict, fragment: str) -> None:
    assert any(fragment in error for error in check_schema(schema))
